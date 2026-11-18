"""Silero cross-check of the AMI pause re-measurement (criteria fixed before measuring, option (c); docs/data.md).

For each boundary of BOUNDARIES.jsonl (from turnstream/data/ami/vad.py: meeting, speaker channel ch, window w0..w1; for
end_turn also ch2): Silero VAD 6.2.3 (ONNX, 16 kHz, 512-sample chunks) on the own headset over the window padded by
0.5 s on each side, state reset per window; speech = P >= 0.5, mapped to 10 ms frames; AND the loudest-channel check
(own frame dB >= max of the other headsets' frame dB - 6 dB, as the energy method); then the same smoothing (speech
run < 100 ms -> silence, then a 50 ms hangover); pause = the longest silence run inside w0..w1. end_turn: silence =
neither speaker's (Silero + check, smoothed) speech.
Runs in its own environment (requirements/silero.txt; $SILERO_PYTHON); reads WAVs with the stdlib wave module.
Usage: $SILERO_PYTHON -I -m turnstream.data.ami.vad_silero AUDIO_DIR BOUNDARIES.jsonl OUT.jsonl
"""

import collections
import json
import os
import sys
import wave

import numpy as np
import torch

FRAME, PAD, CHUNK, THR, XTALK = 0.010, 0.5, 512, 0.5, 6.0
MIN_SPEECH, HANG = 10, 5


def read(path):
    w = wave.open(path)
    sr = w.getframerate()
    x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return x, sr


def frame_db(x, sr):
    n = int(sr * FRAME)
    m = len(x) // n
    xf = x[: m * n].astype(np.float32).reshape(m, n)
    return 20 * np.log10(np.sqrt((xf ** 2).mean(1)) + 1e-6)


def smooth(speech):
    sp = np.asarray(speech, bool).copy()
    n, i = len(sp), 0
    while i < n:
        if sp[i]:
            j = i
            while j < n and sp[j]:
                j += 1
            if j - i < MIN_SPEECH:
                sp[i:j] = False
            i = j
        else:
            i += 1
    out = sp.copy()
    idx = np.flatnonzero(sp)
    for k in range(1, HANG + 1):
        out[np.clip(idx - k, 0, n - 1)] = True
        out[np.clip(idx + k, 0, n - 1)] = True
    return out


def longest_silence(speech):
    best = run = 0
    for v in speech:
        run = 0 if v else run + 1
        best = max(best, run)
    return best


def main():
    torch.set_num_threads(2)
    from silero_vad import load_silero_vad
    model = load_silero_vad(onnx=True)
    audio, bpath, out = sys.argv[1:4]
    B = [json.loads(l) for l in open(bpath)]
    by = collections.defaultdict(list)
    for i, b in enumerate(B):
        by[b["meeting"]].append(i)
    res = {}
    for mt, idx in by.items():
        chans = sorted({B[i]["ch"] for i in idx} | {B[i].get("ch2") for i in idx if B[i].get("ch2") is not None})
        files = {int(f.split("Headset-")[1].split(".")[0]): os.path.join(audio, "wav", f)
                 for f in os.listdir(os.path.join(audio, "wav")) if f.startswith(mt + ".Headset-")}
        X, sr = {}, 16000
        for c, p in files.items():
            X[c], sr = read(p)
        db = {c: frame_db(x, sr) for c, x in X.items()}
        L = min(len(v) for v in db.values())
        db = {c: v[:L] for c, v in db.items()}
        loud = {c: db[c] >= (np.max(np.stack([db[o] for o in db if o != c]), 0) if len(db) > 1 else -200) - XTALK
                for c in db}

        def speech_mask(c, w0, w1):
            s0 = max(0.0, w0 - PAD)
            a, b = int(s0 * sr), min(len(X[c]), int((w1 + PAD) * sr))
            x = X[c][a:b].astype(np.float32) / 32768
            model.reset_states()
            probs = [float(model(torch.from_numpy(x[i:i + CHUNK]), sr)) for i in range(0, len(x) - CHUNK + 1, CHUNK)]
            f0, f1 = int(w0 / FRAME), min(L, int(w1 / FRAME) + 1)
            m = np.zeros(f1 - f0, bool)
            for k in range(f0, f1):
                ci = int((k * FRAME - s0) * sr) // CHUNK
                if 0 <= ci < len(probs):
                    m[k - f0] = probs[ci] >= THR
            return smooth(m & loud[c][f0:f1])

        for i in idx:
            b = B[i]
            if b["ch"] not in X or int(b["w1"] / FRAME) + 1 <= int(b["w0"] / FRAME):
                continue
            m = speech_mask(b["ch"], b["w0"], b["w1"])
            if b["kind"] == "end_turn":
                if b["ch2"] not in X:
                    continue
                m = m | speech_mask(b["ch2"], b["w0"], b["w1"])
            res[i] = round(longest_silence(m) * FRAME, 3)
        print(f"{mt}: {sum(i in res for i in idx)} boundaries", flush=True)
    with open(out + ".tmp", "w") as f:
        for i, b in enumerate(B):
            if i in res:
                f.write(json.dumps(dict(b, silero=res[i])) + "\n")
    os.replace(out + ".tmp", out)
    print(f"total {len(res)} -> {out}")


if __name__ == "__main__":
    main()
