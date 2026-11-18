"""AMI within-turn sentence-boundary pauses re-measured on the individual-headset audio (method
fixed before measuring; docs/data.md).

Per meeting of data/ami_audio/plan.json:
  - each speaker's own headset (Headset-<channel>; channel = the segments layer's channel attribute);
  - 10 ms frames, RMS energy in dB per channel; floor = the channel's 10th percentile over the meeting; speech level =
    the 90th percentile over that speaker's aligned word intervals;
  - own-speech frame: own dB >= floor + 0.4 (speech - floor) and own dB >= max(other headsets' dB) - 6 dB;
  - for each within-turn sentence boundary (ami_pauses rules): window = sentence-final word start -> next word end;
    pause = the longest run of own-silence frames in the window (ms; 0 if none).
Also kept per boundary: the aligned gap, same / across segment, and the manual gap between segments where it exists.
Revision (fixed before measuring): vad_s = the same with smoothing (a speech run < 100 ms becomes
silence, then every speech run gets a 50 ms hangover on each side); w0 / w1 = the window (for the Silero cross-check);
end_turn boundaries (kind "end_turn": turn-final word start -> the next speaker's first word end; silence = neither
speaker's own-speech mask).
Output: a jsonl of boundaries (OUT) for the validation and the pmf (analysis/stage_b/ami_vad_report.py).
Usage: python -I -m turnstream.data.ami.vad AMI_DIR AUDIO_DIR OUT.jsonl   (-I: both directories hold untrusted data)
"""

import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.io import wavfile

from turnstream.data.ami import gap_audit as ga
from turnstream.data.ami import pauses as ap

FRAME = 0.010
REL, XTALK = 0.4, 6.0
MIN_SPEECH, HANG = 10, 5  # frames: 100 ms minimum speech run, 50 ms hangover (pre-registered)


def smooth(speech):
    """Speech runs < MIN_SPEECH frames -> silence; then each speech run is extended by HANG frames on each side."""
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


def frame_db(path):
    sr, x = wavfile.read(path, mmap=True)
    if x.ndim > 1:
        x = x[:, 0]
    n = int(sr * FRAME)
    m = len(x) // n
    xf = np.asarray(x[: m * n], dtype=np.float32).reshape(m, n)
    return 20 * np.log10(np.sqrt((xf ** 2).mean(1)) + 1e-6), sr


def channels(ami_dir, meeting):
    ch = {}
    for spk in "ABCDEFG":
        f = os.path.join(ami_dir, "segments", f"{meeting}.{spk}.segments.xml")
        if os.path.exists(f):
            for sg in ET.parse(f).getroot():
                if sg.get("channel") is not None:
                    ch[spk] = int(sg.get("channel"))
                    break
    return ch


def main():
    ami, audio, out = sys.argv[1:4]
    plan = json.load(open(os.path.join(audio, "plan.json")))
    fo = open(out + ".tmp", "w")
    tot = 0
    for mt in plan["meetings"]:
        files = sorted(os.path.join(ami, "words", f) for f in os.listdir(os.path.join(ami, "words")) if f.startswith(mt + "."))
        words = ga.load_with_segments(files, os.path.join(ami, "segments"))
        ch = channels(ami, mt)
        db = {}
        for spk, c in ch.items():
            p = os.path.join(audio, "wav", f"{mt}.Headset-{c}.wav")
            if os.path.exists(p):
                db[spk] = frame_db(p)[0]
        if not db:
            print(f"{mt}: no audio, skipped", flush=True)
            continue
        L = min(len(v) for v in db.values())
        for k in db:
            db[k] = db[k][:L]
        others = {s: np.max(np.stack([db[o] for o in db if o != s]), 0) if len(db) > 1 else np.full(L, -200.0) for s in db}
        floor = {s: float(np.percentile(db[s], 10)) for s in db}
        speech = {}
        for s in db:
            idx = np.concatenate([np.arange(int(w["s"] / FRAME), min(L, int(w["t"] / FRAME) + 1))
                                  for w in words if w["spk"] == s and w["t"] > w["s"]] or [np.array([], int)])
            speech[s] = float(np.percentile(db[s][idx], 90)) if len(idx) else floor[s] + 30
        own = {s: (db[s] >= floor[s] + REL * (speech[s] - floor[s])) & (db[s] >= others[s] - XTALK) for s in db}
        n = 0
        for tr in ap.turns_of(words):
            for a, b in zip(tr, tr[1:]):
                if not a["sent_end"] or a["spk"] not in own:
                    continue
                i0, i1 = int(a["s"] / FRAME), min(L, int(b["t"] / FRAME) + 1)
                if i1 <= i0:
                    continue
                m = own[a["spk"]][i0:i1]
                best = longest_silence(m)
                best_s = longest_silence(smooth(m))
                same = a["seg"] is not None and b["seg"] is not None and a["seg"][:2] == b["seg"][:2]
                manual = (b["seg"][2] - a["seg"][3]) if (a["seg"] is not None and b["seg"] is not None and not same) else None
                fo.write(json.dumps(dict(kind="within_sent", meeting=mt, spk=a["spk"], ch=ch[a["spk"]], w0=round(a["s"], 3),
                                         w1=round(b["t"], 3), t=round(a["t"], 3), aligned=round(b["s"] - a["t"], 3),
                                         seg="same" if same else ("cross" if manual is not None else "unmapped"),
                                         manual=None if manual is None else round(manual, 3),
                                         vad=round(best * FRAME, 3), vad_s=round(best_s * FRAME, 3))) + "\n")
                n += 1
        ts = ap.turns_of(words)
        for j in range(len(ts) - 1):  # end_turn: neither the current nor the next speaker speaks on their own channel
            a, b = ts[j][-1], ts[j + 1][0]
            if a["spk"] not in own or b["spk"] not in own:
                continue
            i0, i1 = int(a["s"] / FRAME), min(L, int(b["t"] / FRAME) + 1)
            if i1 <= i0:
                continue
            both = own[a["spk"]][i0:i1] | own[b["spk"]][i0:i1]
            both_s = smooth(own[a["spk"]][i0:i1]) | smooth(own[b["spk"]][i0:i1])
            fo.write(json.dumps(dict(kind="end_turn", meeting=mt, spk=a["spk"], ch=ch[a["spk"]], spk2=b["spk"],
                                     ch2=ch[b["spk"]], w0=round(a["s"], 3), w1=round(b["t"], 3),
                                     aligned=round(b["s"] - a["t"], 3), vad=round(longest_silence(both) * FRAME, 3),
                                     vad_s=round(longest_silence(both_s) * FRAME, 3))) + "\n")
        tot += n
        print(f"{mt}: {n} boundaries; speakers {sorted(db)}; floor/speech dB " +
              ", ".join(f"{s} {floor[s]:.0f}/{speech[s]:.0f}" for s in sorted(db)), flush=True)
    fo.close()
    os.replace(out + ".tmp", out)
    print(f"total {tot} boundaries -> {out}")


if __name__ == "__main__":
    main()
