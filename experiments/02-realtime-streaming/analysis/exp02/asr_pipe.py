"""Run the P3v3 TTS, streaming ASR, calibration, and revision experiments."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import gzip
from hashlib import file_digest, sha256
from itertools import chain
import json
import os
from pathlib import Path
import random
import re
from statistics import mean
import sys
from time import perf_counter
import wave

import numpy as np

from analysis.exp02.asr_align import ALPHA, KEY_CLASSES, align, operations
from analysis.exp02.asr_backends import DEFAULT_TTS_WORKERS
from analysis.exp02.asr_wer import exclusion_reasons, tts_reference, word_error
from analysis.exp02.ood_common import read_rows, stable_seed, storage
from analysis.exp02.ood_asr import word_key
from rtstream.jsonl_io import open_jsonl
from rtstream.p2_build import IRRELEVANT


RATE = 16_000
VOICES = {
    "a": """af_alloy af_aoede af_bella af_heart af_jessica af_kore af_nicole af_nova af_river af_sarah af_sky
            am_adam am_echo am_eric am_fenrir am_liam am_michael am_onyx am_puck am_santa""".split(),
    "b": "bf_alice bf_emma bf_isabella bf_lily bm_daniel bm_fable bm_george bm_lewis".split(),
}
SEED = 20261130
MODELS = {"fastconformer": (0, 80, 480), "nemotron": (80,)}
BANDS = {"fastconformer": {"light": (0.02, 0.05), "medium": (0.05, 0.10), "heavy": (0.10, 0.15)},
         "nemotron": {"w05": (0.05, 0.05), "w10": (0.10, 0.10)}}
SNR_GRID = (-12, -6, 0, 6, 12, 18, 24, 30)
SMOKE_SIZE = 200
MIX = "runs/p2v2_sft_data/mix_20261128T112144Z/selection_ids.jsonl"
# The interrupted pre-metadata A2 job used these paths and options. Its command
# is preserved in code/jobs/p3v3_a2.sh and a2_job_20261130T210156Z.log.
LEGACY_A2 = "runs/p3v3/asr/a2_20261130T210156Z/train"
LEGACY_A2_INPUTS = {
    "items": ("runs/p3v3/asr/real_20261130T153808Z/items/train.jsonl",
              "45f5e756a5d2b51e47ac59b17caf46b36a831d395943bdc888f33282025438b6"),
    "calibration": ("runs/p3v3/asr/a0d_20261130T175626Z/calibration/calibration.json",
                    "8f5645a8ec41c3a53d1eb7605c249793f02cff5fccf0907610b85d37287a2025"),
    "models": ("models/p3v3_asr", "697d7c2121efc5c7834b5ebe88a398703f5a6003542afd9f6e8cc21a0b10b9c1"),
}
PARTITIONS = ("answer_noise", "key_rejected", "cant_tell_candidates")


def voice_split(seed=SEED):
    voices = sum(VOICES.values(), [])
    random.Random(seed).shuffle(voices)
    return dict(training=voices[:20], p3r=voices[20:])


def output_root():
    root = storage() / "runs/p3v3"
    output = Path(os.environ.get("SM_ASR_OUTPUT_ROOT", root / "asr")).absolute()
    if output == root or not output.is_relative_to(root):
        raise ValueError(f"SM_ASR_OUTPUT_ROOT must be beneath {root}")
    return output


def new_dir(path):
    path = Path(path).absolute()
    root = output_root().absolute()
    if path.resolve() != path or root.resolve() != root or not path.is_relative_to(root):
        raise ValueError(f"Output must be a directory under {root}")
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


@contextmanager
def row_writer(path, *, flush=False):
    with path.open("x", encoding="utf-8") as file:
        def emit(row):
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            if flush:
                file.flush()

        yield emit


def json_read(path):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def selected_speech(receipts):
    by_path = defaultdict(dict)
    for row in read_rows(receipts):
        if row["kind"] == "streaming":
            prov = row["provenance"]
            by_path[row["input"]][row["id"]] = (prov["round"], prov["cand"])
    # The cleaned episode's leading spec object contains all the source fields.
    # Decode that object alone to avoid parsing several GB of token/trace arrays.
    leading_spec = re.compile(r'\s*\{\s*"spec"\s*:\s*')
    decoder = json.JSONDecoder()
    for path, wanted in sorted(by_path.items()):
        opener = gzip.open(path, "rt") if path.endswith(".gz") else open_jsonl(path)
        with opener as lines:
            for line in lines:
                if not line.strip():
                    continue
                prefix = leading_spec.match(line)
                spec = decoder.raw_decode(line, prefix.end())[0] if prefix else json.loads(line)["spec"]
                sid = spec["id"]
                if wanted.get(sid) != (spec.get("round", 0), spec.get("cand", 0)):
                    continue
                del wanted[sid]
                if spec["kind"] == "speech":
                    yield spec
                if not wanted:
                    break
        if wanted:
            raise ValueError(f"{len(wanted)} selected specs missing from {path}, including {next(iter(wanted))}")


def stratified_sample(specs, n, seed):
    buckets = defaultdict(list)
    for spec in specs:
        buckets[spec["task"]].append(spec)
    if not 0 < n <= len(specs):
        raise ValueError(f"Cannot sample {n} from {len(specs)} specs")
    task_order = sorted(buckets, key=lambda k: (-(n * len(buckets[k]) % len(specs)), k))
    quotas = {k: n * len(buckets[k]) // len(specs) for k in task_order}
    for task in task_order[:n - sum(quotas.values())]:
        quotas[task] += 1
    rng = random.Random(seed)
    rows = [row for task in sorted(buckets)
            for row in rng.sample(sorted(buckets[task], key=lambda s: s["id"]), quotas[task])]
    rng.shuffle(rows)
    return rows


def prepare(receipts, out, count, seed):
    specs = list(selected_speech(receipts))
    if len({s["id"] for s in specs}) != len(specs):
        raise ValueError("Repeated spec IDs in training selection")
    smoke = stratified_sample(specs, SMOKE_SIZE, stable_seed(seed, "smoke"))
    smoke_ids = {s["id"] for s in smoke}
    train = stratified_sample([s for s in specs if s["id"] not in smoke_ids], count, stable_seed(seed, "train"))
    out = new_dir(out)
    # Allocate the three answer-noise bands according to their 20:13:5
    # shares. Key-span assessment identifies candidates for the can't-tell cell.
    labels = (["light"] * round(count * 20 / 38) + ["medium"] * round(count * 13 / 38))
    labels = (labels + ["heavy"] * count)[:count]
    random.Random(stable_seed(seed, "levels")).shuffle(labels)
    for tag, data, levels in (("smoke", smoke, ["medium"] * len(smoke)), ("train", train, labels)):
        with row_writer(out / f"{tag}.jsonl") as emit:
            for spec, level in zip(data, levels):
                constraints = list(spec.get("constraints") or [])
                if spec.get("event_pos") == "inside":
                    constraints.append({"text": spec["event_text"]})
                emit(dict(id=spec["id"], task=spec["task"], src=spec["src"], text=spec["text"],
                          constraints=constraints, level=level))
    write_json(out / "selection.json", dict(seed=seed, available_speech=len(specs), smoke=SMOKE_SIZE,
                                           train=count, train_levels=dict(Counter(labels)),
                                           smoke_tasks=dict(Counter(s["task"] for s in smoke)),
                                           train_tasks=dict(Counter(s["task"] for s in train))))


def checked_items(path):
    rows = read_rows(path)
    if not rows or len({r["id"] for r in rows}) != len(rows) or any(not isinstance(r["text"], str) for r in rows):
        raise ValueError("Items must have unique ids and string text")
    return rows


def item_rng(seed, item, purpose):
    return random.Random(stable_seed(seed, item["id"], purpose))


class MockTTS:
    def batch(self, inputs, *, item_ids=None):
        results = []
        for text, voice in inputs:
            rng = random.Random(stable_seed(text, voice))
            n = max(RATE // 2, RATE * len(text.split()) // 10)
            t = np.arange(n, dtype=np.float32) / RATE
            audio = (0.12 * np.sin(2 * np.pi * rng.randint(120, 340) * t) *
                     np.sin(np.pi * t / t[-1])).astype(np.float32)
            results.append(dict(audio=audio, spoken_form=text, phonemes=None, graphemes=text))
        return results


class MockASR:
    def __init__(self, name):
        self.name = name

    def decode(self, audio, *, lookahead=80, item, seed, snr_db):
        duration = len(audio) / RATE
        source = item["text"].split()
        rng = item_rng(seed, item, f"mock-errors-{self.name}")
        rate = max(0.015, 0.028 - lookahead / 72_000 + (22 - (30 if snr_db is None else snr_db)) * 0.004)
        if self.name == "nemotron":
            rate = max(0.013, rate - 0.008)
        hyp = []
        for word in source:
            score, draw = rng.random(), rng.random()
            if score >= rate:
                hyp.append(word)
            elif draw < 0.6:
                hyp.append("other" if word.casefold() != "other" else "another")
            elif draw < 0.8:
                hyp.extend((word, "uh"))
        words, updates = [], []
        chunk = (lookahead + 80) / 1000
        for i, word in enumerate(hyp):
            start = duration * i / len(hyp)
            end = duration * (i + 1) / len(hyp)
            commit = min(duration, (int(end / chunk) + 1) * chunk)
            words.append(dict(word=word, start_s=start, end_s=end, commit_s=commit))
            if updates and updates[-1]["time_s"] == commit:
                updates[-1]["words"].append(word)
            else:
                updates.append(dict(time_s=commit, words=[word]))
        if self.name == "whisper":
            return self.revise(words, duration)
        return dict(text=" ".join(hyp), words=words, committed=updates, timestamp_kind="mock")

    def revise(self, words, duration):
        updates = []
        prior_end, confirmed = 0, 0
        for t in np.linspace(0, duration, max(3, int(duration) + 1))[1:]:
            seen = sum(w["start_s"] < t for w in words)
            for word in words[confirmed:prior_end]:
                word["commit_s"] = float(t)
            confirmed = prior_end
            tail = [dict(w) for w in words[confirmed:seen]]
            if tail and (seen % 2 or not updates):
                tail[-1]["word"] = "uh" if tail[-1]["word"] != "uh" else "um"
                prior_end = seen - 1
            else:
                prior_end = seen
            updates.append(dict(time_s=float(t), confirmed_prefix=" ".join(w["word"] for w in words[:confirmed]),
                                unconfirmed_tail=" ".join(w["word"] for w in tail), tail_words=tail, final=False))
        for word in words[confirmed:]:
            word["commit_s"] = duration
        final = " ".join(w["word"] for w in words)
        updates.append(dict(time_s=duration, confirmed_prefix=final,
                            unconfirmed_tail="", tail_words=[], final=True))
        return dict(text=final, words=words, partials=updates, timestamp_kind="mock")


def backend(args, name):
    if args.mock:
        return MockTTS() if name == "tts" else MockASR(name)
    from analysis.exp02.asr_backends import Kokoro, Nemo, WhisperLocalAgreement

    root = args.models or (storage() / "models/p3v3_asr")
    if name == "tts":
        return Kokoro(root, args.device, getattr(args, "tts_workers", DEFAULT_TTS_WORKERS))
    if name == "whisper":
        return WhisperLocalAgreement(root, args.device)
    return Nemo(root, args.device, name)


def synthesise(tts, items, voice_set, seed):
    voices = voice_split(seed)[voice_set]
    assigned = [item_rng(seed, r, f"voice-{voice_set}").choice(voices) for r in items]
    results = tts.batch([(item["text"], voice) for item, voice in zip(items, assigned, strict=True)],
                        item_ids=[item["id"] for item in items])
    return [dict(result, voice=voice) for result, voice in zip(results, assigned, strict=True)]


def rms(x):
    return float(np.sqrt(np.mean(x ** 2, dtype=np.float64)))


def noise_components(item, audio, donors, seed):
    rng = np.random.default_rng(stable_seed(seed, item["id"], "acoustics"))
    speed = rng.uniform(0.9, 1.1)
    dry = np.interp(np.arange(0, len(audio), speed), np.arange(len(audio)), audio).astype(np.float32)
    wet = dry.copy()
    for ms, gain in ((17, 0.25), (43, 0.14), (89, 0.07)):
        delay = int(RATE * ms / 1000)
        wet[delay:] += gain * dry[:max(0, len(dry) - delay)]
    n = len(wet)
    spectrum = np.fft.rfft(rng.standard_normal(n))
    spectrum[0] = 0
    spectrum[1:] /= np.sqrt(np.arange(1, len(spectrum)))
    pink = np.fft.irfft(spectrum, n=n).astype(np.float32)
    babble = np.zeros(n, np.float32)
    for waveform in donors:
        start = rng.integers(len(waveform))
        clip = waveform[(np.arange(n) + start) % len(waveform)]
        babble += clip / max(rms(clip), 1e-8)
    pink /= max(rms(pink), 1e-8)
    babble /= max(rms(babble), 1e-8)
    mixed = 0.55 * pink + 0.85 * babble
    return wet, mixed * (rms(wet) / max(rms(mixed), 1e-8)), float(speed)


def mix_at(components, snr_db):
    signal, noise, _ = components
    audio = signal + (10 ** (-snr_db / 20)) * noise
    return audio / max(1.0, np.max(np.abs(audio)) / 0.98)


def audio_at(dry, snr_db, components):
    return dry if snr_db is None else mix_at(components, snr_db)


def donors_for(bank, i):
    donors = [bank[(i + shift) % len(bank)]["audio"] for shift in range(1, min(4, len(bank)))]
    return [audio for audio in donors if len(audio)]


def save_smoke_audio(items, args):
    if not 2 <= len(items) <= SMOKE_SIZE or (not args.mock and len(items) != SMOKE_SIZE):
        raise ValueError(f"The saved audio smoke requires {SMOKE_SIZE} items for the real backend")
    out = new_dir(args.out)
    tts = backend(args, "tts")
    with row_writer(out / "audio.jsonl") as emit:
        for first in range(0, len(items), args.batch_size):
            group = items[first:first + args.batch_size]
            for index, (item, result) in enumerate(zip(group, synthesise(tts, group, "training", args.seed)),
                                                   first):
                audio = result.pop("audio")
                # The downstream smoke stages all consume the same 16-bit PCM.
                filename = f"{index:03}.wav"
                with (out / filename).open("xb") as wav_file, wave.open(wav_file, "wb") as wav:
                    wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                    wav.writeframes(np.round(np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
                emit(dict(result, id=item["id"], text=item["text"], file=filename, mock=args.mock,
                          seed=args.seed, duration_s=len(audio) / RATE))


def load_smoke_audio(items, manifest, mock, seed):
    if len(items) > SMOKE_SIZE:
        raise ValueError("Saved audio can only be used for the smoke")
    paths = read_rows(manifest)
    if [(r["id"], r["text"]) for r in paths] != [(r["id"], r["text"]) for r in items]:
        raise ValueError("Smoke audio manifest does not match the items")
    bank = []
    for entry in paths:
        row = dict(entry)
        if row.pop("mock") != mock or row.pop("seed") != seed:
            raise ValueError("Smoke audio backend or seed mismatch")
        wav_path = Path(manifest).parent / row.pop("file")
        with wave.open(str(wav_path), "rb") as file:
            if (file.getnchannels(), file.getsampwidth(), file.getframerate()) != (1, 2, RATE):
                raise ValueError(f"Invalid smoke WAV {wav_path}")
            audio = np.frombuffer(file.readframes(file.getnframes()), "<i2").astype(np.float32) / 32767
        bank.append(dict(row, audio=audio))
    return bank


def aligned_row(row):
    hypothesis = row["hypothesis"]["text"] if row["hypothesis"] is not None else ""
    reasons = exclusion_reasons(row, hypothesis)
    if reasons:
        filtered = dict(row, exclusion_reasons=reasons, answer_eligible=False)
        filtered.pop("asr_noise", None)
        return filtered
    noise = dict(row.get("asr_noise", {}))
    # Older training manifests also used this field to record inline remarks.
    constraints = [c for c in row.get("constraints", ()) if c.get("id") or c.get("text") not in IRRELEVANT]
    noise.update(align(row["text"], hypothesis, constraints))
    noise.update(word_error(tts_reference(row), hypothesis))
    delay = item_rng(row["seed"], row, "arrival-delay").uniform(0.08, 1.0)
    return dict(row, asr_noise=dict(noise, level=row["level"], policy="protected", seed=row["seed"],
                                   delay_s=delay, norm=dict(casing="keep", punctuation="keep", numbers="keep")))


def snr_for(item, center, seed):
    return None if center is None else center + item_rng(seed, item, "snr").uniform(-0.5, 0.5)


def speech_metadata(sample):
    audio = sample["audio"]
    return dict(voice=sample["voice"], duration_s=len(audio) / RATE if np.any(audio) else 0,
                spoken_form=sample["spoken_form"], tts_graphemes=sample["graphemes"],
                tts_phonemes=sample["phonemes"])


def read_calibration(path, mock, seed):
    report = json_read(path)
    if report["mock"] != mock or report["seed"] != seed:
        raise ValueError("Calibration backend or seed mismatch")
    return report


def fitted_profiles(path, mock, seed):
    return read_calibration(path, mock, seed)["profiles"]


def training_profile(args):
    from analysis.exp02.asr_backends import Nemo

    root = args.models or storage() / "models/p3v3_asr"
    checkpoint = root / "fastconformer" / Nemo.CHECKPOINTS["fastconformer"]
    nemotron = root / "nemotron" / Nemo.CHECKPOINTS["nemotron"]
    model_paths = (root, root.resolve(), checkpoint.parent.resolve(), checkpoint.resolve())
    if (any(p.stem.casefold() in {"nemotron", nemotron.stem} for p in model_paths)
            or (nemotron.is_file() and (not checkpoint.is_file() or checkpoint.samefile(nemotron)))):
        raise ValueError("Training ASR requires FastConformer weights. Nemotron is eval-only for P3r.")

    calibration = read_calibration(args.calibration, args.mock, args.seed)
    profiles = calibration["profiles"]
    if "fastconformer" not in profiles:
        raise ValueError("Training ASR requires a FastConformer calibration profile. Nemotron is eval-only for P3r.")
    profile = profiles["fastconformer"]
    if not args.light_clean:
        return profile

    clean = next((cell["corpus_wer"] for cell in calibration.get("clean_measurements", {}).get("fastconformer", [])
                  if cell["lookahead_ms"] == 80 and cell["snr_db"] is None), None)
    if clean is None:
        raise ValueError("--light_clean requires a FastConformer clean 80 ms measurement from calibrate --clean.")
    return dict(profile, light={str(look): dict(snr_db=None, estimated_wer=clean, light_wer_source="clean_80ms")
                                for look in MODELS["fastconformer"]})


def transcribe(items, args, model, profile, *, start_at=0):
    """Yield aligned rows while holding only one synthesis batch (or the smoke bank)."""
    if len(items) < 2:
        raise ValueError("At least two items are needed to make cross-item babble")
    voice_set = "training" if model == "fastconformer" else "p3r"
    if args.audio_manifest and voice_set != "training":
        raise ValueError("Saved smoke audio uses only training voices")
    if start_at == len(items):
        return
    decoder = backend(args, model)
    bank = load_smoke_audio(items, args.audio_manifest, args.mock, args.seed) if args.audio_manifest else None
    tts = None if bank else backend(args, "tts")
    previous_audio = None
    for first in range(start_at, len(items), args.batch_size):
        group = items[first:first + args.batch_size]
        samples = bank[first:first + len(group)] if bank else synthesise(tts, group, voice_set, args.seed)
        for i, (item, sample) in enumerate(zip(group, samples, strict=True)):
            row = dict(item, seed=args.seed, model=model, backend="mock" if args.mock else "real",
                       voice_set=voice_set, **speech_metadata(sample), hypothesis=None)
            if reasons := exclusion_reasons(row):
                yield dict(row, exclusion_reasons=reasons)
                continue
            look = item_rng(args.seed, item, f"lookahead-{model}").choice(MODELS[model])
            cell = profile[item["level"]][str(look)]
            center = cell["snr_db"]
            snr = snr_for(item, center, args.seed)
            components = None
            speed = 1.0
            if snr is not None:
                donors = donors_for(bank, first + i) if bank else donors_for(samples, i)
                if not donors and previous_audio is None and first:
                    previous_audio = (bank[first - 1]["audio"] if bank else
                                      synthesise(tts, items[first - 1:first], voice_set, args.seed)[0]["audio"])
                if not donors and previous_audio is not None and len(previous_audio):
                    donors = [previous_audio]
                components = noise_components(item, sample["audio"], donors, args.seed)
                speed = components[2]
            audio = audio_at(sample["audio"], snr, components)
            hypothesis = decoder.decode(audio, lookahead=look, item=item, seed=args.seed, snr_db=snr)
            row.update(lookahead_ms=look, snr_db=snr, snr_db_center=center, speed=speed,
                       duration_s=len(audio) / RATE, hypothesis=hypothesis)
            if model == "fastconformer":
                noise = dict(level_wer_measured=cell.get("estimated_wer"), level_band_nominal=BANDS[model][item["level"]])
                if source := cell.get("light_wer_source"):
                    row.update(acoustics="clean")
                    noise.update(snr_db=snr, snr_db_center=center, acoustics="clean", light_wer_source=source)
                row["asr_noise"] = noise
            yield aligned_row(row)
        previous_audio = samples[-1]["audio"]


def confusion_table(rows):
    counts = Counter()
    for row in rows:
        if row.get("exclusion_reasons"):
            continue
        if (row["model"] != "fastconformer" or row["voice_set"] != "training"
                or row["voice"] not in voice_split(row["seed"])["training"]):
            raise ValueError("Confusions require training-voice FastConformer transcripts")
        for before, after in row["asr_noise"]["substitutions"]:
            if ALPHA.fullmatch(before) and ALPHA.fullmatch(after):
                counts[before, after] += 1
    table = defaultdict(list)
    ranked = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    for (before, after), count in ranked:
        table[before].append([after, count])
    return dict(table), [dict(before=old, after=new, count=n) for (old, new), n in ranked[:50]]


def wer_summary(noise):
    if not noise:
        return dict(items=0, mean_wer=None, corpus_wer=None)
    return dict(items=len(noise), mean_wer=mean(n["wer"] for n in noise),
                corpus_wer=sum(n["errors"] for n in noise) / max(1, sum(n["reference_words"] for n in noise)))


def hypothesis_center(row):
    if "snr_db_center" in row:
        return row["snr_db_center"]
    if row.get("snr_db") is None:
        return None
    # Legacy smoke rows stored only the realized SNR with seeded jitter.
    return round(row["snr_db"] - snr_for(row, 0, row["seed"]), 9)


def score_hypotheses(rows):
    scores, excluded = [], defaultdict(set)
    for row in rows:
        hypothesis = row.get("hypothesis")
        text = hypothesis["text"] if hypothesis is not None else ""
        model = row["model"]
        reasons = exclusion_reasons(row, text)
        excluded[model, row["id"]].update(reasons)
        score = dict(id=row["id"], model=model, lookahead_ms=row.get("lookahead_ms"),
                     snr_db=hypothesis_center(row), realized_snr_db=row.get("snr_db"),
                     has_hypothesis=hypothesis is not None)
        if hypothesis is not None and not reasons:
            score.update(word_error(tts_reference(row), text))
        scores.append(score)
    # A placeholder observed at one point disqualifies the item throughout
    # that model's sweep, so each of its cells uses the same reference set.
    for score in scores:
        if reasons := excluded[score["model"], score["id"]]:
            for field in ("wer", "errors", "reference_words"):
                score.pop(field, None)
            score["exclusion_reasons"] = sorted(reasons)
    return scores


def excluded_items(rows):
    by_id = defaultdict(set)
    for row in rows:
        if reasons := row.get("exclusion_reasons"):
            by_id[row["id"]].update(reasons)
    return [dict(id=item_id, reasons=sorted(reasons)) for item_id, reasons in sorted(by_id.items())]


def write_excluded(out, excluded):
    with row_writer(out / "excluded.jsonl") as emit:
        for row in excluded:
            emit(row)


def hypothesis_measurements(scores, *, by_lookahead):
    groups = defaultdict(list)
    for score in scores:
        if not score["has_hypothesis"] and score["snr_db"] is None and score["lookahead_ms"] is None:
            continue
        key = (score["model"], score["snr_db"], score["lookahead_ms"] if by_lookahead else None)
        values = groups[key]
        if "wer" in score:
            values.append(score)
    measurements = defaultdict(list)
    def cell_order(key):
        model, center, look = key
        return model, center is not None, center, look is not None, look

    for model, center, look in sorted(groups, key=cell_order):
        values = groups[model, center, look]
        cell = dict(snr_db=center, **wer_summary(values))
        if by_lookahead:
            cell["lookahead_ms"] = look
        measurements[model].append(cell)
    return dict(measurements)


def rescore(paths, out):
    scores = score_hypotheses(row for path in paths for row in read_rows(path))
    excluded = excluded_items(scores)
    report = dict(hypotheses=sum(row["has_hypothesis"] for row in scores),
                  excluded_items=len(excluded), by_snr=hypothesis_measurements(scores, by_lookahead=False),
                  by_lookahead=hypothesis_measurements(scores, by_lookahead=True))
    out = new_dir(out)
    with row_writer(out / "scores.jsonl") as emit:
        for row in scores:
            emit(row)
    write_excluded(out, excluded)
    write_json(out / "rescore.json", report)
    print(json.dumps(report, indent=2))


def calibration_hypotheses(items, bank, model, points, seed, mock, input_key, reused, make_decoder):
    decoder = None
    for i, item in enumerate(items):
        metadata = speech_metadata(bank[i]) if bank is not None else None
        excluded = metadata is not None and exclusion_reasons(metadata)
        parts = None
        audio = None
        previous_center = None
        for look, center in points:
            if (key := (item["id"], look, center)) in reused:
                yield reused[key], False
                continue
            snr = snr_for(item, center, seed)
            row = dict(id=item["id"], text=item["text"], model=model, seed=seed,
                       backend="mock" if mock else "real", input_key=input_key,
                       lookahead_ms=look, snr_db=snr, snr_db_center=center, **metadata,
                       hypothesis=None)
            if excluded:
                yield row, False
                continue
            if decoder is None:
                decoder = make_decoder()
            if audio is None or center != previous_center:
                if center is not None and parts is None:
                    parts = noise_components(item, bank[i]["audio"], donors_for(bank, i), seed)
                audio = audio_at(bank[i]["audio"], snr, parts)
            previous_center = center
            hyp = decoder.decode(audio, lookahead=look, item=item, seed=seed, snr_db=snr)
            yield dict(row, hypothesis=dict(text=hyp["text"])), True


def calibration_key(items, args, model, manifest_hash):
    inputs = [(row["id"], row["text"]) for row in items]
    return f"{stable_seed('calibration-v1', model, args.seed, args.mock, manifest_hash, inputs):016x}"


def calibration_reuse(directory, by_id, args, keys):
    reused = defaultdict(dict)
    if directory is None:
        return reused
    grid = directory / "hypotheses.jsonl"
    if grid.is_file():
        with grid.open(encoding="utf-8") as file:
            # Writers flush complete records. A process interruption may leave
            # a final fragment, which can be decoded again.
            rows = [json.loads(line) for line in file if line.strip() and line.endswith("\n")]
    elif (directory / "transcripts.jsonl").is_file():
        manifest = directory.parent / "audio/audio.jsonl"
        if args.audio_manifest is None or manifest.resolve() != args.audio_manifest.resolve():
            raise ValueError("Reusing smoke transcripts requires their original audio manifest")
        rows = []
        for row in read_rows(directory / "transcripts.jsonl"):
            item = by_id.get(row["id"])
            if (row.get("model") != "fastconformer" or row.get("voice_set") != "training"
                    or item is None or row["text"] != item["text"] or row.get("hypothesis") is None
                    or row["seed"] != args.seed or row["backend"] != ("mock" if args.mock else "real")):
                continue
            center = hypothesis_center(row)
            if (center is None and row.get("acoustics") != "clean"
                    or row["snr_db"] != snr_for(item, center, args.seed)):
                continue
            fields = ("id", "text", "model", "backend", "seed", "lookahead_ms", "snr_db",
                      "voice", "duration_s", "spoken_form", "tts_graphemes", "tts_phonemes")
            rows.append(dict({field: row[field] for field in fields}, snr_db_center=center,
                             input_key=keys["fastconformer"], hypothesis=dict(text=row["hypothesis"]["text"])))
    else:
        raise ValueError(f"No calibration hypotheses or smoke transcripts in {directory}")
    for row in rows:
        model = row["model"]
        if row["input_key"] != keys.get(model):
            continue
        key = row["id"], row["lookahead_ms"], hypothesis_center(row)
        if key in reused[model]:
            raise ValueError(f"Duplicate cached hypothesis for {model} {key}")
        reused[model][key] = row
    return reused


def monotonic_wer(options, metric="mean_wer"):
    """Pool adjacent SNR cells until estimated WER is nonincreasing."""
    blocks = []
    for cell in options:
        weight = cell["items"]
        blocks.append((cell[metric] * weight, weight, 1))
        while len(blocks) > 1:
            a, b = blocks[-2:]
            if a[0] / a[1] >= b[0] / b[1]:
                break
            blocks[-2:] = [tuple(x + y for x, y in zip(a, b))]
    return [total / weight for total, weight, size in blocks for _ in range(size)]


def fit_profile(cells, model, *, bands=None, metric="mean_wer"):
    bands = BANDS[model] if bands is None else bands
    fitted = {level: {} for level in bands}
    for look in MODELS[model]:
        options = sorted((c for c in cells if c["lookahead_ms"] == look and c["items"]),
                         key=lambda c: c["snr_db"])
        if not options:
            raise ValueError(f"No eligible calibration speech for {model} at {look} ms")
        snrs = [c["snr_db"] for c in options]
        wers = monotonic_wer(options, metric)
        for level, (low, high) in bands.items():
            mid = (low + high) / 2
            snr = float(np.interp(mid, wers[::-1], snrs[::-1]))
            estimate = float(np.interp(snr, snrs, wers))
            fitted[level][str(look)] = dict(snr_db=snr, estimated_wer=estimate, target=[low, high],
                                            within_band=low - 1e-9 <= estimate <= high + 1e-9,
                                            target_bracketed=wers[-1] <= mid <= wers[0])
    return fitted


def calibrate(items, args):
    if len(items) < 2 or len(items) > SMOKE_SIZE or (not args.mock and len(items) != SMOKE_SIZE):
        raise ValueError(f"Calibration requires a {SMOKE_SIZE}-item smoke")
    manifest_hash = sha256(args.audio_manifest.read_bytes()).hexdigest()
    keys = {model: calibration_key(items, args, model, manifest_hash if model == "fastconformer" else None)
            for model in MODELS}
    reused = calibration_reuse(args.reuse, {item["id"]: item for item in items}, args, keys)
    out = new_dir(args.out)
    profiles, measurements, clean, elapsed, counts = {}, {}, {}, {}, {}
    records = []
    with row_writer(out / "hypotheses.jsonl", flush=True) as emit:
        for model in MODELS:
            points = [(look, center) for center in args.snr_grid for look in MODELS[model]]
            if args.clean:
                points.append((80, None))
            requested = {(item["id"], look, center) for item in items for look, center in points}
            cached = reused[model]
            bank = None
            if requested - cached.keys():
                if model == "fastconformer":
                    bank = load_smoke_audio(items, args.audio_manifest, args.mock, args.seed)
                else:
                    tts = backend(args, "tts")
                    bank = [sample for i in range(0, len(items), args.batch_size)
                            for sample in synthesise(tts, items[i:i + args.batch_size], "p3r", args.seed)]
                    del tts
            start = perf_counter()
            decoded = 0
            for row, did_decode in calibration_hypotheses(
                    items, bank, model, points, args.seed, args.mock, keys[model], cached,
                    lambda: backend(args, model)):
                emit(row)
                records.append(row)
                decoded += did_decode
            counts[model] = dict(decoded=decoded, reused=sum(cached[key]["hypothesis"] is not None
                                                           for key in requested & cached.keys()))
            elapsed[model] = perf_counter() - start
            del bank
    scores = score_hypotheses(records)
    excluded = excluded_items(scores)
    write_excluded(out, excluded)
    for model, cells in hypothesis_measurements(scores, by_lookahead=True).items():
        measurements[model] = [cell for cell in cells if cell["snr_db"] is not None]
        clean[model] = [cell for cell in cells if cell["snr_db"] is None]
        profiles[model] = fit_profile(measurements[model], model)
    report = dict(items=len(items), mock=args.mock, seed=args.seed, snr_jitter_db=0.5, profiles=profiles,
                  measurements=measurements, clean_measurements=clean, decode_wall_s=elapsed,
                  hypotheses=counts, excluded_items=len(excluded))
    write_json(out / "calibration.json", report)
    print(json.dumps(profiles, indent=2))


def percentile(values, q):
    return float(np.quantile(values, q)) if values else None


def revision_metrics(hypotheses):
    count = updated = comparisons = 0
    latencies, distances = [], []
    for hyp in hypotheses:
        final = hyp["words"]
        count += len(final)
        latencies.extend(max(0.0, w["commit_s"] - w["end_s"]) for w in final)
        changed = set()
        for update in hyp["partials"]:
            tail = update["tail_words"]
            if not tail:
                continue
            prefix = len(update["confirmed_prefix"].split())
            horizon = max(w["end_s"] for w in tail)
            # Compare only audio the partial attempted to transcribe. Use the
            # final word midpoint to allow small changes in timestamp alignment.
            expected = [w for w in final[prefix:] if (w["start_s"] + w["end_s"]) / 2 <= horizon]
            before = [word_key(w["word"]) for w in expected]
            after = [word_key(w["word"]) for w in tail]
            path = operations(before, after)
            differences = [(kind, i) for kind, i, _ in path if kind != "match"]
            comparisons += 1
            if differences:
                distances.append(len(differences))
            changed.update(prefix + i for kind, i in differences if kind in {"substitution", "deletion"})
        updated += len(changed)
    return dict(confirmed_words=count, words_revised=updated,
                revised_word_share=updated / count if count else None,
                mean_revision_distance=mean(distances) if distances else 0.0,
                compared_updates=comparisons, revising_updates=len(distances),
                confirmation_latency_s=dict(p50=percentile(latencies, .5), p90=percentile(latencies, .9)))


def revisions(items, args):
    if len(items) < 2 or len(items) > SMOKE_SIZE or (not args.mock and len(items) != SMOKE_SIZE):
        raise ValueError(f"Revisions require a {SMOKE_SIZE}-item smoke")
    bank = load_smoke_audio(items, args.audio_manifest, args.mock, args.seed)
    profile = fitted_profiles(args.calibration, args.mock, args.seed)["fastconformer"]
    center = profile["medium"]["80"]["snr_db"]
    out = new_dir(args.out)
    decoder = backend(args, "whisper")
    start = perf_counter()
    records, excluded = [], []
    with row_writer(out / "partials.jsonl") as emit:
        for i, (item, sample) in enumerate(zip(items, bank, strict=True)):
            if args.limit is not None and len(records) == args.limit:
                break
            row = dict(id=item["id"], seed=args.seed, model="whisper", **speech_metadata(sample))
            if reasons := exclusion_reasons(row):
                excluded.append(dict(id=item["id"], reasons=reasons))
                continue
            snr = snr_for(item, center, args.seed)
            audio = mix_at(noise_components(item, sample["audio"], donors_for(bank, i), args.seed), snr)
            hyp = decoder.decode(audio, item=item, seed=args.seed, snr_db=snr)
            reasons = exclusion_reasons(row, hyp["text"])
            emit(dict(row, snr_db=snr, snr_db_center=center, hypothesis=hyp, exclusion_reasons=reasons))
            if reasons:
                excluded.append(dict(id=item["id"], reasons=reasons))
                continue
            records.append(hyp)
    write_excluded(out, excluded)
    report = dict(items=len(records), excluded_items=len(excluded), mock=args.mock, seed=args.seed,
                  snr_db_center=center,
                  decode_wall_s=perf_counter() - start, **revision_metrics(records))
    write_json(out / "revisions.json", report)
    print(json.dumps(report, indent=2))


def report_run(rows, profile):
    levels = defaultdict(list)
    for row in rows:
        levels[row["level"]].append(row["asr_noise"])
    report = {}
    for level, all_rows in sorted(levels.items()):
        noises = [noise for noise in all_rows if noise is not None]
        rejected = sum(n["key_changed"] for n in noises)
        summary = dict(**wer_summary(noises), transcripts=len(all_rows), excluded_items=len(all_rows) - len(noises),
                       key_changed=rejected, key_rejected=rejected,
                       key_garbled=sum(n["key_garbled"] for n in noises),
                       cant_tell_candidates=sum(n["key_garbled"] and not n["key_changed"] for n in noises),
                       answer_eligible=sum(not (n["key_changed"] or n["key_garbled"]) for n in noises),
                       class_counts=class_counts(noises),
                       level_wer_measured={look: cell.get("estimated_wer") for look, cell in profile[level].items()},
                       level_band_nominal=BANDS["fastconformer"][level])
        if noises and (source := noises[0].get("light_wer_source")):
            summary["light_wer_source"] = source
        report[level] = summary
    return report


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def input_identity(path, files=None):
    checksum = digest(path) if files is None else sha256(json.dumps(
        {name: digest(path / name) for name in sorted(files)}, sort_keys=True).encode()).hexdigest()
    return dict(path=str(path.resolve()), sha256=checksum)


def asr_inputs(args):
    from analysis.exp02.asr_backends import Nemo

    root = args.models or storage() / "models/p3v3_asr"
    model_files = [f"fastconformer/{Nemo.CHECKPOINTS['fastconformer']}", "kokoro/config.json", "kokoro/kokoro-v1_0.pth"]
    model_files.extend(f"kokoro/voices/{voice}.pt" for voice in sum(VOICES.values(), []))
    models = dict(path=str(root.resolve()), sha256=None) if args.mock else input_identity(root, model_files)
    audio = None
    if path := args.audio_manifest:
        audio = input_identity(path)
        audio["wavs"] = {r["file"]: digest(path.parent / r["file"]) for r in read_rows(path)}
    return dict(items=input_identity(args.items), calibration=input_identity(args.calibration), models=models,
                seed=args.seed, mock=args.mock, device=args.device, batch_size=args.batch_size,
                light_clean=args.light_clean, audio_manifest=audio)


def stored_asr_inputs(directory):
    if (path := directory / "run.json").is_file():
        return json_read(path).get("inputs")
    if directory.resolve() == (storage() / LEGACY_A2).resolve():
        return dict(**{key: dict(path=str((storage() / path).resolve()), sha256=checksum)
                       for key, (path, checksum) in LEGACY_A2_INPUTS.items()},
                    seed=SEED, mock=False, device="cuda", batch_size=16, light_clean=True, audio_manifest=None)
    return None


def interrupted_rows(path):
    with path.open("rb") as file:
        rows = []
        for line in file:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except (json.JSONDecodeError, UnicodeDecodeError):
                # The last write of an interrupted run may be a partial record.
                if line.endswith(b"\n"):
                    raise
        return rows


def read_asr_rows(directory):
    rows = interrupted_rows(directory / "transcripts.jsonl")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{directory} has duplicate transcript IDs")
    by_id = {r["id"]: r for r in rows}
    seen = set()
    for partition in PARTITIONS:
        path = directory / f"{partition}.jsonl"
        if not path.is_file():
            continue
        for assignment in interrupted_rows(path):
            item_id = assignment["id"]
            if item_id in seen or by_id.get(item_id, {}).get("asr_noise") != assignment["asr_noise"]:
                raise ValueError(f"{path} does not match stored transcript for {item_id}")
            seen.add(item_id)
    if (path := directory / "excluded.jsonl").is_file():
        for excluded in interrupted_rows(path):
            item_id = excluded["id"]
            if by_id.get(item_id, {}).get("exclusion_reasons") != excluded["reasons"]:
                raise ValueError(f"{path} does not match stored transcript for {item_id}")
    return rows


def resume_rows(directory, settings, items):
    prior = stored_asr_inputs(directory)
    if prior is None:
        raise ValueError("Cannot resume without recorded ASR inputs in run.json")
    if mismatch := [key for key, value in settings.items() if prior.get(key) != value]:
        raise ValueError(f"Resume inputs mismatch: {', '.join(mismatch)}")
    rows = read_asr_rows(directory)
    if len(rows) > len(items) or any(
        any(row.get(k) != v for k, v in item.items()) for row, item in zip(rows, items)
    ):
        raise ValueError("Resume transcripts must be a contiguous prefix of the original items in manifest order")
    first = len(rows)
    if first < len(items) and first % settings["batch_size"]:
        raise ValueError(f"Cannot resume at item index {first}: expected an original batch boundary "
                         f"(batch size {settings['batch_size']})")
    return rows


def assignment_partition(noise):
    if noise["key_changed"]:
        return "key_rejected"
    if noise["key_garbled"]:
        return "cant_tell_candidates"
    return "answer_noise"


def write_asr_rows(out, rows, carried):
    audio_seconds, summary_rows, excluded = 0.0, [], []
    decoded = 0
    with (row_writer(out / "transcripts.jsonl", flush=True) as emit,
          row_writer(out / "answer_noise.jsonl", flush=True) as answer,
          row_writer(out / "key_rejected.jsonl", flush=True) as rejected,
          row_writer(out / "cant_tell_candidates.jsonl", flush=True) as cant_tell):
        writers = dict(zip(PARTITIONS, (answer, rejected, cant_tell), strict=True))
        for i, row in enumerate(rows):
            decoded += i >= carried and row["hypothesis"] is not None
            if reasons := row.get("exclusion_reasons"):
                excluded.append(dict(id=row["id"], reasons=reasons))
                emit(dict(row, answer_eligible=False))
                summary_rows.append(dict(level=row["level"], asr_noise=None))
                continue
            audio_seconds += row["duration_s"]
            noise = row["asr_noise"]
            partition = assignment_partition(noise)
            emit(dict(row, answer_eligible=partition == "answer_noise"))
            writers[partition](dict(id=row["id"], task=row.get("task"), asr_noise=noise))
            summary_rows.append(dict(level=row["level"], asr_noise=noise))
    write_excluded(out, excluded)
    return audio_seconds, summary_rows, excluded, decoded


def run_asr(items, args):
    if args.resume and args.out.resolve().is_relative_to(args.resume.resolve()):
        raise ValueError("Output must be outside the resume directory")
    if args.resume:
        settings = asr_inputs(args)
        carried = resume_rows(args.resume, settings, items)
        profile = training_profile(args)
    else:
        profile = training_profile(args)
        settings = asr_inputs(args)
        carried = []
    out = new_dir(args.out)
    report = dict(mock=args.mock, seed=args.seed, items=len(items), inputs=settings, tts_workers=args.tts_workers)
    if args.resume:
        report["resume_from"] = str(args.resume.resolve())
    write_json(out / "run.json", report)
    start = perf_counter()
    fresh = transcribe(items, args, "fastconformer", profile, start_at=len(carried))
    audio_seconds, summary_rows, excluded, decoded = write_asr_rows(
        out, chain(map(aligned_row, carried), fresh), len(carried))
    report.update(carried=len(carried), decoded=decoded,
                  excluded_items=len(excluded), audio_seconds=audio_seconds, wall_seconds=perf_counter() - start,
                  levels=report_run(summary_rows, profile))
    write_json(out / "run.json.tmp", report)
    (out / "run.json.tmp").replace(out / "run.json")
    print(json.dumps(report, indent=2))


def partition_counts(rows):
    counts = defaultdict(Counter)
    labels = {"answer_noise": "answer_eligible", "key_rejected": "key_rejected",
              "cant_tell_candidates": "cant_tell_candidates"}
    for row in rows:
        level = counts[row["level"]]
        if noise := row.get("asr_noise"):
            level[labels[assignment_partition(noise)]] += 1
    return {level: {label: cell[label] for label in labels.values()} for level, cell in sorted(counts.items())}


def class_counts(noises):
    spans, rows = Counter(), Counter()
    for noise in noises:
        counts = Counter(span["key_class"] for field in ("key_spans", "non_key_spans") for span in noise[field])
        spans.update(counts)
        rows.update(counts.keys())
    return {key: dict(spans=spans[key], rows=rows[key]) for key in KEY_CLASSES}


def rescore_keys(directory, output):
    if output.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Output must be outside the input directory")
    rows = read_asr_rows(directory)
    rescored = list(map(aligned_row, rows))
    out = new_dir(output)
    _, summary, excluded, _ = write_asr_rows(out, rescored, len(rows))
    levels = defaultdict(list)
    for row in summary:
        cell = levels[row["level"]]
        if row["asr_noise"] is not None:
            cell.append(row["asr_noise"])
    report = dict(items=len(rows), excluded_items=len(excluded),
                  before=partition_counts(rows), after=partition_counts(rescored),
                  class_counts=dict(total=class_counts(chain.from_iterable(levels.values())),
                                    by_level={level: class_counts(cell) for level, cell in sorted(levels.items())}))
    write_json(out / "rescore_keys.json", report)
    print(json.dumps(report, indent=2))


def add_backend_arguments(parser):
    parser.add_argument("--mock", action="store_true", help="Run deterministic fake models without model packages.")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=16, help="Number of items held in one synthesis batch.")
    parser.add_argument("--tts_workers", type=positive_int, default=DEFAULT_TTS_WORKERS,
                        help="Kokoro GPU workers. Use 1 for serial synthesis on the default stream.")
    parser.add_argument("--audio-manifest", type=Path, help="Read the saved WAVs from the TTS smoke.")


def add_io_arguments(parser, *, items=False, calibration=False):
    parser.add_argument("--out", type=Path, required=True, help="A new directory beneath the ASR output root.")
    if items:
        parser.add_argument("--items", type=Path, required=True)
    if calibration:
        parser.add_argument("--calibration", type=Path, required=True)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:2] == ["asr", "rescore-keys"]:
        argv = argv[1:]
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Sample speech from the frozen mix export.")
    add_io_arguments(prep)
    prep.add_argument("--receipts", type=Path)
    prep.add_argument("--count", type=int, default=3700)
    prep.add_argument("--seed", type=int, default=SEED)
    for command in ("tts", "asr", "calibrate", "revisions"):
        sub = commands.add_parser(command)
        add_io_arguments(sub, items=True, calibration=command in {"asr", "revisions"})
        add_backend_arguments(sub)
        if command == "asr":
            sub.epilog = "Use 'asr rescore-keys --dir DIR --out NEW' to rescore stored hypotheses on CPU."
            sub.add_argument("--light_clean", action="store_true", help="Decode light items on dry TTS audio.")
            sub.add_argument("--resume", type=Path, help="Reuse hypotheses from a previous ASR output directory.")
        if command == "calibrate":
            sub.add_argument("--snr-grid", type=float, nargs="+", default=SNR_GRID)
            sub.add_argument("--reuse", type=Path, help="Read hypotheses from this calibration or smoke ASR directory.")
            sub.add_argument("--clean", action="store_true", help="Also decode dry audio at 80 ms for both models.")
        if command == "revisions":
            sub.add_argument("--limit", type=int, help="Stop after this many eligible items, in manifest order.")
    rescoring = commands.add_parser("rescore", help="Score stored JSONL hypotheses without synthesis or decoding.")
    add_io_arguments(rescoring)
    rescoring.add_argument("--hypotheses", type=Path, nargs="+", required=True)
    keys = commands.add_parser("rescore-keys", help="Recompute key spans and partitions from stored transcripts.")
    add_io_arguments(keys)
    keys.add_argument("--dir", type=Path, required=True)
    for command in ("align", "confusions"):
        sub = commands.add_parser(command)
        add_io_arguments(sub)
        sub.add_argument("--transcripts", type=Path, required=True)
        sub.add_argument("--mock", action="store_true", help="Require input from the mock models.")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args.receipts or storage() / MIX, args.out, args.count, args.seed)
        return
    if args.command == "rescore":
        rescore(args.hypotheses, args.out)
        return
    if args.command == "rescore-keys":
        rescore_keys(args.dir, args.out)
        return
    if args.command in {"align", "confusions"}:
        rows = read_rows(args.transcripts)
        if args.mock and any(row["backend"] != "mock" for row in rows):
            parser.error("--mock requires mock transcripts")
        out = new_dir(args.out)
        if args.command == "align":
            with row_writer(out / "transcripts.jsonl") as emit:
                for row in rows:
                    emit(aligned_row(row))
        else:
            table, top = confusion_table(rows)
            write_json(out / "confusions.json", table)
            write_json(out / "top50.json", top)
            for row in top:
                print(row["before"], "→", row["after"], row["count"])
        return
    if args.batch_size < 2:
        parser.error("--batch-size must be at least 2")
    if args.command in {"calibrate", "revisions"} and not args.audio_manifest:
        parser.error("--audio-manifest is required")
    if args.command == "calibrate" and (len(set(args.snr_grid)) != len(args.snr_grid)
                                         or not np.isfinite(args.snr_grid).all()):
        parser.error("--snr-grid must contain distinct finite SNRs")
    if args.command == "revisions" and args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    items = checked_items(args.items)
    handlers = dict(tts=save_smoke_audio, asr=run_asr, calibrate=calibrate, revisions=revisions)
    handlers[args.command](items, args)


if __name__ == "__main__":
    main()
