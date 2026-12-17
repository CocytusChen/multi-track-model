"""Prepare the B3 end save for R1 and reproduce its published retention table."""

from rtstream import paths as rtpaths

import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess

from rtstream.checkpoint import checkpoint_options, check_rope_theta

THETA = 1_000_000
WEIGHTS = "model.safetensors"
RELEASE_MODELS = ("base", "S", "BT", "W2", "A_rqb", "N1c", "N1d160", "B3_final")
RELEASE_CHAT_JUDGED = ("base", "S", "N1c", "B3_final")
RELEASE_COLUMNS = (
    ("chat", "ifeval", "prompt_level_strict_acc", "chat IFEval"),
    ("chat", "math500", "acc", "chat MATH500 boxed"),
    ("chat", "math500", "judge_acc", "chat MATH500 judge"),
    ("stream", "ifeval", "strict", "stream IFEval strict"),
    ("stream", "ifeval", "empty", "stream IFEval empty"),
    ("stream", "ifeval", "pre_end", "stream IFEval premature"),
    ("stream", "math500", "acc", "stream MATH500 judge"),
    ("stream", "math500", "within_1s", "stream MATH500 open <=1 s"),
    ("stream", "math500", "pre_end", "stream MATH500 premature"),
)


def release_row(model, scores):
    row = [model]
    for mode, suite, metric, _ in RELEASE_COLUMNS:
        if ((mode == "stream" and model == "base") or (mode == "chat" and model == "N1d160")
                or (metric == "judge_acc" and model not in RELEASE_CHAT_JUDGED)):
            row.append("—")
            continue
        try:
            pct = scores[mode][suite][metric]["pct"]
        except KeyError as exc:
            raise ValueError(f"{model}: missing saved {mode} {suite} {metric}") from exc
        row.append(f"{pct:.1f}")
    return "| " + " | ".join(row) + " |"


def release_launch(launch):
    """Read the recorded start and successful end of the historical GPU chain."""
    log = (launch / "r1b3.log").read_text()
    start, = re.findall(r"^(\S+) start GPU chain$", log, re.M)
    end, = re.findall(r"^(\S+) GPU chain rc=0$", log, re.M)
    start, end = datetime.fromisoformat(start), datetime.fromisoformat(end)
    script = (launch / "run_r1b3.sh").read_text()
    budget, = re.findall(r"^\s*timeout -k \d+s (\d+)s bash -c", script, re.M)
    gpu, = re.findall(r"gpujob3\.sh r1b3_\$\{ph\} (\d+) bash", script)
    hours = (end - start).total_seconds() / 3600
    return start, end, hours, gpu, int(budget) / 3600


def release_markdown(storage, root, models):
    """Render the published layout from completed scores, receipts and launch records."""
    rows = [release_row(model, models[model]) for model in RELEASE_MODELS]
    run = root / "B3_final"
    receipt = json.loads((run / "model_receipt.json").read_text())
    theta = f"{receipt['effective_rope_theta']:.0e}".replace("e+0", "e")
    truncated = json.loads((run / "chat/B3_final.score.json").read_text())["truncated_pct"]
    start, end, hours, gpu, budget = release_launch(storage / "runs/timing/build3/train_launch")
    b3 = models["B3_final"]
    chat_ifeval = b3["chat"]["ifeval"]["think_unclosed"]
    chat_math = b3["chat"]["math500"]["think_unclosed"]
    stream_math = b3["stream"]["math500"]
    stream_n = stream_math["acc"]["n"]
    p = stream_math["acc"]["count"] / stream_n
    margin = 1.96 * 100 * math.sqrt(p * (1 - p) / stream_n)
    n1c = models["N1c"]["chat"]
    bt = models["BT"]["chat"]
    base = models["base"]["chat"]
    return "\n".join([
        f"# R1 MATH500/IFEval chat + stream, B3_final (measured only; {start.day} {start:%b %Y})",
        f"Snapshot {receipt['snapshot_commit'][:7]}. Receipt: {run.relative_to(storage)}/"
        f"model_receipt.json (weights sha256 {receipt['model_sha256'][:8]}..., "
        f"effective rope_theta {theta}).",
        f"GPU chain {start:%H:%M:%S}-{end:%H:%M:%S} UTC on GPU {gpu} = {hours:.2f} GPU-h (ceiling {budget:g}). "
        "Judge: local Qwen3-8B (no paid API).",
        f"Chat: IFEval {chat_ifeval['n']} + MATH500 {chat_math['n']}, think mode. "
        f"Stream: plain legacy native tsample, seed 0, tau 1.0; IFEval {b3['stream']['ifeval']['strict']['n']}, "
        f"MATH500 {stream_n}.",
        "Other rows are the existing R1 outputs (runs/retention/r1/<model>/...), not rerun; N1d160 is stream-only.",
        "",
        "| model | " + " | ".join(label for _, _, _, label in RELEASE_COLUMNS) + " |",
        "|---" * (len(RELEASE_COLUMNS) + 1) + "|",
        *rows,
        "",
        "Chat artefacts (think_unclosed empties, as in every fine-tuned model): "
        f"B3_final IFEval {chat_ifeval['count']}/{chat_ifeval['n']} ({chat_ifeval['pct']:.1f}%; "
        f"N1c {n1c['ifeval']['think_unclosed']['pct']:.1f}, BT {bt['ifeval']['think_unclosed']['pct']:.1f}), "
        f"MATH500 {chat_math['count']}/{chat_math['n']} "
        f"(BT {bt['math500']['think_unclosed']['count']}, N1c {n1c['math500']['think_unclosed']['count']});",
        f"MATH500 accuracy on non-empty replies {b3['chat']['math500']['acc_artefact_free']['pct']:.1f}% "
        f"(BT {bt['math500']['acc_artefact_free']['pct']:.1f}, N1c {n1c['math500']['acc_artefact_free']['pct']:.1f}, "
        f"base about {base['math500']['acc_artefact_free']['pct']:.0f}). "
        f"Truncated: MATH500 {truncated['math500']:.1f}%, IFEval {truncated['ifeval']:.1f}%.",
        f"Stream MATH500 judge: {stream_math['acc']['count']}/{stream_n}, {stream_math['judge_no_answer']} no-answer; "
        f"n = {stream_n}, so +/- about {margin:.1f} pt (95%).",
        "",
    ])


def prepare(model, view):
    """vLLM also opens the tokenizer internally, so both JSON fixes go in the view."""
    options = {name: checkpoint_options(model, tokenizer=name == "tokenizer_config.json")
               for name in ("config.json", "tokenizer_config.json")}
    for name in (*options, WEIGHTS, "tokenizer.json", "chat_template.jinja"):
        if not (model / name).is_file() or not (model / name).stat().st_size:
            raise ValueError(f"Missing checkpoint file {model / name}")
    view.mkdir()
    for source in model.iterdir():
        if overrides := options.get(source.name):
            saved = json.loads(source.read_text())
            (view / source.name).write_text(json.dumps({**saved, **overrides}) + "\n")
        elif source.is_file():
            (view / source.name).symlink_to(source)


def effective_rope(path):
    from vllm.transformers_utils.config import get_config

    config = get_config(path, trust_remote_code=False)
    check_rope_theta(path, config)
    params = getattr(config, "rope_parameters", None) or {}
    theta = params.get("rope_theta", getattr(config, "rope_theta", None))
    legacy = getattr(config, "rope_theta", theta)
    if config.model_type != "qwen3" or theta != THETA or legacy != THETA:
        raise ValueError(f"{path}: expected Qwen3 effective rope_theta={THETA}, found {theta} (legacy {legacy})")
    return theta


def check_inputs(phase, view):
    storage = Path(rtpaths.root())
    markers = storage / "runs/rt_base_markers/tokenizer.json"
    if phase in ("stream", "stream-score", "judge") and not markers.is_file():
        raise ValueError(f"Missing R1 stream tokenizer {markers}")
    if phase in ("chat", "chat-score"):
        from smodel.eval.stream_ifeval import IFEVAL

        if not Path(IFEVAL).is_file():
            raise ValueError(f"Missing IFEval data {IFEVAL}")
    if phase in ("chat", "stream"):
        from transformers import AutoTokenizer

        AutoTokenizer.from_pretrained(view, local_files_only=True)
    if phase in ("judge", "judge-chat"):
        from rtstream.p3_final_specs import T8

        judge = Path(rtpaths.model_snapshot(T8))
        if not (judge / "model.safetensors.index.json").is_file() or not (judge / "tokenizer.json").is_file():
            raise ValueError(f"Missing local Qwen3-8B judge files in {judge}")
        print(f"judge_model={T8} effective_rope_theta={effective_rope(judge):.0f}")


def snapshot_commit():
    stamp = Path("COMMIT")
    commit = (stamp.read_text().strip() if stamp.is_file()
              else subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    if not re.fullmatch(r"[a-f0-9]{40}", commit):
        raise ValueError(f"Expected a full snapshot commit, found {commit!r}")
    return commit


def record(path, data, staged, *, create):
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
        staged.write_text(json.dumps(data, indent=2) + "\n")
        try:
            path.hardlink_to(staged)
        except FileExistsError:
            pass
    if path.is_symlink() or not path.is_file() or json.loads(path.read_text()) != data:
        raise ValueError(f"Missing or mismatched B3 checkpoint receipt at {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("chat", "stream", "chat-score", "stream-score", "judge", "judge-chat"))
    parser.add_argument("model", type=Path)
    parser.add_argument("view", type=Path)
    parser.add_argument("receipt", type=Path, nargs="?")
    args = parser.parse_args()
    try:
        model = args.model.resolve(strict=True)
        prepare(model, args.view)
        theta = effective_rope(args.view)
        check_inputs(args.phase, args.view)
        with (model / WEIGHTS).open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        data = dict(model=str(model), model_sha256=digest, effective_rope_theta=theta,
                    snapshot_commit=snapshot_commit())
        if args.receipt:
            record(args.receipt, data, args.view.parent / "model_receipt.json",
                   create=args.phase in ("chat", "stream"))
        print(json.dumps(data))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"Refusing B3_final: {exc}\n")


if __name__ == "__main__":
    main()
