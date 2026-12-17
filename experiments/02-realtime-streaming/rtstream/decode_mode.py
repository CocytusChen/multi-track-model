"""Write-once mode receipts for native checkpoint reads and R1 streams."""

import json
import os
from pathlib import Path
import sys


def requested_mode():
    mode = "exact_r" if os.environ.get("RT_EXACT_R") == "1" else "legacy"
    draw = os.environ.get("RT_CONTENT_DRAW", "topk_redraw")
    if draw not in ("topk_redraw", "full"):
        raise ValueError(f"Unknown RT_CONTENT_DRAW {draw!r}")
    return mode + "_full" if draw == "full" else mode


def retention_run(run):
    # Keep the relative layout and the judge program (whose hash is in the receipts) unchanged.
    mode = requested_mode()
    if mode == "legacy":
        return run
    return run / ("exact" if mode == "exact_r" else mode)


def check_mode(path, recorded):
    if recorded != requested_mode():
        raise ValueError(f"Decode mode mismatch at {path}: found {recorded!r}, requested {requested_mode()!r}. "
                         "Use a fresh destination.")


def check_stamp(path):
    if path.exists():
        stamp = path.read_text().rstrip()
        check_mode(path, next((m for m in ("exact_r_full", "legacy_full", "exact_r")
                               if stamp.endswith(" " + m)), "legacy"))


def check_read(root, *, retention=False, create=False):
    """Check all earlier receipts before starting even the first missing suite."""
    marker = root / "decode_mode"
    if root.is_symlink() or marker.is_symlink() or (retention and root.parent.is_symlink()):
        raise ValueError(f"Refusing a linked decode destination at {root}")
    if retention:
        for suite in ("ifeval", "math500"):
            dest = root / suite
            if dest.is_symlink() or (dest / "dump").is_symlink():
                raise ValueError(f"Refusing a linked stream destination at {dest}")
            check_stamp(dest / "DONE")
        judge = root.parent / "judge"
        if judge.is_symlink():
            raise ValueError(f"Refusing a linked judge destination at {judge}")
        check_stamp(judge / "stream_math500.DONE")
    else:
        if (root / "eval").is_symlink():
            raise ValueError(f"Refusing a linked eval directory at {root}")
        prediction = root / "prediction.json"
        if prediction.exists():
            check_mode(prediction, json.loads(prediction.read_text()).get("decode", "legacy"))
        for done in root.glob("eval/*/*/summary_*.json.DONE"):
            check_stamp(done)
    if marker.exists():
        check_mode(marker, marker.read_text().strip())
        return
    # Historical reads have no mode file. Never adopt their contents into an exact read.
    if root.exists() and any(p.name not in ("job.log", "elapsed_s") for p in root.iterdir()):
        if retention or not (root / "prediction.json").exists():
            check_mode(root, "legacy")
    if create and (not retention or requested_mode() != "legacy"):
        root.mkdir(parents=True, exist_ok=True)
        with marker.open("x") as f:
            f.write(requested_mode() + "\n")


if __name__ == "__main__":
    action, directory = sys.argv[1:]
    try:
        if action == "read":
            check_read(Path(directory), create=True)
        else:
            run = retention_run(Path(directory))
            check_read(run / "stream", retention=True, create=action == "stream")
            print(run)
    except (ValueError, OSError) as exc:
        sys.exit(f"Refusing {action}: {exc}")
