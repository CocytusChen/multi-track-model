#!/usr/bin/env python3
"""Rebuild the offline release mix and its B3 trainer report."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.data import assemble_mix_exp02 as codec
from smodel.joint_head_checkin import accounting
from smodel.joint_head_native import position_digest


def build_released_mix(upload: Path, out: Path) -> dict:
    if out.resolve().is_relative_to(upload.resolve()):
        raise ValueError("Put the assembled mix outside the upload folder")
    manifests = upload / codec.MANIFESTS
    meta = codec.read_json(manifests / "export_meta.json")
    report = codec.read_json(manifests / "b3_final.report.json")
    if report["data_sha256"] != meta["original_mix_sha256"]:
        raise ValueError("Shipped B3 report differs from the original mix pin")

    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as directory:
        stage = Path(directory)
        mix = stage / "mix.jsonl.gz"
        result = codec.assemble(upload, mix)
        batches = list(codec.read_jsonl(mix))
        report.update(
            data_sha256=result["sha256"],
            micro_batches=len(batches),
            positions_sha256=position_digest(batches),
            accounting=accounting(batches),
            released_from=dict(
                original_mix_sha256=meta["original_mix_sha256"],
                reduced_mix_sha256=result["sha256"],
                dropped_rows=meta["dropped_rows"],
            ),
        )
        (stage / "mix.sha256").write_text(f"{result['sha256']}  {mix.name}\n", encoding="utf-8")
        (stage / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for name in (mix.name, "mix.sha256", "report.json"):
            (stage / name).replace(out / name)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upload", type=Path)
    parser.add_argument("out", type=Path, help="trainer mix directory, typically under runs/timing/build3/released_mix")
    args = parser.parse_args()
    print(codec.compact(build_released_mix(args.upload, args.out)))


if __name__ == "__main__":
    main()
