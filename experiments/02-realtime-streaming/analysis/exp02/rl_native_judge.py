"""One checkpoint per invocation. 'judge' needs the vLLM environment, 'analyze' is CPU-only."""
import argparse
import json
from pathlib import Path
from statistics import mean


def analyze(items, verdicts):
    if not items or len({x["id"] for x in items}) != len(items):
        raise ValueError("Empty or duplicate judge input")
    for item, row in zip(items, verdicts, strict=True):
        if any(row[k] != v for k, v in item.items()) or row["judge_verdict"] not in (
                "CORRECT", "INCORRECT", "NO_ANSWER"):
            raise ValueError(f"Mismatched or unparsed verdict for {item['id']}")
    def metrics(subset):
        hits = [v for v in subset if v["judge_verdict"] == "CORRECT"]
        return dict(n=len(subset), disagreement=mean((v["judge_verdict"] == "CORRECT") != v["scorer"]
                                                    for v in subset),
                    recall=mean(v["scorer"] for v in hits) if hits else None)
    return dict(metrics(verdicts), by_task={k: metrics([r for r in verdicts if r["task"] == k])
                                           for k in sorted({v["task"] for v in verdicts})})


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("judge", "analyze"))
    ap.add_argument("directory", type=Path)
    args = ap.parse_args()
    items = load(args.directory / "questions.jsonl")
    path = args.directory / "verdicts.jsonl"
    if args.phase == "judge":
        from analysis.exp02.retention_r1_judge import evaluate

        with path.open("x") as f:
            results, meta = evaluate(items, max_model_len=16384)
            for row in results:
                print(json.dumps(row), file=f)
        (args.directory / "judge.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(analyze(items, load(path)), indent=2))
