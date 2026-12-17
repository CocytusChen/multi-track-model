"""Source x task prior audit (after the Dolly eval v2 no-reply finding). CPU only.

Training (the arm S export's base streaming source episodes), per task x source x input form:
  p_end_after_request  share with no appended constraint sentence (the input ends right after the first complete
                       request; non-Dolly tasks carry no appended sentences, so 1.0 by construction)
  pause_before_cont_s  for episodes with a continuation: the gap from the request's last unit (arrival) to the next
                       unit's onset (p50 / p99 / max)
  end_unpunctuated     share whose last main unit is not sentence-final
  teacher silence      seconds from the main end T to the teacher's first opening (p50 / p99 / max), the share over
                       5 s, and the share with no opening at all (with the silence until the episode end)
Eval sets, per set x task x form: the k = 0 share (Dolly), end_unpunctuated (rendered units), and the item source.
Flags: a training source whose P(end after request) differs from its task's pooled value by >= 0.2; an eval set whose
k = 0 share differs from the training value of the eval items' own source by >= 0.2.
Usage: RT_V3=1 RT_V4=1 RT_V46=1 RT_SENT=punkt PYTHONPATH=. python -m analysis.exp02.prior_audit --out OUT.json
"""
from rtstream import paths as rtpaths

import argparse
import json
import os
import statistics as st
from collections import defaultdict
from pathlib import Path

R = 50.0
R_ID = 151670


def q(values, p):
    if not values:
        return None
    s = sorted(values)
    return round(s[min(len(s) - 1, int(p * (len(s) - 1)))], 2)


def src_of(spec):
    s = str(spec.get("src") or "")
    return s.split("/")[0] if s else "?"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from analysis.exp02 import rl_eot_calibration as cal
    from analysis.exp02.early_position import boundaries_of, norm
    from rtstream.arrival import sentence_final

    S = Path(rtpaths.root()) / "runs"
    wanted, tasks, _branches, _chat = cal.episode_sources(S / "p3v3/mix_v3/final/arm_S/train.jsonl")
    acc = defaultdict(lambda: defaultdict(list))
    for sid, ep, _ in cal.selected_episodes(wanted):
        sp = ep["spec"]
        task = tasks[sid]
        key = (task, src_of(sp), sp.get("kind"))
        d = acc[key]
        k = len(sp.get("constraints") or [])
        d["k"].append(k)
        units = [u[1] for u in sp.get("units") or []]
        main = sorted((x for x in ep["arrivals"] if x[1] == 0), key=lambda x: x[0])
        if units and len(units) == len(main):
            d["unpunct"].append(not sentence_final(units[-1]))
            if task == "dolly" and k >= 1:
                req = boundaries_of(sp)[0]
                cum = 0
                for i, u in enumerate(units):
                    cum = len(norm(" ".join(units[: i + 1])))
                    if cum >= req - 2:
                        break
                if i + 1 < len(main):
                    nxt = main[i + 1]
                    onset = nxt[4] if len(nxt) > 4 and nxt[4] is not None else nxt[0]
                    d["pause"].append((onset - main[i][0]) / R)
        T = cal.main_end(ep)
        opens = [c for c, t, role in zip(ep["clock_at"], ep["ids"], ep["roles"]) if role == "model" and t == R_ID]
        if T is not None:
            if opens:
                d["silence"].append((opens[0] - T) / R)
            else:
                d["noreply_silence"].append((max(ep["clock_at"]) - T) / R)
    train = {}
    pooled_task = defaultdict(lambda: [0, 0])
    for (task, src, kind), d in acc.items():
        n = len(d["k"])
        k0 = sum(1 for k in d["k"] if k == 0)
        pooled_task[task][0] += k0
        pooled_task[task][1] += n
        sil = d["silence"]
        train[f"{task}|{src}|{kind}"] = dict(
            n=n, p_end_after_request=round(k0 / n, 3),
            k_dist={str(k): sum(1 for x in d["k"] if x == k) for k in range(4)},
            pause_before_cont_s=dict(n=len(d["pause"]), p50=q(d["pause"], .5), p99=q(d["pause"], .99),
                                     max=round(max(d["pause"]), 2) if d["pause"] else None),
            end_unpunctuated=round(sum(d["unpunct"]) / len(d["unpunct"]), 3) if d["unpunct"] else None,
            teacher_silence_s=dict(n=len(sil), p50=q(sil, .5), p99=q(sil, .99), max=round(max(sil), 2) if sil else None,
                                   share_over_5s=round(sum(x > 5 for x in sil) / len(sil), 4) if sil else None),
            no_reply=dict(share=round(len(d["noreply_silence"]) / n, 3), n=len(d["noreply_silence"]),
                          silence_p50=q(d["noreply_silence"], .5)))
    pooled = {t: round(v[0] / v[1], 3) for t, v in pooled_task.items()}
    flags = [dict(key=k, p=v["p_end_after_request"], pooled=pooled[k.split("|")[0]], n=v["n"])
             for k, v in train.items() if abs(v["p_end_after_request"] - pooled[k.split("|")[0]]) >= 0.2 and v["n"] >= 50]

    # eval sets
    from transformers import AutoTokenizer
    from rtstream.format import Ids, extend_tokenizer
    from rtstream.p2_build import episode
    from rtstream.stable_tok import StableTokenizer
    tok = extend_tokenizer(AutoTokenizer.from_pretrained(S / "rt_base_markers"))
    I, stok = Ids.of(tok), StableTokenizer(tok)
    sets = {"v1 (eval_specs)": S / "rt_p3/eval_specs/specs.jsonl", "dolly_v2": S / "dolly_v2/specs/specs.jsonl",
            "p1": S / "rt_p3/ood_probes/p1_release/specs_null_p1.jsonl", "ami": S / "p3v3/ami_heldout/specs_null_ami.jsonl",
            "resp_heldout": S / "p3v3/resp_heldout/specs_resp_heldout_all.jsonl",
            "null_heldout": S / "rt_p3/null_remarks_checked/specs_null_heldout.jsonl"}
    evals = {}
    for name, path in sets.items():
        if not path.exists():
            evals[name] = "missing"
            continue
        groups = defaultdict(lambda: defaultdict(list))
        for line in open(path):
            sp = json.loads(line)
            g = groups[(sp["task"], sp.get("kind"), src_of(sp))]
            g["k"].append(len(sp.get("constraints") or []))
            if sp.get("kind") == "speech":
                try:
                    units = [u[1] for u in episode(sp, tok, I, stok).spec["units"]]
                    g["unpunct"].append(not sentence_final(units[-1]) if units else None)
                except Exception as exc:          # noqa: BLE001  (report, do not stop the audit)
                    g["render_errors"].append(type(exc).__name__)
        evals[name] = {f"{t}|{kind}|{src}": dict(
            n=len(g["k"]), k0_share=round(sum(1 for k in g["k"] if k == 0) / len(g["k"]), 3),
            end_unpunctuated=round(sum(1 for x in g["unpunct"] if x) / len(g["unpunct"]), 3) if g["unpunct"] else None,
            render_errors=len(g["render_errors"])) for (t, kind, src), g in groups.items()}
    eval_flags = []
    for name, groups in evals.items():
        if not isinstance(groups, dict):
            continue
        for gkey, v in groups.items():
            task, kind, src = gkey.split("|")
            tkey = f"{task}|{src}|{kind}"
            if tkey in train and abs(v["k0_share"] - train[tkey]["p_end_after_request"]) >= 0.2:
                eval_flags.append(dict(eval=name, group=gkey, eval_k0=v["k0_share"],
                                       train_same_source=train[tkey]["p_end_after_request"]))
    out = dict(train=train, pooled_p_end_after_request=pooled, train_flags=flags, evals=evals, eval_flags=eval_flags)
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(dict(pooled=pooled, train_flags=flags, eval_flags=eval_flags), indent=1))


if __name__ == "__main__":
    main()
