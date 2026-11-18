"""Stage C SFT mixes (docs/method.md):
  sa_c1   b2p's mix + question-first traces at about 10% (up to round(0.1 * 8451 / 0.9) = 939; all kept if fewer)
  sa_c12  sa_c1's mix + the 600 C2 multi-round general traces
The question-first traces are the same in both cells, so the SFT pair isolates the C2 data.
Usage: python -m turnstream.data.stage_c.mixes   writes data/sa/coldstart_c1_mix.jsonl, coldstart_c12_mix.jsonl and their stats
"""

from __future__ import annotations

import collections
import json
import os
import random
from turnstream.paths import ROOT, hf_kw, lazy

S = ROOT  # $TURNSTREAM_ROOT, resolved when used (turnstream.paths)
D_SA = lazy("data", "sa")


def main():
    b2 = [l for l in open(f"{D_SA}/coldstart_b2p_mix.jsonl")]
    qf = [json.loads(l) for l in open(f"{D_SA}/qfirst_traces.jsonl")]
    c2 = [l for l in open(f"{D_SA}/c2_traces.jsonl")]
    n_q = min(len(qf), round(0.1 * len(b2) / 0.9))
    rng = random.Random(0)
    by = collections.defaultdict(list)
    for d in qf:
        by[d["source"]["dataset"]].append(d)
    for v in by.values():
        rng.shuffle(v)
    pick, i = [], 0  # round-robin over the sources, so a shortfall is spread evenly
    while len(pick) < n_q:
        for k in sorted(by):
            if i < len(by[k]) and len(pick) < n_q:
                pick.append(by[k][i])
        i += 1
    qlines = [json.dumps(d) + "\n" for d in pick]
    for name, parts in (("c1", (b2, qlines)), ("c12", (b2, qlines, c2))):
        out = f"{D_SA}/coldstart_{name}_mix.jsonl"
        with open(out, "w") as f:
            for part in parts:
                f.writelines(part)
        n = sum(len(p) for p in parts)
        st = dict(n=n, b2p=len(b2), qfirst=len(qlines), c2=len(c2) if name == "c12" else 0,
                  share_qfirst=round(len(qlines) / n, 3), share_c2=round(len(c2) / n, 3) if name == "c12" else 0.0,
                  qfirst_by_source=dict(collections.Counter(d["source"]["dataset"] for d in pick)))
        json.dump(st, open(out.replace(".jsonl", ".stats.json"), "w"), indent=1)
        print(name, json.dumps(st))


LATE = dict(share=0.5, lo=3, hi=8)


def build_b():
    """Stage C (B) mixes: sa_c1b / sa_c12b = sa_c1 / sa_c12 with the tick index "[pause k]" in every
    trace (source.pause_index) and late answers for the traces whose end is marked only by silence (question-first and
    C2: pause_render.late = LATE). Writes coldstart_c1b_mix.jsonl and coldstart_c12b_mix.jsonl."""
    for name in ("c1", "c12"):
        out = f"{D_SA}/coldstart_{name}b_mix.jsonl"
        st = collections.Counter()
        with open(out, "w") as f:
            for l in open(f"{D_SA}/coldstart_{name}_mix.jsonl"):
                d = json.loads(l)
                src = d["source"]
                src["pause_index"] = True
                if src.get("form") in ("question_first", "multi_round_general"):
                    src["pause_render"] = dict(src["pause_render"], late=LATE)
                    st["late"] += 1
                st["n"] += 1
                f.write(json.dumps(d) + "\n")
        json.dump(dict(st, late_cfg=LATE), open(out.replace(".jsonl", ".stats.json"), "w"), indent=1)
        print(name + "b", dict(st))


def build_t():
    """Stage C c1t: sa_c1b with text-like within-material pauses for the question-first traces
    (pause_render.within_text; P(>= 1 tick) 0.2, at most 2 ticks). End pauses, answer ticks (late answers) and every
    other trace (AMI pauses) as in c1b. Writes coldstart_c1t_mix.jsonl."""
    out = f"{D_SA}/coldstart_c1t_mix.jsonl"
    st = collections.Counter()
    with open(out, "w") as f:
        for l in open(f"{D_SA}/coldstart_c1b_mix.jsonl"):
            d = json.loads(l)
            src = d["source"]
            if src.get("form") == "question_first":
                src["pause_render"] = dict(src["pause_render"], within_text=True)
                st["within_text"] += 1
            st["n"] += 1
            f.write(json.dumps(d) + "\n")
    json.dump(dict(st), open(out.replace(".jsonl", ".stats.json"), "w"), indent=1)
    print("c1t", dict(st))


def build_bi():
    """Stage C c1bi (after the think-gate finding): sa_c1b with pause_render.think_at_input for the
    question-first traces. The end sentence round keeps its think (with [wait]) and only the reply moves to the answer
    tick (empty think there), so an empty think at the end round no longer marks the end (future information).
    Writes coldstart_c1bi_mix.jsonl."""
    out = f"{D_SA}/coldstart_c1bi_mix.jsonl"
    st = collections.Counter()
    with open(out, "w") as f:
        for l in open(f"{D_SA}/coldstart_c1b_mix.jsonl"):
            d = json.loads(l)
            src = d["source"]
            if src.get("form") == "question_first":
                src["pause_render"] = dict(src["pause_render"], think_at_input=True)
                st["think_at_input"] += 1
            st["n"] += 1
            f.write(json.dumps(d) + "\n")
    json.dump(dict(st), open(out.replace(".jsonl", ".stats.json"), "w"), indent=1)
    print("c1bi", dict(st))


def _with_tai(base: str, name: str, pick) -> None:
    """Copy coldstart_<base>_mix.jsonl to coldstart_<name>_mix.jsonl with pause_render.think_at_input on the traces
    that pick(source) selects (Stage C: no empty-think end-round marker on non-recognisable types)."""
    out = f"{D_SA}/coldstart_{name}_mix.jsonl"
    st = collections.Counter()
    with open(out, "w") as f:
        for l in open(f"{D_SA}/coldstart_{base}_mix.jsonl"):
            d = json.loads(l)
            src = d["source"]
            if src.get("pause_render") and pick(src):
                src["pause_render"] = dict(src["pause_render"], think_at_input=True)
                st["think_at_input:" + (src.get("form") or "-")] += 1
            st["n"] += 1
            f.write(json.dumps(d) + "\n")
    json.dump(dict(st), open(out.replace(".jsonl", ".stats.json"), "w"), indent=1)
    print(name, dict(st))


def non_recognisable(src: dict) -> bool:
    """Multi-sentence traces whose completion cannot be told from the content: question-first, C2 multi-round
    general, and the Stage A/B multi-round Dolly general traces (form multi_round). Math and events (GSM8K-based)
    and one-round traces are left as they are."""
    form = src.get("form")
    return form in ("question_first", "multi_round_general") or (form == "multi_round" and "dolly" in (src.get("dataset") or ""))


def build_c12bi():
    """sa_c12bi: c12b + think_at_input on every non-recognisable multi-sentence type."""
    _with_tai("c12b", "c12bi", non_recognisable)


THETA_D = 0.8
RECOVER = dict(share=0.25, lo=1, hi=5)


def class_rates(mix: str, tok_dir: str, seed: int = 3) -> dict:
    """Per-class end rates from the rendered mix (one render per trace; Stage C c12di).
    - content-complete (math, events, one-round): pi_cc = share of traces with no further user text after the
      completing round (the end-of-turn rate at a boundary whose content completes the question);
    - non-recognisable (question-first, C2, multi-round general): pi_nr = traces / sentence boundaries up to the end
      (one end per n sentences; the content does not tell which boundary)."""
    import re

    from transformers import AutoTokenizer

    from turnstream.arrival import Arrival
    from turnstream.render.core import Tok
    from turnstream.render.event import render_event
    from turnstream.trace import Trace
    tok = Tok(AutoTokenizer.from_pretrained(tok_dir, **hf_kw(tok_dir)))
    P = re.compile(r"^\[pause( \d+)?\]$")
    c = collections.Counter()
    for l in open(f"{D_SA}/coldstart_{mix}_mix.jsonl"):
        d = json.loads(l)
        src = d["source"]
        if not src.get("pause_render"):
            continue
        R = render_event(Trace.from_dict(d), tok, arrival=Arrival(seed=seed)).meta["rounds"]
        ans = next(i for i, r in enumerate(R) if r["out"].replace("[wait]", "").strip())
        text = [i for i, r in enumerate(R) if not P.match(r["user"].strip())]
        e = max(i for i in text if i <= ans)
        if non_recognisable(src):
            c["nr_traces"] += 1
            c["nr_sentences"] += sum(1 for i in text if i <= e)
        else:
            c["cc_traces"] += 1
            c["cc_more"] += any(i > e for i in text)
    return dict(c, pi_nr=c["nr_traces"] / c["nr_sentences"], pi_cc=1 - c["cc_more"] / c["cc_traces"])


def build_c12di(tok_dir: str, uncapped: bool = False, name: str = "c12di"):
    """sa_c12di (docs/method.md): the audited c12bi mix with a deterministic answer tick.
    k_c = the first tick with P(done | class c, silent k ticks) = pi_c / (pi_c + (1 - pi_c) S(k)) >= THETA_D, S the
    renderer's own within-pause survival (AMI, truncated at kmax; text-like reported for reference). jitter 0, no
    late answers. Recovery: RECOVER share of the non-recognisable (silence-ended) traces answer at k + U{1..5}, with
    the ticks from k on loss-masked. False-end settings unchanged."""
    from turnstream.pauses import PauseModel, k_threshold, rendered_ami_survival, text_survival
    pm = PauseModel()
    r = class_rates("c12bi", tok_dir)
    s_ami = pm.survival if uncapped else (lambda k: rendered_ami_survival(pm, k))  # option b: uncapped, as the eval
    ks = {cl: {"ami": k_threshold(pi, THETA_D, s_ami),
               "text": k_threshold(pi, THETA_D, text_survival)} for cl, pi in (("cc", r["pi_cc"]), ("nr", r["pi_nr"]))}
    out = f"{D_SA}/coldstart_{name}_mix.jsonl"
    st = collections.Counter()
    with open(out, "w") as f:
        for l in open(f"{D_SA}/coldstart_c12bi_mix.jsonl"):
            d = json.loads(l)
            src = d["source"]
            pr = src.get("pause_render")
            if pr:
                nr = non_recognisable(src)
                pr = {k: v for k, v in pr.items() if k != "late"}
                pr.update(kstar=ks["nr" if nr else "cc"]["ami"], jitter=0)
                if uncapped:
                    pr["within_uncapped"] = True
                if nr:
                    pr["recover"] = RECOVER
                src["pause_render"] = pr
                st["nr" if nr else "cc"] += 1
            st["n"] += 1
            f.write(json.dumps(d) + "\n")
    stats = dict(st, theta=THETA_D, rates=r, k=ks, recover=RECOVER, within_uncapped=uncapped,
                 note="training renders use AMI pauses only (as c12bi); k['*']['text'] is the rule's value under "
                      "text-like pauses, for reference")
    json.dump(stats, open(out.replace(".jsonl", ".stats.json"), "w"), indent=1)
    print(name, json.dumps(stats))


def build_c1di(src: str = "c12diu", name: str = "c1diu"):
    """sa_c1di: the c12di recipe without C2, i.e. coldstart_c12diu minus the C2 traces (form
    multi_round_general). Nothing else changes (k_cc 1, k_nr 16, recovery, uncapped pauses): the causal test of C2 for
    the GSM8K default_p loss."""
    out = f"{D_SA}/coldstart_{name}_mix.jsonl"
    st = collections.Counter()
    with open(out, "w") as f:
        for l in open(f"{D_SA}/coldstart_{src}_mix.jsonl"):
            d = json.loads(l)
            if (d.get("source") or {}).get("form") == "multi_round_general":
                st["dropped_c2"] += 1
                continue
            st["n"] += 1
            f.write(l)
    from turnstream.pauses import PMF_NAME
    json.dump(dict(st, src=src, pmf=PMF_NAME), open(out.replace(".jsonl", ".stats.json"), "w"), indent=1)
    print(name, dict(st))


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["c1di"]:
        build_c1di()
    elif sys.argv[1:2] == ["c1dv"]:  # c1dv TOKENIZER_DIR (Stage C vad2; run with TURNSTREAM_PAUSE_PMF=vad2):
        # the c1di recipe with the vad2 pmf: c12di's builder (uncapped) -> c12dvu, then minus C2 -> c1dvu
        from turnstream.pauses import PMF_NAME
        assert PMF_NAME == "vad2", "run with TURNSTREAM_PAUSE_PMF=vad2"
        build_c12di(sys.argv[2], uncapped=True, name="c12dvu")
        build_c1di("c12dvu", "c1dvu")
    elif sys.argv[1:2] == ["c12di"]:  # c12di TOKENIZER_DIR [uncapped NAME]
        build_c12di(sys.argv[2], uncapped=sys.argv[3:4] == ["uncapped"], name=(sys.argv[4:5] or ["c12di"])[0])
    else:
        {"b": build_b, "t": build_t, "bi": build_bi, "c12bi": build_c12bi}.get((sys.argv[1:] or [""])[0], main)()
