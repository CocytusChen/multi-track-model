"""Turn-state judgement design statistics. CPU only.

For the base streaming episodes of an export (joined to their source episodes as rl_eot_calibration does), find the
segment boundaries where the model would write a turn-state token (<ts_cont> / <ts_end>):
  (a) thought end:  a model action token ([t], [sleep], [sleep k], [r]) right after a thinking token;
  (b) wake:         a model action token after a sleep, with environment tokens (wake or arrival) since that sleep.
Reply state follows EpisodeMachine: [r] opens a reply; [/], [t] and any sleep close it. Actions inside a reply are not
boundaries. Other action positions (first action, after [/], after an empty [t]) are counted as 'other'.
Label: <ts_end> if the boundary clock >= T (the main input's last arrival), else <ts_cont>.
Ambiguous (pre-end only): the last arrived main unit ends a sentence or request (unit text ends in. ? ! after
stripping quotes / brackets) and the next main unit's onset comes >= theta s after that arrival; reported for
theta 0.3 / 0.5 / 0.8.
Also: where every [r] (opening) falls (boundary type a / b / other), boundaries per episode and the added clock time
(each written token is one decode step = 0.02 s).
Usage: python -m analysis.exp02.turnstate_stats --export EXPORT/train.jsonl --out OUT.json [--limit N]
"""
import argparse
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

from analysis.exp02 import rl_eot_calibration as cal
from rtstream.arrival import sentence_final

R = 50.0
T_ID, R_ID, SLEEP_ID, END_ID = 151669, 151670, 151671, 151681
SLEEPS = {SLEEP_ID, *range(151672, 151681)}
ACTIONS = {T_ID, R_ID, *SLEEPS}
THETAS = (0.3, 0.5, 0.8)


def boundaries(ep):
    """Yield (index, type, clock, token) for every action token outside a reply."""
    ids, roles, clocks, kinds = ep["ids"], ep["roles"], ep["clock_at"], ep["kinds"]
    in_reply = False
    prev_model = None            # 'think' | 'action' | 'end' | None
    slept = False                # last model action was a sleep
    env_since = False            # env tokens since the last model token
    for i, (tid, role) in enumerate(zip(ids, roles)):
        if role != "model":
            env_since = True
            continue
        if tid in ACTIONS and not in_reply:
            if prev_model == "think":
                typ = "a_thought_end"
            elif slept and env_since:
                typ = "b_wake"
            elif prev_model == "end":
                typ = "other_after_reply"
            elif prev_model is None:
                typ = "other_first"
            else:
                typ = "other"
            yield i, typ, clocks[i], tid
        # update reply state (EpisodeMachine.on_model)
        if tid == R_ID:
            in_reply = True
        elif tid == END_ID or tid == T_ID or tid in SLEEPS:
            in_reply = False
        slept = tid in SLEEPS if tid in ACTIONS or tid == END_ID else slept
        prev_model = ("action" if tid in ACTIONS else "end" if tid == END_ID
                      else "think" if kinds[i] == "think" else "other_tok")
        env_since = False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    wanted, tasks, branches, chat = cal.episode_sources(a.export)
    per_task = defaultdict(lambda: dict(episodes=0, bnd=Counter(), labels=Counter(), amb=Counter(), per_ep=[],
                                        opens=Counter(), unit_final_share=[], pre_end_weighted=Counter()))
    n = 0
    for sid, ep, reply_tokens in cal.selected_episodes(wanted):
        task = tasks[sid]
        s = per_task[task]
        T = cal.main_end(ep)
        arr = sorted((x for x in ep["arrivals"] if x[1] == 0), key=lambda x: x[0])
        units = ep["spec"].get("units") or []
        final = [sentence_final(u[1]) for u in units] if len(units) == len(arr) else None
        if final is not None:
            s["unit_final_share"].append(sum(final) / max(1, len(final)))
        s["episodes"] += 1
        k = 0
        for i, typ, clock, tid in boundaries(ep):
            if tid == R_ID:
                s["opens"][typ] += 1
            if not typ.startswith(("a_", "b_")):
                s["bnd"][typ] += 1
                continue
            k += 1
            s["bnd"][typ] += 1
            end = T is not None and clock >= T
            s["labels"]["end" if end else "cont"] += 1
            if not end and final is not None:
                last = max((j for j, x in enumerate(arr) if x[0] <= clock), default=None)
                if last is not None and last + 1 < len(arr) and final[last]:
                    gap = (arr[last + 1][4] - arr[last][0]) / R
                    for th in THETAS:
                        if gap >= th:
                            s["amb"][str(th)] += 1
        s["per_ep"].append(k)
        n += 1
        if a.limit and n >= a.limit:
            break
    report = {}
    tot = defaultdict(Counter)
    all_per_ep = []
    for task, s in sorted(per_task.items()):
        cont = s["labels"]["cont"]
        report[task] = dict(
            episodes=s["episodes"], boundary_types=dict(s["bnd"]), labels=dict(s["labels"]),
            ambiguous_pre_end={th: dict(n=s["amb"][th], share_of_cont=round(s["amb"][th] / cont, 4) if cont else None)
                               for th in map(str, THETAS)},
            boundaries_per_episode=dict(mean=round(st.mean(s["per_ep"]), 2), p50=sorted(s["per_ep"])[len(s["per_ep"]) // 2],
                                        p90=sorted(s["per_ep"])[int(.9 * (len(s["per_ep"]) - 1))]),
            added_seconds_per_episode_mean=round(st.mean(s["per_ep"]) / R, 3),
            openings_by_position=dict(s["opens"]),
            unit_sentence_final_share=round(st.mean(s["unit_final_share"]), 4) if s["unit_final_share"] else None)
        for key in ("bnd", "labels", "amb", "opens"):
            tot[key].update(s[key])
        all_per_ep += s["per_ep"]
    cont = tot["labels"]["cont"]
    report["all"] = dict(episodes=len(all_per_ep), boundary_types=dict(tot["bnd"]), labels=dict(tot["labels"]),
                         ambiguous_pre_end={th: dict(n=tot["amb"][th], share_of_cont=round(tot["amb"][th] / cont, 4))
                                            for th in map(str, THETAS)},
                         boundaries_per_episode=dict(mean=round(st.mean(all_per_ep), 2),
                                                     p50=sorted(all_per_ep)[len(all_per_ep) // 2],
                                                     p90=sorted(all_per_ep)[int(.9 * (len(all_per_ep) - 1))]),
                         added_seconds_per_episode_mean=round(st.mean(all_per_ep) / R, 3),
                         openings_by_position=dict(tot["opens"]),
                         branches_not_counted=len(branches), chat_rows=chat)
    a.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report["all"], indent=1))


if __name__ == "__main__":
    main()
