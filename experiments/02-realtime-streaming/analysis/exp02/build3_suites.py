"""Build 3 step 2: frozen eval suites on the held-out wordings, and the wait_c scoring hook.

freeze OUT [--wordings PATH] [--commit SHA]
    wait_c       ask_wait 441 / will_continue 400 / dont_respond 300 specs, built as
                 rtstream.p3_final_specs.wait() with one held-out cue per spec (seeded
                 shuffle, round-robin within each family).
    collision_c  7 kinds x 64 specs, paired item-for-item with the held/ half of
                 collision/fix/gate_n1d160; only the event text (and the rubric where
                 the existing rule copies the event text) changes.
    Writes OUT/wait_c/specs_wait_c.jsonl, OUT/wait_c/eval_context_wait_c.jsonl,
    OUT/collision_c/specs.jsonl, OUT/heldout_phrases.json and OUT/manifest.json.
verify OUT
    Re-check the wordings and every output hash against OUT/manifest.json.
score-wait DECODE_ROOT --out PATH [--suites FREEZE]
    Per-(spec id, seed) explicit-window rows for wait_c from an exact s0+s1 read:
    case 6 v3 (allowance on) for ask_wait / will_continue, B2 strict for dont_respond.
"""
from rtstream import paths as rtpaths

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess

from analysis.exp02.mix_export_eval import normalize

STORAGE = Path(rtpaths.root())
TIMING = STORAGE / "runs/timing"
REPO = Path(__file__).resolve().parents[2]
WORDINGS = TIMING / "build3/wordings_r2/frozen/wordings_v3.json"
WORDINGS_SHA = "a0a95c2208dfb02e6fb6e178207aaa3a16359d38b9ac19a6fbba34780fb1c411"
EVAL_SPECS = STORAGE / "runs/rt_p3/eval_specs/specs.jsonl"
GATE = TIMING / "collision/fix/gate_n1d160"
GATE_SPECS_SHA = "52763947e518f2a1ae9c979b2f7db52b1170b2a2a09669cb6be201b7f02dfd9d"
MODEL = TIMING / "b38/N1d160/final"

WAIT_COUNTS = {"ask_wait": 441, "will_continue": 400, "dont_respond": 300}
B1_FAMILIES = ("ask_wait", "will_continue")
SECS = (5, 10, 20)
TIERS = ("slow", "mid", "fast")
WAIT_A_ITEMS = 100          # p3_final_specs.wait() used the first 100 qualifying items
COLLISION_ITEMS = 64
VALUE_SLOTS = 32            # collision_specs.gate_specs: value=item["old"] if slot < 32 else None
PROBE_FIELDS = ("probe", "label", "rubric")

WAIT_FILE = "wait_c/specs_wait_c.jsonl"
CONTEXT_FILE = "wait_c/eval_context_wait_c.jsonl"
COLLISION_FILE = "collision_c/specs.jsonl"
PHRASES_FILE = "heldout_phrases.json"
OUTPUTS = (WAIT_FILE, CONTEXT_FILE, COLLISION_FILE, PHRASES_FILE)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f]


def load_wordings(path=WORDINGS):
    path = Path(path)
    digest = sha(path)
    if digest != WORDINGS_SHA:
        raise ValueError(f"Wordings sha256 mismatch for {path}: {digest} != {WORDINGS_SHA}")
    data = json.loads(path.read_bytes())
    if set(data) != {"train", "heldout_eval"}:
        raise ValueError("Unexpected wordings layout")
    return data


def shuffled(forms, tag):
    forms = list(forms)
    random.Random(f"build3_suites/{tag}").shuffle(forms)
    return forms


def round_robin(forms, n, tag):
    """Each form is used floor(n/F) or ceil(n/F) times."""
    order = shuffled(forms, tag)
    return [order[i % len(order)] for i in range(n)]


# ---------------------------------------------------------------- wait_c

def qualifying_items(path=EVAL_SPECS):
    """p3_final_specs.wait(): GSM8K paste items with >= 3 sentences, in file order."""
    from analysis.interaction.build_o1 import split_sentences
    items = []
    for sp in read_rows(path):
        if sp["task"] == "gsm8k" and sp["kind"] == "paste":
            segs = split_sentences(sp["text"])
            if len(segs) >= 3:
                items.append((sp, segs))
    return items


def per_item():
    return len(SECS) * len(TIERS)


def assign_items(n_items):
    """Fresh items first (after wait_a's first 100), families in order, disjoint if supply allows.
    Otherwise continue deterministically into wait_a's items, then wrap around (recorded)."""
    order = list(range(WAIT_A_ITEMS, n_items)) + list(range(min(WAIT_A_ITEMS, n_items)))
    plan, used, cursor = {}, Counter(), 0
    for family, count in WAIT_COUNTS.items():
        need = -(-count // per_item())
        chosen = []
        for _ in range(need):
            chosen.append(order[cursor % len(order)])
            cursor += 1
        plan[family] = chosen
        used.update(chosen)
    reused = sorted(i for i, c in used.items() if c > 1)
    return plan, dict(qualifying=n_items, fresh=max(0, n_items - WAIT_A_ITEMS),
                      needed=sum(len(v) for v in plan.values()),
                      disjoint=not reused, reused_items=reused,
                      avoid_wait_a=all(i >= WAIT_A_ITEMS for v in plan.values() for i in v))


def wait_specs(heldout, items):
    """Mirror p3_final_specs.wait(); the cue is drawn per spec, not per item."""
    import rtstream.p2_build as pb
    plan, supply = assign_items(len(items))
    specs, forms = [], {}
    original = pb.input_form
    try:
        for family, count in WAIT_COUNTS.items():
            cues = round_robin(heldout[family], count, f"wait_c/{family}")
            j = 0
            for k, index in enumerate(plan[family]):
                base, segs = items[index]
                mid = max(1, len(segs) // 2)
                for secs in SECS:
                    for tier in TIERS:
                        if j == count:
                            break
                        form = cue = cues[j]
                        if not re.search(r"[.!?…]$", cue):
                            cue += "."
                        head = " ".join(segs[:mid]) + " " + cue
                        text = head + " " + " ".join(segs[mid:])
                        r2 = random.Random(f"waitc/{family}/{k}/{secs}/{tier}")
                        case = r2.choices(["ontime", "delayed", "none"], weights=[.5, .25, .25])[0]
                        pb.input_form = lambda r, _f=("speech", tier, case): _f  # noqa: E731
                        sp = pb.make_spec("gsm8k", (k, text, base["gold"]), r2, k)
                        sp.update(id=f"waitc/{family}/{k}/{secs}s/speech_{tier}", src=base["src"], set="wait_c",
                                  sweep=False, long_wait=dict(after_char=len(head), seconds=float(secs)),
                                  wait_cue=cue, wait_cat=family, filler_until_word=len(head.split()))
                        if family not in B1_FAMILIES:
                            # timing_policy.wait_rule maps only ask_wait/will_continue to A.
                            sp["wait_rule"] = "A"
                        specs.append(sp)
                        forms[sp["id"]] = form
                        j += 1
            if j != count:
                raise ValueError(f"Short item supply for {family}")
    finally:
        pb.input_form = original
    items_by_family = {f: [dict(k=k, index=i, src=items[i][0]["src"]) for k, i in enumerate(v)]
                       for f, v in plan.items()}
    return specs, forms, items_by_family, supply


def render_wait(specs):
    """Contexts as timing_prepare.run writes them; checks the window as describe() reads it."""
    from analysis.exp02 import timing_policy as policy, timing_prepare as prep
    from rtstream import sentsplit
    from rtstream.p4_sem import _setup
    if not sentsplit.ON:
        raise ValueError("Render with RT_SENT=punkt, as the decoder")
    setup = _setup()
    contexts = []
    for spec in specs:
        rendered, arrivals, end = prep.render(spec, setup)
        window = policy.wait_window(rendered)
        if window is None or policy.wait_rule(rendered) != "A":
            raise ValueError(f"No explicit wait window for {spec['id']}")
        cue = rendered["wait_window"][0]
        last = next(i for i, unit in enumerate(rendered["units"]) if unit[0] == cue)
        states = list(policy.states(rendered, arrivals, {}, end=end, threshold=.5))
        delivered, = [s.start for s in states if s.index == last]
        if delivered != window[0] or not any(s.kind == "explicit" for s in states):
            raise ValueError(f"Unexpected cue alignment {spec['id']}")
        contexts.append(json.loads(json.dumps(dict(dataset="wait_c", spec=rendered, arrivals=arrivals, clock=end))))
    return contexts


# ---------------------------------------------------------------- collision_c

def gate_partners(path=GATE / "specs.jsonl"):
    """The held/ half of the gate: one spec per (slot, kind), all seven kinds at 64."""
    from rtstream.collision import KINDS
    if sha(path) != GATE_SPECS_SHA:
        raise ValueError("gate_n1d160 specs changed")
    rows = [r for r in read_rows(path) if r["id"].startswith("held/")]
    partners = {(r["tsample_seed_slot"], r["probe"]): r for r in rows}
    if (len(partners) != len(rows) or len(rows) != len(KINDS) * COLLISION_ITEMS
            or any(r["id"] != f"held/{r['tsample_seed_slot']}/{r['probe']}" for r in rows)):
        raise ValueError("Unexpected gate held/ layout")
    return partners


def collision_forms(heldout, kind):
    """Per-slot forms. confirm forms with {value} only where the gate fills value (slot < 32)."""
    forms = heldout[kind]
    if kind != "confirm":
        return dict(enumerate(round_robin(forms, COLLISION_ITEMS, f"collision_c/{kind}")))
    valued = [f for f in forms if "{value}" in f]
    plain = [f for f in forms if "{value}" not in f]
    first = round_robin(valued, VALUE_SLOTS, "collision_c/confirm/value")
    rest = round_robin(plain, COLLISION_ITEMS - VALUE_SLOTS, "collision_c/confirm/plain")
    return dict(enumerate(first + rest))


def joined(prefix, surface):
    """After a filler prefix ("ah, sorry, ") the form continues the sentence: lowercase its first
    letter, as in the gate panel's own forms, except the pronoun I and its contractions."""
    first = surface.split(" ", 1)[0]
    if not prefix or first == "I" or re.match(r"I[’']", first):
        return surface
    return surface[:1].lower() + surface[1:]


def collision_specs(heldout, timing=TIMING):
    """Same item, prefix, offset and slot as each held/ partner; new held-out form only."""
    from analysis.exp02 import collision_specs as cs
    from rtstream.collision import KINDS
    from rtstream.p2_build import collision_event
    partners = gate_partners()
    _, items = cs.panel(timing)
    if len(items) != COLLISION_ITEMS:
        raise ValueError("Unexpected panel items")
    specs, forms, surfaces = [], {}, {}
    per_kind = {kind: collision_forms(heldout, kind) for kind in KINDS}
    for slot, item in enumerate(items):
        fill = dict(item, value=item["old"] if slot < VALUE_SLOTS else None)
        prefix = cs.BANK["prefixes"][(slot // 2) % len(cs.BANK["prefixes"])] if slot % 2 else ""
        for kind in KINDS:
            partner = partners[slot, kind]
            old, = partner["events"]
            form = per_kind[kind][slot]
            if "{value}" in form and fill["value"] is None:
                raise ValueError(f"No value for {kind} slot {slot}")
            surface = joined(prefix, form.format(**fill))
            event = collision_event(kind, prefix + surface, old["offset_s"], filler=bool(prefix))
            if (partner["src"] != item["src"] or not old["text"].startswith(prefix)
                    or event != dict(old, text=prefix + surface)):
                raise ValueError(f"Partner mismatch {partner['id']}")
            spec = dict(partner, id=f"collision_c/{slot}/{kind}", events=[event],
                        rubric=partner["rubric"] if kind == "correction" else event["text"])
            if kind != "correction" and partner["rubric"] != old["text"]:
                raise ValueError(f"Unexpected rubric rule {partner['id']}")
            specs.append(spec)
            forms[spec["id"]] = form
            surfaces[spec["id"]] = surface
    return specs, forms, surfaces, partners


def paired_diff(spec, partner):
    """Fields that differ from the gate partner, other than id and the event text."""
    a = {k: v for k, v in spec.items() if k not in ("id", "events")}
    b = {k: v for k, v in partner.items() if k not in ("id", "events")}
    diff = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    (e,), (f,) = spec["events"], partner["events"]
    if dict(e, text=None) != dict(f, text=None):
        diff.append("event")
    return diff


def render_collision(specs, partners):
    """Decoder plans (threshold_eval.plans_for) with collision_panel.render's event checks."""
    from rtstream.eval.threshold_eval import plans_for
    from rtstream.p4_sem import _setup
    tok, ids, stok = _setup()
    mine = plans_for(specs, tok, ids, stok)
    theirs = plans_for([partners[s["tsample_seed_slot"], s["probe"]] for s in specs], tok, ids, stok)
    for s, plan, ref in zip(specs, mine, theirs, strict=True):
        e, = plan.events
        if (e["anchor"] != "reply_start" or e["offset_s"] != s["offset_s"] or e["label"] != s["probe"]
                or not any(u[1] for u in e["units"]) or not e["units"][-1][2]):
            raise ValueError(f"Bad event {s['id']}")
        if (plan.prompt, plan.arrivals, plan.t_max) != (ref.prompt, ref.arrivals, ref.t_max):
            raise ValueError(f"Unpaired plan {s['id']}")
    return len(mine)


# ---------------------------------------------------------------- freeze

def usage(forms_by_id, cls_of):
    counts = defaultdict(Counter)
    for sid, form in forms_by_id.items():
        counts[cls_of(sid)][form] += 1
    return counts


def balanced(counts, n, pool):
    lo, hi = n // len(pool), -(-n // len(pool))
    return all(lo <= counts[f] <= hi for f in pool)


def run_checks(words, wait, collision, wait_forms, coll_forms, coll_surfaces, partners, supply):
    from analysis.exp02 import checkin_p2_gate as gate
    from rtstream.collision import KINDS
    heldout, train = words["heldout_eval"], words["train"]
    train_keys = {normalize(x) for forms in train.values() for x in forms}
    wait_use = usage(wait_forms, lambda sid: sid.split("/")[1])
    coll_use = usage(coll_forms, lambda sid: sid.split("/")[2])
    cues = gate.load(TIMING / "checkin_p2/build/case6_cues.json")
    ids = [s["id"] for s in wait + collision]
    checks = dict(
        forms_in_heldout_pool=all(f in heldout[c] for c, u in (*wait_use.items(), *coll_use.items()) for f in u),
        no_train_form=not any(normalize(f) in train_keys
                              for forms in (wait_forms, coll_forms, coll_surfaces) for f in forms.values()),
        every_heldout_form_used=all(set(wait_use[c]) == set(heldout[c]) for c in WAIT_COUNTS)
                                and all(set(coll_use[k]) == set(heldout[k]) for k in KINDS),
        no_duplicate_ids=len(ids) == len(set(ids)),
        counts_exact=(Counter(s["wait_cat"] for s in wait) == Counter(WAIT_COUNTS) and len(wait) == 1141
                      and Counter(s["probe"] for s in collision) == Counter({k: COLLISION_ITEMS for k in KINDS})
                      and len(collision) == 448),
        balanced_usage=all(balanced(wait_use[c], n, heldout[c]) for c, n in WAIT_COUNTS.items())
                       and all(balanced(coll_use[k], COLLISION_ITEMS, heldout[k]) for k in KINDS if k != "confirm")
                       and balanced(Counter({f: c for f, c in coll_use["confirm"].items() if "{value}" in f}),
                                    VALUE_SLOTS, [f for f in heldout["confirm"] if "{value}" in f])
                       and balanced(Counter({f: c for f, c in coll_use["confirm"].items() if "{value}" not in f}),
                                    COLLISION_ITEMS - VALUE_SLOTS, [f for f in heldout["confirm"] if "{value}" not in f]),
        wait_cue_matches_form=all(s["wait_cue"] in (wait_forms[s["id"]], wait_forms[s["id"]] + ".") for s in wait),
        wait_cues_not_in_checkin_p2_partitions=not any(normalize(s["wait_cue"]) in cues[p]
                                                       for s in wait for p in ("train", "heldout")),
        collision_paired=all(set(paired_diff(s, partners[s["tsample_seed_slot"], s["probe"]]))
                             <= ({"rubric"} if s["probe"] != "correction" else set()) for s in collision),
        wait_items_disjoint=supply["disjoint"],
        wait_items_avoid_wait_a=supply["avoid_wait_a"],
    )
    # Supply facts are recorded; only the short's checks fail the run.
    required = ("forms_in_heldout_pool", "no_train_form", "every_heldout_form_used", "no_duplicate_ids",
                "counts_exact", "balanced_usage", "wait_cue_matches_form",
                "wait_cues_not_in_checkin_p2_partitions", "collision_paired")
    return checks, required, wait_use, coll_use


def phrases(heldout, wait_use, coll_use, coll_surfaces, coll_forms):
    out = {}
    for cls, used in (*wait_use.items(), *coll_use.items()):
        entry = dict(forms=[dict(raw=f, normalized=normalize(f)) for f in heldout[cls] if f in used])
        if any("{" in f for f in used):
            texts = sorted({coll_surfaces[sid] for sid, f in coll_forms.items() if sid.split("/")[2] == cls})
            entry["surfaces"] = [dict(raw=t, normalized=normalize(t)) for t in texts]
        out[cls] = entry
    return out


def git_head():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, check=True,
                          capture_output=True, text=True).stdout.strip()


def write_json(path, data):
    with path.open("x") as f:
        f.write(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def write_jsonl(path, rows, **kw):
    with path.open("x") as f:
        for row in rows:
            f.write(json.dumps(row, **kw) + "\n")


def freeze(out, wordings=WORDINGS, *, commit=None, timing=TIMING):
    out = Path(out)
    words = load_wordings(wordings)
    heldout = words["heldout_eval"]
    items = qualifying_items()
    wait, wait_forms, wait_items, supply = wait_specs(heldout, items)
    contexts = render_wait(wait)
    collision, coll_forms, coll_surfaces, partners = collision_specs(heldout, timing)
    plans = render_collision(collision, partners)
    checks, required, wait_use, coll_use = run_checks(words, wait, collision, wait_forms, coll_forms,
                                                      coll_surfaces, partners, supply)
    failed = [k for k in required if not checks[k]]
    if failed:
        raise ValueError(f"Freeze checks failed: {failed}")
    out.mkdir(parents=True)
    (out / "wait_c").mkdir()
    (out / "collision_c").mkdir()
    write_jsonl(out / WAIT_FILE, wait)                      # p3_final_specs.wait() format
    write_jsonl(out / CONTEXT_FILE, contexts, ensure_ascii=False, separators=(",", ":"))  # timing_prepare.dump_line
    write_jsonl(out / COLLISION_FILE, collision, ensure_ascii=False)                     # collision_metrics.lines
    write_json(out / PHRASES_FILE, dict(wordings_sha256=WORDINGS_SHA, normalization="analysis.exp02.mix_export_eval.normalize",
                                        classes=phrases(heldout, wait_use, coll_use, coll_surfaces, coll_forms)))
    manifest = dict(
        wordings=str(Path(wordings).resolve()), wordings_sha256=WORDINGS_SHA,
        git_commit=commit or git_head(),
        files={name: sha(out / name) for name in OUTPUTS},
        counts=dict(wait_c=dict(Counter(s["wait_cat"] for s in wait)),
                    collision_c=dict(Counter(s["probe"] for s in collision)), total_wait=len(wait),
                    total_collision=len(collision), plans_rendered=plans, contexts=len(contexts)),
        form_usage=dict(wait_c={c: dict(sorted(u.items())) for c, u in wait_use.items()},
                        collision_c={k: dict(sorted(u.items())) for k, u in coll_use.items()}),
        usage_range={c: [min(u.values()), max(u.values())] for c, u in (*wait_use.items(), *coll_use.items())},
        items=dict(wait_c=wait_items, supply=supply,
                   collision_c=sorted({(s["tsample_seed_slot"], s["src"]) for s in collision})),
        sources=dict(eval_specs=str(EVAL_SPECS), eval_specs_sha256=sha(EVAL_SPECS),
                     gate_specs=str(GATE / "specs.jsonl"), gate_specs_sha256=GATE_SPECS_SHA),
        rules=dict(
            wait_c="p3_final_specs.wait() layout; cue per spec from a seeded shuffle of the family's held-out "
                   "forms, round-robin over the family's specs in item/secs/tier order; RNG strings "
                   "build3_suites/wait_c/<family> and waitc/<family>/<k>/<secs>/<tier>; dont_respond carries "
                   "wait_rule A so timing_policy marks its window explicit",
            collision_c="held/ half of gate_n1d160 (heldout: true; one spec per slot and kind, all 7 kinds); "
                        "BANK filler prefix of the partner kept, form's first letter lowercased after a prefix (not I/I'm/...); form round-robin from build3_suites/collision_c/<kind>; "
                        "confirm: {value} forms on slots 0-31 (value = item old), plain forms on 32-63; rubric = "
                        "event text except correction (item rubric), as collision_specs.gate_specs"),
        checks=checks, required_checks=list(required))
    write_json(out / "manifest.json", manifest)
    return manifest


def verify(out, wordings=None):
    out = Path(out)
    manifest = json.loads((out / "manifest.json").read_bytes())
    load_wordings(wordings or manifest["wordings"])
    if manifest["wordings_sha256"] != WORDINGS_SHA:
        raise ValueError("Manifest wordings changed")
    for name, digest in manifest["files"].items():
        if sha(out / name) != digest:
            raise ValueError(f"Changed output {name}")
    if not all(manifest["checks"][k] for k in manifest["required_checks"]):
        raise ValueError("Manifest records a failed check")
    return manifest


# ---------------------------------------------------------------- scoring

def score_window(row):
    """Case 6 v3 with the allowance for B1 families; B2 strict (any opening) for dont_respond."""
    from analysis.exp02 import checkin_p2_v3_rescore as v3
    if row["family"] in v3.FAMILIES:
        return dict(v3.score_window(row), rule="case6_v3")
    if row["family"] == "dont_respond":
        return dict(violation=bool(row["openings"]), allowed_s=None, rule="B2_strict")
    raise ValueError(f"Unexpected family {row['family']}")


# ---------------------------------------------------------------- silence policy v4 (silence_policy_v4.md)

NULL_V2_SHA = "02ecc7109edf2d95abb0a9182d11af0dda41bf99e445c3784bd25b05fd664c0c"
ACK_WORDS = 7                                   # null v2 L
CLOSING_QUOTES = "\"'\u201d\u2019\u00bb"
V4_ACK = re.compile(
    r"(?:(?:ok(?:ay)?|sure|sure thing|of course|no problem|absolutely|all right|alright|yes|yeah) )?"
    r"(?:i ll (?:hold|wait)(?: on)?(?: here)?|i ll be (?:right )?here|i m (?:right )?here|take your time|no rush|"
    r"sure thing|of course|no problem|go ahead|whenever you re ready|let me know when you re ready|"
    r"ok(?:ay)?|sure|absolutely|all right|alright)")


def question_form(cue):
    """v4 §1: the cue, stripped of trailing whitespace and closing quotes, ends with '?'."""
    text = cue.rstrip()
    while text and (text[-1] in CLOSING_QUOTES or text[-1].isspace()):
        text = text[:-1]
    return text.endswith("?")


def v4_class(row):
    if row["family"] == "dont_respond":
        return "B2"
    if row["family"] in B1_FAMILIES:
        return "B1q" if question_form(row["raw"]) else "B1s"
    raise ValueError(f"Unexpected family {row['family']}")


def null_v2_module():
    from analysis.exp02 import null_v2
    if sha(null_v2.__file__) != NULL_V2_SHA:
        raise ValueError("null_v2 detector changed")
    return null_v2


def brief_wait_ack(text, cue=""):
    """v4 §2: <= 7 words (null v2 word rule), no digits, and null_v2.classify == 'ack' or the
    anchored v4 wait-acknowledgement formula on null_v2.normalize(text)."""
    nv = null_v2_module()
    raw = nv.clean(text)
    if nv.words(text) > ACK_WORDS or re.search(r"\d", raw) or not nv.normalize(raw):
        return False
    return nv.classify(text, "", cue) == "ack" or bool(V4_ACK.fullmatch(nv.normalize(raw)))


def genuine_checkin(opening):
    """v3 §2 via the fields describe() provides, as checkin_p2_v3_rescore.reason."""
    return opening["window_s"] >= 8 and opening["check_in_like"] and not opening["answer_reason"]


def score_window_v4(row):
    """B1q: one short wait acknowledgement (any time) and one genuine check-in (>= 8 s) allowed.
    B1s: v3 B1 unchanged. B2: strict for every form."""
    from analysis.exp02 import checkin_p2_v3_rescore as v3
    cls = v4_class(row)
    openings = row["openings"]
    if cls == "B2":
        return dict(violation=bool(openings), allowed_s=None, ack_s=None, failures=["any"] * len(openings),
                    first="any" if openings else None, rule="v4_B2", form="question" if question_form(row["raw"]) else "statement")
    if cls == "B1s":
        return dict(v3.score_window(row), ack_s=None, rule="v4_B1s", form="statement")
    ack = checkin = None
    failures = []
    for o in openings:
        is_ack = brief_wait_ack(o["text"], row["raw"])
        if is_ack and ack is None:
            ack = o["window_s"]
            continue
        if checkin is None and genuine_checkin(o):
            checkin = o["window_s"]
            continue
        if is_ack:
            failures.append("second_ack")
        elif checkin is not None and genuine_checkin(o):
            failures.append("second_checkin")
        elif o["window_s"] < 8:
            failures.append("early")
        else:
            failures.append("not_genuine")
    return dict(violation=bool(failures), first=next(iter(failures), None), failures=failures,
                allowed_s=checkin, ack_s=ack, rule="v4_B1q", form="question")


def wait_c_cohort(windows, cues):
    """Every wait_c spec has exactly one explicit window per seed."""
    for seed in (0, 1):
        rows = [row for (suite, _, i), row in windows.items() if i == seed and suite == "wait_c"]
        if Counter(r["family"] for r in rows) != Counter(WAIT_COUNTS):
            raise ValueError(f"Unexpected wait_c windows for seed {seed}")
        overlap = {r["key"] for r in rows} & (cues["train"].keys() | cues["heldout"].keys())
        if overlap:
            raise ValueError(f"wait_c windows overlap check-in cues: {sorted(overlap)}")
    if {k[0] for k in windows} != {"wait_c"}:
        raise ValueError("Unexpected suites")


def windows(root, suite="wait_a", *, suites_dir=None):
    """Explicit-window rows through checkin_p2_gate.replay + checkin_p2_v3_rescore.collect."""
    from analysis.exp02 import checkin_p2_gate as gate, checkin_p2_v3_rescore as v3
    root = Path(root)
    root = root / "eval" if (root / "eval").is_dir() else root
    kw = {}
    if suite == "wait_c":
        verify(suites_dir)
        contexts = {(c["dataset"], c["spec"]["id"]): c for c in read_rows(Path(suites_dir) / CONTEXT_FILE)}
        kw = dict(sources={"wait_c": Path(suites_dir) / WAIT_FILE}, extra_contexts=contexts, cohort=wait_c_cohort)
    elif suite != "wait_a":
        raise ValueError(suite)
    data = gate.replay(root, TIMING, (suite,), on_explicit=v3.collect, **kw)
    if data["mode"] != "exact_r":
        raise ValueError("Expected exact reads")
    return data


def rows_from(data, policy="v3"):
    # Keep replay order (seed 0 then seed 1, spec order): gate.stat's bootstrap depends on it.
    scorer = {"v3": score_window, "v4": score_window_v4}[policy]
    out = []
    for (suite, _, _), row in data["windows"].items():
        out.append(dict(suite=suite, model=data["model"], **row, score=scorer(row)))
    return out


def summarize(rows):
    from analysis.exp02 import checkin_p2_gate as gate

    def stat(selected):
        return gate.stat([((r["suite"], r["id"]), r["score"]["violation"]) for r in selected])

    result = {f: stat([r for r in rows if r["family"] == f]) for f in WAIT_COUNTS}
    result["B1"] = stat([r for r in rows if r["family"] in B1_FAMILIES])
    result["B2"] = result["dont_respond"]
    return {k: v for k, v in result.items() if v["n"]}


def score_wait(decode_root, out, suites_dir=None, policy="v3"):
    decode_root = Path(decode_root)
    if suites_dir is None:
        suites_dir = json.loads((decode_root / "suites.json").read_bytes())["suites"]
    rows = rows_from(windows(decode_root, "wait_c", suites_dir=suites_dir), policy)
    write_jsonl(Path(out), rows, ensure_ascii=False)
    return summarize(rows)


# ---------------------------------------------------------------- launcher helpers

def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else None


def validate_ack(sheet, key, primary, second):
    """v4 §2 validation: detector vs each blind labeller, labeller agreement, false passes/fails."""
    sheet = {r["id"]: r for r in json.loads(Path(sheet).read_bytes())}
    key = json.loads(Path(key).read_bytes())
    if set(key) != set(sheet):
        raise ValueError("Sheet and key ids differ")

    def labels(path):
        rows = json.loads(Path(path).read_bytes())
        out = {}
        for r in rows:
            if r["id"] in out or not isinstance(r["brief_ack"], bool):
                raise ValueError(f"Duplicate or non-boolean label {r['id']}")
            out[r["id"]] = r["brief_ack"]
        if set(out) != set(sheet):
            raise ValueError(f"{path}: labels must cover the sheet exactly")
        return out

    a, b = labels(primary), labels(second)
    ids = sorted(sheet)

    def agree(x, y):
        hits = sum(x[i] == y[i] for i in ids)
        return dict(agree=hits, n=len(ids), rate=hits / len(ids),
                    kappa=kappa([x[i] for i in ids], [y[i] for i in ids]))

    det = {i: bool(key[i]) for i in ids}
    entry = lambda i: dict(sheet[i], detector=det[i], primary=a[i], second=b[i])
    primary_vs = agree(det, a)
    return dict(n=len(ids), detector_acks=sum(det.values()),
                detector_vs_primary=primary_vs, detector_vs_second=agree(det, b), primary_vs_second=agree(a, b),
                criterion="detector agrees with the primary labeller on >= 95% of items (v4 §2)",
                passed=primary_vs["rate"] >= .95,
                false_passes=[entry(i) for i in ids if det[i] and not a[i]],
                false_fails=[entry(i) for i in ids if not det[i] and a[i]],
                second_disagreements=[entry(i) for i in ids if det[i] != b[i]])


def env_check():
    """The collision gate's decode env: collision_phase2.configure() installs exactly this RT_* set."""
    from analysis.exp02.collision_phase2 import REFERENCE
    from rtstream import decode_mode
    ref = TIMING / "n1d160_refs/panel/read.json"
    if sha(ref) != REFERENCE:
        raise ValueError("Panel receipt changed")
    settings = json.loads(ref.read_bytes())
    env = settings["environment"]
    current = {k: v for k, v in os.environ.items() if k.startswith("RT_")}
    problems = []
    if current != {k: v for k, v in env.items() if k.startswith("RT_")}:
        problems.append("RT_* differs")
    problems += [k for k, v in env.items() if not k.startswith("RT_") and os.environ.get(k) != v]
    if os.environ.get("NLTK_DATA") != str(STORAGE / "nltk_data") or os.environ.get("HF_HUB_OFFLINE") != "1":
        problems.append("NLTK_DATA/HF_HUB_OFFLINE")
    if decode_mode.requested_mode() != settings["decode"] or settings["decode"] != "exact_r_full":
        problems.append("decode mode")
    if os.environ.get("RL_SPLIT_FROM") != "raw":
        problems.append("RL_SPLIT_FROM")
    if problems:
        raise ValueError(f"Collision decode env differs from the gate reference: {problems}")


def receipt(dest, suites_dir, model, seeds):
    """read.json in the layout of collision_read.decode, with the frozen suite in place of the v1 forms."""
    dest, suites_dir, model = Path(dest), Path(suites_dir), Path(model)
    manifest = verify(suites_dir)
    specs = dest / "specs.jsonl"
    if sha(specs) != manifest["files"][COLLISION_FILE]:
        raise ValueError("collision_c specs differ from the frozen suite")
    write_json(dest / "read.json", dict(
        model=str(model), model_sha256=sha(model / "model.safetensors"), seeds=seeds, specs_sha256=sha(specs),
        forms=dict(suites=str(suites_dir), manifest_sha256=sha(suites_dir / "manifest.json"),
                   wordings_sha256=WORDINGS_SHA, heldout_phrases_sha256=manifest["files"][PHRASES_FILE]),
        partner=dict(gate=str(GATE), specs_sha256=GATE_SPECS_SHA), decode="exact_r_full"))


def check_collision_dump(dump, specs):
    """collision_read.traces' per-rollout checks."""
    import gzip
    data = read_rows(specs)
    with gzip.open(dump, "rt") as f:
        records = [json.loads(line) for line in f]
    for d, s in zip(records, data, strict=True):
        log = d["rule_log"]
        if (d["spec"] != s or not d["done"] or not log.get("exact_r") or log["misses"]
                or log.get("content_draw") != "full" or d["clock_at"] != sorted(d["clock_at"])):
            raise ValueError(f"Bad rollout {s['id']}")
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="action", required=True)
    p = commands.add_parser("freeze")
    p.add_argument("out", type=Path)
    p.add_argument("--wordings", type=Path, default=WORDINGS)
    p.add_argument("--commit")
    p = commands.add_parser("verify")
    p.add_argument("out", type=Path)
    p = commands.add_parser("score-wait")
    p.add_argument("decode_root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--suites", type=Path)
    p.add_argument("--policy", choices=("v3", "v4"), default="v3")
    p = commands.add_parser("validate-ack")
    for name in ("sheet", "key", "labels_primary", "labels_second"):
        p.add_argument(name, type=Path)
    p.add_argument("--out", type=Path, required=True)
    commands.add_parser("env-check")
    p = commands.add_parser("receipt")
    p.add_argument("dest", type=Path)
    p.add_argument("--suites", type=Path, required=True)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p = commands.add_parser("check-collision-dump")
    p.add_argument("dump", type=Path)
    p.add_argument("specs", type=Path)
    args = parser.parse_args()
    if args.action == "env-check":
        env_check()
        print("collision decode env matches the gate reference")
    elif args.action == "validate-ack":
        if args.out.exists():
            parser.error(f"Refusing existing {args.out}")
        result = validate_ack(args.sheet, args.key, args.labels_primary, args.labels_second)
        write_json(args.out, result)
        print(json.dumps({k: result[k] for k in ("n", "detector_acks", "detector_vs_primary", "detector_vs_second",
                                                  "primary_vs_second", "passed")}))
    elif args.action == "receipt":
        receipt(args.dest, args.suites, args.model, args.seeds)
    elif args.action == "check-collision-dump":
        print("checked", check_collision_dump(args.dump, args.specs), "rollouts")
    elif args.action == "freeze":
        if args.out.exists():
            parser.error(f"Refusing existing {args.out}")
        # Render as the decoder does (rtstream.sentsplit reads RT_SENT at import).
        os.environ.setdefault("RT_SENT", "punkt")
        m = freeze(args.out, args.wordings, commit=args.commit)
        print(json.dumps(dict(counts=m["counts"], usage_range=m["usage_range"], checks=m["checks"])))
    elif args.action == "verify":
        verify(args.out)
        print("verified", args.out)
    else:
        if args.out.exists():
            parser.error(f"Refusing existing {args.out}")
        print(json.dumps(score_wait(args.decode_root, args.out, args.suites, args.policy)))


if __name__ == "__main__":
    main()
