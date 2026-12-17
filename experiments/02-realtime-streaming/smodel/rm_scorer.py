"""P2v2 open RM scorer : a Qwen3 backbone with a regression head on the
last token of the rendered episode (analysis/exp02/rm_dataset.py text_full, the timeline the readers saw).
Heads (all 0-1): rm_target, overall_v52 / 3, helpful / 3, correct / 3, spoken_style / 3; MSE per head, a head whose
label is null is masked. The filter gate needs Spearman rho >= 0.6 with the reader labels on the test split
(rm_target). Evaluate 1.7B first and use 4B if rho < 0.6.
Input: "Score this streaming voice-assistant episode.\\n" + text_full, cut to MAX_LEN tokens by keeping the first
HEAD tokens and the end (the reply is at the end), plus EOS.
Training: fp32 master weights, bf16 autocast, gradient checkpointing, AdamW (backbone 1e-5, head 1e-4), 5% warmup,
cosine, batch 16 (micro batch 1, accumulation), 2 epochs, seed 0. No test-set tuning: fixed recipe, test read once.
Modes:
  train OUT TRAIN.jsonl TEST.jsonl [MODEL]   trains, saves OUT/final (backbone + head.pt), writes OUT/test_pred.jsonl
                                             and OUT/test_report.json
  score OUT IN.jsonl OUT.jsonl               predictions for {key, text_full} rows
  report OUT TEST.jsonl                      the test report from OUT/test_pred.jsonl (rho per head, the reader-reader
                                             rho on double-read items, per stratum means, kept-vs-rejected AUC)
Usage (training venv): PYTHONPATH=. python -m smodel.rm_scorer MODE ...
"""

from rtstream import paths as rtpaths

from rtstream.checkpoint import load_hf
import json
import math
import os
import random
import sys

HEADS = ("rm_target", "overall_v52", "helpful", "correct", "spoken_style", "constraints_met", "placeholder_ok")
SCALE = dict(rm_target=1.0, overall_v52=3.0, helpful=3.0, correct=3.0, spoken_style=3.0, constraints_met=1.0,
             placeholder_ok=1.0)
# RM_AUX_TRAIN: extra training rows (placeholder_check.py aux): only their own head has a label, every other head is masked
PREFIX = "Score this streaming voice-assistant episode.\n"
MAX_LEN = int(os.environ.get("RM_MAX_LEN", "8192"))
HEAD = 1024


def model_path(p=None):
    if p:
        return p
    return rtpaths.model_snapshot(rtpaths.base_model())


def encode(tok, text):
    ids = tok(PREFIX + text, add_special_tokens=False)["input_ids"]
    if len(ids) > MAX_LEN - 1:
        ids = ids[:HEAD] + ids[-(MAX_LEN - 1 - HEAD):]
    return ids + [tok.eos_token_id]


def constraints_met(lab):
    """1 if every constraint the reader judged is met, 0 if any is not, None if none was judged (no
    constraints, or all met: null). The program checker stays authoritative where it applies; this head adds what it
    cannot see (e.g. bracketed real content as a placeholder)."""
    ms = [c.get("met") for c in (lab.get("constraints") or []) if c.get("met") is not None]
    return None if not ms else float(all(ms))


def targets(lab):
    y, m = [], []
    for h in HEADS:
        v = constraints_met(lab) if h == "constraints_met" else lab.get(h)
        y.append(0.0 if v is None else float(v) / SCALE[h])
        m.append(0.0 if v is None else 1.0)
    return y, m


class Scorer:
    def __init__(self, path, device="cuda"):
        import torch
        from transformers import AutoModel
        self.torch = torch
        self.backbone = load_hf(AutoModel, path, torch_dtype=torch.float32).to(device)
        hs = self.backbone.config.hidden_size
        self.head = torch.nn.Linear(hs, len(HEADS)).to(device)
        hp = os.path.join(path, "head.pt")
        if os.path.exists(hp):
            self.head.load_state_dict(torch.load(hp, map_location=device))
        self.device = device

    def forward(self, ids):
        torch = self.torch
        x = torch.tensor([ids], device=self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.backbone(input_ids=x).last_hidden_state[:, -1]
        return torch.sigmoid(self.head(h.float()))[0]


def load(path):
    return [json.loads(l) for l in open(path)]


def predict(sc, tok, rows):
    import torch
    sc.backbone.eval()
    out = []
    with torch.no_grad():
        for r in rows:
            p = sc.forward(encode(tok, r["text_full"])).tolist()
            out.append({h: round(v * SCALE[h], 4) for h, v in zip(HEADS, p)})
    return out


def train(out, train_path, test_path, model=None):
    import torch
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
    random.seed(0)
    torch.manual_seed(0)
    os.makedirs(out, exist_ok=True)
    mp = model_path(model)
    tok = AutoTokenizer.from_pretrained(mp)
    tr, te = load(train_path), load(test_path)
    if os.environ.get("RM_AUX_TRAIN"):
        tr = tr + load(os.environ["RM_AUX_TRAIN"])
    sc = Scorer(mp)
    sc.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    sc.backbone.config.use_cache = False
    data = [(encode(tok, r["text_full"]), *targets(r["labels"])) for r in tr]
    print(f"train {len(data)}, test {len(te)}, max len {max(len(d[0]) for d in data)}, model {mp}", flush=True)
    EPOCHS, BATCH = int(os.environ.get("RM_EPOCHS", "2")), 16
    steps = EPOCHS * math.ceil(len(data) / BATCH)
    opt = torch.optim.AdamW([dict(params=sc.backbone.parameters(), lr=1e-5),
                             dict(params=sc.head.parameters(), lr=1e-4)], weight_decay=0.0, betas=(0.9, 0.95))
    sch = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)
    step, log = 0, open(f"{out}/train_log.jsonl", "w")
    for ep in range(EPOCHS):
        order = list(range(len(data)))
        random.shuffle(order)
        sc.backbone.train()
        for b in range(0, len(order), BATCH):
            tot, n = 0.0, 0
            for i in order[b:b + BATCH]:
                ids, y, m = data[i]
                p = sc.forward(ids)
                yt = torch.tensor(y, device="cuda")
                mt = torch.tensor(m, device="cuda")
                loss = (((p - yt) ** 2) * mt).sum() / mt.sum().clamp(min=1) / len(order[b:b + BATCH])
                loss.backward()
                tot += loss.item()
                n += 1
            torch.nn.utils.clip_grad_norm_(list(sc.backbone.parameters()) + list(sc.head.parameters()), 1.0)
            opt.step()
            sch.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == steps:
                rec = dict(step=step, epoch=ep, loss=round(tot, 5), lr=sch.get_last_lr()[0],
                           max_mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(json.dumps(rec), flush=True)
    fin = f"{out}/final"
    sc.backbone.save_pretrained(fin, safe_serialization=True)
    tok.save_pretrained(fin)
    torch.save(sc.head.state_dict(), f"{fin}/head.pt")
    pred = predict(sc, tok, te)
    with open(f"{out}/test_pred.jsonl", "w") as fo:
        for r, p in zip(te, pred):
            fo.write(json.dumps(dict(spec_id=r["spec_id"], stage=r["stage"], batch=r["batch"], episode=r["episode"],
                                     pred=p)) + "\n")
    report(out, test_path)


def score(out, in_path, out_path):
    from transformers import AutoTokenizer
    fin = f"{out}/final"
    tok = AutoTokenizer.from_pretrained(fin)
    sc = Scorer(fin)
    rows = load(in_path)
    with open(out_path, "w") as fo:
        for r, p in zip(rows, predict(sc, tok, rows)):
            fo.write(json.dumps(dict(key=r["key"], pred=p)) + "\n")


def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2
        i = j + 1
    return r


def pearson(a, b):
    n = len(a)
    if n < 3:
        return None
    ma, mb = sum(a) / n, sum(b) / n
    sa = math.sqrt(sum((x - ma) ** 2 for x in a))
    sb = math.sqrt(sum((x - mb) ** 2 for x in b))
    return None if sa == 0 or sb == 0 else sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)


def spearman(a, b):
    r = pearson(rank(a), rank(b))
    return None if r is None else round(r, 3)


def auc(pos, neg):
    if not pos or not neg:
        return None
    w = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return round(w / (len(pos) * len(neg)), 3)


def aux_report(out, aux_test):
    """placeholder_ok on the held-out placeholder items: AUC (reader fails vs ok), and the threshold table."""
    from transformers import AutoTokenizer
    fin = f"{out}/final"
    tok = AutoTokenizer.from_pretrained(fin)
    sc = Scorer(fin)
    rows = load(aux_test)
    pred = predict(sc, tok, rows)
    ok = [p["placeholder_ok"] for p, r in zip(pred, rows) if r["labels"]["placeholder_ok"] == 1.0]
    bad = [p["placeholder_ok"] for p, r in zip(pred, rows) if r["labels"]["placeholder_ok"] == 0.0]
    thr = {}
    for t in (0.3, 0.4, 0.5, 0.6, 0.7):
        tp = sum(x < t for x in bad)
        fp = sum(x < t for x in ok)
        thr[t] = dict(recall=round(tp / max(1, len(bad)), 3), precision=round(tp / max(1, tp + fp), 3))
    rng = random.Random(0)                      # bootstrap 95% interval of the AUC (2,000 resamples of each class)
    bs = sorted(auc([rng.choice(ok) for _ in ok], [rng.choice(bad) for _ in bad]) for _ in range(2000))
    rep = dict(n_ok=len(ok), n_fails=len(bad), auc=auc(ok, bad), auc_ci95=[bs[49], bs[1949]], thresholds=thr,
               gate_auc_ge_0_75=(auc(ok, bad) or 0) >= 0.75)
    with open(f"{out}/aux_pred.jsonl", "w") as fo:
        for p, r in zip(pred, rows):
            fo.write(json.dumps(dict(key=r["key"], label=r["labels"]["placeholder_ok"], pred=p)) + "\n")
    json.dump(rep, open(f"{out}/aux_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


def report(out, test_path):
    import collections
    te = load(test_path)
    pr = [json.loads(l)["pred"] for l in open(f"{out}/test_pred.jsonl")]
    rep = dict(n=len(te), rho={}, rho_reader_reader={}, mae={})
    for r in te:
        r["labels"]["constraints_met"] = constraints_met(r["labels"])
        if r.get("label_r2"):
            r["label_r2"]["constraints_met"] = constraints_met(r["label_r2"])
    cm = [(p["constraints_met"], r["labels"]["constraints_met"]) for p, r in zip(pr, te)
          if "constraints_met" in p and r["labels"]["constraints_met"] is not None]
    if cm:
        # P(predicted met is higher for a met item than for a not-met one)
        rep["constraints_met_auc"] = auc([a for a, b in cm if b == 1.0], [a for a, b in cm if b == 0.0])
        rep["constraints_met_n"] = dict(met=sum(b == 1.0 for _, b in cm), not_met=sum(b == 0.0 for _, b in cm))
    for h in HEADS:
        if not all(h in p for p in pr):
            continue
        xs = [(p[h], r["labels"][h]) for p, r in zip(pr, te) if r["labels"].get(h) is not None]
        rep["rho"][h] = spearman([a for a, _ in xs], [b for _, b in xs])
        rep["mae"][h] = round(sum(abs(a - b) for a, b in xs) / max(1, len(xs)), 4)
        rr = [(r["labels"][h], r["label_r2"][h]) for r in te if r.get("label_r2") and r["labels"].get(h) is not None
              and r["label_r2"].get(h) is not None]
        rep["rho_reader_reader"][h] = spearman([a for a, _ in rr], [b for _, b in rr])
        rep["n_double_read"] = len(rr)
        # the scorer against the second reader on the same items (comparable to reader-reader)
        sr = [(p[h], r["label_r2"][h]) for p, r in zip(pr, te) if r.get("label_r2") and r["label_r2"].get(h) is not None]
        rep.setdefault("rho_scorer_vs_r2", {})[h] = spearman([a for a, _ in sr], [b for _, b in sr])
    st = collections.defaultdict(lambda: collections.defaultdict(list))
    for p, r in zip(pr, te):
        st[r["stratum"]]["pred"].append(p["rm_target"])
        if r["labels"].get("rm_target") is not None:
            st[r["stratum"]]["label"].append(r["labels"]["rm_target"])
    rep["strata"] = {k: dict(n=len(v["pred"]), pred_mean=round(sum(v["pred"]) / len(v["pred"]), 3),
                             label_mean=round(sum(v["label"]) / max(1, len(v["label"])), 3)) for k, v in st.items()}
    rep["auc_kept_vs_rejected"] = {}
    for t in ("dolly", "math", "corr"):
        pos = [p["rm_target"] for p, r in zip(pr, te) if r["stratum"] == f"{t}_kept"]
        neg = [p["rm_target"] for p, r in zip(pr, te) if r["stratum"] == f"{t}_rej"]
        rep["auc_kept_vs_rejected"][t] = auc(pos, neg)
    rep["gate_rho_ge_0.6"] = (rep["rho"]["rm_target"] or 0) >= 0.6
    json.dump(rep, open(f"{out}/test_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    mode = sys.argv[1]
    {"train": train, "score": score, "report": report, "aux_report": aux_report}[mode](*sys.argv[2:])
