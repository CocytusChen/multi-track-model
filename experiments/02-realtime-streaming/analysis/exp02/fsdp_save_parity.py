"""B5 (review 26 Nov): the FSDP final save, checked. RUN is an smodel.train output trained with --fsdp and
RT_SAVE_PARITY=1 (RUN/parity_inmem.pt: the in-memory logits on the probe texts, full parameters summoned). This loads
RUN/final with transformers (one GPU, bf16 autocast as in training) and compares:
  keys        the saved safetensors keys vs the base model's (HF layout; no FSDP / wrapper prefixes)
  logits      max |diff| and the argmax agreement per probe text, reloaded vs in memory
Pass: identical key sets (tied lm_head allowed to be absent on one side) and, reloaded upcast to fp32 (the in-memory
reference had fp32 masters under bf16 autocast), argmax agreement 100% with max |diff| below 0.1. The bf16 reload is
reported too (first smoke, 26 Nov: argmax 100%, max |diff| 0.6-1.2: the bf16 residual stream). Exit 0 / 3.
Usage (training venv, one GPU): PYTHONPATH=. python analysis/exp02/fsdp_save_parity.py RUN BASE_MODEL_DIR OUT.json
"""

from rtstream.checkpoint import load_hf
import glob
import json
import os
import sys

import torch


def keys_of(d):
    from safetensors import safe_open
    ks = set()
    for f in glob.glob(os.path.join(d, "*.safetensors")):
        with safe_open(f, "pt") as fh:
            ks |= set(fh.keys())
    return ks


def tensor_check(run, final):
    """RUN/parity_tensors.json (smodel.train.save_parity_tensors: in-memory bf16 vs gathered, with hashes)
    against the saved safetensors: every saved tensor's hash must equal the gathered one, every in-memory parameter must
    be bit-identical to it, and a tied lm_head.weight must equal model.embed_tokens.weight. None without the file."""
    p = os.path.join(run, "parity_tensors.json")
    if not os.path.exists(p):
        return None
    from safetensors import safe_open
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    from smodel.train import bf16_hash
    ref = json.load(open(p))
    saved = {}
    for f in glob.glob(os.path.join(final, "*.safetensors")):
        with safe_open(f, "pt") as fh:
            for k in fh.keys():
                saved[k] = bf16_hash(fh.get_tensor(k))
    bad_mem = sorted(k for k, r in ref["params"].items() if not r["bit_identical"])
    exp = {k: r["gathered_hash"] for k, r in ref["params"].items()}
    exp.update(ref.get("gathered_only", {}))
    bad_file = sorted(k for k, h in exp.items() if saved.get(k) != h)
    tied = ("lm_head.weight" not in saved) or saved.get("lm_head.weight") == saved.get("model.embed_tokens.weight")
    worst = max((r["max_abs_diff"] or 0.0) for r in ref["params"].values())
    return dict(n_params=len(ref["params"]), mem_vs_gathered_not_identical=bad_mem[:10], n_mem_bad=len(bad_mem),
                gathered_vs_file_mismatch=bad_file[:10], n_file_bad=len(bad_file), max_abs_diff_mem_vs_gathered=worst,
                lm_head_equals_embed=tied, **{"pass": not bad_mem and not bad_file and tied})


def main(run, base, out):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    final = os.path.join(run, "final")
    ref = torch.load(os.path.join(run, "parity_inmem.pt"))
    ks, kb = keys_of(final), keys_of(base)
    tied = {"lm_head.weight"}
    key_ok = (ks - tied) == (kb - tied)
    tok = AutoTokenizer.from_pretrained(final)

    def probe(dtype):
        m = load_hf(AutoModelForCausalLM, final, torch_dtype=dtype).cuda().eval()
        rows = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for t, lg in zip(ref["texts"], ref["logits"]):
                ids = torch.tensor([tok(t, add_special_tokens=False)["input_ids"]], device="cuda")
                new = m(input_ids=ids).logits.float().cpu()
                rows.append(dict(text=t[:40], max_abs=round(float((new - lg).abs().max()), 4),
                                 mean_abs=round(float((new - lg).abs().mean()), 5),
                                 argmax_agree=float((new.argmax(-1) == lg.argmax(-1)).float().mean())))
        del m
        torch.cuda.empty_cache()
        return rows
    # the in-memory reference ran fp32 master weights under bf16 autocast (embeddings, norms and the residual stream
    # in fp32); the fair reload is the saved bf16 weights upcast to fp32 under the same autocast. A bf16 reload (as
    # inference loads it) keeps the residual stream in bf16 and differs by up to ~1 logit: reported, not the test.
    rows = probe(torch.float32)
    rows_bf16 = probe(torch.bfloat16)
    rep = dict(keys_saved=len(ks), keys_base=len(kb), key_sets_equal=key_ok,
               only_saved=sorted(ks - kb)[:5], only_base=sorted(kb - ks)[:5], probes_fp32_reload=rows,
               probes_bf16_reload=rows_bf16)
    rep["pass"] = key_ok and all(r["argmax_agree"] == 1.0 and r["max_abs"] < 0.1 for r in rows)
    rep["tensors"] = tensor_check(run, final)
    if rep["tensors"] is not None:
        rep["pass_tensors"] = rep["tensors"]["pass"]
    json.dump(rep, open(out, "w"), indent=1)
    print(json.dumps(rep, indent=1))
    sys.exit(0 if rep["pass"] else 3)


if __name__ == "__main__":
    main(*sys.argv[1:])
