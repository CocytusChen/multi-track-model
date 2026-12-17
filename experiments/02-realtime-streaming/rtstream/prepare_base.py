"""Make the Exp 02 base checkpoint: Qwen3-1.7B + the 42 marker tokens (ids 151669-151710, unused embedding rows) with
D2 initialisation (mean embedding of the plain-text spelling, rescaled to the median text-token norm; embeddings are
tied, so the output rows follow). Writes model + tokenizer to OUT and prints the marker norms for the record.
Usage: python -m rtstream.prepare_base [BASE_MODEL] OUT_DIR   (training venv; CPU)
"""

from __future__ import annotations

from rtstream import paths as rtpaths
from rtstream.checkpoint import load_hf

import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .format import BASE_VOCAB, MARKERS, extend_tokenizer, init_marker_embeddings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", nargs="?", default=rtpaths.base_model())
    parser.add_argument("out")
    args = parser.parse_args()
    base, out = args.base, args.out
    tok = extend_tokenizer(AutoTokenizer.from_pretrained(base, **rtpaths.hf_kwargs(base)))
    model = load_hf(AutoModelForCausalLM, base, dtype=torch.bfloat16)
    assert model.get_input_embeddings().weight.shape[0] >= BASE_VOCAB + len(MARKERS)
    init_marker_embeddings(model, tok)
    assert model.get_output_embeddings().weight.data_ptr() == model.get_input_embeddings().weight.data_ptr(), "untied"
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    E = model.get_input_embeddings().weight.float()
    norms = {m: round(E[tok.convert_tokens_to_ids(m)].norm().item(), 3) for m in MARKERS}
    json.dump(dict(base=base, markers=len(MARKERS), first_id=BASE_VOCAB, norms=norms), open(os.path.join(out, "rt_markers.json"), "w"),
              indent=1)
    print("marker norms min / max", min(norms.values()), max(norms.values()), "->", out)


if __name__ == "__main__":
    main()
