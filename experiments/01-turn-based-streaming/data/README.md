# data/: small files read from the source tree

The bulk data (traces, CF groups, items) is published as a Hugging Face dataset; see [../docs/data.md](../docs/data.md).
This directory holds only small files that the code reads from the source tree:

- `mixes/<mix>.ids.jsonl`: the line-by-line composition of each SFT mix (rebuilt with `scripts/data/assemble_mixes.py`).
- `dolly/manifests/*.json`, `squad_hotpotqa/manifests/*.json`: exclusion key lists (ids only, no source text).
- `ami_pauses/`: the AMI pause pmfs and the headset-audio sample list. Derived statistics of the AMI Meeting Corpus:
  "AMI Meeting Corpus, AMI Consortium (https://groups.inf.ed.ac.uk/ami/corpus/), licensed under CC BY 4.0."
  No AMI text or audio is included.

The manifests and the AMI files are written by `scripts/data/make_manifests.py`. The other files here are released
under the code licence (Apache-2.0).
