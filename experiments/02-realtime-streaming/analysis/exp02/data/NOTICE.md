# Notice: quoted source text in the contamination-review files

`contam_accepted_residual.jsonl` (56 records) and `contam_accepted_rekey.jsonl` (24 records) record the train /
evaluation pairs that the decontamination check flagged and that a review accepted as different problems (field
`reason`). `analysis/exp02/p3v3_mix_gate.py` reads them. Each record quotes two questions; no replies or model
outputs are included.

| field | quoted text | records | source | licence |
|---|---|---:|---|---|
| `train_q` | request of a training item (the source question, with our request wording where the row had one) | 60 | databricks-dolly-15k | CC BY-SA 3.0 |
| `train_q` | as above | 10 | GSM8K, train split | MIT |
| `train_q` | as above | 10 | MATH (Hendrycks et al.), train split | MIT |
| `eval_q` | the evaluation question it was compared with | 60 | databricks-dolly-15k | CC BY-SA 3.0 |
| `eval_q` | as above | 10 | GSM8K, test split | MIT |
| `eval_q` | as above | 10 | MATH-500 (a subset of the MATH test split) | MIT |

The Dolly text is redistributed under CC BY-SA 3.0. Dolly: Databricks, "databricks-dolly-15k",
https://huggingface.co/datasets/databricks/databricks-dolly-15k. GSM8K: Cobbe et al. (2021),
https://huggingface.co/datasets/openai/gsm8k. MATH: Hendrycks et al. (2021); MATH-500:
https://huggingface.co/datasets/HuggingFaceH4/MATH-500. The other fields (`id`, `kind`, `eval_set`, `eval_id`,
`reason`, `rekey_of`) are ours. Sources and licences of all data are listed in [../../../docs/data.md](../../../docs/data.md)
section 2.
