# N1d160 confirmation read: pre-registration (12 Dec 2026)

This was committed before any confirmation run, and before the exact-[r] smoke. It was approved by the study coordinator on 12 Dec 2026.

## Setup
- **Checkpoint:** N1d160, the same weights as the primary read.
- **Decode:** native tsample with **exact p([r])** from the opt-in exact-[r] switch, not top-20. This is the decode we will deploy and the one RL will roll out.
- **Order:** merge exact-[r], then merge smoke rule v2, then run the smoke under v2 in exact mode, then the read.
  - The smoke must pass v2 with no waivers.
  - The smoke and the read use the same request builder, p-extraction and switches. The read refuses mismatched settings.
- **Seeds:** 2 and 3, written to a separate directory. Same suites, items and keep rule v2 as the primary read.
- **Budget:** the line ceiling is 6.5 GPU-h (raised by the study coordinator from 6.0). The line has used 4.71 GPU-h so far.

## Primary criterion
Keep rule v2 on the exact-decode s2 + s3 read alone:

| metric | bar |
|---|---|
| null | ≤ 2.8 |
| mid | ≤ 5.3 |
| too early | ≤ 16.8 |
| punct too late | ≤ 22.8 |
| punct no-reply | ≤ 3.0 |
| gsm8k | ≥ 71.2 |
| corr | ≥ 70.5 |
| Dolly | ≥ 59.7 |
| absorption strict | ≥ 49.8 |

## Claims
- **"Confirmed":** s2 + s3 passes every metric, **and** the pooled s0–s3 mid is ≤ 5.3.
  - Pooled mid = flagged items / eligible items, summed over the four seeds.
  - Report item-bootstrap 95% CIs (percentile) for s2 + s3 mid and for pooled s0–s3 mid.
  - The bootstrap resamples suite × item clusters with replacement, keeping all seeds of an item together: 10,000 replicates, seed `n1d160/confirm`.
  - The report states that the pool mixes top-20 decode (s0, s1) with exact decode (s2, s3). The predicted difference from truncation is +0.036 pt on mid (957facf).
- **"At the bar", not a pass:** every other metric passes, and s2 + s3 mid exceeds 5.3 by less than the half-width of its bootstrap CI.
- **"Not confirmed":** any other failure, including a mid failure larger than its CI half-width. The primary pass (77ef682) is still reported, together with the failed confirmation.

## Disclosure (verbatim in the report)
This is the third native candidate read on these eval items. N1c failed at mid 5.92 (s01); N1d160 passed at 5.00 (s01). The N1c vs N1d160 difference in mid is within noise, so no improvement in mid is claimed.
