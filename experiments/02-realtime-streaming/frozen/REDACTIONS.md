# Frozen document redactions

Line numbers are one-based and apply to both copies. Each edit is listed below.

## N1c qualification amendment

| File | Original SHA-256 | Release SHA-256 |
|---|---|---|
| [n1c_amended_qualification.json](n1c_amended_qualification.json) | `48c259f6e035348267581e6bd8470193024057a5ffd6d7229bcb68385056be39` | `943eba8a75a71f4b00bca4645a0cbbdb67a6d0f645c4795fadeb0ac6a5613ac9` |

| Line | Removed string class | Replacement |
|---|---|---|
| 46 | Internal coordination role and workspace reference | `Study coordinator` |

To verify a historical run, set `B38_AMENDMENT` to the original file and `B38_AMENDMENT_SHA256` to its original digest. To use the bundled amendment, supply its path and release digest with the same variables.

## N1d160 confirmation preregistration

| File | Original SHA-256 | Release SHA-256 |
|---|---|---|
| [n1d160_confirmation_preregistration.md](n1d160_confirmation_preregistration.md) | `6647893b992f2afb2e772a10d6a9bbeca0a1e18a401e6adc9a80d1b022392b21` | `8a83d30bee85dc2b58fd749e46b379b17c345c80aef7984dcaba0fe7a6f9a165` |

| Line | Removed string class | Replacement |
|---|---|---|
| 3 | Internal approval attribution | `by the study coordinator` |
| 12 | Internal budget approval attribution | `by the study coordinator` |

The confirmation reader verifies the bundled preregistration by default. To verify a historical run, set `RTSTREAM_N1D160_PREREGISTRATION` to the original file. Historical receipts identify the original Git blob as `406cadc303263f8b308b29a3c290cb01e6720a51`.

## Build 3 preregistration

| File | Original SHA-256 | Release SHA-256 |
|---|---|---|
| [build3_preregistration.md](build3_preregistration.md) | `c83a97b9232a40877592e8c7d558d87cde5d09f248f3ae41a49b81ce59086f52` | `8a05ae15f3f147f11dda0d73151054e869b2bb4f4856d091e0c8d85d0960337f` |

| Line | Removed string class | Replacement |
|---|---|---|
| 3 | Personal pattern | `[attribution redacted]` |
| 4 | Coordination name | `the study coordinator's` |
| 4 | Internal path or document name | `silence policy v4 document` |
| 5 | Internal path or document name | `MDE table` |
| 5 | Internal path or document name | `v4 MDE receipt` |
| 6 | Internal path or document name | `build plan draft` |
| 11 | Internal path or document name | `final checkpoint` |
| 12 | Internal path or document name | `frozen reference decodes` |
| 19 | Internal path or document name | `v4 acknowledgement validation` |
| 57 | Internal path or document name | `judge preregistration document` |
| 108 | Internal path or document name | `frozen held-out phrases file` |
| 110 | Coordination name | `study coordinator;` |
| 119 | Agent name | `(power analysis)` |
| 119 | Internal path or document name | `v4 pooled collision receipt` |
| 129 | Coordination name | `study coordinator;` |
| 133 | Coordination name | `the study coordinator's` |
| 136 | Coordination name | `study coordinator and` |
| 168 | Coordination name | `the study coordinator is told` |
| 169 | Coordination name | `, study coordinator)` |
| 172 | Coordination name | `(study coordinator)` |
| 173 | Personal pattern | `[attribution redacted]` |
| 174 | Internal path or document name | `N1d160 r3 reference decodes` |
| 175 | Internal path or document name | `the r3 pooled collision receipt and table` |
| 187 | Internal path or document name | `r3 paired comparison` |
| 192 | Coordination name | `(Study coordinator,` |
| 194 | Coordination name | `study coordinator;` |
| 200 | Internal path or document name | `gate_n1d160 rescore observations` |
| 200 | Internal path or document name | `collision_c r3 rescore observations` |
| 207 | Coordination name | `the study coordinator is told` |
| 213 | Internal path or document name | `N1d160 amended arm-2 limits` |
| 214 | Coordination name | `to the study coordinator first` |
| 224 | Coordination name | `to the study coordinator.` |
| 225 | Coordination name | `study coordinator;` |
| 228 | Internal path or document name | `timing comparison candidate receipt` |
| 238 | Coordination name | `study coordinator;` |
| 241 | Internal path or document name | `N1d160 RL gate` |
| 247 | Internal run name | `amended arm-2 run` |
| 252 | Coordination name | `the study coordinator is told` |
