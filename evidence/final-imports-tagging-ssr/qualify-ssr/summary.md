# Data Lab Semantic Similarity Rating (SSR) qualification report (`#14`)

Experiment `ssr-pinned-qualification-v1` | Execution mode `default_off_contract_fixture` | Execution enabled: `false` | Commercial API called: `false`

- Paper pin: `arXiv:2510.08338v3` | Package pin: `pymc-labs/semantic-similarity-rating@86dcd2597c7824e4fd6546b884c5500c43a4b022(v1.1.0)`
- Upstream anomalies recorded: license conflict (`Apache-2.0` vs `MIT`): `true` | `__init__.py` version mismatch (`1.0.0` vs `v1.1.0`): `true`
- Upstream test accounting: embedding mode `passed` | text mode `skipped_model_not_local`
- Non-gating only: `true` | Separate from independent task checkers: `true`
- Reference sets averaged: `2` | Secondary local embedder: `unsupported_no_second_local_embedder` (`none_local_secondary_embedder_not_installed`)
- Cost floor: `25` units (complete: `true`, budget exceeded: `false`)
- Verdict: `non_gating_qualification_passed`

## Qualification checks

| Valid 5-pt PMFs (10000 bps) | Monotonicity (pos > neu > neg) | Calibration bands | Paraphrase invariance | Prompt sensitivity | Negation flip | Degenerate uniform |
| --- | --- | --- | --- | --- | --- | --- |
| true | true | true | true | true | true | true |

## Averaged five-point probability distributions (bps)

| Response | Polarity | Averaged PMF [1..5] (bps) | Sum | Expected (milli) | Calibrated |
| --- | --- | --- | --- | --- | --- |
| resp-pos-base | strongly_positive | [0,68,650,2940,6342] | 10000 | 4556 | true |
| resp-pos-paraphrase | strongly_positive | [0,79,721,2995,6205] | 10000 | 4533 | true |
| resp-pos-prompt-shift | strongly_positive | [0,149,858,3070,5923] | 10000 | 4477 | true |
| resp-neutral | neutral | [0,1917,6167,1916,0] | 10000 | 3000 | true |
| resp-neg-base | strongly_negative | [6342,2940,650,68,0] | 10000 | 1444 | true |
| resp-negated-positive | negated_positive_adversarial | [5759,3212,837,192,0] | 10000 | 1546 | true |
| resp-degenerate-orthogonal | degenerate_uniform | [2000,2000,2000,2000,2000] | 10000 | 3000 | true |

SSR is strictly non-gating and kept separate from independent task checkers and `#13` folder filing. Authors' 90% correlation-attainment, KS similarity, and 57-survey human panel claims are unverified non-gating related work and are never restated as '90% accuracy'. No commercial embedding API or live consumer-survey LLM was called, unknown costs are never coerced to zero, definite budget overflow takes precedence over incomplete cost, and the empty `COMPLETE` marker denotes artifact publication only.
