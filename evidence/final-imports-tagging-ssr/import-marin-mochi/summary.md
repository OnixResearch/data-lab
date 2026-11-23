# Data Lab Marin Mochi intermediate-checkpoint import report (`#12`)

Cohort `marin-mochi-535b-phase-cohort-v1` | Execution mode `default_off_external_import` | Execution enabled: `false` | Local fetch enabled: `false` | Weights downloaded: `false`

- Hugging Face repo: `open-athena/Marin-Mochi-535B-A23B`
- Tokenizer pin: `marin-community/marin-tokenizer@a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2` | License: `OpenMDW-1.1`
- Retained phases: `final_release_main, long_context_extension_128k, midtraining_context_32k, pretraining_base_4k` | Final release export present: `true`
- Verdict: `inconclusive_incomplete_cost`

## Complete candidate snapshot filter conservation

| Total | Retained | Outside phase subset | Missing manifest pin | Unknown cost | Contamination/split leak | Duplicate |
| --- | --- | --- | --- | --- | --- | --- |
| 7 | 4 | 1 | 1 | 1 | 0 | 0 |

## Cost, payload, and optional probe accounting

- Known payload floor (retained): `4280000000000` bytes (complete: `true`)
- Known cost floors (subset): transfer `500`, storage `600`, eval `0` units
- Any unknown cost in subset: `true` | Definite budget exceeded: `false`
- Optional probe arm present: `true` | Loader qualified: `false` | Probes: `2` total (`0` evaluated, `1` failed_load, `1` contamination_risk_blocked, `0` abstained_unsupported)

Weights remain out of git and local fetching is strictly default-off without overwriting prior checkouts. Authors' missing or withdrawn benchmark scores are never imported as lab results, unknown costs are never coerced to zero, definite ceiling overflow takes precedence over incomplete cost, and the empty `COMPLETE` marker denotes artifact publication only.
