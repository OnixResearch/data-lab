# Data Lab STAR RT-J relational in-context comparison (`#11`)

Experiment `star-rtj-relbench-incontext-default-off-v1` (`execution_mode`: `default_off_contract_fixture`, `execution_enabled`: `false`). Verdict: `default_off_contract_verified_no_live_adapter_executed`.

- Pre-score pins verified: `true`
- Example-set parity verified (`example_set_sha256` matched at every budget): `true`
- Split isolation verified: `true`
- Frozen tasks: 6 (5 `independently_verified`, 1 `llm_generated_unverified`); THE JOIN LLM-generated pretraining tasks explicitly called out as generated rather than independently verified.
- Upstream claims (`~10x fewer examples`, RelBench leaderboard) used as targets: `false` (non-gating related work only).

## Complete-population task results across example-budget grid

| Arm | Kind | Budget | Evaluated/Total | Coverage / Delta (bps) | Fail/Abstain/Unsup | Mean Error (bps) | Unqualified Delta (bps) | Paired Common (n / delta bps) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rt-j-incontext | relational_in_context_rt_j | 8 | 4/6 | 6666 (0) | 0/1/1 | 2700 | -387 | 4 / -387 |
| rt-j-incontext | relational_in_context_rt_j | 32 | 4/6 | 6666 (0) | 0/1/1 | 2425 | -237 | 4 / -237 |
| rt-j-incontext | relational_in_context_rt_j | 128 | 3/6 | 5000 (-1666) | 1/1/1 | 2150 | null (unequal-set) | 3 / -33 |
| flattened-table-baseline | flattened_table_baseline | 8 | 4/6 | 6666 (0) | 0/1/1 | 3087 | 0 | 4 / 0 |
| flattened-table-baseline | flattened_table_baseline | 32 | 4/6 | 6666 (0) | 0/1/1 | 2662 | 0 | 4 / 0 |
| flattened-table-baseline | flattened_table_baseline | 128 | 4/6 | 6666 (0) | 0/1/1 | 2262 | 0 | 4 / 0 |

Boundary note: execution is strictly default-off (`execution_enabled: false`, `live_adapter_executed: false`). No RelBench dataset import, HuggingFace weight download, or relational foundation-model adapter runs in Data Lab. RSI Lab retains learner training; Inference Lab retains serving measurements.
