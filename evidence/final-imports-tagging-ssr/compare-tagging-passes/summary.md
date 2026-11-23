# Data Lab first-pass tagging vs two-stage folder-rulebook report (`#13`)

Experiment `folder-rulebook-vs-first-pass-v1` | Execution mode `bounded_contract_fixture` | Execution enabled: `false` | Live paid API executed: `false` | External archive scraped: `false`

- Reviewed `data-lab` commit pin: `b669405fa4bb0582963de8e1340c53bf5f67707d` | Folder tree: `5` folders | Frozen authored items: `12`
- Gold-label & rule-author isolation verified: `true` | Baseline arm: `first-pass-stub-known-cost`

## Filing quality, abstention, disagreement, and `#3` cost accounting

| Arm | Kind | Backend | Filed/Abst/Unsup | Exact agree (bps) | Prec/Rec/F1 (bps) | Over/Under-filing | Disag vs A | Paired delta (bps) | Labeling floor (exact) | Amort rule (x1000) | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| first-pass-stub-known-cost | first_pass_item_tagging | deterministic_stub | 12/0/0 | 5833 | 7333/9166/8147 | 4/1 | 0 | 0 (allowed=true) | 120 (120) | 0 | baseline_reference |
| two-stage-rulebook-known-cost | two_stage_folder_rulebook | deterministic_stub | 11/1/0 | 10000 | 10000/10000/10000 | 0/0 | 5 | 4167 (allowed=true) | 175 (175) | 5000 | filing_agreement_gain |
| two-stage-rulebook-stub-unknown-cost | two_stage_folder_rulebook | deterministic_stub | 11/1/0 | 10000 | 10000/10000/10000 | 0/0 | 5 | 4167 (allowed=true) | 120 (null) | null | inconclusive_incomplete_cost |
| local-model-unavailable-arm | two_stage_folder_rulebook | unavailable | 0/0/12 | null | null/null/null | 0/0 | 12 | null (allowed=false) | 0 (0) | null | unsupported_model_unavailable |

## Separate downstream held-out cohort impact

| Arm | Cohort | Passed/Planned | Pass rate (bps) | Delta vs first-pass (bps) | Cohort verdict |
| --- | --- | --- | --- | --- | --- |
| first-pass-stub-known-cost | heldout-retrieval-in-domain | 13/20 | 6500 | 0 | baseline_reference |
| first-pass-stub-known-cost | heldout-cross-topic-shift | 12/20 | 6000 | 0 | baseline_reference |
| two-stage-rulebook-known-cost | heldout-retrieval-in-domain | 17/20 | 8500 | 2000 | downstream_gain |
| two-stage-rulebook-known-cost | heldout-cross-topic-shift | 12/20 | 6000 | 0 | downstream_inconclusive |
| two-stage-rulebook-stub-unknown-cost | heldout-retrieval-in-domain | 17/20 | 8500 | 2000 | inconclusive_incomplete_cost |
| two-stage-rulebook-stub-unknown-cost | heldout-cross-topic-shift | 12/20 | 6000 | 0 | inconclusive_incomplete_cost |

Rule-authoring cost is counted as a labeling cost and amortized across filed items; missing or stub cost is never coerced to zero, and definite budget overflow takes precedence over incomplete cost. Tagging agreement is kept strictly separate from downstream held-out cohort impact. No X/Instagram archive was scraped, no paid Anthropic/Apify API ran, and `#13` remains separate from `#14` (SSR) and `#9` (Jev). The empty `COMPLETE` marker denotes artifact publication only.
