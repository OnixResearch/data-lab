# Data Lab HRIS ontology comparison (`#6`)

Experiment `hris-auto-ontology-comparison-v1` (`execution_mode`: `authored_contract_fixture`). Wholly synthetic HRIS schema: 8 tables, 3 discriminating database instances, 12 questions (2 `dev_pilot`, 10 `final_eval`). Overall recommendation: **NO-GO**.

## Condition outcomes (`final_eval`)

| Condition | Kind | Rev1 Correct | Rev2 Changed | Rev2 Unaffected | Rev2 WrongExec | Rev2 Stale | Caught Multi-Inst | Healthy | Total Cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| schema-only-no-tool | schema_only_no_tool | 4/10 (4000 bps) | 1/5 | 2/5 | 3 | 0 | 1 | true | 180 |
| curated-synthetic-matched | curated_metadata_matched_scaffold | 8/10 (8000 bps) | 3/5 | 4/5 | 0 | 0 | 0 | true | 480 |
| auto-ontology-matched | auto_ontology_matched_scaffold | 8/10 (8000 bps) | 3/5 | 4/5 | 0 | 1 | 1 | true | 585 |
| auto-ontology-upstream-e2e | auto_ontology_upstream_end_to_end | 8/10 (8000 bps) | 3/5 | 4/5 | 0 | 1 | 1 | true | 695 |
| aux-exemplar-treatment | auxiliary_exemplar_treatment | 8/10 (8000 bps) | 3/5 | 4/5 | 0 | 0 | 0 | true | 611 |

## Paired comparisons

| Pair | Scope | Isolates Metadata | Fixes/Regressions | Net Delta (bps) | WrongExec Delta | Candidate Stale | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| matched_scaffold_curated_vs_auto_ontology | hris-meta-rev1 | true | 1/1 | 0 | 0 | 0 | **NO-GO** |
| matched_scaffold_curated_vs_auto_ontology | rev2_changed_questions | true | 0/0 | 0 | 0 | 1 | **NO-GO** |
| matched_scaffold_curated_vs_auto_ontology | rev2_unaffected_questions | true | 0/0 | 0 | 0 | 0 | **NO-GO** |
| upstream_end_to_end_no_tool_vs_tool_using | hris-meta-rev1 | false | 4/0 | 4000 | -3 | 0 | **INCONCLUSIVE** |

Overall rationale: Matched-scaffold gate returned NO-GO (rev1: net accuracy delta (0 bps) did not meet frozen threshold (500 bps); rev2_changed: candidate emitted 1 stale-certified/stale-provenance answers (threshold <= 0); rev2_unaffected: net accuracy delta (0 bps) did not meet frozen threshold (500 bps))

Scope boundary: built-in `authored_contract_fixture` verifies Data Lab's `#6` comparison contract deterministically in pure Rust. No Postgres/pgvector database, NVIDIA Auto Ontology stack, or live LLM executed in Data Lab; Inference Lab retains model execution and Memory Lab `#3` retains persistent correction policy.
