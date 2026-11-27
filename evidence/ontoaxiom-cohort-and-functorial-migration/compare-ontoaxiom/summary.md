# Data Lab OntoAxiom (`arXiv:2512.05594`) & Functorial Migration (`arXiv:1602.03501`) Report

Experiment `ontoaxiom-cohort-v1` (`default_off_contract_fixture`). Default-off enforced: `true` | Live LLM enabled: `false` | External network enabled: `false` | Gold withheld: `true` | Author claims non-gating: `true`.

## Cohort Conservation & Transitive Split Quarantine (`#4`)

- Total pinned axioms: `27` = `4` train_admitted + `1` cross_split_quarantined + `1` unknown_cost_excluded + `1` duplicate_excluded + `20` held_out_eval
- Held-out `evaluated_set_sha256`: `273218888899f4a8a938c2521a11592f42c822de243c4c8efa274e81712dc671`

## Arm Comparison across 5 OntoAxiom Axiom Types (`subclass`, `disjoint`, `subproperty`, `domain`, `range`)

| Arm | Kind | Verdict | Eval/Total | TP/FP/FN/TN | Precision (bps) | Recall (bps) | F1 (bps) | Delta vs Schema (bps) | Delta vs AutoOnto (bps) | Label Units | 6-Dim Cost | Cost/TP (milli) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| schema-curated-baseline | schema_curated_baseline | baseline | 20/20 | 5/1/5/9 | 8333 | 5000 | 6250 | 0 | -1118 | 20 | 60 (0 unknown) | 12000 |
| auto-ontology-matched | auto_ontology | gain | 20/20 | 7/2/3/8 | 7777 | 7000 | 7368 | 1118 | 0 | 32 | 92 (0 unknown) | 13142 |
| bounded-axiom-induction | bounded_axiom_induction | gain | 20/20 | 9/1/1/9 | 9000 | 9000 | 9000 | 2750 | 1632 | 40 | 120 (0 unknown) | 13333 |
| unavailable-external-llm | unavailable_external_runtime | unavailable_external_runtime | 0/20 | 0/0/0/0 | n/a | n/a | n/a | n/a | n/a | 0 | floor 20 (3 unknown) | n/a |

## Functorial Migration & Negative Controls (`#17` / `#16`)

- Cohort import/evolution `ontoaxiom-v1-to-v2-lossless` (`ontoaxiom-cohort-v1 -> ontoaxiom-cohort-v2`): rows `source=57`, `Sigma_F=57`, `Delta_F(Sigma_F)=57`, `Pi_F=57` (dropped `0`), `lossless=true`, `round_trip_unit_isomorphism=true`, `lineage_equivalence_preserved=true`
- Negative controls: `default_off_runtime_check_passed=true`, `leakage_quarantine_check_passed=true`, `lossless_migration_check_passed=true`, `lossy_orphan_migration_caught=true`, `unavailable_runtime_separated=true`

Scope note: Pinned OntoAxiom (`arXiv:2512.05594`) and Functorial Data Migration (`arXiv:1602.03501`) references are strictly non-gating. No live external LLM API or network download executed. Empty `COMPLETE` confirms artifact publication only.
