# OntoAxiom cohort comparison (`#16`) and functorial migration invariants (`#17`)

## Why

1. **`#16` (OntoAxiom, `arXiv:2512.05594`, beside `#6`)**: Data Lab's HRIS ontology comparison (`#6`) evaluates schema, curated metadata, and Auto Ontology on SQL/query tasks, but lacks an independent multi-axiom benchmark covering **subclass, disjoint, subproperty, domain, and range** axiom induction with `#3` 6-dimension labeling cost accounting and clean separation of unavailable external LLM APIs (`unavailable_external_runtime`).
2. **`#17` (Algebraic Databases & Functorial Data Migration, Spivak et al., `arXiv:1602.03501`, beside `#4`)**: Cohort import and schema evolution (`v1 -> v2`) require provable lossless round-trip and lineage-preservation guarantees beyond ad-hoc string keys—formalizing schemas as categories, migrations along $F : \mathcal{C} \to \mathcal{D}$ via $\Delta_F$, $\Sigma_F$, and $\Pi_F$, and checking $\Delta_F(\Sigma_F(I)) \cong I$ with zero orphan foreign keys or cross-split lineage collapses (cross-linked with `OnixResearch/schema-migration-core`).

## Hypothesis

1. Under a strictly default-off, SHA-256-verified, split-quarantined OntoAxiom cohort (`27` records covering all 5 axiom types) and matched `#3` labeling/6-dimension budgets, `bounded_axiom_induction` improves held-out multi-axiom F1 over both `schema_curated_baseline` and `auto_ontology` (`#6`) while keeping `unavailable_external_runtime` cleanly separated without inventing zero-accuracy numbers or hiding unknown API costs.
2. Executing `check_functorial_migration_invariants` on cohort import/schema evolution proves lossless $\Delta_F \circ \Sigma_F$ round-trip isomorphism and SHA-256 lineage preservation on valid embeddings while catching lossy object/key collapses, dropped attributes, path-equation violations, and orphan foreign keys on executable negative controls.

## Common eligibility gate, changed factor, and held-constant budgets

- **Common pre-policy gate**:
  1. Strict default-off & non-gating pins (`default_off_enforced = true`, `live_llm_execution_enabled = false`, `external_network_fetch_enabled = false`, `gold_withheld_from_inducer = true`, `author_claims_non_gating = true`, `no_unverified_f1_targets = true`) plus FIPS 180-4 SHA-256 verification on every axiom record.
  2. Undirected transitive split-lineage closure over `(axiom_id, family, content_key, parent_axiom_id, entity_signature)` and `held_out_families` before admission/induction.
  3. Unknown-cost exclusion (`label_cost_units == null`, never `0`) and exact `content_key` deduplication.
- **Changed factor**: Axiom induction arm (`schema_curated_baseline`, `auto_ontology`, opt-in `bounded_axiom_induction`, and `unavailable_external_runtime`) and schema mapping functor $F : \mathcal{C} \to \mathcal{D}$ (`lossless` vs `lossy/orphan` negative control).
- **Held-constant budgets**: Identical frozen `expected_eval_set_sha256` (`20` held-out axioms: `4` each across `subclass`, `disjoint`, `subproperty`, `domain`, `range`), `matched_label_budget_units = 50`, and `matched_six_dim_cost_budget_units = 150` (`#3` 6-dimension costs with `unknown != 0` and definite overflow checked before incomplete cost).

## Metric populations

1. **Cohort conservation**: `total_records == train_admitted + cross_split_quarantined + unknown_cost_excluded + duplicate_excluded + held_out_eval`.
2. **Per-arm & per-axiom-type evaluation**: `tp`, `fp`, `fn`, `tn`, `abstained`, `unavailable`, integer `precision_bps`, `recall_bps`, `f1_bps`, `delta_f1_vs_schema_curated_bps`, `delta_f1_vs_auto_ontology_bps`, `label_units_per_tp_milli`, `six_dim_cost_per_tp_milli`, and `#3` `definite_budget_exceeded` / `all_costs_complete`.
3. **Functorial migration & negative controls**: `source_row_count`, `sigma_row_count`, `delta_sigma_row_count`, `pi_row_count`, `pi_dropped_rows`, `referential_integrity_ok`, `path_equations_preserved`, `functor_injective_on_objects`, `round_trip_unit_isomorphism`, `lineage_equivalence_preserved`, `lossless`, plus `default_off_runtime_check_passed`, `leakage_quarantine_check_passed`, `lossy_orphan_migration_caught`, and `unavailable_runtime_separated`.

## Change

1. Add `check_functorial_migration_invariants` and unit tests in `src/equivalence.rs` (`#17`).
2. Add `src/ontoaxiom.rs` and `ontoaxiom_comparison_v1` in `src/fixture_batch4.rs` (re-exported in `src/fixture.rs`) (`#16`).
3. Wire `data-lab compare-ontoaxiom [--input FILE] --out NEW_DIRECTORY` into `src/lib.rs` and `src/main.rs`.
4. Add `tests/ontoaxiom_functorial.rs` and extend `tests/cli.rs`; update `docs/source-review.md`, `README.md`, and `openspec/README.md`; publish byte-identical retained evidence under `evidence/ontoaxiom-cohort-and-functorial-migration/`.

## Scope and limits

- Pure deterministic Rust (`unsafe_code = "forbid"`, zero floats, zero new crates; `Cargo.toml`, `Cargo.lock`, `flake.nix`, and `flake.lock` untouched).
- Built-in fixture is `default_off_contract_fixture`; zero live LLM API calls or network downloads execute in Data Lab.
- Pinned papers (`arXiv:2512.05594`, `arXiv:1602.03501`) and `OnixResearch/schema-migration-core` are strictly non-gating references.
