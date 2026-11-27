# Design

## Pure core vs imperative shell

- **`src/equivalence.rs` (`#17`)**: Defines `AlgebraicSchema`, `SchemaMappingFunctor`, `AlgebraicInstance`, `FunctorialMigrationReport`, `MigrationViolationKind`, and `check_functorial_migration_invariants`. Executes $\Sigma_F(I)$ (left Kan pushforward), $\Delta_F(\Sigma_F(I))$ (pullback round-trip unit $\eta_I$), and $\Pi_F$ fiber completeness checks, verifying referential integrity, path equations, object/key injectivity, and SHA-256 lineage equivalence. Existing `qualify-equivalence-keys` outputs remain 100% byte-identical.
- **`src/ontoaxiom.rs` (`#16`)**: Pure deterministic parser, validator, transitive split quarantine, `#3` six-dimension cost evaluator, 5-axiom-type (`subclass`, `disjoint`, `subproperty`, `domain`, `range`) evaluator, and report/markdown formatter (`data-lab.ontoaxiom-comparison-input.v1` -> `data-lab.ontoaxiom-comparison.v1`), calling `check_functorial_migration_invariants` on both the lossless cohort migration and an executable lossy/orphan negative control.
- **`src/fixture_batch4.rs` & `src/main.rs`**: Adds `ontoaxiom_comparison_v1()` and CLI dispatch `compare-ontoaxiom [--input FILE] --out NEW_DIRECTORY` reusing `read_bounded_utf8` and `publish_artifacts`.

## Pinned references (strictly non-gating)

- OntoAxiom (`#16`): `https://arxiv.org/abs/2512.05594` (logged beside `#6` Auto Ontology, `unverified_non_gating`).
- Algebraic Databases and Functorial Data Migration (`#17`): Schultz, Spivak, Vasilakopoulou, Wisnesky, `https://arxiv.org/abs/1602.03501`, cross-linked beside `#4` and `https://github.com/OnixResearch/schema-migration-core`.

## Key invariants

1. **Default-off enforcement**: `default_off_enforced == false`, `live_llm_execution_enabled == true`, `external_network_fetch_enabled == true`, or `gold_withheld_from_inducer == false` are rejected; runtime probe confirms `BoundedAxiomInduction` with `induction_opt_in = false` yields `0` evaluated predictions, `0` label units, and `default_off_inactive`.
2. **Transitive split quarantine & SHA-256 integrity**: Undirected closure over `(axiom_id, family, content_key, parent_axiom_id, entity_signature)` plus `held_out_families` quarantines held-out-linked training records before admission; any SHA-256 mismatch fails validation.
3. **Unavailable external runtime separation & `#3` cost precedence**: `UnavailableExternalRuntime` reports `unavailable_external_runtime` with `evaluated_count = 0`, `f1_bps = None`, and explicit `CostStatus::Unknown` (`unknown != 0`); definite label or known 6-dim cost overflow triggers `inconclusive_budget_exceeded` strictly before `inconclusive_incomplete_cost`.
4. **Functorial migration invariants**: Lossless `v1 -> v2` cohort evolution satisfies `Delta_F(Sigma_F(I)) ~= I` (`source_lineage_digest == round_trip_lineage_digest`, zero orphan FKs), while the executable lossy/orphan negative control fails with `OrphanForeignKey` and `CollapsedDistinctKeys`.
