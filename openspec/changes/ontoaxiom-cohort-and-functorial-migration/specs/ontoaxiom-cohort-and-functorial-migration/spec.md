# Specification: OntoAxiom cohort (`#16`) and functorial migration (`#17`)

## Schema and CLI
- Command: `data-lab compare-ontoaxiom [--input FILE] --out NEW_DIRECTORY`
- Input schema: `data-lab.ontoaxiom-comparison-input.v1`
- Output schema: `data-lab.ontoaxiom-comparison.v1`

## Requirements

### R16.1 Default-off enforcement, non-gating pins, and split quarantine
- Rejects `default_off_enforced == false`, `live_llm_execution_enabled == true`, `external_network_fetch_enabled == true`, `gold_withheld_from_inducer == false`, `author_claims_non_gating == false`, or any axiom SHA-256 mismatch.
- Requires held-out coverage across all 5 OntoAxiom axiom types (`subclass`, `disjoint`, `subproperty`, `domain`, `range`).
- Computes undirected transitive closure over `(axiom_id, family, content_key, parent_axiom_id, entity_signature)` and `held_out_families`, conserving `total_records == train_admitted + cross_split_quarantined + unknown_cost_excluded + duplicate_excluded + held_out_eval`.

### R16.2 Multi-axiom comparison, `#3` costs, and unavailable external runtime
- Evaluates `schema_curated_baseline`, `auto_ontology` (`#6`), opt-in `bounded_axiom_induction`, and `unavailable_external_runtime` on the exact same `expected_eval_set_sha256` (`delta_f1_*` gated on `exact_same_eval_set`).
- Separates `unavailable_external_runtime` (`verdict = unavailable_external_runtime`, `evaluated_count = 0`, `f1_bps = null`) without coercing unavailable APIs to 0 accuracy or 0 cost.
- Accounts `#3` six-dimension costs (`unknown != 0`) and enforces `inconclusive_budget_exceeded` strictly before `inconclusive_incomplete_cost`.

### R17.1 Functorial Kan-extension migration invariants (`check_functorial_migration_invariants`)
- Validates source/target algebraic schemas and functorial domain/codomain preservation for $F : \mathcal{C} \to \mathcal{D}$.
- Executes $\Sigma_F(I)$, $\Delta_F(\Sigma_F(I))$, and $\Pi_F$ fiber checks, verifying zero orphan foreign keys, commuting path equations, object/key injectivity, $\Delta_F(\Sigma_F(I)) \cong I$ round-trip isomorphism, and exact `source_lineage_digest == round_trip_lineage_digest` equivalence.
- Explicitly catches lossy object/key collapses (`NonInjectiveObjectMapping`, `CollapsedDistinctKeys`, `CrossSplitLineageMerge`), dropped attributes (`DroppedAttribute`), path violations (`PathEquationViolation`), and orphan foreign keys (`OrphanForeignKey`, `RightKanFiberDrop`) in unit tests and negative controls.
