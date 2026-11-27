# Retained evidence: OntoAxiom cohort (`#16`) and functorial migration invariants (`#17`)

Bounded deterministic artifact set verifying `OnixResearch/data-lab#16` (`compare-ontoaxiom`, OntoAxiom `arXiv:2512.05594` beside `#6`) and `OnixResearch/data-lab#17` (`check_functorial_migration_invariants`, Spivak et al. `arXiv:1602.03501` beside `#4` and `OnixResearch/schema-migration-core`) without external dependencies (`Cargo.toml`, `Cargo.lock`, `flake.nix`, and `flake.lock` untouched; `unsafe_code = "forbid"`).

## Published artifact set

- **`#16` & `#17` (`compare-ontoaxiom/`)**: Default-off (`default_off_contract_fixture`, `default_off_enforced: true`, `live_llm_execution_enabled: false`, `external_network_fetch_enabled: false`, `gold_withheld_from_inducer: true`, `author_claims_non_gating: true`) comparison over 27 SHA-256-verified axiom records (`27 == 4 train_admitted + 1 cross_split_quarantined + 1 unknown_cost_excluded + 1 duplicate_excluded + 20 held_out_eval`, with `4` eval axioms per OntoAxiom type across `subclass`, `disjoint`, `subproperty`, `domain`, and `range`) under matched `#3` labeling (`50`) and 6-dimension (`150`) budgets:
  - `schema-curated-baseline` (`baseline`): `20/20` evaluated, `TP=5, FP=1, FN=5, TN=9`, Precision `8333` bps, Recall `5000` bps, F1 `6250` bps, `20` label units, `60` 6-dim cost units (`12000` milli-cost/TP).
  - `auto-ontology-matched` (`gain`): `20/20` evaluated, `TP=7, FP=2, FN=3, TN=8`, Precision `7777` bps, Recall `7000` bps, F1 `7368` bps (`+1118` bps vs schema-curated), `32` label units, `92` 6-dim cost units (`13142` milli-cost/TP).
  - `bounded-axiom-induction` (`gain`): `20/20` evaluated, `TP=9, FP=1, FN=1, TN=9`, Precision `9000` bps, Recall `9000` bps, F1 `9000` bps (`+2750` bps vs schema-curated, `+1632` bps vs auto-ontology), `40 <= 50` label units, `120 <= 150` 6-dim cost units (`13333` milli-cost/TP).
  - `unavailable-external-llm` (`unavailable_external_runtime`): `0/20` evaluated, `20` unavailable, `precision_bps = null`, `recall_bps = null`, `f1_bps = null`, `3` unknown cost dimensions (`known_floor = 20`).
  - **Functorial migration & negative controls (`#17` / `#16`)**: `ontoaxiom-v1-to-v2-lossless` (`57` source / `Sigma_F` / `Delta_F(Sigma_F)` / `Pi_F` rows, `0` dropped, `lossless: true`, `round_trip_unit_isomorphism: true`, `lineage_equivalence_preserved: true`), `default_off_runtime_check_passed: true`, `leakage_quarantine_check_passed: true`, `lossy_orphan_migration_caught: true` (`OrphanForeignKey`, `NonInjectiveObjectMapping`, `CollapsedDistinctKeys`, `DroppedAttribute`, `CrossSplitLineageMerge`, `RoundTripCardinalityMismatch`, `RightKanFiberDrop`), `unavailable_runtime_separated: true`.

## Verification (`spark-6d1b`, `MemoryMax=48G`)

- `cargo fmt --all -- --check`: exit 0
- `cargo clippy --offline --locked --all-targets -- -D warnings`: exit 0
- `cargo test --offline --locked --all-targets`: 86 passed, 0 failed (80 prior + 3 functorial unit tests + 3 integration tests)
- `cargo test --offline --locked --doc`: 0 failed
- `nix flake check path:. --no-update-lock-file --offline --option builders ''`: exit 0
- 2-run byte-identical repeatability verified across all 19 CLI commands (`benchmark` through `compare-ontoaxiom`).
- All 7 prior retained `evidence/` directories untouched.
- Exact source, test, build, and artifact SHA-256 digests are recorded in [manifest.json](manifest.json). Empty `COMPLETE` markers confirm artifact publication only.
