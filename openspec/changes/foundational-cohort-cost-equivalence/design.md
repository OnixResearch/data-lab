# Design

## Pure core vs imperative shell

All SHA-256 hashing, bounded JSON parsing/validation, lineage/equivalence closure, cost aggregation, multi-cohort paired analysis, adversarial control checks, and deterministic JSON/Markdown report formatting live in pure deterministic Rust modules with zero external crate dependencies (`Cargo.toml` and `Cargo.lock` untouched, `unsafe_code = "forbid"`):

- `src/sha256.rs`: Pure-Rust FIPS 180-4 SHA-256 (`sha256_bytes`, `sha256_hex`) for exact raw-byte hashing and manifest integrity verification.
- `src/rsi_import.rs` (`#1`): Bounded `rsi-lab @ a667d4e8` cohort importer, manifest/payload SHA-256 verifier, row-conserving admission mapper, owner-equivalence receipt generator, and embedded local curation comparison (`crate::compare`).
- `src/learner_cohorts.rs` (`#2`): Multi-cohort learner/domain curation comparison engine with frozen preregistration contract, matched separate 5-category budgets + evaluation accounting, paired/counterbalanced repeated runs, input-order & no-change controls, retention/forgetting checks, and separate per-cohort verdicts.
- `src/cost_accounting.rs` (`#3`): Full-funnel 6-dimension experience cost accountant with explicit `measured`/`derived`/`estimated`/`unknown` provenance, amortized rule-authoring labeling sub-ledger, shared-resource interval deduplication, anti-gaming retry/duplicate-ack/extra-ID checks, separate selection-budget debits, and exact cost-per-accepted-outcome denominators.
- `src/equivalence.rs` (`#4`): Three-class equivalence key qualifier (`cryptographic_content_hash`, `canonical_normalized_key`, `administrative_metadata_key`), bounded transitive closure retaining cycles/aliases/descendants, canonical metadata conflict auditor, adversarial collision/false-merge/false-split/bypass controls, approximate-detector confusion matrix, and held-out selector-view isolation proof.

`src/main.rs` adds only CLI dispatch for `import-rsi-cohort`, `compare-learner-cohorts`, `account-experience-costs`, and `qualify-equivalence-keys`, reusing `read_bounded_utf8` and `publish_artifacts` (`inputs.json`, `results.json`, `summary.md`, then empty `COMPLETE`).

## Pinned owner contracts (consumed, not duplicated)

- **RSI Lab (`OnixResearch/rsi-lab @ a667d4e89f82a0af880b218bee5380abbc8aaf9e`)**:
  - `train/data.py`: `data_file`, `data_sha256`, `manifest_sha256`, `SPLITS`, `MATCHED_BUDGET_FIELDS`, `leakage_report` cross-split overlap classes (`episode`, `task`, `problem`, `sq`).
  - `train/recursive_curriculum.py`: `FORMAT = "rwkv-clm-recursive-curriculum/1"`, `normalized_parent` alpha-renaming, `check_partition` (`source_split == "fresh"`, no duplicate episode IDs, no parent/renamed cross-cohort leaks), `admit_experience`, and `paired` outcome accounting (`gains`, `losses`, `delta_by_seed`, retention cohorts).
- **Second distinct learner/domain cohort owner (`#2`)**:
  - Distinct learner/task owner contract (e.g., `OnixResearch/environment-lab` deterministic verification checker over a separate structured-planning / code-repair learner cohort) with explicit `learner_owner_repo`, `learner_revision`, `model_revision`, `toolchain_revision`, `checker_id`, `checker_revision`, and `outcome_source` (`authored_fixture_illustrative` vs `owner_receipt`).
- **Inference Lab & Systems Lab boundaries (`#3`)**:
  - Shared-deployment / overlapping-timer resource leases are consumed via bounded lease receipts and deduplicated by interval union; Data Lab never executes models or measures physical GPU clocks itself.

## Key invariants across `#1`–`#4`

1. **Row conservation & immutable source fields**: Every input record/attempt is retained in output rows with original fields unmodified and assigned exactly one mutually exclusive primary disposition.
2. **Unknown cost is never zero**: Every cost measurement enforces `status == Unknown <=> amount.is_none()`. Missing costs never coerce to `0`, prevent exact total computation, block incomplete-cost arms from winning (`#2`), and invalidate exact cost-per-accepted-outcome denominators (`#3`).
3. **Strict fail-closed boundaries**:
   - `#1` rejects missing/modified manifests, payload SHA-256 mismatches, malformed SHA-256 strings, lineage cycles, graph depth > `MAX_GRAPH_DEPTH`, and dangling lineage parents; strict import mode additionally rejects crossed episodes, renamed-parent leaks, and inherited/exposed holdout rows.
   - `#2` rejects non-matched budgets across arms, fewer than 2 distinct `(learner_id, domain_id)` cohorts, mismatched planned/observed task accounting, or missing input-order/no-change controls.
   - `#3` rejects duplicate `attempt_id`, duplicate `(request_id, ack_token)` acknowledgements, violated finite adapter limits (requests, records, retries, wall time, output bytes, resource units), or retry sequences that erase earlier failed attempt spend.
   - `#4` verifies exact raw-byte SHA-256 against declared hashes, bounds relation count and closure steps, handles cycles deterministically without infinite loops, blocks dedup-order bypasses and late-arriving held-out leaks, and confirms mutating held-out labels/outcomes produces zero change in the selector's admitted view.
4. **Strict determinism & zero host leaks**: All maps use `BTreeMap`/`BTreeSet`; no clocks, RNG, floats, or host filesystem paths enter serialized outputs; all commands produce 2-run byte-identical artifacts.
