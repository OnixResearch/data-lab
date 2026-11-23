# Retained and replayed experience comparison under corrections

## Why

In continual and self-learning workflows spanning `OnixResearch/memory-lab` (pinned revision `0b1a557a`, erratum correction/retraction semantics) and `OnixResearch/rsi-lab` (pinned revision `a667d4e89f82a0af880b218bee5380abbc8aaf9e`, `selflearn/data.py` replay/mined/self-supervised provenance), experience streams accumulate delayed retractions, derived descendants of retracted assertions, superseded policy facts, duplicate receipts, expired rows, interrupted conversions, unknown-cost rows, and cross-split paraphrases. Naive FIFO or priority replay policies that ignore correction/retraction lineage can leak retracted or superseded labels into training while starving either forward task adaptation or past-capability retention. Conversely, changing retention policy without strictly matched storage, labeling, and training budgets—or conflating intermediate selection metrics, memory retrieval correctness, and learner task outcomes—cannot establish whether a replay policy genuinely helps.

## Hypothesis

Comparing three named retention/replay policies (`naive-fifo-replay`, `uncorrected-priority-replay`, and `retraction-aware-balanced-replay`) over one frozen experience stream with delayed corrections, transitive retraction lineage, supersession, and strictly matched `(storage, labeling, training)` budgets demonstrates that:

1. Enforcing the `memory-lab @ 0b1a557a` correction/retraction/supersession contract (including transitive `parent_ids` derivation closure and content-key duplicate-receipt resurrection blocking) before replay selection eliminates retracted-experience and stale-label leakage (`0/N`) while preserving every excluded row and its full acquisition/labeling/storage cost.
2. Balancing retained/replayed selection across task roles (`past_retained`, `forward_new`, `changed_policy_control`, `rare_boundary`) under strictly matched separate budgets changes both intermediate replay composition and independently checked held-out outcomes—surfacing gains, regressions, and inconclusive outcomes honestly without copying Memory Lab or RSI Lab runtimes.

## Common eligibility gate, changed factor, and held-constant budgets

- **Common pre-policy gate (shared across all policies)**:
  1. Strict schema, bound, referential, provenance (`self_supervised` requires `label_source == "self-supervised"` per `rsi-lab` `check_corpus_labels`), and held-out-key isolation validation.
  2. Undirected transitive split-lineage closure over `(content_key, lineage_group, parent_ids, supersedes_ids)` quarantining any training row connected to `validation`, `test`, or `lockbox` (`held_out`, `cross_split_lineage`).
  3. Integrity and cost gates: `interrupted_conversion` (`!conversion_complete`), `expired`, and `unknown_cost` (any of `storage_units`, `labeling_units`, `training_units` is `null`; explicit `0` is known and distinct from `null`).
- **Changed factor**: Replay/retention policy—specifically whether `memory-lab @ 0b1a557a` correction/retraction/supersession and label-verification gates are enforced before deduplication and how eligible candidates are ranked (`naive-fifo-replay` vs `uncorrected-priority-replay` vs `retraction-aware-balanced-replay`).
- **Held-constant budgets**: All policies share one identical frozen experience stream, one identical correction-event log, identical paired held-out evaluation cohorts, and three separate matched budget ceilings: `storage_budget_units`, `labeling_budget_units`, and `training_budget_units`. Categories cannot cross-subsidize one another, unknown cost is never coerced to `0`, and costs of retracted, superseded, expired, duplicate, or interrupted rows are never erased from full-stream accounting.

## Metric populations

1. **Row-level selection & leakage population (pure Data Lab core)**: Every experience row in the frozen stream exactly once, partitioned into mutually exclusive primary dispositions summing to `total_rows`, plus explicit `lineage_status` (`active`, `retracted`, `transitively_retracted`, `superseded`) and exact numerator/denominator rates for retracted-experience leakage, stale-label leakage, selection share, and task-role/family coverage.
2. **Memory-owner retrieval population (separate from learner outcomes)**: Independently checked query accuracy, changed-fact refresh, unchanged-fact preservation, stale-verdict leakage, and abstention/unknown outcomes aligned with `memory-lab @ 0b1a557a`.
3. **Independently checked learner task-outcome population (separate from selection and memory retrieval)**: Paired held-out cohorts (`val`, `test`, `lockbox` only) partitioning `evaluated_episodes == passed + failed_wrong + stale_label_errors + unknown_unverified` across untouched forward tasks, retained past capabilities, changed-policy current vs stale/shuffled/unchanged controls, and rare-boundary/multi-issue cohorts, with explicit `gain`, `regression`, and `inconclusive` verdicts.

## Change

1. Add a pure-Rust, dependency-free retained/replayed experience comparison engine (`src/replay.rs`) consuming bounded JSON specs (`data-lab.replay-policy-comparison-input.v1`) and emitting deterministic reports (`data-lab.replay-policy-comparison.v1`) and markdown summaries.
2. Add a built-in `replay_under_corrections_v1()` fixture in `src/fixture.rs` grounded in `memory-lab @ 0b1a557a` erratum/retraction semantics, `rsi-lab @ a667d4e8` `selflearn/data.py` provenance contracts, and paired original/changed-policy controls for RSI `#91` without altering `curation()`, `rsi_splits_beyond_rules_r1()`, or `target_cohort_comparison_beyond_rules_r1()`.
3. Add CLI subcommand `data-lab compare-replay-policies [--input FILE] --out NEW_DIRECTORY` in `src/main.rs`, preserving 100% of existing commands and `evidence/bootstrap/` byte-for-byte.
4. Add unit, integration, adversarial, and CLI repeatability tests, plus bounded SHA-256-verified evidence under `evidence/retained-replay-under-corrections/`.

## Scope and limits

- Data Lab owns cohort/policy comparison, lineage quarantine, provenance/cost receipts, and scoped reports. Memory Lab retains memory-policy evaluation (`0b1a557a`), Mneme/Memory IR retain memory semantics, and RSI Lab retains episode conversion, distractor mining, replay training, and campaign acceptance (`a667d4e8`, `#91`). Data Lab does not create a new memory store, compiler, or replay trainer.
- Built-in memory-retrieval and learner-task outcomes are explicitly tagged `authored_fixture_illustrative` (no live learner execution or external RPC runs inside Data Lab). External owner receipts can be supplied via `--input` with validated 64-character lowercase hex `receipt_sha256` bindings.
- An empty `COMPLETE` marker confirms artifact publication only; repeated identical output bytes prove deterministic repeatability, not statistical replication or production acceptance.
