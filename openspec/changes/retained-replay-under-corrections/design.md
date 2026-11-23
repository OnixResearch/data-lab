# Design

## Pure core vs imperative shell

All parsing, validation, transitive split quarantine, correction/retraction lineage closure, policy simulation under matched budgets, cost aggregation, outcome pairing, and report formatting live in pure deterministic Rust (`src/replay.rs`) with zero external dependencies (`Cargo.toml` and `Cargo.lock` untouched, `unsafe_code = "forbid"`). `src/main.rs` adds only CLI dispatch, bounded file reading (`MAX_JSON_BYTES`), and fresh-directory publication (`inputs.json`, `results.json`, `summary.md`, then empty `COMPLETE`).

## Pinned owner contracts (consumed, not duplicated)

- **Memory Lab (`OnixResearch/memory-lab @ 0b1a557a`)**:
  - Immutable row/assertion IDs; corrections never overwrite history in place.
  - `RetractWithErratum { target_row_id, reason, erratum_status }` arrives at explicit `arrival_step` (supporting delayed corrections where `arrival_step > target.stream_step`).
  - Transitive invalidation propagates through `parent_ids` (derived experience) AND exact `content_key` matches of directly retracted rows (blocking duplicate-receipt resurrection).
  - `Supersede { target_row_id, replacement_row_id, reason }` (and row-level `supersedes_ids`) marks prior facts `superseded` when the replacement is active (non-retracted).
  - Memory-retrieval accuracy, refresh, preservation, stale-verdict leakage, and abstention are reported in a dedicated `memory_retrieval` object separate from learner task outcomes.
- **RSI Lab (`OnixResearch/rsi-lab @ a667d4e89f82a0af880b218bee5380abbc8aaf9e`, `selflearn/data.py` & `#91`)**:
  - Explicit `ExperienceProvenance`: `self_supervised`, `mined`, `replay`, paired with `provenance_label` (`self-supervised`, `self:round_<k>`, `replay:<name>`) and `label_source`.
  - Corpus label check (`check_corpus_labels` contract): rows with `provenance == self_supervised` MUST declare `label_source == "self-supervised"`.
  - Paired original/changed-policy records (`changed_policy_pairs`) record effective dates, disjoint non-empty `changed_fields` and `unchanged_fields`, `lineage_group`, and assert `held_out_decision_key_external == true` so held-out expected answers stay outside the learner/selector view.

## Primary-reason precedence and complete row preservation

Every row in `spec.rows` receives exactly one mutually exclusive primary `ReplayDisposition`, so the disposition counts always sum exactly to `total_rows`. Policy-independent `LineageStatus` (`active`, `retracted`, `transitively_retracted`, `superseded`), `retracted_source_ids`, `erratum_status`, `superseded_by`, `component_id`, and all original cost/metadata fields remain exposed on every row.

1. `held_out`: `row.split != train` (`validation`, `test`, or `lockbox`).
2. `cross_split_lineage`: `row.split == train` and row belongs to a connected component (undirected closure on `content_key`, `lineage_group`, `parent_ids`, `supersedes_ids`) containing any `validation`, `test`, or `lockbox` row.
3. `interrupted_conversion`: `!row.conversion_complete`. Never invents admitted examples.
4. `expired`: `row.expired == true`.
5. `unknown_cost`: any of `storage_units`, `labeling_units`, `training_units` is `None`. Explicit `Some(0)` is known and eligible.
6. *(Enforced only by correction-aware policies, i.e., `retraction-aware-balanced-replay`)*:
   - `retracted`: directly targeted by a `RetractWithErratum` event.
   - `transitively_retracted`: derived descendant via `parent_ids` of a retracted row OR duplicate-content resurrection sharing `content_key` with a directly retracted row.
   - `superseded`: superseded by an active replacement row.
   - `unverified_label`: `!row.label_verified` (ambiguous/contradictory/unverified labels retained for audit).
7. `duplicate`: among rows surviving steps 1–6 for this policy, an earlier canonical row already claimed `content_key` (records `duplicate_of`).
8. Matched multi-category budget selection (`storage_budget_units`, `labeling_budget_units`, `training_budget_units`):
   - A candidate is affordable iff ALL THREE of `storage <= rem_storage`, `labeling <= rem_labeling`, and `training <= rem_training` hold simultaneously.
   - Selected rows receive `replayed` (when `provenance == replay`) or `retained` (when `provenance in {self_supervised, mined}`), with `selection_order` and explicit `leaked_retracted_or_superseded: bool`.
   - Unselected surviving candidates receive `over_budget`.

## Compared policies (3 named arms)

| Policy | Correction/retraction gate | Ranking rule over affordable canonical candidates |
| --- | --- | --- |
| `naive-fifo-replay` | Ignored (measures leakage risk) | Earliest `(stream_step, row_index)` |
| `uncorrected-priority-replay` | Ignored (measures priority-amplified leakage) | Highest `priority_score`, tie-break `(stream_step, row_index)` |
| `retraction-aware-balanced-replay` | Full `memory-lab @ 0b1a557a` retraction + transitive derivation + content-key resurrection + supersession + label-verification gate | Fewest selected in `task_role`, then fewest selected in `task_family`, then highest `priority_score`, tie-break `(stream_step, row_index)` |

## Separate multi-category budgets & unknown-cost truthfulness

Costs are tracked separately across 5 categories (`storage`, `labeling`, `training`, `acquisition`, `evaluation`) for three populations:
- `selected_work_costs` (debited against matched `storage_budget_units`, `labeling_budget_units`, `training_budget_units`; all 3 budget categories are guaranteed known for every selected row)
- `excluded_and_retracted_work_costs` (all non-selected rows, explicitly retaining acquisition/storage/labeling costs of retracted, superseded, expired, duplicate, interrupted, and unknown-cost rows)
- `all_stream_costs` (full frozen stream)

If any row in a population has `None` for any cost category, `exact_total_units` is `None` and `budget_compliance` is `unverifiable_unknown_cost` (or `exceeds_budget` if the known floor already exceeds any ceiling). Matched-budget status checks all three ceilings (`storage`, `labeling`, `training`) independently and reports per-category unmatched remainders across policies.

## Scoped outcome verdict classification

For each paired held-out cohort (`val`, `test`, `lockbox`), each policy reports `evaluated_episodes == passed + failed_wrong + stale_label_errors + unknown_unverified`, exact basis-point pass/stale/unknown rates, and deterministic comparison verdicts (`gain`, `regression`, `inconclusive`) relative to both baseline and the `naive-fifo-replay` reference arm. A comparison is `inconclusive` whenever `delta_passed == 0`, `!independent_of_selector`, or `|delta_passed| <= max(arm_unknown_unverified, reference_unknown_unverified)`.
