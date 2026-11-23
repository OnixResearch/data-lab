# Specification: Dataset distillation via drifting evaluation (`#8`)

## Schema and CLI
- Command: `data-lab evaluate-drifting-distillation [--input FILE] --out NEW_DIRECTORY`
- Input schema: `data-lab.drifting-distillation-input.v1`
- Output schema: `data-lab.drifting-distillation.v1`

## Requirements

### R8.1 Non-gating upstream provenance and synthesized-vs-selected framing
- Records upstream bookmark (`x.com/leothecurious/status/2122584139261943854`) and author thread (`twitter.com/GCazenavette/status/2121322809532268591`) as unverified related work (`non_gating == true`), never as acceptance targets.
- Frames evaluation as synthesized (distillation via drifting / distributional matching) vs selection-based curation under matched total budgets, not an image-classification leaderboard.

### R8.2 Split isolation and drifting reference contamination guards
- Runs transitive content-SHA-256 and family closure across all source records (`train`, `validation`, `test`).
- Verifies that zero held-out (`validation` or `test`) records, families, or content hashes enter either selection candidate pools or drifting distillation target statistics / feature buffers; fails closed on any leak.

### R8.3 Matched compute and storage budgets (`unknown != 0`)
- Declares matched ceilings for `compute_budget_units` (including distillation synthesis optimization, teacher/feature extraction, filtering/selection, and downstream learner training), `storage_budget_bytes` (selected records or synthesized samples), and `evaluation_budget_units`.
- Accounts for `acquisition`, `synthesis_distillation`, `filtering_selection`, `learner_training`, and `evaluation` separately with `#3` `CostMeasurement` (`unknown != 0`), plus exact `storage_bytes_used`.
- Arms exceeding matched budgets or containing unknown costs cannot receive an unqualified `gain` verdict.

### R8.4 Separate intermediate, failure, and multi-cohort held-out metrics
- Reports intermediate measurements (domain/class coverage, compression ratio, distributional drift gap in bps, retained sample count) separately from held-out outcomes.
- Preserves all synthesis/curation failures (`synthesis_diverged`, `mode_collapsed`, `nan_or_invalid_sample`, `budget_exceeded_skipped`, `quarantined_contaminated`, `timeout_or_eval_failure`).
- Evaluates independently checked held-out outcomes across `>= 2` distinct cohorts (e.g., matched-architecture in-distribution vs architecture/domain shift) with complete denominators (`planned == passed + failed + timeouts + unverified_unknown + missing`), paired deltas vs selection baseline, and separate per-cohort verdicts.
