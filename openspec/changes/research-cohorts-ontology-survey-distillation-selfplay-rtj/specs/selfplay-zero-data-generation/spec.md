# Specification: Self-play pretraining from zero data evaluation (`#10`)

## Schema and CLI
- Command: `data-lab evaluate-selfplay-pretraining [--input FILE] --out NEW_DIRECTORY`
- Input schema: `data-lab.selfplay-pretraining-input.v1`
- Output schema: `data-lab.selfplay-pretraining.v1`

## Requirements

### R10.1 Speculative provenance boundary and source comparison arms
- Records source bookmark (`x.com/michaelyli_/status/2103534415033119001`) with `primary_paper_status = "not_located_post_only_speculative_unverified"` and `non_gating == true`.
- Compares a human-curated fixed-corpus baseline against self-play pretraining from zero data (random init + UTM/program source) and synthetic-seed curricula under one frozen budget and evaluation contract.

### R10.2 Full-funnel generation/verification accounting and `#3` budgets
- Retains every generated program/episode attempt across mutually exclusive funnel outcomes: `non_halting_or_timeout`, `syntax_or_runtime_invalid`, `trivial_constant_output`, `duplicate_program_or_trace`, and `verified_unique_usable` (and `selected_for_training`).
- Accounts for all 6 `#3` cost dimensions (`acquisition`, `generation`, `labeling`, `filtering`, `training`, `evaluation`) with `unknown != 0`; explicit zero external acquisition cost is kept distinct from generation, execution/verification labeling, and wasted non-halting rollout costs.
- Computes exact `cost_per_usable_experience` and `cost_per_heldout_pass` only when denominator > 0 and known-cost coverage is 100%; otherwise emits `null` with explicit status.

### R10.3 Deterministic collapse and diversity diagnostics
- Evaluates per-round self-play telemetry (`generated_count`, `unique_canonical_programs`, `unique_output_signatures`, `novelty_rate_bps`, `entropy_proxy_bps`, `trivial_rate_bps`, `self_play_win_rate_bps`) against predeclared collapse thresholds.
- Classifies each arm as `healthy`, `diversity_warning`, or `collapsed` and blocks collapsed arms from receiving a `gain` verdict regardless of internal self-play win rate.

### R10.4 Disjoint external held-out evaluation
- Verifies zero content-SHA-256 or family overlap between generated program/seed pools and `>= 2` disjoint external held-out cohorts.
- Reports complete denominators (`planned == passed + failed + timeouts + unverified_unknown + missing`), paired deltas vs the human-curated fixed corpus, and separate per-cohort verdicts.
