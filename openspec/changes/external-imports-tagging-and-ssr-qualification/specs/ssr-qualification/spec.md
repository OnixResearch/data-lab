# Specification: Pinned Semantic Similarity Rating (SSR) qualification (`#14`)

## Schema and CLI
- Command: `data-lab qualify-ssr [--input FILE] --out NEW_DIRECTORY`
- Input schema: `data-lab.ssr-qualification-input.v1`
- Output schema: `data-lab.ssr-qualification.v1`

## Requirements

### R14.1 Default-off framing, exact source pins, and recorded upstream anomalies
- Pins paper `arXiv:2510.08338v3`, package `pymc-labs/semantic-similarity-rating` at commit `86dcd2597c7824e4fd6546b884c5500c43a4b022` (`v1.1.0`), PyMC Labs write-up, and both X commentary posts.
- Explicitly records the upstream license conflict (`LICENSE` `Apache-2.0` vs `README.md`/`pyproject.toml` `MIT`), `__init__.py` version string mismatch (`1.0.0` vs `v1.1.0`), and default embedder difference (`sentence-transformers/all-MiniLM-L6-v2` vs paper's `text-embedding-3-small`).
- Rejects `author_claims_non_gating == false`, `author_claims_restated_as_90pct_accuracy == true`, `reproduces_57_survey_panel == true`, `commercial_embedding_api_forbidden == false`, `live_survey_llm_forbidden == false`, `ssr_is_non_gating_only == false`, `separate_from_independent_task_checkers == false`, or `separate_from_folder_filing_issue_13 == false`.

### R14.2 Upstream test-mode skip and optional secondary local-embedder accounting
- Records `embedding_mode_tests` (authored vectors, no network download) separately from `text_mode_tests` (when MiniLM weights are not local, records `skipped_model_not_local`, never as a package failure).
- Supports an optional secondary local-embedder arm; when no second local embedder is available, records `unsupported_no_second_local_embedder` cleanly without failing or calling commercial APIs. When evaluated, gates paired comparison deltas on exact evaluated response-set equality.

### R14.3 Pure deterministic fixed-point SSR five-point PMF and reference-set averaging
- Operates on bounded nonnegative integer authored embedding vectors (`dim` in `2..=16`, coordinates in `0..=10_000`) and `>= 2` five-point Likert reference statement sets (`ratings 1..=5`).
- Computes integer cosine similarity in bps (`0..=10_000`), subtracts minimum similarity, and normalizes via deterministic largest-remainder rounding so every five-point PMF has nonnegative entries summing to EXACTLY `10_000` bps (`1.0000`), falling back to uniform `[2000, 2000, 2000, 2000, 2000]` on degenerate equal-similarity inputs.
- Computes and records per-reference-set PMFs alongside the multi-reference-set averaged PMF and expected rating (`1000..=5000` milli-Likert).

### R14.4 Calibration, monotonicity, adversarial invariance, prompt-sensitivity, and cost controls
- Verifies directional monotonicity (`expected(positive) > expected(neutral) > expected(negative)`), directional calibration bands, adversarial paraphrase invariance (total variation distance `<= max_paraphrase_tv_bps`), prompt-sensitivity framing shift (total variation distance measured and thresholded), negation polarity-flip (`expected(negated_positive) < 3000`), and degenerate uniform-input stability.
- Accounts for evaluation/embedding costs under `#3` (`unknown != 0`, definite budget overflow checked BEFORE `inconclusive_incomplete_cost`).
- Keeps every verdict strictly non-gating (`non_gating_qualification_passed`, `non_gating_control_failure`, `inconclusive_budget_exceeded`, `inconclusive_incomplete_cost`).
