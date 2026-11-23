# RSI split quarantine and target-provenance cohort comparison

## Why

In `rsi-lab` (pinned revision `8948b339cef809ab329aa8d6fe97968ffa9f9678`, campaign `beyond-rules-20261122`), scenario pools span `train` (`R1 TRAIN`), `val` (`R1 VAL`), `lockbox` (`beyond_rules_lockbox_reservation`), and `excluded` (`A/A` control and `weight_compiler_exclusions_v54` prior pools). Direct single-key exclusion checks can miss multi-hop transitive links across `scenario_id`, `seed`, `content_key`, and declared lineage groups, and comparing target-provenance arms (`oracle_distilled` vs `outcome_only_binary`) without matched multi-stage budgets or full failure accounting can conflate intermediate curation metrics with held-out task outcomes.

## Hypotheses

1. **Split quarantine**: Computing the full undirected transitive closure over `(scenario_id, seed, content_key, lineage_group)` across `train`, `val`, `lockbox`, and `excluded` rows before cost filtering and deduplication catches direct and multi-hop cross-split leakage (including renamed 2-hop content-key bridges) while preserving every row, its full metadata, and a mutually exclusive primary disposition.
2. **Target-provenance comparison**: Comparing `oracle_distilled` against `outcome_only_binary` (`pure_binary`) under one explicitly matched 6-category aggregate budget — retaining all unsuccessful, rejected, quarantined, duplicate, and unknown-cost work — makes it possible to observe when higher intermediate curation acceptance (e.g., `oracle_distilled`) diverges from independently checked held-out task outcomes across distinct cohorts (e.g., `nontrivial_local_vs_remote` `remote_needed` vs `local_needed` and `harbor_shape` retention).

## Common eligibility gate, changed factor, and held-constant budgets

- **Common eligibility gate (`audit-rsi-splits`)**: Bounded manifest validation -> undirected transitive closure on `scenario_id`, `seed`, `content_key`, and declared `lineage_group` -> primary reason precedence on training rows (`exact_id_collision`, `content_key_leak`, `lineage_component_leak`, `unknown_cost`, `duplicate`, `eligible`). Held-out labels/outcomes are absent and never used to rank or tune training rows.
- **Changed factor (`compare-target-cohorts`)**: Target provenance (`oracle_distilled` with non-zero oracle/rule supervision vs `outcome_only_binary` with strictly zero `rules_choice`, `plan_exec`, and `teacher` calls).
- **Held-constant budgets**: Both arms share one declared `aggregate_budget_units` ceiling and identical held-out cohort evaluation sets (same `cohort_id`, `family`, `split`, and `evaluated_episodes` denominators). Six cost categories (`acquisition`, `generation`, `labeling`, `filtering`, `training`, `evaluation`) are tracked separately; unknown (`null`) cost is never coerced to `0`.

## Metric populations

- **Split audit population**: Every manifest row exactly once, partitioned into non-training splits (`held_out_val`, `held_out_lockbox`, `excluded_prior`) and mutually exclusive training dispositions (`exact_id_collision`, `content_key_leak`, `lineage_component_leak`, `unknown_cost`, `duplicate`, `eligible`).
- **Intermediate curation population (non-outcome)**: Every experience attempt per arm, reporting exact numerator/denominator pairs for eligible share, selected share, deduplication rate, family coverage, and every rejected/unsuccessful/quarantined/unknown-cost count.
- **Held-out outcome population (separate from curation)**: Independently checked episodes per cohort (`passed + failed + errored == evaluated_episodes`), solo retention regressions, deltas vs baseline, and arm-to-arm deltas across at least two distinct held-out cohorts.

## Change

1. Add a pure-Rust, dependency-free bounded JSON parser and `audit-rsi-splits` core + CLI subcommand implementing transitive split quarantine for `rsi-lab` scenario pools, demonstrated on a bounded manifest derived from `rsi-lab @ 8948b339` (`R1 TRAIN`, `R1 VAL`, `A/A`, `beyond_rules_lockbox_reservation`, `exclusions_v54`) plus adversarial leak/cost/duplicate fixtures.
2. Add a pure-Rust `compare-target-cohorts` core + CLI subcommand comparing `oracle_distilled` vs `outcome_only_binary` under matched 6-category budgets, retaining all failed/rejected/quarantined/unknown-cost work and separating intermediate curation metrics from held-out task outcomes across distinct cohorts.
3. Preserve 100% of the existing `benchmark` seed command, its tests, and its byte-identical artifacts.

## Scope and limits

- Data Lab owns cohort comparison, split quarantine accounting, provenance receipts, and cost aggregation. RSI Lab retains scenario generation, curriculum, binary verifier rollouts, residual compilation, learner training, and campaign acceptance gates.
- Built-in demonstration cohorts use explicitly tagged `authored_fixture_illustrative` outcomes grounded in `rsi-lab @ 8948b339` structure (no live learner training, GPU execution, or external RPC runs inside Data Lab). External receipts can be supplied via `--manifest` / `--input` with validated 64-hex SHA-256 `receipt_sha256` bindings.
- Administrative metadata keys (`scenario_id`, `family`, `seed`, `lineage_group`, `pool_label`) are explicitly distinguished from cryptographic content hashes (`normalized_parent` SHA-256 digests). Manifest-only auditing checks digest format and equality; it does not independently re-hash raw episode payloads.
- A `COMPLETE` marker means only that the artifact set was published to a fresh directory; repeated deterministic bytes establish implementation repeatability, not statistical replication or production promotion.
