# Retained evidence: rollout-calibrated mechanical task chaining vs static task pools (`#15`)

Bounded deterministic artifact set verifying `OnixResearch/data-lab#15` (`compare-rollout-chaining`) without external dependencies (`Cargo.toml`, `Cargo.lock`, `flake.nix`, and `flake.lock` untouched; `unsafe_code = "forbid"`).

## Published artifact set

- **`#15` (`compare-rollout-chaining/`)**: Default-off (`default_off_contract_fixture`, `default_off_enforced: true`, `live_rl_execution_enabled: false`, `author_claims_non_gating: true`, `default_off_runtime_check_passed: true`) comparison over 17 SHA-256-verified tasks (`17 == 2 held_out + 1 cross_split_quarantined + 1 unknown_cost_excluded + 1 duplicate_excluded + 12 eligible_train`, comprising `6` too-easy, `2` in-target-band, and `4` too-hard tasks) under strictly matched rollout (`240`), labeling (`80`), and `#3` six-dimension (`400`) budgets:
  - `static-unfiltered-pool` (`baseline`): `0` probe + `192` train = `192` total rollouts, `68` label units, `328` 6-dim cost units, `2/12` (`1666` bps) trained in target band, `1666` bps effective band rollout yield, held-out `10/24` (`4166` bps) composite transfer, `9/24` (`3750` bps) harder planning, `20/24` (`8333` bps) atomic retention.
  - `static-difficulty-filtered-no-chain` (`inconclusive`): `120` probe + `32` train = `152` total rollouts, `36` label units, `248` 6-dim cost units, `2/2` (`10000` bps) trained in target band, `2105` bps effective band rollout yield, held-out `12/24` (`5000` bps, `+834` bps) composite transfer, `11/24` (`4583` bps, `+833` bps) harder planning, `20/24` (`8333` bps, `0` bps) atomic retention.
  - `uncalibrated-random-chaining-control` (`collapsed_over_chained`): `0` probe + `48` train = `48` total rollouts, `68` label units, `192` 6-dim cost units, `0/3` (`0` bps) chains in target band (`3` depth-4 chains collapsed to `0`, `360`, `0` bps), held-out `5/24` (`2083` bps) / `4/24` (`1666` bps) / `11/24` (`4583` bps).
  - `rollout-calibrated-chaining` (`gain`): `144` probe (`120` atomic + `24` composite) + `80` train = `224 <= 240` total rollouts, `30` probe + `36` train = `66 <= 80` label units, `354 <= 400` 6-dim cost units, `3/3` chains in target band (`6400`, `7200`, `6400` bps), `5/5` (`10000` bps) trained in target band, `3571` bps effective band rollout yield, held-out `18/24` (`7500` bps, `+3334` bps vs unfiltered, `+2500` bps vs filtered-no-chain) composite transfer, `16/24` (`6666` bps, `+2916` bps vs unfiltered, `+2083` bps vs filtered-no-chain) harder planning, and `20/24` (`8333` bps, `0` bps) atomic retention preserved.
  - `hidden-calibration-budget-control` (`disqualified_hidden_calibration_budget`): executable negative control caught attempting `count_calibration_in_budget: false` and `reported_calibration_probe_rollouts: 0` against `144` executed probe rollouts.

## Verification

- `cargo fmt --all -- --check`: exit 0
- `cargo clippy --offline --locked --all-targets -- -D warnings`: exit 0
- `cargo test --locked --all-targets`: 80 passed, 0 failed (77 prior + 3 new)
- `cargo test --locked --doc`: 0 failed
- `nix flake check path:. --no-update-lock-file --option builders ''`: exit 0
- 2-run byte-identical repeatability verified across all 18 CLI commands (`benchmark`, `audit-rsi-splits`, `compare-target-cohorts`, `compare-replay-policies`, `import-rsi-cohort`, `compare-learner-cohorts`, `account-experience-costs`, `qualify-equivalence-keys`, `compare-hris-ontology`, `compare-repo-survey`, `evaluate-drifting-distillation`, `evaluate-selfplay-pretraining`, `compare-relational-incontext`, `import-jev-decisions`, `import-marin-mochi`, `compare-tagging-passes`, `qualify-ssr`, `compare-rollout-chaining`).
- All 6 prior retained evidence directories verified untouched / byte-identical.
- Exact source, test, build, and artifact SHA-256 digests are recorded in [manifest.json](manifest.json). Empty `COMPLETE` markers confirm artifact publication only.
