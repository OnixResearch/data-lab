# Retained and replayed experience under corrections validation evidence

Executed with pinned Rust 1.85.1 via `flake.nix` (`nix (Nix) 2.36.0`), referencing `OnixResearch/memory-lab @ 0b1a557a` erratum/retraction semantics and `OnixResearch/rsi-lab @ a667d4e89f82a0af880b218bee5380abbc8aaf9e` (`selflearn/data.py` provenance contract). [manifest.json](manifest.json) binds exact source, test, build-input, and emitted artifact SHA-256 digests.

## Observed validation

| Check | Observed result |
| --- | --- |
| `cargo fmt --all -- --check` | Passed |
| `cargo clippy --all-targets --locked -- -D warnings` | Passed |
| `cargo test --locked --all-targets` | 31 passed (3 unit + 4 CLI + 7 curation + 7 replay policies + 4 RSI splits + 6 target cohorts) |
| `cargo test --locked --doc` | Passed |
| `nix flake check --no-update-lock-file --option builders ''` | Passed (`package-and-tests` and `rust-quality`) |
| Two fresh runs of `benchmark` | All 4 artifacts byte-identical across runs and byte-identical to `evidence/bootstrap/` |
| Two fresh runs of `audit-rsi-splits` | All 4 artifacts byte-identical across runs; JSON parsed with `jq empty` |
| Two fresh runs of `compare-target-cohorts` | All 4 artifacts byte-identical across runs; JSON parsed with `jq empty` |
| Two fresh runs of `compare-replay-policies` | All 4 artifacts byte-identical across runs; JSON parsed with `jq empty`; external `--input` round-trip byte-identical |

## Retained results

- **Retained/replayed policy comparison** ([compare-replay-policies/summary.md](compare-replay-policies/summary.md), [inputs.json](compare-replay-policies/inputs.json), [results.json](compare-replay-policies/results.json)): 19 frozen experience rows across `self_supervised`, `mined`, and `replay` provenance, 2 delayed correction events (`retract_with_erratum` and `supersede`), and 1 paired original/changed-policy record with external held-out keys (`held_out_decision_key_external: true`).
- **Strictly matched budgets**: All three policies (`naive-fifo-replay`, `uncorrected-priority-replay`, `retraction-aware-balanced-replay`) spend identically `20/20` storage, `18/18` labeling, and `32/32` training units (`0` unmatched remainder across all three categories), while preserving `2` unknown-cost rows (`all_stream_costs.exact_total_units = null`, `known_sum_units = 407`, `overall_budget_compliance = exceeds_budget`) and all acquisition/storage/labeling costs of retracted, superseded, expired, duplicate, and interrupted rows.
- **Leakage vs task coverage**: `naive-fifo-replay` leaks `2/4` retracted (`50.00%`) and `3/4` stale (`75.00%`) rows; `uncorrected-priority-replay` leaks `1/4` retracted (`25.00%`); `retraction-aware-balanced-replay` leaks `0/4` retracted and `0/4` stale (`0.00%`), blocks derived-child and content-key resurrection (`transitively_retracted = 2`), and covers `4/4` task roles (`past_retained`, `forward_new`, `changed_policy_control`, `rare_boundary`).
- **Separated memory retrieval vs learner task outcomes**: Memory-owner retrieval metrics are emitted separately from independently checked held-out learner task cohorts (7 cohorts, 264 episodes, `source_status = authored_fixture_illustrative`), honestly reporting `5` gains, `1` regression (`changed-policy-unchanged-control-val`), and `1` inconclusive cohort (`rare-boundary-multi-issue-lockbox`).

## Limits

This evidence validates deterministic pure-Rust split quarantine, delayed correction/retraction/supersession closure, resurrection blocking, separate multi-category budget enforcement, unknown-cost truthfulness, and artifact repeatability. No memory store, compiler, or replay trainer ran in Data Lab; those responsibilities remain with Memory Lab, Mneme/Memory IR, and RSI Lab. The empty `COMPLETE` markers confirm artifact publication only.
