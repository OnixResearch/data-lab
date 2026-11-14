# Bootstrap validation evidence

Executed on 2026-11-14 with Rust 1.85.1. [manifest.json](manifest.json) records the exact commands, source/build-input hashes, artifact hashes and captured logs.

## Observed validation

| Check | Observed result |
| --- | --- |
| Rust formatting | Passed |
| Clippy, all targets, warnings denied | Passed |
| All-target tests | 11 passed |
| Doctest command | Passed |
| Two complete CLI runs | All four emitted artifacts were byte-identical |
| JSON inputs/results | Parsed successfully |
| Source hashes before/after validation | Unchanged |
| Local Nix | Not executed; Nix is not installed locally |
| Remote Nix/CI | Passed on the configured `ubuntu-24.04` runner |

Tests include the lab's semantic invariants and failure cases, deterministic publication, invalid arguments and refusal to overwrite existing output. The empty `COMPLETE` marker was created after all three report files succeeded.

## Retained result

[summary.md](summary.md) contains the complete readable result and limitations. [inputs.json](inputs.json) and [results.json](results.json) preserve the common fixture and every policy outcome.

This evidence establishes the authored seed's behavior and local repeatability. It does not establish live owner integration, model or learner improvement, protected evaluation, physical performance, or external replay. The [experiment protocol](../../docs/experiment-protocol.md) defines the actual units, populations and trust boundary.

Evidence was generated before the seed commit; raw reports truthfully leave source revision unrecorded. The bootstrap manifest binds exact code, tests, toolchain, Nix/CI inputs, output artifacts and logs by SHA-256. It is a local validation record, not the future external evidence contract.

## Remote Nix qualification

[GitHub Actions run 43618037104](https://github.com/OnixResearch/data-lab/actions/runs/43618037104) passed for seed commit `2c7aa3f78b8fdbb329d9a23742f9470272042ad9`. The observed job completed the pinned `nix flake check`, `nix build`, seed experiment and artifact upload successfully. The flake checks execute package tests, formatting, Clippy and the doctest command.

[ci-receipt.json](ci-receipt.json) retains exact run/job/step status and artifact metadata. GitHub retains the run artifact, source revision and input hashes for 14 days; its archive was not downloaded for this receipt. The committed local inputs/results/logs above remain available independently of that retention window. Additional configured platforms require separate executed evidence.
