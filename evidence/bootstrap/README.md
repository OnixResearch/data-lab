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
| Remote Nix/CI | Pending qualification |

Tests include the lab's semantic invariants and failure cases, deterministic publication, invalid arguments and refusal to overwrite existing output. The empty `COMPLETE` marker was created after all three report files succeeded.

## Retained result

[summary.md](summary.md) contains the complete readable result and limitations. [inputs.json](inputs.json) and [results.json](results.json) preserve the common fixture and every policy outcome.

This evidence establishes the authored seed's behavior and local repeatability. It does not establish live owner integration, model or learner improvement, protected evaluation, physical performance, or external replay. The [experiment protocol](../../docs/experiment-protocol.md) defines the actual units, populations and trust boundary.

Evidence was generated before the seed commit; raw reports truthfully leave source revision unrecorded. The bootstrap manifest binds exact code, tests, toolchain, Nix/CI inputs, output artifacts and logs by SHA-256. It is a local validation record, not the future external evidence contract.

Remote Nix qualification will be recorded after its observed result. Additional configured platforms require separate executed evidence.
