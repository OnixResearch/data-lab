# Design

## Pure core vs imperative shell

All JSON parsing, strict schema/bounds validation, SHA-256 verification, transitive lineage/split closure, cost accounting (`unknown != 0`), multi-instance/revision/collapse/budget evaluation, and deterministic JSON/Markdown report generation live in five new pure deterministic Rust modules with zero external crate dependencies (`Cargo.toml` and `Cargo.lock` untouched, `unsafe_code = "forbid"`):

- `src/hris_ontology.rs` (`#6`): Effective-dated synthetic HRIS ontology comparison engine (`compare-hris-ontology`).
- `src/repo_survey.rs` (`#7`): Source-grounded repository-history survey comparison engine (`compare-repo-survey`).
- `src/drifting_distillation.rs` (`#8`): Dataset distillation via drifting vs selection-based curation evaluation engine (`evaluate-drifting-distillation`).
- `src/selfplay_pretraining.rs` (`#10`): Zero-data / synthetic-seed self-play pretraining vs fixed-corpus evaluation engine (`evaluate-selfplay-pretraining`).
- `src/star_rtj.rs` (`#11`): STAR RT-J default-off relational in-context vs flattened-table comparison contract engine (`compare-relational-incontext`).

Shared primitives already in the crate are reused directly without duplication:
- `src/json.rs` (strict bounded dependency-free JSON parser, integer-only / no floats, duplicate-key and unknown-key rejection, deterministic string quoting).
- `src/sha256.rs` (pure-Rust FIPS 180-4 SHA-256).
- `src/cost_accounting.rs` (`CostStatus`, `CostMeasurement`, `SixDimCosts` vocabulary for `#3`).
- `src/rsi_splits.rs` (`is_sha256_hex`).

`src/main.rs` adds only CLI parsing and dispatch for the five new subcommands, reusing `read_bounded_utf8` and `publish_artifacts` (`inputs.json`, `results.json`, `summary.md`, then empty `COMPLETE`).

## Pinned upstream references (related work, not executed dependencies)

- **`#6`**:
  - `NVIDIA/auto-ontology @ 9fba32446a03a62290a4314a336e409fcfb61c52` (Apache-2.0)
  - `NVIDIA/auto-ontology-eval @ 0b88bbdf751b1e853cc268567f7f783042538f1b` (Apache-2.0)
  - Boundaries: Inference Lab owns model execution; Memory Lab `#3` owns persistent correction/retraction adapters; Data Lab evaluates only metadata versions admitted to each query.
- **`#7`**:
  - `eunomia-bpf/code-survey @ 4f1e50bf4675042be7908ec12338bf4fce25aa90` (prior art; forced-choice/retry pitfall explicitly modeled and rejected)
  - `arXiv:2510.08338v3` / `pymc-labs/semantic-similarity-rating @ 86dcd2597c7824e4fd6546b884c5500c43a4b022` (related method, default-off auxiliary option only; never replaces deterministic baselines, citations, or human review)
  - Boundaries: `Mneme #21` is a possible future review-only consumer; Data Lab never auto-promotes proposed labels into trusted memory or agent authority.
- **`#8`**:
  - Bookmark `x.com/leothecurious/status/2122584139261943854` and author thread `twitter.com/GCazenavette/status/2121322809532268591` (unverified author claims, non-gating).
  - Builds on `#2` (multi-cohort matched-budget comparison) and `#4` (content/lineage split isolation).
- **`#10`**:
  - Bookmark `x.com/michaelyli_/status/2103534415033119001` (paper not located in sweep; post-only speculative unverified claim, non-gating).
  - Builds on `#3` (full-funnel 6-dimension cost accounting).
- **`#11`**:
  - Posts `x.com/pandeyparul/status/2122684122896474398` and `x.com/_rishabhranjan_/status/2115887274407907588`
  - Project `star-project.stanford.edu/rt-j/`, Paper `arXiv:2610.17867`, Code `github.com/stanford-star/relational-transformer`, Weights `huggingface.co/stanford-star/rt-j`
  - Execution is strictly **default-off** (`execution_enabled = false`, no adapter, no model download, no dataset import). RSI Lab retains learner training; Inference Lab retains serving measurements.

## Key invariants across `#6`, `#7`, `#8`, `#10`, `#11`

1. **No floats, no randomness, no clocks, no host-path leaks**: All rates and metrics use exact integer counts or basis points (`0..=10_000`), all maps use `BTreeMap`/`BTreeSet`, and serialized outputs contain zero host filesystem paths or timestamps.
2. **Unknown cost is never zero**: Every cost field uses `CostMeasurement` (`status == Unknown <=> amount.is_none()`); unknown costs prevent exact total/unit-cost claims and disqualify arms from unqualified `GO` or `gain` verdicts.
3. **Complete denominators & failure retention**: Every question, commit, attempt, program rollout, synthetic sample, or relational task is conserved in output counts; no missing output, abstention, timeout, SQL error, injection failure, synthesis collapse, or unsupported schema is ever silently dropped.
4. **Fail-closed split isolation & provenance**: Held-out labels/splits/future revisions are strictly checked for zero leakage into ingestion, curation, retrieval, drifting reference sets, self-play seeds, or in-context demonstration sets; SHA-256 content digests are verified against raw payloads where carried.
5. **Honest claim boundaries**: Every built-in fixture explicitly declares `authored_contract_fixture` (or `default_off_contract_fixture` for `#11`) and marks upstream author claims as `non_gating: true` and `upstream_claims_used_as_targets: false`.
