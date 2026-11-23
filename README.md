# Data Lab

Comparative experiments in how generated, retained and curated experiences affect learning across tasks and learners. Data Lab owns the experiment cohorts, curation comparisons, provenance and cost accounting. RSI Lab retains curriculum, replay and training implementations; Memory Lab retains memory-policy comparisons.

The first executable is a dependency-free Rust corpus-curation experiment. It compares input-order selection with domain-balanced selection under one common labeling-unit budget. It checks selection mechanics, split isolation and complete exclusion accounting. No learner, model, external corpus or physical cost instrument runs in this seed.

## Run the experiments

```sh
nix develop
cargo test --locked
mkdir -p runs
cargo run --locked -- benchmark --out runs/first-baseline
cargo run --locked -- audit-rsi-splits --out runs/rsi-splits-audit
cargo run --locked -- compare-target-cohorts --out runs/target-cohorts
cargo run --locked -- compare-replay-policies --out runs/replay-policies
cargo run --locked -- import-rsi-cohort --out runs/rsi-cohort-import
cargo run --locked -- compare-learner-cohorts --out runs/learner-cohorts
cargo run --locked -- account-experience-costs --out runs/experience-costs
cargo run --locked -- qualify-equivalence-keys --out runs/equivalence-keys
```

External bounded JSON manifests/specs may also be passed via `--manifest FILE` (`audit-rsi-splits`) or `--input FILE` (`compare-target-cohorts`, `compare-replay-policies`, `import-rsi-cohort`, `compare-learner-cohorts`, `account-experience-costs`, `qualify-equivalence-keys`). The output directory must be new and its parent must exist. Each command writes `inputs.json`, `results.json`, `summary.md`, then an empty `COMPLETE` marker. The marker means the artifact set was published. Rust is pinned to 1.85.1; the Cargo commands also work outside Nix with that toolchain installed.

## What is implemented

| Area | Seed behavior |
| --- | --- |
| Corpus | 14 authored rows with record, domain, family, content-equivalence key, split and optional labeling cost |
| Eligibility | Quarantine every training row transitively related by family or content key to validation/test data |
| Unknown cost | Exclude unknown-cost training rows; explicit zero cost remains distinct |
| Deduplication | First eligible known-cost training row per content key is canonical; every duplicate remains in the report |
| Policies | `input-order` and `domain-balanced`, using the same eligibility gate, costs and budget |
| Budget | Six authored labeling units; each eligible fixture record costs two units |
| Results | All input rows, primary dispositions, duplicate links, lineage-component IDs, selection order, selected costs and domain counts |
| RSI split quarantine (`audit-rsi-splits`) | Pure-Rust bounded JSON parser and undirected transitive closure over `scenario_id`, `seed`, `content_key`, and `lineage_group` across `train`/`val`/`lockbox`/`excluded` grounded in `rsi-lab @ 8948b339` (`R1 TRAIN`, `R1 VAL`, `A/A`, `beyond_rules_lockbox_reservation`, `exclusions_v54`) plus adversarial leak, duplicate, unknown-cost, and zero-cost fixtures |
| Target cohort comparison (`compare-target-cohorts`) | Bounded comparison of `oracle_distilled` vs `outcome_only_binary` (`pure_binary`) under a matched 6-category aggregate budget retaining all failed, rejected, quarantined, duplicate, and unknown-cost attempts and separating intermediate curation metrics from independently checked held-out outcomes across distinct cohorts |
| Retained/replayed experience policies (`compare-replay-policies`) | Bounded comparison of `naive-fifo-replay`, `uncorrected-priority-replay`, and `retraction-aware-balanced-replay` under delayed corrections, transitive retraction lineage, supersession, paired original/changed-policy controls, and strictly matched separate `(storage, labeling, training)` budgets referencing `memory-lab @ 0b1a557a` and `rsi-lab @ a667d4e8` |
| Bounded RSI cohort importer (`import-rsi-cohort`, `#1`) | Pure-Rust FIPS 180-4 SHA-256 verification of immutable record bytes and manifest bindings for `rsi-lab @ a667d4e8`, complete row conservation without rewriting splits/lineage, explicit unsupported-field preservation, owner-vs-adapter count equivalence, and local curation comparison over the exact imported cohort |
| Multi-cohort curation comparison (`compare-learner-cohorts`, `#2`) | Frozen pre-execution contract comparing curation arms across `>= 2` distinct `(learner_id, domain_id)` cohorts under matched `(acquisition, generation, labeling, filtering, training)` budgets, repeated paired/counterbalanced runs, input-order & no-change controls, incomplete-cost disqualification, retention checks, and separate per-cohort verdicts |
| Full-funnel 6-dimension cost accounting (`account-experience-costs`, `#3`) | Bounded accounting across `attempted -> produced -> independently_checked -> unique -> eligible -> selected_accepted` keeping all 6 cost dimensions separate (`measured`/`derived`/`estimated`/`unknown`), preserving retries/failed/interrupted/rejected/duplicate work, deduplicating overlapping shared leases, tracking amortized rule-authoring labeling cost separately from selection debits, and reporting exact cost-per-accepted denominators |
| Equivalence key qualification (`qualify-equivalence-keys`, `#4`) | Explicit separation of cryptographic SHA-256 content hashes, canonical normalized keys (`normalized_parent`), and administrative metadata keys; bounded transitive closure retaining cycles/aliases/descendants; canonical metadata conflict auditing without silent cheaper-duplicate substitution; adversarial collision/false-merge/false-split/bypass controls; and held-out selector-view isolation audit |

Eight unique training rows are eligible: six algebra, one code and one planning. Both policies select three records and debit six units. Input order covers one of the three eligible domains; domain balancing covers all three. This authored result demonstrates the expected coverage tradeoff. It does not establish semantic diversity, learning gains, transfer, lower actual cost or an optimal selection policy.

The family and content keys are supplied administrative metadata, not computed hashes or verified semantic equivalence. Held-out metadata is used for exclusion; no held-out labels or outcomes exist in the fixture. Selectors are trusted code in one process, so this is not an access-control boundary.

## Research direction

The first real comparison should hold acquisition, labeling and training budgets constant across curation arms, evaluate at least two distinct learner/domain cohorts on untouched task families, and retain all unsuccessful and unknown-cost work. A coverage gain becomes interesting only if independent task outcomes improve under those conditions.

| Existing owner | Responsibility retained there |
| --- | --- |
| [RSI Lab](https://github.com/OnixResearch/rsi-lab) | Curriculum, experience generation, replay, learner training and existing acceptance gates |
| [Memory Lab](https://github.com/OnixResearch/memory-lab) | Retrieval, correction, consolidation and forgetting comparisons |
| [Mneme](https://github.com/OnixResearch/mneme) / [Memory IR](https://github.com/OnixResearch/memory-ir) | Their memory semantics, persistence and representations |
| [Inference Lab](https://github.com/OnixResearch/inference-lab) | Model execution and serving measurements |
| [Systems Lab](https://github.com/OnixResearch/systems-lab) | Composed execution, shared serving, state sharing and recovery experiments |
| Data Lab | Comparative data cohorts, curation policies, lineage/cost joins and scoped reports |

## Read next

- [Architecture and owner boundaries](docs/architecture.md)
- [Exact experiment protocol](docs/experiment-protocol.md)
- [Pinned source review](docs/source-review.md)
- [Research roadmap](docs/roadmap.md)
- [Contribution instructions](AGENTS.md)
- [Seed OpenSpec change](openspec/changes/seed-budgeted-curation/proposal.md)
- [RSI split quarantine and target-cohort OpenSpec change](openspec/changes/rsi-split-quarantine-and-target-cohorts/proposal.md)
- [Retained replay under corrections OpenSpec change](openspec/changes/retained-replay-under-corrections/proposal.md)
- [Foundational cohort import, multi-cohort curation, cost accounting, and equivalence qualification OpenSpec change](openspec/changes/foundational-cohort-cost-equivalence/proposal.md)
- [Executed bootstrap evidence](evidence/bootstrap/README.md)
- [RSI split quarantine and target-cohort evidence](evidence/rsi-split-quarantine-and-target-cohorts/README.md)
- [Retained replay under corrections evidence](evidence/retained-replay-under-corrections/README.md)
- [Foundational cohort import, multi-cohort curation, cost accounting, and equivalence evidence](evidence/foundational-cohort-cost-equivalence/README.md)
- [How the labs fit together](docs/lab-map.md)

## Validation

The seed passed 11 tests, formatting and Clippy with warnings denied. Two local runs produced byte-identical artifacts. [GitHub CI](https://github.com/OnixResearch/data-lab/actions/runs/43618037104) passed the pinned Nix checks, build and seed experiment on its Linux runner. [Retained evidence](evidence/bootstrap/README.md) records the exact scope, source hashes and results.
