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
cargo run --locked -- compare-hris-ontology --out runs/hris-ontology
cargo run --locked -- compare-repo-survey --out runs/repo-survey
cargo run --locked -- evaluate-drifting-distillation --out runs/drifting-distillation
cargo run --locked -- evaluate-selfplay-pretraining --out runs/selfplay-pretraining
cargo run --locked -- compare-relational-incontext --out runs/star-rtj
cargo run --locked -- import-jev-decisions --out runs/jev-decisions
cargo run --locked -- import-marin-mochi --out runs/marin-mochi
cargo run --locked -- compare-tagging-passes --out runs/tagging-passes
cargo run --locked -- qualify-ssr --out runs/ssr-qualification
cargo run --locked -- compare-rollout-chaining --out runs/rollout-chaining
cargo run --locked -- compare-ontoaxiom --out runs/ontoaxiom
cargo run --locked -- egglog-augment-and-parity-audit --enable-experiment --out runs/egglog-augment
```

External bounded JSON manifests/specs may also be passed via `--manifest FILE` (`audit-rsi-splits`) or `--input FILE` (`compare-target-cohorts`, `compare-replay-policies`, `import-rsi-cohort`, `compare-learner-cohorts`, `account-experience-costs`, `qualify-equivalence-keys`, `compare-hris-ontology`, `compare-repo-survey`, `evaluate-drifting-distillation`, `evaluate-selfplay-pretraining`, `compare-relational-incontext`, `import-jev-decisions`, `import-marin-mochi`, `compare-tagging-passes`, `qualify-ssr`, `compare-rollout-chaining`, `compare-ontoaxiom`). The output directory must be new and its parent must exist. Each command writes `inputs.json`, `results.json`, `summary.md`, then an empty `COMPLETE` marker. The marker means the artifact set was published. Rust is pinned to 1.85.1; the Cargo commands also work outside Nix with that toolchain installed.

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
| Effective-dated HRIS ontology comparison (`compare-hris-ontology`, `#6`) | Synthetic-only HRIS contract (`<= 8` tables, `<= 10,000` rows/instance, `<= 60` questions, `>= 2` discriminating database instances) comparing bare schema, independently curated synthetic metadata, and Auto Ontology (`NVIDIA/auto-ontology @ 9fba3244`), separating matched-scaffold from upstream no-tool-vs-tool comparisons, disabling primary exemplars, scoring `rev_1 -> rev_2` changed vs unaffected questions, accounting `#3` costs (`unknown != 0`), and emitting `GO`/`NO-GO`/`INCONCLUSIVE` |
| Source-grounded repository-history survey (`compare-repo-survey`, `#7`) | Freezes `30..=100` public commits with verified FIPS 180-4 SHA-256 content hashes, transitive lineage and chronological split isolation, `diff_established`/`author_claimed`/`model_inferred` separation, exact `(commit_sha, file_path, span_id)` citation checks, prompt-injection and forced-choice failure accounting, default-off SSR (`arXiv:2510.08338v3`), quality-vs-coverage, reviewer correction time, `#3` costs, and review-only export framing (`Mneme #21`) |
| Drifting dataset distillation evaluation (`evaluate-drifting-distillation`, `#8`) | Synthesized (distillation via drifting / distributional matching) vs selection-based curation under matched compute and storage budgets (`#2`, `#3`), enforcing split isolation (`#4`) on drifting reference statistics, separating intermediate coverage/compression/drift and synthesis failures from multi-cohort held-out outcomes, and keeping upstream ImageNet claims non-gating |
| Zero-data self-play pretraining evaluation (`evaluate-selfplay-pretraining`, `#10`) | Full-funnel `#3` cost accounting across attempted, non-halting, invalid, trivial, duplicate, and usable programs comparing human-curated fixed corpora against zero-data UTM self-play and synthetic-seed curricula, with deterministic round-by-round collapse diagnostics, disjoint external held-out cohorts, and non-gating speculative provenance framing |
| STAR RT-J relational in-context comparison (`compare-relational-incontext`, `#11`) | Strictly default-off (`execution_enabled = false`) bounded RelBench contract with pre-score pins, THE JOIN / RelBench lineage explicitly distinguishing LLM-generated from independently verified labels, matched `example_set_sha256` across a frozen example-budget grid, complete task reporting (evaluated/failure/abstention/unsupported schema), and strict rejection of upstream claims as acceptance targets |
| Jev 720k decision dataset importer (`import-jev-decisions`, `#9`) | Bounded contract harness pinning bookmark `x.com/MaziyarPanahi/status/2118418069920088298`, explicitly flagging unlocated source URL/license with zero unpinned network downloads, verifying FIPS 180-4 SHA-256 row & sample manifests, enforcing transitive decision/session/parent split quarantine, conserving 100% of rows, accounting `#3` costs (`unknown != 0`, definite overflow precedence), and auditing source labels against independent labels before admission |
| Marin Mochi intermediate-checkpoint importer (`import-marin-mochi`, `#12`) | Strictly default-off (`execution_enabled = false`, `local_fetch_enabled = false`) bounded manifest cohort (`<= 8` phase-spanning snapshots including `step-393491` / `main`) for `open-athena/Marin-Mochi-535B-A23B` pinning `marin-community/marin-tokenizer @ a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2`, `OpenMDW-1.1`, `hf-upload-manifest.json`, absent optimizer/dataloader/post-training state, weights-out-of-git & no-overwrite guards, filter conservation, `#3` unknown-cost accounting, and probe contamination isolation |
| First-pass vs two-stage folder-rulebook filing (`compare-tagging-passes`, `#13`) | Frozen authored short-item & folder-tree comparison with held-out gold labels strictly withheld from filer and rule-author, forbidding X/Instagram scraping and paid APIs, handling unavailable models as `unsupported_model_unavailable`, reporting agreement/precision/recall/over-filing/under-filing/abstention/disagreement, exact evaluated-set-gated paired deltas, amortized rule-authoring `#3` costs (`unknown != 0`), and separate downstream held-out cohort outcomes |
| Semantic Similarity Rating qualification (`qualify-ssr`, `#14`) | Default-off check pinning `arXiv:2510.08338v3` and `pymc-labs/semantic-similarity-rating @ 86dcd2597c7824e4fd6546b884c5500c43a4b022` (`v1.1.0`), recording the Apache-2.0/MIT license conflict and `1.0.0`/`v1.1.0` version mismatch, computing exact integer five-point PMFs (`10000` bps) with 2-reference-set averaging, verifying monotonicity, calibration, paraphrase invariance, prompt sensitivity, negation flip, and degenerate uniformity, and keeping SSR strictly non-gating and separate from independent task checkers and `#13` |
| Rollout-calibrated mechanical task chaining (`compare-rollout-chaining`, `#15`) | Default-off (`default_off_enforced = true`, `live_rl_execution_enabled = false`) comparison of `rollout_calibrated_chaining` against `static_unfiltered_pool`, `static_difficulty_filtered_no_chain`, `uncalibrated_random_chaining` (over-chaining collapse control), and `hidden_calibration_budget_control` (hidden-probe cheating control) under strictly matched rollout, labeling, and `#3` six-dimension budgets (`unknown != 0`, definite overflow precedence), counting all atomic and composite calibration probes against the budget, verifying FIPS 180-4 task digests and transitive split quarantine, and evaluating paired held-out composite/harder transfer and atomic retention cohorts |
| OntoAxiom cohort & functorial migration invariants (`compare-ontoaxiom`, `#16`, `#17`) | Default-off (`default_off_enforced = true`, `live_llm_execution_enabled = false`, `external_network_fetch_enabled = false`) pinned OntoAxiom (`arXiv:2512.05594`, `unverified_non_gating`) cohort import & comparison across all 5 axiom types (`subclass`, `disjoint`, `subproperty`, `domain`, `range`) comparing `schema_curated_baseline`, `auto_ontology` (`#6`), opt-in `bounded_axiom_induction`, and `unavailable_external_runtime` under FIPS 180-4 SHA-256 lineage, transitive split quarantine, `#3` 6-dim labeling/cost accounting, and Spivak et al. (`arXiv:1602.03501`) $\Delta_F \circ \Sigma_F$ functorial migration round-trip & lossy/orphan-key checks (`check_functorial_migration_invariants`, cross-linked with `OnixResearch/schema-migration-core`) |
| CPU Egglog `M = 3` equivalent-program augmentation & parity-split hygiene (`egglog-augment-and-parity-audit`) | Strictly default-off (`--enable-experiment`, `gpu_calls = 0`, `teacher_calls = 0`, `optimizer_updates = 0`) pure-Rust Datalog-guarded e-graph adapting `OnixResearch/rsi-lab` Wave E2 with a precedence- and associativity-aware natural-syntax pretty-printer (`-79.26%` parens, `-22.10%` lexical tokens, `12/12` distinct verified forms, `228/228 = 100%` VM equivalence, `32` silent semantic corruptions caught vs unguarded ablation) plus Wave Z7/Z8 fail-closed even-DEV/odd-OOD parity-split disjointness & fair `>= 2`-shot structured text baseline hygiene validator |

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
- [Research cohorts batch 2 OpenSpec change (`#6`, `#7`, `#8`, `#10`, `#11`)](openspec/changes/research-cohorts-ontology-survey-distillation-selfplay-rtj/proposal.md)
- [External imports, folder-rulebook tagging, and SSR qualification OpenSpec change (`#9`, `#12`, `#13`, `#14`)](openspec/changes/external-imports-tagging-and-ssr-qualification/proposal.md)
- [Rollout-calibrated mechanical task chaining OpenSpec change (`#15`)](openspec/changes/rollout-calibrated-task-chaining/proposal.md)
- [OntoAxiom cohort and functorial migration OpenSpec change (`#16`, `#17`)](openspec/changes/ontoaxiom-cohort-and-functorial-migration/proposal.md)
- [Executed bootstrap evidence](evidence/bootstrap/README.md)
- [RSI split quarantine and target-cohort evidence](evidence/rsi-split-quarantine-and-target-cohorts/README.md)
- [Retained replay under corrections evidence](evidence/retained-replay-under-corrections/README.md)
- [Foundational cohort import, multi-cohort curation, cost accounting, and equivalence evidence](evidence/foundational-cohort-cost-equivalence/README.md)
- [Research cohorts batch 2 evidence (`#6`, `#7`, `#8`, `#10`, `#11`)](evidence/research-cohorts-batch2/README.md)
- [Final imports, tagging, and SSR qualification evidence (`#9`, `#12`, `#13`, `#14`)](evidence/final-imports-tagging-ssr/README.md)
- [Rollout-calibrated mechanical task chaining evidence (`#15`)](evidence/rollout-calibrated-task-chaining/README.md)
- [OntoAxiom cohort and functorial migration evidence (`#16`, `#17`)](evidence/ontoaxiom-cohort-and-functorial-migration/README.md)
- [How the labs fit together](docs/lab-map.md)

## Validation

The seed passed 11 tests, formatting and Clippy with warnings denied. Two local runs produced byte-identical artifacts. [GitHub CI](https://github.com/OnixResearch/data-lab/actions/runs/43618037104) passed the pinned Nix checks, build and seed experiment on its Linux runner. [Retained evidence](evidence/bootstrap/README.md) records the exact scope, source hashes and results.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
