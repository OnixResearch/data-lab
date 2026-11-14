# Working in Data Lab

Build bounded comparative experiments about data and experience quality. Read the architecture, protocol and pinned source review before changing selection semantics or adding an adapter.

Keep validation, lineage closure, eligibility, selection and aggregation in a pure deterministic Rust core. Keep arguments, serialization, files, clocks, external corpora, models, credentials and training effects in explicit shells/adapters. Bound record count, string lengths, costs, budgets, runtime and output.

## Evidence rules

- Preserve every candidate row, including duplicate, contaminated, unaffordable and unknown-cost records. State primary-reason precedence and expose all original metadata.
- Keep training, validation and test families isolated across content and lineage closure before policy selection. Administrative metadata may exclude records; held-out labels, outcomes and evaluator feedback may not rank or tune candidates.
- Do not treat an authored content key as a cryptographic hash or semantic-equivalence proof. Pin actual content and normalized lineage under an admitted owner contract before importing external evidence.
- Unknown cost is never zero. Separate acquisition, generation, labeling, filtering, training and evaluation costs; record unsuccessful work and coverage gaps. A seed's authored labeling units are not money, elapsed time or complete experiment cost.
- Coverage, deduplication rate and selected count are intermediate measurements. Transferable improvement requires independently checked held-out task outcomes across distinct cohorts, matched aggregate budgets and repeated runs.
- A completion marker means the output artifact set was published. It does not establish learner success or production acceptance. Repeated deterministic output is not statistical replication.

## Boundaries

RSI Lab owns curriculum, replay and learner training. Memory Lab owns memory-policy comparisons; Mneme/Memory IR retain memory semantics. Inference Lab owns model execution measurement; Systems Lab owns composed runtime measurements. Consume their versioned contracts through scoped adapters. Do not migrate production implementations or create a new trainer, model registry, memory store or acceptance authority here.

Inspect pinned implementation source before proposing behavior, and distinguish existing code, open issue scope and actually executed integration. The current CLI has one authored fixture and no external input parser or adapter API.

## Changes and verification

For a semantic change, update an OpenSpec proposal, design, tasks and requirements. Declare the hypothesis, common eligibility gate, changed factor, held-constant budgets, metric populations and limits. Record actual observed validation before checking tasks complete.

Use `cargo fmt --all --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked`, and the bounded benchmark. Use `nix flake check --no-update-lock-file` when available. Test meaningful invariants and failure cases; avoid redundant implementation-mirroring tests.

Keep generated runs in ignored `runs/`. Publish to a new output directory with `COMPLETE` last. Commit only bounded reviewed evidence with exact provenance; never raw secrets, unrestricted private corpora, provider credentials or unbounded logs.
