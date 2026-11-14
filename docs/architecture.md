# Architecture and boundaries

## Seed

The Rust library validates an explicit corpus, computes administrative lineage components, applies a common eligibility gate, and evaluates each selection policy. It has no I/O, clocks, environment reads, random state or learner effects. The CLI selects the authored fixture, serializes its inputs and complete results, and publishes a new artifact directory.

Family equality and content-key equality are two edges in one undirected relation. Their transitive closure is computed before looking at record cost or selection order. Any component containing validation/test data quarantines all its training rows. This prevents a renamed content copy or a later bridge record from bypassing a direct-only split check.

Safe training rows with unknown labeling cost are excluded. The first remaining training row for each content key becomes canonical. Duplicate representatives therefore cannot be chosen from quarantined, held-out or unknown-cost rows. Canonicalization is fixed before policy ranking and is independent of the selected budget; it does not search duplicate copies for the cheapest estimate. All copies remain in the record set.

Both policies select only affordable canonical training rows. Input order chooses the earliest remaining record. Domain balancing chooses a remaining record from the least-selected domain, breaking ties by authored record order. These are small local reference policies; the latter is not an optimal knapsack, semantic-diversity estimator or learning curriculum.

## Future adapters

A real corpus adapter must bind immutable bytes, source and generator identities, normalization/equivalence version, parent lineage, declared split and exposure history, label source, known/unknown costs, and every exclusion. Selection should use an explicitly limited training view. The current in-process algorithm is not a security boundary against a malicious selector.

External learner execution belongs to the chosen owner. Data Lab can compare frozen selected cohorts and join resulting source-bound receipts. It cannot infer improved learning from corpus metrics, silently retune held-out tasks, or grant promotion authority from a favorable score.

| Concern | Owner and consumed evidence |
| --- | --- |
| Episode records, manifests and replay | RSI Lab's existing data/training contracts |
| Recursive experience admission and retained capability | RSI Lab's existing curriculum and acceptance gates |
| Memory retention/correction behavior | Memory Lab comparisons over Mneme/Memory IR contracts |
| Task-family validity and independent checking | The selected existing task owner; Environment Lab may host reusable experimental comparisons |
| Model execution and costs | Inference Lab/backend adapters, with unknown measurements retained |
| Runtime, persistence and shared-service costs | Systems Lab and existing runtime owners |

The new lab starts before cross-consumer extraction is justified. Its charter permits those comparisons, while its executable remains the narrow authored seed. Reusable components should be extracted only after multiple credible consumers establish the same neutral contract.
