# Design

Keep the input and core explicit and deterministic. Compute family-or-content connected components before exclusion, so a later bridge cannot evade a direct-only split check. Exclude held-out and contaminated training rows, then unknown costs, then canonicalize each content key using the first remaining training record.

Both reference policies rank the same safe known-cost canonical set. Input order takes the earliest affordable row; domain balancing prefers the least-selected domain with an affordable row, using input order for ties. Costs debit one finite aggregate budget; explicit zero costs and absent costs remain different. Keep all rows and primary exclusion reasons.

The imperative CLI serializes the fixed fixture and complete report, creates a new output directory, writes all content files, then creates an empty completion marker. Source revision stays explicitly unrecorded until a separate validation manifest binds it. No speculative universal corpus/learner adapter is introduced.

See the [protocol](../../../docs/experiment-protocol.md) and [architecture](../../../docs/architecture.md) for metric and owner boundaries.
