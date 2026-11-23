# RSI split quarantine requirements

## Requirement: bounded manifest parsing and validation

The core SHALL parse bounded JSON split manifests without external dependencies, rejecting oversized payloads, deep nesting, duplicate JSON keys, out-of-range counts/costs, empty or oversized strings, duplicate `row_id`s, and malformed `cryptographic_hash` digests before auditing.

### Scenario: invalid cryptographic digest or duplicate row ID

Given a manifest row declaring `content_key_kind: "cryptographic_hash"` with a non-64-hex string, or two rows sharing a `row_id`, when parsing or validation runs, it returns an explicit error and produces no output.

## Requirement: transitive split quarantine across all four link dimensions

The core SHALL compute undirected connected components across all manifest rows (`train`, `val`, `lockbox`, `excluded`) under equal `scenario_id`, equal `seed`, equal `content_key`, or equal non-null `lineage_group`. Every training row in a component containing any non-train (`val`, `lockbox`, or `excluded`) row SHALL be quarantined regardless of row order or cost availability. Task `family` SHALL NOT collapse unrelated scenarios across splits.

### Scenario: transitive two-hop content-key leak

Given training row A sharing `lineage_group` with training bridge row B, where B shares `content_key` with a `lockbox` row placed later in the manifest, when `audit-rsi-splits` runs, B receives `content_key_leak` and A receives `lineage_component_leak`. Neither is eligible.

### Scenario: exact ID collision takes precedence over content-key leak

Given a training row sharing both `scenario_id` and `content_key` with a `val` row, when `audit-rsi-splits` runs, its primary disposition SHALL be `exact_id_collision`.

## Requirement: explicit unknown-cost and zero-cost separation and canonical deduplication

Untainted training rows with any absent (`null`) cost field SHALL receive `unknown_cost` and SHALL NOT be treated as zero cost or block later known-cost training rows with the same `content_key`. Untainted training rows with all cost fields explicitly `0` SHALL remain eligible. Later untainted known-cost training rows duplicating an earlier eligible training row's `scenario_id` or `content_key` SHALL receive `duplicate` with `duplicate_of` naming the canonical `row_id`.

### Scenario: unknown cost vs explicit zero cost

Given an untainted training row with `labeling_units: null` followed by a known-cost training row with the same `content_key`, and another untainted training row with all cost fields equal to `0`, when `audit-rsi-splits` runs, the unknown-cost row receives `unknown_cost`, the later known-cost copy becomes `eligible`, and the explicit zero-cost row is `eligible`.

## Requirement: administrative metadata vs cryptographic hash distinction and held-out non-ranking

The audit receipt SHALL explicitly distinguish administrative metadata fields (`scenario_id`, `family`, `seed`, `lineage_group`, `pool_label`) from cryptographic content hashes (`content_key_kind: cryptographic_hash`). Changing held-out row costs, families, or pool labels SHALL NOT alter training eligibility or order.

## Requirement: complete row retention and deterministic publication

Every input row SHALL appear in `results.json` with its original metadata, component ID, primary disposition, optional `duplicate_of`, and tainting splits. The CLI `data-lab audit-rsi-splits` SHALL publish `inputs.json`, `results.json`, `summary.md`, and empty `COMPLETE` last to a fresh directory with byte-identical repeatability.
