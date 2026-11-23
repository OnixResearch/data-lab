# Data Lab RSI split quarantine report

Manifest `rsi-beyond-rules-r1-split-audit-v1` targeting `OnixResearch/rsi-lab @ 8948b339cef809ab329aa8d6fe97968ffa9f9678` (campaign `beyond-rules-20261122`). Cost basis: authored_experiment_units_not_currency_or_wall_time.

## Complete population accounting

| Disposition | Count | Share of population |
| --- | --- | --- |
| `eligible` (train) | 6 | 6/25 |
| `exact_id_collision` (train quarantined) | 1 | 1/25 |
| `content_key_leak` (train quarantined) | 2 | 2/25 |
| `lineage_component_leak` (train quarantined) | 2 | 2/25 |
| `unknown_cost` (train excluded) | 1 | 1/25 |
| `duplicate` (train excluded) | 1 | 1/25 |
| `held_out_val` | 4 | 4/25 |
| `held_out_lockbox` | 4 | 4/25 |
| `excluded_prior` | 4 | 4/25 |
| **Total rows** | **25** | **25/25** |

## Family breakdown

| Family | Total | Train | Eligible | Quarantined | Unknown cost | Duplicate | Protected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `harbor_shape` | 2 | 0 | 0 | 0 | 0 | 0 | 2 |
| `nontrivial_local_vs_remote` | 23 | 13 | 6 | 5 | 1 | 1 | 10 |

## Cost accounting and key classification

- Eligible training costs (known): generation=10, labeling=20, filtering=5, total=35 (includes 1 explicit zero-cost eligible row(s)).
- All training rows known-cost floor: 80; exact total across all training rows: unknown (null) (1 training row(s) have at least one unknown cost field).
- Administrative metadata fields: `scenario_id`, `family`, `seed`, `lineage_group`, `pool_label`.
- Cryptographic content-hash rows: 8; administrative metadata content-key rows: 17.
- Boundary note: Administrative metadata keys are not cryptographic hashes. Rows marked cryptographic_hash are checked for 64-char lowercase SHA-256 hex format and exact equality against upstream normalized_parent digests; Data Lab does not re-hash raw scenario bytes in manifest-only audits.

Primary training reason precedence is mutually exclusive: `exact_id_collision` > `content_key_leak` > `lineage_component_leak` > `unknown_cost` > `duplicate` > `eligible`. Held-out labels and outcomes are absent and never rank or tune training records. Every input row is preserved in `results.json`. The empty `COMPLETE` marker means only that the artifact set was published.

