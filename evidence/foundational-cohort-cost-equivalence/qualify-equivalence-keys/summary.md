# Data Lab content and lineage equivalence key qualification

Qualification `rsi-lab-equivalence-qualification-v1` for `OnixResearch/rsi-lab` @ `a667d4e89f82a0af880b218bee5380abbc8aaf9e` (task family `recursive_curriculum_comm_v1`).
Byte hashing `sha256-utf8-raw-bytes-v1` (`exact`) | normalization `rsi-normalized-parent-alpha-rename-v1` | canonicalization policy `first_eligible_in_authored_order`.

## Full audited population & contamination rates

| Total audited | Train | Held-out | Quarantined train | Eligible canonical | Duplicates | Unknown cost | Relations retained | Closure steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 13 | 10 | 3 | 4 | 3 | 2 | 1 | 7 | 18 |

- Train contamination rate: `4/10` (`4000` bps)
- Full-population contamination rate: `4/13` (`3077` bps)

## Adversarial controls & approximate-detector confusion matrix

- Exact byte copies across distinct admin families merged: `1`
- Alpha-renamed cross-split leaks quarantined: `2`
- Multi-hop unknown-cost bridges quarantined: `1`
- Late-arriving held-out leaks quarantined: `4`
- Dedup-order bypass blocked (order-invariant quarantine): `true`
- Directed lineage cycles retained without divergence: `1`
- Canonical metadata conflicts audited: `1` (cheaper duplicates rejected: `1`)
- Approximate detector controls (`5` pairs): true matches `1`, false matches / false merges `1`, missed matches / false splits `1`, true non-matches `1`, uncertain/unknown `1`

## Held-out isolation boundary audit

- Isolation mechanism: `trusted_in_process_field_discipline_not_os_sandbox` (explicitly distinguished from an OS/process sandbox)
- Selector view records: `3` (held-out records: `0`, held-out outcome fields: `0`)
- Selector view bit-identical under held-out label mutation: `true`
- Quarantine is eligibility-only (never deletes or rewrites source corpora): `true`

## Canonical representative metadata conflicts

| Cluster | Canonical | Duplicate | Conflicts | Canonical cost | Duplicate cost | Cheaper duplicate rejected |
| --- | --- | --- | --- | --- | --- | --- |
| comp:train-exact-a | train-exact-a | train-exact-b-cheaper | cost_units, label_source | 5 | 2 | true |

Scope note: Cryptographic SHA-256 hashes (`exact`), canonical normalized keys (`producer_declared`), and administrative metadata keys (`producer_declared`) are kept strictly distinct. Absence of reported collisions is NOT a proof of clean data. Quarantine is an eligibility decision only and never deletes or rewrites source corpora. Empty `COMPLETE` confirms artifact publication only.
