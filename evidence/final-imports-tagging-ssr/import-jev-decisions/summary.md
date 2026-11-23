# Data Lab Jev 720k decision dataset import report (`#9`)

Cohort `jev-720k-bounded-contract-v1` | Execution mode `bounded_contract_fixture` | Execution enabled: `false` | Live network download executed: `false`

- Source bookmark: `https://x.com/MaziyarPanahi/status/2118418069920088298`
- Dataset URL located: `false` | License status: `unverified_missing_source_link`
- Author-claimed total rows (non-gating, unverified): `720000`
- Computed sample manifest SHA-256: `6017b3c987ef7abf157672161c049b8474fa7650dafdd4b5fe3b9c3313dbca34`
- External import readiness: `blocked_source_url_not_located`
- Independent label quality verdict: `inconclusive_incomplete_cost`

## Complete row conservation

| Total | Held out | Cross-split lineage | Unknown cost | Duplicate | Label disagreed | Ambiguous abstain | Unaudited | Admitted verified |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12 | 2 | 1 | 1 | 1 | 1 | 1 | 1 | 4 |

## Independent label audit and `#3` cost accounting

- Checked clean canonical train rows: `6`
- Clean train independent agreement (bps): `6666`
- Clean train independent disagreement (bps): `1666`
- Known label cost floor: `104` units (all rows complete: `false`)
- Known acquisition cost floor: `55` units (all rows complete: `true`)
- Any unknown cost in clean train: `true` | Definite budget exceeded: `false`

Unpinned network downloads are forbidden. Transitive closure joins `decision_id`, `session_id`, `parent_decision_id`, and verified SHA-256 content digests before admission so no held-out decision/session leaks into training. Unknown costs are never coerced to zero, definite budget overflow takes precedence over incomplete cost, and the empty `COMPLETE` marker denotes artifact publication only.
