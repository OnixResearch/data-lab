# Data Lab bounded RSI experience cohort import receipt

Cohort `rsi-lab-a667d4e8-bounded-import-v1` from `OnixResearch/rsi-lab` @ `a667d4e89f82a0af880b218bee5380abbc8aaf9e` (schema `rwkv-clm-recursive-curriculum/1`; execution mode `fixture_import`; strict admission `true`).
Manifest `rsi-lab-rc-gen1-manifest-v1` (`gen1_episodes_bounded.jsonl`) SHA-256 verified: corpus `2ad942728c58967fcdbb5a2975250836ccaa6e1e1e3580bfcc85f5bd667c9f37` | manifest `f03530204596da8d3325cad1358f711a1f30ef372581e2918336a30bd47604c4`.

## Complete row conservation & admission dispositions

| Total | Admitted | Held-out split | Inherited/exposed | Crossed episode | Renamed-parent leak | Owner rejected | Unsupported field | Duplicate | Unknown cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 6 | 2 | 0 | 0 | 0 | 3 | 0 | 0 | 0 |

## Owner vs adapter equivalence

- Owner declared admitted/rejected: `6/5` (row-level `owner_admitted=true`: `6`)
- Adapter admitted/non-admitted: `6/5`
- Exact owner-adapter match: `true`
- Cohort clean (no crossed episodes, renamed-parent leaks, or exposed holdout): `true`
- Rows preserving unsupported fields (explicit, never defaulted): `1`
- Rows with unknown cost component (`null != 0`): `1`
- Max observed lineage depth: `2` (bound `16`)

## Local curation comparison over exact imported cohort

Common labeling-unit budget: `6` over `8` imported candidate/held-out records.

| Policy | Selected/eligible | Domain coverage | Charged/budget | Budget excluded |
| --- | --- | --- | --- | --- |
| input-order | 3/6 | 1/3 | 6/6 | 3 |
| domain-balanced | 3/6 | 3/3 | 6/6 | 3 |

Scope note: Source inspection (`source_inspection`) is kept separate from cohort import execution (`fixture_import` / `external_manifest_import`). Original split, lineage, cost, and unsupported fields are never rewritten. Import success and local domain-coverage differences do NOT claim learner improvement or production promotion. Empty `COMPLETE` confirms artifact publication only.
