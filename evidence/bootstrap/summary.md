# Data Lab authored curation report

Scenario `curation-budget-v1`; common labeling-unit budget 6. Costs and identities are authored development inputs.

| Policy | Selected/eligible | Selected/all rows | Domain coverage | Charged/budget units | Budget excluded |
| --- | --- | --- | --- | --- | --- |
| input-order | 3/8 | 3/14 | 1/3 | 6/6 | 5 |
| domain-balanced | 3/8 | 3/14 | 3/3 | 6/6 | 5 |

## Complete exclusion accounting

| Policy | Held out | Cross-split lineage | Duplicate | Unknown cost |
| --- | --- | --- | --- | --- |
| input-order | 2 | 2 | 1 | 1 |
| domain-balanced | 2 | 2 | 1 | 1 |

Primary reasons are mutually exclusive, in order: held-out split, transitive cross-split lineage, unknown cost, duplicate, then selection/budget. Optional cost fields remain present for every row, so the unknown-cost reason is not a count of every unknown field. Duplicate representatives are the first eligible known-cost training record in authored order; an unknown-cost copy cannot block a later known-cost copy.

Domain coverage uses domains with eligible canonical training records as its denominator. The balanced arm prefers an affordable record in the least-selected domain, with authored order for ties. It does not optimize semantic diversity or guarantee learning gains. Both arms may skip unaffordable records. Explicit zero cost is allowed; absent cost is unknown and excluded. Only selected labeling units debit the budget; acquisition, generation, checking, compute, and opportunity costs are not measured.

Family/content equivalence is supplied administrative metadata. Its transitive closure is used only to exclude contaminated components. No held-out labels or outcomes are supplied or scored. The selector is trusted code in one process; this is not an access-control boundary or a proof of semantic deduplication.

No learner, model, external corpus, owner integration, or physical cost instrument executed. Coverage differences do not demonstrate transferable improvement. Raw rows retain every input record and its primary disposition. Suite/package labels are not content hashes, and source revision is explicitly unrecorded. The empty `COMPLETE` marker means the artifact set was published, not that a training or evaluation run succeeded.
