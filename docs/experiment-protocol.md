# Experiment protocol

## Authored fixture: `curation-budget-v1`

The input contains 14 records. Eight are safe unique training records with known cost: six algebra, one code and one planning. Each costs two authored labeling units. The common budget is six. The remaining six rows are two held-out records, two training records linked to held-out data, one duplicate and one safe training row with unknown cost.

No text payload, learned embedding, real label, held-out answer, learner prediction or test outcome is present. `family` and `content_key` are supplied administrative equivalence metadata. The fixture tests declared relations; it does not discover similarity or verify that an external producer told the truth.

## Eligibility and reason precedence

1. Validate the full bounded input and unique record IDs.
2. Compute the transitive closure of equality of either family or content key across **all** records, including later records and those with unknown cost.
3. A validation/test record receives `held-out`. A training record in a component containing any validation/test record receives `cross-split-lineage`.
4. A remaining training record with absent cost receives `unknown-cost`. An explicit zero is a known free labeling estimate.
5. For each remaining content key, keep its first eligible known-cost training record in authored order. Later records receive `duplicate` and point to the canonical record ID.
6. Run each policy on that same canonical set. Selected rows receive `selected`; every remaining eligible row receives `budget-excluded`.

These primary reasons are mutually exclusive and sum to the whole input population. They are not independent diagnostic counters: a held-out row with unknown cost still has primary reason `held-out`, and its absent cost remains visible in the raw row. A component ID is the earliest authored record ID in that connected component, not a content digest.

## Policies and budget

| Policy | Next record |
| --- | --- |
| `input-order` | Earliest affordable eligible record still unselected |
| `domain-balanced` | Affordable eligible record from the domain with the fewest selected records; ties use authored record order |

Both arms can skip unaffordable records and consider later affordable records. Canonicalization is independent of affordability, so a later cheaper copy cannot replace a canonical record. Selected costs debit one aggregate budget; no row is selected twice. Explicit free records still terminate because there are finitely many records and each selection removes one candidate.

The arms share workload order, administrative identities, exclusions, cost values and the maximum budget. Their actual spent budget or selected counts can differ on other fixtures. The seed's equal costs make both select three records and spend six units. A general matched-budget learner experiment must also control the realized acquisition/training/evaluation costs and report any unmatched remainder.

## Metrics

| Field | Population and meaning |
| --- | --- |
| Total and disposition counts | Every input record exactly once |
| Eligible records | Canonical, safe, known-cost training rows before budget selection |
| Selected / eligible | Selected records divided by eligible rows; expose both counts even when zero |
| Selected / total | Selected records divided by the full input population |
| Selected / eligible domains | Number of selected domains divided by domains with at least one eligible record |
| Charged and remaining units | Sum of selected authored labeling costs and unspent common budget |
| Domain summaries | Eligible/selected rows and selected labeling units within each eligible domain |
| Row metadata | Original input, primary disposition, component ID, optional canonical duplicate ID and optional one-based selection order |

Unknown-cost exclusion counts only safe training rows failing that specific gate, not every absent cost field. Excluded rows incur zero **selection-budget debit** in this model; this does not assert their generation, storage or review was free. No acquisition, generation, filtering, compute or opportunity cost is measured.

## Bounds and artifacts

The core allows 1–256 records, nonempty identity/domain/family/content strings up to 128 UTF-8 bytes, and costs/budget from zero through 1,000,000 units. All closure and selection loops are bounded by the finite record set. Input validation precedes selection and publication.

`inputs.json` preserves the complete authored scenario. `results.json` preserves every row for both policies. `summary.md` projects the counts without inventing learner scores. Source revision is explicitly `null`/`not_recorded`; suite/package labels are not content hashes. Root validation may retain a separate manifest binding the exact source and artifacts.

The CLI requires a new output directory and an existing parent. It writes three content files, then creates an empty `COMPLETE` marker. A failed publication can leave an incomplete directory without that marker; existing runs are not overwritten. This is a bounded publication convention, not a power-loss durability or external transaction guarantee.

## Interpretation

The expected authored observation is coverage 1/3 versus 3/3 at three selected rows and six units. This does not prove better semantics, labeling quality, learning, generalization or transfer. The selected three-domain arm necessarily spends fewer examples on algebra. Repeated identical artifacts establish implementation repeatability, without statistical replication.

A real comparison requires frozen source-bound cohorts, an admitted independent checker, multiple learner/domain cohorts, complete known/unknown costs, untouched evaluation families and repeated paired runs. Retain regressions and inconclusive outcomes alongside gains. RSI Lab's production training and acceptance authorities remain unchanged.
