# Data Lab target-provenance cohort comparison

Experiment `beyond-rules-r1-target-cohorts-v1` targeting `OnixResearch/rsi-lab @ 8948b339cef809ab329aa8d6fe97968ffa9f9678` (campaign `beyond-rules-20261122`). Shared aggregate budget ceiling: 250 units (authored_experiment_units_not_currency_or_wall_time).

## 1. Target provenance and matched 6-category cost accounting

| Arm | Provenance | Oracle calls (rules/plan/teacher) | Selected exact / budget | All-work known floor | All-work exact total | Unknown-cost attempts | All-work budget status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `oracle-distilled-counterfactual` | `oracle_distilled` | 192/192/0 | 120/250 | 175 | unknown (null) | 1 | `unverifiable_unknown_cost` |
| `outcome-only-pure-binary-mc8` | `outcome_only_binary` | 0/0/0 | 120/250 | 221 | unknown (null) | 1 | `unverifiable_unknown_cost` |

### Six-category cost breakdown (all retained work, known floors)

| Arm | Acquisition | Generation | Labeling | Filtering | Training | Evaluation | Unknown categories |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `oracle-distilled-counterfactual` | 22 | 44 | 28 | 21 | 40 | 20 | labeling |
| `outcome-only-pure-binary-mc8` | 22 | 66 | 64 | 21 | 32 | 16 | evaluation |

## 2. Intermediate curation metrics (non-outcome)

These metrics measure attempt selection, rejection, quarantine, and coverage only. They do NOT measure learner improvement.

| Arm | Selected / total | Eligible / total | Selected / eligible | Dedup rate | Family coverage | Rejected target | Unsuccessful rollout | Quarantined | Unknown cost | Budget excluded |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `oracle-distilled-counterfactual` | 5/11 (45.45%) | 6/11 (54.55%) | 5/6 (83.33%) | 1/7 (14.29%) | 2/2 (100.00%) | 1 | 1 | 1 | 1 | 1 |
| `outcome-only-pure-binary-mc8` | 4/11 (36.36%) | 5/11 (45.45%) | 4/5 (80.00%) | 1/6 (16.67%) | 2/2 (100.00%) | 2 | 1 | 1 | 1 | 1 |

## 3. Independently checked held-out task outcomes (distinct cohorts)

| Cohort | Family | Split | Evaluated | `oracle_distilled` | `outcome_only_binary` | Delta (binary - oracle) | Solo regressions (oracle / binary) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `nontrivial-remote-needed-val` | `nontrivial_local_vs_remote` | `val` | 96 | 18/96 | 64/96 | +46 (+47.92pp) | 0 / 0 |
| `nontrivial-local-needed-val` | `nontrivial_local_vs_remote` | `val` | 96 | 90/96 | 84/96 | -6 (-6.25pp) | 0 / 0 |
| `harbor-shape-retention-val` | `harbor_shape` | `val` | 48 | 38/48 | 37/48 | -1 (-2.09pp) | 0 / 0 |

Aggregate held-out across 3 distinct cohorts (240 evaluated episodes): `oracle_distilled`=146/240 (60.83%, failed=93, errored=1, solo_regressions=0) vs `outcome_only_binary`=185/240 (77.08%, failed=55, errored=0, solo_regressions=0); delta=+39 (+16.25pp).

Outcome provenance status: `authored_fixture_illustrative`. Unknown costs remain explicitly `null` and never coerce to zero; unselected, rejected, unsuccessful, quarantined, duplicate, and unknown-cost attempts remain preserved in `results.json`. RSI Lab retains training, curriculum, verifier rollouts, and promotion authority. The empty `COMPLETE` marker means only that the artifact set was published.

