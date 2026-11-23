# Data Lab retained & replayed experience comparison under corrections

Experiment `replay-under-corrections-v1` | Corpus `bank-support-and-rsi-replay-corpus-v1` | Memory owner `OnixResearch/memory-lab @ 0b1a557a` | Training owner `OnixResearch/rsi-lab @ a667d4e89f82a0af880b218bee5380abbc8aaf9e`
Memory policy `erratum-aware-lineage-v1` | Learner `specialist-4b-replay-contract-v1` | Checker `independent-policy-and-binary-checker-v1`
Stream: 19 rows, 2 correction events (2 delayed), 1 paired original/changed-policy records.
Matched budgets: storage `20`, labeling `18`, training `32` (all three matched: `true`; full-stream exact cost known: `false`).

## 1. Selection, budgets, and retracted-experience leakage (intermediate, non-outcome)

| Policy | Selected (retained/replayed) | Storage | Labeling | Training | Retracted leakage | Stale leakage (retracted+superseded) | Task-role coverage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| naive-fifo-replay | 4/19 (2/2) | 20/20 | 18/18 | 32/32 | 2/4 (50.00%) | 3/4 (75.00%) | 3/4 |
| uncorrected-priority-replay | 4/19 (2/2) | 20/20 | 18/18 | 32/32 | 1/4 (25.00%) | 1/4 (25.00%) | 3/4 |
| retraction-aware-balanced-replay | 4/19 (3/1) | 20/20 | 18/18 | 32/32 | 0/4 (0.00%) | 0/4 (0.00%) | 4/4 |

## 2. Complete row disposition accounting (mutually exclusive, sums to total rows)

| Policy | Total | Held out | Cross-split | Interrupted | Expired | Unknown cost | Retracted | Trans-retracted | Superseded | Unverified | Duplicate | Over budget | Retained | Replayed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| naive-fifo-replay | 19 | 3 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 2 | 6 | 2 | 2 |
| uncorrected-priority-replay | 19 | 3 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 2 | 6 | 2 | 2 |
| retraction-aware-balanced-replay | 19 | 3 | 1 | 1 | 1 | 1 | 1 | 2 | 1 | 1 | 1 | 2 | 3 | 1 |

## 3. Full-stream cost preservation (separate categories; unknown cost never coerced to 0)

| Policy | Selected known/exact | Excluded+retracted known/exact | All-stream known floor | All-stream exact total | Unknown-cost rows | All-stream compliance |
| --- | --- | --- | --- | --- | --- | --- |
| naive-fifo-replay | 88/88 | 319/null | 407 | null | 2 | exceeds_budget |
| uncorrected-priority-replay | 88/88 | 319/null | 407 | null | 2 | exceeds_budget |
| retraction-aware-balanced-replay | 88/88 | 319/null | 407 | null | 2 | exceeds_budget |

## 4. Memory-owner retrieval outcomes (separate from learner outcomes)

| Policy | Source status | Accuracy | Refresh | Preservation | Stale-verdict leaks | Abstain/unknown |
| --- | --- | --- | --- | --- | --- | --- |
| naive-fifo-replay | authored_fixture_illustrative | 14/24 (58.33%) | 1/6 (16.67%) | 12/12 (100.00%) | 5/6 (83.33%) | 1/6 (16.67%) |
| uncorrected-priority-replay | authored_fixture_illustrative | 16/24 (66.67%) | 3/6 (50.00%) | 12/12 (100.00%) | 3/6 (50.00%) | 1/6 (16.67%) |
| retraction-aware-balanced-replay | authored_fixture_illustrative | 24/24 (100.00%) | 6/6 (100.00%) | 12/12 (100.00%) | 0/6 (0.00%) | 6/6 (100.00%) |

## 5. Independently checked learner task outcomes (separate from memory retrieval)

| Policy | Overall pass | Forward tasks | Past retention | Changed-policy current | Stale-policy control | Stale-label errors | Unknown/unverified |
| --- | --- | --- | --- | --- | --- | --- | --- |
| naive-fifo-replay | 138/264 (52.27%) | 50/120 (41.67%) | 64/80 (80.00%) | 16/40 (40.00%) | 14/40 (35.00%) | 52/264 (19.70%) | 8/264 (3.03%) |
| uncorrected-priority-replay | 180/264 (68.18%) | 73/120 (60.83%) | 67/80 (83.75%) | 28/40 (70.00%) | 26/40 (65.00%) | 24/264 (9.09%) | 7/264 (2.65%) |
| retraction-aware-balanced-replay | 208/264 (78.79%) | 87/120 (72.50%) | 68/80 (85.00%) | 36/40 (90.00%) | 34/40 (85.00%) | 2/264 (0.76%) | 7/264 (2.65%) |

## 6. Scoped cohort comparison: retraction-aware-balanced-replay vs naive-fifo-replay

| Cohort | Kind | Split | Retraction-aware | Naive FIFO | Pass delta | Stale-error delta | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| forward-untouched-support-test | forward_new_task | test | 38/48 | 24/48 | +14 | -6 | gain |
| past-retained-routing-val | past_retained_capability | validation | 42/48 | 36/48 | +6 | -2 | gain |
| changed-policy-current-val | changed_policy_current | validation | 36/40 | 16/40 | +20 | -18 | gain |
| changed-policy-stale-control-lockbox | changed_policy_stale_control | lockbox | 34/40 | 14/40 | +20 | -17 | gain |
| changed-policy-shuffled-control-val | changed_policy_shuffled_control | validation | 19/24 | 10/24 | +9 | -4 | gain |
| changed-policy-unchanged-control-val | changed_policy_unchanged_control | validation | 26/32 | 28/32 | -2 | +0 | regression |
| rare-boundary-multi-issue-lockbox | rare_boundary_multi_issue | lockbox | 13/32 | 10/32 | +3 | -3 | inconclusive |

Verdict tallies (retraction-aware vs naive-fifo): 5 gains, 1 regressions, 1 inconclusive.
Verdict tallies (retraction-aware vs uncorrected-priority): 5 gains, 1 regressions, 1 inconclusive.

## Scope and limits

- Data Lab owns cohort/policy accounting, transitive split quarantine, correction-lineage audit, and matched-budget reporting. Memory semantics and evaluation stay in `OnixResearch/memory-lab @ 0b1a557a` / Mneme / Memory IR; episode conversion, mining, and replay training stay in `OnixResearch/rsi-lab @ a667d4e8`.
- No memory store, compiler, or replay trainer ran in Data Lab. Built-in retrieval and learner outcomes are explicitly tagged with their `source_status`.
- Empty `COMPLETE` confirms artifact publication only; repeated identical output bytes verify deterministic repeatability, not statistical replication or production acceptance.
