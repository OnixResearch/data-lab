# Data Lab repository-history survey comparison (`#7`)

Experiment `repo-history-survey-comparison-v1` (`execution_mode`: `authored_contract_fixture`), cohort `repo-survey-cohort-v1` @ `data-lab@0671821a+memory-lab@0b1a557a`. Frozen commits: 30 (10 `taxonomy_dev`, 20 `held_out_eval`, 3 missing-context, 2 prompt-injection traps). SHA-256 content hashes and transitive/chronological split isolation verified; default-path SSR disabled.

## Held-out evaluation (`held_out_eval`)

| Arm | Kind | Coverage (bps) | Subsys All/Sel (bps) | ChangeType All/Sel (bps) | Evid Support (bps) | UnsupLink/InvCaus/Inj/Forced | Abstain/FinalFail/RetryFail | Review Secs | Cost (micros) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deterministic-path-rule-baseline | deterministic_path_rule_baseline | 8500 | 8500/10000 | 6000/7058 | 10000 | 0/0/0/0 | 3/0/0 | 420 | 0 |
| pinned-evidence-citing-survey | pinned_evidence_citing_survey | 8500 | 8500/10000 | 8500/10000 | 10000 | 0/0/0/0 | 3/0/1 | 150 | 42000 |
| ungrounded-forced-choice-baseline | ungrounded_forced_choice_baseline | 10000 | 0/0 | 0/0 | 1000 | 18/8/2/3 | 0/0/3 | 780 | 46500 |

Deterministic baseline suffices on [changed_subsystem]; pinned evidence-citing survey adds measured utility on [observable_change_type, motivation_evidence_layer] with evidence_support=10000 bps, unsupported_claims=0 bps, abstention_coverage=1500 bps (review-only export; no auto-promotion to Mneme).

Boundary note: proposed labels carry provenance and uncertainty for human review only (`review_only_no_auto_promotion_to_mneme`). Built-in `authored_contract_fixture` runs deterministically offline with no live LLM execution or repository writes.
