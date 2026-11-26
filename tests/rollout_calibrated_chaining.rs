use data_lab::cost_accounting::{CostMeasurement, CostStatus};
use data_lab::fixture::rollout_calibrated_chaining_v1;
use data_lab::rollout_calibrated_chaining::{
    evaluate_rollout_chaining, parse_rollout_chaining_json, rollout_chaining_input_json,
    ArmVerdict, ChainingArmKind, TaskDisposition,
};

#[test]
fn rollout_chaining_fixture_verifies_calibration_chaining_budgets_cohorts_and_controls() {
    let spec = rollout_calibrated_chaining_v1();
    let round_tripped = parse_rollout_chaining_json(&rollout_chaining_input_json(&spec)).unwrap();
    assert_eq!(spec, round_tripped);

    let report = evaluate_rollout_chaining(&spec).unwrap();
    assert_eq!(report.execution_mode, "default_off_contract_fixture");
    assert!(report.default_off_enforced);
    assert!(!report.live_rl_execution_enabled);
    assert!(report.author_claims_non_gating);
    assert!(report.split_isolation_verified);
    assert!(report.default_off_runtime_check_passed);

    // Exact pool conservation: 17 total = 2 held_out + 1 cross_split_quarantined + 1 unknown_cost + 1 duplicate + 12 eligible.
    let pc = &report.pool_conservation;
    assert_eq!(pc.total_tasks, 17);
    assert_eq!(pc.held_out, 2);
    assert_eq!(pc.cross_split_quarantined, 1);
    assert_eq!(pc.unknown_cost_excluded, 1);
    assert_eq!(pc.duplicate_excluded, 1);
    assert_eq!(pc.eligible_train, 12);
    assert_eq!(pc.too_easy_eligible, 6);
    assert_eq!(pc.in_target_band_eligible, 2);
    assert_eq!(pc.too_hard_eligible, 4);

    let leaked = report
        .task_eligibility
        .iter()
        .find(|t| t.task_id == "train-leaked-descendant")
        .unwrap();
    assert_eq!(leaked.disposition, TaskDisposition::CrossSplitQuarantined);
    let unknown = report
        .task_eligibility
        .iter()
        .find(|t| t.task_id == "train-unknown-cost")
        .unwrap();
    assert_eq!(unknown.disposition, TaskDisposition::UnknownCostExcluded);
    let dup = report
        .task_eligibility
        .iter()
        .find(|t| t.task_id == "train-duplicate-easy")
        .unwrap();
    assert_eq!(dup.disposition, TaskDisposition::DuplicateExcluded);
    assert_eq!(dup.duplicate_of.as_deref(), Some("train-easy-a1"));

    // Arm 0: static unfiltered pool (0 probe rollouts, 192 train rollouts, only 2/12 in band).
    let static_unfilt = &report.arms[0];
    assert_eq!(static_unfilt.kind, ChainingArmKind::StaticUnfilteredPool);
    assert_eq!(static_unfilt.actual_calibration_probe_rollouts, 0);
    assert_eq!(static_unfilt.actual_train_rollouts, 192);
    assert_eq!(static_unfilt.actual_total_rollouts, 192);
    assert_eq!(static_unfilt.in_band_train_rollouts, 32);
    assert_eq!(static_unfilt.wasted_out_of_band_train_rollouts, 160);
    assert_eq!(static_unfilt.effective_band_rollout_yield_bps, 1_666);
    assert_eq!(static_unfilt.verdict, ArmVerdict::Baseline);

    // Arm 1: static difficulty-filtered without chaining (120 probe + 32 train = 152 rollouts, only 2 unique tasks).
    let filtered_no_chain = &report.arms[1];
    assert_eq!(
        filtered_no_chain.kind,
        ChainingArmKind::StaticDifficultyFilteredNoChain
    );
    assert_eq!(filtered_no_chain.chains_formed, 0);
    assert_eq!(filtered_no_chain.actual_calibration_probe_rollouts, 120);
    assert_eq!(filtered_no_chain.actual_train_rollouts, 32);
    assert_eq!(filtered_no_chain.actual_total_rollouts, 152);
    assert_eq!(filtered_no_chain.effective_band_rollout_yield_bps, 2_105);
    assert_eq!(filtered_no_chain.verdict, ArmVerdict::Inconclusive);

    // Arm 2: uncalibrated random chaining negative control -> over-chaining collapse!
    let uncal_chain = &report.arms[2];
    assert_eq!(
        uncal_chain.kind,
        ChainingArmKind::UncalibratedRandomChaining
    );
    assert_eq!(uncal_chain.chains_formed, 3);
    assert_eq!(uncal_chain.chains_in_target_band, 0);
    assert_eq!(uncal_chain.over_chained_too_hard_count, 3);
    assert_eq!(uncal_chain.in_target_band_rate_bps, 0);
    assert_eq!(uncal_chain.verdict, ArmVerdict::CollapsedOverChained);

    // Arm 3: rollout-calibrated chaining -> 3 chains in band (6400, 7200, 6400 bps),
    // 144 calibration rollouts + 80 train rollouts = 224 <= 240 matched rollout budget,
    // 30 calibration + 36 train = 66 <= 80 matched label budget, retention preserved, Gain!
    let calibrated = &report.arms[3];
    assert_eq!(calibrated.kind, ChainingArmKind::RolloutCalibratedChaining);
    assert!(calibrated.chaining_active);
    assert_eq!(calibrated.atomic_tasks_probed, 12);
    assert_eq!(calibrated.composite_tasks_probed, 3);
    assert_eq!(calibrated.chains_formed, 3);
    assert_eq!(calibrated.chains_in_target_band, 3);
    assert_eq!(calibrated.over_chained_too_hard_count, 0);
    assert_eq!(calibrated.trained_atomic_in_band_count, 2);
    assert_eq!(calibrated.trained_composite_in_band_count, 3);
    assert_eq!(calibrated.trained_total_count, 5);
    assert_eq!(calibrated.in_target_band_rate_bps, 10_000);
    assert_eq!(calibrated.actual_calibration_probe_rollouts, 144);
    assert_eq!(calibrated.actual_train_rollouts, 80);
    assert_eq!(calibrated.actual_total_rollouts, 224);
    assert_eq!(calibrated.effective_band_rollout_yield_bps, 3_571);
    assert_eq!(calibrated.actual_calibration_label_units, 30);
    assert_eq!(calibrated.actual_train_label_units, 36);
    assert_eq!(calibrated.actual_total_label_units, 66);
    assert!(calibrated.retention_preserved);
    assert_eq!(calibrated.verdict, ArmVerdict::Gain);
    assert_eq!(
        calibrated.cohort_summaries[0].delta_vs_static_unfiltered_bps,
        Some(3_334)
    );
    assert_eq!(
        calibrated.cohort_summaries[0].delta_vs_filtered_no_chain_bps,
        Some(2_500)
    );
    assert_eq!(
        calibrated.cohort_summaries[2].delta_vs_static_unfiltered_bps,
        Some(0)
    );

    // Arm 4: hidden calibration-budget cheating negative control -> disqualified!
    let cheating = &report.arms[4];
    assert_eq!(
        cheating.kind,
        ChainingArmKind::HiddenCalibrationBudgetControl
    );
    assert!(cheating.hidden_calibration_detected);
    assert_eq!(
        cheating.verdict,
        ArmVerdict::DisqualifiedHiddenCalibrationBudget
    );
}

#[test]
fn rollout_chaining_enforces_default_off_and_rejects_unsafe_configs() {
    // Reject default_off_enforced == false.
    let mut not_default_off = rollout_calibrated_chaining_v1();
    not_default_off.default_off_enforced = false;
    assert!(evaluate_rollout_chaining(&not_default_off).is_err());

    // Reject live_rl_execution_enabled == true.
    let mut live_rl = rollout_calibrated_chaining_v1();
    live_rl.live_rl_execution_enabled = true;
    assert!(evaluate_rollout_chaining(&live_rl).is_err());

    // Reject author_claims_non_gating == false.
    let mut gating_claims = rollout_calibrated_chaining_v1();
    gating_claims.pins.author_claims_non_gating = false;
    assert!(evaluate_rollout_chaining(&gating_claims).is_err());

    // Reject SHA-256 tamper on task payload.
    let mut tampered = rollout_calibrated_chaining_v1();
    tampered.tasks[0].payload_summary = "tampered payload".into();
    assert!(evaluate_rollout_chaining(&tampered).is_err());

    // When RolloutCalibratedChaining has chaining_opt_in = false, it executes 0 probes & 0 chains!
    let mut opt_out = rollout_calibrated_chaining_v1();
    opt_out.arms[3].chaining_opt_in = false;
    let opt_out_report = evaluate_rollout_chaining(&opt_out).unwrap();
    let arm3 = &opt_out_report.arms[3];
    assert!(!arm3.chaining_active);
    assert!(!arm3.calibration_probing_active);
    assert_eq!(arm3.chains_formed, 0);
    assert_eq!(arm3.actual_calibration_probe_rollouts, 0);
    assert_eq!(arm3.verdict, ArmVerdict::DefaultOffInactive);
}

#[test]
fn rollout_chaining_negative_controls_budget_precedence_eval_gating_and_retention() {
    // 1. Definite rollout/cost overflow precedes inconclusive_incomplete_cost (unknown != 0).
    let mut overflow_unknown = rollout_calibrated_chaining_v1();
    // 144 calibration probe rollouts already exceed a 100-rollout budget, and known 6-dim cost floor
    // (262) also exceeds a 250-unit 6-dim ceiling even while training cost is Unknown!
    overflow_unknown.budgets.matched_total_rollout_budget = 100;
    overflow_unknown
        .budgets
        .matched_total_six_dim_cost_budget_units = 250;
    overflow_unknown.arms[3].costs.training = CostMeasurement {
        amount: None,
        status: CostStatus::Unknown,
        unit: "authored_units".into(),
        attribution: "unknown_training_cost".into(),
    };
    let over_report = evaluate_rollout_chaining(&overflow_unknown).unwrap();
    let arm3_over = &over_report.arms[3];
    assert!(!arm3_over.all_costs_complete);
    assert!(arm3_over.definite_budget_exceeded);
    assert_eq!(arm3_over.verdict, ArmVerdict::InconclusiveBudgetExceeded);

    // 2. Incomplete cost without definite overflow -> inconclusive_incomplete_cost.
    let mut incomplete_only = rollout_calibrated_chaining_v1();
    incomplete_only.arms[3].costs.training = CostMeasurement {
        amount: None,
        status: CostStatus::Unknown,
        unit: "authored_units".into(),
        attribution: "unknown_training_cost".into(),
    };
    let inc_report = evaluate_rollout_chaining(&incomplete_only).unwrap();
    assert!(!inc_report.arms[3].all_costs_complete);
    assert!(!inc_report.arms[3].definite_budget_exceeded);
    assert_eq!(
        inc_report.arms[3].verdict,
        ArmVerdict::InconclusiveIncompleteCost
    );

    // 3. Hidden probe reporting mismatch (reported < actual) -> DisqualifiedHiddenCalibrationBudget.
    let mut cheat_partial = rollout_calibrated_chaining_v1();
    cheat_partial.arms[3].reported_calibration_probe_rollouts = Some(20); // actual is 144
    let cheat_report = evaluate_rollout_chaining(&cheat_partial).unwrap();
    assert!(cheat_report.arms[3].hidden_calibration_detected);
    assert_eq!(
        cheat_report.arms[3].verdict,
        ArmVerdict::DisqualifiedHiddenCalibrationBudget
    );

    // 4. Evaluated-set SHA mismatch gates deltas to None and blocks Gain verdict.
    let mut eval_mismatch = rollout_calibrated_chaining_v1();
    eval_mismatch.arms[3].run_outcomes[0].evaluated_set_sha256 = "0".repeat(64);
    let eval_report = evaluate_rollout_chaining(&eval_mismatch).unwrap();
    assert!(!eval_report.arms[3].cohort_summaries[0].exact_same_eval_set);
    assert_eq!(
        eval_report.arms[3].cohort_summaries[0].delta_vs_static_unfiltered_bps,
        None
    );
    assert_eq!(eval_report.arms[3].verdict, ArmVerdict::Inconclusive);

    // 5. Retention regression causes Regression verdict.
    let mut ret_drop = rollout_calibrated_chaining_v1();
    // Drop atomic retention from 10/12 + 10/12 (8333 bps) to 6/12 + 6/12 (5000 bps).
    ret_drop.arms[3].run_outcomes[4].passed = 6;
    ret_drop.arms[3].run_outcomes[4].failed = 6;
    ret_drop.arms[3].run_outcomes[5].passed = 6;
    ret_drop.arms[3].run_outcomes[5].failed = 6;
    let ret_report = evaluate_rollout_chaining(&ret_drop).unwrap();
    assert!(!ret_report.arms[3].retention_preserved);
    assert_eq!(ret_report.arms[3].verdict, ArmVerdict::Regression);
}
