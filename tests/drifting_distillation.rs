use data_lab::drifting_distillation::{
    drifting_distillation_input_json, drifting_distillation_results_json,
    drifting_distillation_summary_markdown, evaluate_drifting_distillation,
    parse_drifting_distillation_json, DistillationArmKind, DistillationVerdict,
};
use data_lab::fixture::drifting_distillation_v1;

#[test]
fn drifting_distillation_fixture_separates_intermediate_metrics_failures_and_multi_cohort_outcomes()
{
    let spec = drifting_distillation_v1();
    let json = drifting_distillation_input_json(&spec);
    let reparsed = parse_drifting_distillation_json(&json).expect("fixture JSON round-trip");
    assert_eq!(spec, reparsed);

    let report = evaluate_drifting_distillation(&spec).expect("valid fixture");
    assert!(report.upstream_claims_non_gating);
    assert!(report.split_isolation_verified);
    assert_eq!(report.eligible_train_records, 10);
    assert_eq!(report.quarantined_train_records, 2);
    assert_eq!(report.held_out_records, 2);

    let distilled = report
        .arms
        .iter()
        .find(|a| a.kind == DistillationArmKind::DistillationDriftingSynthetic)
        .unwrap();
    assert!(distilled.compute_within_ceiling);
    assert!(distilled.storage_within_ceiling);
    assert_eq!(distilled.compression_ratio_x100, 500);
    // Gains on matched-architecture cohort, regresses on cross-architecture shift cohort!
    assert_eq!(
        distilled.cohort_verdicts[0].verdict,
        DistillationVerdict::Gain
    );
    assert_eq!(
        distilled.cohort_verdicts[1].verdict,
        DistillationVerdict::Regression
    );

    // Incomplete-cost arm cannot win despite higher raw pass count (unknown != 0)
    // AND cannot assert compute_within_ceiling = true!
    let incomplete = report
        .arms
        .iter()
        .find(|a| a.kind == DistillationArmKind::DistillationDiagnosticIncompleteCost)
        .unwrap();
    assert!(!incomplete.all_costs_complete);
    assert!(!incomplete.compute_within_ceiling);
    assert_eq!(incomplete.exact_compute_units, None);
    assert_eq!(
        incomplete.cohort_verdicts[0].verdict,
        DistillationVerdict::InconclusiveIncompleteCost
    );

    let res = drifting_distillation_results_json(&report);
    assert!(res.contains("\"inconclusive_incomplete_cost\""));
    let md = drifting_distillation_summary_markdown(&report);
    assert!(md.contains("authored_contract_fixture"));
}

#[test]
fn drifting_distillation_known_floor_overflow_overrides_unknown_cost_and_bounds_are_checked() {
    // When an arm has an Unknown cost AND its known floor already exceeds ceiling,
    // definite budget overflow MUST take precedence over inconclusive_incomplete_cost!
    let mut floor_over = drifting_distillation_v1();
    floor_over.arms[3].costs.learner_training.amount = Some(950); // known floor = 1080 > 1000
    let rep = evaluate_drifting_distillation(&floor_over).expect("valid floor-over report");
    assert!(!rep.arms[3].compute_within_ceiling);
    assert_eq!(
        rep.arms[3].cohort_verdicts[0].verdict,
        DistillationVerdict::InconclusiveBudgetExceeded
    );

    // Unknown eval cost cannot claim evaluation_within_ceiling = true
    let mut unk_eval = drifting_distillation_v1();
    unk_eval.arms[2].costs.evaluation.amount = None;
    unk_eval.arms[2].costs.evaluation.status = data_lab::cost_accounting::CostStatus::Unknown;
    let rep_eval = evaluate_drifting_distillation(&unk_eval).expect("valid unknown eval");
    assert!(!rep_eval.arms[2].evaluation_within_ceiling);

    // Out-of-range bps & zero eval budget rejected
    let mut bad_drift = drifting_distillation_v1();
    bad_drift.arms[2].intermediate.drift_gap_bps = 10_001;
    assert!(evaluate_drifting_distillation(&bad_drift).is_err());

    let mut bad_eval_budget = drifting_distillation_v1();
    bad_eval_budget.budgets.evaluation_budget_units = 0;
    assert!(evaluate_drifting_distillation(&bad_eval_budget).is_err());
}

#[test]
fn drifting_distillation_rejects_heldout_leak_gating_claims_and_flags_budget_overflow() {
    let mut bad_gating = drifting_distillation_v1();
    bad_gating.upstream_claims_non_gating = false;
    assert!(evaluate_drifting_distillation(&bad_gating).is_err());

    // Held-out content hash leaked into drifting target reference set
    let mut hash_leak = drifting_distillation_v1();
    let heldout_hash = hash_leak.source_records[12].content_sha256.clone();
    hash_leak.arms[2]
        .reference_content_sha256s
        .push(heldout_hash);
    assert!(evaluate_drifting_distillation(&hash_leak).is_err());

    // Quarantined family leaked into drifting reference set
    let mut fam_leak = drifting_distillation_v1();
    fam_leak.arms[2]
        .reference_families
        .push("fam-heldout-val".into());
    assert!(evaluate_drifting_distillation(&fam_leak).is_err());

    // Budget overflow blocks Gain verdict
    let mut over_budget = drifting_distillation_v1();
    over_budget.arms[2].costs.synthesis_distillation.amount = Some(900);
    let report = evaluate_drifting_distillation(&over_budget).expect("valid over-budget report");
    assert!(!report.arms[2].compute_within_ceiling);
    assert_eq!(
        report.arms[2].cohort_verdicts[0].verdict,
        DistillationVerdict::InconclusiveBudgetExceeded
    );
}
