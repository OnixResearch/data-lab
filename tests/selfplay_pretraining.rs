use data_lab::cost_accounting::{CostMeasurement, CostStatus};
use data_lab::fixture::selfplay_pretraining_v1;
use data_lab::selfplay_pretraining::{
    evaluate_selfplay_pretraining, parse_selfplay_pretraining_json,
    selfplay_pretraining_input_json, selfplay_pretraining_results_json,
    selfplay_pretraining_summary_markdown, CollapseStatus, SelfPlayArmKind, SelfPlayVerdict,
};

#[test]
fn selfplay_fixture_accounts_for_wasted_rollouts_collapse_and_external_heldout() {
    let spec = selfplay_pretraining_v1();
    let json = selfplay_pretraining_input_json(&spec);
    let reparsed = parse_selfplay_pretraining_json(&json).expect("fixture JSON round-trip");
    assert_eq!(spec, reparsed);

    let report = evaluate_selfplay_pretraining(&spec).expect("valid fixture");
    assert!(report.upstream_claims_non_gating);
    assert!(report.split_isolation_verified);
    assert_eq!(report.held_out_cohort_count, 2);

    let utm = report
        .arms
        .iter()
        .find(|a| a.kind == SelfPlayArmKind::SelfPlayZeroDataUtm)
        .unwrap();
    assert_eq!(utm.wasted_rollout_count, 820);
    assert_eq!(utm.usable_yield_bps, 1_800);
    assert_eq!(utm.collapse_status, CollapseStatus::Healthy);
    assert_eq!(
        utm.cohort_verdicts[0].verdict,
        SelfPlayVerdict::Inconclusive
    );
    assert_eq!(utm.cohort_verdicts[1].verdict, SelfPlayVerdict::Regression);

    let collapsed = report
        .arms
        .iter()
        .find(|a| a.kind == SelfPlayArmKind::SelfPlayCollapsedDiagnostic)
        .unwrap();
    assert_eq!(collapsed.collapse_status, CollapseStatus::Collapsed);
    assert_eq!(collapsed.peak_internal_selfplay_win_rate_bps, 9_800);
    assert_eq!(collapsed.max_consecutive_collapse_rounds_observed, 2);
    assert_eq!(
        collapsed.cohort_verdicts[0].verdict,
        SelfPlayVerdict::Regression
    );

    let res = selfplay_pretraining_results_json(&report);
    assert!(res.contains("\"collapse_status\":\"collapsed\""));
    let md = selfplay_pretraining_summary_markdown(&report);
    assert!(md.contains("not_located_post_only_speculative_unverified"));
}

#[test]
fn selfplay_rejects_funnel_mismatch_heldout_leaks_and_blocks_collapsed_or_unknown_cost_gains() {
    let mut bad_gating = selfplay_pretraining_v1();
    bad_gating.upstream_claims_non_gating = false;
    assert!(evaluate_selfplay_pretraining(&bad_gating).is_err());

    let mut bad_funnel = selfplay_pretraining_v1();
    bad_funnel.arms[1].funnel.non_halting_or_timeout += 1;
    assert!(evaluate_selfplay_pretraining(&bad_funnel).is_err());

    let mut leak = selfplay_pretraining_v1();
    let held = leak.held_out_cohorts[0].held_out_content_sha256s[0].clone();
    leak.arms[1].generated_or_seed_sha256s.push(held);
    assert!(evaluate_selfplay_pretraining(&leak).is_err());

    // Even if a collapsed arm had high held-out passes, collapse blocks Gain!
    let mut collapsed_positive = selfplay_pretraining_v1();
    collapsed_positive.arms[3].held_out_outcomes[0].passed = 45;
    collapsed_positive.arms[3].held_out_outcomes[0].failed = 5;
    let rep = evaluate_selfplay_pretraining(&collapsed_positive).expect("valid collapsed positive");
    assert_eq!(
        rep.arms[3].cohort_verdicts[0].verdict,
        SelfPlayVerdict::InconclusiveCollapsed
    );

    // Unknown cost clears exact unit denominators, sets budget_within_ceiling = false,
    // formats >=... (unknown) in summary.md, and blocks Gain
    let mut unk = selfplay_pretraining_v1();
    unk.arms[2].costs.generation = CostMeasurement {
        amount: None,
        status: CostStatus::Unknown,
        unit: "experiment_units".into(),
        attribution: "missing_gen_cost".into(),
    };
    let unk_rep = evaluate_selfplay_pretraining(&unk).expect("valid unknown cost");
    assert!(!unk_rep.arms[2].pre_eval_complete);
    assert!(!unk_rep.arms[2].budget_within_ceiling);
    assert_eq!(unk_rep.arms[2].cost_per_usable_experience, None);
    assert_eq!(unk_rep.arms[2].cost_per_heldout_pass, None);
    assert_eq!(
        unk_rep.arms[2].cohort_verdicts[0].verdict,
        SelfPlayVerdict::InconclusiveIncompleteCost
    );
    let unk_md = selfplay_pretraining_summary_markdown(&unk_rep);
    assert!(unk_md.contains(">=910 (unknown)"));

    // Known-floor budget overflow takes precedence over incomplete cost!
    let mut floor_over = unk;
    floor_over.arms[2].costs.training.amount = Some(900); // floor 1290 > 1200
    let floor_rep = evaluate_selfplay_pretraining(&floor_over).expect("valid floor over");
    assert_eq!(
        floor_rep.arms[2].cohort_verdicts[0].verdict,
        SelfPlayVerdict::InconclusiveBudgetExceeded
    );

    // Held-out cohorts must be mutually disjoint (no shared hash/family across cohorts)
    let mut overlap = selfplay_pretraining_v1();
    let shared_hash = overlap.held_out_cohorts[0].held_out_content_sha256s[0].clone();
    overlap.held_out_cohorts[1]
        .held_out_content_sha256s
        .push(shared_hash);
    assert!(evaluate_selfplay_pretraining(&overlap).is_err());

    // Bps thresholds > 10_000 rejected
    let mut bad_bps = selfplay_pretraining_v1();
    bad_bps.budgets.min_gain_bps = 10_001;
    assert!(evaluate_selfplay_pretraining(&bad_bps).is_err());
}
