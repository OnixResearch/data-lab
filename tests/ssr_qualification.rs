use data_lab::fixture::ssr_qualification_v1;
use data_lab::ssr_qualification::{
    parse_ssr_qualification_json, qualify_ssr, ssr_qualification_input_json,
    SecondaryEmbedderStatus, UpstreamTestStatus,
};

#[test]
fn ssr_fixture_verifies_pins_anomalies_pmf_averaging_monotonicity_and_adversarial_controls() {
    let spec = ssr_qualification_v1();
    let round_tripped = parse_ssr_qualification_json(&ssr_qualification_input_json(&spec)).unwrap();
    assert_eq!(spec, round_tripped);

    let report = qualify_ssr(&spec).unwrap();
    assert_eq!(report.execution_mode, "default_off_contract_fixture");
    assert!(!report.execution_enabled);
    assert!(report.ssr_is_non_gating_only);
    assert!(report.separate_from_independent_task_checkers);
    assert!(!report.commercial_api_called);
    assert_eq!(report.paper_arxiv_id, "arXiv:2510.08338v3");
    assert_eq!(
        report.package_pin,
        "pymc-labs/semantic-similarity-rating@86dcd2597c7824e4fd6546b884c5500c43a4b022(v1.1.0)"
    );
    assert!(report.license_conflict_recorded);
    assert!(report.version_mismatch_recorded);
    assert_eq!(
        report.embedding_mode_test_status,
        UpstreamTestStatus::Passed
    );
    assert_eq!(
        report.text_mode_test_status,
        UpstreamTestStatus::SkippedModelNotLocal
    );
    assert_eq!(report.reference_set_count, 2);

    // Every single response PMF (and per-set PMFs) sums to EXACTLY 10000 bps.
    assert!(report.all_pmfs_valid_10000_bps);
    for r in &report.responses {
        assert_eq!(r.per_set_pmf_bps.len(), 2);
        assert_eq!(r.pmf_sum_bps, 10_000);
        assert_eq!(r.averaged_pmf_bps.iter().sum::<u64>(), 10_000);
        assert!(r.in_calibration_band);
    }

    assert!(report.monotonicity_pos_gt_neutral_gt_neg);
    assert!(report.all_calibration_bands_passed);
    assert!(report.all_paraphrase_invariance_passed);
    assert!(report.all_prompt_sensitivity_passed);
    assert!(report.negation_polarity_flip_passed);
    assert!(report.degenerate_uniform_passed);

    // Secondary embedder recorded cleanly as unsupported when not local.
    assert_eq!(
        report.secondary_embedder.status,
        SecondaryEmbedderStatus::UnsupportedNoSecondLocalEmbedder
    );
    assert_eq!(report.verdict, "non_gating_qualification_passed");
}

#[test]
fn ssr_definite_overflow_precedes_incomplete_cost_and_secondary_embedder_gates_paired_set() {
    // Definite budget overflow takes precedence over incomplete cost!
    let mut over = ssr_qualification_v1();
    over.budgets.eval_budget_units = 20;
    over.budgets.embedding_cost_units = None;
    over.budgets.evaluation_cost_units = Some(25);
    let over_report = qualify_ssr(&over).unwrap();
    assert!(!over_report.costs_complete);
    assert!(over_report.definite_budget_exceeded);
    assert_eq!(over_report.verdict, "inconclusive_budget_exceeded");

    // Incomplete cost without definite overflow -> inconclusive_incomplete_cost.
    let mut unknown = ssr_qualification_v1();
    unknown.budgets.embedding_cost_units = None;
    let unknown_report = qualify_ssr(&unknown).unwrap();
    assert!(!unknown_report.costs_complete);
    assert!(!unknown_report.definite_budget_exceeded);
    assert_eq!(unknown_report.verdict, "inconclusive_incomplete_cost");

    // Partial secondary local embedder gates delta_pos_neg_gap_milli to None!
    let mut partial_sec = ssr_qualification_v1();
    partial_sec.secondary_local_embedder.status = SecondaryEmbedderStatus::EvaluatedLocal;
    partial_sec.secondary_local_embedder.embedder_id = "local-bge-small-v1".into();
    partial_sec
        .secondary_local_embedder
        .embeddings_by_response
        .insert(
            "resp-pos-base".into(),
            vec![0, 0, 400, 2_200, 9_700, 500, 0],
        );
    partial_sec
        .secondary_local_embedder
        .embeddings_by_response
        .insert(
            "resp-neg-base".into(),
            vec![9_700, 2_200, 400, 0, 0, 500, 0],
        );
    let partial_report = qualify_ssr(&partial_sec).unwrap();
    assert!(!partial_report.secondary_embedder.exact_same_eval_set);
    assert_eq!(
        partial_report
            .secondary_embedder
            .positive_above_negative_preserved,
        Some(true)
    );
    assert_eq!(
        partial_report.secondary_embedder.delta_pos_neg_gap_milli,
        None
    );

    // Full secondary local embedder over exact same response set enables paired gap delta!
    let mut full_sec = ssr_qualification_v1();
    full_sec.secondary_local_embedder.status = SecondaryEmbedderStatus::EvaluatedLocal;
    full_sec.secondary_local_embedder.embedder_id = "local-bge-small-v1".into();
    for r in &full_sec.responses {
        full_sec
            .secondary_local_embedder
            .embeddings_by_response
            .insert(r.response_id.clone(), r.embedding.clone());
    }
    let full_report = qualify_ssr(&full_sec).unwrap();
    assert!(full_report.secondary_embedder.exact_same_eval_set);
    assert_eq!(
        full_report.secondary_embedder.mean_tv_vs_primary_bps,
        Some(0)
    );
    assert_eq!(
        full_report.secondary_embedder.delta_pos_neg_gap_milli,
        Some(0)
    );
}

#[test]
fn ssr_rejects_gating_usage_commercial_api_90pct_paraphrase_and_detects_control_failures() {
    let mut gating = ssr_qualification_v1();
    gating.ssr_is_non_gating_only = false;
    assert!(qualify_ssr(&gating).is_err());

    let mut replace_checker = ssr_qualification_v1();
    replace_checker.separate_from_independent_task_checkers = false;
    assert!(qualify_ssr(&replace_checker).is_err());

    let mut merged_13 = ssr_qualification_v1();
    merged_13.separate_from_folder_filing_issue_13 = false;
    assert!(qualify_ssr(&merged_13).is_err());

    let mut commercial = ssr_qualification_v1();
    commercial.commercial_embedding_api_forbidden = false;
    assert!(qualify_ssr(&commercial).is_err());

    let mut panel57 = ssr_qualification_v1();
    panel57.reproduces_57_survey_panel = true;
    assert!(qualify_ssr(&panel57).is_err());

    let mut acc90 = ssr_qualification_v1();
    acc90.author_claims_restated_as_90pct_accuracy = true;
    assert!(qualify_ssr(&acc90).is_err());

    let mut missing_conflict = ssr_qualification_v1();
    missing_conflict.pins.license_conflict_recorded = false;
    assert!(qualify_ssr(&missing_conflict).is_err());

    // Adversarial failure detection: if negated-positive embedding points positive, control fails!
    let mut broken_neg = ssr_qualification_v1();
    broken_neg.responses[5].embedding = vec![0, 0, 400, 2_000, 9_500, 500, 0];
    let broken_report = qualify_ssr(&broken_neg).unwrap();
    assert!(!broken_report.negation_polarity_flip_passed);
    assert_eq!(broken_report.verdict, "non_gating_control_failure");
}
