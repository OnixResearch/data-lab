use data_lab::fixture::tagging_passes_comparison_v1;
use data_lab::tagging_passes::{
    compare_tagging_passes, parse_tagging_passes_json, tagging_passes_input_json, ItemFilingStatus,
    TaggingModelBackend,
};

#[test]
fn tagging_passes_fixture_verifies_filing_metrics_amortized_costs_unknown_cost_and_unavailable() {
    let spec = tagging_passes_comparison_v1();
    let round_tripped = parse_tagging_passes_json(&tagging_passes_input_json(&spec)).unwrap();
    assert_eq!(spec, round_tripped);

    let report = compare_tagging_passes(&spec).unwrap();
    assert!(!report.live_paid_api_executed);
    assert!(!report.external_archive_scraped);
    assert!(report.gold_isolation_verified);
    assert_eq!(report.folder_count, 5);
    assert_eq!(report.item_count, 12);

    let arm_a = &report.arms[0];
    let arm_b = &report.arms[1];
    let arm_unknown = &report.arms[2];
    let arm_unavail = &report.arms[3];

    // Arm A: 7 exact matches / 12 items = 5833 bps, 4 over-filings, 1 under-filing.
    assert_eq!(arm_a.verdict, "baseline_reference");
    assert_eq!(arm_a.exact_match_items, 7);
    assert_eq!(arm_a.exact_agreement_bps, Some(5_833));
    assert_eq!(arm_a.over_filing_fp, 4);
    assert_eq!(arm_a.under_filing_fn, 1);

    // Arm B: 12 exact matches / 12 items = 10000 bps (11 filed + 1 clean abstention on item-12).
    assert_eq!(arm_b.verdict, "filing_agreement_gain");
    assert_eq!(arm_b.filed_items, 11);
    assert_eq!(arm_b.abstained_items, 1);
    assert_eq!(arm_b.exact_match_items, 12);
    assert_eq!(arm_b.exact_agreement_bps, Some(10_000));
    assert_eq!(arm_b.over_filing_fp, 0);
    assert_eq!(arm_b.under_filing_fn, 0);
    assert_eq!(arm_b.disagreement_vs_first_pass_items, 5);
    assert!(arm_b.unqualified_comparison_allowed);
    assert_eq!(arm_b.delta_exact_agreement_bps, Some(4_167));
    // Rule authoring cost 55 amortized across 11 filed items = 5000 x1000.
    assert_eq!(arm_b.exact_labeling_cost_units, Some(175));
    assert_eq!(arm_b.amortized_rule_authoring_x1000, Some(5_000));

    // Separate downstream held-out cohorts show gain on in-domain but inconclusive on cross-topic shift!
    assert_eq!(
        arm_b.downstream_cohorts[0].cohort_verdict,
        "downstream_gain"
    );
    assert_eq!(
        arm_b.downstream_cohorts[1].cohort_verdict,
        "downstream_inconclusive"
    );

    // Missing/stub rule-authoring cost is NOT zero -> inconclusive_incomplete_cost!
    assert!(!arm_unknown.costs_complete);
    assert_eq!(arm_unknown.exact_labeling_cost_units, None);
    assert_eq!(arm_unknown.amortized_rule_authoring_x1000, None);
    assert_eq!(arm_unknown.verdict, "inconclusive_incomplete_cost");

    // Unavailable local model stops cleanly as unsupported_model_unavailable.
    assert_eq!(arm_unavail.model_backend, TaggingModelBackend::Unavailable);
    assert_eq!(arm_unavail.unsupported_or_failed_items, 12);
    assert_eq!(arm_unavail.exact_agreement_bps, None);
    assert_eq!(arm_unavail.delta_exact_agreement_bps, None);
    assert!(!arm_unavail.unqualified_comparison_allowed);
    assert_eq!(arm_unavail.verdict, "unsupported_model_unavailable");
}

#[test]
fn tagging_passes_enforces_definite_overflow_precedence_and_exact_evaluated_set_gating() {
    // Definite budget overflow takes precedence BEFORE inconclusive_incomplete_cost!
    let mut over = tagging_passes_comparison_v1();
    over.budgets.matched_labeling_budget_units = 100; // arm_unknown has known filing cost 120 > 100 AND rule_authoring=None!
    let over_report = compare_tagging_passes(&over).unwrap();
    assert!(!over_report.arms[2].costs_complete);
    assert!(over_report.arms[2].definite_budget_exceeded);
    assert_eq!(over_report.arms[2].verdict, "inconclusive_budget_exceeded");

    // Exact evaluated-set gating: if Arm B fails on 1 item, headline delta must be None!
    let mut partial = tagging_passes_comparison_v1();
    partial.arms[1].predictions[0].status = ItemFilingStatus::UnsupportedOrFailed;
    partial.arms[1].predictions[0].predicted_folders.clear();
    let partial_report = compare_tagging_passes(&partial).unwrap();
    let b = &partial_report.arms[1];
    assert_eq!(b.paired_common_evaluated_items, 11);
    assert!(b.paired_common_delta_exact_bps.is_some());
    assert!(!b.unqualified_comparison_allowed);
    assert_eq!(b.delta_exact_agreement_bps, None);
    assert_eq!(b.verdict, "inconclusive_mismatched_evaluated_set");
}

#[test]
fn tagging_passes_rejects_gold_leaks_scraping_paid_apis_and_tampered_items() {
    let mut gold_leak = tagging_passes_comparison_v1();
    gold_leak.arms[1].rule_author_saw_gold_labels = true;
    assert!(compare_tagging_passes(&gold_leak).is_err());

    let mut item_leak = tagging_passes_comparison_v1();
    item_leak.arms[1].rule_author_saw_filed_items = true;
    assert!(compare_tagging_passes(&item_leak).is_err());

    let mut scrape = tagging_passes_comparison_v1();
    scrape.external_scrape_forbidden = false;
    assert!(compare_tagging_passes(&scrape).is_err());

    let mut paid = tagging_passes_comparison_v1();
    paid.paid_provider_api_forbidden = false;
    assert!(compare_tagging_passes(&paid).is_err());

    let mut tampered = tagging_passes_comparison_v1();
    tampered.items[0].item_text = "Tampered item text".into();
    assert!(compare_tagging_passes(&tampered).is_err());

    let mut bad_first_pass = tagging_passes_comparison_v1();
    bad_first_pass.arms[0].rulebook_used = true;
    assert!(compare_tagging_passes(&bad_first_pass).is_err());

    // Regression checks for verifier audit findings (#13):
    // 1. Unbounded downstream cohort planned (> MAX_DOWNSTREAM_PLANNED) rejected without overflow panic.
    let mut huge_planned = tagging_passes_comparison_v1();
    huge_planned.arms[0].downstream_cohorts[0].planned = u64::MAX;
    huge_planned.arms[0].downstream_cohorts[0].passed = u64::MAX;
    huge_planned.arms[0].downstream_cohorts[0].failed = 0;
    assert!(compare_tagging_passes(&huge_planned).is_err());

    // 2. bounded_contract_fixture with execution_enabled=true rejected.
    let mut bad_exec = tagging_passes_comparison_v1();
    bad_exec.execution_enabled = true;
    assert!(compare_tagging_passes(&bad_exec).is_err());

    // 3. Filed status with empty predicted_folders rejected (must use Abstained).
    let mut empty_filed = tagging_passes_comparison_v1();
    empty_filed.arms[1].predictions[11].status = ItemFilingStatus::Filed;
    empty_filed.arms[1].predictions[11]
        .predicted_folders
        .clear();
    assert!(compare_tagging_passes(&empty_filed).is_err());

    // 4. FirstPassItemTagging with non-zero rule_authoring_cost_units or rule_authoring_tokens rejected.
    let mut fp_cost = tagging_passes_comparison_v1();
    fp_cost.arms[0].costs.rule_authoring_cost_units = Some(5);
    assert!(compare_tagging_passes(&fp_cost).is_err());
    let mut fp_tok = tagging_passes_comparison_v1();
    fp_tok.arms[0].costs.rule_authoring_tokens = Some(100);
    assert!(compare_tagging_passes(&fp_tok).is_err());

    // 5. Unavailable arm with rulebook_used, authored_rules, call counts, or downstream_cohorts rejected.
    let mut unavail_calls = tagging_passes_comparison_v1();
    unavail_calls.arms[3].costs.filing_calls = 1;
    assert!(compare_tagging_passes(&unavail_calls).is_err());

    // 6. Baseline Arm A with unknown cost or budget overflow blocks non-baseline gain verdicts!
    let mut bad_base_unknown = tagging_passes_comparison_v1();
    bad_base_unknown.arms[0].costs.filing_cost_units = None;
    let r_unknown = compare_tagging_passes(&bad_base_unknown).unwrap();
    assert_eq!(r_unknown.arms[0].verdict, "inconclusive_incomplete_cost");
    assert_eq!(
        r_unknown.arms[1].verdict,
        "inconclusive_baseline_budget_invalid"
    );
    assert_eq!(
        r_unknown.arms[1].downstream_cohorts[0].cohort_verdict,
        "inconclusive_baseline_budget_invalid"
    );

    let mut bad_base_over = tagging_passes_comparison_v1();
    bad_base_over.arms[0].costs.filing_cost_units = Some(500);
    let r_over = compare_tagging_passes(&bad_base_over).unwrap();
    assert_eq!(r_over.arms[0].verdict, "inconclusive_budget_exceeded");
    assert_eq!(
        r_over.arms[1].verdict,
        "inconclusive_baseline_budget_invalid"
    );
    assert_eq!(
        r_over.arms[1].downstream_cohorts[0].cohort_verdict,
        "inconclusive_baseline_budget_invalid"
    );
}
