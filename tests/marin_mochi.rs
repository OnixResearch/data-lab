use data_lab::fixture::marin_mochi_import_v1;
use data_lab::marin_mochi::{
    import_marin_mochi, marin_mochi_input_json, parse_marin_mochi_json, MarinProbeOutcome,
    MarinSnapshotDisposition,
};

#[test]
fn marin_mochi_fixture_verifies_default_off_pins_conservation_and_probe_isolation() {
    let spec = marin_mochi_import_v1();
    let round_tripped = parse_marin_mochi_json(&marin_mochi_input_json(&spec)).unwrap();
    assert_eq!(spec, round_tripped);

    let report = import_marin_mochi(&spec).unwrap();
    assert_eq!(report.execution_mode, "default_off_external_import");
    assert!(!report.execution_enabled);
    assert!(!report.local_fetch_enabled);
    assert!(!report.weights_downloaded);
    assert_eq!(
        report.tokenizer_pin,
        "marin-community/marin-tokenizer@a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2"
    );
    assert_eq!(report.license_spdx, "OpenMDW-1.1");
    assert!(report.has_final_release_export);

    // Exact filter conservation across all 7 candidate snapshots.
    let c = &report.counts;
    assert_eq!(c.total_candidates, 7);
    assert_eq!(
        c.retained_in_cohort
            + c.excluded_outside_phase_subset
            + c.excluded_missing_manifest_pin
            + c.excluded_unknown_cost
            + c.quarantined_contamination_split_leak
            + c.duplicate_snapshot,
        c.total_candidates
    );
    assert_eq!(c.retained_in_cohort, 4);
    assert_eq!(c.excluded_outside_phase_subset, 1);
    assert_eq!(c.excluded_missing_manifest_pin, 1);
    assert_eq!(c.excluded_unknown_cost, 1);

    // step-380000 in declared phase subset has unknown transfer cost -> incomplete cost verdict.
    assert!(report.any_unknown_cost_in_subset);
    assert!(!report.definite_budget_exceeded);
    assert_eq!(report.verdict, "inconclusive_incomplete_cost");

    // Unqualified loader probe arm reports failed_load and contamination_risk_blocked, 0 evaluated.
    assert!(report.probe_summary.arm_present);
    assert!(!report.probe_summary.loader_qualified);
    assert_eq!(report.probe_summary.total_probes, 2);
    assert_eq!(report.probe_summary.evaluated, 0);
    assert_eq!(report.probe_summary.failed_load, 1);
    assert_eq!(report.probe_summary.contamination_risk_blocked, 1);

    // Every retained snapshot records absent optimizer/dataloader/post-training state & unvalidated parity.
    for cand in report
        .candidates
        .iter()
        .filter(|r| r.disposition == MarinSnapshotDisposition::RetainedInCohort)
    {
        assert!(cand.manifest_present);
        assert!(cand.optimizer_state_absent);
        assert!(cand.dataloader_state_absent);
        assert!(cand.post_training_absent);
        assert!(!cand.inference_parity_validated);
    }
}

#[test]
fn marin_mochi_definite_overflow_precedes_incomplete_cost_and_clean_default_off_passes() {
    let mut over = marin_mochi_import_v1();
    // Known transfer cost floor (500) > 200 while step-380000 still has transfer_cost=None!
    over.budgets.transfer_budget_units = 200;
    let over_report = import_marin_mochi(&over).unwrap();
    assert!(over_report.any_unknown_cost_in_subset);
    assert!(over_report.definite_budget_exceeded);
    assert_eq!(over_report.verdict, "inconclusive_budget_exceeded");

    // Provide known cost on step-380000 (and mark it outside subset so cohort stays at 4).
    let mut clean = marin_mochi_import_v1();
    clean.candidates[5].in_declared_phase_subset = false;
    clean.candidates[5].transfer_cost_units = Some(100);
    let clean_report = import_marin_mochi(&clean).unwrap();
    assert!(!clean_report.any_unknown_cost_in_subset);
    assert!(!clean_report.definite_budget_exceeded);
    assert_eq!(
        clean_report.verdict,
        "default_off_manifest_cohort_verified_no_weights_fetched"
    );
}

#[test]
fn marin_mochi_rejects_weights_in_git_full_57_pull_withdrawn_scores_and_leaked_probe_eval() {
    let mut weights_git = marin_mochi_import_v1();
    weights_git.weights_in_git_forbidden = false;
    assert!(import_marin_mochi(&weights_git).is_err());

    let mut overwrite = marin_mochi_import_v1();
    overwrite.overwrite_previous_checkout_forbidden = false;
    assert!(import_marin_mochi(&overwrite).is_err());

    let mut full_pull = marin_mochi_import_v1();
    full_pull.budgets.max_cohort_snapshots = 57;
    assert!(import_marin_mochi(&full_pull).is_err());

    let mut withdrawn = marin_mochi_import_v1();
    withdrawn.author_withdrawn_scores_imported = true;
    assert!(import_marin_mochi(&withdrawn).is_err());

    let mut default_on = marin_mochi_import_v1();
    default_on.local_fetch_enabled = true;
    assert!(import_marin_mochi(&default_on).is_err());

    let mut bad_tok = marin_mochi_import_v1();
    bad_tok.card.tokenizer_revision = "wrong-rev".into();
    assert!(import_marin_mochi(&bad_tok).is_err());

    // Unqualified loader cannot emit Evaluated probe.
    let mut unqual_eval = marin_mochi_import_v1();
    unqual_eval.eval_arm.as_mut().unwrap().probes[0].outcome = MarinProbeOutcome::Evaluated;
    unqual_eval.eval_arm.as_mut().unwrap().probes[0].score_bps = Some(7_000);
    assert!(import_marin_mochi(&unqual_eval).is_err());

    // Even with external_manifest_receipt + qualified loader, leaked probe CANNOT be Evaluated!
    let mut leaked_eval = marin_mochi_import_v1();
    leaked_eval.execution_mode = "external_manifest_receipt".into();
    leaked_eval.execution_enabled = true;
    leaked_eval.eval_arm.as_mut().unwrap().loader_qualified = true;
    leaked_eval.eval_arm.as_mut().unwrap().probes[1].outcome = MarinProbeOutcome::Evaluated;
    leaked_eval.eval_arm.as_mut().unwrap().probes[1].score_bps = Some(9_000);
    assert!(import_marin_mochi(&leaked_eval).is_err());

    // Regression (#12): empty branch_commit_sha when manifest_present=false rejected.
    let mut empty_commit = marin_mochi_import_v1();
    empty_commit.candidates[3]
        .hf_upload_manifest
        .branch_commit_sha = Some(String::new());
    assert!(import_marin_mochi(&empty_commit).is_err());

    // Regression (#12): approx_payload_bytes == Some(0) rejected (unknown must be None).
    let mut zero_payload = marin_mochi_import_v1();
    zero_payload.candidates[0].approx_payload_bytes = Some(0);
    assert!(import_marin_mochi(&zero_payload).is_err());

    // Regression (#12): transitive contamination on parent_branch quarantines ALL descendants!
    let mut trans_leak = marin_mochi_import_v1();
    trans_leak.candidates[0].contamination_split_leaked = true; // step-100000 is ancestor of step-280000, step-360000, step-393491!
    let leak_report = import_marin_mochi(&trans_leak).unwrap();
    assert_eq!(leak_report.counts.retained_in_cohort, 0);
    assert_eq!(leak_report.counts.quarantined_contamination_split_leak, 6);
    assert!(!leak_report.has_final_release_export);
    assert_eq!(leak_report.verdict, "rejected_missing_final_release_export");
}
