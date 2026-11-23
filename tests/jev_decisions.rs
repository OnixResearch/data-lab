use data_lab::fixture::jev_decisions_import_v1;
use data_lab::jev_decisions::{
    compute_jev_manifest_sha256, compute_jev_row_sha256, import_jev_decisions,
    jev_decisions_input_json, parse_jev_decisions_json, IndependentLabelStatus, JevRowDisposition,
    JevSplit,
};

#[test]
fn jev_fixture_verifies_sha256_row_conservation_lineage_quarantine_and_label_audit() {
    let spec = jev_decisions_import_v1();
    let round_tripped = parse_jev_decisions_json(&jev_decisions_input_json(&spec)).unwrap();
    assert_eq!(spec, round_tripped);

    let report = import_jev_decisions(&spec).unwrap();
    assert_eq!(report.execution_mode, "bounded_contract_fixture");
    assert!(!report.execution_enabled);
    assert!(!report.live_network_download_executed);
    assert!(!report.dataset_url_located);
    assert_eq!(
        report.external_import_status,
        "blocked_source_url_not_located"
    );
    assert_eq!(report.author_claimed_total_rows, 720_000);

    // Exact row conservation across all 12 rows.
    let c = &report.counts;
    assert_eq!(c.total, 12);
    assert_eq!(
        c.held_out
            + c.cross_split_lineage
            + c.unknown_cost
            + c.duplicate_content
            + c.label_disagreed
            + c.label_ambiguous_abstain
            + c.label_unaudited
            + c.admitted_verified,
        c.total
    );
    assert_eq!(c.held_out, 2);
    assert_eq!(c.cross_split_lineage, 1);
    assert_eq!(c.unknown_cost, 1);
    assert_eq!(c.duplicate_content, 1);
    assert_eq!(c.label_disagreed, 1);
    assert_eq!(c.label_ambiguous_abstain, 1);
    assert_eq!(c.label_unaudited, 1);
    assert_eq!(c.admitted_verified, 4);

    // Unknown cost in clean train blocks unqualified admission even though known costs fit budget.
    assert!(report.any_unknown_cost_in_clean_train);
    assert!(!report.definite_budget_exceeded);
    assert_eq!(report.label_quality_verdict, "inconclusive_incomplete_cost");

    // 4 agreed out of 6 checked clean canonical train rows (4 agreed, 1 disagreed, 1 ambiguous).
    assert_eq!(report.checked_clean_train_rows, 6);
    assert_eq!(report.clean_train_agreement_bps, Some(6_666));
    assert_eq!(report.clean_train_disagreement_bps, Some(1_666));

    // Verify 2-hop parent_decision_id quarantine regardless of row order!
    let mut rev_spec = spec.clone();
    rev_spec.rows.reverse();
    let manifest_pairs: Vec<(String, String)> = rev_spec
        .rows
        .iter()
        .map(|r| (r.row_id.clone(), r.declared_content_sha256.clone()))
        .collect();
    rev_spec.provenance.declared_manifest_sha256 = compute_jev_manifest_sha256(&manifest_pairs);
    let rev_report = import_jev_decisions(&rev_spec).unwrap();
    let quarantined = rev_report
        .rows
        .iter()
        .find(|r| r.row_id == "jev-10")
        .unwrap();
    assert_eq!(
        quarantined.disposition,
        JevRowDisposition::CrossSplitLineage
    );
}

#[test]
fn jev_definite_budget_overflow_takes_precedence_over_incomplete_cost_and_low_agreement() {
    let mut spec = jev_decisions_import_v1();
    // Known label cost floor is 104 > 50, while jev-09 still has unknown label cost!
    spec.bounds.label_quality_budget_units = 50;
    let report = import_jev_decisions(&spec).unwrap();
    assert!(report.any_unknown_cost_in_clean_train);
    assert!(report.definite_budget_exceeded);
    assert_eq!(report.label_quality_verdict, "inconclusive_budget_exceeded");

    // When all costs are known and within budget, low independent agreement rejects cohort.
    let mut known_spec = jev_decisions_import_v1();
    known_spec.rows[8].label_cost_units = Some(10);
    let known_report = import_jev_decisions(&known_spec).unwrap();
    assert!(!known_report.any_unknown_cost_in_clean_train);
    assert!(!known_report.definite_budget_exceeded);
    assert_eq!(
        known_report.label_quality_verdict,
        "rejected_low_independent_label_agreement"
    );

    // Lower threshold to <= 6666 -> qualified for downstream learning-value eval.
    known_spec.bounds.min_independent_agreement_bps = 6_000;
    let pass_report = import_jev_decisions(&known_spec).unwrap();
    assert_eq!(
        pass_report.label_quality_verdict,
        "qualified_for_downstream_learning_value_eval"
    );

    // Regression (#9): unknown cost on a held-out or cross-split row MUST block qualified verdict!
    let mut holdout_unknown = known_spec.clone();
    holdout_unknown.rows[10].label_cost_units = None; // Validation row
    let hu_report = import_jev_decisions(&holdout_unknown).unwrap();
    assert!(!hu_report.label_costs_complete_all_rows);
    assert_eq!(
        hu_report.label_quality_verdict,
        "inconclusive_incomplete_cost"
    );
}

#[test]
fn jev_rejects_unpinned_execution_tampered_sha256_cycles_and_inconsistent_labels() {
    // Unpinned network download or execution_enabled without located URL/license rejected.
    let mut unpinned = jev_decisions_import_v1();
    unpinned.unpinned_network_download_forbidden = false;
    assert!(import_jev_decisions(&unpinned).is_err());

    let mut premature = jev_decisions_import_v1();
    premature.execution_enabled = true;
    assert!(import_jev_decisions(&premature).is_err());

    // Tampered payload rejected by SHA-256 verification.
    let mut tampered = jev_decisions_import_v1();
    tampered.rows[0].answer_payload = "Tampered answer".into();
    assert!(import_jev_decisions(&tampered).is_err());

    // Tampered manifest SHA-256 rejected.
    let mut bad_manifest = jev_decisions_import_v1();
    bad_manifest.provenance.declared_manifest_sha256 = "0".repeat(64);
    assert!(import_jev_decisions(&bad_manifest).is_err());

    // Inconsistent independent label status rejected.
    let mut bad_label = jev_decisions_import_v1();
    bad_label.rows[0].independent_label_status = IndependentLabelStatus::Agreed;
    bad_label.rows[0].independent_label = Some("different_label".into());
    assert!(import_jev_decisions(&bad_label).is_err());

    // Parent cycle rejected.
    let mut cyc = jev_decisions_import_v1();
    cyc.rows[0].parent_decision_id = Some(cyc.rows[1].decision_id.clone());
    cyc.rows[1].parent_decision_id = Some(cyc.rows[0].decision_id.clone());
    assert!(import_jev_decisions(&cyc).is_err());

    // Contradictory dataset_url_located=true with unverified_missing_source_link rejected.
    let mut bad_prov = jev_decisions_import_v1();
    bad_prov.provenance.dataset_url_located = true;
    bad_prov.provenance.dataset_source_url = Some("https://example.org/jev".into());
    bad_prov.provenance.license_status = "unverified_missing_source_link".into();
    assert!(import_jev_decisions(&bad_prov).is_err());

    // Valid external_verified_import with located URL & pinned license succeeds without download.
    let mut ext = jev_decisions_import_v1();
    ext.execution_mode = "external_verified_import".into();
    ext.execution_enabled = true;
    ext.provenance.dataset_url_located = true;
    ext.provenance.dataset_source_url = Some("https://example.org/jev-decisions-sample".into());
    ext.provenance.dataset_revision = Some("rev-2026-11-23".into());
    ext.provenance.license_spdx = Some("Apache-2.0".into());
    ext.provenance.license_status = "pinned_admitted".into();
    ext.rows[0].split = JevSplit::Train;
    ext.rows[0].declared_content_sha256 = compute_jev_row_sha256(
        &ext.rows[0].prompt_payload,
        &ext.rows[0].source_label,
        &ext.rows[0].answer_payload,
    );
    let ext_report = import_jev_decisions(&ext).unwrap();
    assert_eq!(
        ext_report.external_import_status,
        "external_verified_import_audited"
    );
    assert!(!ext_report.live_network_download_executed);
}
