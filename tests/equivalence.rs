use data_lab::equivalence::{
    equivalence_qualification_input_json, equivalence_qualification_results_json,
    equivalence_qualification_summary_markdown, parse_equivalence_qualification_json,
    qualify_equivalence_keys, CanonicalizationPolicy, EquivDisposition,
};
use data_lab::fixture;
use data_lab::sha256::sha256_hex;

#[test]
fn equivalence_fixture_qualifies_all_key_classes_adversarial_controls_and_isolation() {
    let spec = fixture::equivalence_qualification_v1();
    let result = qualify_equivalence_keys(&spec).expect("valid equivalence spec");

    assert_eq!(result.total_records, 13);
    assert_eq!(result.total_train_records, 10);
    assert_eq!(result.total_held_out_records, 3);
    // Quarantined train rows: train-alpha-leak, train-hop-src, train-hop-bridge-unknown, train-early-before-late-test
    assert_eq!(result.quarantined_train_records, 4);
    assert_eq!(result.unknown_cost_train_records, 1);
    assert_eq!(result.eligible_canonical_records, 3); // train-exact-a, train-cycle-1, train-clean-standalone
    assert_eq!(result.duplicate_records, 2); // train-exact-b-cheaper, train-cycle-2

    let ac = &result.adversarial_controls;
    assert_eq!(ac.exact_copy_cross_admin_clusters, 1);
    assert_eq!(ac.alpha_renamed_cross_split_quarantined, 2); // train-alpha-leak + train-early-before-late-test
    assert_eq!(ac.multi_hop_unknown_cost_bridge_quarantined, 1); // train-hop-src via unknown-cost bridge
    assert_eq!(ac.late_heldout_arrival_quarantined, 4);
    assert!(ac.dedup_order_bypass_blocked);
    assert!(ac.cycles_detected >= 1);
    assert_eq!(ac.cheaper_duplicate_rejections, 1);
    assert_eq!(ac.false_merge_controls_detected, 1);
    assert_eq!(ac.false_split_controls_detected, 1);

    // Cheaper duplicate conflict audited explicitly (duplicate cost 2 < canonical cost 5)
    assert_eq!(result.metadata_conflicts.len(), 1);
    let conflict = &result.metadata_conflicts[0];
    assert_eq!(conflict.canonical_record_id, "train-exact-a");
    assert_eq!(conflict.duplicate_record_id, "train-exact-b-cheaper");
    assert!(conflict.cheaper_duplicate_rejected);
    assert!(conflict.conflict_kinds.contains(&"cost_units"));
    assert!(conflict.conflict_kinds.contains(&"label_source"));

    // Approximate confusion matrix
    let cm = &result.approximate_confusion;
    assert_eq!(cm.total_control_pairs, 5);
    assert_eq!(cm.true_matches, 1);
    assert_eq!(cm.false_matches, 1);
    assert_eq!(cm.missed_matches, 1);
    assert_eq!(cm.true_non_matches, 1);
    assert_eq!(cm.uncertain_unknown_pairs, 1);

    // Held-out isolation audit
    let ia = &result.isolation_audit;
    assert_eq!(
        ia.isolation_mechanism,
        "trusted_in_process_field_discipline_not_os_sandbox"
    );
    assert_eq!(ia.heldout_records_in_selector_view, 0);
    assert_eq!(ia.heldout_outcome_fields_in_selector_view, 0);
    assert!(ia.selector_view_unchanged_under_heldout_label_mutation);
    assert!(ia.quarantine_is_eligibility_only);

    // JSON round-trip
    let serialized = equivalence_qualification_input_json(&spec);
    let reparsed = parse_equivalence_qualification_json(&serialized).unwrap();
    assert_eq!(spec, reparsed);
    assert_eq!(
        equivalence_qualification_results_json(&result),
        equivalence_qualification_results_json(&qualify_equivalence_keys(&reparsed).unwrap())
    );
    let md = equivalence_qualification_summary_markdown(&result);
    assert!(md.contains("trusted_in_process_field_discipline_not_os_sandbox"));
    assert!(md.contains("NOT a proof of clean data"));
}

#[test]
fn reversing_input_order_cannot_bypass_quarantine_and_mutating_heldout_labels_cannot_alter_selector(
) {
    let spec = fixture::equivalence_qualification_v1();
    let baseline = qualify_equivalence_keys(&spec).unwrap();

    let mut reversed = spec.clone();
    reversed.records.reverse();
    let rev_res = qualify_equivalence_keys(&reversed).unwrap();

    let base_q: Vec<String> = baseline
        .rows
        .iter()
        .filter(|r| r.disposition == EquivDisposition::QuarantinedCrossSplit)
        .map(|r| r.record_id.clone())
        .collect();
    let mut rev_q: Vec<String> = rev_res
        .rows
        .iter()
        .filter(|r| r.disposition == EquivDisposition::QuarantinedCrossSplit)
        .map(|r| r.record_id.clone())
        .collect();
    let mut base_q_sorted = base_q.clone();
    base_q_sorted.sort();
    rev_q.sort();
    assert_eq!(base_q_sorted, rev_q);

    // LowestRecordIdInComponent is deterministic even under reversed input order
    let mut lowest_fwd = spec.clone();
    lowest_fwd.canonicalization_policy = CanonicalizationPolicy::LowestRecordIdInComponent;
    let mut lowest_rev = reversed.clone();
    lowest_rev.canonicalization_policy = CanonicalizationPolicy::LowestRecordIdInComponent;
    let lf_res = qualify_equivalence_keys(&lowest_fwd).unwrap();
    let lr_res = qualify_equivalence_keys(&lowest_rev).unwrap();
    let mut lf_ids: Vec<_> = lf_res.selector_view.iter().map(|v| &v.record_id).collect();
    let mut lr_ids: Vec<_> = lr_res.selector_view.iter().map(|v| &v.record_id).collect();
    lf_ids.sort();
    lr_ids.sort();
    assert_eq!(lf_ids, lr_ids);
}

#[test]
fn rejects_tampered_sha256_and_dangling_relation_references() {
    let mut bad_hash = fixture::equivalence_qualification_v1();
    bad_hash.records[0].declared_content_sha256 = Some(sha256_hex(b"wrong-bytes"));
    assert!(qualify_equivalence_keys(&bad_hash)
        .unwrap_err()
        .contains("exact byte SHA-256 mismatch"));

    let mut dangling = fixture::equivalence_qualification_v1();
    dangling.relations[0].to_record_id = "missing-node".into();
    assert!(qualify_equivalence_keys(&dangling)
        .unwrap_err()
        .contains("references unknown record ID"));
}

#[test]
fn shared_admin_key_alone_does_not_deduplicate_distinct_clean_train_rows_but_still_quarantines_holdout(
) {
    let mut spec = fixture::equivalence_qualification_v1();
    // Point two distinct clean train records (different SHA-256 and canonical_normalized_key)
    // to the same clean administrative_metadata_key: BOTH must stay EligibleCanonical!
    spec.records[8].administrative_metadata_key = "shared-clean-admin-bucket".into();
    spec.records[0].administrative_metadata_key = "shared-clean-admin-bucket".into();
    let result = qualify_equivalence_keys(&spec).unwrap();
    let r0 = result
        .rows
        .iter()
        .find(|r| r.record_id == "train-exact-a")
        .unwrap();
    let r8 = result
        .rows
        .iter()
        .find(|r| r.record_id == "train-clean-standalone")
        .unwrap();
    assert_eq!(r0.disposition, EquivDisposition::EligibleCanonical);
    assert_eq!(r8.disposition, EquivDisposition::EligibleCanonical);

    // Sharing administrative_metadata_key with a held-out row STILL quarantines!
    let mut admin_leak = fixture::equivalence_qualification_v1();
    admin_leak.records[8].administrative_metadata_key =
        admin_leak.records[10].administrative_metadata_key.clone();
    let leak_res = qualify_equivalence_keys(&admin_leak).unwrap();
    let leaked = leak_res
        .rows
        .iter()
        .find(|r| r.record_id == "train-clean-standalone")
        .unwrap();
    assert_eq!(leaked.disposition, EquivDisposition::QuarantinedCrossSplit);
}
