use data_lab::fixture;
use data_lab::rsi_import::{
    compute_corpus_data_sha256, compute_manifest_sha256, import_rsi_cohort,
    parse_rsi_cohort_import_json, rsi_cohort_import_input_json, rsi_cohort_import_results_json,
    rsi_cohort_import_summary_markdown, ExecutionMode, ImportDisposition, ImportSplit,
    RsiImportRecord, SourceSplitFreshness, MAX_GRAPH_DEPTH,
};
use data_lab::rsi_splits::SplitRowCost;
use data_lab::sha256::sha256_hex;

#[test]
fn frozen_valid_fixture_matches_owner_counts_and_runs_local_curation() {
    let spec = fixture::rsi_cohort_import_v1();
    let result = import_rsi_cohort(&spec).expect("valid fixture must import");

    assert!(result.cohort_clean);
    assert!(result.owner_equivalence.exact_owner_adapter_match);
    assert_eq!(result.owner_equivalence.owner_declared_admitted_count, 6);
    assert_eq!(result.owner_equivalence.adapter_admitted_count, 6);
    assert_eq!(result.population.total_records, 11);
    assert_eq!(
        result.population.admitted
            + result.population.held_out_split
            + result.population.inherited_or_exposed_holdout
            + result.population.crossed_episode_identity
            + result.population.renamed_parent_leak
            + result.population.owner_rejected
            + result.population.unsupported_field
            + result.population.duplicate_content
            + result.population.unknown_cost,
        result.population.total_records
    );
    assert_eq!(result.max_observed_lineage_depth, 2);
    assert_eq!(result.owner_equivalence.unsupported_field_row_count, 1);
    assert_eq!(result.owner_equivalence.unknown_cost_row_count, 1);

    // Local curation comparison runs over the exact imported cohort without owner-rejected/unsupported rows.
    assert!(result.local_curation.executed);
    assert_eq!(result.local_curation.arms.len(), 2);
    assert_eq!(result.local_curation.arms[0].selected_domains, 1); // input-order
    assert_eq!(result.local_curation.arms[1].selected_domains, 3); // domain-balanced

    // JSON round-trip preserves exact spec and output bytes.
    let serialized = rsi_cohort_import_input_json(&spec);
    let reparsed = parse_rsi_cohort_import_json(&serialized).expect("round-trip parse");
    assert_eq!(spec, reparsed);
    assert_eq!(
        rsi_cohort_import_results_json(&result),
        rsi_cohort_import_results_json(&import_rsi_cohort(&reparsed).unwrap())
    );
    let md = rsi_cohort_import_summary_markdown(&result);
    assert!(md.contains("do NOT claim learner improvement"));
}

#[test]
fn rejects_missing_and_modified_manifests_and_tampered_bytes() {
    // Missing manifest
    let mut missing = fixture::rsi_cohort_import_v1();
    missing.manifest.manifest_present = false;
    assert!(import_rsi_cohort(&missing)
        .unwrap_err()
        .contains("missing owner manifest"));

    // Tampered payload byte without updating declared_content_sha256
    let mut tampered_row = fixture::rsi_cohort_import_v1();
    tampered_row.records[0].content_payload.push(' ');
    assert!(import_rsi_cohort(&tampered_row)
        .unwrap_err()
        .contains("immutable payload SHA-256 mismatch"));

    // Modified data_sha256 in manifest
    let mut bad_data_sha = fixture::rsi_cohort_import_v1();
    bad_data_sha.manifest.declared_data_sha256 = sha256_hex(b"tampered-corpus");
    assert!(import_rsi_cohort(&bad_data_sha)
        .unwrap_err()
        .contains("modified manifest/corpus"));

    // Modified manifest_sha256
    let mut bad_manifest_sha = fixture::rsi_cohort_import_v1();
    bad_manifest_sha.manifest.manifest_sha256 = sha256_hex(b"tampered-manifest");
    assert!(import_rsi_cohort(&bad_manifest_sha)
        .unwrap_err()
        .contains("modified manifest metadata"));
}

fn resign_manifest(spec: &mut data_lab::rsi_import::RsiCohortImportSpec) {
    spec.manifest.declared_data_sha256 = compute_corpus_data_sha256(&spec.records);
    spec.manifest.owner_admitted_count = spec.records.iter().filter(|r| r.owner_admitted).count();
    spec.manifest.owner_rejected_count = spec.records.len() - spec.manifest.owner_admitted_count;
    spec.manifest.manifest_sha256 = compute_manifest_sha256(&spec.manifest);
}

#[test]
fn rejects_crossed_episode_renamed_parent_and_exposed_holdout() {
    // Crossed episode identity across train & val
    let mut crossed = fixture::rsi_cohort_import_v1();
    crossed.records[0].episode_id = crossed.records[9].episode_id.clone();
    resign_manifest(&mut crossed);
    assert!(import_rsi_cohort(&crossed)
        .unwrap_err()
        .contains("crossed episode identity"));
    crossed.strict_admission = false;
    let rec_res = import_rsi_cohort(&crossed).unwrap();
    assert!(!rec_res.cohort_clean);
    assert_eq!(rec_res.population.crossed_episode_identity, 1);
    assert_eq!(
        rec_res.rows[0].disposition,
        ImportDisposition::CrossedEpisodeIdentity
    );
    // Original split preserved untouched
    assert_eq!(rec_res.rows[0].record.split, ImportSplit::Train);

    // Renamed parent leakage from lockbox into train
    let mut renamed = fixture::rsi_cohort_import_v1();
    renamed.records[1].normalized_parent_sha256 =
        renamed.records[10].normalized_parent_sha256.clone();
    resign_manifest(&mut renamed);
    assert!(import_rsi_cohort(&renamed)
        .unwrap_err()
        .contains("renamed-parent leakage"));

    // Inherited / exposed holdout data
    let mut exposed = fixture::rsi_cohort_import_v1();
    exposed.records[2].source_split = SourceSplitFreshness::ExposedHoldout;
    resign_manifest(&mut exposed);
    assert!(import_rsi_cohort(&exposed)
        .unwrap_err()
        .contains("inherited/exposed holdout"));
}

#[test]
fn rejects_malformed_lineage_cycles_dangling_parents_and_depth_overflow() {
    // Dangling lineage parent
    let mut dangling = fixture::rsi_cohort_import_v1();
    dangling.records[0].lineage_parent_record_id = Some("nonexistent-parent".into());
    resign_manifest(&mut dangling);
    assert!(import_rsi_cohort(&dangling)
        .unwrap_err()
        .contains("does not exist"));

    // Lineage cycle
    let mut cycle = fixture::rsi_cohort_import_v1();
    cycle.records[0].lineage_parent_record_id = Some("imp-routing-02".into());
    resign_manifest(&mut cycle);
    assert!(import_rsi_cohort(&cycle)
        .unwrap_err()
        .contains("lineage cycle"));

    // Depth exceeding MAX_GRAPH_DEPTH
    let mut deep = fixture::rsi_cohort_import_v1();
    deep.records.clear();
    for i in 0..=(MAX_GRAPH_DEPTH + 1) {
        let payload = format!("{{\"step\":{i}}}");
        deep.records.push(RsiImportRecord {
            record_id: format!("node-{i}"),
            episode_id: format!("ep-deep-{i}"),
            task_id: format!("task-deep-{i}"),
            domain: "routing".into(),
            parent_sha256: sha256_hex(format!("p-{i}").as_bytes()),
            normalized_parent_sha256: sha256_hex(format!("np-{i}").as_bytes()),
            declared_content_sha256: sha256_hex(payload.as_bytes()),
            content_payload: payload,
            split: ImportSplit::Train,
            source_split: SourceSplitFreshness::Fresh,
            exposure_history: vec![],
            source_generator: "sim".into(),
            label_provenance: "binary_verifier".into(),
            owner_admitted: true,
            owner_rejection_reason: None,
            lineage_parent_record_id: if i == 0 {
                None
            } else {
                Some(format!("node-{}", i - 1))
            },
            costs: SplitRowCost {
                generation_units: Some(1),
                labeling_units: Some(1),
                filtering_units: Some(1),
            },
            unsupported_fields: vec![],
        });
    }
    resign_manifest(&mut deep);
    assert!(import_rsi_cohort(&deep)
        .unwrap_err()
        .contains("exceeds maximum bound"));
}

#[test]
fn source_inspection_mode_stays_separate_from_curation_execution() {
    let mut spec = fixture::rsi_cohort_import_v1();
    spec.execution_mode = ExecutionMode::SourceInspection;
    let result = import_rsi_cohort(&spec).unwrap();
    assert!(!result.local_curation.executed);
    assert!(result.local_curation.arms.is_empty());
}

#[test]
fn rejects_cross_split_exact_content_and_lineage_ancestor_leaks_and_allows_benign_exposure_tokens()
{
    // Exact content payload collision between train & val with distinct parent_sha256 -> rejected!
    let mut content_leak = fixture::rsi_cohort_import_v1();
    content_leak.records[0].content_payload = content_leak.records[9].content_payload.clone();
    content_leak.records[0].declared_content_sha256 =
        content_leak.records[9].declared_content_sha256.clone();
    resign_manifest(&mut content_leak);
    assert!(import_rsi_cohort(&content_leak)
        .unwrap_err()
        .contains("renamed-parent leakage"));

    // Lineage ancestor chain connecting train record to held-out val record -> rejected!
    let mut lineage_leak = fixture::rsi_cohort_import_v1();
    lineage_leak.records[0].lineage_parent_record_id =
        Some(lineage_leak.records[9].record_id.clone());
    resign_manifest(&mut lineage_leak);
    assert!(import_rsi_cohort(&lineage_leak)
        .unwrap_err()
        .contains("renamed-parent leakage"));

    // Benign exposure tokens containing "val" as substring ("validated", "interval") do NOT false-positive,
    // and 128-byte cohort_id succeeds cleanly in local curation!
    let mut benign = fixture::rsi_cohort_import_v1();
    benign.cohort_id = "c".repeat(128);
    benign.records[0].exposure_history = vec!["validated_fresh_interval_pool".into()];
    resign_manifest(&mut benign);
    let ok = import_rsi_cohort(&benign).expect("benign tokens and 128-byte cohort_id must pass");
    assert!(ok.cohort_clean);
    assert_eq!(ok.owner_equivalence.adapter_admitted_count, 6);
}
