use data_lab::cost_accounting::{CostMeasurement, CostStatus};
use data_lab::fixture::hris_ontology_comparison_v1;
use data_lab::hris_ontology::{
    compare_hris_ontology, hris_ontology_input_json, hris_ontology_results_json,
    hris_ontology_summary_markdown, parse_hris_ontology_json, CertificationStatus,
    HrisConditionKind, HrisQueryOutcome, HrisRecommendation,
};

#[test]
fn hris_fixture_separates_matched_scaffold_vs_upstream_e2e_revisions_and_catches_stale_and_multi_instance(
) {
    let spec = hris_ontology_comparison_v1();
    let json = hris_ontology_input_json(&spec);
    let reparsed = parse_hris_ontology_json(&json).expect("fixture JSON round-trip");
    assert_eq!(spec, reparsed);

    let report = compare_hris_ontology(&spec).expect("valid fixture");
    assert!(report.synthetic_only_verified);
    assert!(report.split_isolation_verified);
    assert!(report.matched_scaffold_verified);
    assert!(report.primary_exemplars_disabled);
    assert_eq!(report.table_count, 8);
    assert_eq!(report.database_instance_count, 3);
    assert_eq!(report.dev_pilot_questions, 2);
    assert_eq!(report.final_eval_questions, 10);

    // Auto Ontology matched condition had 1 multi-instance wrong query caught in rev1
    // and 1 stale-certified answer caught in rev2!
    let auto_matched = report
        .conditions
        .iter()
        .find(|c| c.kind == HrisConditionKind::AutoOntologyMatchedScaffold)
        .unwrap();
    assert_eq!(auto_matched.final_eval_rev1.caught_by_multi_instance, 1);
    assert_eq!(auto_matched.final_eval_rev1.wrong_but_executable, 1);
    assert_eq!(
        auto_matched
            .final_eval_rev2_changed
            .stale_certified_overrides,
        1
    );
    assert_eq!(auto_matched.final_eval_rev2_changed.stale_provenance, 1);
    assert_eq!(auto_matched.final_eval_rev2_unaffected.stale_provenance, 0);

    // Upstream end-to-end comparison must explicitly mark isolates_metadata_quality = false
    assert!(
        report
            .matched_scaffold_comparison_rev1
            .isolates_metadata_quality
    );
    assert!(
        !report
            .upstream_end_to_end_comparison_rev1
            .isolates_metadata_quality
    );
    assert_eq!(
        report.upstream_end_to_end_comparison_rev1.recommendation,
        HrisRecommendation::Inconclusive
    );

    // Stale-certified evidence in rev2 forces NO-GO on matched comparison & overall verdict
    assert_eq!(
        report
            .matched_scaffold_comparison_rev2_changed
            .recommendation,
        HrisRecommendation::NoGo
    );
    assert_eq!(report.overall_recommendation, HrisRecommendation::NoGo);

    let res_json = hris_ontology_results_json(&report);
    assert!(res_json.contains("\"overall_recommendation\":\"NO-GO\""));
    let md = hris_ontology_summary_markdown(&report);
    assert!(md.contains("authored_contract_fixture"));
    assert!(md.contains("NO-GO"));
}

#[test]
fn hris_rejects_real_data_bounds_overflow_split_leaks_and_scaffold_mismatch() {
    let mut bad_real = hris_ontology_comparison_v1();
    bad_real.schema_contract.synthetic_data_only = false;
    assert!(compare_hris_ontology(&bad_real).is_err());

    let mut bad_tables = hris_ontology_comparison_v1();
    bad_tables
        .schema_contract
        .table_names
        .push("extra_table_9".into());
    assert!(compare_hris_ontology(&bad_tables).is_err());

    let mut bad_rows = hris_ontology_comparison_v1();
    bad_rows.database_instances[0].row_count = 10_001;
    assert!(compare_hris_ontology(&bad_rows).is_err());

    let mut bad_inst = hris_ontology_comparison_v1();
    bad_inst.database_instances.truncate(1);
    assert!(compare_hris_ontology(&bad_inst).is_err());

    let mut bad_split = hris_ontology_comparison_v1();
    bad_split.questions[2].template_family = bad_split.questions[0].template_family.clone();
    assert!(compare_hris_ontology(&bad_split).is_err());

    let mut bad_gold_leak = hris_ontology_comparison_v1();
    let eval_gold = bad_gold_leak.questions[2].gold_sql_sha256.clone();
    bad_gold_leak
        .leak_guard
        .ingestion_curation_source_digests
        .push(eval_gold);
    assert!(compare_hris_ontology(&bad_gold_leak).is_err());

    let mut bad_scaffold = hris_ontology_comparison_v1();
    let auto = bad_scaffold
        .conditions
        .iter_mut()
        .find(|c| c.kind == HrisConditionKind::AutoOntologyMatchedScaffold)
        .unwrap();
    auto.sql_retrieval_scaffold_id = "different-scaffold".into();
    assert!(compare_hris_ontology(&bad_scaffold).is_err());

    let mut bad_exemplars = hris_ontology_comparison_v1();
    bad_exemplars
        .leak_guard
        .primary_comparison_exemplars_disabled = false;
    assert!(compare_hris_ontology(&bad_exemplars).is_err());

    // Empty element in role_models / unsupported_upstream_revision_ops rejected
    let mut bad_role = hris_ontology_comparison_v1();
    bad_role.conditions[0].role_models.push(String::new());
    assert!(compare_hris_ontology(&bad_role).is_err());

    let mut bad_op = hris_ontology_comparison_v1();
    bad_op.unsupported_upstream_revision_ops.push(String::new());
    assert!(compare_hris_ontology(&bad_op).is_err());
}

#[test]
fn hris_overrides_correct_on_missing_concept_question_to_wrong_but_executable() {
    // q-eval-05 has expected_available_in_rev1 = false and expected_available_in_rev2 = false (missing_concepts).
    // Claiming raw_outcome = Correct on it must be overridden to WrongButExecutable, never Correct!
    let mut spec = hris_ontology_comparison_v1();
    {
        let auto = spec
            .conditions
            .iter_mut()
            .find(|c| c.kind == HrisConditionKind::AutoOntologyMatchedScaffold)
            .unwrap();
        auto.rev1_observations[6].raw_outcome = HrisQueryOutcome::Correct;
        auto.rev2_observations[6].raw_outcome = HrisQueryOutcome::Correct;
    }
    let report = compare_hris_ontology(&spec).expect("valid missing-concept override");
    let auto = report
        .conditions
        .iter()
        .find(|c| c.kind == HrisConditionKind::AutoOntologyMatchedScaffold)
        .unwrap();
    // rev1 now has 2 wrong_but_executable (1 multi-instance + 1 missing-concept override), rev2 has 1!
    assert_eq!(auto.final_eval_rev1.wrong_but_executable, 2);
    assert_eq!(auto.final_eval_rev2_unaffected.wrong_but_executable, 1);
    assert_eq!(auto.final_eval_rev2_unaffected.correct, 4);
}

#[test]
fn hris_health_gate_and_unknown_cost_block_go_while_clean_win_emits_go() {
    // Build a clean winning Auto Ontology scenario first:
    let mut clean = hris_ontology_comparison_v1();
    clean.thresholds.min_net_accuracy_gain_bps = 1000;
    {
        let curated = clean
            .conditions
            .iter_mut()
            .find(|c| c.kind == HrisConditionKind::CuratedMetadataMatchedScaffold)
            .unwrap();
        curated.rev1_observations[2].raw_outcome = HrisQueryOutcome::Refusal;
        curated.rev2_observations[2].raw_outcome = HrisQueryOutcome::Refusal;
        curated.rev2_observations[7].raw_outcome = HrisQueryOutcome::Refusal;
    }
    {
        let auto = clean
            .conditions
            .iter_mut()
            .find(|c| c.kind == HrisConditionKind::AutoOntologyMatchedScaffold)
            .unwrap();
        // Fix multi-instance miss in rev1 and revoke properly in rev2:
        auto.rev1_observations[3].agreed_instance_1_only = false;
        auto.rev2_observations[10].raw_outcome = HrisQueryOutcome::Refusal;
        auto.rev2_observations[10].observed_source_revision = Some("hris-meta-rev2".into());
        auto.rev2_observations[10].observed_certification_status =
            Some(CertificationStatus::Revoked);
    }
    let clean_report = compare_hris_ontology(&clean).expect("valid clean spec");
    assert_eq!(clean_report.overall_recommendation, HrisRecommendation::Go);

    // Unknown cost (unknown != 0) must turn GO into INCONCLUSIVE:
    let mut unknown_cost_spec = clean.clone();
    unknown_cost_spec
        .conditions
        .iter_mut()
        .find(|c| c.kind == HrisConditionKind::AutoOntologyMatchedScaffold)
        .unwrap()
        .costs
        .ontology_construction = CostMeasurement {
        amount: None,
        status: CostStatus::Unknown,
        unit: "experiment_units".into(),
        attribution: "missing_builder_cost".into(),
    };
    let unk_report = compare_hris_ontology(&unknown_cost_spec).expect("valid unknown cost");
    assert_eq!(
        unk_report.overall_recommendation,
        HrisRecommendation::Inconclusive
    );
    assert!(
        !unk_report
            .matched_scaffold_comparison_rev1
            .headline_qualified
    );

    // Unhealthy run (timeout) must turn GO into INCONCLUSIVE:
    let mut unhealthy = clean;
    unhealthy
        .conditions
        .iter_mut()
        .find(|c| c.kind == HrisConditionKind::AutoOntologyMatchedScaffold)
        .unwrap()
        .rev1_observations[6]
        .raw_outcome = HrisQueryOutcome::Timeout;
    let unhealthy_report = compare_hris_ontology(&unhealthy).expect("valid unhealthy spec");
    assert_eq!(
        unhealthy_report.overall_recommendation,
        HrisRecommendation::Inconclusive
    );
    assert!(
        !unhealthy_report
            .matched_scaffold_comparison_rev1
            .both_healthy
    );
}
