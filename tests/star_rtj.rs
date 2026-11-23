use data_lab::fixture::star_rtj_comparison_v1;
use data_lab::sha256::sha256_hex;
use data_lab::star_rtj::{
    compare_relational_incontext, parse_star_rtj_json, star_rtj_input_json, star_rtj_results_json,
    star_rtj_summary_markdown,
};

#[test]
fn star_rtj_fixture_is_default_off_pinned_complete_population_and_non_gating() {
    let spec = star_rtj_comparison_v1();
    let json = star_rtj_input_json(&spec);
    let reparsed = parse_star_rtj_json(&json).expect("fixture JSON round-trip");
    assert_eq!(spec, reparsed);

    let report = compare_relational_incontext(&spec).expect("valid STAR RT-J fixture");
    assert!(!report.execution_enabled);
    assert!(!report.live_adapter_executed);
    assert!(!report.upstream_claims_used_as_targets);
    assert!(report.pinned_before_scoring);
    assert!(report.example_set_parity_verified);
    assert!(report.split_isolation_verified);
    assert!(report.pretraining_llm_generated_tasks_called_out);
    assert_eq!(report.total_tasks, 6);
    assert_eq!(report.independently_verified_tasks, 5);
    assert_eq!(report.llm_generated_unverified_tasks, 1);
    assert_eq!(report.example_budget_grid, vec![8, 32, 128]);
    assert_eq!(
        report.verdict,
        "default_off_contract_verified_no_live_adapter_executed"
    );

    // At budget=128, RT-J has 1 context-overflow failure, 1 unsupported schema, 1 abstention -> 3/6 evaluated
    // while flattened baseline evaluates 4/6: headline delta MUST be gated to None (unequal evaluated sets)!
    let rtj_128 = report
        .summaries
        .iter()
        .find(|s| s.arm_id == "rt-j-incontext" && s.example_budget == 128)
        .unwrap();
    assert_eq!(rtj_128.evaluated, 3);
    assert_eq!(rtj_128.failures, 1);
    assert_eq!(rtj_128.abstentions, 1);
    assert_eq!(rtj_128.unsupported_schema, 1);
    assert_eq!(rtj_128.coverage_bps, 5_000);
    assert_eq!(rtj_128.coverage_delta_vs_flattened_bps, -1_666);
    assert_eq!(rtj_128.paired_common_evaluated_tasks, 3);
    assert_eq!(rtj_128.paired_common_delta_error_bps, Some(-33));
    assert!(!rtj_128.unqualified_error_comparison_allowed);
    assert_eq!(rtj_128.delta_error_vs_flattened_bps, None);

    // At budget=32, both arms evaluate the exact same 4 tasks -> unqualified comparison allowed:
    let rtj_32 = report
        .summaries
        .iter()
        .find(|s| s.arm_id == "rt-j-incontext" && s.example_budget == 32)
        .unwrap();
    assert!(rtj_32.unqualified_error_comparison_allowed);
    assert_eq!(rtj_32.paired_common_evaluated_tasks, 4);
    assert_eq!(rtj_32.delta_error_vs_flattened_bps, Some(-237));

    let res = star_rtj_results_json(&report);
    assert!(res.contains("\"execution_enabled\":false"));
    assert!(res.contains("\"upstream_claims_used_as_targets\":false"));
    assert!(res.contains("\"unqualified_error_comparison_allowed\":false"));
    let md = star_rtj_summary_markdown(&report);
    assert!(md.contains("default-off"));
    assert!(md.contains("null (unequal-set)"));
}

#[test]
fn star_rtj_rejects_unqualified_loader_evaluated_empty_detail_and_reflects_external_receipt_mode() {
    // loader_qualified = false must reject any Evaluated outcome
    let mut unqual = star_rtj_comparison_v1();
    unqual.arms[0].loader_qualified = false;
    assert!(compare_relational_incontext(&unqual).is_err());

    // Empty detail string must be rejected
    let mut bad_detail = star_rtj_comparison_v1();
    bad_detail.arms[0].budget_runs[0].task_observations[0].detail = Some(String::new());
    assert!(compare_relational_incontext(&bad_detail).is_err());

    // External owner receipt with execution_enabled=true reflects execution_enabled in summary.md
    let mut ext = star_rtj_comparison_v1();
    ext.execution_mode = "external_owner_receipt".into();
    ext.execution_enabled = true;
    let ext_report = compare_relational_incontext(&ext).expect("valid external receipt");
    let ext_md = star_rtj_summary_markdown(&ext_report);
    assert!(ext_md.contains("`execution_enabled: true`"));
}

#[test]
fn star_rtj_rejects_upstream_target_import_default_on_mismatched_examples_and_split_leak() {
    let mut bad_targets = star_rtj_comparison_v1();
    bad_targets.upstream_claims_used_as_targets = true;
    assert!(compare_relational_incontext(&bad_targets).is_err());

    let mut bad_exec = star_rtj_comparison_v1();
    bad_exec.execution_enabled = true;
    assert!(compare_relational_incontext(&bad_exec).is_err());

    let mut bad_unpinned = star_rtj_comparison_v1();
    bad_unpinned.pins.pinned_before_scoring = false;
    assert!(compare_relational_incontext(&bad_unpinned).is_err());

    let mut bad_llm_claim = star_rtj_comparison_v1();
    bad_llm_claim
        .lineage
        .pretraining_labels_independently_verified = true;
    assert!(compare_relational_incontext(&bad_llm_claim).is_err());

    // Mismatched example_set_sha256 at the same budget point violates matched-example parity
    let mut bad_parity = star_rtj_comparison_v1();
    bad_parity.arms[1].budget_runs[0].example_set_sha256 = sha256_hex(b"different-examples-8");
    assert!(compare_relational_incontext(&bad_parity).is_err());

    // Held-out target hash appearing in demonstration entities violates split isolation
    let mut bad_leak = star_rtj_comparison_v1();
    let target = bad_leak.lineage.tasks[0].held_out_target_sha256.clone();
    bad_leak.arms[0].budget_runs[0]
        .demo_entity_sha256s
        .push(target);
    assert!(compare_relational_incontext(&bad_leak).is_err());

    // Non-monotonic budget grid
    let mut bad_grid = star_rtj_comparison_v1();
    bad_grid.example_budget_grid = vec![32, 8, 128];
    assert!(compare_relational_incontext(&bad_grid).is_err());
}
