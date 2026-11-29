use data_lab::egglog_augment::{
    count_parens, default_egglog_augment_spec, egglog_augment_input_json,
    egglog_augment_results_json, eval_dsl_program, format_dsl_fully_parenthesized,
    format_dsl_natural, parse_dsl_program, parse_egglog_augment_json, run_egglog_augment_pipeline,
    run_unsound_rewrite_ablation, validate_parity_split_and_baseline_hygiene, BaselineArmKind,
    EgglogAugmentConfig, ParitySplitRole, SeedCheck, SeedProgramSpec,
};

#[test]
fn egglog_augment_pipeline_is_strictly_default_off() {
    let spec = default_egglog_augment_spec();
    let cfg = EgglogAugmentConfig::default();
    assert!(!cfg.enabled);
    let err = run_egglog_augment_pipeline(&spec, cfg).expect_err("must reject when disabled");
    assert!(err.contains("default-off"));
}

#[test]
fn egglog_m3_augmentation_extracts_three_equivalent_natural_forms_at_zero_gpu_zero_teacher() {
    let spec = default_egglog_augment_spec();
    let cfg = EgglogAugmentConfig {
        enabled: true,
        ..EgglogAugmentConfig::default()
    };
    let report = run_egglog_augment_pipeline(&spec, cfg).expect("pipeline must succeed");
    assert_eq!(report.gpu_calls, 0);
    assert_eq!(report.teacher_calls, 0);
    assert_eq!(report.optimizer_updates, 0);
    assert_eq!(report.overall_verdict, "pass_all_equiv_and_hygiene_clean");
    assert_eq!(report.total_seeds, 4);
    assert_eq!(report.total_target_forms, 12);
    assert_eq!(report.total_verified_forms, 12);
    assert!(report.vm_equivalence_total > 0);
    assert_eq!(report.vm_equivalence_passed, report.vm_equivalence_total);
    assert!(
        report.total_parens_natural < report.total_parens_fully_parenthesized,
        "natural syntax must strictly reduce redundant parens ({} vs {})",
        report.total_parens_natural,
        report.total_parens_fully_parenthesized
    );
    assert!(
        report.total_tokens_natural < report.total_tokens_fully_parenthesized,
        "natural syntax must strictly reduce lexical tokens ({} vs {})",
        report.total_tokens_natural,
        report.total_tokens_fully_parenthesized
    );
    for sr in &report.seed_reports {
        assert_eq!(
            sr.distinct_forms_verified, 3,
            "seed {} must yield M=3 forms",
            sr.seed_id
        );
        for f in &sr.forms {
            assert!(f.natural_roundtrip_parse_ok);
            assert!(f.equivalent_100pct);
            assert!(f.natural_parens <= f.fully_parenthesized_parens);
        }
    }
    // Zero host-local leaks in serialized outputs.
    let results_json = egglog_augment_results_json(&report);
    for forbidden in ["/home/", "/Users/", "/root/", "/nix/store/", "192.168."] {
        assert!(
            !results_json.contains(forbidden),
            "results JSON leaked forbidden token `{forbidden}`"
        );
    }
}

#[test]
fn precedence_aware_natural_printer_preserves_exact_semantics_on_tricky_cases() {
    let cases = [
        ("a - (b - c)", vec!["a", "b", "c"], vec![10, 7, 2], 5),
        ("a - b - c", vec!["a", "b", "c"], vec![10, 7, 2], 1),
        ("(a + b) * c", vec!["a", "b", "c"], vec![3, 4, 5], 35),
        ("a + b * c", vec!["a", "b", "c"], vec![3, 4, 5], 23),
        ("a * b / c", vec!["a", "b", "c"], vec![15, 7, 10], 10),
        ("a * (b / c)", vec!["a", "b", "c"], vec![15, 7, 10], 0),
        ("a / (b * c)", vec!["a", "b", "c"], vec![100, 5, 4], 5),
        ("a / b / c", vec!["a", "b", "c"], vec![100, 5, 4], 5),
        ("a - (b + c)", vec!["a", "b", "c"], vec![20, 6, 4], 10),
        ("-(a + b) * c", vec!["a", "b", "c"], vec![2, 3, 4], -20),
    ];

    for (expr_src, params, args, want) in cases {
        let params_s: Vec<String> = params.iter().map(|s| (*s).to_string()).collect();
        let stmts = parse_dsl_program(&format!("return {expr_src}")).expect("parse original");
        assert_eq!(eval_dsl_program(&stmts, &params_s, &args).unwrap(), want);

        let natural = format_dsl_natural(&stmts);
        let full = format_dsl_fully_parenthesized(&stmts);
        assert!(
            count_parens(&natural) < count_parens(&full),
            "expected natural `{natural}` to have fewer parens than `{full}`"
        );
        // Must not wrap top-level expression in outer parens unless genuinely needed.
        assert!(
            !natural.starts_with("return (") || expr_src.starts_with('('),
            "unexpected outer parens in `{natural}` for `{expr_src}`"
        );
        let reparsed = parse_dsl_program(&natural).expect("reparse natural");
        assert_eq!(
            eval_dsl_program(&reparsed, &params_s, &args).unwrap(),
            want,
            "semantic mismatch after natural pretty-print `{natural}`"
        );
    }
}

#[test]
fn datalog_soundness_guard_catches_unsound_integer_division_reassociation() {
    let seed = SeedProgramSpec {
        id: "seed-int-div-guard".into(),
        family: "div_guard_ablation".into(),
        params: vec!["x".into(), "rate".into()],
        body: "return x * rate / 100".into(),
        public_checks: vec![
            SeedCheck {
                args: vec![150, 7],
                expected: 10,
            },
            SeedCheck {
                args: vec![240, 15],
                expected: 36,
            },
            SeedCheck {
                args: vec![85, 20],
                expected: 17,
            },
        ],
    };
    let check = run_unsound_rewrite_ablation(&seed, 99, 10).expect("ablation runs");
    assert_eq!(check.guarded_vm_passed, check.guarded_vm_total);
    assert!(
        check.unguarded_vm_passed < check.unguarded_vm_total,
        "unguarded integer division reassociation must fail VM checks"
    );
    assert!(check.silent_semantic_corruptions_caught > 0);
}

#[test]
fn parity_split_validator_fails_closed_on_parity_leak_overlap_and_missing_fewshot_baseline() {
    let clean = default_egglog_augment_spec().parity_hygiene;
    let clean_report = validate_parity_split_and_baseline_hygiene(&clean).unwrap();
    assert!(clean_report.passed);
    assert_eq!(clean_report.verdict, "pass_fail_closed_clean");
    assert_eq!(clean_report.parity_mismatch_count, 0);
    assert_eq!(clean_report.tuple_overlap_count, 0);

    // 1. Parity violation: put an odd-sum tuple inside dev_even.
    let mut parity_leak = clean.clone();
    parity_leak.records[0].tuple_values = vec![11, 4, 200, 10];
    parity_leak.records[0].declared_content_sha256 =
        Some(parity_leak.records[0].computed_content_sha256());
    let leak_report = validate_parity_split_and_baseline_hygiene(&parity_leak).unwrap();
    assert!(!leak_report.passed);
    assert_eq!(leak_report.verdict, "fail_closed_rejected");
    assert!(leak_report
        .violations
        .iter()
        .any(|v| v.code == "dev_parity_not_even"));
    assert!(leak_report
        .violations
        .iter()
        .any(|v| v.code == "dev_ood_tuple_overlap"));

    // 2. Policy-ID leak across DEV and OOD.
    let mut policy_leak = clean.clone();
    let ood_idx = policy_leak
        .records
        .iter()
        .position(|r| r.split == ParitySplitRole::OodEvalOdd)
        .unwrap();
    policy_leak.records[ood_idx].policy_id = policy_leak.records[0].policy_id.clone();
    policy_leak.records[ood_idx].declared_content_sha256 =
        Some(policy_leak.records[ood_idx].computed_content_sha256());
    let pol_report = validate_parity_split_and_baseline_hygiene(&policy_leak).unwrap();
    assert!(!pol_report.passed);
    assert!(pol_report
        .violations
        .iter()
        .any(|v| v.code == "dev_ood_policy_id_overlap"));

    // 3. Wave Z6 pitfall: omit structured few-shot text baseline (only zero-shot text present).
    let mut missing_fewshot = clean.clone();
    missing_fewshot
        .baseline_arms
        .retain(|a| a.kind != BaselineArmKind::StructuredFewShotText);
    let fs_report = validate_parity_split_and_baseline_hygiene(&missing_fewshot).unwrap();
    assert!(!fs_report.passed);
    assert!(!fs_report.has_structured_few_shot_text_baseline);
    assert!(fs_report
        .violations
        .iter()
        .any(|v| v.code == "missing_structured_few_shot_text_baseline"));

    // 4. Few-shot exemplar leaks an OOD eval tuple.
    let mut ex_leak = clean;
    let ood_tuple = ex_leak.records[ood_idx].tuple_values.clone();
    ex_leak.few_shot_exemplar_tuples.push(ood_tuple);
    let ex_report = validate_parity_split_and_baseline_hygiene(&ex_leak).unwrap();
    assert!(!ex_report.passed);
    assert_eq!(ex_report.exemplar_to_eval_overlap_count, 1);
    assert!(ex_report
        .violations
        .iter()
        .any(|v| v.code == "few_shot_exemplar_leaks_ood_eval"));
}

#[test]
fn egglog_augment_input_json_roundtrips_identically() {
    let spec = default_egglog_augment_spec();
    let serialized = egglog_augment_input_json(&spec);
    let parsed = parse_egglog_augment_json(&serialized).expect("round-trip JSON parse");
    assert_eq!(parsed, spec);
}
