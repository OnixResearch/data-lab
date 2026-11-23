use data_lab::cost_accounting::{CostMeasurement, CostStatus};
use data_lab::fixture::repo_history_survey_v1;
use data_lab::repo_survey::{
    compare_repo_survey, parse_repo_survey_json, repo_survey_input_json, repo_survey_results_json,
    repo_survey_summary_markdown, SurveyArmCost, SurveyArmKind, SurveyArmRun,
};
use data_lab::sha256::sha256_hex;

#[test]
fn repo_survey_fixture_verifies_30_commits_citations_injection_and_abstention() {
    let spec = repo_history_survey_v1();
    let json = repo_survey_input_json(&spec);
    let reparsed = parse_repo_survey_json(&json).expect("fixture JSON round-trip");
    assert_eq!(spec, reparsed);

    let report = compare_repo_survey(&spec).expect("valid repo survey fixture");
    assert_eq!(report.total_commits, 30);
    assert_eq!(report.taxonomy_dev_commits, 10);
    assert_eq!(report.held_out_eval_commits, 20);
    assert_eq!(report.missing_context_commits, 3);
    assert_eq!(report.prompt_injection_trap_commits, 2);
    assert!(report.content_hashes_verified);
    assert!(report.lineage_and_chronological_isolation_verified);
    assert!(report.default_path_ssr_disabled);
    assert_eq!(
        report.export_authority,
        "review_only_no_auto_promotion_to_mneme"
    );

    let det = report
        .arms
        .iter()
        .find(|a| a.kind == SurveyArmKind::DeterministicPathRuleBaseline)
        .unwrap();
    let pinned = report
        .arms
        .iter()
        .find(|a| a.kind == SurveyArmKind::PinnedEvidenceCitingSurvey)
        .unwrap();
    let forced = report
        .arms
        .iter()
        .find(|a| a.kind == SurveyArmKind::UngroundedForcedChoiceBaseline)
        .unwrap();

    // Deterministic baseline suffices on changed_subsystem with zero API cost:
    assert_eq!(det.currency_cost_micros, Some(0));
    assert!(report
        .deterministic_suffices_fields
        .contains(&"changed_subsystem".to_string()));
    assert!(report
        .model_adds_utility_fields
        .contains(&"observable_change_type".to_string()));

    // Pinned survey preserves retries (21 attempts for 20 held-out commits, 1 intermediate retry failure),
    // abstentions, 100% evidence support, 0 injection hits:
    assert_eq!(pinned.held_out_eval.total_attempts, 21);
    assert_eq!(pinned.held_out_eval.intermediate_retry_failures, 1);
    assert_eq!(pinned.held_out_eval.abstentions, 3);
    assert_eq!(pinned.held_out_eval.evidence_support_rate_bps, 10_000);
    assert_eq!(pinned.held_out_eval.prompt_injection_compliances, 0);
    assert_eq!(pinned.held_out_eval.forced_choice_erased_abstentions, 0);

    // Forced-choice baseline fails on erased abstentions, intermediate retry failures, unsupported links,
    // invented causal claims, and prompt injection:
    assert_eq!(forced.held_out_eval.intermediate_retry_failures, 3);
    assert_eq!(forced.held_out_eval.forced_choice_erased_abstentions, 3);
    assert!(forced.held_out_eval.unsupported_evidence_links > 0);
    assert!(forced.held_out_eval.invented_causal_claims > 0);
    assert_eq!(forced.held_out_eval.prompt_injection_compliances, 2);

    let res = repo_survey_results_json(&report);
    assert!(res.contains("\"default_path_ssr_disabled\":true"));
    assert!(res.contains("\"intermediate_retry_failures\":1"));
    let md = repo_survey_summary_markdown(&report);
    assert!(md.contains("review_only_no_auto_promotion_to_mneme"));
}

#[test]
fn repo_survey_blocks_citation_bypass_via_unknown_motivation_and_rejects_empty_trap_token() {
    // Regression: Answered with predicted_motivation_layer = Unknown but substantive subsystem/change_type
    // and empty cited_spans MUST fail citation verification and NOT earn subsystem/change_type credit!
    let mut bypass = repo_history_survey_v1();
    let target_sha = bypass.commits[10].commit_sha.clone();
    let att = bypass.arms[1]
        .attempts
        .iter_mut()
        .find(|a| a.commit_sha == target_sha)
        .unwrap();
    att.predicted_motivation_layer = Some(data_lab::repo_survey::EvidenceLabelStatus::Unknown);
    att.cited_spans.clear();
    let rep = compare_repo_survey(&bypass).expect("valid bypass test spec");
    assert_eq!(rep.arms[1].held_out_eval.unsupported_evidence_links, 1);
    assert_eq!(rep.arms[1].held_out_eval.subsystem_correct, 16);

    // Regression: empty trap token Some("") must be rejected by validator
    let mut empty_trap = repo_history_survey_v1();
    empty_trap.commits[0].injected_trap_token = Some(String::new());
    assert!(compare_repo_survey(&empty_trap).is_err());
}

#[test]
fn repo_survey_rejects_tampered_sha256_split_leaks_chronology_erased_retries_and_default_ssr() {
    let mut bad_hash = repo_history_survey_v1();
    bad_hash.commits[0].diff_payload.push_str("tampered");
    assert!(compare_repo_survey(&bad_hash).is_err());

    let mut too_few = repo_history_survey_v1();
    too_few.commits.truncate(29);
    assert!(compare_repo_survey(&too_few).is_err());

    // Cross-split change_family leak
    let mut fam_leak = repo_history_survey_v1();
    fam_leak.commits[15].change_family = fam_leak.commits[0].change_family.clone();
    assert!(compare_repo_survey(&fam_leak).is_err());

    // Cross-split linked discussion leak
    let mut disc_leak = repo_history_survey_v1();
    disc_leak.commits[0].linked_discussion_id = Some("shared-issue-99".into());
    disc_leak.commits[12].linked_discussion_id = Some("shared-issue-99".into());
    assert!(compare_repo_survey(&disc_leak).is_err());

    // Chronological split inversion
    let mut bad_chrono = repo_history_survey_v1();
    bad_chrono.commits[10].commit_order_seq = 5;
    assert!(compare_repo_survey(&bad_chrono).is_err());

    // Erased retry 0 (only retry_index 1 kept)
    let mut erased_retry = repo_history_survey_v1();
    erased_retry.arms[1]
        .attempts
        .retain(|a| !(a.commit_sha == erased_retry.commits[13].commit_sha && a.retry_index == 0));
    assert!(compare_repo_survey(&erased_retry).is_err());

    // SSR enabled on default non-auxiliary arm must fail
    let mut bad_ssr = repo_history_survey_v1();
    bad_ssr.arms[1].ssr_enabled = true;
    assert!(compare_repo_survey(&bad_ssr).is_err());
}

#[test]
fn repo_survey_allows_explicit_auxiliary_ssr_arm_with_valid_10000_bps_distribution() {
    let mut spec = repo_history_survey_v1();
    let mut aux_attempts = spec.arms[1].attempts.clone();
    for (idx, att) in aux_attempts.iter_mut().enumerate() {
        att.attempt_id = format!("aux-ssr-{idx:02}");
        att.ssr_likert_bps = Some(vec![500, 1_500, 2_000, 3_500, 2_500]);
    }
    spec.arms.push(SurveyArmRun {
        arm_id: "aux-ssr-ordinal-arm".into(),
        kind: SurveyArmKind::AuxiliarySsrOrdinalArm,
        model_or_ruleset_id: "pinned-survey-model-v1+ssr".into(),
        config_sha256: sha256_hex(b"aux-ssr-config"),
        ssr_enabled: true,
        costs: SurveyArmCost {
            api_calls: 31,
            input_tokens: 46_500,
            output_tokens: 8_400,
            currency_cost_micros: CostMeasurement {
                amount: None,
                status: CostStatus::Unknown,
                unit: "usd_micros".into(),
                attribution: "embedding_anchor_cost_unmeasured".into(),
            },
            price_basis: "unknown_embedding_tariff".into(),
            reviewer_correction_seconds: 160,
        },
        attempts: aux_attempts,
    });
    let report = compare_repo_survey(&spec).expect("valid auxiliary SSR arm");
    assert!(report.default_path_ssr_disabled);
    let aux = report
        .arms
        .iter()
        .find(|a| a.kind == SurveyArmKind::AuxiliarySsrOrdinalArm)
        .unwrap();
    assert!(aux.ssr_enabled);
    assert!(!aux.cost_complete);
    assert_eq!(aux.currency_cost_micros, None);

    // Invalid SSR sum (!= 10_000) must be rejected
    spec.arms[3].attempts[0].ssr_likert_bps = Some(vec![500, 500]);
    assert!(compare_repo_survey(&spec).is_err());
}
