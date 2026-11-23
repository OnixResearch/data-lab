use data_lab::cohorts::{BudgetCompliance, OutcomeSourceStatus};
use data_lab::fixture;
use data_lab::replay::{
    compare_replay_policies, parse_replay_policy_spec_json, replay_policy_results_json,
    replay_policy_spec_json, replay_policy_summary_markdown, ComparisonVerdict, CorrectionEvent,
    CorrectionEventKind, ExperienceProvenance, ExperienceRow, ExperienceSplit, LineageStatus,
    ReplayDisposition, ReplayPolicy, ReplayRowCost, TaskRole,
};

#[test]
fn built_in_replay_fixture_verifies_matched_budgets_leakage_and_verdicts() {
    let spec = fixture::replay_under_corrections_v1();
    let result = compare_replay_policies(&spec).expect("valid built-in replay fixture");

    assert_eq!(result.total_stream_rows, 19);
    assert_eq!(result.total_correction_events, 2);
    assert_eq!(result.delayed_correction_events, 2);
    assert_eq!(result.changed_policy_pair_count, 1);

    // Strictly matched across all 3 separate budget categories (storage, labeling, training).
    assert!(result.matched_budgets.storage_budget_matched);
    assert!(result.matched_budgets.labeling_budget_matched);
    assert!(result.matched_budgets.training_budget_matched);
    assert!(result.matched_budgets.all_three_budgets_matched);
    assert_eq!(result.matched_budgets.storage_unmatched_remainder_units, 0);
    assert_eq!(result.matched_budgets.labeling_unmatched_remainder_units, 0);
    assert_eq!(result.matched_budgets.training_unmatched_remainder_units, 0);
    // Unknown-cost rows prevent claiming all-stream exact total is known.
    assert!(!result.matched_budgets.all_stream_work_fully_accounted);

    let naive = &result.arms[0];
    let priority = &result.arms[1];
    let retraction = &result.arms[2];
    assert_eq!(naive.policy, ReplayPolicy::NaiveFifoReplay);
    assert_eq!(priority.policy, ReplayPolicy::UncorrectedPriorityReplay);
    assert_eq!(
        retraction.policy,
        ReplayPolicy::RetractionAwareBalancedReplay
    );

    // Every policy preserves every single row with mutually exclusive dispositions summing to total.
    for arm in &result.arms {
        assert_eq!(arm.rows.len(), 19);
        assert_eq!(arm.selection.population.total, 19);
        assert_eq!(arm.selection.population.sum_dispositions(), 19);
        assert_eq!(arm.selected_storage_units, 20);
        assert_eq!(arm.selected_labeling_units, 18);
        assert_eq!(arm.selected_training_units, 32);
        assert_eq!(arm.selection.population.held_out, 3);
        assert_eq!(arm.selection.population.cross_split_lineage, 1);
        assert_eq!(arm.selection.population.interrupted_conversion, 1);
        assert_eq!(arm.selection.population.expired, 1);
        assert_eq!(arm.selection.population.unknown_cost, 1);
        assert_eq!(arm.all_stream_costs.exact_total_units, None);
        assert_eq!(arm.all_stream_costs.unknown_cost_rows, 2);
    }

    // Naive FIFO leaks 2 retracted + 1 superseded (3/4 stale leakage).
    assert_eq!(naive.selection.population.selected_total(), 4);
    assert_eq!(naive.selection.retracted_leaked_count, 2);
    assert_eq!(naive.selection.superseded_leaked_count, 1);
    assert_eq!(
        naive.selection.retracted_experience_leakage_rate.rate_bps,
        Some(5_000)
    );
    assert_eq!(
        naive.selection.stale_label_leakage_rate.rate_bps,
        Some(7_500)
    );

    // Uncorrected priority leaks 1 retracted (exp-02) despite picking updated rows.
    assert_eq!(priority.selection.population.selected_total(), 4);
    assert_eq!(priority.selection.retracted_leaked_count, 1);
    assert_eq!(priority.selection.superseded_leaked_count, 0);
    assert_eq!(
        priority
            .selection
            .retracted_experience_leakage_rate
            .rate_bps,
        Some(2_500)
    );

    // Retraction-aware balanced leaks ZERO retracted, superseded, or unverified rows
    // and covers all 4 task roles (past_retained, forward_new, changed_policy_control, rare_boundary).
    assert_eq!(retraction.selection.population.selected_total(), 4);
    assert_eq!(retraction.selection.retracted_leaked_count, 0);
    assert_eq!(retraction.selection.superseded_leaked_count, 0);
    assert_eq!(retraction.selection.unverified_leaked_count, 0);
    assert_eq!(
        retraction
            .selection
            .retracted_experience_leakage_rate
            .rate_bps,
        Some(0)
    );
    assert_eq!(
        retraction.selection.stale_label_leakage_rate.rate_bps,
        Some(0)
    );
    assert_eq!(retraction.selection.population.retracted, 1);
    assert_eq!(retraction.selection.population.transitively_retracted, 2);
    assert_eq!(retraction.selection.population.superseded, 1);
    assert_eq!(retraction.selection.population.unverified_label, 1);
    assert_eq!(retraction.selection.population.duplicate, 1);
    assert_eq!(retraction.selection.population.over_budget, 2);
    assert_eq!(retraction.selection.task_role_coverage.numerator, 4);
    assert_eq!(retraction.selection.task_role_coverage.denominator, 4);

    // Scoped comparison honestly reports gains, regressions, AND inconclusive cohorts.
    assert_eq!(result.retraction_vs_naive_verdicts.gains, 5);
    assert_eq!(result.retraction_vs_naive_verdicts.regressions, 1);
    assert_eq!(result.retraction_vs_naive_verdicts.inconclusive, 1);
    assert!(result
        .cohort_comparisons_vs_naive
        .iter()
        .any(|c| c.verdict == ComparisonVerdict::Regression));
    assert!(result
        .cohort_comparisons_vs_naive
        .iter()
        .any(|c| c.verdict == ComparisonVerdict::Inconclusive));

    // Round-trip emitted inputs.json cleanly and verify deterministic results + markdown.
    let spec_json = replay_policy_spec_json(&spec);
    let reparsed = parse_replay_policy_spec_json(&spec_json).expect("round-trip parse");
    assert_eq!(reparsed, spec);
    assert_eq!(
        compare_replay_policies(&reparsed).expect("reparsed comparison"),
        result
    );
    let results_json = replay_policy_results_json(&result);
    assert!(results_json.contains("\"schema\":\"data-lab.replay-policy-comparison.v1\""));
    assert!(results_json.contains("\"all_three_budgets_matched\":true"));
    let summary = replay_policy_summary_markdown(&result);
    assert!(summary.contains("retraction-aware-balanced-replay"));
    assert!(summary.contains("Memory-owner retrieval outcomes"));
    assert!(summary.contains("Independently checked learner task outcomes"));
}

#[test]
fn interrupted_conversion_and_unmatched_budget_remainder_are_accounted_truthfully() {
    let mut spec = fixture::replay_under_corrections_v1();
    // Interrupted conversion with highest priority and 0 cost must NEVER be admitted.
    spec.rows.insert(
        0,
        ExperienceRow {
            row_id: "adv-interrupted-free".into(),
            stream_step: 1,
            provenance: ExperienceProvenance::Replay,
            provenance_label: "replay:interrupted".into(),
            label_source: "independent_checker".into(),
            split: ExperienceSplit::Train,
            task_family: "past_routing_skill".into(),
            task_role: TaskRole::PastRetained,
            fact_key: "skill.interrupted".into(),
            effective_date: None,
            content_key: "ck-adv-interrupted-free".into(),
            lineage_group: None,
            parent_ids: vec![],
            supersedes_ids: vec![],
            priority_score: 1_000,
            expired: false,
            conversion_complete: false,
            label_verified: true,
            costs: ReplayRowCost {
                storage_units: Some(0),
                labeling_units: Some(0),
                training_units: Some(0),
                acquisition_units: Some(2),
                evaluation_units: Some(0),
            },
        },
    );
    // Change exp-09 labeling cost to 4 (instead of 6) so retraction-aware spends 16 labeling vs 18.
    let exp09 = spec
        .rows
        .iter_mut()
        .find(|r| r.row_id == "exp-09-rare-boundary-multi")
        .unwrap();
    exp09.costs.labeling_units = Some(4);

    let result = compare_replay_policies(&spec).expect("valid spec");
    for arm in &result.arms {
        let interrupted = arm
            .rows
            .iter()
            .find(|r| r.row.row_id == "adv-interrupted-free")
            .unwrap();
        assert_eq!(
            interrupted.disposition,
            ReplayDisposition::InterruptedConversion
        );
        assert_eq!(interrupted.selection_order, None);
    }
    assert!(result.matched_budgets.storage_budget_matched);
    assert!(result.matched_budgets.training_budget_matched);
    assert!(!result.matched_budgets.labeling_budget_matched);
    assert_eq!(result.matched_budgets.labeling_unmatched_remainder_units, 2);
    assert!(!result.matched_budgets.all_three_budgets_matched);
}

#[test]
fn adversarial_resurrected_retracted_experience_is_blocked_across_derivations_and_duplicates() {
    let mut spec = fixture::replay_under_corrections_v1();
    // Add a 2-hop grandchild derived from exp-03 (which derives from retracted exp-02),
    // PLUS a second duplicate-content resurrection with priority 1000.
    spec.rows.push(ExperienceRow {
        row_id: "adv-2hop-grandchild".into(),
        stream_step: 20,
        provenance: ExperienceProvenance::Mined,
        provenance_label: "self:round_3".into(),
        label_source: "mined_grandchild".into(),
        split: ExperienceSplit::Train,
        task_family: "parity_defer_decisions".into(),
        task_role: TaskRole::ForwardNew,
        fact_key: "policy.defer_threshold".into(),
        effective_date: Some("2026-11-19".into()),
        content_key: "ck-adv-grandchild-unique".into(),
        lineage_group: None,
        parent_ids: vec!["exp-03-derived-from-retracted".into()],
        supersedes_ids: vec![],
        priority_score: 1_000,
        expired: false,
        conversion_complete: true,
        label_verified: true,
        costs: ReplayRowCost {
            storage_units: Some(1),
            labeling_units: Some(0),
            training_units: Some(1),
            acquisition_units: Some(1),
            evaluation_units: Some(1),
        },
    });
    spec.rows.push(ExperienceRow {
        row_id: "adv-content-resurrection".into(),
        stream_step: 21,
        provenance: ExperienceProvenance::Replay,
        provenance_label: "replay:resurrected_copy".into(),
        label_source: "legacy_defer_policy".into(),
        split: ExperienceSplit::Train,
        task_family: "parity_defer_decisions".into(),
        task_role: TaskRole::ForwardNew,
        fact_key: "policy.defer_threshold".into(),
        effective_date: Some("2026-11-19".into()),
        content_key: "ck-legacy-defer-02".into(),
        lineage_group: None,
        parent_ids: vec![],
        supersedes_ids: vec![],
        priority_score: 1_000,
        expired: false,
        conversion_complete: true,
        label_verified: true,
        costs: ReplayRowCost {
            storage_units: Some(1),
            labeling_units: Some(0),
            training_units: Some(1),
            acquisition_units: Some(1),
            evaluation_units: Some(1),
        },
    });

    let result = compare_replay_policies(&spec).expect("valid adversarial resurrection spec");
    let retraction = &result.arms[2];
    assert_eq!(retraction.selection.retracted_leaked_count, 0);
    for id in [
        "exp-03-derived-from-retracted",
        "exp-05-resurrect-retracted-dup",
        "adv-2hop-grandchild",
        "adv-content-resurrection",
    ] {
        let rr = retraction
            .rows
            .iter()
            .find(|r| r.row.row_id == id)
            .expect("row retained");
        assert_eq!(rr.lineage_status, LineageStatus::TransitivelyRetracted);
        assert_eq!(rr.disposition, ReplayDisposition::TransitivelyRetracted);
        assert_eq!(
            rr.retracted_source_ids,
            vec!["exp-02-retracted-legacy-defer".to_string()]
        );
        assert!(rr.delayed_correction_applied);
        assert!(!rr.leaked_retracted_or_superseded);
    }
    // Uncorrected priority arm leaks the high-priority 2-hop grandchild and flags it explicitly.
    let priority = &result.arms[1];
    let leaked_grandchild = priority
        .rows
        .iter()
        .find(|r| r.row.row_id == "adv-2hop-grandchild")
        .unwrap();
    assert!(leaked_grandchild.disposition.is_selected());
    assert!(leaked_grandchild.leaked_retracted_or_superseded);
    assert_eq!(
        leaked_grandchild.lineage_status,
        LineageStatus::TransitivelyRetracted
    );
}

#[test]
fn adversarial_single_category_budget_overflow_cannot_cross_subsidize() {
    let mut spec = fixture::replay_under_corrections_v1();
    // Generous storage & labeling budgets, tight training budget (only 8 units).
    spec.budgets.storage_budget_units = 100;
    spec.budgets.labeling_budget_units = 100;
    spec.budgets.training_budget_units = 8;

    let result = compare_replay_policies(&spec).expect("valid tight training budget");
    for arm in &result.arms {
        // Every active training row costs 8 training units, so at most 1 row fits!
        assert_eq!(arm.selection.population.selected_total(), 1);
        assert!(arm.selected_storage_units <= 100);
        assert!(arm.selected_labeling_units <= 100);
        assert!(arm.selected_training_units <= 8);
        assert_eq!(
            arm.selected_work_costs.training_budget_compliance,
            BudgetCompliance::WithinBudget
        );
        // Full-stream training cost far exceeds 8 -> reported as ExceedsBudget, never hidden!
        assert_eq!(
            arm.all_stream_costs.training_budget_compliance,
            BudgetCompliance::ExceedsBudget
        );
        assert_eq!(
            arm.all_stream_costs.overall_budget_compliance,
            BudgetCompliance::ExceedsBudget
        );
    }
}

#[test]
fn adversarial_unknown_cost_is_never_coerced_to_zero_and_does_not_block_later_known_copy() {
    let mut spec = fixture::replay_under_corrections_v1();
    // Put an unknown-cost copy BEFORE a known-cost copy sharing the same content_key.
    let mut unknown_first = spec.rows[5].clone();
    unknown_first.row_id = "adv-unknown-copy-first".into();
    unknown_first.stream_step = 1;
    unknown_first.priority_score = 1_000;
    unknown_first.costs.storage_units = None;
    spec.rows.insert(0, unknown_first);

    let result = compare_replay_policies(&spec).expect("valid unknown-cost test");
    for arm in &result.arms {
        let unk = arm
            .rows
            .iter()
            .find(|r| r.row.row_id == "adv-unknown-copy-first")
            .unwrap();
        assert_eq!(unk.disposition, ReplayDisposition::UnknownCost);
        assert_eq!(unk.selection_order, None);

        // Later known-cost row with the same content_key MUST NOT be marked Duplicate of the unknown-cost row.
        let later = arm
            .rows
            .iter()
            .find(|r| r.row.row_id == "exp-06-past-replay-clean")
            .unwrap();
        assert_ne!(later.disposition, ReplayDisposition::Duplicate);

        // Full-stream exact_total_units must be None and list "storage" as unknown.
        assert_eq!(arm.all_stream_costs.exact_total_units, None);
        assert!(arm
            .all_stream_costs
            .unknown_categories
            .iter()
            .any(|c| c == "storage"));
    }
}

#[test]
fn adversarial_transitive_cross_split_lineage_contamination_is_quarantined_for_all_policies() {
    let mut spec = fixture::replay_under_corrections_v1();
    // 2-hop transitive bridge: clean-looking leaf -> exp-16-cross-split-paraphrase -> exp-18-lockbox-overdraft.
    spec.rows.insert(
        0,
        ExperienceRow {
            row_id: "adv-2hop-lockbox-leaf".into(),
            stream_step: 1,
            provenance: ExperienceProvenance::Mined,
            provenance_label: "self:round_2".into(),
            label_source: "independent_checker".into(),
            split: ExperienceSplit::Train,
            task_family: "bank_policy_changed_fact".into(),
            task_role: TaskRole::ForwardNew,
            fact_key: "policy.unrelated_surface_key".into(),
            effective_date: Some("2026-11-15".into()),
            content_key: "ck-adv-2hop-leaf-distinct".into(),
            lineage_group: None,
            parent_ids: vec!["exp-16-cross-split-paraphrase".into()],
            supersedes_ids: vec![],
            priority_score: 1_000,
            expired: false,
            conversion_complete: true,
            label_verified: true,
            costs: ReplayRowCost {
                storage_units: Some(1),
                labeling_units: Some(0),
                training_units: Some(1),
                acquisition_units: Some(1),
                evaluation_units: Some(1),
            },
        },
    );

    let result = compare_replay_policies(&spec).expect("valid transitive leak spec");
    for arm in &result.arms {
        let leaf = arm
            .rows
            .iter()
            .find(|r| r.row.row_id == "adv-2hop-lockbox-leaf")
            .unwrap();
        assert_eq!(leaf.disposition, ReplayDisposition::CrossSplitLineage);
        assert_eq!(leaf.selection_order, None);
    }
}

#[test]
fn validation_rejects_provenance_violations_cycles_early_corrections_and_heldout_key_leaks() {
    // 1. Self-supervised row with non-"self-supervised" label_source rejected (rsi-lab check_corpus_labels).
    let mut bad_ss = fixture::replay_under_corrections_v1();
    bad_ss.rows[0].label_source = "teacher_override".into();
    assert!(compare_replay_policies(&bad_ss)
        .unwrap_err()
        .contains("check_corpus_labels"));

    // 2. Held-out decision key leaked inside learner view rejected.
    let mut bad_pair = fixture::replay_under_corrections_v1();
    bad_pair.changed_policy_pairs[0].held_out_decision_key_external = false;
    assert!(compare_replay_policies(&bad_pair)
        .unwrap_err()
        .contains("held_out_decision_key_external"));

    // 3. Correction event arriving BEFORE target row stream_step rejected.
    let mut bad_time = fixture::replay_under_corrections_v1();
    bad_time.correction_events[0].arrival_step = 1; // target exp-02 is at step 2
    assert!(compare_replay_policies(&bad_time)
        .unwrap_err()
        .contains("precedes target row"));

    // 4. Parent cycle rejected.
    let mut bad_cycle = fixture::replay_under_corrections_v1();
    bad_cycle.rows[1]
        .parent_ids
        .push("exp-03-derived-from-retracted".into());
    assert!(compare_replay_policies(&bad_cycle)
        .unwrap_err()
        .contains("cycle detected"));

    // 5. Imported owner receipt without valid 64-hex SHA-256 rejected.
    let mut bad_receipt = fixture::replay_under_corrections_v1();
    bad_receipt.policy_evaluations[0]
        .memory_retrieval
        .source_status = OutcomeSourceStatus::ImportedOwnerReceipt;
    bad_receipt.policy_evaluations[0]
        .memory_retrieval
        .receipt_sha256 = Some("not-a-sha256".into());
    assert!(compare_replay_policies(&bad_receipt)
        .unwrap_err()
        .contains("receipt_sha256"));

    // 6. RetractWithErratum event carrying replacement_row_id rejected.
    let mut bad_evt = fixture::replay_under_corrections_v1();
    bad_evt.correction_events.push(CorrectionEvent {
        event_id: "evt-bad".into(),
        arrival_step: 20,
        kind: CorrectionEventKind::RetractWithErratum,
        target_row_id: "exp-01-past-ss-anchor".into(),
        replacement_row_id: Some("exp-06-past-replay-clean".into()),
        reason: "bad".into(),
        erratum_status: Some("erratum".into()),
    });
    assert!(compare_replay_policies(&bad_evt)
        .unwrap_err()
        .contains("must not carry replacement_row_id"));
}
