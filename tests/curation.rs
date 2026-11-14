use std::collections::{BTreeMap, BTreeSet};

use data_lab::{
    compare, curate, fixture, validate, ArmResult, Disposition, Policy, Record, Scenario, Split,
};

fn check_accounting(scenario: &Scenario, result: &ArmResult) {
    let p = &result.population;
    assert_eq!(p.total, scenario.records.len());
    assert_eq!(
        p.total,
        p.selected
            + p.budget_excluded
            + p.held_out
            + p.split_quarantined
            + p.duplicate
            + p.unknown_cost
    );
    assert_eq!(result.eligible_records, p.selected + p.budget_excluded);
    assert_eq!(result.rows.len(), scenario.records.len());
    assert_eq!(
        result.charged_units + result.remaining_units,
        scenario.budget_units
    );
    let mut charged = 0;
    let mut content = BTreeSet::new();
    let mut selected_domains = BTreeSet::new();
    let mut ranks = BTreeSet::new();
    for (row, input) in result.rows.iter().zip(&scenario.records) {
        assert_eq!(&row.record, input);
        if row.disposition == Disposition::Selected {
            assert_eq!(input.split, Split::Train);
            assert_eq!(input.label_cost_units, Some(row.charged_units));
            assert!(content.insert(&input.content_key));
            selected_domains.insert(&input.domain);
            ranks.insert(row.selection_order.unwrap());
            charged += row.charged_units;
            // Independently walk the equivalence closure without union-find.
            let mut connected: BTreeSet<_> = BTreeSet::from([input.id.as_str()]);
            loop {
                let old = connected.clone();
                for a in &scenario.records {
                    for b in &scenario.records {
                        if old.contains(a.id.as_str())
                            && (a.family == b.family || a.content_key == b.content_key)
                        {
                            connected.insert(&b.id);
                        }
                    }
                }
                if connected == old {
                    break;
                }
            }
            assert!(!scenario
                .records
                .iter()
                .any(|r| connected.contains(r.id.as_str()) && r.split != Split::Train));
        } else {
            assert_eq!(row.charged_units, 0);
            assert_eq!(row.selection_order, None);
        }
        if row.disposition == Disposition::Duplicate {
            let canonical = result
                .rows
                .iter()
                .find(|r| Some(&r.record.id) == row.duplicate_of.as_ref())
                .unwrap();
            assert_eq!(canonical.record.content_key, input.content_key);
            assert!(matches!(
                canonical.disposition,
                Disposition::Selected | Disposition::BudgetExcluded
            ));
        }
    }
    assert_eq!(charged, result.charged_units);
    assert_eq!(ranks, (1..=p.selected).collect());
    assert_eq!(selected_domains.len(), result.selected_domains);
    assert_eq!(
        result
            .domains
            .iter()
            .map(|d| d.eligible_records)
            .sum::<usize>(),
        result.eligible_records
    );
    assert_eq!(
        result
            .domains
            .iter()
            .map(|d| d.selected_records)
            .sum::<usize>(),
        p.selected
    );
    assert_eq!(
        result.domains.iter().map(|d| d.charged_units).sum::<u64>(),
        charged
    );
}

#[test]
fn matched_budget_changes_coverage_without_inventing_learning_outcomes() {
    let scenario = fixture::curation();
    let results = compare(&scenario).unwrap();
    for result in &results {
        check_accounting(&scenario, result);
        assert_eq!(result.population.total, 14);
        assert_eq!(result.eligible_records, 8);
        assert_eq!(result.population.selected, 3);
        assert_eq!(result.population.budget_excluded, 5);
        assert_eq!(result.population.held_out, 2);
        assert_eq!(result.population.split_quarantined, 2);
        assert_eq!(result.population.duplicate, 1);
        assert_eq!(result.population.unknown_cost, 1);
        assert_eq!((result.charged_units, result.remaining_units), (6, 0));
        assert_eq!(result.domains.len(), 3);
    }
    assert_eq!(results[0].selected_domains, 1);
    assert_eq!(results[1].selected_domains, 3);
}

#[test]
fn transitive_family_content_chain_is_quarantined_even_when_holdout_is_last() {
    let records = [
        ("a", "family-a", "content-x", Split::Train),
        ("bridge", "family-b", "content-x", Split::Train),
        ("descendant", "family-b", "content-y", Split::Train),
        ("held-out", "family-c", "content-y", Split::Test),
    ]
    .into_iter()
    .map(|(id, family, content_key, split)| Record {
        id: id.into(),
        domain: "domain".into(),
        family: family.into(),
        content_key: content_key.into(),
        split,
        label_cost_units: Some(1),
    })
    .collect();
    let scenario = Scenario {
        id: "transitive".into(),
        budget_units: 10,
        records,
    };
    for result in compare(&scenario).unwrap() {
        check_accounting(&scenario, &result);
        assert_eq!(result.population.split_quarantined, 3);
        assert_eq!(result.population.held_out, 1);
        assert_eq!(result.eligible_records, 0);
        assert_eq!(result.selected_domains, 0);
        assert!(result.rows.iter().all(|r| r.component_id == "a"));
    }
}

#[test]
fn unknown_cost_copy_cannot_block_a_later_known_cost_representative() {
    let mut scenario = fixture::curation();
    scenario.records.truncate(4);
    scenario.records[0].label_cost_units = None;
    let key = scenario.records[0].content_key.clone();
    scenario.records[1].content_key = key.clone();
    scenario.records[3].content_key = key;
    scenario.budget_units = 4;
    for result in compare(&scenario).unwrap() {
        check_accounting(&scenario, &result);
        assert_eq!(result.rows[0].disposition, Disposition::UnknownCost);
        assert_eq!(result.rows[1].disposition, Disposition::Selected);
        assert_eq!(result.rows[3].disposition, Disposition::Duplicate);
        assert_eq!(result.rows[3].duplicate_of.as_deref(), Some("algebra-2"));
        assert_eq!(result.population.selected, 2);
    }
}

#[test]
fn zero_budget_accepts_only_explicitly_free_records_not_unknown_costs() {
    let mut scenario = fixture::curation();
    scenario.records.truncate(3);
    scenario.budget_units = 0;
    scenario.records[0].label_cost_units = None;
    scenario.records[1].label_cost_units = Some(0);
    scenario.records[2].label_cost_units = Some(1);
    for result in compare(&scenario).unwrap() {
        check_accounting(&scenario, &result);
        assert_eq!(result.population.selected, 1);
        assert_eq!(result.rows[1].disposition, Disposition::Selected);
        assert_eq!(result.charged_units, 0);
        assert_eq!(result.population.unknown_cost, 1);
        assert_eq!(result.population.budget_excluded, 1);
    }
}

#[test]
fn unaffordable_rows_are_retained_and_do_not_block_affordable_rows() {
    let mut scenario = fixture::curation();
    scenario.records.truncate(3);
    scenario.budget_units = 3;
    for (record, cost) in scenario.records.iter_mut().zip([9, 1, 2]) {
        record.domain = record.id.clone();
        record.label_cost_units = Some(cost);
    }
    for result in compare(&scenario).unwrap() {
        check_accounting(&scenario, &result);
        assert_eq!(result.rows[0].disposition, Disposition::BudgetExcluded);
        assert_eq!(result.population.selected, 2);
        assert_eq!(result.selected_domains, 2);
        assert_eq!(result.charged_units, 3);
    }
}

#[test]
fn results_are_repeatable_and_holdout_cost_or_domain_does_not_rank_training() {
    let scenario = fixture::curation();
    let baseline = compare(&scenario).unwrap();
    assert_eq!(baseline, compare(&scenario).unwrap());
    let mut changed = scenario.clone();
    for record in changed
        .records
        .iter_mut()
        .filter(|r| r.split != Split::Train)
    {
        record.label_cost_units = Some(0);
        record.domain = "unseen-holdout-domain".into();
    }
    for (original, result) in baseline.iter().zip(compare(&changed).unwrap()) {
        check_accounting(&changed, &result);
        let selected = |arm: &ArmResult| {
            arm.rows
                .iter()
                .filter(|r| r.disposition == Disposition::Selected)
                .map(|r| (r.record.id.clone(), r.selection_order))
                .collect::<BTreeMap<_, _>>()
        };
        assert_eq!(selected(original), selected(&result));
        assert_eq!(original.domains, result.domains);
    }
}

#[test]
fn malformed_or_unbounded_inputs_fail_before_selection() {
    let base = fixture::curation();
    let mut bad = base.clone();
    bad.records[1].id = bad.records[0].id.clone();
    assert!(compare(&bad).is_err());
    bad = base.clone();
    bad.records.clear();
    assert!(validate(&bad).is_err());
    bad = base.clone();
    bad.records[0].family.clear();
    assert!(validate(&bad).is_err());
    bad = base.clone();
    bad.records[0].label_cost_units = Some(1_000_001);
    assert!(validate(&bad).is_err());
    bad = base.clone();
    bad.budget_units = 1_000_001;
    assert!(validate(&bad).is_err());
    bad = base;
    bad.records.resize(257, bad.records[0].clone());
    assert!(curate(&bad, Policy::InputOrder).is_err());
}
