//! Pure, bounded corpus selection. No file, clock, network or learner effects.

use std::collections::{BTreeMap, BTreeSet};

pub mod cohorts;
pub mod cost_accounting;
pub mod curation_derivation;
pub mod drifting_distillation;
pub mod egglog_augment;
pub mod equivalence;
pub mod fixture;
pub mod fixture_batch2;
pub mod fixture_batch3;
pub mod fixture_batch4;
pub mod frontier_novelty;
pub mod hris_ontology;
pub mod jev_decisions;
pub mod json;
pub mod learner_cohorts;
pub mod marin_mochi;
pub mod multigen_lineage;
pub mod noble_sft_hygiene;
pub mod noble_ssa_nwsp;
pub mod ontoaxiom;
pub mod replay;
pub mod repo_survey;
pub mod rollout_calibrated_chaining;
pub mod rsi_import;
pub mod rsi_splits;
pub mod selfplay_pretraining;
pub mod sha256;
pub mod ssr_qualification;
pub mod star_rtj;
pub mod tagging_passes;
pub mod theta_delta_lineage;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Train,
    Validation,
    Test,
}

impl Split {
    pub fn name(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Validation => "validation",
            Self::Test => "test",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    pub id: String,
    pub domain: String,
    /// Administrative root-family identity, not a content hash.
    pub family: String,
    /// Authored exact-content equivalence key; no text similarity is inferred.
    pub content_key: String,
    pub split: Split,
    /// Authored labeling units, not measured time or currency. None is unknown.
    pub label_cost_units: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scenario {
    pub id: String,
    pub budget_units: u64,
    pub records: Vec<Record>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    InputOrder,
    DomainBalanced,
}

impl Policy {
    pub fn name(self) -> &'static str {
        match self {
            Self::InputOrder => "input-order",
            Self::DomainBalanced => "domain-balanced",
        }
    }

    pub fn all() -> [Self; 2] {
        [Self::InputOrder, Self::DomainBalanced]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Disposition {
    Selected,
    BudgetExcluded,
    HeldOut,
    SplitQuarantine,
    Duplicate,
    UnknownCost,
}

impl Disposition {
    pub fn name(self) -> &'static str {
        match self {
            Self::Selected => "selected",
            Self::BudgetExcluded => "budget-excluded",
            Self::HeldOut => "held-out",
            Self::SplitQuarantine => "cross-split-lineage",
            Self::Duplicate => "duplicate",
            Self::UnknownCost => "unknown-cost",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowResult {
    pub record: Record,
    pub component_id: String,
    pub disposition: Disposition,
    pub duplicate_of: Option<String>,
    /// One-based order of selection. Absent for every excluded record.
    pub selection_order: Option<usize>,
    pub charged_units: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomainResult {
    pub domain: String,
    pub eligible_records: usize,
    pub selected_records: usize,
    pub charged_units: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Population {
    pub total: usize,
    pub selected: usize,
    pub budget_excluded: usize,
    pub held_out: usize,
    pub split_quarantined: usize,
    pub duplicate: usize,
    pub unknown_cost: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArmResult {
    pub policy: Policy,
    pub population: Population,
    pub eligible_records: usize,
    pub selected_domains: usize,
    pub charged_units: u64,
    pub remaining_units: u64,
    /// Only domains having at least one eligible canonical training record.
    pub domains: Vec<DomainResult>,
    pub rows: Vec<RowResult>,
}

fn bounded(value: &str) -> bool {
    !value.is_empty() && value.len() <= 128
}

pub fn validate(scenario: &Scenario) -> Result<(), String> {
    if !bounded(&scenario.id) || scenario.records.is_empty() || scenario.records.len() > 256 {
        return Err("scenario needs a bounded ID and 1..=256 records".into());
    }
    if scenario.budget_units > 1_000_000 {
        return Err("budget exceeds 1000000 labeling units".into());
    }
    let mut ids = BTreeSet::new();
    for record in &scenario.records {
        if [
            &record.id,
            &record.domain,
            &record.family,
            &record.content_key,
        ]
        .into_iter()
        .any(|value| !bounded(value))
            || !ids.insert(&record.id)
        {
            return Err("record fields must be bounded and nonempty; record IDs unique".into());
        }
        if record.label_cost_units.is_some_and(|cost| cost > 1_000_000) {
            return Err("record labeling cost exceeds 1000000 units".into());
        }
    }
    Ok(())
}

fn root(parents: &[usize], mut index: usize) -> usize {
    while parents[index] != index {
        index = parents[index];
    }
    index
}

/// Join equal family OR content keys transitively before eligibility decisions.
/// Split metadata is used only for exclusion; no held-out label/outcome exists.
fn components(records: &[Record]) -> Vec<usize> {
    let mut parents: Vec<_> = (0..records.len()).collect();
    for (i, record) in records.iter().enumerate() {
        for (j, other) in records.iter().enumerate().take(i) {
            if record.family == other.family || record.content_key == other.content_key {
                let a = root(&parents, i);
                let b = root(&parents, j);
                parents[a.max(b)] = a.min(b);
            }
        }
    }
    (0..records.len()).map(|i| root(&parents, i)).collect()
}

pub fn compare(scenario: &Scenario) -> Result<Vec<ArmResult>, String> {
    validate(scenario)?;
    Policy::all()
        .into_iter()
        .map(|policy| curate(scenario, policy))
        .collect()
}

/// Both arms share exclusion, canonicalization, costs and a single budget.
/// Policies only rank eligible canonical training records with known costs.
pub fn curate(scenario: &Scenario, policy: Policy) -> Result<ArmResult, String> {
    validate(scenario)?;
    let component = components(&scenario.records);
    let held_out: BTreeSet<_> = scenario
        .records
        .iter()
        .enumerate()
        .filter(|(_, r)| r.split != Split::Train)
        .map(|(i, _)| component[i])
        .collect();
    let mut first_eligible: BTreeMap<&str, usize> = BTreeMap::new();
    let mut eligible = Vec::new();
    let mut rows = Vec::new();
    for (index, record) in scenario.records.iter().enumerate() {
        let mut duplicate_of = None;
        let disposition = if record.split != Split::Train {
            Disposition::HeldOut
        } else if held_out.contains(&component[index]) {
            Disposition::SplitQuarantine
        } else if record.label_cost_units.is_none() {
            Disposition::UnknownCost
        } else if let Some(&canonical) = first_eligible.get(record.content_key.as_str()) {
            duplicate_of = Some(scenario.records[canonical].id.clone());
            Disposition::Duplicate
        } else {
            first_eligible.insert(&record.content_key, index);
            eligible.push(index);
            Disposition::BudgetExcluded
        };
        rows.push(RowResult {
            record: record.clone(),
            component_id: scenario.records[component[index]].id.clone(),
            disposition,
            duplicate_of,
            selection_order: None,
            charged_units: 0,
        });
    }
    let mut selected_by_domain: BTreeMap<&str, usize> = BTreeMap::new();
    let mut remaining = scenario.budget_units;
    let mut order = 0;
    loop {
        let next = eligible
            .iter()
            .copied()
            .filter(|&i| {
                rows[i].disposition == Disposition::BudgetExcluded
                    && rows[i].record.label_cost_units.expect("eligible cost") <= remaining
            })
            .min_by_key(|&i| {
                let count = match policy {
                    Policy::InputOrder => 0,
                    Policy::DomainBalanced => *selected_by_domain
                        .get(scenario.records[i].domain.as_str())
                        .unwrap_or(&0),
                };
                (count, i)
            });
        let Some(index) = next else {
            break;
        };
        let row = &mut rows[index];
        let cost = row.record.label_cost_units.expect("eligible cost");
        remaining -= cost;
        order += 1;
        row.disposition = Disposition::Selected;
        row.selection_order = Some(order);
        row.charged_units = cost;
        *selected_by_domain
            .entry(&scenario.records[index].domain)
            .or_default() += 1;
    }
    let mut population = Population::default();
    for row in &rows {
        population.total += 1;
        match row.disposition {
            Disposition::Selected => population.selected += 1,
            Disposition::BudgetExcluded => population.budget_excluded += 1,
            Disposition::HeldOut => population.held_out += 1,
            Disposition::SplitQuarantine => population.split_quarantined += 1,
            Disposition::Duplicate => population.duplicate += 1,
            Disposition::UnknownCost => population.unknown_cost += 1,
        }
    }
    let domain_names: BTreeSet<_> = eligible
        .iter()
        .map(|&i| scenario.records[i].domain.clone())
        .collect();
    let domains = domain_names
        .into_iter()
        .map(|domain| {
            let selected: Vec<_> = rows
                .iter()
                .filter(|r| r.record.domain == domain && r.disposition == Disposition::Selected)
                .collect();
            DomainResult {
                eligible_records: eligible
                    .iter()
                    .filter(|&&i| scenario.records[i].domain == domain)
                    .count(),
                selected_records: selected.len(),
                charged_units: selected.iter().map(|r| r.charged_units).sum(),
                domain,
            }
        })
        .collect();
    Ok(ArmResult {
        policy,
        population,
        eligible_records: eligible.len(),
        selected_domains: selected_by_domain.len(),
        charged_units: scenario.budget_units - remaining,
        remaining_units: remaining,
        domains,
        rows,
    })
}
