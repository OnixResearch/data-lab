//! Pure, bounded multi-cohort curation comparison across distinct learner and
//! domain cohorts under strictly matched budgets (`#2`).
//!
//! No filesystem, clock, network, or learner execution effects. Freezes input
//! demand, train/validation/test lineage, learner/model/toolchain/checker
//! revisions, and preregistered thresholds; enforces common administrative-only
//! transitive split quarantine; matches acquisition/generation/labeling/
//! filtering/training budgets across arms; prevents incomplete-cost arms from
//! winning by omission; and reports per-cohort gains, losses, ties, failures,
//! timeouts, unverified/unknown outcomes, and retention checks separately.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;

use crate::cohorts::{OutcomeSourceStatus, RatioMetric};
use crate::json::{
    as_object, fmt_opt_i64, fmt_opt_u64, opt_quoted, opt_str, opt_u64, parse_json, quoted,
    reject_unknown_keys, req_array, req_bool, req_object, req_str, req_u64, JsonObject, JsonValue,
};
use crate::rsi_splits::is_sha256_hex;

pub const LEARNER_COHORT_INPUT_SCHEMA: &str = "data-lab.learner-cohort-comparison-input.v1";
pub const LEARNER_COHORT_REPORT_SCHEMA: &str = "data-lab.learner-cohort-comparison.v1";
pub const MAX_COHORTS: usize = 16;
pub const MAX_CANDIDATES_PER_COHORT: usize = 256;
pub const MAX_ARMS_PER_COHORT: usize = 8;
pub const MAX_RUNS_PER_ARM: usize = 16;
pub const MAX_EXPOSURE_ENTRIES: usize = 16;
pub const MAX_FIELD_BYTES: usize = 128;
pub const MAX_COST_UNITS: u64 = 1_000_000;
pub const MAX_BUDGET_UNITS: u64 = 10_000_000;
pub const MAX_TASKS_PER_RUN: u64 = 1_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TransferScope {
    WithinDomain,
    CrossDomain,
    CrossLearner,
}

impl TransferScope {
    pub fn name(self) -> &'static str {
        match self {
            Self::WithinDomain => "within_domain",
            Self::CrossDomain => "cross_domain",
            Self::CrossLearner => "cross_learner",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "within_domain" => Ok(Self::WithinDomain),
            "cross_domain" => Ok(Self::CrossDomain),
            "cross_learner" => Ok(Self::CrossLearner),
            _ => Err(format!(
                "invalid transfer_scope {value:?}; expected within_domain, cross_domain, or cross_learner"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CandidateSplit {
    Train,
    Validation,
    Test,
    Lockbox,
}

impl CandidateSplit {
    pub fn name(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Validation => "validation",
            Self::Test => "test",
            Self::Lockbox => "lockbox",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "train" => Ok(Self::Train),
            "validation" => Ok(Self::Validation),
            "test" => Ok(Self::Test),
            "lockbox" => Ok(Self::Lockbox),
            _ => Err(format!(
                "invalid split {value:?}; expected train, validation, test, or lockbox"
            )),
        }
    }

    pub fn is_held_out(self) -> bool {
        self != Self::Train
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CurationArmKind {
    InputOrderBaseline,
    NoChangeControl,
    DomainBalancedCurated,
}

impl CurationArmKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::InputOrderBaseline => "input-order-baseline",
            Self::NoChangeControl => "no-change-control",
            Self::DomainBalancedCurated => "domain-balanced-curated",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "input-order-baseline" => Ok(Self::InputOrderBaseline),
            "no-change-control" => Ok(Self::NoChangeControl),
            "domain-balanced-curated" => Ok(Self::DomainBalancedCurated),
            _ => Err(format!(
                "invalid arm kind {value:?}; expected input-order-baseline, no-change-control, or domain-balanced-curated"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RunOrdering {
    Forward,
    CounterbalancedReverse,
}

impl RunOrdering {
    pub fn name(self) -> &'static str {
        match self {
            Self::Forward => "forward",
            Self::CounterbalancedReverse => "counterbalanced_reverse",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "forward" => Ok(Self::Forward),
            "counterbalanced_reverse" => Ok(Self::CounterbalancedReverse),
            _ => Err(format!(
                "invalid ordering {value:?}; expected forward or counterbalanced_reverse"
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreregisteredThresholds {
    pub min_practical_gain_bps: i64,
    pub max_regression_bps: i64,
    pub min_positive_runs: usize,
    pub min_known_cost_coverage_bps: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchedBudgets {
    pub acquisition_units: u64,
    pub generation_units: u64,
    pub labeling_units: u64,
    pub filtering_units: u64,
    pub training_units: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateCosts {
    pub acquisition_units: Option<u64>,
    pub generation_units: Option<u64>,
    pub labeling_units: Option<u64>,
    pub filtering_units: Option<u64>,
    pub training_units: Option<u64>,
}

impl CandidateCosts {
    pub fn is_complete(&self) -> bool {
        self.acquisition_units.is_some()
            && self.generation_units.is_some()
            && self.labeling_units.is_some()
            && self.filtering_units.is_some()
            && self.training_units.is_some()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CohortCandidate {
    pub record_id: String,
    pub subdomain: String,
    pub family: String,
    pub content_key: String,
    pub split: CandidateSplit,
    pub exposure_history: Vec<String>,
    pub costs: CandidateCosts,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairedRunReceipt {
    pub run_id: String,
    pub seed: u64,
    pub ordering: RunOrdering,
    pub learner_sha256: String,
    pub selected_corpus_sha256: String,
    pub checker_sha256: String,
    pub outcome_source: OutcomeSourceStatus,
    pub receipt_sha256: Option<String>,
    pub planned_tasks: u64,
    pub observed_tasks: u64,
    pub passed: u64,
    pub failed: u64,
    pub timeouts: u64,
    pub unverified_unknown: u64,
    pub paired_gains: u64,
    pub paired_losses: u64,
    pub paired_ties_both_pass: u64,
    pub paired_ties_both_fail: u64,
    pub paired_unknown_or_timeout: u64,
    pub retention_evaluated: u64,
    pub retention_passed: u64,
    pub retention_losses: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CohortArmSpec {
    pub arm_id: String,
    pub arm_kind: CurationArmKind,
    pub declared_budgets: MatchedBudgets,
    pub realized_acquisition_units: Option<u64>,
    pub realized_generation_units: Option<u64>,
    pub realized_labeling_units: Option<u64>,
    pub realized_filtering_units: Option<u64>,
    pub realized_training_units: Option<u64>,
    pub realized_evaluation_units: Option<u64>,
    pub runs: Vec<PairedRunReceipt>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LearnerCohortSpec {
    pub cohort_id: String,
    pub learner_id: String,
    pub domain_id: String,
    pub task_family: String,
    pub transfer_scope: TransferScope,
    pub learner_owner_repo: String,
    pub learner_revision: String,
    pub model_revision: String,
    pub toolchain_revision: String,
    pub checker_id: String,
    pub checker_revision: String,
    pub untouched_task_family: bool,
    pub candidates: Vec<CohortCandidate>,
    pub arms: Vec<CohortArmSpec>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LearnerCohortComparisonSpec {
    pub experiment_id: String,
    pub source_demand_sha256: String,
    pub train_val_test_lineage_sha256: String,
    pub cost_basis: String,
    pub thresholds: PreregisteredThresholds,
    pub cohorts: Vec<LearnerCohortSpec>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CohortVerdict {
    Gain,
    Regression,
    NoChange,
    ZeroSuccess,
    InconclusiveIncompleteCost,
    Inconclusive,
}

impl CohortVerdict {
    pub fn name(self) -> &'static str {
        match self {
            Self::Gain => "gain",
            Self::Regression => "regression",
            Self::NoChange => "no_change",
            Self::ZeroSuccess => "zero_success",
            Self::InconclusiveIncompleteCost => "inconclusive_incomplete_cost",
            Self::Inconclusive => "inconclusive",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BudgetLedger {
    pub matched_to_cohort_ceiling: bool,
    pub cost_complete: bool,
    pub known_budget_categories: usize,
    pub total_budget_categories: usize,
    pub known_cost_coverage_bps: u64,
    pub remaining_acquisition: Option<i64>,
    pub remaining_generation: Option<i64>,
    pub remaining_labeling: Option<i64>,
    pub remaining_filtering: Option<i64>,
    pub remaining_training: Option<i64>,
    pub evaluation_units: Option<u64>,
    pub exceeds_any_ceiling: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExplanatorySelectionStats {
    pub total_candidates: usize,
    pub held_out_excluded: usize,
    pub cross_split_quarantined: usize,
    pub duplicate_excluded: usize,
    pub unknown_cost_excluded: usize,
    pub eligible_train_candidates: usize,
    pub selected_candidates: usize,
    pub selected_subdomains: usize,
    pub eligible_subdomains: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CohortArmReport {
    pub arm_id: String,
    pub arm_kind: CurationArmKind,
    pub selection_explanatory: ExplanatorySelectionStats,
    pub budget_ledger: BudgetLedger,
    pub run_count: usize,
    pub counterbalanced_runs: usize,
    pub planned_tasks_total: u64,
    pub observed_tasks_total: u64,
    pub missing_tasks_total: u64,
    pub passed_total: u64,
    pub failed_total: u64,
    pub timeouts_total: u64,
    pub unverified_unknown_total: u64,
    pub paired_gains_total: u64,
    pub paired_losses_total: u64,
    pub paired_ties_both_pass_total: u64,
    pub paired_ties_both_fail_total: u64,
    pub paired_unknown_or_timeout_total: u64,
    pub positive_net_gain_runs: usize,
    pub net_paired_delta_bps: Option<i64>,
    pub pass_rate: RatioMetric,
    pub retention_evaluated_total: u64,
    pub retention_passed_total: u64,
    pub retention_losses_total: u64,
    pub retention_regression_bps: Option<i64>,
    pub verdict: CohortVerdict,
    pub verdict_reason: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LearnerCohortReport {
    pub cohort_id: String,
    pub learner_id: String,
    pub domain_id: String,
    pub task_family: String,
    pub transfer_scope: TransferScope,
    pub learner_owner_repo: String,
    pub learner_revision: String,
    pub model_revision: String,
    pub toolchain_revision: String,
    pub checker_id: String,
    pub checker_revision: String,
    pub untouched_task_family: bool,
    pub budgets_matched_across_arms: bool,
    pub arms: Vec<CohortArmReport>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LearnerCohortComparisonResult {
    pub experiment_id: String,
    pub source_demand_sha256: String,
    pub train_val_test_lineage_sha256: String,
    pub cost_basis: String,
    pub thresholds: PreregisteredThresholds,
    pub distinct_learner_domain_pairs: usize,
    pub cohort_reports: Vec<LearnerCohortReport>,
}

fn bounded(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_FIELD_BYTES
}

fn root(parents: &[usize], mut idx: usize) -> usize {
    while parents[idx] != idx {
        idx = parents[idx];
    }
    idx
}

fn simulate_selection_explanatory(
    candidates: &[CohortCandidate],
    arm_kind: CurationArmKind,
    budgets: &MatchedBudgets,
) -> ExplanatorySelectionStats {
    let mut parents: Vec<usize> = (0..candidates.len()).collect();
    for (i, a) in candidates.iter().enumerate() {
        for (j, b) in candidates.iter().enumerate().take(i) {
            if a.family == b.family || a.content_key == b.content_key {
                let ra = root(&parents, i);
                let rb = root(&parents, j);
                parents[ra.max(rb)] = ra.min(rb);
            }
        }
    }
    let comps: Vec<usize> = (0..candidates.len()).map(|i| root(&parents, i)).collect();
    let held_out_comps: BTreeSet<usize> = candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| c.split.is_held_out())
        .map(|(i, _)| comps[i])
        .collect();

    let mut held_out_excluded = 0usize;
    let mut cross_split_quarantined = 0usize;
    let mut duplicate_excluded = 0usize;
    let mut unknown_cost_excluded = 0usize;
    let mut seen_content: BTreeSet<&str> = BTreeSet::new();
    let mut eligible: Vec<usize> = Vec::new();

    for (idx, c) in candidates.iter().enumerate() {
        if c.split.is_held_out() {
            held_out_excluded += 1;
        } else if held_out_comps.contains(&comps[idx]) {
            cross_split_quarantined += 1;
        } else if !c.costs.is_complete() {
            unknown_cost_excluded += 1;
        } else if !seen_content.insert(c.content_key.as_str()) {
            duplicate_excluded += 1;
        } else {
            eligible.push(idx);
        }
    }

    let eligible_subdomains: BTreeSet<&str> = eligible
        .iter()
        .map(|&i| candidates[i].subdomain.as_str())
        .collect();

    let mut rem_acq = budgets.acquisition_units;
    let mut rem_gen = budgets.generation_units;
    let mut rem_lab = budgets.labeling_units;
    let mut rem_flt = budgets.filtering_units;
    let mut rem_trn = budgets.training_units;
    let mut chosen = vec![false; candidates.len()];
    let mut selected_by_sub: BTreeMap<&str, usize> = BTreeMap::new();
    let mut selected_candidates = 0usize;

    loop {
        let next = eligible
            .iter()
            .copied()
            .filter(|&i| {
                if chosen[i] {
                    return false;
                }
                let cc = &candidates[i].costs;
                cc.acquisition_units.unwrap_or(u64::MAX) <= rem_acq
                    && cc.generation_units.unwrap_or(u64::MAX) <= rem_gen
                    && cc.labeling_units.unwrap_or(u64::MAX) <= rem_lab
                    && cc.filtering_units.unwrap_or(u64::MAX) <= rem_flt
                    && cc.training_units.unwrap_or(u64::MAX) <= rem_trn
            })
            .min_by_key(|&i| {
                let sub_count = match arm_kind {
                    CurationArmKind::InputOrderBaseline | CurationArmKind::NoChangeControl => 0,
                    CurationArmKind::DomainBalancedCurated => *selected_by_sub
                        .get(candidates[i].subdomain.as_str())
                        .unwrap_or(&0),
                };
                (sub_count, i)
            });
        let Some(idx) = next else {
            break;
        };
        chosen[idx] = true;
        let cc = &candidates[idx].costs;
        rem_acq -= cc.acquisition_units.expect("complete");
        rem_gen -= cc.generation_units.expect("complete");
        rem_lab -= cc.labeling_units.expect("complete");
        rem_flt -= cc.filtering_units.expect("complete");
        rem_trn -= cc.training_units.expect("complete");
        selected_candidates += 1;
        *selected_by_sub
            .entry(candidates[idx].subdomain.as_str())
            .or_default() += 1;
    }

    ExplanatorySelectionStats {
        total_candidates: candidates.len(),
        held_out_excluded,
        cross_split_quarantined,
        duplicate_excluded,
        unknown_cost_excluded,
        eligible_train_candidates: eligible.len(),
        selected_candidates,
        selected_subdomains: selected_by_sub.len(),
        eligible_subdomains: eligible_subdomains.len(),
    }
}

pub fn validate_learner_cohort_comparison(
    spec: &LearnerCohortComparisonSpec,
) -> Result<(), String> {
    if !bounded(&spec.experiment_id) || !bounded(&spec.cost_basis) {
        return Err("experiment_id and cost_basis must be non-empty and <= 128 bytes".into());
    }
    if !is_sha256_hex(&spec.source_demand_sha256)
        || !is_sha256_hex(&spec.train_val_test_lineage_sha256)
    {
        return Err("frozen demand/lineage SHA-256 digests must be 64 lowercase hex chars".into());
    }
    if !(0..=10_000).contains(&spec.thresholds.min_practical_gain_bps)
        || !(0..=10_000).contains(&spec.thresholds.max_regression_bps)
        || spec.thresholds.min_known_cost_coverage_bps > 10_000
        || spec.thresholds.min_positive_runs == 0
        || spec.thresholds.min_positive_runs > MAX_RUNS_PER_ARM
    {
        return Err("invalid preregistered_thresholds".into());
    }
    if spec.cohorts.len() < 2 || spec.cohorts.len() > MAX_COHORTS {
        return Err(format!(
            "comparison requires 2..={MAX_COHORTS} distinct learner/domain cohorts"
        ));
    }

    let mut seen_cohort_ids = BTreeSet::new();
    let mut distinct_pairs = BTreeSet::new();
    for cohort in &spec.cohorts {
        if !bounded(&cohort.cohort_id)
            || !bounded(&cohort.learner_id)
            || !bounded(&cohort.domain_id)
            || !bounded(&cohort.task_family)
            || !bounded(&cohort.learner_owner_repo)
            || !bounded(&cohort.learner_revision)
            || !bounded(&cohort.model_revision)
            || !bounded(&cohort.toolchain_revision)
            || !bounded(&cohort.checker_id)
            || !bounded(&cohort.checker_revision)
        {
            return Err(format!(
                "cohort {:?} has empty or oversized metadata field",
                cohort.cohort_id
            ));
        }
        if !seen_cohort_ids.insert(cohort.cohort_id.as_str()) {
            return Err(format!("duplicate cohort_id {:?}", cohort.cohort_id));
        }
        distinct_pairs.insert((cohort.learner_id.as_str(), cohort.domain_id.as_str()));
        if cohort.candidates.is_empty() || cohort.candidates.len() > MAX_CANDIDATES_PER_COHORT {
            return Err(format!(
                "cohort {:?} requires 1..={MAX_CANDIDATES_PER_COHORT} candidates",
                cohort.cohort_id
            ));
        }
        let mut seen_cand_ids = BTreeSet::new();
        for c in &cohort.candidates {
            if !bounded(&c.record_id)
                || !bounded(&c.subdomain)
                || !bounded(&c.family)
                || !bounded(&c.content_key)
                || !seen_cand_ids.insert(c.record_id.as_str())
            {
                return Err(format!(
                    "cohort {:?} candidate {:?} has invalid or duplicate ID/fields",
                    cohort.cohort_id, c.record_id
                ));
            }
            if c.exposure_history.len() > MAX_EXPOSURE_ENTRIES
                || c.exposure_history.iter().any(|e| !bounded(e))
            {
                return Err(format!(
                    "cohort {:?} candidate {:?} has invalid exposure_history",
                    cohort.cohort_id, c.record_id
                ));
            }
            for cost in [
                c.costs.acquisition_units,
                c.costs.generation_units,
                c.costs.labeling_units,
                c.costs.filtering_units,
                c.costs.training_units,
            ]
            .into_iter()
            .flatten()
            {
                if cost > MAX_COST_UNITS {
                    return Err(format!(
                        "cohort {:?} candidate {:?} cost exceeds {MAX_COST_UNITS}",
                        cohort.cohort_id, c.record_id
                    ));
                }
            }
        }
        if cohort.arms.len() < 2 || cohort.arms.len() > MAX_ARMS_PER_COHORT {
            return Err(format!(
                "cohort {:?} requires 2..={MAX_ARMS_PER_COHORT} curation arms",
                cohort.cohort_id
            ));
        }
        let mut seen_arm_ids = BTreeSet::new();
        let mut has_input_order = false;
        let ref_budgets = &cohort.arms[0].declared_budgets;
        for arm in &cohort.arms {
            if !bounded(&arm.arm_id) || !seen_arm_ids.insert(arm.arm_id.as_str()) {
                return Err(format!(
                    "cohort {:?} has invalid or duplicate arm_id {:?}",
                    cohort.cohort_id, arm.arm_id
                ));
            }
            if arm.arm_kind == CurationArmKind::InputOrderBaseline {
                has_input_order = true;
            }
            if &arm.declared_budgets != ref_budgets {
                return Err(format!(
                    "cohort {:?} arm {:?} declared budgets do not match cohort baseline budgets",
                    cohort.cohort_id, arm.arm_id
                ));
            }
            for ceiling in [
                arm.declared_budgets.acquisition_units,
                arm.declared_budgets.generation_units,
                arm.declared_budgets.labeling_units,
                arm.declared_budgets.filtering_units,
                arm.declared_budgets.training_units,
            ] {
                if ceiling > MAX_BUDGET_UNITS {
                    return Err(format!(
                        "cohort {:?} arm {:?} budget ceiling exceeds {MAX_BUDGET_UNITS}",
                        cohort.cohort_id, arm.arm_id
                    ));
                }
            }
            for realized in [
                arm.realized_acquisition_units,
                arm.realized_generation_units,
                arm.realized_labeling_units,
                arm.realized_filtering_units,
                arm.realized_training_units,
                arm.realized_evaluation_units,
            ]
            .into_iter()
            .flatten()
            {
                if realized > MAX_BUDGET_UNITS {
                    return Err(format!(
                        "cohort {:?} arm {:?} realized spend {realized} exceeds {MAX_BUDGET_UNITS}",
                        cohort.cohort_id, arm.arm_id
                    ));
                }
            }
            if arm.runs.len() < 2 || arm.runs.len() > MAX_RUNS_PER_ARM {
                return Err(format!(
                    "cohort {:?} arm {:?} requires 2..={MAX_RUNS_PER_ARM} repeated runs",
                    cohort.cohort_id, arm.arm_id
                ));
            }
            let mut seen_runs = BTreeSet::new();
            for run in &arm.runs {
                if !bounded(&run.run_id) || !seen_runs.insert(run.run_id.as_str()) {
                    return Err(format!(
                        "cohort {:?} arm {:?} has invalid/duplicate run_id {:?}",
                        cohort.cohort_id, arm.arm_id, run.run_id
                    ));
                }
                if !is_sha256_hex(&run.learner_sha256)
                    || !is_sha256_hex(&run.selected_corpus_sha256)
                    || !is_sha256_hex(&run.checker_sha256)
                {
                    return Err(format!(
                        "cohort {:?} arm {:?} run {:?} has invalid SHA-256 identity binding",
                        cohort.cohort_id, arm.arm_id, run.run_id
                    ));
                }
                if let Some(rsha) = &run.receipt_sha256 {
                    if !is_sha256_hex(rsha) {
                        return Err(format!(
                            "cohort {:?} arm {:?} run {:?} has malformed receipt_sha256",
                            cohort.cohort_id, arm.arm_id, run.run_id
                        ));
                    }
                }
                if run.outcome_source == OutcomeSourceStatus::ImportedOwnerReceipt
                    && run.receipt_sha256.is_none()
                {
                    return Err(format!(
                        "cohort {:?} arm {:?} run {:?} imported_owner_receipt requires receipt_sha256",
                        cohort.cohort_id, arm.arm_id, run.run_id
                    ));
                }
                if run.planned_tasks == 0 || run.planned_tasks > MAX_TASKS_PER_RUN {
                    return Err(format!(
                        "cohort {:?} arm {:?} run {:?} planned_tasks must be 1..={MAX_TASKS_PER_RUN}",
                        cohort.cohort_id, arm.arm_id, run.run_id
                    ));
                }
                if run.observed_tasks > run.planned_tasks {
                    return Err(format!(
                        "cohort {:?} arm {:?} run {:?} observed_tasks exceeds planned_tasks",
                        cohort.cohort_id, arm.arm_id, run.run_id
                    ));
                }
                let obs_sum = run
                    .passed
                    .saturating_add(run.failed)
                    .saturating_add(run.timeouts)
                    .saturating_add(run.unverified_unknown);
                if obs_sum != run.observed_tasks {
                    return Err(format!(
                        "cohort {:?} arm {:?} run {:?} outcome partition ({obs_sum}) != observed_tasks ({})",
                        cohort.cohort_id, arm.arm_id, run.run_id, run.observed_tasks
                    ));
                }
                let paired_sum = run
                    .paired_gains
                    .saturating_add(run.paired_losses)
                    .saturating_add(run.paired_ties_both_pass)
                    .saturating_add(run.paired_ties_both_fail)
                    .saturating_add(run.paired_unknown_or_timeout);
                if paired_sum != run.planned_tasks {
                    return Err(format!(
                        "cohort {:?} arm {:?} run {:?} paired partition ({paired_sum}) != planned_tasks ({})",
                        cohort.cohort_id, arm.arm_id, run.run_id, run.planned_tasks
                    ));
                }
                if run.retention_evaluated > MAX_TASKS_PER_RUN {
                    return Err(format!(
                        "cohort {:?} arm {:?} run {:?} retention_evaluated exceeds {MAX_TASKS_PER_RUN}",
                        cohort.cohort_id, arm.arm_id, run.run_id
                    ));
                }
                if run.retention_passed > run.retention_evaluated
                    || run.retention_losses > run.retention_evaluated
                {
                    return Err(format!(
                        "cohort {:?} arm {:?} run {:?} retention counts exceed retention_evaluated",
                        cohort.cohort_id, arm.arm_id, run.run_id
                    ));
                }
            }
        }
        if !has_input_order {
            return Err(format!(
                "cohort {:?} must include an input-order-baseline control arm",
                cohort.cohort_id
            ));
        }
    }

    if distinct_pairs.len() < 2 {
        return Err(
            "comparison must include at least 2 distinct (learner_id, domain_id) cohorts".into(),
        );
    }
    Ok(())
}

pub fn compare_learner_cohorts(
    spec: &LearnerCohortComparisonSpec,
) -> Result<LearnerCohortComparisonResult, String> {
    validate_learner_cohort_comparison(spec)?;

    let mut distinct_pairs = BTreeSet::new();
    let mut cohort_reports = Vec::with_capacity(spec.cohorts.len());

    for cohort in &spec.cohorts {
        distinct_pairs.insert((cohort.learner_id.as_str(), cohort.domain_id.as_str()));
        let ref_budgets = &cohort.arms[0].declared_budgets;
        let mut arm_reports = Vec::with_capacity(cohort.arms.len());

        for arm in &cohort.arms {
            let selection_explanatory = simulate_selection_explanatory(
                &cohort.candidates,
                arm.arm_kind,
                &arm.declared_budgets,
            );

            let opt_values = [
                arm.realized_acquisition_units,
                arm.realized_generation_units,
                arm.realized_labeling_units,
                arm.realized_filtering_units,
                arm.realized_training_units,
            ];
            let known_budget_categories = opt_values.iter().filter(|v| v.is_some()).count();
            let total_budget_categories = 5usize;
            let known_cost_coverage_bps =
                (known_budget_categories as u64 * 10_000) / total_budget_categories as u64;
            let cost_complete = known_budget_categories == total_budget_categories;

            let rem_acq = arm
                .realized_acquisition_units
                .map(|r| arm.declared_budgets.acquisition_units as i64 - r as i64);
            let rem_gen = arm
                .realized_generation_units
                .map(|r| arm.declared_budgets.generation_units as i64 - r as i64);
            let rem_lab = arm
                .realized_labeling_units
                .map(|r| arm.declared_budgets.labeling_units as i64 - r as i64);
            let rem_flt = arm
                .realized_filtering_units
                .map(|r| arm.declared_budgets.filtering_units as i64 - r as i64);
            let rem_trn = arm
                .realized_training_units
                .map(|r| arm.declared_budgets.training_units as i64 - r as i64);
            let exceeds_any_ceiling = [rem_acq, rem_gen, rem_lab, rem_flt, rem_trn]
                .into_iter()
                .flatten()
                .any(|rem| rem < 0);

            let budget_ledger = BudgetLedger {
                matched_to_cohort_ceiling: &arm.declared_budgets == ref_budgets,
                cost_complete,
                known_budget_categories,
                total_budget_categories,
                known_cost_coverage_bps,
                remaining_acquisition: rem_acq,
                remaining_generation: rem_gen,
                remaining_labeling: rem_lab,
                remaining_filtering: rem_flt,
                remaining_training: rem_trn,
                evaluation_units: arm.realized_evaluation_units,
                exceeds_any_ceiling,
            };

            let mut planned_tasks_total = 0u64;
            let mut observed_tasks_total = 0u64;
            let mut passed_total = 0u64;
            let mut failed_total = 0u64;
            let mut timeouts_total = 0u64;
            let mut unverified_unknown_total = 0u64;
            let mut paired_gains_total = 0u64;
            let mut paired_losses_total = 0u64;
            let mut paired_ties_both_pass_total = 0u64;
            let mut paired_ties_both_fail_total = 0u64;
            let mut paired_unknown_or_timeout_total = 0u64;
            let mut retention_evaluated_total = 0u64;
            let mut retention_passed_total = 0u64;
            let mut retention_losses_total = 0u64;
            let mut positive_net_gain_runs = 0usize;
            let mut counterbalanced_runs = 0usize;

            for run in &arm.runs {
                if run.ordering == RunOrdering::CounterbalancedReverse {
                    counterbalanced_runs += 1;
                }
                planned_tasks_total += run.planned_tasks;
                observed_tasks_total += run.observed_tasks;
                passed_total += run.passed;
                failed_total += run.failed;
                timeouts_total += run.timeouts;
                unverified_unknown_total += run.unverified_unknown;
                paired_gains_total += run.paired_gains;
                paired_losses_total += run.paired_losses;
                paired_ties_both_pass_total += run.paired_ties_both_pass;
                paired_ties_both_fail_total += run.paired_ties_both_fail;
                paired_unknown_or_timeout_total += run.paired_unknown_or_timeout;
                retention_evaluated_total += run.retention_evaluated;
                retention_passed_total += run.retention_passed;
                retention_losses_total += run.retention_losses;
                if run.paired_gains > run.paired_losses {
                    positive_net_gain_runs += 1;
                }
            }

            let missing_tasks_total = planned_tasks_total - observed_tasks_total;
            let pass_rate = RatioMetric::new(passed_total, planned_tasks_total);
            let net_paired_delta = paired_gains_total as i64 - paired_losses_total as i64;
            let net_paired_delta_bps = if planned_tasks_total > 0 {
                Some((net_paired_delta * 10_000) / planned_tasks_total as i64)
            } else {
                None
            };
            let retention_regression_bps = if retention_evaluated_total > 0 {
                Some((retention_losses_total as i64 * 10_000) / retention_evaluated_total as i64)
            } else {
                None
            };

            let uncertainty_bound = missing_tasks_total + timeouts_total + unverified_unknown_total;

            let (verdict, verdict_reason) = if !budget_ledger.cost_complete
                || budget_ledger.known_cost_coverage_bps
                    < spec.thresholds.min_known_cost_coverage_bps
            {
                (
                    CohortVerdict::InconclusiveIncompleteCost,
                    format!(
                        "cost accounting incomplete ({}/{} budget categories known; {} bps < {} bps threshold); arm cannot win by omission",
                        budget_ledger.known_budget_categories,
                        budget_ledger.total_budget_categories,
                        budget_ledger.known_cost_coverage_bps,
                        spec.thresholds.min_known_cost_coverage_bps
                    ),
                )
            } else if budget_ledger.exceeds_any_ceiling {
                (
                    CohortVerdict::Inconclusive,
                    "realized spend exceeded one or more matched budget ceilings".into(),
                )
            } else if retention_regression_bps.unwrap_or(0) > spec.thresholds.max_regression_bps {
                (
                    CohortVerdict::Regression,
                    format!(
                        "retention losses ({} bps) exceeded max regression tolerance ({} bps)",
                        retention_regression_bps.unwrap_or(0),
                        spec.thresholds.max_regression_bps
                    ),
                )
            } else if passed_total == 0 && paired_gains_total == 0 && paired_losses_total == 0 {
                (
                    CohortVerdict::ZeroSuccess,
                    format!(
                        "zero passed tasks (0/{planned_tasks_total}) across all runs; no gain claimed"
                    ),
                )
            } else if arm.arm_kind == CurationArmKind::InputOrderBaseline
                || arm.arm_kind == CurationArmKind::NoChangeControl
            {
                if net_paired_delta == 0 {
                    (
                        CohortVerdict::NoChange,
                        "control arm matches baseline with zero net paired delta".into(),
                    )
                } else {
                    (
                        CohortVerdict::Inconclusive,
                        format!(
                            "control arm showed unexpected non-zero paired delta ({net_paired_delta})"
                        ),
                    )
                }
            } else if net_paired_delta.unsigned_abs() <= uncertainty_bound {
                (
                    CohortVerdict::Inconclusive,
                    format!(
                        "net paired delta ({net_paired_delta}) does not exceed missing/timeout/unverified uncertainty ({uncertainty_bound})"
                    ),
                )
            } else if net_paired_delta_bps.unwrap_or(0) < -spec.thresholds.max_regression_bps {
                (
                    CohortVerdict::Regression,
                    format!(
                        "paired delta ({} bps) exceeded max regression tolerance (-{} bps)",
                        net_paired_delta_bps.unwrap_or(0),
                        spec.thresholds.max_regression_bps
                    ),
                )
            } else if net_paired_delta_bps.unwrap_or(0) >= spec.thresholds.min_practical_gain_bps
                && positive_net_gain_runs >= spec.thresholds.min_positive_runs
            {
                (
                    CohortVerdict::Gain,
                    format!(
                        "net paired gain {} bps >= {} bps across {}/{} runs with retention losses {} bps <= {} bps",
                        net_paired_delta_bps.unwrap_or(0),
                        spec.thresholds.min_practical_gain_bps,
                        positive_net_gain_runs,
                        arm.runs.len(),
                        retention_regression_bps.unwrap_or(0),
                        spec.thresholds.max_regression_bps
                    ),
                )
            } else {
                (
                    CohortVerdict::Inconclusive,
                    format!(
                        "net paired delta ({} bps) or positive runs ({}/{}) below preregistered practical thresholds",
                        net_paired_delta_bps.unwrap_or(0),
                        positive_net_gain_runs,
                        spec.thresholds.min_positive_runs
                    ),
                )
            };

            arm_reports.push(CohortArmReport {
                arm_id: arm.arm_id.clone(),
                arm_kind: arm.arm_kind,
                selection_explanatory,
                budget_ledger,
                run_count: arm.runs.len(),
                counterbalanced_runs,
                planned_tasks_total,
                observed_tasks_total,
                missing_tasks_total,
                passed_total,
                failed_total,
                timeouts_total,
                unverified_unknown_total,
                paired_gains_total,
                paired_losses_total,
                paired_ties_both_pass_total,
                paired_ties_both_fail_total,
                paired_unknown_or_timeout_total,
                positive_net_gain_runs,
                net_paired_delta_bps,
                pass_rate,
                retention_evaluated_total,
                retention_passed_total,
                retention_losses_total,
                retention_regression_bps,
                verdict,
                verdict_reason,
            });
        }

        cohort_reports.push(LearnerCohortReport {
            cohort_id: cohort.cohort_id.clone(),
            learner_id: cohort.learner_id.clone(),
            domain_id: cohort.domain_id.clone(),
            task_family: cohort.task_family.clone(),
            transfer_scope: cohort.transfer_scope,
            learner_owner_repo: cohort.learner_owner_repo.clone(),
            learner_revision: cohort.learner_revision.clone(),
            model_revision: cohort.model_revision.clone(),
            toolchain_revision: cohort.toolchain_revision.clone(),
            checker_id: cohort.checker_id.clone(),
            checker_revision: cohort.checker_revision.clone(),
            untouched_task_family: cohort.untouched_task_family,
            budgets_matched_across_arms: arm_reports
                .iter()
                .all(|a| a.budget_ledger.matched_to_cohort_ceiling),
            arms: arm_reports,
        });
    }

    Ok(LearnerCohortComparisonResult {
        experiment_id: spec.experiment_id.clone(),
        source_demand_sha256: spec.source_demand_sha256.clone(),
        train_val_test_lineage_sha256: spec.train_val_test_lineage_sha256.clone(),
        cost_basis: spec.cost_basis.clone(),
        thresholds: spec.thresholds.clone(),
        distinct_learner_domain_pairs: distinct_pairs.len(),
        cohort_reports,
    })
}

fn parse_budgets(obj: &JsonObject, what: &str) -> Result<MatchedBudgets, String> {
    reject_unknown_keys(
        obj,
        &[
            "acquisition_units",
            "generation_units",
            "labeling_units",
            "filtering_units",
            "training_units",
        ],
        what,
    )?;
    Ok(MatchedBudgets {
        acquisition_units: req_u64(obj, "acquisition_units", what)?,
        generation_units: req_u64(obj, "generation_units", what)?,
        labeling_units: req_u64(obj, "labeling_units", what)?,
        filtering_units: req_u64(obj, "filtering_units", what)?,
        training_units: req_u64(obj, "training_units", what)?,
    })
}

fn parse_string_list(arr: &[JsonValue], what: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        match item {
            JsonValue::String(s) => out.push(s.clone()),
            _ => return Err(format!("{what}[{idx}] must be a string")),
        }
    }
    Ok(out)
}

pub fn parse_learner_cohort_comparison_json(
    input: &str,
) -> Result<LearnerCohortComparisonSpec, String> {
    let root = parse_json(input)?;
    let obj = as_object(&root, "learner cohort comparison input")?;
    reject_unknown_keys(
        obj,
        &[
            "schema",
            "experiment_id",
            "source_demand_sha256",
            "train_val_test_lineage_sha256",
            "cost_basis",
            "thresholds",
            "cohorts",
        ],
        "learner cohort comparison input",
    )?;
    let schema = req_str(obj, "schema", "learner cohort comparison input")?;
    if schema != LEARNER_COHORT_INPUT_SCHEMA {
        return Err(format!(
            "unsupported schema {schema:?}; expected {LEARNER_COHORT_INPUT_SCHEMA:?}"
        ));
    }

    let t_obj = req_object(obj, "thresholds", "learner cohort comparison input")?;
    reject_unknown_keys(
        t_obj,
        &[
            "min_practical_gain_bps",
            "max_regression_bps",
            "min_positive_runs",
            "min_known_cost_coverage_bps",
        ],
        "thresholds",
    )?;
    let raw_min_gain = req_u64(t_obj, "min_practical_gain_bps", "thresholds")?;
    let raw_max_reg = req_u64(t_obj, "max_regression_bps", "thresholds")?;
    let raw_min_runs = req_u64(t_obj, "min_positive_runs", "thresholds")?;
    if raw_min_gain > 10_000 || raw_max_reg > 10_000 || raw_min_runs > MAX_RUNS_PER_ARM as u64 {
        return Err("preregistered_thresholds out of valid bounds".into());
    }
    let thresholds = PreregisteredThresholds {
        min_practical_gain_bps: raw_min_gain as i64,
        max_regression_bps: raw_max_reg as i64,
        min_positive_runs: raw_min_runs as usize,
        min_known_cost_coverage_bps: req_u64(t_obj, "min_known_cost_coverage_bps", "thresholds")?,
    };

    let raw_cohorts = req_array(obj, "cohorts", "learner cohort comparison input")?;
    let mut cohorts = Vec::with_capacity(raw_cohorts.len());
    for (ci, item) in raw_cohorts.iter().enumerate() {
        let what = format!("cohorts[{ci}]");
        let c = as_object(item, &what)?;
        reject_unknown_keys(
            c,
            &[
                "cohort_id",
                "learner_id",
                "domain_id",
                "task_family",
                "transfer_scope",
                "learner_owner_repo",
                "learner_revision",
                "model_revision",
                "toolchain_revision",
                "checker_id",
                "checker_revision",
                "untouched_task_family",
                "candidates",
                "arms",
            ],
            &what,
        )?;

        let raw_cands = req_array(c, "candidates", &what)?;
        let mut candidates = Vec::with_capacity(raw_cands.len());
        for (ri, r_val) in raw_cands.iter().enumerate() {
            let r_what = format!("{what}.candidates[{ri}]");
            let r = as_object(r_val, &r_what)?;
            reject_unknown_keys(
                r,
                &[
                    "record_id",
                    "subdomain",
                    "family",
                    "content_key",
                    "split",
                    "exposure_history",
                    "costs",
                ],
                &r_what,
            )?;
            let co = req_object(r, "costs", &r_what)?;
            reject_unknown_keys(
                co,
                &[
                    "acquisition_units",
                    "generation_units",
                    "labeling_units",
                    "filtering_units",
                    "training_units",
                ],
                &format!("{r_what}.costs"),
            )?;
            candidates.push(CohortCandidate {
                record_id: req_str(r, "record_id", &r_what)?,
                subdomain: req_str(r, "subdomain", &r_what)?,
                family: req_str(r, "family", &r_what)?,
                content_key: req_str(r, "content_key", &r_what)?,
                split: CandidateSplit::parse(&req_str(r, "split", &r_what)?)?,
                exposure_history: parse_string_list(
                    req_array(r, "exposure_history", &r_what)?,
                    &format!("{r_what}.exposure_history"),
                )?,
                costs: CandidateCosts {
                    acquisition_units: opt_u64(
                        co,
                        "acquisition_units",
                        &format!("{r_what}.costs"),
                    )?,
                    generation_units: opt_u64(co, "generation_units", &format!("{r_what}.costs"))?,
                    labeling_units: opt_u64(co, "labeling_units", &format!("{r_what}.costs"))?,
                    filtering_units: opt_u64(co, "filtering_units", &format!("{r_what}.costs"))?,
                    training_units: opt_u64(co, "training_units", &format!("{r_what}.costs"))?,
                },
            });
        }

        let raw_arms = req_array(c, "arms", &what)?;
        let mut arms = Vec::with_capacity(raw_arms.len());
        for (ai, a_val) in raw_arms.iter().enumerate() {
            let a_what = format!("{what}.arms[{ai}]");
            let a = as_object(a_val, &a_what)?;
            reject_unknown_keys(
                a,
                &[
                    "arm_id",
                    "arm_kind",
                    "declared_budgets",
                    "realized_acquisition_units",
                    "realized_generation_units",
                    "realized_labeling_units",
                    "realized_filtering_units",
                    "realized_training_units",
                    "realized_evaluation_units",
                    "runs",
                ],
                &a_what,
            )?;
            let raw_runs = req_array(a, "runs", &a_what)?;
            let mut runs = Vec::with_capacity(raw_runs.len());
            for (ui, u_val) in raw_runs.iter().enumerate() {
                let u_what = format!("{a_what}.runs[{ui}]");
                let u = as_object(u_val, &u_what)?;
                reject_unknown_keys(
                    u,
                    &[
                        "run_id",
                        "seed",
                        "ordering",
                        "learner_sha256",
                        "selected_corpus_sha256",
                        "checker_sha256",
                        "outcome_source",
                        "receipt_sha256",
                        "planned_tasks",
                        "observed_tasks",
                        "passed",
                        "failed",
                        "timeouts",
                        "unverified_unknown",
                        "paired_gains",
                        "paired_losses",
                        "paired_ties_both_pass",
                        "paired_ties_both_fail",
                        "paired_unknown_or_timeout",
                        "retention_evaluated",
                        "retention_passed",
                        "retention_losses",
                    ],
                    &u_what,
                )?;
                runs.push(PairedRunReceipt {
                    run_id: req_str(u, "run_id", &u_what)?,
                    seed: req_u64(u, "seed", &u_what)?,
                    ordering: RunOrdering::parse(&req_str(u, "ordering", &u_what)?)?,
                    learner_sha256: req_str(u, "learner_sha256", &u_what)?,
                    selected_corpus_sha256: req_str(u, "selected_corpus_sha256", &u_what)?,
                    checker_sha256: req_str(u, "checker_sha256", &u_what)?,
                    outcome_source: OutcomeSourceStatus::parse(&req_str(
                        u,
                        "outcome_source",
                        &u_what,
                    )?)?,
                    receipt_sha256: opt_str(u, "receipt_sha256", &u_what)?,
                    planned_tasks: req_u64(u, "planned_tasks", &u_what)?,
                    observed_tasks: req_u64(u, "observed_tasks", &u_what)?,
                    passed: req_u64(u, "passed", &u_what)?,
                    failed: req_u64(u, "failed", &u_what)?,
                    timeouts: req_u64(u, "timeouts", &u_what)?,
                    unverified_unknown: req_u64(u, "unverified_unknown", &u_what)?,
                    paired_gains: req_u64(u, "paired_gains", &u_what)?,
                    paired_losses: req_u64(u, "paired_losses", &u_what)?,
                    paired_ties_both_pass: req_u64(u, "paired_ties_both_pass", &u_what)?,
                    paired_ties_both_fail: req_u64(u, "paired_ties_both_fail", &u_what)?,
                    paired_unknown_or_timeout: req_u64(u, "paired_unknown_or_timeout", &u_what)?,
                    retention_evaluated: req_u64(u, "retention_evaluated", &u_what)?,
                    retention_passed: req_u64(u, "retention_passed", &u_what)?,
                    retention_losses: req_u64(u, "retention_losses", &u_what)?,
                });
            }

            arms.push(CohortArmSpec {
                arm_id: req_str(a, "arm_id", &a_what)?,
                arm_kind: CurationArmKind::parse(&req_str(a, "arm_kind", &a_what)?)?,
                declared_budgets: parse_budgets(
                    req_object(a, "declared_budgets", &a_what)?,
                    &format!("{a_what}.declared_budgets"),
                )?,
                realized_acquisition_units: opt_u64(a, "realized_acquisition_units", &a_what)?,
                realized_generation_units: opt_u64(a, "realized_generation_units", &a_what)?,
                realized_labeling_units: opt_u64(a, "realized_labeling_units", &a_what)?,
                realized_filtering_units: opt_u64(a, "realized_filtering_units", &a_what)?,
                realized_training_units: opt_u64(a, "realized_training_units", &a_what)?,
                realized_evaluation_units: opt_u64(a, "realized_evaluation_units", &a_what)?,
                runs,
            });
        }

        cohorts.push(LearnerCohortSpec {
            cohort_id: req_str(c, "cohort_id", &what)?,
            learner_id: req_str(c, "learner_id", &what)?,
            domain_id: req_str(c, "domain_id", &what)?,
            task_family: req_str(c, "task_family", &what)?,
            transfer_scope: TransferScope::parse(&req_str(c, "transfer_scope", &what)?)?,
            learner_owner_repo: req_str(c, "learner_owner_repo", &what)?,
            learner_revision: req_str(c, "learner_revision", &what)?,
            model_revision: req_str(c, "model_revision", &what)?,
            toolchain_revision: req_str(c, "toolchain_revision", &what)?,
            checker_id: req_str(c, "checker_id", &what)?,
            checker_revision: req_str(c, "checker_revision", &what)?,
            untouched_task_family: req_bool(c, "untouched_task_family", &what)?,
            candidates,
            arms,
        });
    }

    let spec = LearnerCohortComparisonSpec {
        experiment_id: req_str(obj, "experiment_id", "learner cohort comparison input")?,
        source_demand_sha256: req_str(
            obj,
            "source_demand_sha256",
            "learner cohort comparison input",
        )?,
        train_val_test_lineage_sha256: req_str(
            obj,
            "train_val_test_lineage_sha256",
            "learner cohort comparison input",
        )?,
        cost_basis: req_str(obj, "cost_basis", "learner cohort comparison input")?,
        thresholds,
        cohorts,
    };
    validate_learner_cohort_comparison(&spec)?;
    Ok(spec)
}

fn fmt_str_array(items: &[String]) -> String {
    let parts: Vec<String> = items.iter().map(|s| quoted(s)).collect();
    format!("[{}]", parts.join(","))
}

fn budgets_json(b: &MatchedBudgets) -> String {
    format!(
        "{{\"acquisition_units\":{},\"generation_units\":{},\"labeling_units\":{},\"filtering_units\":{},\"training_units\":{}}}",
        b.acquisition_units, b.generation_units, b.labeling_units, b.filtering_units, b.training_units
    )
}

pub fn learner_cohort_comparison_input_json(spec: &LearnerCohortComparisonSpec) -> String {
    let cohorts: Vec<String> = spec
        .cohorts
        .iter()
        .map(|c| {
            let cands: Vec<String> = c
                .candidates
                .iter()
                .map(|r| {
                    format!(
                        "{{\"record_id\":{},\"subdomain\":{},\"family\":{},\"content_key\":{},\"split\":{},\"exposure_history\":{},\"costs\":{{\"acquisition_units\":{},\"generation_units\":{},\"labeling_units\":{},\"filtering_units\":{},\"training_units\":{}}}}}",
                        quoted(&r.record_id),
                        quoted(&r.subdomain),
                        quoted(&r.family),
                        quoted(&r.content_key),
                        quoted(r.split.name()),
                        fmt_str_array(&r.exposure_history),
                        fmt_opt_u64(r.costs.acquisition_units),
                        fmt_opt_u64(r.costs.generation_units),
                        fmt_opt_u64(r.costs.labeling_units),
                        fmt_opt_u64(r.costs.filtering_units),
                        fmt_opt_u64(r.costs.training_units),
                    )
                })
                .collect();
            let arms: Vec<String> = c
                .arms
                .iter()
                .map(|a| {
                    let runs: Vec<String> = a
                        .runs
                        .iter()
                        .map(|u| {
                            format!(
                                "{{\"run_id\":{},\"seed\":{},\"ordering\":{},\"learner_sha256\":{},\"selected_corpus_sha256\":{},\"checker_sha256\":{},\"outcome_source\":{},\"receipt_sha256\":{},\"planned_tasks\":{},\"observed_tasks\":{},\"passed\":{},\"failed\":{},\"timeouts\":{},\"unverified_unknown\":{},\"paired_gains\":{},\"paired_losses\":{},\"paired_ties_both_pass\":{},\"paired_ties_both_fail\":{},\"paired_unknown_or_timeout\":{},\"retention_evaluated\":{},\"retention_passed\":{},\"retention_losses\":{}}}",
                                quoted(&u.run_id),
                                u.seed,
                                quoted(u.ordering.name()),
                                quoted(&u.learner_sha256),
                                quoted(&u.selected_corpus_sha256),
                                quoted(&u.checker_sha256),
                                quoted(u.outcome_source.name()),
                                opt_quoted(u.receipt_sha256.as_deref()),
                                u.planned_tasks,
                                u.observed_tasks,
                                u.passed,
                                u.failed,
                                u.timeouts,
                                u.unverified_unknown,
                                u.paired_gains,
                                u.paired_losses,
                                u.paired_ties_both_pass,
                                u.paired_ties_both_fail,
                                u.paired_unknown_or_timeout,
                                u.retention_evaluated,
                                u.retention_passed,
                                u.retention_losses,
                            )
                        })
                        .collect();
                    format!(
                        "{{\"arm_id\":{},\"arm_kind\":{},\"declared_budgets\":{},\"realized_acquisition_units\":{},\"realized_generation_units\":{},\"realized_labeling_units\":{},\"realized_filtering_units\":{},\"realized_training_units\":{},\"realized_evaluation_units\":{},\"runs\":[{}]}}",
                        quoted(&a.arm_id),
                        quoted(a.arm_kind.name()),
                        budgets_json(&a.declared_budgets),
                        fmt_opt_u64(a.realized_acquisition_units),
                        fmt_opt_u64(a.realized_generation_units),
                        fmt_opt_u64(a.realized_labeling_units),
                        fmt_opt_u64(a.realized_filtering_units),
                        fmt_opt_u64(a.realized_training_units),
                        fmt_opt_u64(a.realized_evaluation_units),
                        runs.join(",\n"),
                    )
                })
                .collect();
            format!(
                "{{\"cohort_id\":{},\"learner_id\":{},\"domain_id\":{},\"task_family\":{},\"transfer_scope\":{},\"learner_owner_repo\":{},\"learner_revision\":{},\"model_revision\":{},\"toolchain_revision\":{},\"checker_id\":{},\"checker_revision\":{},\"untouched_task_family\":{},\"candidates\":[{}],\"arms\":[{}]}}",
                quoted(&c.cohort_id),
                quoted(&c.learner_id),
                quoted(&c.domain_id),
                quoted(&c.task_family),
                quoted(c.transfer_scope.name()),
                quoted(&c.learner_owner_repo),
                quoted(&c.learner_revision),
                quoted(&c.model_revision),
                quoted(&c.toolchain_revision),
                quoted(&c.checker_id),
                quoted(&c.checker_revision),
                c.untouched_task_family,
                cands.join(",\n"),
                arms.join(",\n"),
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"source_demand_sha256\":{},\"train_val_test_lineage_sha256\":{},\"cost_basis\":{},\"thresholds\":{{\"min_practical_gain_bps\":{},\"max_regression_bps\":{},\"min_positive_runs\":{},\"min_known_cost_coverage_bps\":{}}},\"cohorts\":[{}]}}\n",
        quoted(LEARNER_COHORT_INPUT_SCHEMA),
        quoted(&spec.experiment_id),
        quoted(&spec.source_demand_sha256),
        quoted(&spec.train_val_test_lineage_sha256),
        quoted(&spec.cost_basis),
        spec.thresholds.min_practical_gain_bps,
        spec.thresholds.max_regression_bps,
        spec.thresholds.min_positive_runs,
        spec.thresholds.min_known_cost_coverage_bps,
        cohorts.join(",\n"),
    )
}

pub fn learner_cohort_comparison_results_json(result: &LearnerCohortComparisonResult) -> String {
    let cohorts: Vec<String> = result
        .cohort_reports
        .iter()
        .map(|c| {
            let arms: Vec<String> = c
                .arms
                .iter()
                .map(|a| {
                    let s = &a.selection_explanatory;
                    let b = &a.budget_ledger;
                    format!(
                        "{{\"arm_id\":{},\"arm_kind\":{},\"selection_explanatory\":{{\"total_candidates\":{},\"held_out_excluded\":{},\"cross_split_quarantined\":{},\"duplicate_excluded\":{},\"unknown_cost_excluded\":{},\"eligible_train_candidates\":{},\"selected_candidates\":{},\"selected_subdomains\":{},\"eligible_subdomains\":{}}},\"budget_ledger\":{{\"matched_to_cohort_ceiling\":{},\"cost_complete\":{},\"known_budget_categories\":{},\"total_budget_categories\":{},\"known_cost_coverage_bps\":{},\"remaining_acquisition\":{},\"remaining_generation\":{},\"remaining_labeling\":{},\"remaining_filtering\":{},\"remaining_training\":{},\"evaluation_units\":{},\"exceeds_any_ceiling\":{}}},\"run_count\":{},\"counterbalanced_runs\":{},\"planned_tasks_total\":{},\"observed_tasks_total\":{},\"missing_tasks_total\":{},\"passed_total\":{},\"failed_total\":{},\"timeouts_total\":{},\"unverified_unknown_total\":{},\"paired_gains_total\":{},\"paired_losses_total\":{},\"paired_ties_both_pass_total\":{},\"paired_ties_both_fail_total\":{},\"paired_unknown_or_timeout_total\":{},\"positive_net_gain_runs\":{},\"net_paired_delta_bps\":{},\"pass_rate\":{{\"numerator\":{},\"denominator\":{},\"basis_points\":{}}},\"retention_evaluated_total\":{},\"retention_passed_total\":{},\"retention_losses_total\":{},\"retention_regression_bps\":{},\"verdict\":{},\"verdict_reason\":{}}}",
                        quoted(&a.arm_id),
                        quoted(a.arm_kind.name()),
                        s.total_candidates,
                        s.held_out_excluded,
                        s.cross_split_quarantined,
                        s.duplicate_excluded,
                        s.unknown_cost_excluded,
                        s.eligible_train_candidates,
                        s.selected_candidates,
                        s.selected_subdomains,
                        s.eligible_subdomains,
                        b.matched_to_cohort_ceiling,
                        b.cost_complete,
                        b.known_budget_categories,
                        b.total_budget_categories,
                        b.known_cost_coverage_bps,
                        fmt_opt_i64(b.remaining_acquisition),
                        fmt_opt_i64(b.remaining_generation),
                        fmt_opt_i64(b.remaining_labeling),
                        fmt_opt_i64(b.remaining_filtering),
                        fmt_opt_i64(b.remaining_training),
                        fmt_opt_u64(b.evaluation_units),
                        b.exceeds_any_ceiling,
                        a.run_count,
                        a.counterbalanced_runs,
                        a.planned_tasks_total,
                        a.observed_tasks_total,
                        a.missing_tasks_total,
                        a.passed_total,
                        a.failed_total,
                        a.timeouts_total,
                        a.unverified_unknown_total,
                        a.paired_gains_total,
                        a.paired_losses_total,
                        a.paired_ties_both_pass_total,
                        a.paired_ties_both_fail_total,
                        a.paired_unknown_or_timeout_total,
                        a.positive_net_gain_runs,
                        fmt_opt_i64(a.net_paired_delta_bps),
                        a.pass_rate.numerator,
                        a.pass_rate.denominator,
                        fmt_opt_u64(a.pass_rate.rate_bps),
                        a.retention_evaluated_total,
                        a.retention_passed_total,
                        a.retention_losses_total,
                        fmt_opt_i64(a.retention_regression_bps),
                        quoted(a.verdict.name()),
                        quoted(&a.verdict_reason),
                    )
                })
                .collect();
            format!(
                "{{\"cohort_id\":{},\"learner_id\":{},\"domain_id\":{},\"task_family\":{},\"transfer_scope\":{},\"learner_owner_repo\":{},\"learner_revision\":{},\"model_revision\":{},\"toolchain_revision\":{},\"checker_id\":{},\"checker_revision\":{},\"untouched_task_family\":{},\"budgets_matched_across_arms\":{},\"arms\":[{}]}}",
                quoted(&c.cohort_id),
                quoted(&c.learner_id),
                quoted(&c.domain_id),
                quoted(&c.task_family),
                quoted(c.transfer_scope.name()),
                quoted(&c.learner_owner_repo),
                quoted(&c.learner_revision),
                quoted(&c.model_revision),
                quoted(&c.toolchain_revision),
                quoted(&c.checker_id),
                quoted(&c.checker_revision),
                c.untouched_task_family,
                c.budgets_matched_across_arms,
                arms.join(",\n"),
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"source_demand_sha256\":{},\"train_val_test_lineage_sha256\":{},\"cost_basis\":{},\"package_version\":{},\"measurement_scope\":\"multi-cohort learner/domain curation comparison under matched budgets; per-cohort gains/losses/ties/regressions reported separately without collapsing distinct learners\",\"thresholds\":{{\"min_practical_gain_bps\":{},\"max_regression_bps\":{},\"min_positive_runs\":{},\"min_known_cost_coverage_bps\":{}}},\"distinct_learner_domain_pairs\":{},\"cohort_reports\":[{}]}}\n",
        quoted(LEARNER_COHORT_REPORT_SCHEMA),
        quoted(&result.experiment_id),
        quoted(&result.source_demand_sha256),
        quoted(&result.train_val_test_lineage_sha256),
        quoted(&result.cost_basis),
        quoted(env!("CARGO_PKG_VERSION")),
        result.thresholds.min_practical_gain_bps,
        result.thresholds.max_regression_bps,
        result.thresholds.min_positive_runs,
        result.thresholds.min_known_cost_coverage_bps,
        result.distinct_learner_domain_pairs,
        cohorts.join(",\n"),
    )
}

pub fn learner_cohort_comparison_summary_markdown(
    result: &LearnerCohortComparisonResult,
) -> String {
    let mut text = format!(
        "# Data Lab multi-cohort learner/domain curation comparison\n\n\
        Experiment `{}` across `{}` distinct `(learner, domain)` cohorts (frozen demand `{}`, lineage `{}`).\n\
        Preregistered thresholds: min practical gain `{} bps`, max regression `{} bps`, min positive runs `{}`, min known cost coverage `{} bps`.\n\n",
        result.experiment_id,
        result.distinct_learner_domain_pairs,
        result.source_demand_sha256,
        result.train_val_test_lineage_sha256,
        result.thresholds.min_practical_gain_bps,
        result.thresholds.max_regression_bps,
        result.thresholds.min_positive_runs,
        result.thresholds.min_known_cost_coverage_bps,
    );

    for cohort in &result.cohort_reports {
        writeln!(
            text,
            "## Cohort `{}` — learner `{}` / domain `{}` (`{}`)\n\n\
            Owner `{}` @ `{}` | model `{}` | toolchain `{}` | checker `{}` @ `{}` | untouched family `{}` | budgets matched `{}`.\n\n\
            | Arm | Selection (explanatory) | Cost coverage | Passed/Planned | Failed | Timeouts | Unverified | Gains/Losses/Ties | Retention losses | Verdict |\n\
            | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            cohort.cohort_id,
            cohort.learner_id,
            cohort.domain_id,
            cohort.transfer_scope.name(),
            cohort.learner_owner_repo,
            cohort.learner_revision,
            cohort.model_revision,
            cohort.toolchain_revision,
            cohort.checker_id,
            cohort.checker_revision,
            cohort.untouched_task_family,
            cohort.budgets_matched_across_arms,
        )
        .expect("String write");
        for arm in &cohort.arms {
            writeln!(
                text,
                "| {} | {}/{} ({}/{} sub) | {}/{} ({} bps) | {}/{} | {} | {} | {} | +{}/-{}/={} | {}/{} | `{}` |",
                arm.arm_id,
                arm.selection_explanatory.selected_candidates,
                arm.selection_explanatory.eligible_train_candidates,
                arm.selection_explanatory.selected_subdomains,
                arm.selection_explanatory.eligible_subdomains,
                arm.budget_ledger.known_budget_categories,
                arm.budget_ledger.total_budget_categories,
                arm.budget_ledger.known_cost_coverage_bps,
                arm.passed_total,
                arm.planned_tasks_total,
                arm.failed_total,
                arm.timeouts_total,
                arm.unverified_unknown_total,
                arm.paired_gains_total,
                arm.paired_losses_total,
                arm.paired_ties_both_pass_total + arm.paired_ties_both_fail_total,
                arm.retention_losses_total,
                arm.retention_evaluated_total,
                arm.verdict.name(),
            )
            .expect("String write");
        }
        text.push('\n');
    }

    text.push_str(
        "Scope note: Coverage and selected sample counts are explanatory mechanics metrics, never acceptance criteria. Per-cohort gains, losses, ties, timeouts, unverified outcomes, and regressions are reported separately across `within_domain`, `cross_domain`, and `cross_learner` scopes. Arms with incomplete cost accounting cannot win by omission. No learner or GPU execution ran inside Data Lab; built-in outcomes are explicitly tagged `authored_fixture_illustrative` while external owner receipts require 64-hex `receipt_sha256` bindings. Empty `COMPLETE` confirms artifact publication only.\n",
    );
    text
}
