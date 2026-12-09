//! Pure, bounded comparison of `oracle_distilled` vs `outcome_only_binary`
//! (`pure_binary`) target-provenance cohorts under matched 6-category budgets.
//!
//! No filesystem, clock, network or learner effects. Explicitly separates
//! intermediate curation metrics from independently checked held-out task
//! outcomes across distinct cohorts, and never coerces unknown costs to zero.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;

use crate::json::{
    as_object, fmt_opt_i64, fmt_opt_u64, opt_quoted, opt_str, opt_u64, parse_json, quoted,
    reject_unknown_keys, req_array, req_bool, req_object, req_str, req_u64,
};
use crate::rsi_splits::is_sha256_hex;

pub const TARGET_COHORT_INPUT_SCHEMA: &str = "data-lab.target-cohort-comparison-input.v1";
pub const TARGET_COHORT_REPORT_SCHEMA: &str = "data-lab.target-cohort-comparison.v1";
pub const MAX_ATTEMPTS_PER_ARM: usize = 256;
pub const MAX_COHORTS_PER_ARM: usize = 32;
pub const MAX_EPISODES_PER_COHORT: u64 = 1_000_000;
pub const MAX_FIELD_BYTES: usize = 128;
pub const MAX_COST_UNITS: u64 = 1_000_000;
pub const MAX_BUDGET_UNITS: u64 = 10_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TargetProvenance {
    OracleDistilled,
    OutcomeOnlyBinary,
}

impl TargetProvenance {
    pub fn name(self) -> &'static str {
        match self {
            Self::OracleDistilled => "oracle_distilled",
            Self::OutcomeOnlyBinary => "outcome_only_binary",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "oracle_distilled" => Ok(Self::OracleDistilled),
            "outcome_only_binary" => Ok(Self::OutcomeOnlyBinary),
            _ => Err(format!(
                "invalid target_provenance {value:?}; expected oracle_distilled or outcome_only_binary"
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OracleUsage {
    pub rules_choice_calls: u64,
    pub plan_exec_weights_used: u64,
    pub teacher_calls: u64,
    pub optimizer_updates: u64,
}

impl OracleUsage {
    pub fn total_oracle_signals(&self) -> u64 {
        self.rules_choice_calls
            .saturating_add(self.plan_exec_weights_used)
            .saturating_add(self.teacher_calls)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CostBreakdown {
    pub acquisition_units: Option<u64>,
    pub generation_units: Option<u64>,
    pub labeling_units: Option<u64>,
    pub filtering_units: Option<u64>,
    pub training_units: Option<u64>,
    pub evaluation_units: Option<u64>,
}

impl CostBreakdown {
    pub fn is_complete(&self) -> bool {
        self.acquisition_units.is_some()
            && self.generation_units.is_some()
            && self.labeling_units.is_some()
            && self.filtering_units.is_some()
            && self.training_units.is_some()
            && self.evaluation_units.is_some()
    }

    pub fn known_sum(&self) -> u64 {
        self.acquisition_units.unwrap_or(0)
            + self.generation_units.unwrap_or(0)
            + self.labeling_units.unwrap_or(0)
            + self.filtering_units.unwrap_or(0)
            + self.training_units.unwrap_or(0)
            + self.evaluation_units.unwrap_or(0)
    }

    pub fn exact_total(&self) -> Option<u64> {
        Some(
            self.acquisition_units?
                + self.generation_units?
                + self.labeling_units?
                + self.filtering_units?
                + self.training_units?
                + self.evaluation_units?,
        )
    }

    pub fn unknown_categories(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.acquisition_units.is_none() {
            out.push("acquisition");
        }
        if self.generation_units.is_none() {
            out.push("generation");
        }
        if self.labeling_units.is_none() {
            out.push("labeling");
        }
        if self.filtering_units.is_none() {
            out.push("filtering");
        }
        if self.training_units.is_none() {
            out.push("training");
        }
        if self.evaluation_units.is_none() {
            out.push("evaluation");
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AttemptOutcome {
    Selected,
    BudgetExcluded,
    RejectedTarget,
    UnsuccessfulRollout,
    Quarantined,
    Duplicate,
    UnknownCost,
}

impl AttemptOutcome {
    pub fn name(self) -> &'static str {
        match self {
            Self::Selected => "selected",
            Self::BudgetExcluded => "budget_excluded",
            Self::RejectedTarget => "rejected_target",
            Self::UnsuccessfulRollout => "unsuccessful_rollout",
            Self::Quarantined => "quarantined",
            Self::Duplicate => "duplicate",
            Self::UnknownCost => "unknown_cost",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "selected" => Ok(Self::Selected),
            "budget_excluded" => Ok(Self::BudgetExcluded),
            "rejected_target" => Ok(Self::RejectedTarget),
            "unsuccessful_rollout" => Ok(Self::UnsuccessfulRollout),
            "quarantined" => Ok(Self::Quarantined),
            "duplicate" => Ok(Self::Duplicate),
            "unknown_cost" => Ok(Self::UnknownCost),
            _ => Err(format!("invalid attempt outcome {value:?}")),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExperienceAttempt {
    pub attempt_id: String,
    pub scenario_id: String,
    pub family: String,
    pub content_key: String,
    pub outcome: AttemptOutcome,
    pub costs: CostBreakdown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum HeldOutSplit {
    Val,
    Lockbox,
}

impl HeldOutSplit {
    pub fn name(self) -> &'static str {
        match self {
            Self::Val => "val",
            Self::Lockbox => "lockbox",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "val" => Ok(Self::Val),
            "lockbox" => Ok(Self::Lockbox),
            _ => Err(format!(
                "invalid held_out split {value:?}; expected val or lockbox"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum OutcomeSourceStatus {
    AuthoredFixtureIllustrative,
    ImportedOwnerReceipt,
}

impl OutcomeSourceStatus {
    pub fn name(self) -> &'static str {
        match self {
            Self::AuthoredFixtureIllustrative => "authored_fixture_illustrative",
            Self::ImportedOwnerReceipt => "imported_owner_receipt",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "authored_fixture_illustrative" => Ok(Self::AuthoredFixtureIllustrative),
            "imported_owner_receipt" => Ok(Self::ImportedOwnerReceipt),
            _ => Err(format!(
                "invalid source_status {value:?}; expected authored_fixture_illustrative or imported_owner_receipt"
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeldOutCohortOutcome {
    pub cohort_id: String,
    pub family: String,
    pub split: HeldOutSplit,
    pub checker_id: String,
    pub independent_of_target_generator: bool,
    pub source_status: OutcomeSourceStatus,
    pub receipt_sha256: Option<String>,
    pub evaluated_episodes: u64,
    pub passed_episodes: u64,
    pub failed_episodes: u64,
    pub errored_episodes: u64,
    pub solo_regression_episodes: u64,
    pub baseline_passed_episodes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetCohortArmInput {
    pub arm_id: String,
    pub target_provenance: TargetProvenance,
    pub target_source_label: String,
    pub oracle_usage: OracleUsage,
    pub attempts: Vec<ExperienceAttempt>,
    pub held_out_cohorts: Vec<HeldOutCohortOutcome>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetCohortSpec {
    pub experiment_id: String,
    pub source_repo: String,
    pub source_revision: String,
    pub campaign_id: String,
    pub aggregate_budget_units: u64,
    pub cost_basis: String,
    pub arms: Vec<TargetCohortArmInput>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetCompliance {
    WithinBudget,
    ExceedsBudget,
    UnverifiableUnknownCost,
}

impl BudgetCompliance {
    pub fn name(self) -> &'static str {
        match self {
            Self::WithinBudget => "within_budget",
            Self::ExceedsBudget => "exceeds_budget",
            Self::UnverifiableUnknownCost => "unverifiable_unknown_cost",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CostAggregate {
    pub acquisition_known_units: u64,
    pub generation_known_units: u64,
    pub labeling_known_units: u64,
    pub filtering_known_units: u64,
    pub training_known_units: u64,
    pub evaluation_known_units: u64,
    pub known_sum_units: u64,
    pub exact_total_units: Option<u64>,
    pub unknown_cost_attempts: usize,
    pub unknown_categories: Vec<String>,
    pub budget_compliance: BudgetCompliance,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RatioMetric {
    pub numerator: u64,
    pub denominator: u64,
    /// Rounded integer basis points (0..=10000); None when denominator == 0.
    pub rate_bps: Option<u64>,
}

impl RatioMetric {
    pub fn new(numerator: u64, denominator: u64) -> Self {
        let rate_bps = if denominator == 0 {
            None
        } else {
            let scaled = (u128::from(numerator) * 10_000 + u128::from(denominator) / 2)
                / u128::from(denominator);
            Some(u64::try_from(scaled).expect("ratio bps fits u64"))
        };
        Self {
            numerator,
            denominator,
            rate_bps,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AttemptPopulation {
    pub total: usize,
    pub selected: usize,
    pub budget_excluded: usize,
    pub rejected_target: usize,
    pub unsuccessful_rollout: usize,
    pub quarantined: usize,
    pub duplicate: usize,
    pub unknown_cost: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntermediateCurationMetrics {
    pub population: AttemptPopulation,
    pub eligible_attempts: usize,
    pub selected_over_total: RatioMetric,
    pub selected_over_eligible: RatioMetric,
    pub eligible_over_total: RatioMetric,
    pub deduplication_rate: RatioMetric,
    pub family_coverage: RatioMetric,
    pub selected_families: Vec<String>,
    pub eligible_families: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CohortOutcomeSummary {
    pub outcome: HeldOutCohortOutcome,
    pub pass_rate: RatioMetric,
    pub baseline_pass_rate: RatioMetric,
    pub delta_vs_baseline_episodes: i64,
    pub delta_vs_baseline_bps: Option<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeldOutOutcomeAggregate {
    pub distinct_cohorts: usize,
    pub all_cohorts_independently_checked: bool,
    pub evaluated_episodes: u64,
    pub passed_episodes: u64,
    pub failed_episodes: u64,
    pub errored_episodes: u64,
    pub solo_regression_episodes: u64,
    pub baseline_passed_episodes: u64,
    pub pass_rate: RatioMetric,
    pub baseline_pass_rate: RatioMetric,
    pub delta_vs_baseline_episodes: i64,
    pub delta_vs_baseline_bps: Option<i64>,
    pub cohorts: Vec<CohortOutcomeSummary>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetCohortArmReport {
    pub arm_id: String,
    pub target_provenance: TargetProvenance,
    pub target_source_label: String,
    pub oracle_usage: OracleUsage,
    pub selected_work_costs: CostAggregate,
    pub excluded_and_unsuccessful_work_costs: CostAggregate,
    pub all_work_costs: CostAggregate,
    pub curation_metrics: IntermediateCurationMetrics,
    pub held_out_outcomes: HeldOutOutcomeAggregate,
    pub attempts: Vec<ExperienceAttempt>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CohortPairDelta {
    pub cohort_id: String,
    pub family: String,
    pub split: HeldOutSplit,
    pub evaluated_episodes: u64,
    pub oracle_distilled_passed: u64,
    pub outcome_only_binary_passed: u64,
    pub pass_delta_binary_minus_oracle: i64,
    pub pass_rate_delta_bps: Option<i64>,
    pub oracle_distilled_solo_regressions: u64,
    pub outcome_only_binary_solo_regressions: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchedBudgetSummary {
    pub aggregate_budget_units: u64,
    pub oracle_distilled_selected_exact_units: Option<u64>,
    pub outcome_only_binary_selected_exact_units: Option<u64>,
    pub selected_unmatched_remainder_units: Option<u64>,
    pub selected_budget_matched: bool,
    pub oracle_distilled_all_work_known_floor_units: u64,
    pub outcome_only_binary_all_work_known_floor_units: u64,
    pub oracle_distilled_all_work_exact_units: Option<u64>,
    pub outcome_only_binary_all_work_exact_units: Option<u64>,
    pub all_work_fully_accounted: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetCohortComparisonResult {
    pub experiment_id: String,
    pub source_repo: String,
    pub source_revision: String,
    pub campaign_id: String,
    pub cost_basis: String,
    pub budget_summary: MatchedBudgetSummary,
    pub arms: Vec<TargetCohortArmReport>,
    pub cohort_deltas: Vec<CohortPairDelta>,
    pub aggregate_pass_delta_binary_minus_oracle: i64,
    pub aggregate_pass_rate_delta_bps: Option<i64>,
}

fn bounded(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_FIELD_BYTES
}

pub(crate) fn validate_opt_cost(value: Option<u64>, label: &str) -> Result<(), String> {
    if value.is_some_and(|v| v > MAX_COST_UNITS) {
        return Err(format!("{label} exceeds maximum bound ({MAX_COST_UNITS})"));
    }
    Ok(())
}

fn validate_cost_breakdown(costs: &CostBreakdown, label: &str) -> Result<(), String> {
    validate_opt_cost(
        costs.acquisition_units,
        &format!("{label}.acquisition_units"),
    )?;
    validate_opt_cost(costs.generation_units, &format!("{label}.generation_units"))?;
    validate_opt_cost(costs.labeling_units, &format!("{label}.labeling_units"))?;
    validate_opt_cost(costs.filtering_units, &format!("{label}.filtering_units"))?;
    validate_opt_cost(costs.training_units, &format!("{label}.training_units"))?;
    validate_opt_cost(costs.evaluation_units, &format!("{label}.evaluation_units"))?;
    Ok(())
}

pub fn validate_target_cohort_spec(spec: &TargetCohortSpec) -> Result<(), String> {
    for (label, value) in [
        ("experiment_id", &spec.experiment_id),
        ("source_repo", &spec.source_repo),
        ("source_revision", &spec.source_revision),
        ("campaign_id", &spec.campaign_id),
        ("cost_basis", &spec.cost_basis),
    ] {
        if !bounded(value) {
            return Err(format!(
                "{label} must be nonempty and at most {MAX_FIELD_BYTES} UTF-8 bytes"
            ));
        }
    }
    if spec.aggregate_budget_units > MAX_BUDGET_UNITS {
        return Err(format!(
            "aggregate_budget_units exceeds maximum bound ({MAX_BUDGET_UNITS})"
        ));
    }
    if spec.arms.len() != 2 {
        return Err(format!(
            "target cohort comparison requires exactly 2 arms (got {})",
            spec.arms.len()
        ));
    }

    let mut seen_arm_ids = BTreeSet::new();
    let mut seen_provenances = BTreeSet::new();

    for arm in &spec.arms {
        if !bounded(&arm.arm_id) || !bounded(&arm.target_source_label) {
            return Err("arm_id and target_source_label must be bounded and nonempty".into());
        }
        if !seen_arm_ids.insert(&arm.arm_id) {
            return Err(format!("duplicate arm_id {:?}", arm.arm_id));
        }
        if !seen_provenances.insert(arm.target_provenance) {
            return Err("arms must cover both oracle_distilled and outcome_only_binary".into());
        }
        match arm.target_provenance {
            TargetProvenance::OutcomeOnlyBinary => {
                if arm.oracle_usage.total_oracle_signals() != 0 {
                    return Err(format!(
                        "arm {:?} declares outcome_only_binary but reports non-zero oracle usage (rules_choice={}, plan_exec={}, teacher={})",
                        arm.arm_id,
                        arm.oracle_usage.rules_choice_calls,
                        arm.oracle_usage.plan_exec_weights_used,
                        arm.oracle_usage.teacher_calls
                    ));
                }
            }
            TargetProvenance::OracleDistilled => {
                if arm.oracle_usage.total_oracle_signals() == 0 {
                    return Err(format!(
                        "arm {:?} declares oracle_distilled but reports zero oracle/rule/teacher calls",
                        arm.arm_id
                    ));
                }
            }
        }
        if arm.attempts.is_empty() || arm.attempts.len() > MAX_ATTEMPTS_PER_ARM {
            return Err(format!(
                "arm {:?} must contain 1..={MAX_ATTEMPTS_PER_ARM} attempts",
                arm.arm_id
            ));
        }
        let mut attempt_ids = BTreeSet::new();
        for attempt in &arm.attempts {
            for (field, value) in [
                ("attempt_id", &attempt.attempt_id),
                ("scenario_id", &attempt.scenario_id),
                ("family", &attempt.family),
                ("content_key", &attempt.content_key),
            ] {
                if !bounded(value) {
                    return Err(format!(
                        "arm {:?} attempt {:?} field {field} must be bounded and nonempty",
                        arm.arm_id, attempt.attempt_id
                    ));
                }
            }
            if !attempt_ids.insert(&attempt.attempt_id) {
                return Err(format!(
                    "arm {:?} contains duplicate attempt_id {:?}",
                    arm.arm_id, attempt.attempt_id
                ));
            }
            validate_cost_breakdown(&attempt.costs, &attempt.attempt_id)?;
            if attempt.outcome == AttemptOutcome::Selected && !attempt.costs.is_complete() {
                return Err(format!(
                    "arm {:?} attempt {:?} is marked selected with unknown cost field(s): {:?}",
                    arm.arm_id,
                    attempt.attempt_id,
                    attempt.costs.unknown_categories()
                ));
            }
            if attempt.outcome == AttemptOutcome::UnknownCost && attempt.costs.is_complete() {
                return Err(format!(
                    "arm {:?} attempt {:?} is marked unknown_cost but all 6 cost categories are known",
                    arm.arm_id, attempt.attempt_id
                ));
            }
        }

        if arm.held_out_cohorts.len() < 2 || arm.held_out_cohorts.len() > MAX_COHORTS_PER_ARM {
            return Err(format!(
                "arm {:?} must include 2..={MAX_COHORTS_PER_ARM} distinct held-out cohorts",
                arm.arm_id
            ));
        }
        let mut cohort_ids = BTreeSet::new();
        for cohort in &arm.held_out_cohorts {
            for (field, value) in [
                ("cohort_id", &cohort.cohort_id),
                ("family", &cohort.family),
                ("checker_id", &cohort.checker_id),
            ] {
                if !bounded(value) {
                    return Err(format!(
                        "arm {:?} cohort {:?} field {field} must be bounded and nonempty",
                        arm.arm_id, cohort.cohort_id
                    ));
                }
            }
            if !cohort_ids.insert(&cohort.cohort_id) {
                return Err(format!(
                    "arm {:?} contains duplicate cohort_id {:?}",
                    arm.arm_id, cohort.cohort_id
                ));
            }
            if cohort.evaluated_episodes == 0 || cohort.evaluated_episodes > MAX_EPISODES_PER_COHORT
            {
                return Err(format!(
                    "arm {:?} cohort {:?} evaluated_episodes must be in 1..={MAX_EPISODES_PER_COHORT}",
                    arm.arm_id, cohort.cohort_id
                ));
            }
            let accounted = cohort
                .passed_episodes
                .checked_add(cohort.failed_episodes)
                .and_then(|v| v.checked_add(cohort.errored_episodes));
            if accounted != Some(cohort.evaluated_episodes) {
                return Err(format!(
                    "arm {:?} cohort {:?} passed+failed+errored must equal evaluated_episodes ({})",
                    arm.arm_id, cohort.cohort_id, cohort.evaluated_episodes
                ));
            }
            if cohort.baseline_passed_episodes > cohort.evaluated_episodes {
                return Err(format!(
                    "arm {:?} cohort {:?} baseline_passed_episodes exceeds evaluated_episodes",
                    arm.arm_id, cohort.cohort_id
                ));
            }
            if cohort.solo_regression_episodes > cohort.evaluated_episodes {
                return Err(format!(
                    "arm {:?} cohort {:?} solo_regression_episodes exceeds evaluated_episodes",
                    arm.arm_id, cohort.cohort_id
                ));
            }
            match cohort.source_status {
                OutcomeSourceStatus::ImportedOwnerReceipt => {
                    let valid = cohort.receipt_sha256.as_deref().is_some_and(is_sha256_hex);
                    if !valid {
                        return Err(format!(
                            "arm {:?} cohort {:?} declares imported_owner_receipt without a valid 64-hex receipt_sha256",
                            arm.arm_id, cohort.cohort_id
                        ));
                    }
                }
                OutcomeSourceStatus::AuthoredFixtureIllustrative => {
                    if cohort.receipt_sha256.is_some() {
                        return Err(format!(
                            "arm {:?} cohort {:?} declares authored_fixture_illustrative and must not carry receipt_sha256",
                            arm.arm_id, cohort.cohort_id
                        ));
                    }
                }
            }
        }
    }

    // Both arms must be paired on identical held-out cohort definitions and denominators.
    fn map_cohorts(arm: &TargetCohortArmInput) -> BTreeMap<&str, (&str, HeldOutSplit, u64, u64)> {
        arm.held_out_cohorts
            .iter()
            .map(|c| {
                (
                    c.cohort_id.as_str(),
                    (
                        c.family.as_str(),
                        c.split,
                        c.evaluated_episodes,
                        c.baseline_passed_episodes,
                    ),
                )
            })
            .collect()
    }
    if map_cohorts(&spec.arms[0]) != map_cohorts(&spec.arms[1]) {
        return Err(
            "both arms must share identical held-out cohort IDs, families, splits, evaluated_episodes and baseline counts"
                .into(),
        );
    }

    Ok(())
}

fn parse_cost_breakdown(
    obj: &crate::json::JsonObject,
    label: &str,
) -> Result<CostBreakdown, String> {
    reject_unknown_keys(
        obj,
        &[
            "acquisition_units",
            "generation_units",
            "labeling_units",
            "filtering_units",
            "training_units",
            "evaluation_units",
        ],
        label,
    )?;
    Ok(CostBreakdown {
        acquisition_units: opt_u64(obj, "acquisition_units", label)?,
        generation_units: opt_u64(obj, "generation_units", label)?,
        labeling_units: opt_u64(obj, "labeling_units", label)?,
        filtering_units: opt_u64(obj, "filtering_units", label)?,
        training_units: opt_u64(obj, "training_units", label)?,
        evaluation_units: opt_u64(obj, "evaluation_units", label)?,
    })
}

pub fn parse_target_cohort_spec_json(raw: &str) -> Result<TargetCohortSpec, String> {
    let parsed = parse_json(raw)?;
    let root = as_object(&parsed, "spec")?;
    reject_unknown_keys(
        root,
        &[
            "schema",
            "experiment_id",
            "source_repo",
            "source_revision",
            "campaign_id",
            "aggregate_budget_units",
            "cost_basis",
            "arms",
        ],
        "spec",
    )?;
    let schema = req_str(root, "schema", "spec")?;
    if schema != TARGET_COHORT_INPUT_SCHEMA {
        return Err(format!(
            "unsupported spec schema {schema:?}; expected {TARGET_COHORT_INPUT_SCHEMA:?}"
        ));
    }
    let raw_arms = req_array(root, "arms", "spec")?;
    if raw_arms.len() != 2 {
        return Err(format!(
            "spec.arms must contain exactly 2 arms (got {})",
            raw_arms.len()
        ));
    }
    let mut arms = Vec::with_capacity(2);
    for (ai, arm_val) in raw_arms.iter().enumerate() {
        let arm_label = format!("spec.arms[{ai}]");
        let arm_obj = as_object(arm_val, &arm_label)?;
        reject_unknown_keys(
            arm_obj,
            &[
                "arm_id",
                "target_provenance",
                "target_source_label",
                "oracle_usage",
                "attempts",
                "held_out_cohorts",
            ],
            &arm_label,
        )?;
        let oracle_label = format!("{arm_label}.oracle_usage");
        let oracle_obj = req_object(arm_obj, "oracle_usage", &arm_label)?;
        reject_unknown_keys(
            oracle_obj,
            &[
                "rules_choice_calls",
                "plan_exec_weights_used",
                "teacher_calls",
                "optimizer_updates",
            ],
            &oracle_label,
        )?;
        let raw_attempts = req_array(arm_obj, "attempts", &arm_label)?;
        if raw_attempts.is_empty() || raw_attempts.len() > MAX_ATTEMPTS_PER_ARM {
            return Err(format!(
                "{arm_label}.attempts must contain 1..={MAX_ATTEMPTS_PER_ARM} items"
            ));
        }
        let mut attempts = Vec::with_capacity(raw_attempts.len());
        for (ti, att_val) in raw_attempts.iter().enumerate() {
            let att_label = format!("{arm_label}.attempts[{ti}]");
            let att_obj = as_object(att_val, &att_label)?;
            reject_unknown_keys(
                att_obj,
                &[
                    "attempt_id",
                    "scenario_id",
                    "family",
                    "content_key",
                    "outcome",
                    "costs",
                ],
                &att_label,
            )?;
            let costs_obj = req_object(att_obj, "costs", &att_label)?;
            attempts.push(ExperienceAttempt {
                attempt_id: req_str(att_obj, "attempt_id", &att_label)?,
                scenario_id: req_str(att_obj, "scenario_id", &att_label)?,
                family: req_str(att_obj, "family", &att_label)?,
                content_key: req_str(att_obj, "content_key", &att_label)?,
                outcome: AttemptOutcome::parse(&req_str(att_obj, "outcome", &att_label)?)?,
                costs: parse_cost_breakdown(costs_obj, &format!("{att_label}.costs"))?,
            });
        }

        let raw_cohorts = req_array(arm_obj, "held_out_cohorts", &arm_label)?;
        if raw_cohorts.len() < 2 || raw_cohorts.len() > MAX_COHORTS_PER_ARM {
            return Err(format!(
                "{arm_label}.held_out_cohorts must contain 2..={MAX_COHORTS_PER_ARM} items"
            ));
        }
        let mut held_out_cohorts = Vec::with_capacity(raw_cohorts.len());
        for (ci, c_val) in raw_cohorts.iter().enumerate() {
            let c_label = format!("{arm_label}.held_out_cohorts[{ci}]");
            let c_obj = as_object(c_val, &c_label)?;
            reject_unknown_keys(
                c_obj,
                &[
                    "cohort_id",
                    "family",
                    "split",
                    "checker_id",
                    "independent_of_target_generator",
                    "source_status",
                    "receipt_sha256",
                    "evaluated_episodes",
                    "passed_episodes",
                    "failed_episodes",
                    "errored_episodes",
                    "solo_regression_episodes",
                    "baseline_passed_episodes",
                ],
                &c_label,
            )?;
            held_out_cohorts.push(HeldOutCohortOutcome {
                cohort_id: req_str(c_obj, "cohort_id", &c_label)?,
                family: req_str(c_obj, "family", &c_label)?,
                split: HeldOutSplit::parse(&req_str(c_obj, "split", &c_label)?)?,
                checker_id: req_str(c_obj, "checker_id", &c_label)?,
                independent_of_target_generator: req_bool(
                    c_obj,
                    "independent_of_target_generator",
                    &c_label,
                )?,
                source_status: OutcomeSourceStatus::parse(&req_str(
                    c_obj,
                    "source_status",
                    &c_label,
                )?)?,
                receipt_sha256: opt_str(c_obj, "receipt_sha256", &c_label)?,
                evaluated_episodes: req_u64(c_obj, "evaluated_episodes", &c_label)?,
                passed_episodes: req_u64(c_obj, "passed_episodes", &c_label)?,
                failed_episodes: req_u64(c_obj, "failed_episodes", &c_label)?,
                errored_episodes: req_u64(c_obj, "errored_episodes", &c_label)?,
                solo_regression_episodes: req_u64(c_obj, "solo_regression_episodes", &c_label)?,
                baseline_passed_episodes: req_u64(c_obj, "baseline_passed_episodes", &c_label)?,
            });
        }

        arms.push(TargetCohortArmInput {
            arm_id: req_str(arm_obj, "arm_id", &arm_label)?,
            target_provenance: TargetProvenance::parse(&req_str(
                arm_obj,
                "target_provenance",
                &arm_label,
            )?)?,
            target_source_label: req_str(arm_obj, "target_source_label", &arm_label)?,
            oracle_usage: OracleUsage {
                rules_choice_calls: req_u64(oracle_obj, "rules_choice_calls", &oracle_label)?,
                plan_exec_weights_used: req_u64(
                    oracle_obj,
                    "plan_exec_weights_used",
                    &oracle_label,
                )?,
                teacher_calls: req_u64(oracle_obj, "teacher_calls", &oracle_label)?,
                optimizer_updates: req_u64(oracle_obj, "optimizer_updates", &oracle_label)?,
            },
            attempts,
            held_out_cohorts,
        });
    }

    let spec = TargetCohortSpec {
        experiment_id: req_str(root, "experiment_id", "spec")?,
        source_repo: req_str(root, "source_repo", "spec")?,
        source_revision: req_str(root, "source_revision", "spec")?,
        campaign_id: req_str(root, "campaign_id", "spec")?,
        aggregate_budget_units: req_u64(root, "aggregate_budget_units", "spec")?,
        cost_basis: req_str(root, "cost_basis", "spec")?,
        arms,
    };
    validate_target_cohort_spec(&spec)?;
    Ok(spec)
}

fn aggregate_costs<'a, I>(attempts: I, budget_units: u64) -> CostAggregate
where
    I: IntoIterator<Item = &'a ExperienceAttempt>,
{
    let mut acq = 0u64;
    let mut gen = 0u64;
    let mut lab = 0u64;
    let mut fil = 0u64;
    let mut trn = 0u64;
    let mut evl = 0u64;
    let mut unknown_attempts = 0usize;
    let mut unknown_cats: BTreeSet<&'static str> = BTreeSet::new();

    for attempt in attempts {
        let c = &attempt.costs;
        acq += c.acquisition_units.unwrap_or(0);
        gen += c.generation_units.unwrap_or(0);
        lab += c.labeling_units.unwrap_or(0);
        fil += c.filtering_units.unwrap_or(0);
        trn += c.training_units.unwrap_or(0);
        evl += c.evaluation_units.unwrap_or(0);
        if !c.is_complete() {
            unknown_attempts += 1;
            for cat in c.unknown_categories() {
                unknown_cats.insert(cat);
            }
        }
    }

    let known_sum = acq + gen + lab + fil + trn + evl;
    let exact_total = if unknown_attempts == 0 {
        Some(known_sum)
    } else {
        None
    };
    let budget_compliance = if known_sum > budget_units {
        BudgetCompliance::ExceedsBudget
    } else if exact_total.is_none() {
        BudgetCompliance::UnverifiableUnknownCost
    } else {
        BudgetCompliance::WithinBudget
    };

    CostAggregate {
        acquisition_known_units: acq,
        generation_known_units: gen,
        labeling_known_units: lab,
        filtering_known_units: fil,
        training_known_units: trn,
        evaluation_known_units: evl,
        known_sum_units: known_sum,
        exact_total_units: exact_total,
        unknown_cost_attempts: unknown_attempts,
        unknown_categories: unknown_cats.into_iter().map(String::from).collect(),
        budget_compliance,
    }
}

fn summarize_arm(arm: &TargetCohortArmInput, budget_units: u64) -> TargetCohortArmReport {
    let selected_work_costs = aggregate_costs(
        arm.attempts
            .iter()
            .filter(|a| a.outcome == AttemptOutcome::Selected),
        budget_units,
    );
    let excluded_and_unsuccessful_work_costs = aggregate_costs(
        arm.attempts
            .iter()
            .filter(|a| a.outcome != AttemptOutcome::Selected),
        budget_units,
    );
    let all_work_costs = aggregate_costs(arm.attempts.iter(), budget_units);

    let mut pop = AttemptPopulation::default();
    let mut selected_families = BTreeSet::new();
    let mut eligible_families = BTreeSet::new();

    for attempt in &arm.attempts {
        pop.total += 1;
        match attempt.outcome {
            AttemptOutcome::Selected => {
                pop.selected += 1;
                selected_families.insert(attempt.family.clone());
                eligible_families.insert(attempt.family.clone());
            }
            AttemptOutcome::BudgetExcluded => {
                pop.budget_excluded += 1;
                eligible_families.insert(attempt.family.clone());
            }
            AttemptOutcome::RejectedTarget => pop.rejected_target += 1,
            AttemptOutcome::UnsuccessfulRollout => pop.unsuccessful_rollout += 1,
            AttemptOutcome::Quarantined => pop.quarantined += 1,
            AttemptOutcome::Duplicate => pop.duplicate += 1,
            AttemptOutcome::UnknownCost => pop.unknown_cost += 1,
        }
    }

    let eligible_attempts = pop.selected + pop.budget_excluded;
    let dedup_denom = (eligible_attempts + pop.duplicate) as u64;
    let curation_metrics = IntermediateCurationMetrics {
        selected_over_total: RatioMetric::new(pop.selected as u64, pop.total as u64),
        selected_over_eligible: RatioMetric::new(pop.selected as u64, eligible_attempts as u64),
        eligible_over_total: RatioMetric::new(eligible_attempts as u64, pop.total as u64),
        deduplication_rate: RatioMetric::new(pop.duplicate as u64, dedup_denom),
        family_coverage: RatioMetric::new(
            selected_families.len() as u64,
            eligible_families.len() as u64,
        ),
        selected_families: selected_families.into_iter().collect(),
        eligible_families: eligible_families.into_iter().collect(),
        eligible_attempts,
        population: pop,
    };

    let mut total_eval = 0u64;
    let mut total_pass = 0u64;
    let mut total_fail = 0u64;
    let mut total_err = 0u64;
    let mut total_solo_reg = 0u64;
    let mut total_base = 0u64;

    let cohorts: Vec<CohortOutcomeSummary> = arm
        .held_out_cohorts
        .iter()
        .map(|c| {
            total_eval += c.evaluated_episodes;
            total_pass += c.passed_episodes;
            total_fail += c.failed_episodes;
            total_err += c.errored_episodes;
            total_solo_reg += c.solo_regression_episodes;
            total_base += c.baseline_passed_episodes;
            let pass_rate = RatioMetric::new(c.passed_episodes, c.evaluated_episodes);
            let baseline_pass_rate =
                RatioMetric::new(c.baseline_passed_episodes, c.evaluated_episodes);
            let delta_vs_baseline_episodes = i64::try_from(c.passed_episodes)
                .expect("passed fits i64")
                - i64::try_from(c.baseline_passed_episodes).expect("baseline fits i64");
            let delta_vs_baseline_bps = match (pass_rate.rate_bps, baseline_pass_rate.rate_bps) {
                (Some(a), Some(b)) => Some(a as i64 - b as i64),
                _ => None,
            };
            CohortOutcomeSummary {
                outcome: c.clone(),
                pass_rate,
                baseline_pass_rate,
                delta_vs_baseline_episodes,
                delta_vs_baseline_bps,
            }
        })
        .collect();

    let agg_pass_rate = RatioMetric::new(total_pass, total_eval);
    let agg_base_rate = RatioMetric::new(total_base, total_eval);
    let agg_delta_ep = i64::try_from(total_pass).expect("passed fits i64")
        - i64::try_from(total_base).expect("baseline fits i64");
    let agg_delta_bps = match (agg_pass_rate.rate_bps, agg_base_rate.rate_bps) {
        (Some(a), Some(b)) => Some(a as i64 - b as i64),
        _ => None,
    };

    let all_independent = cohorts
        .iter()
        .all(|c| c.outcome.independent_of_target_generator);
    let held_out_outcomes = HeldOutOutcomeAggregate {
        distinct_cohorts: cohorts.len(),
        all_cohorts_independently_checked: all_independent,
        evaluated_episodes: total_eval,
        passed_episodes: total_pass,
        failed_episodes: total_fail,
        errored_episodes: total_err,
        solo_regression_episodes: total_solo_reg,
        baseline_passed_episodes: total_base,
        pass_rate: agg_pass_rate,
        baseline_pass_rate: agg_base_rate,
        delta_vs_baseline_episodes: agg_delta_ep,
        delta_vs_baseline_bps: agg_delta_bps,
        cohorts,
    };

    TargetCohortArmReport {
        arm_id: arm.arm_id.clone(),
        target_provenance: arm.target_provenance,
        target_source_label: arm.target_source_label.clone(),
        oracle_usage: arm.oracle_usage.clone(),
        selected_work_costs,
        excluded_and_unsuccessful_work_costs,
        all_work_costs,
        curation_metrics,
        held_out_outcomes,
        attempts: arm.attempts.clone(),
    }
}

pub fn compare_target_cohorts(
    spec: &TargetCohortSpec,
) -> Result<TargetCohortComparisonResult, String> {
    validate_target_cohort_spec(spec)?;

    let mut reports: Vec<TargetCohortArmReport> = spec
        .arms
        .iter()
        .map(|arm| summarize_arm(arm, spec.aggregate_budget_units))
        .collect();
    // Canonical deterministic ordering: oracle_distilled first, outcome_only_binary second.
    reports.sort_by_key(|r| r.target_provenance);

    let oracle_arm = &reports[0];
    let binary_arm = &reports[1];
    debug_assert_eq!(
        oracle_arm.target_provenance,
        TargetProvenance::OracleDistilled
    );
    debug_assert_eq!(
        binary_arm.target_provenance,
        TargetProvenance::OutcomeOnlyBinary
    );

    let selected_unmatched_remainder = match (
        oracle_arm.selected_work_costs.exact_total_units,
        binary_arm.selected_work_costs.exact_total_units,
    ) {
        (Some(a), Some(b)) => Some(a.abs_diff(b)),
        _ => None,
    };
    let selected_budget_matched = oracle_arm.selected_work_costs.budget_compliance
        == BudgetCompliance::WithinBudget
        && binary_arm.selected_work_costs.budget_compliance == BudgetCompliance::WithinBudget
        && selected_unmatched_remainder == Some(0);
    let all_work_fully_accounted = oracle_arm.all_work_costs.exact_total_units.is_some()
        && binary_arm.all_work_costs.exact_total_units.is_some();

    let budget_summary = MatchedBudgetSummary {
        aggregate_budget_units: spec.aggregate_budget_units,
        oracle_distilled_selected_exact_units: oracle_arm.selected_work_costs.exact_total_units,
        outcome_only_binary_selected_exact_units: binary_arm.selected_work_costs.exact_total_units,
        selected_unmatched_remainder_units: selected_unmatched_remainder,
        selected_budget_matched,
        oracle_distilled_all_work_known_floor_units: oracle_arm.all_work_costs.known_sum_units,
        outcome_only_binary_all_work_known_floor_units: binary_arm.all_work_costs.known_sum_units,
        oracle_distilled_all_work_exact_units: oracle_arm.all_work_costs.exact_total_units,
        outcome_only_binary_all_work_exact_units: binary_arm.all_work_costs.exact_total_units,
        all_work_fully_accounted,
    };

    let binary_by_cohort: BTreeMap<&str, &CohortOutcomeSummary> = binary_arm
        .held_out_outcomes
        .cohorts
        .iter()
        .map(|c| (c.outcome.cohort_id.as_str(), c))
        .collect();

    let mut cohort_deltas = Vec::with_capacity(oracle_arm.held_out_outcomes.cohorts.len());
    for oc in &oracle_arm.held_out_outcomes.cohorts {
        let bc = binary_by_cohort[oc.outcome.cohort_id.as_str()];
        let pass_delta = i64::try_from(bc.outcome.passed_episodes).expect("passed fits i64")
            - i64::try_from(oc.outcome.passed_episodes).expect("passed fits i64");
        let rate_delta = match (bc.pass_rate.rate_bps, oc.pass_rate.rate_bps) {
            (Some(b), Some(o)) => Some(b as i64 - o as i64),
            _ => None,
        };
        cohort_deltas.push(CohortPairDelta {
            cohort_id: oc.outcome.cohort_id.clone(),
            family: oc.outcome.family.clone(),
            split: oc.outcome.split,
            evaluated_episodes: oc.outcome.evaluated_episodes,
            oracle_distilled_passed: oc.outcome.passed_episodes,
            outcome_only_binary_passed: bc.outcome.passed_episodes,
            pass_delta_binary_minus_oracle: pass_delta,
            pass_rate_delta_bps: rate_delta,
            oracle_distilled_solo_regressions: oc.outcome.solo_regression_episodes,
            outcome_only_binary_solo_regressions: bc.outcome.solo_regression_episodes,
        });
    }

    let agg_pass_delta = i64::try_from(binary_arm.held_out_outcomes.passed_episodes)
        .expect("passed fits i64")
        - i64::try_from(oracle_arm.held_out_outcomes.passed_episodes).expect("passed fits i64");
    let agg_rate_delta = match (
        binary_arm.held_out_outcomes.pass_rate.rate_bps,
        oracle_arm.held_out_outcomes.pass_rate.rate_bps,
    ) {
        (Some(b), Some(o)) => Some(b as i64 - o as i64),
        _ => None,
    };

    Ok(TargetCohortComparisonResult {
        experiment_id: spec.experiment_id.clone(),
        source_repo: spec.source_repo.clone(),
        source_revision: spec.source_revision.clone(),
        campaign_id: spec.campaign_id.clone(),
        cost_basis: spec.cost_basis.clone(),
        budget_summary,
        arms: reports,
        cohort_deltas,
        aggregate_pass_delta_binary_minus_oracle: agg_pass_delta,
        aggregate_pass_rate_delta_bps: agg_rate_delta,
    })
}

fn cost_breakdown_json(c: &CostBreakdown) -> String {
    format!(
        "{{\"acquisition_units\":{},\"generation_units\":{},\"labeling_units\":{},\"filtering_units\":{},\"training_units\":{},\"evaluation_units\":{}}}",
        fmt_opt_u64(c.acquisition_units),
        fmt_opt_u64(c.generation_units),
        fmt_opt_u64(c.labeling_units),
        fmt_opt_u64(c.filtering_units),
        fmt_opt_u64(c.training_units),
        fmt_opt_u64(c.evaluation_units)
    )
}

fn attempt_json(a: &ExperienceAttempt) -> String {
    format!(
        "{{\"attempt_id\":{},\"scenario_id\":{},\"family\":{},\"content_key\":{},\"outcome\":{},\"costs\":{}}}",
        quoted(&a.attempt_id),
        quoted(&a.scenario_id),
        quoted(&a.family),
        quoted(&a.content_key),
        quoted(a.outcome.name()),
        cost_breakdown_json(&a.costs)
    )
}

fn held_out_cohort_json(c: &HeldOutCohortOutcome) -> String {
    format!(
        "{{\"cohort_id\":{},\"family\":{},\"split\":{},\"checker_id\":{},\"independent_of_target_generator\":{},\"source_status\":{},\"receipt_sha256\":{},\"evaluated_episodes\":{},\"passed_episodes\":{},\"failed_episodes\":{},\"errored_episodes\":{},\"solo_regression_episodes\":{},\"baseline_passed_episodes\":{}}}",
        quoted(&c.cohort_id),
        quoted(&c.family),
        quoted(c.split.name()),
        quoted(&c.checker_id),
        c.independent_of_target_generator,
        quoted(c.source_status.name()),
        opt_quoted(c.receipt_sha256.as_deref()),
        c.evaluated_episodes,
        c.passed_episodes,
        c.failed_episodes,
        c.errored_episodes,
        c.solo_regression_episodes,
        c.baseline_passed_episodes
    )
}

fn oracle_usage_json(u: &OracleUsage) -> String {
    format!(
        "{{\"rules_choice_calls\":{},\"plan_exec_weights_used\":{},\"teacher_calls\":{},\"optimizer_updates\":{}}}",
        u.rules_choice_calls, u.plan_exec_weights_used, u.teacher_calls, u.optimizer_updates
    )
}

fn cost_aggregate_json(c: &CostAggregate) -> String {
    let cats: Vec<_> = c.unknown_categories.iter().map(|s| quoted(s)).collect();
    format!(
        "{{\"acquisition_known_units\":{},\"generation_known_units\":{},\"labeling_known_units\":{},\"filtering_known_units\":{},\"training_known_units\":{},\"evaluation_known_units\":{},\"known_sum_units\":{},\"exact_total_units\":{},\"unknown_cost_attempts\":{},\"unknown_categories\":[{}],\"budget_compliance\":{}}}",
        c.acquisition_known_units,
        c.generation_known_units,
        c.labeling_known_units,
        c.filtering_known_units,
        c.training_known_units,
        c.evaluation_known_units,
        c.known_sum_units,
        fmt_opt_u64(c.exact_total_units),
        c.unknown_cost_attempts,
        cats.join(","),
        quoted(c.budget_compliance.name())
    )
}

fn ratio_json(r: RatioMetric) -> String {
    format!(
        "{{\"numerator\":{},\"denominator\":{},\"rate_bps\":{}}}",
        r.numerator,
        r.denominator,
        fmt_opt_u64(r.rate_bps)
    )
}

pub fn target_cohort_spec_json(spec: &TargetCohortSpec) -> String {
    let arms: Vec<_> = spec
        .arms
        .iter()
        .map(|arm| {
            let attempts: Vec<_> = arm.attempts.iter().map(attempt_json).collect();
            let cohorts: Vec<_> = arm
                .held_out_cohorts
                .iter()
                .map(held_out_cohort_json)
                .collect();
            format!(
                "{{\"arm_id\":{},\"target_provenance\":{},\"target_source_label\":{},\"oracle_usage\":{},\"attempts\":[{}],\"held_out_cohorts\":[{}]}}",
                quoted(&arm.arm_id),
                quoted(arm.target_provenance.name()),
                quoted(&arm.target_source_label),
                oracle_usage_json(&arm.oracle_usage),
                attempts.join(",\n"),
                cohorts.join(",\n")
            )
        })
        .collect();
    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"source_repo\":{},\"source_revision\":{},\"campaign_id\":{},\"aggregate_budget_units\":{},\"cost_basis\":{},\"arms\":[{}]}}\n",
        quoted(TARGET_COHORT_INPUT_SCHEMA),
        quoted(&spec.experiment_id),
        quoted(&spec.source_repo),
        quoted(&spec.source_revision),
        quoted(&spec.campaign_id),
        spec.aggregate_budget_units,
        quoted(&spec.cost_basis),
        arms.join(",\n")
    )
}

pub fn target_cohort_results_json(result: &TargetCohortComparisonResult) -> String {
    let b = &result.budget_summary;
    let arms: Vec<_> = result
        .arms
        .iter()
        .map(|arm| {
            let cm = &arm.curation_metrics;
            let p = &cm.population;
            let sel_fams: Vec<_> = cm.selected_families.iter().map(|s| quoted(s)).collect();
            let elig_fams: Vec<_> = cm.eligible_families.iter().map(|s| quoted(s)).collect();
            let ho = &arm.held_out_outcomes;
            let cohorts: Vec<_> = ho
                .cohorts
                .iter()
                .map(|c| {
                    format!(
                        "{{\"outcome\":{},\"pass_rate\":{},\"baseline_pass_rate\":{},\"delta_vs_baseline_episodes\":{},\"delta_vs_baseline_bps\":{}}}",
                        held_out_cohort_json(&c.outcome),
                        ratio_json(c.pass_rate),
                        ratio_json(c.baseline_pass_rate),
                        c.delta_vs_baseline_episodes,
                        fmt_opt_i64(c.delta_vs_baseline_bps)
                    )
                })
                .collect();
            let attempts: Vec<_> = arm.attempts.iter().map(attempt_json).collect();

            format!(
                "{{\"arm_id\":{},\"target_provenance\":{},\"target_source_label\":{},\"oracle_usage\":{},\"selected_work_costs\":{},\"excluded_and_unsuccessful_work_costs\":{},\"all_work_costs\":{},\"intermediate_curation_metrics\":{{\"metric_class\":\"non_outcome_intermediate\",\"population\":{{\"total\":{},\"selected\":{},\"budget_excluded\":{},\"rejected_target\":{},\"unsuccessful_rollout\":{},\"quarantined\":{},\"duplicate\":{},\"unknown_cost\":{}}},\"eligible_attempts\":{},\"selected_over_total\":{},\"selected_over_eligible\":{},\"eligible_over_total\":{},\"deduplication_rate\":{},\"family_coverage\":{},\"selected_families\":[{}],\"eligible_families\":[{}]}},\"held_out_task_outcomes\":{{\"metric_class\":\"independently_checked_task_outcomes\",\"distinct_cohorts\":{},\"all_cohorts_independently_checked\":{},\"evaluated_episodes\":{},\"passed_episodes\":{},\"failed_episodes\":{},\"errored_episodes\":{},\"solo_regression_episodes\":{},\"baseline_passed_episodes\":{},\"pass_rate\":{},\"baseline_pass_rate\":{},\"delta_vs_baseline_episodes\":{},\"delta_vs_baseline_bps\":{},\"cohorts\":[{}]}},\"attempts\":[{}]}}",
                quoted(&arm.arm_id),
                quoted(arm.target_provenance.name()),
                quoted(&arm.target_source_label),
                oracle_usage_json(&arm.oracle_usage),
                cost_aggregate_json(&arm.selected_work_costs),
                cost_aggregate_json(&arm.excluded_and_unsuccessful_work_costs),
                cost_aggregate_json(&arm.all_work_costs),
                p.total,
                p.selected,
                p.budget_excluded,
                p.rejected_target,
                p.unsuccessful_rollout,
                p.quarantined,
                p.duplicate,
                p.unknown_cost,
                cm.eligible_attempts,
                ratio_json(cm.selected_over_total),
                ratio_json(cm.selected_over_eligible),
                ratio_json(cm.eligible_over_total),
                ratio_json(cm.deduplication_rate),
                ratio_json(cm.family_coverage),
                sel_fams.join(","),
                elig_fams.join(","),
                ho.distinct_cohorts,
                ho.all_cohorts_independently_checked,
                ho.evaluated_episodes,
                ho.passed_episodes,
                ho.failed_episodes,
                ho.errored_episodes,
                ho.solo_regression_episodes,
                ho.baseline_passed_episodes,
                ratio_json(ho.pass_rate),
                ratio_json(ho.baseline_pass_rate),
                ho.delta_vs_baseline_episodes,
                fmt_opt_i64(ho.delta_vs_baseline_bps),
                cohorts.join(",\n"),
                attempts.join(",\n")
            )
        })
        .collect();

    let deltas: Vec<_> = result
        .cohort_deltas
        .iter()
        .map(|d| {
            format!(
                "{{\"cohort_id\":{},\"family\":{},\"split\":{},\"evaluated_episodes\":{},\"oracle_distilled_passed\":{},\"outcome_only_binary_passed\":{},\"pass_delta_binary_minus_oracle\":{},\"pass_rate_delta_bps\":{},\"oracle_distilled_solo_regressions\":{},\"outcome_only_binary_solo_regressions\":{}}}",
                quoted(&d.cohort_id),
                quoted(&d.family),
                quoted(d.split.name()),
                d.evaluated_episodes,
                d.oracle_distilled_passed,
                d.outcome_only_binary_passed,
                d.pass_delta_binary_minus_oracle,
                fmt_opt_i64(d.pass_rate_delta_bps),
                d.oracle_distilled_solo_regressions,
                d.outcome_only_binary_solo_regressions
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"source_repo\":{},\"source_revision\":{},\"campaign_id\":{},\"cost_basis\":{},\"package_version\":{},\"measurement_scope\":\"bounded target-provenance cohort comparison (oracle_distilled vs outcome_only_binary) under matched 6-category budgets; intermediate curation metrics are separated from independently checked held-out outcomes; no live learner training or production promotion runs in Data Lab\",\"budget_summary\":{{\"aggregate_budget_units\":{},\"oracle_distilled_selected_exact_units\":{},\"outcome_only_binary_selected_exact_units\":{},\"selected_unmatched_remainder_units\":{},\"selected_budget_matched\":{},\"oracle_distilled_all_work_known_floor_units\":{},\"outcome_only_binary_all_work_known_floor_units\":{},\"oracle_distilled_all_work_exact_units\":{},\"outcome_only_binary_all_work_exact_units\":{},\"all_work_fully_accounted\":{}}},\"arms\":[{}],\"held_out_comparison\":{{\"aggregate_pass_delta_binary_minus_oracle\":{},\"aggregate_pass_rate_delta_bps\":{},\"cohorts\":[{}]}}}}",
        quoted(TARGET_COHORT_REPORT_SCHEMA),
        quoted(&result.experiment_id),
        quoted(&result.source_repo),
        quoted(&result.source_revision),
        quoted(&result.campaign_id),
        quoted(&result.cost_basis),
        quoted(env!("CARGO_PKG_VERSION")),
        b.aggregate_budget_units,
        fmt_opt_u64(b.oracle_distilled_selected_exact_units),
        fmt_opt_u64(b.outcome_only_binary_selected_exact_units),
        fmt_opt_u64(b.selected_unmatched_remainder_units),
        b.selected_budget_matched,
        b.oracle_distilled_all_work_known_floor_units,
        b.outcome_only_binary_all_work_known_floor_units,
        fmt_opt_u64(b.oracle_distilled_all_work_exact_units),
        fmt_opt_u64(b.outcome_only_binary_all_work_exact_units),
        b.all_work_fully_accounted,
        arms.join(",\n"),
        result.aggregate_pass_delta_binary_minus_oracle,
        fmt_opt_i64(result.aggregate_pass_rate_delta_bps),
        deltas.join(",\n")
    ) + "\n"
}

pub(crate) fn fmt_bps(bps: Option<u64>) -> String {
    match bps {
        Some(v) => format!("{}.{:02}%", v / 100, v % 100),
        None => "n/a".into(),
    }
}

fn fmt_signed_bps(bps: Option<i64>) -> String {
    match bps {
        Some(v) if v >= 0 => format!("+{}.{:02}pp", v / 100, v % 100),
        Some(v) => {
            let abs = v.unsigned_abs();
            format!("-{}.{:02}pp", abs / 100, abs % 100)
        }
        None => "n/a".into(),
    }
}

pub fn target_cohort_summary_markdown(result: &TargetCohortComparisonResult) -> String {
    let b = &result.budget_summary;
    let mut text = format!(
        "# Data Lab target-provenance cohort comparison\n\nExperiment `{}` targeting `{} @ {}` (campaign `{}`). Shared aggregate budget ceiling: {} units ({}).\n\n## 1. Target provenance and matched 6-category cost accounting\n\n| Arm | Provenance | Oracle calls (rules/plan/teacher) | Selected exact / budget | All-work known floor | All-work exact total | Unknown-cost attempts | All-work budget status |\n| --- | --- | --- | --- | --- | --- | --- | --- |\n",
        result.experiment_id,
        result.source_repo,
        result.source_revision,
        result.campaign_id,
        b.aggregate_budget_units,
        result.cost_basis,
    );

    for arm in &result.arms {
        let u = &arm.oracle_usage;
        let sel = arm
            .selected_work_costs
            .exact_total_units
            .map_or_else(|| "unknown".into(), |v| v.to_string());
        let all_exact = arm
            .all_work_costs
            .exact_total_units
            .map_or_else(|| "unknown (null)".into(), |v| v.to_string());
        writeln!(
            text,
            "| `{}` | `{}` | {}/{}/{} | {}/{} | {} | {} | {} | `{}` |",
            arm.arm_id,
            arm.target_provenance.name(),
            u.rules_choice_calls,
            u.plan_exec_weights_used,
            u.teacher_calls,
            sel,
            b.aggregate_budget_units,
            arm.all_work_costs.known_sum_units,
            all_exact,
            arm.all_work_costs.unknown_cost_attempts,
            arm.all_work_costs.budget_compliance.name(),
        )
        .expect("String write");
    }

    text.push_str("\n### Six-category cost breakdown (all retained work, known floors)\n\n| Arm | Acquisition | Generation | Labeling | Filtering | Training | Evaluation | Unknown categories |\n| --- | --- | --- | --- | --- | --- | --- | --- |\n");
    for arm in &result.arms {
        let c = &arm.all_work_costs;
        let unk = if c.unknown_categories.is_empty() {
            "none".into()
        } else {
            c.unknown_categories.join(", ")
        };
        writeln!(
            text,
            "| `{}` | {} | {} | {} | {} | {} | {} | {} |",
            arm.arm_id,
            c.acquisition_known_units,
            c.generation_known_units,
            c.labeling_known_units,
            c.filtering_known_units,
            c.training_known_units,
            c.evaluation_known_units,
            unk,
        )
        .expect("String write");
    }

    text.push_str("\n## 2. Intermediate curation metrics (non-outcome)\n\nThese metrics measure attempt selection, rejection, quarantine, and coverage only. They do NOT measure learner improvement.\n\n| Arm | Selected / total | Eligible / total | Selected / eligible | Dedup rate | Family coverage | Rejected target | Unsuccessful rollout | Quarantined | Unknown cost | Budget excluded |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n");
    for arm in &result.arms {
        let cm = &arm.curation_metrics;
        let p = &cm.population;
        writeln!(
            text,
            "| `{}` | {}/{} ({}) | {}/{} ({}) | {}/{} ({}) | {}/{} ({}) | {}/{} ({}) | {} | {} | {} | {} | {} |",
            arm.arm_id,
            cm.selected_over_total.numerator,
            cm.selected_over_total.denominator,
            fmt_bps(cm.selected_over_total.rate_bps),
            cm.eligible_over_total.numerator,
            cm.eligible_over_total.denominator,
            fmt_bps(cm.eligible_over_total.rate_bps),
            cm.selected_over_eligible.numerator,
            cm.selected_over_eligible.denominator,
            fmt_bps(cm.selected_over_eligible.rate_bps),
            cm.deduplication_rate.numerator,
            cm.deduplication_rate.denominator,
            fmt_bps(cm.deduplication_rate.rate_bps),
            cm.family_coverage.numerator,
            cm.family_coverage.denominator,
            fmt_bps(cm.family_coverage.rate_bps),
            p.rejected_target,
            p.unsuccessful_rollout,
            p.quarantined,
            p.unknown_cost,
            p.budget_excluded,
        )
        .expect("String write");
    }

    text.push_str("\n## 3. Independently checked held-out task outcomes (distinct cohorts)\n\n| Cohort | Family | Split | Evaluated | `oracle_distilled` | `outcome_only_binary` | Delta (binary - oracle) | Solo regressions (oracle / binary) |\n| --- | --- | --- | --- | --- | --- | --- | --- |\n");
    for d in &result.cohort_deltas {
        writeln!(
            text,
            "| `{}` | `{}` | `{}` | {} | {}/{} | {}/{} | {:+} ({}) | {} / {} |",
            d.cohort_id,
            d.family,
            d.split.name(),
            d.evaluated_episodes,
            d.oracle_distilled_passed,
            d.evaluated_episodes,
            d.outcome_only_binary_passed,
            d.evaluated_episodes,
            d.pass_delta_binary_minus_oracle,
            fmt_signed_bps(d.pass_rate_delta_bps),
            d.oracle_distilled_solo_regressions,
            d.outcome_only_binary_solo_regressions,
        )
        .expect("String write");
    }

    let oracle_ho = &result.arms[0].held_out_outcomes;
    let binary_ho = &result.arms[1].held_out_outcomes;
    let source_statuses: BTreeSet<&str> = result
        .arms
        .iter()
        .flat_map(|a| a.held_out_outcomes.cohorts.iter())
        .map(|c| c.outcome.source_status.name())
        .collect();
    let status_list: Vec<&str> = source_statuses.into_iter().collect();

    writeln!(
        text,
        "\nAggregate held-out across {} distinct cohorts ({} evaluated episodes): `oracle_distilled`={}/{} ({}, failed={}, errored={}, solo_regressions={}) vs `outcome_only_binary`={}/{} ({}, failed={}, errored={}, solo_regressions={}); delta={:+} ({}).\n\nOutcome provenance status: `{}`. Unknown costs remain explicitly `null` and never coerce to zero; unselected, rejected, unsuccessful, quarantined, duplicate, and unknown-cost attempts remain preserved in `results.json`. RSI Lab retains training, curriculum, verifier rollouts, and promotion authority. The empty `COMPLETE` marker means only that the artifact set was published.\n",
        oracle_ho.distinct_cohorts,
        oracle_ho.evaluated_episodes,
        oracle_ho.passed_episodes,
        oracle_ho.evaluated_episodes,
        fmt_bps(oracle_ho.pass_rate.rate_bps),
        oracle_ho.failed_episodes,
        oracle_ho.errored_episodes,
        oracle_ho.solo_regression_episodes,
        binary_ho.passed_episodes,
        binary_ho.evaluated_episodes,
        fmt_bps(binary_ho.pass_rate.rate_bps),
        binary_ho.failed_episodes,
        binary_ho.errored_episodes,
        binary_ho.solo_regression_episodes,
        result.aggregate_pass_delta_binary_minus_oracle,
        fmt_signed_bps(result.aggregate_pass_rate_delta_bps),
        status_list.join("`, `"),
    )
    .expect("String write");

    text
}
