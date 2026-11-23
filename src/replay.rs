//! Pure, bounded comparison of retained and replayed experience policies under
//! delayed corrections, transitive retraction lineage, supersession, and
//! strictly matched separate storage, labeling, and training budgets.
//!
//! No filesystem, clock, network, randomness, or learner effects. Consumes
//! versioned contracts referencing `OnixResearch/memory-lab @ 0b1a557a`
//! (erratum retraction/supersession semantics) and `OnixResearch/rsi-lab @
//! a667d4e8` (`selflearn/data.py` self-supervised/mined/replay provenance)
//! without duplicating their runtimes.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;

use crate::cohorts::{BudgetCompliance, OutcomeSourceStatus, RatioMetric};
use crate::json::{
    as_object, fmt_opt_i64, fmt_opt_u64, opt_quoted, opt_str, opt_u64, parse_json, quoted,
    reject_unknown_keys, req_array, req_bool, req_object, req_str, req_u64, JsonObject, JsonValue,
};
use crate::rsi_splits::is_sha256_hex;

pub const REPLAY_INPUT_SCHEMA: &str = "data-lab.replay-policy-comparison-input.v1";
pub const REPLAY_REPORT_SCHEMA: &str = "data-lab.replay-policy-comparison.v1";
pub const MAX_EXPERIENCE_ROWS: usize = 256;
pub const MAX_CORRECTION_EVENTS: usize = 256;
pub const MAX_CHANGED_POLICY_PAIRS: usize = 64;
pub const MAX_EVAL_COHORTS: usize = 32;
pub const MAX_LINKS_PER_ROW: usize = 16;
pub const MAX_FIELD_BYTES: usize = 128;
pub const MAX_PRIORITY_SCORE: u64 = 1_000;
pub const MAX_COST_UNITS: u64 = 1_000_000;
pub const MAX_BUDGET_UNITS: u64 = 10_000_000;
pub const MAX_EPISODES_PER_COHORT: u64 = 1_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ExperienceProvenance {
    SelfSupervised,
    Mined,
    Replay,
}

impl ExperienceProvenance {
    pub fn name(self) -> &'static str {
        match self {
            Self::SelfSupervised => "self_supervised",
            Self::Mined => "mined",
            Self::Replay => "replay",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "self_supervised" => Ok(Self::SelfSupervised),
            "mined" => Ok(Self::Mined),
            "replay" => Ok(Self::Replay),
            _ => Err(format!(
                "invalid provenance {value:?}; expected self_supervised, mined, or replay"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ExperienceSplit {
    Train,
    Validation,
    Test,
    Lockbox,
}

impl ExperienceSplit {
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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum EvalSplit {
    Validation,
    Test,
    Lockbox,
}

impl EvalSplit {
    pub fn name(self) -> &'static str {
        match self {
            Self::Validation => "validation",
            Self::Test => "test",
            Self::Lockbox => "lockbox",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "validation" => Ok(Self::Validation),
            "test" => Ok(Self::Test),
            "lockbox" => Ok(Self::Lockbox),
            _ => Err(format!(
                "invalid held-out eval split {value:?}; expected validation, test, or lockbox"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TaskRole {
    PastRetained,
    ForwardNew,
    ChangedPolicyControl,
    RareBoundary,
}

impl TaskRole {
    pub fn name(self) -> &'static str {
        match self {
            Self::PastRetained => "past_retained",
            Self::ForwardNew => "forward_new",
            Self::ChangedPolicyControl => "changed_policy_control",
            Self::RareBoundary => "rare_boundary",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "past_retained" => Ok(Self::PastRetained),
            "forward_new" => Ok(Self::ForwardNew),
            "changed_policy_control" => Ok(Self::ChangedPolicyControl),
            "rare_boundary" => Ok(Self::RareBoundary),
            _ => Err(format!(
                "invalid task_role {value:?}; expected past_retained, forward_new, changed_policy_control, or rare_boundary"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum EvalCohortKind {
    ForwardNewTask,
    PastRetainedCapability,
    ChangedPolicyCurrent,
    ChangedPolicyStaleControl,
    ChangedPolicyShuffledControl,
    ChangedPolicyUnchangedControl,
    RareBoundaryMultiIssue,
}

impl EvalCohortKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::ForwardNewTask => "forward_new_task",
            Self::PastRetainedCapability => "past_retained_capability",
            Self::ChangedPolicyCurrent => "changed_policy_current",
            Self::ChangedPolicyStaleControl => "changed_policy_stale_control",
            Self::ChangedPolicyShuffledControl => "changed_policy_shuffled_control",
            Self::ChangedPolicyUnchangedControl => "changed_policy_unchanged_control",
            Self::RareBoundaryMultiIssue => "rare_boundary_multi_issue",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "forward_new_task" => Ok(Self::ForwardNewTask),
            "past_retained_capability" => Ok(Self::PastRetainedCapability),
            "changed_policy_current" => Ok(Self::ChangedPolicyCurrent),
            "changed_policy_stale_control" => Ok(Self::ChangedPolicyStaleControl),
            "changed_policy_shuffled_control" => Ok(Self::ChangedPolicyShuffledControl),
            "changed_policy_unchanged_control" => Ok(Self::ChangedPolicyUnchangedControl),
            "rare_boundary_multi_issue" => Ok(Self::RareBoundaryMultiIssue),
            _ => Err(format!("invalid cohort_kind {value:?}")),
        }
    }

    pub fn is_forward(self) -> bool {
        matches!(
            self,
            Self::ForwardNewTask | Self::ChangedPolicyCurrent | Self::RareBoundaryMultiIssue
        )
    }

    pub fn is_past_retention(self) -> bool {
        matches!(
            self,
            Self::PastRetainedCapability | Self::ChangedPolicyUnchangedControl
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ReplayPolicy {
    NaiveFifoReplay,
    UncorrectedPriorityReplay,
    RetractionAwareBalancedReplay,
}

impl ReplayPolicy {
    pub fn name(self) -> &'static str {
        match self {
            Self::NaiveFifoReplay => "naive-fifo-replay",
            Self::UncorrectedPriorityReplay => "uncorrected-priority-replay",
            Self::RetractionAwareBalancedReplay => "retraction-aware-balanced-replay",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "naive-fifo-replay" => Ok(Self::NaiveFifoReplay),
            "uncorrected-priority-replay" => Ok(Self::UncorrectedPriorityReplay),
            "retraction-aware-balanced-replay" => Ok(Self::RetractionAwareBalancedReplay),
            _ => Err(format!(
                "invalid replay policy {value:?}; expected naive-fifo-replay, uncorrected-priority-replay, or retraction-aware-balanced-replay"
            )),
        }
    }

    pub fn all() -> [Self; 3] {
        [
            Self::NaiveFifoReplay,
            Self::UncorrectedPriorityReplay,
            Self::RetractionAwareBalancedReplay,
        ]
    }

    pub fn enforces_correction_gate(self) -> bool {
        matches!(self, Self::RetractionAwareBalancedReplay)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnerPins {
    pub corpus_revision: String,
    pub memory_owner_repo: String,
    pub memory_owner_revision: String,
    pub training_owner_repo: String,
    pub training_owner_revision: String,
    pub memory_policy_revision: String,
    pub learner_revision: String,
    pub checker_revision: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayBudgets {
    pub storage_budget_units: u64,
    pub labeling_budget_units: u64,
    pub training_budget_units: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayRowCost {
    pub storage_units: Option<u64>,
    pub labeling_units: Option<u64>,
    pub training_units: Option<u64>,
    pub acquisition_units: Option<u64>,
    pub evaluation_units: Option<u64>,
}

impl ReplayRowCost {
    pub fn selection_budgets_known(&self) -> bool {
        self.storage_units.is_some()
            && self.labeling_units.is_some()
            && self.training_units.is_some()
    }

    pub fn all_known(&self) -> bool {
        self.storage_units.is_some()
            && self.labeling_units.is_some()
            && self.training_units.is_some()
            && self.acquisition_units.is_some()
            && self.evaluation_units.is_some()
    }

    pub fn unknown_categories(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.storage_units.is_none() {
            out.push("storage");
        }
        if self.labeling_units.is_none() {
            out.push("labeling");
        }
        if self.training_units.is_none() {
            out.push("training");
        }
        if self.acquisition_units.is_none() {
            out.push("acquisition");
        }
        if self.evaluation_units.is_none() {
            out.push("evaluation");
        }
        out
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExperienceRow {
    pub row_id: String,
    pub stream_step: u64,
    pub provenance: ExperienceProvenance,
    pub provenance_label: String,
    pub label_source: String,
    pub split: ExperienceSplit,
    pub task_family: String,
    pub task_role: TaskRole,
    pub fact_key: String,
    pub effective_date: Option<String>,
    pub content_key: String,
    pub lineage_group: Option<String>,
    pub parent_ids: Vec<String>,
    pub supersedes_ids: Vec<String>,
    pub priority_score: u64,
    pub expired: bool,
    pub conversion_complete: bool,
    pub label_verified: bool,
    pub costs: ReplayRowCost,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CorrectionEventKind {
    RetractWithErratum,
    Supersede,
}

impl CorrectionEventKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::RetractWithErratum => "retract_with_erratum",
            Self::Supersede => "supersede",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "retract_with_erratum" => Ok(Self::RetractWithErratum),
            "supersede" => Ok(Self::Supersede),
            _ => Err(format!(
                "invalid correction event kind {value:?}; expected retract_with_erratum or supersede"
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorrectionEvent {
    pub event_id: String,
    pub arrival_step: u64,
    pub kind: CorrectionEventKind,
    pub target_row_id: String,
    pub replacement_row_id: Option<String>,
    pub reason: String,
    pub erratum_status: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChangedPolicyPair {
    pub pair_id: String,
    pub policy_key: String,
    pub original_row_id: String,
    pub changed_row_id: String,
    pub original_effective_date: String,
    pub changed_effective_date: String,
    pub changed_fields: Vec<String>,
    pub unchanged_fields: Vec<String>,
    pub lineage_group: String,
    pub held_out_decision_key_external: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryRetrievalOutcome {
    pub checker_id: String,
    pub source_status: OutcomeSourceStatus,
    pub receipt_sha256: Option<String>,
    pub checked_queries: u64,
    pub correct_queries: u64,
    pub refresh_hits: u64,
    pub refresh_total: u64,
    pub preservation_hits: u64,
    pub preservation_total: u64,
    pub stale_verdict_leaks: u64,
    pub stale_verdict_total: u64,
    pub abstain_unknown_hits: u64,
    pub abstain_unknown_total: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayCohortOutcome {
    pub cohort_id: String,
    pub family: String,
    pub split: EvalSplit,
    pub cohort_kind: EvalCohortKind,
    pub checker_id: String,
    pub independent_of_selector: bool,
    pub source_status: OutcomeSourceStatus,
    pub receipt_sha256: Option<String>,
    pub evaluated_episodes: u64,
    pub passed_episodes: u64,
    pub failed_wrong_episodes: u64,
    pub stale_label_error_episodes: u64,
    pub unknown_unverified_episodes: u64,
    pub baseline_passed_episodes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PolicyEvaluationInput {
    pub policy: ReplayPolicy,
    pub memory_retrieval: MemoryRetrievalOutcome,
    pub cohorts: Vec<ReplayCohortOutcome>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayPolicySpec {
    pub experiment_id: String,
    pub owner_pins: OwnerPins,
    pub budgets: ReplayBudgets,
    pub cost_basis: String,
    pub rows: Vec<ExperienceRow>,
    pub correction_events: Vec<CorrectionEvent>,
    pub changed_policy_pairs: Vec<ChangedPolicyPair>,
    pub policy_evaluations: Vec<PolicyEvaluationInput>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LineageStatus {
    Active,
    Retracted,
    TransitivelyRetracted,
    Superseded,
}

impl LineageStatus {
    pub fn name(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Retracted => "retracted",
            Self::TransitivelyRetracted => "transitively_retracted",
            Self::Superseded => "superseded",
        }
    }

    pub fn is_retracted(self) -> bool {
        matches!(self, Self::Retracted | Self::TransitivelyRetracted)
    }

    pub fn is_stale_or_retracted(self) -> bool {
        !matches!(self, Self::Active)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ReplayDisposition {
    HeldOut,
    CrossSplitLineage,
    InterruptedConversion,
    Expired,
    UnknownCost,
    Retracted,
    TransitivelyRetracted,
    Superseded,
    UnverifiedLabel,
    Duplicate,
    OverBudget,
    Retained,
    Replayed,
}

impl ReplayDisposition {
    pub fn name(self) -> &'static str {
        match self {
            Self::HeldOut => "held_out",
            Self::CrossSplitLineage => "cross_split_lineage",
            Self::InterruptedConversion => "interrupted_conversion",
            Self::Expired => "expired",
            Self::UnknownCost => "unknown_cost",
            Self::Retracted => "retracted",
            Self::TransitivelyRetracted => "transitively_retracted",
            Self::Superseded => "superseded",
            Self::UnverifiedLabel => "unverified_label",
            Self::Duplicate => "duplicate",
            Self::OverBudget => "over_budget",
            Self::Retained => "retained",
            Self::Replayed => "replayed",
        }
    }

    pub fn is_selected(self) -> bool {
        matches!(self, Self::Retained | Self::Replayed)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayRowResult {
    pub row: ExperienceRow,
    pub component_id: String,
    pub lineage_status: LineageStatus,
    pub retracted_source_ids: Vec<String>,
    pub erratum_statuses: Vec<String>,
    pub superseded_by: Vec<String>,
    pub delayed_correction_applied: bool,
    pub disposition: ReplayDisposition,
    pub duplicate_of: Option<String>,
    pub selection_order: Option<usize>,
    pub leaked_retracted_or_superseded: bool,
    pub charged_storage_units: u64,
    pub charged_labeling_units: u64,
    pub charged_training_units: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReplayPopulation {
    pub total: usize,
    pub held_out: usize,
    pub cross_split_lineage: usize,
    pub interrupted_conversion: usize,
    pub expired: usize,
    pub unknown_cost: usize,
    pub retracted: usize,
    pub transitively_retracted: usize,
    pub superseded: usize,
    pub unverified_label: usize,
    pub duplicate: usize,
    pub over_budget: usize,
    pub retained: usize,
    pub replayed: usize,
}

impl ReplayPopulation {
    pub fn selected_total(&self) -> usize {
        self.retained + self.replayed
    }

    pub fn sum_dispositions(&self) -> usize {
        self.held_out
            + self.cross_split_lineage
            + self.interrupted_conversion
            + self.expired
            + self.unknown_cost
            + self.retracted
            + self.transitively_retracted
            + self.superseded
            + self.unverified_label
            + self.duplicate
            + self.over_budget
            + self.retained
            + self.replayed
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayCostAggregate {
    pub storage_known_units: u64,
    pub labeling_known_units: u64,
    pub training_known_units: u64,
    pub acquisition_known_units: u64,
    pub evaluation_known_units: u64,
    pub known_sum_units: u64,
    pub exact_total_units: Option<u64>,
    pub unknown_cost_rows: usize,
    pub unknown_categories: Vec<String>,
    pub storage_budget_compliance: BudgetCompliance,
    pub labeling_budget_compliance: BudgetCompliance,
    pub training_budget_compliance: BudgetCompliance,
    pub overall_budget_compliance: BudgetCompliance,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProvenanceSelectedCounts {
    pub self_supervised: usize,
    pub mined: usize,
    pub replay: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectionLeakageSummary {
    pub population: ReplayPopulation,
    pub policy_eligible_candidates: usize,
    pub selected_over_total: RatioMetric,
    pub selected_over_eligible: RatioMetric,
    pub retracted_leaked_count: usize,
    pub superseded_leaked_count: usize,
    pub unverified_leaked_count: usize,
    pub retracted_experience_leakage_rate: RatioMetric,
    pub stale_label_leakage_rate: RatioMetric,
    pub provenance_selected: ProvenanceSelectedCounts,
    pub task_role_coverage: RatioMetric,
    pub selected_task_roles: Vec<String>,
    pub eligible_task_roles: Vec<String>,
    pub task_family_coverage: RatioMetric,
    pub selected_task_families: Vec<String>,
    pub eligible_task_families: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComparisonVerdict {
    Gain,
    Regression,
    Inconclusive,
}

impl ComparisonVerdict {
    pub fn name(self) -> &'static str {
        match self {
            Self::Gain => "gain",
            Self::Regression => "regression",
            Self::Inconclusive => "inconclusive",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryRetrievalSummary {
    pub outcome: MemoryRetrievalOutcome,
    pub accuracy_rate: RatioMetric,
    pub refresh_rate: RatioMetric,
    pub preservation_rate: RatioMetric,
    pub stale_verdict_leak_rate: RatioMetric,
    pub abstain_unknown_rate: RatioMetric,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayCohortOutcomeSummary {
    pub outcome: ReplayCohortOutcome,
    pub pass_rate: RatioMetric,
    pub stale_label_error_rate: RatioMetric,
    pub unknown_unverified_rate: RatioMetric,
    pub baseline_pass_rate: RatioMetric,
    pub delta_vs_baseline_episodes: i64,
    pub delta_vs_baseline_bps: Option<i64>,
    pub verdict_vs_baseline: ComparisonVerdict,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayLearnerOutcomeSummary {
    pub distinct_cohorts: usize,
    pub all_cohorts_independently_checked: bool,
    pub evaluated_episodes: u64,
    pub passed_episodes: u64,
    pub failed_wrong_episodes: u64,
    pub stale_label_error_episodes: u64,
    pub unknown_unverified_episodes: u64,
    pub baseline_passed_episodes: u64,
    pub overall_pass_rate: RatioMetric,
    pub overall_stale_label_error_rate: RatioMetric,
    pub overall_unknown_unverified_rate: RatioMetric,
    pub forward_task_pass_rate: RatioMetric,
    pub past_retention_pass_rate: RatioMetric,
    pub changed_policy_current_pass_rate: RatioMetric,
    pub changed_policy_stale_control_pass_rate: RatioMetric,
    pub delta_vs_baseline_episodes: i64,
    pub delta_vs_baseline_bps: Option<i64>,
    pub cohorts: Vec<ReplayCohortOutcomeSummary>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayPolicyArmReport {
    pub policy: ReplayPolicy,
    pub enforces_correction_gate: bool,
    pub selection: SelectionLeakageSummary,
    pub selected_storage_units: u64,
    pub remaining_storage_units: u64,
    pub selected_labeling_units: u64,
    pub remaining_labeling_units: u64,
    pub selected_training_units: u64,
    pub remaining_training_units: u64,
    pub selected_work_costs: ReplayCostAggregate,
    pub excluded_and_retracted_work_costs: ReplayCostAggregate,
    pub all_stream_costs: ReplayCostAggregate,
    pub memory_retrieval: MemoryRetrievalSummary,
    pub learner_outcomes: ReplayLearnerOutcomeSummary,
    pub rows: Vec<ReplayRowResult>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayMatchedBudgetSummary {
    pub storage_budget_units: u64,
    pub labeling_budget_units: u64,
    pub training_budget_units: u64,
    pub storage_unmatched_remainder_units: u64,
    pub labeling_unmatched_remainder_units: u64,
    pub training_unmatched_remainder_units: u64,
    pub storage_budget_matched: bool,
    pub labeling_budget_matched: bool,
    pub training_budget_matched: bool,
    pub all_three_budgets_matched: bool,
    pub all_stream_work_fully_accounted: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PolicyCohortComparison {
    pub cohort_id: String,
    pub family: String,
    pub split: EvalSplit,
    pub cohort_kind: EvalCohortKind,
    pub evaluated_episodes: u64,
    pub arm_policy: ReplayPolicy,
    pub reference_policy: ReplayPolicy,
    pub arm_passed: u64,
    pub reference_passed: u64,
    pub pass_delta: i64,
    pub pass_rate_delta_bps: Option<i64>,
    pub arm_stale_label_errors: u64,
    pub reference_stale_label_errors: u64,
    pub stale_error_delta: i64,
    pub verdict: ComparisonVerdict,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VerdictTallies {
    pub gains: usize,
    pub regressions: usize,
    pub inconclusive: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayPolicyComparisonResult {
    pub experiment_id: String,
    pub owner_pins: OwnerPins,
    pub cost_basis: String,
    pub budgets: ReplayBudgets,
    pub total_stream_rows: usize,
    pub total_correction_events: usize,
    pub delayed_correction_events: usize,
    pub changed_policy_pair_count: usize,
    pub matched_budgets: ReplayMatchedBudgetSummary,
    pub arms: Vec<ReplayPolicyArmReport>,
    pub cohort_comparisons_vs_naive: Vec<PolicyCohortComparison>,
    pub cohort_comparisons_retraction_vs_priority: Vec<PolicyCohortComparison>,
    pub retraction_vs_naive_verdicts: VerdictTallies,
    pub retraction_vs_priority_verdicts: VerdictTallies,
}

fn bounded(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_FIELD_BYTES && !value.chars().any(|c| c.is_control())
}

fn validate_opt_cost(value: Option<u64>, label: &str) -> Result<(), String> {
    if value.is_some_and(|v| v > MAX_COST_UNITS) {
        return Err(format!("{label} exceeds maximum bound ({MAX_COST_UNITS})"));
    }
    Ok(())
}

fn validate_row_cost(costs: &ReplayRowCost, label: &str) -> Result<(), String> {
    validate_opt_cost(costs.storage_units, &format!("{label}.storage_units"))?;
    validate_opt_cost(costs.labeling_units, &format!("{label}.labeling_units"))?;
    validate_opt_cost(costs.training_units, &format!("{label}.training_units"))?;
    validate_opt_cost(
        costs.acquisition_units,
        &format!("{label}.acquisition_units"),
    )?;
    validate_opt_cost(costs.evaluation_units, &format!("{label}.evaluation_units"))?;
    Ok(())
}

fn validate_source_receipt(
    status: OutcomeSourceStatus,
    receipt: Option<&str>,
    label: &str,
) -> Result<(), String> {
    match status {
        OutcomeSourceStatus::ImportedOwnerReceipt => {
            if !receipt.is_some_and(is_sha256_hex) {
                return Err(format!(
                    "{label} declares imported_owner_receipt without a valid 64-hex receipt_sha256"
                ));
            }
        }
        OutcomeSourceStatus::AuthoredFixtureIllustrative => {
            if receipt.is_some() {
                return Err(format!(
                    "{label} declares authored_fixture_illustrative and must not carry receipt_sha256"
                ));
            }
        }
    }
    Ok(())
}

fn check_parent_graph_acyclic(
    rows: &[ExperienceRow],
    id_to_index: &BTreeMap<&str, usize>,
) -> Result<(), String> {
    // 0 = unvisited, 1 = visiting, 2 = visited
    let mut state = vec![0u8; rows.len()];
    for start in 0..rows.len() {
        if state[start] != 0 {
            continue;
        }
        let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
        state[start] = 1;
        while let Some((node, next_edge)) = stack.last_mut() {
            let parents = &rows[*node].parent_ids;
            if *next_edge < parents.len() {
                let p_id = parents[*next_edge].as_str();
                *next_edge += 1;
                let p_idx = id_to_index[p_id];
                if state[p_idx] == 1 {
                    return Err(format!(
                        "cycle detected in parent_ids involving row {:?}",
                        rows[p_idx].row_id
                    ));
                }
                if state[p_idx] == 0 {
                    state[p_idx] = 1;
                    stack.push((p_idx, 0));
                }
            } else {
                state[*node] = 2;
                stack.pop();
            }
        }
    }
    Ok(())
}

pub fn validate_replay_spec(spec: &ReplayPolicySpec) -> Result<(), String> {
    for (label, value) in [
        ("experiment_id", &spec.experiment_id),
        (
            "owner_pins.corpus_revision",
            &spec.owner_pins.corpus_revision,
        ),
        (
            "owner_pins.memory_owner_repo",
            &spec.owner_pins.memory_owner_repo,
        ),
        (
            "owner_pins.memory_owner_revision",
            &spec.owner_pins.memory_owner_revision,
        ),
        (
            "owner_pins.training_owner_repo",
            &spec.owner_pins.training_owner_repo,
        ),
        (
            "owner_pins.training_owner_revision",
            &spec.owner_pins.training_owner_revision,
        ),
        (
            "owner_pins.memory_policy_revision",
            &spec.owner_pins.memory_policy_revision,
        ),
        (
            "owner_pins.learner_revision",
            &spec.owner_pins.learner_revision,
        ),
        (
            "owner_pins.checker_revision",
            &spec.owner_pins.checker_revision,
        ),
        ("cost_basis", &spec.cost_basis),
    ] {
        if !bounded(value) {
            return Err(format!(
                "{label} must be nonempty, control-free, and at most {MAX_FIELD_BYTES} UTF-8 bytes"
            ));
        }
    }
    for (label, budget) in [
        (
            "budgets.storage_budget_units",
            spec.budgets.storage_budget_units,
        ),
        (
            "budgets.labeling_budget_units",
            spec.budgets.labeling_budget_units,
        ),
        (
            "budgets.training_budget_units",
            spec.budgets.training_budget_units,
        ),
    ] {
        if budget > MAX_BUDGET_UNITS {
            return Err(format!(
                "{label} exceeds maximum bound ({MAX_BUDGET_UNITS})"
            ));
        }
    }
    if spec.rows.is_empty() || spec.rows.len() > MAX_EXPERIENCE_ROWS {
        return Err(format!(
            "spec must contain 1..={MAX_EXPERIENCE_ROWS} experience rows"
        ));
    }

    let mut id_to_index: BTreeMap<&str, usize> = BTreeMap::new();
    for (idx, row) in spec.rows.iter().enumerate() {
        for (field, value) in [
            ("row_id", &row.row_id),
            ("provenance_label", &row.provenance_label),
            ("label_source", &row.label_source),
            ("task_family", &row.task_family),
            ("fact_key", &row.fact_key),
            ("content_key", &row.content_key),
        ] {
            if !bounded(value) {
                return Err(format!(
                    "row {:?} field {field} must be bounded and nonempty",
                    row.row_id
                ));
            }
        }
        if let Some(ref date) = row.effective_date {
            if !bounded(date) {
                return Err(format!(
                    "row {:?} effective_date must be bounded and nonempty",
                    row.row_id
                ));
            }
        }
        if let Some(ref group) = row.lineage_group {
            if !bounded(group) {
                return Err(format!(
                    "row {:?} lineage_group must be bounded and nonempty",
                    row.row_id
                ));
            }
        }
        if id_to_index.insert(row.row_id.as_str(), idx).is_some() {
            return Err(format!("duplicate row_id {:?}", row.row_id));
        }
        if row.provenance == ExperienceProvenance::SelfSupervised
            && row.label_source != "self-supervised"
        {
            return Err(format!(
                "row {:?} declares self_supervised provenance with invalid label_source {:?}; expected \"self-supervised\" per rsi-lab check_corpus_labels",
                row.row_id, row.label_source
            ));
        }
        if row.priority_score > MAX_PRIORITY_SCORE {
            return Err(format!(
                "row {:?} priority_score exceeds {MAX_PRIORITY_SCORE}",
                row.row_id
            ));
        }
        if row.parent_ids.len() > MAX_LINKS_PER_ROW || row.supersedes_ids.len() > MAX_LINKS_PER_ROW
        {
            return Err(format!(
                "row {:?} exceeds {MAX_LINKS_PER_ROW} lineage links",
                row.row_id
            ));
        }
        validate_row_cost(&row.costs, &row.row_id)?;
    }

    // Referential integrity for parent_ids and supersedes_ids.
    for row in &spec.rows {
        let mut seen_parents = BTreeSet::new();
        for parent in &row.parent_ids {
            if !bounded(parent) || !id_to_index.contains_key(parent.as_str()) {
                return Err(format!(
                    "row {:?} references unknown parent_id {:?}",
                    row.row_id, parent
                ));
            }
            if parent == &row.row_id {
                return Err(format!(
                    "row {:?} cannot list itself in parent_ids",
                    row.row_id
                ));
            }
            if !seen_parents.insert(parent) {
                return Err(format!(
                    "row {:?} contains duplicate parent_id {:?}",
                    row.row_id, parent
                ));
            }
        }
        let mut seen_supersedes = BTreeSet::new();
        for sup in &row.supersedes_ids {
            if !bounded(sup) || !id_to_index.contains_key(sup.as_str()) {
                return Err(format!(
                    "row {:?} references unknown supersedes_id {:?}",
                    row.row_id, sup
                ));
            }
            if sup == &row.row_id {
                return Err(format!("row {:?} cannot supersede itself", row.row_id));
            }
            if !seen_supersedes.insert(sup) {
                return Err(format!(
                    "row {:?} contains duplicate supersedes_id {:?}",
                    row.row_id, sup
                ));
            }
        }
    }
    check_parent_graph_acyclic(&spec.rows, &id_to_index)?;

    if spec.correction_events.len() > MAX_CORRECTION_EVENTS {
        return Err(format!(
            "correction_events exceeds maximum bound ({MAX_CORRECTION_EVENTS})"
        ));
    }
    let mut event_ids = BTreeSet::new();
    for event in &spec.correction_events {
        if !bounded(&event.event_id) || !bounded(&event.reason) {
            return Err(format!(
                "correction event {:?} event_id and reason must be bounded and nonempty",
                event.event_id
            ));
        }
        if !event_ids.insert(&event.event_id) {
            return Err(format!(
                "duplicate correction event_id {:?}",
                event.event_id
            ));
        }
        let Some(&target_idx) = id_to_index.get(event.target_row_id.as_str()) else {
            return Err(format!(
                "correction event {:?} targets unknown row_id {:?}",
                event.event_id, event.target_row_id
            ));
        };
        if event.arrival_step < spec.rows[target_idx].stream_step {
            return Err(format!(
                "correction event {:?} arrival_step ({}) precedes target row {:?} stream_step ({})",
                event.event_id,
                event.arrival_step,
                event.target_row_id,
                spec.rows[target_idx].stream_step
            ));
        }
        match event.kind {
            CorrectionEventKind::RetractWithErratum => {
                if event.replacement_row_id.is_some() {
                    return Err(format!(
                        "retract_with_erratum event {:?} must not carry replacement_row_id",
                        event.event_id
                    ));
                }
                if !event.erratum_status.as_deref().is_some_and(bounded) {
                    return Err(format!(
                        "retract_with_erratum event {:?} requires bounded nonempty erratum_status",
                        event.event_id
                    ));
                }
            }
            CorrectionEventKind::Supersede => {
                if event.erratum_status.is_some() {
                    return Err(format!(
                        "supersede event {:?} must not carry erratum_status",
                        event.event_id
                    ));
                }
                let Some(ref repl) = event.replacement_row_id else {
                    return Err(format!(
                        "supersede event {:?} requires replacement_row_id",
                        event.event_id
                    ));
                };
                if !id_to_index.contains_key(repl.as_str()) {
                    return Err(format!(
                        "supersede event {:?} references unknown replacement_row_id {:?}",
                        event.event_id, repl
                    ));
                }
                if repl == &event.target_row_id {
                    return Err(format!(
                        "supersede event {:?} cannot replace row {:?} with itself",
                        event.event_id, repl
                    ));
                }
            }
        }
    }

    if spec.changed_policy_pairs.len() > MAX_CHANGED_POLICY_PAIRS {
        return Err(format!(
            "changed_policy_pairs exceeds maximum bound ({MAX_CHANGED_POLICY_PAIRS})"
        ));
    }
    let mut pair_ids = BTreeSet::new();
    for pair in &spec.changed_policy_pairs {
        for (field, value) in [
            ("pair_id", &pair.pair_id),
            ("policy_key", &pair.policy_key),
            ("original_effective_date", &pair.original_effective_date),
            ("changed_effective_date", &pair.changed_effective_date),
            ("lineage_group", &pair.lineage_group),
        ] {
            if !bounded(value) {
                return Err(format!(
                    "changed_policy_pair {:?} field {field} must be bounded and nonempty",
                    pair.pair_id
                ));
            }
        }
        if !pair_ids.insert(&pair.pair_id) {
            return Err(format!(
                "duplicate changed_policy_pair id {:?}",
                pair.pair_id
            ));
        }
        if !id_to_index.contains_key(pair.original_row_id.as_str())
            || !id_to_index.contains_key(pair.changed_row_id.as_str())
        {
            return Err(format!(
                "changed_policy_pair {:?} references unknown original_row_id or changed_row_id",
                pair.pair_id
            ));
        }
        if pair.original_row_id == pair.changed_row_id {
            return Err(format!(
                "changed_policy_pair {:?} original_row_id and changed_row_id must differ",
                pair.pair_id
            ));
        }
        if pair.original_effective_date == pair.changed_effective_date {
            return Err(format!(
                "changed_policy_pair {:?} effective dates must differ",
                pair.pair_id
            ));
        }
        if !pair.held_out_decision_key_external {
            return Err(format!(
                "changed_policy_pair {:?} violates held-out isolation: held_out_decision_key_external must be true",
                pair.pair_id
            ));
        }
        if pair.changed_fields.is_empty()
            || pair.changed_fields.len() > MAX_LINKS_PER_ROW
            || pair.unchanged_fields.is_empty()
            || pair.unchanged_fields.len() > MAX_LINKS_PER_ROW
        {
            return Err(format!(
                "changed_policy_pair {:?} changed_fields and unchanged_fields must each have 1..={MAX_LINKS_PER_ROW} entries",
                pair.pair_id
            ));
        }
        let mut changed_set = BTreeSet::new();
        for f in &pair.changed_fields {
            if !bounded(f) || !changed_set.insert(f.as_str()) {
                return Err(format!(
                    "changed_policy_pair {:?} has invalid or duplicate changed_field {:?}",
                    pair.pair_id, f
                ));
            }
        }
        let mut unchanged_set = BTreeSet::new();
        for f in &pair.unchanged_fields {
            if !bounded(f) || !unchanged_set.insert(f.as_str()) {
                return Err(format!(
                    "changed_policy_pair {:?} has invalid or duplicate unchanged_field {:?}",
                    pair.pair_id, f
                ));
            }
            if changed_set.contains(f.as_str()) {
                return Err(format!(
                    "changed_policy_pair {:?} field {:?} appears in both changed_fields and unchanged_fields",
                    pair.pair_id, f
                ));
            }
        }
    }

    // Validate policy evaluations: must cover all 3 required policies exactly once.
    if spec.policy_evaluations.len() != ReplayPolicy::all().len() {
        return Err(format!(
            "policy_evaluations must cover all {} replay policies (got {})",
            ReplayPolicy::all().len(),
            spec.policy_evaluations.len()
        ));
    }
    let mut seen_policies = BTreeSet::new();
    for eval in &spec.policy_evaluations {
        if !seen_policies.insert(eval.policy) {
            return Err(format!(
                "duplicate policy_evaluations entry for {:?}",
                eval.policy.name()
            ));
        }
        let mr = &eval.memory_retrieval;
        if !bounded(&mr.checker_id) {
            return Err(format!(
                "policy {} memory_retrieval.checker_id must be bounded and nonempty",
                eval.policy.name()
            ));
        }
        validate_source_receipt(
            mr.source_status,
            mr.receipt_sha256.as_deref(),
            &format!("policy {} memory_retrieval", eval.policy.name()),
        )?;
        if mr.checked_queries == 0 || mr.checked_queries > MAX_EPISODES_PER_COHORT {
            return Err(format!(
                "policy {} memory_retrieval.checked_queries must be in 1..={MAX_EPISODES_PER_COHORT}",
                eval.policy.name()
            ));
        }
        for (name, hits, total) in [
            ("correct_queries", mr.correct_queries, mr.checked_queries),
            ("refresh", mr.refresh_hits, mr.refresh_total),
            ("preservation", mr.preservation_hits, mr.preservation_total),
            (
                "stale_verdict_leaks",
                mr.stale_verdict_leaks,
                mr.stale_verdict_total,
            ),
            (
                "abstain_unknown",
                mr.abstain_unknown_hits,
                mr.abstain_unknown_total,
            ),
        ] {
            if total > MAX_EPISODES_PER_COHORT || hits > total {
                return Err(format!(
                    "policy {} memory_retrieval.{name} invalid ratio ({hits}/{total})",
                    eval.policy.name()
                ));
            }
        }

        if eval.cohorts.len() < 2 || eval.cohorts.len() > MAX_EVAL_COHORTS {
            return Err(format!(
                "policy {} must include 2..={MAX_EVAL_COHORTS} distinct held-out cohorts",
                eval.policy.name()
            ));
        }
        let mut cohort_ids = BTreeSet::new();
        let mut has_forward = false;
        let mut has_past = false;
        for cohort in &eval.cohorts {
            for (field, value) in [
                ("cohort_id", &cohort.cohort_id),
                ("family", &cohort.family),
                ("checker_id", &cohort.checker_id),
            ] {
                if !bounded(value) {
                    return Err(format!(
                        "policy {} cohort {:?} field {field} must be bounded and nonempty",
                        eval.policy.name(),
                        cohort.cohort_id
                    ));
                }
            }
            if !cohort_ids.insert(&cohort.cohort_id) {
                return Err(format!(
                    "policy {} contains duplicate cohort_id {:?}",
                    eval.policy.name(),
                    cohort.cohort_id
                ));
            }
            validate_source_receipt(
                cohort.source_status,
                cohort.receipt_sha256.as_deref(),
                &format!(
                    "policy {} cohort {:?}",
                    eval.policy.name(),
                    cohort.cohort_id
                ),
            )?;
            if cohort.evaluated_episodes == 0 || cohort.evaluated_episodes > MAX_EPISODES_PER_COHORT
            {
                return Err(format!(
                    "policy {} cohort {:?} evaluated_episodes must be in 1..={MAX_EPISODES_PER_COHORT}",
                    eval.policy.name(),
                    cohort.cohort_id
                ));
            }
            let accounted = cohort
                .passed_episodes
                .checked_add(cohort.failed_wrong_episodes)
                .and_then(|v| v.checked_add(cohort.stale_label_error_episodes))
                .and_then(|v| v.checked_add(cohort.unknown_unverified_episodes));
            if accounted != Some(cohort.evaluated_episodes) {
                return Err(format!(
                    "policy {} cohort {:?} passed+failed_wrong+stale_label_errors+unknown_unverified must equal evaluated_episodes ({})",
                    eval.policy.name(),
                    cohort.cohort_id,
                    cohort.evaluated_episodes
                ));
            }
            if cohort.baseline_passed_episodes > cohort.evaluated_episodes {
                return Err(format!(
                    "policy {} cohort {:?} baseline_passed_episodes exceeds evaluated_episodes",
                    eval.policy.name(),
                    cohort.cohort_id
                ));
            }
            if cohort.cohort_kind.is_forward() {
                has_forward = true;
            }
            if cohort.cohort_kind.is_past_retention() {
                has_past = true;
            }
        }
        if !has_forward || !has_past {
            return Err(format!(
                "policy {} must include at least one forward task cohort and one past-capability retention cohort",
                eval.policy.name()
            ));
        }
    }

    // All policy arms must share identical paired cohort definitions and denominators.
    type CohortSig<'a> = (&'a str, EvalSplit, EvalCohortKind, u64, u64);
    fn cohort_map(eval: &PolicyEvaluationInput) -> BTreeMap<&str, CohortSig<'_>> {
        eval.cohorts
            .iter()
            .map(|c| {
                (
                    c.cohort_id.as_str(),
                    (
                        c.family.as_str(),
                        c.split,
                        c.cohort_kind,
                        c.evaluated_episodes,
                        c.baseline_passed_episodes,
                    ),
                )
            })
            .collect()
    }
    let expected_cohorts = cohort_map(&spec.policy_evaluations[0]);
    for eval in &spec.policy_evaluations[1..] {
        if cohort_map(eval) != expected_cohorts {
            return Err(
                "all replay policy arms must share identical held-out cohort IDs, families, splits, kinds, evaluated_episodes, and baseline counts"
                    .into(),
            );
        }
    }

    Ok(())
}

fn uf_root(parents: &[usize], mut index: usize) -> usize {
    while parents[index] != index {
        index = parents[index];
    }
    index
}

fn uf_union(parents: &mut [usize], a: usize, b: usize) {
    let ra = uf_root(parents, a);
    let rb = uf_root(parents, b);
    if ra != rb {
        parents[ra.max(rb)] = ra.min(rb);
    }
}

/// Undirected transitive closure over content_key, lineage_group, parent_ids,
/// supersedes_ids, and changed_policy_pairs for split quarantine.
fn compute_split_components(
    rows: &[ExperienceRow],
    pairs: &[ChangedPolicyPair],
    id_to_index: &BTreeMap<&str, usize>,
) -> Vec<usize> {
    let mut parents: Vec<usize> = (0..rows.len()).collect();
    let mut by_content: BTreeMap<&str, usize> = BTreeMap::new();
    let mut by_lineage_group: BTreeMap<&str, usize> = BTreeMap::new();

    for (i, row) in rows.iter().enumerate() {
        if let Some(&prev) = by_content.get(row.content_key.as_str()) {
            uf_union(&mut parents, i, prev);
        } else {
            by_content.insert(&row.content_key, i);
        }
        if let Some(ref group) = row.lineage_group {
            if let Some(&prev) = by_lineage_group.get(group.as_str()) {
                uf_union(&mut parents, i, prev);
            } else {
                by_lineage_group.insert(group, i);
            }
        }
        for p in &row.parent_ids {
            uf_union(&mut parents, i, id_to_index[p.as_str()]);
        }
        for s in &row.supersedes_ids {
            uf_union(&mut parents, i, id_to_index[s.as_str()]);
        }
    }
    for pair in pairs {
        uf_union(
            &mut parents,
            id_to_index[pair.original_row_id.as_str()],
            id_to_index[pair.changed_row_id.as_str()],
        );
    }
    (0..rows.len()).map(|i| uf_root(&parents, i)).collect()
}

struct RowLineageInfo {
    status: LineageStatus,
    retracted_source_ids: Vec<String>,
    erratum_statuses: Vec<String>,
    superseded_by: Vec<String>,
    delayed_correction_applied: bool,
}

fn resolve_lineage(
    rows: &[ExperienceRow],
    events: &[CorrectionEvent],
    id_to_index: &BTreeMap<&str, usize>,
) -> Vec<RowLineageInfo> {
    let n = rows.len();
    let mut direct_retracted = vec![false; n];
    let mut trans_retracted = vec![false; n];
    let mut retracted_sources: Vec<BTreeSet<String>> = vec![BTreeSet::new(); n];
    let mut erratum_statuses: Vec<BTreeSet<String>> = vec![BTreeSet::new(); n];
    let mut delayed = vec![false; n];

    // Step 1: direct retractions from RetractWithErratum events.
    for event in events {
        if event.kind == CorrectionEventKind::RetractWithErratum {
            let idx = id_to_index[event.target_row_id.as_str()];
            direct_retracted[idx] = true;
            retracted_sources[idx].insert(rows[idx].row_id.clone());
            if let Some(ref status) = event.erratum_status {
                erratum_statuses[idx].insert(status.clone());
            }
            if event.arrival_step > rows[idx].stream_step {
                delayed[idx] = true;
            }
        }
    }

    // Step 2: content-key resurrection blocking — any other row sharing content_key
    // with a directly retracted row is transitively retracted.
    let mut retracted_content_keys: BTreeMap<&str, (BTreeSet<String>, BTreeSet<String>, bool)> =
        BTreeMap::new();
    for i in 0..n {
        if direct_retracted[i] {
            let entry = retracted_content_keys
                .entry(rows[i].content_key.as_str())
                .or_default();
            entry.0.extend(retracted_sources[i].iter().cloned());
            entry.1.extend(erratum_statuses[i].iter().cloned());
            entry.2 |= delayed[i];
        }
    }
    for i in 0..n {
        if !direct_retracted[i] {
            if let Some((srcs, errs, is_delayed)) =
                retracted_content_keys.get(rows[i].content_key.as_str())
            {
                trans_retracted[i] = true;
                retracted_sources[i].extend(srcs.iter().cloned());
                erratum_statuses[i].extend(errs.iter().cloned());
                delayed[i] |= *is_delayed;
            }
        }
    }

    // Step 3: bounded fixed-point propagation through parent_ids (derived rows).
    for _ in 0..n {
        let mut changed = false;
        for i in 0..n {
            for p_id in &rows[i].parent_ids {
                let p_idx = id_to_index[p_id.as_str()];
                if direct_retracted[p_idx] || trans_retracted[p_idx] {
                    if !direct_retracted[i] && !trans_retracted[i] {
                        trans_retracted[i] = true;
                        changed = true;
                    }
                    let src_copy: Vec<_> = retracted_sources[p_idx].iter().cloned().collect();
                    let err_copy: Vec<_> = erratum_statuses[p_idx].iter().cloned().collect();
                    let p_delayed = delayed[p_idx];
                    for s in src_copy {
                        if retracted_sources[i].insert(s) {
                            changed = true;
                        }
                    }
                    for e in err_copy {
                        if erratum_statuses[i].insert(e) {
                            changed = true;
                        }
                    }
                    if p_delayed && !delayed[i] {
                        delayed[i] = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Step 4: supersession by active (non-retracted) replacements.
    let mut superseded_by: Vec<BTreeSet<String>> = vec![BTreeSet::new(); n];
    for (repl_idx, row) in rows.iter().enumerate() {
        if direct_retracted[repl_idx] || trans_retracted[repl_idx] {
            continue;
        }
        for target_id in &row.supersedes_ids {
            let target_idx = id_to_index[target_id.as_str()];
            superseded_by[target_idx].insert(row.row_id.clone());
            if row.stream_step > rows[target_idx].stream_step {
                delayed[target_idx] = true;
            }
        }
    }
    for event in events {
        if event.kind == CorrectionEventKind::Supersede {
            let target_idx = id_to_index[event.target_row_id.as_str()];
            if let Some(ref repl_id) = event.replacement_row_id {
                let repl_idx = id_to_index[repl_id.as_str()];
                if !direct_retracted[repl_idx] && !trans_retracted[repl_idx] {
                    superseded_by[target_idx].insert(repl_id.clone());
                    if event.arrival_step > rows[target_idx].stream_step {
                        delayed[target_idx] = true;
                    }
                }
            }
        }
    }

    (0..n)
        .map(|i| {
            let status = if direct_retracted[i] {
                LineageStatus::Retracted
            } else if trans_retracted[i] {
                LineageStatus::TransitivelyRetracted
            } else if !superseded_by[i].is_empty() {
                LineageStatus::Superseded
            } else {
                LineageStatus::Active
            };
            RowLineageInfo {
                status,
                retracted_source_ids: retracted_sources[i].iter().cloned().collect(),
                erratum_statuses: erratum_statuses[i].iter().cloned().collect(),
                superseded_by: superseded_by[i].iter().cloned().collect(),
                delayed_correction_applied: delayed[i],
            }
        })
        .collect()
}

fn category_compliance(known: u64, has_unknown: bool, budget: u64) -> BudgetCompliance {
    if known > budget {
        BudgetCompliance::ExceedsBudget
    } else if has_unknown {
        BudgetCompliance::UnverifiableUnknownCost
    } else {
        BudgetCompliance::WithinBudget
    }
}

fn aggregate_replay_costs(rows: &[&ExperienceRow], budgets: &ReplayBudgets) -> ReplayCostAggregate {
    let mut storage_known = 0u64;
    let mut labeling_known = 0u64;
    let mut training_known = 0u64;
    let mut acquisition_known = 0u64;
    let mut evaluation_known = 0u64;

    let mut storage_unknown = false;
    let mut labeling_unknown = false;
    let mut training_unknown = false;
    let mut acquisition_unknown = false;
    let mut evaluation_unknown = false;
    let mut unknown_cost_rows = 0usize;

    for row in rows {
        let c = &row.costs;
        if !c.all_known() {
            unknown_cost_rows += 1;
        }
        match c.storage_units {
            Some(v) => storage_known += v,
            None => storage_unknown = true,
        }
        match c.labeling_units {
            Some(v) => labeling_known += v,
            None => labeling_unknown = true,
        }
        match c.training_units {
            Some(v) => training_known += v,
            None => training_unknown = true,
        }
        match c.acquisition_units {
            Some(v) => acquisition_known += v,
            None => acquisition_unknown = true,
        }
        match c.evaluation_units {
            Some(v) => evaluation_known += v,
            None => evaluation_unknown = true,
        }
    }

    let mut unknown_categories = Vec::new();
    if storage_unknown {
        unknown_categories.push("storage".into());
    }
    if labeling_unknown {
        unknown_categories.push("labeling".into());
    }
    if training_unknown {
        unknown_categories.push("training".into());
    }
    if acquisition_unknown {
        unknown_categories.push("acquisition".into());
    }
    if evaluation_unknown {
        unknown_categories.push("evaluation".into());
    }

    let known_sum_units =
        storage_known + labeling_known + training_known + acquisition_known + evaluation_known;
    let exact_total_units = if unknown_categories.is_empty() {
        Some(known_sum_units)
    } else {
        None
    };

    let storage_budget_compliance =
        category_compliance(storage_known, storage_unknown, budgets.storage_budget_units);
    let labeling_budget_compliance = category_compliance(
        labeling_known,
        labeling_unknown,
        budgets.labeling_budget_units,
    );
    let training_budget_compliance = category_compliance(
        training_known,
        training_unknown,
        budgets.training_budget_units,
    );

    let overall_budget_compliance = if storage_budget_compliance == BudgetCompliance::ExceedsBudget
        || labeling_budget_compliance == BudgetCompliance::ExceedsBudget
        || training_budget_compliance == BudgetCompliance::ExceedsBudget
    {
        BudgetCompliance::ExceedsBudget
    } else if !unknown_categories.is_empty() {
        BudgetCompliance::UnverifiableUnknownCost
    } else {
        BudgetCompliance::WithinBudget
    };

    ReplayCostAggregate {
        storage_known_units: storage_known,
        labeling_known_units: labeling_known,
        training_known_units: training_known,
        acquisition_known_units: acquisition_known,
        evaluation_known_units: evaluation_known,
        known_sum_units,
        exact_total_units,
        unknown_cost_rows,
        unknown_categories,
        storage_budget_compliance,
        labeling_budget_compliance,
        training_budget_compliance,
        overall_budget_compliance,
    }
}

fn classify_verdict(
    delta: i64,
    arm_unknown: u64,
    ref_unknown: u64,
    independent: bool,
) -> ComparisonVerdict {
    if !independent || delta == 0 {
        return ComparisonVerdict::Inconclusive;
    }
    let abs_delta = delta.unsigned_abs();
    if abs_delta <= arm_unknown.max(ref_unknown) {
        return ComparisonVerdict::Inconclusive;
    }
    if delta > 0 {
        ComparisonVerdict::Gain
    } else {
        ComparisonVerdict::Regression
    }
}

fn summarize_memory_retrieval(outcome: &MemoryRetrievalOutcome) -> MemoryRetrievalSummary {
    MemoryRetrievalSummary {
        accuracy_rate: RatioMetric::new(outcome.correct_queries, outcome.checked_queries),
        refresh_rate: RatioMetric::new(outcome.refresh_hits, outcome.refresh_total),
        preservation_rate: RatioMetric::new(outcome.preservation_hits, outcome.preservation_total),
        stale_verdict_leak_rate: RatioMetric::new(
            outcome.stale_verdict_leaks,
            outcome.stale_verdict_total,
        ),
        abstain_unknown_rate: RatioMetric::new(
            outcome.abstain_unknown_hits,
            outcome.abstain_unknown_total,
        ),
        outcome: outcome.clone(),
    }
}

fn summarize_learner_outcomes(cohorts: &[ReplayCohortOutcome]) -> ReplayLearnerOutcomeSummary {
    let mut evaluated = 0u64;
    let mut passed = 0u64;
    let mut failed_wrong = 0u64;
    let mut stale_errors = 0u64;
    let mut unknown_unverified = 0u64;
    let mut baseline_passed = 0u64;

    let mut fwd_pass = 0u64;
    let mut fwd_eval = 0u64;
    let mut past_pass = 0u64;
    let mut past_eval = 0u64;
    let mut cur_pass = 0u64;
    let mut cur_eval = 0u64;
    let mut stale_ctrl_pass = 0u64;
    let mut stale_ctrl_eval = 0u64;

    let mut all_independent = true;
    let mut summaries = Vec::with_capacity(cohorts.len());

    for c in cohorts {
        all_independent &= c.independent_of_selector;
        evaluated += c.evaluated_episodes;
        passed += c.passed_episodes;
        failed_wrong += c.failed_wrong_episodes;
        stale_errors += c.stale_label_error_episodes;
        unknown_unverified += c.unknown_unverified_episodes;
        baseline_passed += c.baseline_passed_episodes;

        if c.cohort_kind.is_forward() {
            fwd_pass += c.passed_episodes;
            fwd_eval += c.evaluated_episodes;
        }
        if c.cohort_kind.is_past_retention() {
            past_pass += c.passed_episodes;
            past_eval += c.evaluated_episodes;
        }
        if c.cohort_kind == EvalCohortKind::ChangedPolicyCurrent {
            cur_pass += c.passed_episodes;
            cur_eval += c.evaluated_episodes;
        }
        if c.cohort_kind == EvalCohortKind::ChangedPolicyStaleControl {
            stale_ctrl_pass += c.passed_episodes;
            stale_ctrl_eval += c.evaluated_episodes;
        }

        let pass_rate = RatioMetric::new(c.passed_episodes, c.evaluated_episodes);
        let stale_label_error_rate =
            RatioMetric::new(c.stale_label_error_episodes, c.evaluated_episodes);
        let unknown_unverified_rate =
            RatioMetric::new(c.unknown_unverified_episodes, c.evaluated_episodes);
        let baseline_pass_rate = RatioMetric::new(c.baseline_passed_episodes, c.evaluated_episodes);
        let delta_vs_baseline_episodes = i64::try_from(c.passed_episodes).expect("fits i64")
            - i64::try_from(c.baseline_passed_episodes).expect("fits i64");
        let delta_vs_baseline_bps = match (pass_rate.rate_bps, baseline_pass_rate.rate_bps) {
            (Some(a), Some(b)) => Some(i64::try_from(a).unwrap() - i64::try_from(b).unwrap()),
            _ => None,
        };
        let verdict_vs_baseline = classify_verdict(
            delta_vs_baseline_episodes,
            c.unknown_unverified_episodes,
            0,
            c.independent_of_selector,
        );
        summaries.push(ReplayCohortOutcomeSummary {
            outcome: c.clone(),
            pass_rate,
            stale_label_error_rate,
            unknown_unverified_rate,
            baseline_pass_rate,
            delta_vs_baseline_episodes,
            delta_vs_baseline_bps,
            verdict_vs_baseline,
        });
    }

    let overall_pass_rate = RatioMetric::new(passed, evaluated);
    let baseline_rate = RatioMetric::new(baseline_passed, evaluated);
    let delta_vs_baseline_episodes = i64::try_from(passed).expect("fits i64")
        - i64::try_from(baseline_passed).expect("fits i64");
    let delta_vs_baseline_bps = match (overall_pass_rate.rate_bps, baseline_rate.rate_bps) {
        (Some(a), Some(b)) => Some(i64::try_from(a).unwrap() - i64::try_from(b).unwrap()),
        _ => None,
    };

    ReplayLearnerOutcomeSummary {
        distinct_cohorts: cohorts.len(),
        all_cohorts_independently_checked: all_independent,
        evaluated_episodes: evaluated,
        passed_episodes: passed,
        failed_wrong_episodes: failed_wrong,
        stale_label_error_episodes: stale_errors,
        unknown_unverified_episodes: unknown_unverified,
        baseline_passed_episodes: baseline_passed,
        overall_pass_rate,
        overall_stale_label_error_rate: RatioMetric::new(stale_errors, evaluated),
        overall_unknown_unverified_rate: RatioMetric::new(unknown_unverified, evaluated),
        forward_task_pass_rate: RatioMetric::new(fwd_pass, fwd_eval),
        past_retention_pass_rate: RatioMetric::new(past_pass, past_eval),
        changed_policy_current_pass_rate: RatioMetric::new(cur_pass, cur_eval),
        changed_policy_stale_control_pass_rate: RatioMetric::new(stale_ctrl_pass, stale_ctrl_eval),
        delta_vs_baseline_episodes,
        delta_vs_baseline_bps,
        cohorts: summaries,
    }
}

fn evaluate_single_policy(
    spec: &ReplayPolicySpec,
    policy: ReplayPolicy,
    components: &[usize],
    tainted_components: &BTreeSet<usize>,
    lineage: &[RowLineageInfo],
    eval_input: &PolicyEvaluationInput,
) -> ReplayPolicyArmReport {
    let mut first_canonical: BTreeMap<&str, usize> = BTreeMap::new();
    let mut eligible_indices: Vec<usize> = Vec::new();
    let mut rows: Vec<ReplayRowResult> = Vec::with_capacity(spec.rows.len());

    for (idx, row) in spec.rows.iter().enumerate() {
        let info = &lineage[idx];
        let mut duplicate_of = None;

        let disposition = if row.split != ExperienceSplit::Train {
            ReplayDisposition::HeldOut
        } else if tainted_components.contains(&components[idx]) {
            ReplayDisposition::CrossSplitLineage
        } else if !row.conversion_complete {
            ReplayDisposition::InterruptedConversion
        } else if row.expired {
            ReplayDisposition::Expired
        } else if !row.costs.selection_budgets_known() {
            ReplayDisposition::UnknownCost
        } else if policy.enforces_correction_gate() && info.status == LineageStatus::Retracted {
            ReplayDisposition::Retracted
        } else if policy.enforces_correction_gate()
            && info.status == LineageStatus::TransitivelyRetracted
        {
            ReplayDisposition::TransitivelyRetracted
        } else if policy.enforces_correction_gate() && info.status == LineageStatus::Superseded {
            ReplayDisposition::Superseded
        } else if policy.enforces_correction_gate() && !row.label_verified {
            ReplayDisposition::UnverifiedLabel
        } else if let Some(&canonical_idx) = first_canonical.get(row.content_key.as_str()) {
            duplicate_of = Some(spec.rows[canonical_idx].row_id.clone());
            ReplayDisposition::Duplicate
        } else {
            first_canonical.insert(row.content_key.as_str(), idx);
            eligible_indices.push(idx);
            ReplayDisposition::OverBudget
        };

        rows.push(ReplayRowResult {
            row: row.clone(),
            component_id: spec.rows[components[idx]].row_id.clone(),
            lineage_status: info.status,
            retracted_source_ids: info.retracted_source_ids.clone(),
            erratum_statuses: info.erratum_statuses.clone(),
            superseded_by: info.superseded_by.clone(),
            delayed_correction_applied: info.delayed_correction_applied,
            disposition,
            duplicate_of,
            selection_order: None,
            leaked_retracted_or_superseded: false,
            charged_storage_units: 0,
            charged_labeling_units: 0,
            charged_training_units: 0,
        });
    }

    let mut rem_storage = spec.budgets.storage_budget_units;
    let mut rem_labeling = spec.budgets.labeling_budget_units;
    let mut rem_training = spec.budgets.training_budget_units;
    let mut selected_by_role: BTreeMap<TaskRole, usize> = BTreeMap::new();
    let mut selected_by_family: BTreeMap<&str, usize> = BTreeMap::new();
    let mut order = 0usize;

    loop {
        let next = eligible_indices
            .iter()
            .copied()
            .filter(|&i| {
                if rows[i].disposition != ReplayDisposition::OverBudget {
                    return false;
                }
                let c = &rows[i].row.costs;
                let s = c.storage_units.expect("eligible storage known");
                let l = c.labeling_units.expect("eligible labeling known");
                let t = c.training_units.expect("eligible training known");
                s <= rem_storage && l <= rem_labeling && t <= rem_training
            })
            .min_by_key(|&i| {
                let r = &spec.rows[i];
                match policy {
                    ReplayPolicy::NaiveFifoReplay => {
                        (0usize, 0usize, Reverse(0u64), r.stream_step, i)
                    }
                    ReplayPolicy::UncorrectedPriorityReplay => {
                        (0usize, 0usize, Reverse(r.priority_score), r.stream_step, i)
                    }
                    ReplayPolicy::RetractionAwareBalancedReplay => {
                        let role_count = *selected_by_role.get(&r.task_role).unwrap_or(&0);
                        let fam_count =
                            *selected_by_family.get(r.task_family.as_str()).unwrap_or(&0);
                        (
                            role_count,
                            fam_count,
                            Reverse(r.priority_score),
                            r.stream_step,
                            i,
                        )
                    }
                }
            });

        let Some(idx) = next else {
            break;
        };
        let s = rows[idx].row.costs.storage_units.expect("known storage");
        let l = rows[idx].row.costs.labeling_units.expect("known labeling");
        let t = rows[idx].row.costs.training_units.expect("known training");
        rem_storage -= s;
        rem_labeling -= l;
        rem_training -= t;
        order += 1;

        let disp = if rows[idx].row.provenance == ExperienceProvenance::Replay {
            ReplayDisposition::Replayed
        } else {
            ReplayDisposition::Retained
        };
        let leaked =
            rows[idx].lineage_status.is_stale_or_retracted() || !rows[idx].row.label_verified;
        rows[idx].disposition = disp;
        rows[idx].selection_order = Some(order);
        rows[idx].leaked_retracted_or_superseded = leaked;
        rows[idx].charged_storage_units = s;
        rows[idx].charged_labeling_units = l;
        rows[idx].charged_training_units = t;

        *selected_by_role
            .entry(spec.rows[idx].task_role)
            .or_default() += 1;
        *selected_by_family
            .entry(spec.rows[idx].task_family.as_str())
            .or_default() += 1;
    }

    let mut pop = ReplayPopulation::default();
    let mut retracted_leaked = 0usize;
    let mut superseded_leaked = 0usize;
    let mut unverified_leaked = 0usize;
    let mut prov_selected = ProvenanceSelectedCounts::default();

    let mut selected_refs: Vec<&ExperienceRow> = Vec::new();
    let mut excluded_refs: Vec<&ExperienceRow> = Vec::new();
    let mut all_refs: Vec<&ExperienceRow> = Vec::with_capacity(rows.len());

    for rr in &rows {
        pop.total += 1;
        all_refs.push(&rr.row);
        match rr.disposition {
            ReplayDisposition::HeldOut => pop.held_out += 1,
            ReplayDisposition::CrossSplitLineage => pop.cross_split_lineage += 1,
            ReplayDisposition::InterruptedConversion => pop.interrupted_conversion += 1,
            ReplayDisposition::Expired => pop.expired += 1,
            ReplayDisposition::UnknownCost => pop.unknown_cost += 1,
            ReplayDisposition::Retracted => pop.retracted += 1,
            ReplayDisposition::TransitivelyRetracted => pop.transitively_retracted += 1,
            ReplayDisposition::Superseded => pop.superseded += 1,
            ReplayDisposition::UnverifiedLabel => pop.unverified_label += 1,
            ReplayDisposition::Duplicate => pop.duplicate += 1,
            ReplayDisposition::OverBudget => pop.over_budget += 1,
            ReplayDisposition::Retained => pop.retained += 1,
            ReplayDisposition::Replayed => pop.replayed += 1,
        }
        if rr.disposition.is_selected() {
            selected_refs.push(&rr.row);
            match rr.row.provenance {
                ExperienceProvenance::SelfSupervised => prov_selected.self_supervised += 1,
                ExperienceProvenance::Mined => prov_selected.mined += 1,
                ExperienceProvenance::Replay => prov_selected.replay += 1,
            }
            if rr.lineage_status.is_retracted() {
                retracted_leaked += 1;
            } else if rr.lineage_status == LineageStatus::Superseded {
                superseded_leaked += 1;
            } else if !rr.row.label_verified {
                unverified_leaked += 1;
            }
        } else {
            excluded_refs.push(&rr.row);
        }
    }

    let eligible_roles: BTreeSet<String> = eligible_indices
        .iter()
        .map(|&i| spec.rows[i].task_role.name().to_string())
        .collect();
    let selected_roles: BTreeSet<String> = selected_by_role
        .keys()
        .map(|r| r.name().to_string())
        .collect();
    let eligible_families: BTreeSet<String> = eligible_indices
        .iter()
        .map(|&i| spec.rows[i].task_family.clone())
        .collect();
    let selected_families: BTreeSet<String> = selected_by_family
        .keys()
        .map(|s| (*s).to_string())
        .collect();

    let selected_total = pop.selected_total() as u64;
    let selection = SelectionLeakageSummary {
        selected_over_total: RatioMetric::new(selected_total, pop.total as u64),
        selected_over_eligible: RatioMetric::new(selected_total, eligible_indices.len() as u64),
        retracted_leaked_count: retracted_leaked,
        superseded_leaked_count: superseded_leaked,
        unverified_leaked_count: unverified_leaked,
        retracted_experience_leakage_rate: RatioMetric::new(
            retracted_leaked as u64,
            selected_total,
        ),
        stale_label_leakage_rate: RatioMetric::new(
            (retracted_leaked + superseded_leaked) as u64,
            selected_total,
        ),
        provenance_selected: prov_selected,
        task_role_coverage: RatioMetric::new(
            selected_roles.len() as u64,
            eligible_roles.len() as u64,
        ),
        selected_task_roles: selected_roles.into_iter().collect(),
        eligible_task_roles: eligible_roles.into_iter().collect(),
        task_family_coverage: RatioMetric::new(
            selected_families.len() as u64,
            eligible_families.len() as u64,
        ),
        selected_task_families: selected_families.into_iter().collect(),
        eligible_task_families: eligible_families.into_iter().collect(),
        population: pop,
        policy_eligible_candidates: eligible_indices.len(),
    };

    ReplayPolicyArmReport {
        policy,
        enforces_correction_gate: policy.enforces_correction_gate(),
        selection,
        selected_storage_units: spec.budgets.storage_budget_units - rem_storage,
        remaining_storage_units: rem_storage,
        selected_labeling_units: spec.budgets.labeling_budget_units - rem_labeling,
        remaining_labeling_units: rem_labeling,
        selected_training_units: spec.budgets.training_budget_units - rem_training,
        remaining_training_units: rem_training,
        selected_work_costs: aggregate_replay_costs(&selected_refs, &spec.budgets),
        excluded_and_retracted_work_costs: aggregate_replay_costs(&excluded_refs, &spec.budgets),
        all_stream_costs: aggregate_replay_costs(&all_refs, &spec.budgets),
        memory_retrieval: summarize_memory_retrieval(&eval_input.memory_retrieval),
        learner_outcomes: summarize_learner_outcomes(&eval_input.cohorts),
        rows,
    }
}

fn compare_arm_cohorts(
    arm: &ReplayPolicyArmReport,
    reference: &ReplayPolicyArmReport,
) -> (Vec<PolicyCohortComparison>, VerdictTallies) {
    let ref_map: BTreeMap<&str, &ReplayCohortOutcomeSummary> = reference
        .learner_outcomes
        .cohorts
        .iter()
        .map(|c| (c.outcome.cohort_id.as_str(), c))
        .collect();

    let mut out = Vec::with_capacity(arm.learner_outcomes.cohorts.len());
    let mut tallies = VerdictTallies::default();

    for c in &arm.learner_outcomes.cohorts {
        let r = ref_map[c.outcome.cohort_id.as_str()];
        let pass_delta = i64::try_from(c.outcome.passed_episodes).expect("fits i64")
            - i64::try_from(r.outcome.passed_episodes).expect("fits i64");
        let pass_rate_delta_bps = match (c.pass_rate.rate_bps, r.pass_rate.rate_bps) {
            (Some(a), Some(b)) => Some(i64::try_from(a).unwrap() - i64::try_from(b).unwrap()),
            _ => None,
        };
        let stale_error_delta = i64::try_from(c.outcome.stale_label_error_episodes)
            .expect("fits i64")
            - i64::try_from(r.outcome.stale_label_error_episodes).expect("fits i64");
        let verdict = classify_verdict(
            pass_delta,
            c.outcome.unknown_unverified_episodes,
            r.outcome.unknown_unverified_episodes,
            c.outcome.independent_of_selector && r.outcome.independent_of_selector,
        );
        match verdict {
            ComparisonVerdict::Gain => tallies.gains += 1,
            ComparisonVerdict::Regression => tallies.regressions += 1,
            ComparisonVerdict::Inconclusive => tallies.inconclusive += 1,
        }
        out.push(PolicyCohortComparison {
            cohort_id: c.outcome.cohort_id.clone(),
            family: c.outcome.family.clone(),
            split: c.outcome.split,
            cohort_kind: c.outcome.cohort_kind,
            evaluated_episodes: c.outcome.evaluated_episodes,
            arm_policy: arm.policy,
            reference_policy: reference.policy,
            arm_passed: c.outcome.passed_episodes,
            reference_passed: r.outcome.passed_episodes,
            pass_delta,
            pass_rate_delta_bps,
            arm_stale_label_errors: c.outcome.stale_label_error_episodes,
            reference_stale_label_errors: r.outcome.stale_label_error_episodes,
            stale_error_delta,
            verdict,
        });
    }
    (out, tallies)
}

pub fn compare_replay_policies(
    spec: &ReplayPolicySpec,
) -> Result<ReplayPolicyComparisonResult, String> {
    validate_replay_spec(spec)?;

    let id_to_index: BTreeMap<&str, usize> = spec
        .rows
        .iter()
        .enumerate()
        .map(|(i, r)| (r.row_id.as_str(), i))
        .collect();
    let components = compute_split_components(&spec.rows, &spec.changed_policy_pairs, &id_to_index);
    let tainted_components: BTreeSet<usize> = spec
        .rows
        .iter()
        .enumerate()
        .filter(|(_, r)| r.split != ExperienceSplit::Train)
        .map(|(i, _)| components[i])
        .collect();
    let lineage = resolve_lineage(&spec.rows, &spec.correction_events, &id_to_index);

    let eval_by_policy: BTreeMap<ReplayPolicy, &PolicyEvaluationInput> = spec
        .policy_evaluations
        .iter()
        .map(|e| (e.policy, e))
        .collect();

    let arms: Vec<ReplayPolicyArmReport> = ReplayPolicy::all()
        .into_iter()
        .map(|policy| {
            evaluate_single_policy(
                spec,
                policy,
                &components,
                &tainted_components,
                &lineage,
                eval_by_policy[&policy],
            )
        })
        .collect();

    let min_storage = arms
        .iter()
        .map(|a| a.selected_storage_units)
        .min()
        .unwrap_or(0);
    let max_storage = arms
        .iter()
        .map(|a| a.selected_storage_units)
        .max()
        .unwrap_or(0);
    let min_labeling = arms
        .iter()
        .map(|a| a.selected_labeling_units)
        .min()
        .unwrap_or(0);
    let max_labeling = arms
        .iter()
        .map(|a| a.selected_labeling_units)
        .max()
        .unwrap_or(0);
    let min_training = arms
        .iter()
        .map(|a| a.selected_training_units)
        .min()
        .unwrap_or(0);
    let max_training = arms
        .iter()
        .map(|a| a.selected_training_units)
        .max()
        .unwrap_or(0);

    let storage_rem = max_storage - min_storage;
    let labeling_rem = max_labeling - min_labeling;
    let training_rem = max_training - min_training;

    let all_storage_within = arms
        .iter()
        .all(|a| a.selected_work_costs.storage_budget_compliance == BudgetCompliance::WithinBudget);
    let all_labeling_within = arms.iter().all(|a| {
        a.selected_work_costs.labeling_budget_compliance == BudgetCompliance::WithinBudget
    });
    let all_training_within = arms.iter().all(|a| {
        a.selected_work_costs.training_budget_compliance == BudgetCompliance::WithinBudget
    });

    let storage_budget_matched = all_storage_within && storage_rem == 0;
    let labeling_budget_matched = all_labeling_within && labeling_rem == 0;
    let training_budget_matched = all_training_within && training_rem == 0;
    let all_stream_work_fully_accounted = arms
        .iter()
        .all(|a| a.all_stream_costs.exact_total_units.is_some());

    let matched_budgets = ReplayMatchedBudgetSummary {
        storage_budget_units: spec.budgets.storage_budget_units,
        labeling_budget_units: spec.budgets.labeling_budget_units,
        training_budget_units: spec.budgets.training_budget_units,
        storage_unmatched_remainder_units: storage_rem,
        labeling_unmatched_remainder_units: labeling_rem,
        training_unmatched_remainder_units: training_rem,
        storage_budget_matched,
        labeling_budget_matched,
        training_budget_matched,
        all_three_budgets_matched: storage_budget_matched
            && labeling_budget_matched
            && training_budget_matched,
        all_stream_work_fully_accounted,
    };

    let naive = &arms[0];
    let priority = &arms[1];
    let retraction = &arms[2];

    let (mut vs_naive, _) = compare_arm_cohorts(priority, naive);
    let (retraction_vs_naive, retraction_vs_naive_verdicts) =
        compare_arm_cohorts(retraction, naive);
    vs_naive.extend(retraction_vs_naive);

    let (cohort_comparisons_retraction_vs_priority, retraction_vs_priority_verdicts) =
        compare_arm_cohorts(retraction, priority);

    let delayed_correction_events = spec
        .correction_events
        .iter()
        .filter(|e| e.arrival_step > spec.rows[id_to_index[e.target_row_id.as_str()]].stream_step)
        .count();

    Ok(ReplayPolicyComparisonResult {
        experiment_id: spec.experiment_id.clone(),
        owner_pins: spec.owner_pins.clone(),
        cost_basis: spec.cost_basis.clone(),
        budgets: spec.budgets.clone(),
        total_stream_rows: spec.rows.len(),
        total_correction_events: spec.correction_events.len(),
        delayed_correction_events,
        changed_policy_pair_count: spec.changed_policy_pairs.len(),
        matched_budgets,
        arms,
        cohort_comparisons_vs_naive: vs_naive,
        cohort_comparisons_retraction_vs_priority,
        retraction_vs_naive_verdicts,
        retraction_vs_priority_verdicts,
    })
}

// ---------------------------------------------------------------------------
// Bounded JSON Parsing
// ---------------------------------------------------------------------------

fn parse_string_vec(
    obj: &JsonObject,
    key: &str,
    what: &str,
    max_len: usize,
) -> Result<Vec<String>, String> {
    let arr = req_array(obj, key, what)?;
    if arr.len() > max_len {
        return Err(format!("{what}.{key} exceeds maximum length ({max_len})"));
    }
    let mut out = Vec::with_capacity(arr.len());
    for (idx, val) in arr.iter().enumerate() {
        match val {
            JsonValue::String(s) => out.push(s.clone()),
            _ => return Err(format!("{what}.{key}[{idx}] must be a string")),
        }
    }
    Ok(out)
}

fn parse_row_cost(obj: &JsonObject, label: &str) -> Result<ReplayRowCost, String> {
    reject_unknown_keys(
        obj,
        &[
            "storage_units",
            "labeling_units",
            "training_units",
            "acquisition_units",
            "evaluation_units",
        ],
        label,
    )?;
    Ok(ReplayRowCost {
        storage_units: opt_u64(obj, "storage_units", label)?,
        labeling_units: opt_u64(obj, "labeling_units", label)?,
        training_units: opt_u64(obj, "training_units", label)?,
        acquisition_units: opt_u64(obj, "acquisition_units", label)?,
        evaluation_units: opt_u64(obj, "evaluation_units", label)?,
    })
}

pub fn parse_replay_policy_spec_json(raw: &str) -> Result<ReplayPolicySpec, String> {
    let parsed = parse_json(raw)?;
    let root = as_object(&parsed, "spec")?;
    reject_unknown_keys(
        root,
        &[
            "schema",
            "experiment_id",
            "owner_pins",
            "budgets",
            "cost_basis",
            "rows",
            "correction_events",
            "changed_policy_pairs",
            "policy_evaluations",
        ],
        "spec",
    )?;
    let schema = req_str(root, "schema", "spec")?;
    if schema != REPLAY_INPUT_SCHEMA {
        return Err(format!(
            "unsupported spec schema {schema:?}; expected {REPLAY_INPUT_SCHEMA:?}"
        ));
    }

    let pins_obj = req_object(root, "owner_pins", "spec")?;
    reject_unknown_keys(
        pins_obj,
        &[
            "corpus_revision",
            "memory_owner_repo",
            "memory_owner_revision",
            "training_owner_repo",
            "training_owner_revision",
            "memory_policy_revision",
            "learner_revision",
            "checker_revision",
        ],
        "spec.owner_pins",
    )?;
    let owner_pins = OwnerPins {
        corpus_revision: req_str(pins_obj, "corpus_revision", "spec.owner_pins")?,
        memory_owner_repo: req_str(pins_obj, "memory_owner_repo", "spec.owner_pins")?,
        memory_owner_revision: req_str(pins_obj, "memory_owner_revision", "spec.owner_pins")?,
        training_owner_repo: req_str(pins_obj, "training_owner_repo", "spec.owner_pins")?,
        training_owner_revision: req_str(pins_obj, "training_owner_revision", "spec.owner_pins")?,
        memory_policy_revision: req_str(pins_obj, "memory_policy_revision", "spec.owner_pins")?,
        learner_revision: req_str(pins_obj, "learner_revision", "spec.owner_pins")?,
        checker_revision: req_str(pins_obj, "checker_revision", "spec.owner_pins")?,
    };

    let budgets_obj = req_object(root, "budgets", "spec")?;
    reject_unknown_keys(
        budgets_obj,
        &[
            "storage_budget_units",
            "labeling_budget_units",
            "training_budget_units",
        ],
        "spec.budgets",
    )?;
    let budgets = ReplayBudgets {
        storage_budget_units: req_u64(budgets_obj, "storage_budget_units", "spec.budgets")?,
        labeling_budget_units: req_u64(budgets_obj, "labeling_budget_units", "spec.budgets")?,
        training_budget_units: req_u64(budgets_obj, "training_budget_units", "spec.budgets")?,
    };

    let raw_rows = req_array(root, "rows", "spec")?;
    if raw_rows.is_empty() || raw_rows.len() > MAX_EXPERIENCE_ROWS {
        return Err(format!(
            "spec.rows must contain 1..={MAX_EXPERIENCE_ROWS} items"
        ));
    }
    let mut rows = Vec::with_capacity(raw_rows.len());
    for (i, val) in raw_rows.iter().enumerate() {
        let label = format!("spec.rows[{i}]");
        let obj = as_object(val, &label)?;
        reject_unknown_keys(
            obj,
            &[
                "row_id",
                "stream_step",
                "provenance",
                "provenance_label",
                "label_source",
                "split",
                "task_family",
                "task_role",
                "fact_key",
                "effective_date",
                "content_key",
                "lineage_group",
                "parent_ids",
                "supersedes_ids",
                "priority_score",
                "expired",
                "conversion_complete",
                "label_verified",
                "costs",
            ],
            &label,
        )?;
        let costs_obj = req_object(obj, "costs", &label)?;
        rows.push(ExperienceRow {
            row_id: req_str(obj, "row_id", &label)?,
            stream_step: req_u64(obj, "stream_step", &label)?,
            provenance: ExperienceProvenance::parse(&req_str(obj, "provenance", &label)?)?,
            provenance_label: req_str(obj, "provenance_label", &label)?,
            label_source: req_str(obj, "label_source", &label)?,
            split: ExperienceSplit::parse(&req_str(obj, "split", &label)?)?,
            task_family: req_str(obj, "task_family", &label)?,
            task_role: TaskRole::parse(&req_str(obj, "task_role", &label)?)?,
            fact_key: req_str(obj, "fact_key", &label)?,
            effective_date: opt_str(obj, "effective_date", &label)?,
            content_key: req_str(obj, "content_key", &label)?,
            lineage_group: opt_str(obj, "lineage_group", &label)?,
            parent_ids: parse_string_vec(obj, "parent_ids", &label, MAX_LINKS_PER_ROW)?,
            supersedes_ids: parse_string_vec(obj, "supersedes_ids", &label, MAX_LINKS_PER_ROW)?,
            priority_score: req_u64(obj, "priority_score", &label)?,
            expired: req_bool(obj, "expired", &label)?,
            conversion_complete: req_bool(obj, "conversion_complete", &label)?,
            label_verified: req_bool(obj, "label_verified", &label)?,
            costs: parse_row_cost(costs_obj, &format!("{label}.costs"))?,
        });
    }

    let raw_events = req_array(root, "correction_events", "spec")?;
    if raw_events.len() > MAX_CORRECTION_EVENTS {
        return Err(format!(
            "spec.correction_events exceeds {MAX_CORRECTION_EVENTS} items"
        ));
    }
    let mut correction_events = Vec::with_capacity(raw_events.len());
    for (i, val) in raw_events.iter().enumerate() {
        let label = format!("spec.correction_events[{i}]");
        let obj = as_object(val, &label)?;
        reject_unknown_keys(
            obj,
            &[
                "event_id",
                "arrival_step",
                "kind",
                "target_row_id",
                "replacement_row_id",
                "reason",
                "erratum_status",
            ],
            &label,
        )?;
        correction_events.push(CorrectionEvent {
            event_id: req_str(obj, "event_id", &label)?,
            arrival_step: req_u64(obj, "arrival_step", &label)?,
            kind: CorrectionEventKind::parse(&req_str(obj, "kind", &label)?)?,
            target_row_id: req_str(obj, "target_row_id", &label)?,
            replacement_row_id: opt_str(obj, "replacement_row_id", &label)?,
            reason: req_str(obj, "reason", &label)?,
            erratum_status: opt_str(obj, "erratum_status", &label)?,
        });
    }

    let raw_pairs = req_array(root, "changed_policy_pairs", "spec")?;
    if raw_pairs.len() > MAX_CHANGED_POLICY_PAIRS {
        return Err(format!(
            "spec.changed_policy_pairs exceeds {MAX_CHANGED_POLICY_PAIRS} items"
        ));
    }
    let mut changed_policy_pairs = Vec::with_capacity(raw_pairs.len());
    for (i, val) in raw_pairs.iter().enumerate() {
        let label = format!("spec.changed_policy_pairs[{i}]");
        let obj = as_object(val, &label)?;
        reject_unknown_keys(
            obj,
            &[
                "pair_id",
                "policy_key",
                "original_row_id",
                "changed_row_id",
                "original_effective_date",
                "changed_effective_date",
                "changed_fields",
                "unchanged_fields",
                "lineage_group",
                "held_out_decision_key_external",
            ],
            &label,
        )?;
        changed_policy_pairs.push(ChangedPolicyPair {
            pair_id: req_str(obj, "pair_id", &label)?,
            policy_key: req_str(obj, "policy_key", &label)?,
            original_row_id: req_str(obj, "original_row_id", &label)?,
            changed_row_id: req_str(obj, "changed_row_id", &label)?,
            original_effective_date: req_str(obj, "original_effective_date", &label)?,
            changed_effective_date: req_str(obj, "changed_effective_date", &label)?,
            changed_fields: parse_string_vec(obj, "changed_fields", &label, MAX_LINKS_PER_ROW)?,
            unchanged_fields: parse_string_vec(obj, "unchanged_fields", &label, MAX_LINKS_PER_ROW)?,
            lineage_group: req_str(obj, "lineage_group", &label)?,
            held_out_decision_key_external: req_bool(
                obj,
                "held_out_decision_key_external",
                &label,
            )?,
        });
    }

    let raw_evals = req_array(root, "policy_evaluations", "spec")?;
    if raw_evals.len() != ReplayPolicy::all().len() {
        return Err(format!(
            "spec.policy_evaluations must contain exactly {} entries",
            ReplayPolicy::all().len()
        ));
    }
    let mut policy_evaluations = Vec::with_capacity(raw_evals.len());
    for (i, val) in raw_evals.iter().enumerate() {
        let label = format!("spec.policy_evaluations[{i}]");
        let obj = as_object(val, &label)?;
        reject_unknown_keys(obj, &["policy", "memory_retrieval", "cohorts"], &label)?;
        let mr_label = format!("{label}.memory_retrieval");
        let mr_obj = req_object(obj, "memory_retrieval", &label)?;
        reject_unknown_keys(
            mr_obj,
            &[
                "checker_id",
                "source_status",
                "receipt_sha256",
                "checked_queries",
                "correct_queries",
                "refresh_hits",
                "refresh_total",
                "preservation_hits",
                "preservation_total",
                "stale_verdict_leaks",
                "stale_verdict_total",
                "abstain_unknown_hits",
                "abstain_unknown_total",
            ],
            &mr_label,
        )?;
        let memory_retrieval = MemoryRetrievalOutcome {
            checker_id: req_str(mr_obj, "checker_id", &mr_label)?,
            source_status: OutcomeSourceStatus::parse(&req_str(
                mr_obj,
                "source_status",
                &mr_label,
            )?)?,
            receipt_sha256: opt_str(mr_obj, "receipt_sha256", &mr_label)?,
            checked_queries: req_u64(mr_obj, "checked_queries", &mr_label)?,
            correct_queries: req_u64(mr_obj, "correct_queries", &mr_label)?,
            refresh_hits: req_u64(mr_obj, "refresh_hits", &mr_label)?,
            refresh_total: req_u64(mr_obj, "refresh_total", &mr_label)?,
            preservation_hits: req_u64(mr_obj, "preservation_hits", &mr_label)?,
            preservation_total: req_u64(mr_obj, "preservation_total", &mr_label)?,
            stale_verdict_leaks: req_u64(mr_obj, "stale_verdict_leaks", &mr_label)?,
            stale_verdict_total: req_u64(mr_obj, "stale_verdict_total", &mr_label)?,
            abstain_unknown_hits: req_u64(mr_obj, "abstain_unknown_hits", &mr_label)?,
            abstain_unknown_total: req_u64(mr_obj, "abstain_unknown_total", &mr_label)?,
        };

        let raw_cohorts = req_array(obj, "cohorts", &label)?;
        if raw_cohorts.len() < 2 || raw_cohorts.len() > MAX_EVAL_COHORTS {
            return Err(format!(
                "{label}.cohorts must contain 2..={MAX_EVAL_COHORTS} entries"
            ));
        }
        let mut cohorts = Vec::with_capacity(raw_cohorts.len());
        for (ci, cval) in raw_cohorts.iter().enumerate() {
            let clabel = format!("{label}.cohorts[{ci}]");
            let cobj = as_object(cval, &clabel)?;
            reject_unknown_keys(
                cobj,
                &[
                    "cohort_id",
                    "family",
                    "split",
                    "cohort_kind",
                    "checker_id",
                    "independent_of_selector",
                    "source_status",
                    "receipt_sha256",
                    "evaluated_episodes",
                    "passed_episodes",
                    "failed_wrong_episodes",
                    "stale_label_error_episodes",
                    "unknown_unverified_episodes",
                    "baseline_passed_episodes",
                ],
                &clabel,
            )?;
            cohorts.push(ReplayCohortOutcome {
                cohort_id: req_str(cobj, "cohort_id", &clabel)?,
                family: req_str(cobj, "family", &clabel)?,
                split: EvalSplit::parse(&req_str(cobj, "split", &clabel)?)?,
                cohort_kind: EvalCohortKind::parse(&req_str(cobj, "cohort_kind", &clabel)?)?,
                checker_id: req_str(cobj, "checker_id", &clabel)?,
                independent_of_selector: req_bool(cobj, "independent_of_selector", &clabel)?,
                source_status: OutcomeSourceStatus::parse(&req_str(
                    cobj,
                    "source_status",
                    &clabel,
                )?)?,
                receipt_sha256: opt_str(cobj, "receipt_sha256", &clabel)?,
                evaluated_episodes: req_u64(cobj, "evaluated_episodes", &clabel)?,
                passed_episodes: req_u64(cobj, "passed_episodes", &clabel)?,
                failed_wrong_episodes: req_u64(cobj, "failed_wrong_episodes", &clabel)?,
                stale_label_error_episodes: req_u64(cobj, "stale_label_error_episodes", &clabel)?,
                unknown_unverified_episodes: req_u64(cobj, "unknown_unverified_episodes", &clabel)?,
                baseline_passed_episodes: req_u64(cobj, "baseline_passed_episodes", &clabel)?,
            });
        }

        policy_evaluations.push(PolicyEvaluationInput {
            policy: ReplayPolicy::parse(&req_str(obj, "policy", &label)?)?,
            memory_retrieval,
            cohorts,
        });
    }

    let spec = ReplayPolicySpec {
        experiment_id: req_str(root, "experiment_id", "spec")?,
        owner_pins,
        budgets,
        cost_basis: req_str(root, "cost_basis", "spec")?,
        rows,
        correction_events,
        changed_policy_pairs,
        policy_evaluations,
    };
    validate_replay_spec(&spec)?;
    Ok(spec)
}

// ---------------------------------------------------------------------------
// Deterministic JSON & Markdown Serialization
// ---------------------------------------------------------------------------

fn string_list_json(items: &[String]) -> String {
    let parts: Vec<String> = items.iter().map(|s| quoted(s)).collect();
    format!("[{}]", parts.join(","))
}

fn ratio_json(r: RatioMetric) -> String {
    format!(
        "{{\"numerator\":{},\"denominator\":{},\"rate_bps\":{}}}",
        r.numerator,
        r.denominator,
        fmt_opt_u64(r.rate_bps)
    )
}

fn owner_pins_json(pins: &OwnerPins) -> String {
    format!(
        "{{\"corpus_revision\":{},\"memory_owner_repo\":{},\"memory_owner_revision\":{},\"training_owner_repo\":{},\"training_owner_revision\":{},\"memory_policy_revision\":{},\"learner_revision\":{},\"checker_revision\":{}}}",
        quoted(&pins.corpus_revision),
        quoted(&pins.memory_owner_repo),
        quoted(&pins.memory_owner_revision),
        quoted(&pins.training_owner_repo),
        quoted(&pins.training_owner_revision),
        quoted(&pins.memory_policy_revision),
        quoted(&pins.learner_revision),
        quoted(&pins.checker_revision),
    )
}

fn budgets_json(b: &ReplayBudgets) -> String {
    format!(
        "{{\"storage_budget_units\":{},\"labeling_budget_units\":{},\"training_budget_units\":{}}}",
        b.storage_budget_units, b.labeling_budget_units, b.training_budget_units
    )
}

fn row_cost_json(c: &ReplayRowCost) -> String {
    format!(
        "{{\"storage_units\":{},\"labeling_units\":{},\"training_units\":{},\"acquisition_units\":{},\"evaluation_units\":{}}}",
        fmt_opt_u64(c.storage_units),
        fmt_opt_u64(c.labeling_units),
        fmt_opt_u64(c.training_units),
        fmt_opt_u64(c.acquisition_units),
        fmt_opt_u64(c.evaluation_units),
    )
}

fn experience_row_json(row: &ExperienceRow) -> String {
    format!(
        "{{\"row_id\":{},\"stream_step\":{},\"provenance\":{},\"provenance_label\":{},\"label_source\":{},\"split\":{},\"task_family\":{},\"task_role\":{},\"fact_key\":{},\"effective_date\":{},\"content_key\":{},\"lineage_group\":{},\"parent_ids\":{},\"supersedes_ids\":{},\"priority_score\":{},\"expired\":{},\"conversion_complete\":{},\"label_verified\":{},\"costs\":{}}}",
        quoted(&row.row_id),
        row.stream_step,
        quoted(row.provenance.name()),
        quoted(&row.provenance_label),
        quoted(&row.label_source),
        quoted(row.split.name()),
        quoted(&row.task_family),
        quoted(row.task_role.name()),
        quoted(&row.fact_key),
        opt_quoted(row.effective_date.as_deref()),
        quoted(&row.content_key),
        opt_quoted(row.lineage_group.as_deref()),
        string_list_json(&row.parent_ids),
        string_list_json(&row.supersedes_ids),
        row.priority_score,
        row.expired,
        row.conversion_complete,
        row.label_verified,
        row_cost_json(&row.costs),
    )
}

fn correction_event_json(e: &CorrectionEvent) -> String {
    format!(
        "{{\"event_id\":{},\"arrival_step\":{},\"kind\":{},\"target_row_id\":{},\"replacement_row_id\":{},\"reason\":{},\"erratum_status\":{}}}",
        quoted(&e.event_id),
        e.arrival_step,
        quoted(e.kind.name()),
        quoted(&e.target_row_id),
        opt_quoted(e.replacement_row_id.as_deref()),
        quoted(&e.reason),
        opt_quoted(e.erratum_status.as_deref()),
    )
}

fn changed_pair_json(p: &ChangedPolicyPair) -> String {
    format!(
        "{{\"pair_id\":{},\"policy_key\":{},\"original_row_id\":{},\"changed_row_id\":{},\"original_effective_date\":{},\"changed_effective_date\":{},\"changed_fields\":{},\"unchanged_fields\":{},\"lineage_group\":{},\"held_out_decision_key_external\":{}}}",
        quoted(&p.pair_id),
        quoted(&p.policy_key),
        quoted(&p.original_row_id),
        quoted(&p.changed_row_id),
        quoted(&p.original_effective_date),
        quoted(&p.changed_effective_date),
        string_list_json(&p.changed_fields),
        string_list_json(&p.unchanged_fields),
        quoted(&p.lineage_group),
        p.held_out_decision_key_external,
    )
}

fn memory_outcome_json(m: &MemoryRetrievalOutcome) -> String {
    format!(
        "{{\"checker_id\":{},\"source_status\":{},\"receipt_sha256\":{},\"checked_queries\":{},\"correct_queries\":{},\"refresh_hits\":{},\"refresh_total\":{},\"preservation_hits\":{},\"preservation_total\":{},\"stale_verdict_leaks\":{},\"stale_verdict_total\":{},\"abstain_unknown_hits\":{},\"abstain_unknown_total\":{}}}",
        quoted(&m.checker_id),
        quoted(m.source_status.name()),
        opt_quoted(m.receipt_sha256.as_deref()),
        m.checked_queries,
        m.correct_queries,
        m.refresh_hits,
        m.refresh_total,
        m.preservation_hits,
        m.preservation_total,
        m.stale_verdict_leaks,
        m.stale_verdict_total,
        m.abstain_unknown_hits,
        m.abstain_unknown_total,
    )
}

fn cohort_outcome_json(c: &ReplayCohortOutcome) -> String {
    format!(
        "{{\"cohort_id\":{},\"family\":{},\"split\":{},\"cohort_kind\":{},\"checker_id\":{},\"independent_of_selector\":{},\"source_status\":{},\"receipt_sha256\":{},\"evaluated_episodes\":{},\"passed_episodes\":{},\"failed_wrong_episodes\":{},\"stale_label_error_episodes\":{},\"unknown_unverified_episodes\":{},\"baseline_passed_episodes\":{}}}",
        quoted(&c.cohort_id),
        quoted(&c.family),
        quoted(c.split.name()),
        quoted(c.cohort_kind.name()),
        quoted(&c.checker_id),
        c.independent_of_selector,
        quoted(c.source_status.name()),
        opt_quoted(c.receipt_sha256.as_deref()),
        c.evaluated_episodes,
        c.passed_episodes,
        c.failed_wrong_episodes,
        c.stale_label_error_episodes,
        c.unknown_unverified_episodes,
        c.baseline_passed_episodes,
    )
}

pub fn replay_policy_spec_json(spec: &ReplayPolicySpec) -> String {
    let rows: Vec<String> = spec.rows.iter().map(experience_row_json).collect();
    let events: Vec<String> = spec
        .correction_events
        .iter()
        .map(correction_event_json)
        .collect();
    let pairs: Vec<String> = spec
        .changed_policy_pairs
        .iter()
        .map(changed_pair_json)
        .collect();
    let evals: Vec<String> = spec
        .policy_evaluations
        .iter()
        .map(|e| {
            let cohorts: Vec<String> = e.cohorts.iter().map(cohort_outcome_json).collect();
            format!(
                "{{\"policy\":{},\"memory_retrieval\":{},\"cohorts\":[{}]}}",
                quoted(e.policy.name()),
                memory_outcome_json(&e.memory_retrieval),
                cohorts.join(",\n")
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"owner_pins\":{},\"budgets\":{},\"cost_basis\":{},\"rows\":[{}],\"correction_events\":[{}],\"changed_policy_pairs\":[{}],\"policy_evaluations\":[{}]}}\n",
        quoted(REPLAY_INPUT_SCHEMA),
        quoted(&spec.experiment_id),
        owner_pins_json(&spec.owner_pins),
        budgets_json(&spec.budgets),
        quoted(&spec.cost_basis),
        rows.join(",\n"),
        events.join(",\n"),
        pairs.join(",\n"),
        evals.join(",\n"),
    )
}

fn cost_aggregate_json(c: &ReplayCostAggregate) -> String {
    format!(
        "{{\"storage_known_units\":{},\"labeling_known_units\":{},\"training_known_units\":{},\"acquisition_known_units\":{},\"evaluation_known_units\":{},\"known_sum_units\":{},\"exact_total_units\":{},\"unknown_cost_rows\":{},\"unknown_categories\":{},\"storage_budget_compliance\":{},\"labeling_budget_compliance\":{},\"training_budget_compliance\":{},\"overall_budget_compliance\":{}}}",
        c.storage_known_units,
        c.labeling_known_units,
        c.training_known_units,
        c.acquisition_known_units,
        c.evaluation_known_units,
        c.known_sum_units,
        fmt_opt_u64(c.exact_total_units),
        c.unknown_cost_rows,
        string_list_json(&c.unknown_categories),
        quoted(c.storage_budget_compliance.name()),
        quoted(c.labeling_budget_compliance.name()),
        quoted(c.training_budget_compliance.name()),
        quoted(c.overall_budget_compliance.name()),
    )
}

fn row_result_json(r: &ReplayRowResult) -> String {
    format!(
        "{{\"row\":{},\"component_id\":{},\"lineage_status\":{},\"retracted_source_ids\":{},\"erratum_statuses\":{},\"superseded_by\":{},\"delayed_correction_applied\":{},\"disposition\":{},\"duplicate_of\":{},\"selection_order\":{},\"leaked_retracted_or_superseded\":{},\"charged_storage_units\":{},\"charged_labeling_units\":{},\"charged_training_units\":{}}}",
        experience_row_json(&r.row),
        quoted(&r.component_id),
        quoted(r.lineage_status.name()),
        string_list_json(&r.retracted_source_ids),
        string_list_json(&r.erratum_statuses),
        string_list_json(&r.superseded_by),
        r.delayed_correction_applied,
        quoted(r.disposition.name()),
        opt_quoted(r.duplicate_of.as_deref()),
        r.selection_order
            .map_or_else(|| "null".into(), |n| n.to_string()),
        r.leaked_retracted_or_superseded,
        r.charged_storage_units,
        r.charged_labeling_units,
        r.charged_training_units,
    )
}

fn cohort_comparison_json(c: &PolicyCohortComparison) -> String {
    format!(
        "{{\"cohort_id\":{},\"family\":{},\"split\":{},\"cohort_kind\":{},\"evaluated_episodes\":{},\"arm_policy\":{},\"reference_policy\":{},\"arm_passed\":{},\"reference_passed\":{},\"pass_delta\":{},\"pass_rate_delta_bps\":{},\"arm_stale_label_errors\":{},\"reference_stale_label_errors\":{},\"stale_error_delta\":{},\"verdict\":{}}}",
        quoted(&c.cohort_id),
        quoted(&c.family),
        quoted(c.split.name()),
        quoted(c.cohort_kind.name()),
        c.evaluated_episodes,
        quoted(c.arm_policy.name()),
        quoted(c.reference_policy.name()),
        c.arm_passed,
        c.reference_passed,
        c.pass_delta,
        fmt_opt_i64(c.pass_rate_delta_bps),
        c.arm_stale_label_errors,
        c.reference_stale_label_errors,
        c.stale_error_delta,
        quoted(c.verdict.name()),
    )
}

pub fn replay_policy_results_json(result: &ReplayPolicyComparisonResult) -> String {
    let arms_json: Vec<String> = result
        .arms
        .iter()
        .map(|arm| {
            let p = &arm.selection.population;
            let sel = &arm.selection;
            let mr = &arm.memory_retrieval;
            let lo = &arm.learner_outcomes;
            let cohorts_json: Vec<String> = lo
                .cohorts
                .iter()
                .map(|c| {
                    format!(
                        "{{\"cohort\":{},\"pass_rate\":{},\"stale_label_error_rate\":{},\"unknown_unverified_rate\":{},\"baseline_pass_rate\":{},\"delta_vs_baseline_episodes\":{},\"delta_vs_baseline_bps\":{},\"verdict_vs_baseline\":{}}}",
                        cohort_outcome_json(&c.outcome),
                        ratio_json(c.pass_rate),
                        ratio_json(c.stale_label_error_rate),
                        ratio_json(c.unknown_unverified_rate),
                        ratio_json(c.baseline_pass_rate),
                        c.delta_vs_baseline_episodes,
                        fmt_opt_i64(c.delta_vs_baseline_bps),
                        quoted(c.verdict_vs_baseline.name()),
                    )
                })
                .collect();
            let rows_json: Vec<String> = arm.rows.iter().map(row_result_json).collect();

            format!(
                "{{\"policy\":{},\"enforces_correction_gate\":{},\"selected_budgets\":{{\"storage_used\":{},\"storage_remaining\":{},\"labeling_used\":{},\"labeling_remaining\":{},\"training_used\":{},\"training_remaining\":{}}},\"selection_and_leakage\":{{\"metric_class\":\"non_outcome_intermediate\",\"population\":{{\"total\":{},\"held_out\":{},\"cross_split_lineage\":{},\"interrupted_conversion\":{},\"expired\":{},\"unknown_cost\":{},\"retracted\":{},\"transitively_retracted\":{},\"superseded\":{},\"unverified_label\":{},\"duplicate\":{},\"over_budget\":{},\"retained\":{},\"replayed\":{}}},\"policy_eligible_candidates\":{},\"selected_total\":{},\"selected_over_total\":{},\"selected_over_eligible\":{},\"retracted_leaked_count\":{},\"superseded_leaked_count\":{},\"unverified_leaked_count\":{},\"retracted_experience_leakage_rate\":{},\"stale_label_leakage_rate\":{},\"provenance_selected\":{{\"self_supervised\":{},\"mined\":{},\"replay\":{}}},\"task_role_coverage\":{},\"selected_task_roles\":{},\"eligible_task_roles\":{},\"task_family_coverage\":{},\"selected_task_families\":{},\"eligible_task_families\":{}}},\"costs\":{{\"selected_work\":{},\"excluded_and_retracted_work\":{},\"all_stream_work\":{}}},\"memory_retrieval_outcomes\":{{\"metric_class\":\"memory_owner_retrieval_separate_from_learner\",\"raw\":{},\"accuracy_rate\":{},\"refresh_rate\":{},\"preservation_rate\":{},\"stale_verdict_leak_rate\":{},\"abstain_unknown_rate\":{}}},\"learner_task_outcomes\":{{\"metric_class\":\"independently_checked_held_out_learner_outcomes\",\"distinct_cohorts\":{},\"all_cohorts_independently_checked\":{},\"evaluated_episodes\":{},\"passed_episodes\":{},\"failed_wrong_episodes\":{},\"stale_label_error_episodes\":{},\"unknown_unverified_episodes\":{},\"baseline_passed_episodes\":{},\"overall_pass_rate\":{},\"overall_stale_label_error_rate\":{},\"overall_unknown_unverified_rate\":{},\"forward_task_pass_rate\":{},\"past_retention_pass_rate\":{},\"changed_policy_current_pass_rate\":{},\"changed_policy_stale_control_pass_rate\":{},\"delta_vs_baseline_episodes\":{},\"delta_vs_baseline_bps\":{},\"cohorts\":[{}]}},\"rows\":[{}]}}",
                quoted(arm.policy.name()),
                arm.enforces_correction_gate,
                arm.selected_storage_units,
                arm.remaining_storage_units,
                arm.selected_labeling_units,
                arm.remaining_labeling_units,
                arm.selected_training_units,
                arm.remaining_training_units,
                p.total,
                p.held_out,
                p.cross_split_lineage,
                p.interrupted_conversion,
                p.expired,
                p.unknown_cost,
                p.retracted,
                p.transitively_retracted,
                p.superseded,
                p.unverified_label,
                p.duplicate,
                p.over_budget,
                p.retained,
                p.replayed,
                sel.policy_eligible_candidates,
                p.selected_total(),
                ratio_json(sel.selected_over_total),
                ratio_json(sel.selected_over_eligible),
                sel.retracted_leaked_count,
                sel.superseded_leaked_count,
                sel.unverified_leaked_count,
                ratio_json(sel.retracted_experience_leakage_rate),
                ratio_json(sel.stale_label_leakage_rate),
                sel.provenance_selected.self_supervised,
                sel.provenance_selected.mined,
                sel.provenance_selected.replay,
                ratio_json(sel.task_role_coverage),
                string_list_json(&sel.selected_task_roles),
                string_list_json(&sel.eligible_task_roles),
                ratio_json(sel.task_family_coverage),
                string_list_json(&sel.selected_task_families),
                string_list_json(&sel.eligible_task_families),
                cost_aggregate_json(&arm.selected_work_costs),
                cost_aggregate_json(&arm.excluded_and_retracted_work_costs),
                cost_aggregate_json(&arm.all_stream_costs),
                memory_outcome_json(&mr.outcome),
                ratio_json(mr.accuracy_rate),
                ratio_json(mr.refresh_rate),
                ratio_json(mr.preservation_rate),
                ratio_json(mr.stale_verdict_leak_rate),
                ratio_json(mr.abstain_unknown_rate),
                lo.distinct_cohorts,
                lo.all_cohorts_independently_checked,
                lo.evaluated_episodes,
                lo.passed_episodes,
                lo.failed_wrong_episodes,
                lo.stale_label_error_episodes,
                lo.unknown_unverified_episodes,
                lo.baseline_passed_episodes,
                ratio_json(lo.overall_pass_rate),
                ratio_json(lo.overall_stale_label_error_rate),
                ratio_json(lo.overall_unknown_unverified_rate),
                ratio_json(lo.forward_task_pass_rate),
                ratio_json(lo.past_retention_pass_rate),
                ratio_json(lo.changed_policy_current_pass_rate),
                ratio_json(lo.changed_policy_stale_control_pass_rate),
                lo.delta_vs_baseline_episodes,
                fmt_opt_i64(lo.delta_vs_baseline_bps),
                cohorts_json.join(",\n"),
                rows_json.join(",\n"),
            )
        })
        .collect();

    let mb = &result.matched_budgets;
    let cmp_naive: Vec<String> = result
        .cohort_comparisons_vs_naive
        .iter()
        .map(cohort_comparison_json)
        .collect();
    let cmp_priority: Vec<String> = result
        .cohort_comparisons_retraction_vs_priority
        .iter()
        .map(cohort_comparison_json)
        .collect();

    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"package_version\":{},\"source_revision\":null,\"source_revision_status\":\"not_recorded\",\"owner_pins\":{},\"cost_basis\":{},\"budgets\":{},\"stream_summary\":{{\"total_rows\":{},\"total_correction_events\":{},\"delayed_correction_events\":{},\"changed_policy_pairs\":{}}},\"matched_budgets\":{{\"storage_budget_units\":{},\"labeling_budget_units\":{},\"training_budget_units\":{},\"storage_unmatched_remainder_units\":{},\"labeling_unmatched_remainder_units\":{},\"training_unmatched_remainder_units\":{},\"storage_budget_matched\":{},\"labeling_budget_matched\":{},\"training_budget_matched\":{},\"all_three_budgets_matched\":{},\"all_stream_work_fully_accounted\":{}}},\"verdict_tallies\":{{\"retraction_aware_vs_naive\":{{\"gains\":{},\"regressions\":{},\"inconclusive\":{}}},\"retraction_aware_vs_priority\":{{\"gains\":{},\"regressions\":{},\"inconclusive\":{}}}}},\"measurement_scope\":\"Pure Data Lab retained/replayed policy accounting under corrections referencing memory-lab @ 0b1a557a and rsi-lab @ a667d4e8 contracts. Memory retrieval correctness and learner task outcomes remain separate results; no memory store, compiler, or replay trainer ran in Data Lab.\",\"arms\":[{}],\"cohort_comparisons_vs_naive\":[{}],\"cohort_comparisons_retraction_vs_priority\":[{}]}}\n",
        quoted(REPLAY_REPORT_SCHEMA),
        quoted(&result.experiment_id),
        quoted(env!("CARGO_PKG_VERSION")),
        owner_pins_json(&result.owner_pins),
        quoted(&result.cost_basis),
        budgets_json(&result.budgets),
        result.total_stream_rows,
        result.total_correction_events,
        result.delayed_correction_events,
        result.changed_policy_pair_count,
        mb.storage_budget_units,
        mb.labeling_budget_units,
        mb.training_budget_units,
        mb.storage_unmatched_remainder_units,
        mb.labeling_unmatched_remainder_units,
        mb.training_unmatched_remainder_units,
        mb.storage_budget_matched,
        mb.labeling_budget_matched,
        mb.training_budget_matched,
        mb.all_three_budgets_matched,
        mb.all_stream_work_fully_accounted,
        result.retraction_vs_naive_verdicts.gains,
        result.retraction_vs_naive_verdicts.regressions,
        result.retraction_vs_naive_verdicts.inconclusive,
        result.retraction_vs_priority_verdicts.gains,
        result.retraction_vs_priority_verdicts.regressions,
        result.retraction_vs_priority_verdicts.inconclusive,
        arms_json.join(",\n"),
        cmp_naive.join(",\n"),
        cmp_priority.join(",\n"),
    )
}

fn fmt_bps(bps: Option<u64>) -> String {
    match bps {
        Some(v) => format!("{}.{:02}%", v / 100, v % 100),
        None => "n/a".into(),
    }
}

pub fn replay_policy_summary_markdown(result: &ReplayPolicyComparisonResult) -> String {
    let mut text = format!(
        "# Data Lab retained & replayed experience comparison under corrections\n\n\
         Experiment `{}` | Corpus `{}` | Memory owner `{} @ {}` | Training owner `{} @ {}`\n\
         Memory policy `{}` | Learner `{}` | Checker `{}`\n\
         Stream: {} rows, {} correction events ({} delayed), {} paired original/changed-policy records.\n\
         Matched budgets: storage `{}`, labeling `{}`, training `{}` (all three matched: `{}`; full-stream exact cost known: `{}`).\n\n",
        result.experiment_id,
        result.owner_pins.corpus_revision,
        result.owner_pins.memory_owner_repo,
        result.owner_pins.memory_owner_revision,
        result.owner_pins.training_owner_repo,
        result.owner_pins.training_owner_revision,
        result.owner_pins.memory_policy_revision,
        result.owner_pins.learner_revision,
        result.owner_pins.checker_revision,
        result.total_stream_rows,
        result.total_correction_events,
        result.delayed_correction_events,
        result.changed_policy_pair_count,
        result.budgets.storage_budget_units,
        result.budgets.labeling_budget_units,
        result.budgets.training_budget_units,
        result.matched_budgets.all_three_budgets_matched,
        result.matched_budgets.all_stream_work_fully_accounted,
    );

    text.push_str(
        "## 1. Selection, budgets, and retracted-experience leakage (intermediate, non-outcome)\n\n\
         | Policy | Selected (retained/replayed) | Storage | Labeling | Training | Retracted leakage | Stale leakage (retracted+superseded) | Task-role coverage |\n\
         | --- | --- | --- | --- | --- | --- | --- | --- |\n",
    );
    for arm in &result.arms {
        let s = &arm.selection;
        let p = &s.population;
        writeln!(
            text,
            "| {} | {}/{} ({}/{}) | {}/{} | {}/{} | {}/{} | {}/{} ({}) | {}/{} ({}) | {}/{} |",
            arm.policy.name(),
            p.selected_total(),
            p.total,
            p.retained,
            p.replayed,
            arm.selected_storage_units,
            result.budgets.storage_budget_units,
            arm.selected_labeling_units,
            result.budgets.labeling_budget_units,
            arm.selected_training_units,
            result.budgets.training_budget_units,
            s.retracted_experience_leakage_rate.numerator,
            s.retracted_experience_leakage_rate.denominator,
            fmt_bps(s.retracted_experience_leakage_rate.rate_bps),
            s.stale_label_leakage_rate.numerator,
            s.stale_label_leakage_rate.denominator,
            fmt_bps(s.stale_label_leakage_rate.rate_bps),
            s.task_role_coverage.numerator,
            s.task_role_coverage.denominator,
        )
        .expect("String write");
    }

    text.push_str(
        "\n## 2. Complete row disposition accounting (mutually exclusive, sums to total rows)\n\n\
         | Policy | Total | Held out | Cross-split | Interrupted | Expired | Unknown cost | Retracted | Trans-retracted | Superseded | Unverified | Duplicate | Over budget | Retained | Replayed |\n\
         | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n",
    );
    for arm in &result.arms {
        let p = &arm.selection.population;
        writeln!(
            text,
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            arm.policy.name(),
            p.total,
            p.held_out,
            p.cross_split_lineage,
            p.interrupted_conversion,
            p.expired,
            p.unknown_cost,
            p.retracted,
            p.transitively_retracted,
            p.superseded,
            p.unverified_label,
            p.duplicate,
            p.over_budget,
            p.retained,
            p.replayed,
        )
        .expect("String write");
    }

    text.push_str(
        "\n## 3. Full-stream cost preservation (separate categories; unknown cost never coerced to 0)\n\n\
         | Policy | Selected known/exact | Excluded+retracted known/exact | All-stream known floor | All-stream exact total | Unknown-cost rows | All-stream compliance |\n\
         | --- | --- | --- | --- | --- | --- | --- |\n",
    );
    for arm in &result.arms {
        let sel_exact = arm
            .selected_work_costs
            .exact_total_units
            .map_or_else(|| "null".into(), |v| v.to_string());
        let exc_exact = arm
            .excluded_and_retracted_work_costs
            .exact_total_units
            .map_or_else(|| "null".into(), |v| v.to_string());
        let all_exact = arm
            .all_stream_costs
            .exact_total_units
            .map_or_else(|| "null".into(), |v| v.to_string());
        writeln!(
            text,
            "| {} | {}/{} | {}/{} | {} | {} | {} | {} |",
            arm.policy.name(),
            arm.selected_work_costs.known_sum_units,
            sel_exact,
            arm.excluded_and_retracted_work_costs.known_sum_units,
            exc_exact,
            arm.all_stream_costs.known_sum_units,
            all_exact,
            arm.all_stream_costs.unknown_cost_rows,
            arm.all_stream_costs.overall_budget_compliance.name(),
        )
        .expect("String write");
    }

    text.push_str(
        "\n## 4. Memory-owner retrieval outcomes (separate from learner outcomes)\n\n\
         | Policy | Source status | Accuracy | Refresh | Preservation | Stale-verdict leaks | Abstain/unknown |\n\
         | --- | --- | --- | --- | --- | --- | --- |\n",
    );
    for arm in &result.arms {
        let m = &arm.memory_retrieval;
        writeln!(
            text,
            "| {} | {} | {}/{} ({}) | {}/{} ({}) | {}/{} ({}) | {}/{} ({}) | {}/{} ({}) |",
            arm.policy.name(),
            m.outcome.source_status.name(),
            m.accuracy_rate.numerator,
            m.accuracy_rate.denominator,
            fmt_bps(m.accuracy_rate.rate_bps),
            m.refresh_rate.numerator,
            m.refresh_rate.denominator,
            fmt_bps(m.refresh_rate.rate_bps),
            m.preservation_rate.numerator,
            m.preservation_rate.denominator,
            fmt_bps(m.preservation_rate.rate_bps),
            m.stale_verdict_leak_rate.numerator,
            m.stale_verdict_leak_rate.denominator,
            fmt_bps(m.stale_verdict_leak_rate.rate_bps),
            m.abstain_unknown_rate.numerator,
            m.abstain_unknown_rate.denominator,
            fmt_bps(m.abstain_unknown_rate.rate_bps),
        )
        .expect("String write");
    }

    text.push_str(
        "\n## 5. Independently checked learner task outcomes (separate from memory retrieval)\n\n\
         | Policy | Overall pass | Forward tasks | Past retention | Changed-policy current | Stale-policy control | Stale-label errors | Unknown/unverified |\n\
         | --- | --- | --- | --- | --- | --- | --- | --- |\n",
    );
    for arm in &result.arms {
        let lo = &arm.learner_outcomes;
        writeln!(
            text,
            "| {} | {}/{} ({}) | {}/{} ({}) | {}/{} ({}) | {}/{} ({}) | {}/{} ({}) | {}/{} ({}) | {}/{} ({}) |",
            arm.policy.name(),
            lo.overall_pass_rate.numerator,
            lo.overall_pass_rate.denominator,
            fmt_bps(lo.overall_pass_rate.rate_bps),
            lo.forward_task_pass_rate.numerator,
            lo.forward_task_pass_rate.denominator,
            fmt_bps(lo.forward_task_pass_rate.rate_bps),
            lo.past_retention_pass_rate.numerator,
            lo.past_retention_pass_rate.denominator,
            fmt_bps(lo.past_retention_pass_rate.rate_bps),
            lo.changed_policy_current_pass_rate.numerator,
            lo.changed_policy_current_pass_rate.denominator,
            fmt_bps(lo.changed_policy_current_pass_rate.rate_bps),
            lo.changed_policy_stale_control_pass_rate.numerator,
            lo.changed_policy_stale_control_pass_rate.denominator,
            fmt_bps(lo.changed_policy_stale_control_pass_rate.rate_bps),
            lo.overall_stale_label_error_rate.numerator,
            lo.overall_stale_label_error_rate.denominator,
            fmt_bps(lo.overall_stale_label_error_rate.rate_bps),
            lo.overall_unknown_unverified_rate.numerator,
            lo.overall_unknown_unverified_rate.denominator,
            fmt_bps(lo.overall_unknown_unverified_rate.rate_bps),
        )
        .expect("String write");
    }

    text.push_str(
        "\n## 6. Scoped cohort comparison: retraction-aware-balanced-replay vs naive-fifo-replay\n\n\
         | Cohort | Kind | Split | Retraction-aware | Naive FIFO | Pass delta | Stale-error delta | Verdict |\n\
         | --- | --- | --- | --- | --- | --- | --- | --- |\n",
    );
    for c in result
        .cohort_comparisons_vs_naive
        .iter()
        .filter(|c| c.arm_policy == ReplayPolicy::RetractionAwareBalancedReplay)
    {
        writeln!(
            text,
            "| {} | {} | {} | {}/{} | {}/{} | {:+} | {:+} | {} |",
            c.cohort_id,
            c.cohort_kind.name(),
            c.split.name(),
            c.arm_passed,
            c.evaluated_episodes,
            c.reference_passed,
            c.evaluated_episodes,
            c.pass_delta,
            c.stale_error_delta,
            c.verdict.name(),
        )
        .expect("String write");
    }

    writeln!(
        text,
        "\nVerdict tallies (retraction-aware vs naive-fifo): {} gains, {} regressions, {} inconclusive.\n\
         Verdict tallies (retraction-aware vs uncorrected-priority): {} gains, {} regressions, {} inconclusive.\n\n\
         ## Scope and limits\n\n\
         - Data Lab owns cohort/policy accounting, transitive split quarantine, correction-lineage audit, and matched-budget reporting. Memory semantics and evaluation stay in `OnixResearch/memory-lab @ 0b1a557a` / Mneme / Memory IR; episode conversion, mining, and replay training stay in `OnixResearch/rsi-lab @ a667d4e8`.\n\
         - No memory store, compiler, or replay trainer ran in Data Lab. Built-in retrieval and learner outcomes are explicitly tagged with their `source_status`.\n\
         - Empty `COMPLETE` confirms artifact publication only; repeated identical output bytes verify deterministic repeatability, not statistical replication or production acceptance.",
        result.retraction_vs_naive_verdicts.gains,
        result.retraction_vs_naive_verdicts.regressions,
        result.retraction_vs_naive_verdicts.inconclusive,
        result.retraction_vs_priority_verdicts.gains,
        result.retraction_vs_priority_verdicts.regressions,
        result.retraction_vs_priority_verdicts.inconclusive,
    )
    .expect("String write");

    text
}
