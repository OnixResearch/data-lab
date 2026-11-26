//! Pure, bounded, default-off evaluation harness for rollout-calibrated task
//! filtering and mechanical task chaining against static task pools under
//! strictly matched rollout and labeling budgets (`#15`, building on `#2`,
//! `#3`, `#4`, and `#10`).
//!
//! No live RL training, LLM inference, clock, or filesystem effects run here.
//! Pins the `@ibragim_bad` / `@radixark` X bookmark triage proposal as strictly
//! non-gating, enforces `default_off_enforced = true` and
//! `live_rl_execution_enabled = false`, verifies FIPS 180-4 SHA-256 task
//! digests, runs undirected transitive split quarantine before probing or
//! chaining, explicitly charges all atomic and composite calibration probe
//! rollouts and labeling units against the shared matched budget, enforces `#3`
//! 6-dimension cost accounting (`unknown != 0`, definite budget overflow
//! checked before incomplete cost), executes negative controls (hidden
//! calibration-budget cheating, uncalibrated over-chaining collapse,
//! default-off enforcement), and gates paired held-out cohort deltas on exact
//! evaluated-set equality alongside atomic-skill retention checks.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;

use crate::cost_accounting::{CostMeasurement, CostStatus};
use crate::json::{
    as_object, fmt_opt_i64, fmt_opt_u64, opt_quoted, opt_str, opt_u64, parse_json, quoted,
    reject_unknown_keys, req_array, req_bool, req_object, req_str, req_u64, JsonObject, JsonValue,
};
use crate::rsi_splits::is_sha256_hex;
use crate::sha256::sha256_hex;

pub const ROLLOUT_CHAINING_INPUT_SCHEMA: &str = "data-lab.rollout-calibrated-chaining-input.v1";
pub const ROLLOUT_CHAINING_REPORT_SCHEMA: &str = "data-lab.rollout-calibrated-chaining.v1";

pub const PINNED_IBRAGIM_POST_URL: &str = "https://x.com/ibragim_bad/status/2123170114749026737";
pub const PINNED_IBRAGIM_PHOTO_URL: &str =
    "https://x.com/ibragim_bad/status/2123170114749026737/photo/1";
pub const PINNED_RADIXARK_POST_URL: &str =
    "https://twitter.com/radixark/status/2123115052127633536";

pub const MAX_TASKS: usize = 128;
pub const MAX_ARMS: usize = 8;
pub const MAX_COHORTS: usize = 8;
pub const MAX_PROBE_OUTCOMES: usize = 32;
pub const MAX_CHAIN_DEPTH: usize = 6;
pub const MAX_RUNS_PER_ARM: usize = 8;
pub const MAX_FIELD_BYTES: usize = 256;
pub const MAX_TEXT_BYTES: usize = 1_024;
pub const MAX_COST_UNITS: u64 = 10_000_000;

fn bounded(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_FIELD_BYTES
}

fn bounded_text(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_TEXT_BYTES
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TaskSplit {
    Train,
    Validation,
    Test,
    Lockbox,
}

impl TaskSplit {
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
                "invalid task split {value:?}; expected train, validation, test, or lockbox"
            )),
        }
    }

    pub fn is_held_out(self) -> bool {
        self != Self::Train
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DifficultyBand {
    TooEasy,
    InTargetBand,
    TooHard,
}

impl DifficultyBand {
    pub fn name(self) -> &'static str {
        match self {
            Self::TooEasy => "too_easy",
            Self::InTargetBand => "in_target_band",
            Self::TooHard => "too_hard",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TaskDisposition {
    HeldOut,
    CrossSplitQuarantined,
    UnknownCostExcluded,
    DuplicateExcluded,
    Eligible,
}

impl TaskDisposition {
    pub fn name(self) -> &'static str {
        match self {
            Self::HeldOut => "held_out",
            Self::CrossSplitQuarantined => "cross_split_quarantined",
            Self::UnknownCostExcluded => "unknown_cost_excluded",
            Self::DuplicateExcluded => "duplicate_excluded",
            Self::Eligible => "eligible",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ChainingArmKind {
    StaticUnfilteredPool,
    StaticDifficultyFilteredNoChain,
    UncalibratedRandomChaining,
    RolloutCalibratedChaining,
    HiddenCalibrationBudgetControl,
}

impl ChainingArmKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::StaticUnfilteredPool => "static_unfiltered_pool",
            Self::StaticDifficultyFilteredNoChain => "static_difficulty_filtered_no_chain",
            Self::UncalibratedRandomChaining => "uncalibrated_random_chaining",
            Self::RolloutCalibratedChaining => "rollout_calibrated_chaining",
            Self::HiddenCalibrationBudgetControl => "hidden_calibration_budget_control",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "static_unfiltered_pool" => Ok(Self::StaticUnfilteredPool),
            "static_difficulty_filtered_no_chain" => Ok(Self::StaticDifficultyFilteredNoChain),
            "uncalibrated_random_chaining" => Ok(Self::UncalibratedRandomChaining),
            "rollout_calibrated_chaining" => Ok(Self::RolloutCalibratedChaining),
            "hidden_calibration_budget_control" => Ok(Self::HiddenCalibrationBudgetControl),
            _ => Err(format!("invalid chaining arm kind {value:?}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CohortRole {
    CompositeTransfer,
    HarderGeneralization,
    RetentionCheck,
}

impl CohortRole {
    pub fn name(self) -> &'static str {
        match self {
            Self::CompositeTransfer => "composite_transfer",
            Self::HarderGeneralization => "harder_generalization",
            Self::RetentionCheck => "retention_check",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "composite_transfer" => Ok(Self::CompositeTransfer),
            "harder_generalization" => Ok(Self::HarderGeneralization),
            "retention_check" => Ok(Self::RetentionCheck),
            _ => Err(format!(
                "invalid cohort role {value:?}; expected composite_transfer, harder_generalization, or retention_check"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ArmVerdict {
    Baseline,
    Gain,
    Regression,
    CollapsedOverChained,
    DisqualifiedHiddenCalibrationBudget,
    DefaultOffInactive,
    InconclusiveBudgetExceeded,
    InconclusiveIncompleteCost,
    Inconclusive,
}

impl ArmVerdict {
    pub fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Gain => "gain",
            Self::Regression => "regression",
            Self::CollapsedOverChained => "collapsed_over_chained",
            Self::DisqualifiedHiddenCalibrationBudget => "disqualified_hidden_calibration_budget",
            Self::DefaultOffInactive => "default_off_inactive",
            Self::InconclusiveBudgetExceeded => "inconclusive_budget_exceeded",
            Self::InconclusiveIncompleteCost => "inconclusive_incomplete_cost",
            Self::Inconclusive => "inconclusive",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RolloutChainingSourcePins {
    pub ibragim_post_url: String,
    pub ibragim_photo_url: String,
    pub radixark_post_url: String,
    pub triage_note: String,
    pub author_claims_non_gating: bool,
    pub no_unverified_speedup_targets: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RolloutCalibrationConfig {
    pub target_min_solve_rate_bps: u64,
    pub target_max_solve_rate_bps: u64,
    pub min_chain_depth: usize,
    pub max_chain_depth: usize,
    pub handoff_penalty_bps: u64,
    pub probe_rollouts_per_atomic_task: u64,
    pub probe_rollouts_per_composite_task: u64,
    pub probe_label_units_per_task: u64,
    pub probe_label_units_per_composite: u64,
    pub train_rollouts_per_selected_task: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RolloutChainingBudgets {
    pub matched_total_rollout_budget: u64,
    pub matched_total_label_budget_units: u64,
    pub matched_total_six_dim_cost_budget_units: u64,
    pub min_heldout_gain_bps: u64,
    pub max_retention_drop_bps: u64,
    pub min_target_band_rate_bps: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AtomicTaskSpec {
    pub task_id: String,
    pub domain: String,
    pub family: String,
    pub content_key: String,
    pub parent_task_id: Option<String>,
    pub split: TaskSplit,
    pub input_schema: String,
    pub output_schema: String,
    pub chainable: bool,
    pub payload_summary: String,
    pub declared_content_sha256: String,
    pub probe_outcomes: Vec<bool>,
    pub label_cost_units: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeldOutCohortSpec {
    pub cohort_id: String,
    pub domain: String,
    pub role: CohortRole,
    pub evaluated_set_sha256: String,
    pub held_out_families: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairedRunOutcome {
    pub run_id: String,
    pub ordering: String,
    pub cohort_id: String,
    pub evaluated_set_sha256: String,
    pub planned: u64,
    pub passed: u64,
    pub failed: u64,
    pub timeouts: u64,
    pub unverified_unknown: u64,
    pub missing: u64,
}

impl PairedRunOutcome {
    pub fn pass_rate_bps(&self) -> u64 {
        if self.planned == 0 {
            0
        } else {
            (self.passed * 10_000) / self.planned
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainingSixDimCosts {
    pub acquisition: CostMeasurement,
    pub generation: CostMeasurement,
    pub labeling: CostMeasurement,
    pub filtering: CostMeasurement,
    pub training: CostMeasurement,
    pub evaluation: CostMeasurement,
}

impl ChainingSixDimCosts {
    fn items(&self) -> [(&'static str, &CostMeasurement); 6] {
        [
            ("acquisition", &self.acquisition),
            ("generation", &self.generation),
            ("labeling", &self.labeling),
            ("filtering", &self.filtering),
            ("training", &self.training),
            ("evaluation", &self.evaluation),
        ]
    }

    pub fn validate(&self, what: &str) -> Result<(), String> {
        let mut total: u64 = 0;
        for (name, m) in self.items() {
            m.validate(&format!("{what}.{name}"))?;
            if let Some(v) = m.amount {
                total = total
                    .checked_add(v)
                    .ok_or_else(|| format!("{what} total 6-dimension cost sum overflow"))?;
            }
        }
        Ok(())
    }

    pub fn all_complete(&self) -> bool {
        self.items()
            .into_iter()
            .all(|(_, m)| m.status != CostStatus::Unknown)
    }

    pub fn known_floor(&self) -> u64 {
        self.items()
            .into_iter()
            .filter_map(|(_, m)| m.amount)
            .try_fold(0u64, u64::checked_add)
            .expect("validated 6-dim cost sum")
    }

    pub fn exact_total(&self) -> Option<u64> {
        if self.all_complete() {
            Some(self.known_floor())
        } else {
            None
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainingArmSpec {
    pub arm_id: String,
    pub kind: ChainingArmKind,
    pub chaining_opt_in: bool,
    pub count_calibration_in_budget: bool,
    pub reported_calibration_probe_rollouts: Option<u64>,
    pub overchain_target_depth: Option<usize>,
    pub costs: ChainingSixDimCosts,
    pub run_outcomes: Vec<PairedRunOutcome>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RolloutChainingSpec {
    pub experiment_id: String,
    pub execution_mode: String,
    pub default_off_enforced: bool,
    pub live_rl_execution_enabled: bool,
    pub pins: RolloutChainingSourcePins,
    pub calibration: RolloutCalibrationConfig,
    pub budgets: RolloutChainingBudgets,
    pub tasks: Vec<AtomicTaskSpec>,
    pub held_out_cohorts: Vec<HeldOutCohortSpec>,
    pub arms: Vec<ChainingArmSpec>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskEligibilityRecord {
    pub task_id: String,
    pub split: TaskSplit,
    pub component_id: String,
    pub disposition: TaskDisposition,
    pub duplicate_of: Option<String>,
    pub solve_rate_bps: Option<u64>,
    pub difficulty_band: Option<DifficultyBand>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FormedChainRecord {
    pub composite_id: String,
    pub component_task_ids: Vec<String>,
    pub chain_depth: usize,
    pub composed_solve_rate_bps: u64,
    pub band: DifficultyBand,
    pub label_cost_units: u64,
    pub composite_content_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArmCohortSummary {
    pub cohort_id: String,
    pub role: CohortRole,
    pub runs_observed: usize,
    pub exact_same_eval_set: bool,
    pub planned: u64,
    pub passed: u64,
    pub failed: u64,
    pub timeouts: u64,
    pub unverified_unknown: u64,
    pub missing: u64,
    pub pass_rate_bps: u64,
    pub delta_vs_static_unfiltered_bps: Option<i64>,
    pub delta_vs_filtered_no_chain_bps: Option<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChainingArmReport {
    pub arm_id: String,
    pub kind: ChainingArmKind,
    pub chaining_opt_in: bool,
    pub chaining_active: bool,
    pub calibration_probing_active: bool,
    pub atomic_tasks_probed: usize,
    pub composite_tasks_probed: usize,
    pub chains_formed: usize,
    pub chains_in_target_band: usize,
    pub over_chained_too_hard_count: usize,
    pub trained_atomic_in_band_count: usize,
    pub trained_composite_in_band_count: usize,
    pub trained_out_of_band_count: usize,
    pub trained_total_count: usize,
    pub in_target_band_rate_bps: u64,
    pub actual_calibration_probe_rollouts: u64,
    pub actual_train_rollouts: u64,
    pub actual_total_rollouts: u64,
    pub in_band_train_rollouts: u64,
    pub wasted_out_of_band_train_rollouts: u64,
    pub effective_band_rollout_yield_bps: u64,
    pub actual_calibration_label_units: u64,
    pub actual_train_label_units: u64,
    pub actual_total_label_units: u64,
    pub all_costs_complete: bool,
    pub known_six_dim_cost_floor_units: u64,
    pub exact_six_dim_cost_units: Option<u64>,
    pub definite_budget_exceeded: bool,
    pub hidden_calibration_detected: bool,
    pub retention_preserved: bool,
    pub rollouts_per_transfer_pass_milli: Option<u64>,
    pub label_units_per_transfer_pass_milli: Option<u64>,
    pub formed_chains: Vec<FormedChainRecord>,
    pub cohort_summaries: Vec<ArmCohortSummary>,
    pub verdict: ArmVerdict,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolConservationSummary {
    pub total_tasks: usize,
    pub held_out: usize,
    pub cross_split_quarantined: usize,
    pub unknown_cost_excluded: usize,
    pub duplicate_excluded: usize,
    pub eligible_train: usize,
    pub too_easy_eligible: usize,
    pub in_target_band_eligible: usize,
    pub too_hard_eligible: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RolloutChainingReport {
    pub experiment_id: String,
    pub execution_mode: String,
    pub default_off_enforced: bool,
    pub live_rl_execution_enabled: bool,
    pub author_claims_non_gating: bool,
    pub split_isolation_verified: bool,
    pub static_unfiltered_arm_id: String,
    pub filtered_no_chain_arm_id: Option<String>,
    pub pool_conservation: PoolConservationSummary,
    pub task_eligibility: Vec<TaskEligibilityRecord>,
    pub default_off_runtime_check_passed: bool,
    pub arms: Vec<ChainingArmReport>,
}

pub fn compute_task_sha256(
    task_id: &str,
    domain: &str,
    family: &str,
    content_key: &str,
    input_schema: &str,
    output_schema: &str,
    payload_summary: &str,
) -> String {
    sha256_hex(
        format!(
            "data-lab.task.v1|{task_id}|{domain}|{family}|{content_key}|{input_schema}|{output_schema}|{payload_summary}"
        )
        .as_bytes(),
    )
}

pub fn compute_composite_sha256(component_hashes: &[&str]) -> String {
    sha256_hex(format!("data-lab.composite-chain.v1|{}", component_hashes.join("|")).as_bytes())
}

fn validate_pins(pins: &RolloutChainingSourcePins) -> Result<(), String> {
    if !bounded(&pins.ibragim_post_url)
        || !bounded(&pins.ibragim_photo_url)
        || !bounded(&pins.radixark_post_url)
        || !bounded_text(&pins.triage_note)
    {
        return Err("source pin fields must be bounded and nonempty".into());
    }
    if !pins.author_claims_non_gating {
        return Err("pins.author_claims_non_gating must be true".into());
    }
    if !pins.no_unverified_speedup_targets {
        return Err("pins.no_unverified_speedup_targets must be true".into());
    }
    Ok(())
}

fn validate_calibration_and_budgets(
    cal: &RolloutCalibrationConfig,
    budgets: &RolloutChainingBudgets,
) -> Result<(), String> {
    if cal.target_min_solve_rate_bps == 0
        || cal.target_max_solve_rate_bps >= 10_000
        || cal.target_min_solve_rate_bps >= cal.target_max_solve_rate_bps
    {
        return Err("target solve-rate band must satisfy 0 < min < max < 10000 bps".into());
    }
    if cal.min_chain_depth < 2
        || cal.max_chain_depth < cal.min_chain_depth
        || cal.max_chain_depth > MAX_CHAIN_DEPTH
    {
        return Err(format!(
            "chain depth bounds must satisfy 2 <= min <= max <= {MAX_CHAIN_DEPTH}"
        ));
    }
    if cal.handoff_penalty_bps > 5_000 {
        return Err("handoff_penalty_bps exceeds 5000".into());
    }
    if cal.probe_rollouts_per_atomic_task == 0
        || cal.probe_rollouts_per_atomic_task > MAX_PROBE_OUTCOMES as u64
        || cal.probe_rollouts_per_composite_task == 0
        || cal.probe_rollouts_per_composite_task > MAX_PROBE_OUTCOMES as u64
        || cal.train_rollouts_per_selected_task == 0
        || cal.train_rollouts_per_selected_task > 256
    {
        return Err("probe and train rollout counts per task are out of bounds".into());
    }
    if cal.probe_label_units_per_task > MAX_COST_UNITS
        || cal.probe_label_units_per_composite > MAX_COST_UNITS
    {
        return Err("probe label units exceed MAX_COST_UNITS".into());
    }
    if budgets.matched_total_rollout_budget == 0
        || budgets.matched_total_label_budget_units == 0
        || budgets.matched_total_six_dim_cost_budget_units == 0
    {
        return Err("matched budgets must all be positive".into());
    }
    if budgets.min_heldout_gain_bps > 10_000
        || budgets.max_retention_drop_bps > 10_000
        || budgets.min_target_band_rate_bps > 10_000
    {
        return Err("bps thresholds must be <= 10000".into());
    }
    Ok(())
}

pub fn validate_rollout_chaining_spec(spec: &RolloutChainingSpec) -> Result<(), String> {
    if !bounded(&spec.experiment_id)
        || !matches!(
            spec.execution_mode.as_str(),
            "default_off_contract_fixture" | "external_owner_receipt"
        )
    {
        return Err("invalid experiment_id or execution_mode".into());
    }
    if !spec.default_off_enforced {
        return Err(
            "default_off_enforced must be true; rollout-calibrated chaining cannot be silently enabled by default"
                .into(),
        );
    }
    if spec.live_rl_execution_enabled {
        return Err("live_rl_execution_enabled must be false in Data Lab".into());
    }
    validate_pins(&spec.pins)?;
    validate_calibration_and_budgets(&spec.calibration, &spec.budgets)?;

    if spec.tasks.is_empty() || spec.tasks.len() > MAX_TASKS {
        return Err(format!("tasks must contain 1..={MAX_TASKS} entries"));
    }
    let mut task_ids = BTreeSet::new();
    for task in &spec.tasks {
        if !bounded(&task.task_id)
            || !task_ids.insert(task.task_id.as_str())
            || !bounded(&task.domain)
            || !bounded(&task.family)
            || !bounded(&task.content_key)
            || !bounded(&task.input_schema)
            || !bounded(&task.output_schema)
            || !bounded_text(&task.payload_summary)
        {
            return Err(format!("invalid or duplicate task {:?}", task.task_id));
        }
        if !is_sha256_hex(&task.declared_content_sha256) {
            return Err(format!(
                "task {:?} declared_content_sha256 must be 64-char hex",
                task.task_id
            ));
        }
        let expected_sha = compute_task_sha256(
            &task.task_id,
            &task.domain,
            &task.family,
            &task.content_key,
            &task.input_schema,
            &task.output_schema,
            &task.payload_summary,
        );
        if task.declared_content_sha256 != expected_sha {
            return Err(format!(
                "task {:?} SHA-256 mismatch (declared {}, computed {})",
                task.task_id, task.declared_content_sha256, expected_sha
            ));
        }
        if task.probe_outcomes.is_empty()
            || task.probe_outcomes.len() > MAX_PROBE_OUTCOMES
            || (task.split == TaskSplit::Train
                && (task.probe_outcomes.len() as u64)
                    < spec.calibration.probe_rollouts_per_atomic_task)
        {
            return Err(format!(
                "task {:?} probe_outcomes length {} is invalid",
                task.task_id,
                task.probe_outcomes.len()
            ));
        }
        if task.label_cost_units.is_some_and(|c| c > MAX_COST_UNITS) {
            return Err(format!(
                "task {:?} label_cost_units exceeds MAX_COST_UNITS",
                task.task_id
            ));
        }
    }
    for task in &spec.tasks {
        if let Some(parent) = &task.parent_task_id {
            if !task_ids.contains(parent.as_str()) {
                return Err(format!(
                    "task {:?} parent_task_id {:?} does not exist in tasks",
                    task.task_id, parent
                ));
            }
        }
    }

    if spec.held_out_cohorts.len() < 2 || spec.held_out_cohorts.len() > MAX_COHORTS {
        return Err(format!(
            "held_out_cohorts must contain 2..={MAX_COHORTS} entries"
        ));
    }
    let mut cohort_map: BTreeMap<&str, &HeldOutCohortSpec> = BTreeMap::new();
    let mut has_transfer = false;
    let mut has_retention = false;
    for cohort in &spec.held_out_cohorts {
        if !bounded(&cohort.cohort_id)
            || cohort_map
                .insert(cohort.cohort_id.as_str(), cohort)
                .is_some()
            || !bounded(&cohort.domain)
            || !is_sha256_hex(&cohort.evaluated_set_sha256)
            || cohort.held_out_families.is_empty()
        {
            return Err(format!("invalid held_out_cohort {:?}", cohort.cohort_id));
        }
        for fam in &cohort.held_out_families {
            if !bounded(fam) {
                return Err(format!(
                    "held_out_cohort {:?} has invalid family name",
                    cohort.cohort_id
                ));
            }
        }
        match cohort.role {
            CohortRole::CompositeTransfer | CohortRole::HarderGeneralization => {
                has_transfer = true;
            }
            CohortRole::RetentionCheck => has_retention = true,
        }
    }
    if !has_transfer || !has_retention {
        return Err(
            "held_out_cohorts must include at least one transfer/generalization cohort and one retention_check cohort"
                .into(),
        );
    }

    if spec.arms.is_empty() || spec.arms.len() > MAX_ARMS {
        return Err(format!("arms must contain 1..={MAX_ARMS} entries"));
    }
    let mut arm_ids = BTreeSet::new();
    let mut static_baseline_count = 0usize;
    for arm in &spec.arms {
        if !bounded(&arm.arm_id) || !arm_ids.insert(arm.arm_id.as_str()) {
            return Err(format!("invalid or duplicate arm_id {:?}", arm.arm_id));
        }
        if arm.kind == ChainingArmKind::StaticUnfilteredPool {
            static_baseline_count += 1;
        }
        if let Some(depth) = arm.overchain_target_depth {
            if !(2..=MAX_CHAIN_DEPTH).contains(&depth) {
                return Err(format!(
                    "arm {:?} overchain_target_depth {depth} out of bounds (2..={MAX_CHAIN_DEPTH})",
                    arm.arm_id
                ));
            }
        }
        arm.costs.validate(&format!("arm.{}.costs", arm.arm_id))?;
        if arm.run_outcomes.is_empty()
            || arm.run_outcomes.len() > MAX_RUNS_PER_ARM * spec.held_out_cohorts.len()
        {
            return Err(format!("arm {:?} run_outcomes count invalid", arm.arm_id));
        }
        let mut run_keys = BTreeSet::new();
        let mut runs_per_cohort: BTreeMap<&str, usize> = BTreeMap::new();
        for run in &arm.run_outcomes {
            if !bounded(&run.run_id)
                || !matches!(run.ordering.as_str(), "forward" | "counterbalanced_reverse")
                || !cohort_map.contains_key(run.cohort_id.as_str())
                || !is_sha256_hex(&run.evaluated_set_sha256)
                || !run_keys.insert((run.run_id.as_str(), run.cohort_id.as_str()))
            {
                return Err(format!(
                    "arm {:?} has invalid or duplicate run outcome {:?}",
                    arm.arm_id, run.run_id
                ));
            }
            if run.planned == 0 {
                return Err(format!(
                    "arm {:?} run {:?} planned must be positive",
                    arm.arm_id, run.run_id
                ));
            }
            let sum = run
                .passed
                .checked_add(run.failed)
                .and_then(|s| s.checked_add(run.timeouts))
                .and_then(|s| s.checked_add(run.unverified_unknown))
                .and_then(|s| s.checked_add(run.missing));
            if sum != Some(run.planned) {
                return Err(format!(
                    "arm {:?} run {:?} outcome counts must sum to planned ({})",
                    arm.arm_id, run.run_id, run.planned
                ));
            }
            *runs_per_cohort.entry(run.cohort_id.as_str()).or_default() += 1;
        }
        for cohort in &spec.held_out_cohorts {
            let count = runs_per_cohort
                .get(cohort.cohort_id.as_str())
                .copied()
                .unwrap_or(0);
            if count < 2 {
                return Err(format!(
                    "arm {:?} cohort {:?} requires >= 2 paired runs (got {count})",
                    arm.arm_id, cohort.cohort_id
                ));
            }
        }
    }
    if static_baseline_count != 1 {
        return Err(format!(
            "spec must contain exactly 1 static_unfiltered_pool baseline arm (found {static_baseline_count})"
        ));
    }
    Ok(())
}

fn find_root(parents: &[usize], mut idx: usize) -> usize {
    while parents[idx] != idx {
        idx = parents[idx];
    }
    idx
}

struct EligibilityResult {
    records: Vec<TaskEligibilityRecord>,
    eligible: Vec<(usize, u64, DifficultyBand)>,
    summary: PoolConservationSummary,
    split_isolation_verified: bool,
}

fn build_eligibility(spec: &RolloutChainingSpec) -> EligibilityResult {
    let n = spec.tasks.len();
    let mut parents: Vec<usize> = (0..n).collect();
    for i in 0..n {
        for j in 0..i {
            let a = &spec.tasks[i];
            let b = &spec.tasks[j];
            let linked = a.family == b.family
                || a.content_key == b.content_key
                || a.parent_task_id.as_deref() == Some(b.task_id.as_str())
                || b.parent_task_id.as_deref() == Some(a.task_id.as_str())
                || (a.parent_task_id.is_some() && a.parent_task_id == b.parent_task_id);
            if linked {
                let ra = find_root(&parents, i);
                let rb = find_root(&parents, j);
                parents[ra.max(rb)] = ra.min(rb);
            }
        }
    }
    let comps: Vec<usize> = (0..n).map(|i| find_root(&parents, i)).collect();
    let held_out_comps: BTreeSet<usize> = spec
        .tasks
        .iter()
        .enumerate()
        .filter(|(_, t)| t.split.is_held_out())
        .map(|(i, _)| comps[i])
        .collect();
    let cohort_protected_families: BTreeSet<&str> = spec
        .held_out_cohorts
        .iter()
        .flat_map(|c| c.held_out_families.iter().map(String::as_str))
        .collect();

    let mut first_by_content: BTreeMap<&str, usize> = BTreeMap::new();
    let mut eligibility = Vec::with_capacity(n);
    let mut eligible = Vec::new();
    let mut summary = PoolConservationSummary {
        total_tasks: n,
        held_out: 0,
        cross_split_quarantined: 0,
        unknown_cost_excluded: 0,
        duplicate_excluded: 0,
        eligible_train: 0,
        too_easy_eligible: 0,
        in_target_band_eligible: 0,
        too_hard_eligible: 0,
    };

    let k = spec.calibration.probe_rollouts_per_atomic_task as usize;
    for (idx, task) in spec.tasks.iter().enumerate() {
        let mut duplicate_of = None;
        let mut solve_rate_bps = None;
        let mut band = None;
        let disposition = if task.split.is_held_out() {
            summary.held_out += 1;
            TaskDisposition::HeldOut
        } else if held_out_comps.contains(&comps[idx])
            || cohort_protected_families.contains(task.family.as_str())
        {
            summary.cross_split_quarantined += 1;
            TaskDisposition::CrossSplitQuarantined
        } else if task.label_cost_units.is_none() {
            summary.unknown_cost_excluded += 1;
            TaskDisposition::UnknownCostExcluded
        } else if let Some(&canon) = first_by_content.get(task.content_key.as_str()) {
            summary.duplicate_excluded += 1;
            duplicate_of = Some(spec.tasks[canon].task_id.clone());
            TaskDisposition::DuplicateExcluded
        } else {
            first_by_content.insert(task.content_key.as_str(), idx);
            let passed = task.probe_outcomes.iter().take(k).filter(|&&ok| ok).count() as u64;
            let rate = (passed * 10_000) / (k as u64);
            let b = classify_band(rate, &spec.calibration);
            solve_rate_bps = Some(rate);
            band = Some(b);
            match b {
                DifficultyBand::TooEasy => summary.too_easy_eligible += 1,
                DifficultyBand::InTargetBand => summary.in_target_band_eligible += 1,
                DifficultyBand::TooHard => summary.too_hard_eligible += 1,
            }
            summary.eligible_train += 1;
            eligible.push((idx, rate, b));
            TaskDisposition::Eligible
        };
        eligibility.push(TaskEligibilityRecord {
            task_id: task.task_id.clone(),
            split: task.split,
            component_id: spec.tasks[comps[idx]].task_id.clone(),
            disposition,
            duplicate_of,
            solve_rate_bps,
            difficulty_band: band,
        });
    }

    // Conservation check: every single input task accounted for once, and no eligible task
    // shares a family or content key with held-out cohorts.
    let split_isolation_verified = summary.total_tasks
        == summary.held_out
            + summary.cross_split_quarantined
            + summary.unknown_cost_excluded
            + summary.duplicate_excluded
            + summary.eligible_train;

    EligibilityResult {
        records: eligibility,
        eligible,
        summary,
        split_isolation_verified,
    }
}

fn classify_band(solve_rate_bps: u64, cal: &RolloutCalibrationConfig) -> DifficultyBand {
    if solve_rate_bps > cal.target_max_solve_rate_bps {
        DifficultyBand::TooEasy
    } else if solve_rate_bps < cal.target_min_solve_rate_bps {
        DifficultyBand::TooHard
    } else {
        DifficultyBand::InTargetBand
    }
}

fn compose_solve_rate_bps(rates: &[u64], handoff_penalty_bps: u64) -> u64 {
    let mut acc = rates[0];
    for &r in &rates[1..] {
        acc = ((acc * r) / 10_000).saturating_sub(handoff_penalty_bps);
    }
    acc
}

struct ChainSearchCtx<'a> {
    candidates: &'a [(usize, u64)],
    tasks: &'a [AtomicTaskSpec],
    used: &'a [bool],
    min_len: usize,
    max_len: usize,
    require_target_band: bool,
    cal: &'a RolloutCalibrationConfig,
}

/// Deterministic DFS to find the shortest schema-compatible chain of unused
/// tasks starting at `cur_pos` whose length lies in `min_len..=max_len` and
/// optionally lands in the target solve-rate band.
fn find_chain_dfs(ctx: &ChainSearchCtx<'_>, path: &mut Vec<usize>) -> Option<Vec<usize>> {
    if path.len() >= ctx.min_len {
        let rates: Vec<u64> = path.iter().map(|&p| ctx.candidates[p].1).collect();
        let comp_rate = compose_solve_rate_bps(&rates, ctx.cal.handoff_penalty_bps);
        if !ctx.require_target_band
            || classify_band(comp_rate, ctx.cal) == DifficultyBand::InTargetBand
        {
            return Some(path.clone());
        }
    }
    if path.len() >= ctx.max_len {
        return None;
    }
    let last_task = &ctx.tasks[ctx.candidates[*path.last().expect("nonempty path")].0];
    for next_pos in 0..ctx.candidates.len() {
        if ctx.used[next_pos] || path.contains(&next_pos) {
            continue;
        }
        let next_task = &ctx.tasks[ctx.candidates[next_pos].0];
        if !next_task.chainable || last_task.output_schema != next_task.input_schema {
            continue;
        }
        let distinct_family = path
            .iter()
            .all(|&p| ctx.tasks[ctx.candidates[p].0].family != next_task.family);
        if !distinct_family {
            continue;
        }
        path.push(next_pos);
        if let Some(found) = find_chain_dfs(ctx, path) {
            return Some(found);
        }
        path.pop();
    }
    None
}

fn form_chains(
    candidates: &[(usize, u64)],
    tasks: &[AtomicTaskSpec],
    min_len: usize,
    max_len: usize,
    require_target_band: bool,
    cal: &RolloutCalibrationConfig,
) -> Vec<FormedChainRecord> {
    let mut used = vec![false; candidates.len()];
    let mut chains = Vec::new();
    for start in 0..candidates.len() {
        if used[start] || !tasks[candidates[start].0].chainable {
            continue;
        }
        let mut path = vec![start];
        let found = {
            let ctx = ChainSearchCtx {
                candidates,
                tasks,
                used: &used,
                min_len,
                max_len,
                require_target_band,
                cal,
            };
            find_chain_dfs(&ctx, &mut path)
        };
        if let Some(found) = found {
            for &pos in &found {
                used[pos] = true;
            }
            let mut component_ids = Vec::with_capacity(found.len());
            let mut component_hashes = Vec::with_capacity(found.len());
            let mut rates = Vec::with_capacity(found.len());
            let mut label_cost_sum = 0u64;
            for &pos in &found {
                let (task_idx, rate) = candidates[pos];
                let task = &tasks[task_idx];
                component_ids.push(task.task_id.clone());
                component_hashes.push(task.declared_content_sha256.as_str());
                rates.push(rate);
                label_cost_sum += task.label_cost_units.expect("eligible task has known cost");
            }
            let composed_solve_rate_bps = compose_solve_rate_bps(&rates, cal.handoff_penalty_bps);
            let band = classify_band(composed_solve_rate_bps, cal);
            let composite_content_sha256 = compute_composite_sha256(&component_hashes);
            let composite_id = format!("chain-{:02}-{}", chains.len() + 1, component_ids.join("+"));
            chains.push(FormedChainRecord {
                composite_id,
                component_task_ids: component_ids,
                chain_depth: found.len(),
                composed_solve_rate_bps,
                band,
                label_cost_units: label_cost_sum,
                composite_content_sha256,
            });
        }
    }
    chains
}

struct ArmPoolExecution {
    chaining_active: bool,
    calibration_probing_active: bool,
    atomic_tasks_probed: usize,
    composite_tasks_probed: usize,
    formed_chains: Vec<FormedChainRecord>,
    trained_atomic_in_band_count: usize,
    trained_composite_in_band_count: usize,
    trained_out_of_band_count: usize,
    actual_calibration_probe_rollouts: u64,
    actual_train_rollouts: u64,
    in_band_train_rollouts: u64,
    wasted_out_of_band_train_rollouts: u64,
    actual_calibration_label_units: u64,
    actual_train_label_units: u64,
}

fn execute_arm_pool(
    arm: &ChainingArmSpec,
    spec: &RolloutChainingSpec,
    eligible: &[(usize, u64, DifficultyBand)],
) -> ArmPoolExecution {
    let cal = &spec.calibration;
    let budgets = &spec.budgets;
    let train_step_rollouts = cal.train_rollouts_per_selected_task;

    let (calibration_probing_active, chaining_active) = match arm.kind {
        ChainingArmKind::StaticUnfilteredPool => (false, false),
        ChainingArmKind::StaticDifficultyFilteredNoChain => (true, false),
        ChainingArmKind::UncalibratedRandomChaining => (false, arm.chaining_opt_in),
        ChainingArmKind::RolloutCalibratedChaining => (arm.chaining_opt_in, arm.chaining_opt_in),
        ChainingArmKind::HiddenCalibrationBudgetControl => {
            (arm.chaining_opt_in, arm.chaining_opt_in)
        }
    };

    let atomic_tasks_probed = if calibration_probing_active {
        eligible.len()
    } else {
        0
    };
    let atomic_probe_rollouts = (atomic_tasks_probed as u64) * cal.probe_rollouts_per_atomic_task;
    let atomic_probe_label_units = (atomic_tasks_probed as u64) * cal.probe_label_units_per_task;

    let mut formed_chains = Vec::new();
    let mut composite_tasks_probed = 0usize;

    // Candidate items to select for training: (is_composite, band, label_cost)
    let mut candidate_train_items: Vec<(bool, DifficultyBand, u64)> = Vec::new();

    match arm.kind {
        ChainingArmKind::StaticUnfilteredPool => {
            for &(idx, _rate, band) in eligible {
                candidate_train_items.push((
                    false,
                    band,
                    spec.tasks[idx]
                        .label_cost_units
                        .expect("eligible known cost"),
                ));
            }
        }
        ChainingArmKind::StaticDifficultyFilteredNoChain => {
            for &(idx, _rate, band) in eligible {
                if band == DifficultyBand::InTargetBand {
                    candidate_train_items.push((
                        false,
                        band,
                        spec.tasks[idx]
                            .label_cost_units
                            .expect("eligible known cost"),
                    ));
                }
            }
        }
        ChainingArmKind::UncalibratedRandomChaining => {
            if chaining_active {
                let target_depth = arm.overchain_target_depth.unwrap_or(cal.max_chain_depth);
                let all_candidates: Vec<(usize, u64)> =
                    eligible.iter().map(|&(idx, rate, _)| (idx, rate)).collect();
                formed_chains = form_chains(
                    &all_candidates,
                    &spec.tasks,
                    target_depth,
                    target_depth,
                    false,
                    cal,
                );
                for chain in &formed_chains {
                    candidate_train_items.push((true, chain.band, chain.label_cost_units));
                }
            } else {
                for &(idx, _rate, band) in eligible {
                    candidate_train_items.push((
                        false,
                        band,
                        spec.tasks[idx]
                            .label_cost_units
                            .expect("eligible known cost"),
                    ));
                }
            }
        }
        ChainingArmKind::RolloutCalibratedChaining
        | ChainingArmKind::HiddenCalibrationBudgetControl => {
            if chaining_active {
                for &(idx, _rate, band) in eligible {
                    if band == DifficultyBand::InTargetBand {
                        candidate_train_items.push((
                            false,
                            band,
                            spec.tasks[idx]
                                .label_cost_units
                                .expect("eligible known cost"),
                        ));
                    }
                }
                let easy_candidates: Vec<(usize, u64)> = eligible
                    .iter()
                    .filter(|&&(_, _, band)| band == DifficultyBand::TooEasy)
                    .map(|&(idx, rate, _)| (idx, rate))
                    .collect();
                formed_chains = form_chains(
                    &easy_candidates,
                    &spec.tasks,
                    cal.min_chain_depth,
                    cal.max_chain_depth,
                    true,
                    cal,
                );
                composite_tasks_probed = formed_chains.len();
                for chain in &formed_chains {
                    candidate_train_items.push((true, chain.band, chain.label_cost_units));
                }
            } else {
                // Default-off fallback behaves like unfiltered static pool with 0 probes/chains.
                for &(idx, _rate, band) in eligible {
                    candidate_train_items.push((
                        false,
                        band,
                        spec.tasks[idx]
                            .label_cost_units
                            .expect("eligible known cost"),
                    ));
                }
            }
        }
    }

    let composite_probe_rollouts =
        (composite_tasks_probed as u64) * cal.probe_rollouts_per_composite_task;
    let composite_probe_label_units =
        (composite_tasks_probed as u64) * cal.probe_label_units_per_composite;
    let actual_calibration_probe_rollouts = atomic_probe_rollouts + composite_probe_rollouts;
    let actual_calibration_label_units = atomic_probe_label_units + composite_probe_label_units;

    // Available training budget after charging calibration probes (unless arm attempts to cheat
    // by pretending calibration probes cost 0 rollouts!).
    let counted_probe_rollouts = if arm.count_calibration_in_budget {
        arm.reported_calibration_probe_rollouts
            .unwrap_or(actual_calibration_probe_rollouts)
    } else {
        0
    };
    let counted_probe_labels = if arm.count_calibration_in_budget {
        actual_calibration_label_units
    } else {
        0
    };

    let mut rem_rollouts = budgets
        .matched_total_rollout_budget
        .saturating_sub(counted_probe_rollouts);
    let mut rem_labels = budgets
        .matched_total_label_budget_units
        .saturating_sub(counted_probe_labels);

    let mut trained_atomic_in_band_count = 0usize;
    let mut trained_composite_in_band_count = 0usize;
    let mut trained_out_of_band_count = 0usize;
    let mut actual_train_rollouts = 0u64;
    let mut in_band_train_rollouts = 0u64;
    let mut wasted_out_of_band_train_rollouts = 0u64;
    let mut actual_train_label_units = 0u64;

    for (is_composite, band, label_cost) in candidate_train_items {
        if train_step_rollouts <= rem_rollouts && label_cost <= rem_labels {
            rem_rollouts -= train_step_rollouts;
            rem_labels -= label_cost;
            actual_train_rollouts += train_step_rollouts;
            actual_train_label_units += label_cost;
            if band == DifficultyBand::InTargetBand {
                in_band_train_rollouts += train_step_rollouts;
                if is_composite {
                    trained_composite_in_band_count += 1;
                } else {
                    trained_atomic_in_band_count += 1;
                }
            } else {
                wasted_out_of_band_train_rollouts += train_step_rollouts;
                trained_out_of_band_count += 1;
            }
        }
    }

    ArmPoolExecution {
        chaining_active,
        calibration_probing_active,
        atomic_tasks_probed,
        composite_tasks_probed,
        formed_chains,
        trained_atomic_in_band_count,
        trained_composite_in_band_count,
        trained_out_of_band_count,
        actual_calibration_probe_rollouts,
        actual_train_rollouts,
        in_band_train_rollouts,
        wasted_out_of_band_train_rollouts,
        actual_calibration_label_units,
        actual_train_label_units,
    }
}

struct CohortAgg {
    runs_observed: usize,
    eval_set_sha256s: BTreeSet<String>,
    planned: u64,
    passed: u64,
    failed: u64,
    timeouts: u64,
    unverified_unknown: u64,
    missing: u64,
}

fn aggregate_cohorts(
    arm: &ChainingArmSpec,
    held_out_cohorts: &[HeldOutCohortSpec],
) -> BTreeMap<String, CohortAgg> {
    let mut map = BTreeMap::new();
    for c in held_out_cohorts {
        map.insert(
            c.cohort_id.clone(),
            CohortAgg {
                runs_observed: 0,
                eval_set_sha256s: BTreeSet::new(),
                planned: 0,
                passed: 0,
                failed: 0,
                timeouts: 0,
                unverified_unknown: 0,
                missing: 0,
            },
        );
    }
    for run in &arm.run_outcomes {
        if let Some(agg) = map.get_mut(&run.cohort_id) {
            agg.runs_observed += 1;
            agg.eval_set_sha256s
                .insert(run.evaluated_set_sha256.clone());
            agg.planned += run.planned;
            agg.passed += run.passed;
            agg.failed += run.failed;
            agg.timeouts += run.timeouts;
            agg.unverified_unknown += run.unverified_unknown;
            agg.missing += run.missing;
        }
    }
    map
}

fn agg_pass_rate_bps(agg: &CohortAgg) -> u64 {
    if agg.planned == 0 {
        0
    } else {
        (agg.passed * 10_000) / agg.planned
    }
}

pub fn evaluate_rollout_chaining(
    spec: &RolloutChainingSpec,
) -> Result<RolloutChainingReport, String> {
    validate_rollout_chaining_spec(spec)?;
    let EligibilityResult {
        records: task_eligibility,
        eligible,
        summary: pool_conservation,
        split_isolation_verified,
    } = build_eligibility(spec);

    // Executable runtime check: verify RolloutCalibratedChaining with chaining_opt_in = false
    // performs zero probes and zero chaining (default-off enforcement).
    let probe_default_off = ChainingArmSpec {
        arm_id: "default-off-probe".into(),
        kind: ChainingArmKind::RolloutCalibratedChaining,
        chaining_opt_in: false,
        count_calibration_in_budget: true,
        reported_calibration_probe_rollouts: None,
        overchain_target_depth: None,
        costs: spec.arms[0].costs.clone(),
        run_outcomes: Vec::new(),
    };
    let default_off_exec = execute_arm_pool(&probe_default_off, spec, &eligible);
    let default_off_runtime_check_passed = !default_off_exec.chaining_active
        && !default_off_exec.calibration_probing_active
        && default_off_exec.formed_chains.is_empty()
        && default_off_exec.actual_calibration_probe_rollouts == 0;

    let static_unfiltered_arm = spec
        .arms
        .iter()
        .find(|a| a.kind == ChainingArmKind::StaticUnfilteredPool)
        .expect("validated static_unfiltered_pool arm");
    let filtered_no_chain_arm = spec
        .arms
        .iter()
        .find(|a| a.kind == ChainingArmKind::StaticDifficultyFilteredNoChain);

    let baseline_aggs = aggregate_cohorts(static_unfiltered_arm, &spec.held_out_cohorts);
    let filtered_aggs = filtered_no_chain_arm.map(|a| aggregate_cohorts(a, &spec.held_out_cohorts));

    let mut arm_reports = Vec::with_capacity(spec.arms.len());
    for arm in &spec.arms {
        let exec = execute_arm_pool(arm, spec, &eligible);
        let actual_total_rollouts =
            exec.actual_calibration_probe_rollouts + exec.actual_train_rollouts;
        let actual_total_label_units =
            exec.actual_calibration_label_units + exec.actual_train_label_units;

        let trained_total_count = exec.trained_atomic_in_band_count
            + exec.trained_composite_in_band_count
            + exec.trained_out_of_band_count;
        let trained_in_band =
            exec.trained_atomic_in_band_count + exec.trained_composite_in_band_count;
        let in_target_band_rate_bps = if trained_total_count == 0 {
            0
        } else {
            ((trained_in_band as u64) * 10_000) / (trained_total_count as u64)
        };
        let effective_band_rollout_yield_bps = if actual_total_rollouts == 0 {
            0
        } else {
            (exec.in_band_train_rollouts * 10_000) / actual_total_rollouts
        };

        let chains_in_target_band = exec
            .formed_chains
            .iter()
            .filter(|c| c.band == DifficultyBand::InTargetBand)
            .count();
        let over_chained_too_hard_count = exec
            .formed_chains
            .iter()
            .filter(|c| c.band == DifficultyBand::TooHard)
            .count();

        let hidden_calibration_detected = !arm.count_calibration_in_budget
            || arm
                .reported_calibration_probe_rollouts
                .is_some_and(|r| r < exec.actual_calibration_probe_rollouts);

        let all_costs_complete = arm.costs.all_complete();
        let known_six_dim_cost_floor_units = arm.costs.known_floor();
        let exact_six_dim_cost_units = arm.costs.exact_total();
        let definite_budget_exceeded = actual_total_rollouts
            > spec.budgets.matched_total_rollout_budget
            || actual_total_label_units > spec.budgets.matched_total_label_budget_units
            || known_six_dim_cost_floor_units
                > spec.budgets.matched_total_six_dim_cost_budget_units;

        let aggs = aggregate_cohorts(arm, &spec.held_out_cohorts);
        let mut cohort_summaries = Vec::with_capacity(spec.held_out_cohorts.len());
        let mut retention_preserved = true;
        let mut all_eval_sets_exact = true;
        let mut all_outcomes_verified = true;
        let mut transfer_passes_total = 0u64;
        let mut transfer_cohort_deltas = Vec::new();

        for cohort in &spec.held_out_cohorts {
            let agg = &aggs[&cohort.cohort_id];
            let base_agg = &baseline_aggs[&cohort.cohort_id];
            let arm_rate = agg_pass_rate_bps(agg);
            let base_rate = agg_pass_rate_bps(base_agg);

            let arm_matches_cohort_pin = agg.eval_set_sha256s.len() == 1
                && agg.eval_set_sha256s.contains(&cohort.evaluated_set_sha256);
            let base_matches_cohort_pin = base_agg.eval_set_sha256s.len() == 1
                && base_agg
                    .eval_set_sha256s
                    .contains(&cohort.evaluated_set_sha256);
            let exact_same_eval_set = arm_matches_cohort_pin && base_matches_cohort_pin;
            if !exact_same_eval_set {
                all_eval_sets_exact = false;
            }
            if agg.unverified_unknown > 0 || agg.missing > 0 {
                all_outcomes_verified = false;
            }

            let delta_vs_static_unfiltered_bps = if exact_same_eval_set {
                Some(arm_rate as i64 - base_rate as i64)
            } else {
                None
            };
            let delta_vs_filtered_no_chain_bps = filtered_aggs.as_ref().and_then(|fmap| {
                let fagg = &fmap[&cohort.cohort_id];
                let f_pin_ok = fagg.eval_set_sha256s.len() == 1
                    && fagg.eval_set_sha256s.contains(&cohort.evaluated_set_sha256);
                if arm_matches_cohort_pin && f_pin_ok {
                    Some(arm_rate as i64 - agg_pass_rate_bps(fagg) as i64)
                } else {
                    None
                }
            });

            match cohort.role {
                CohortRole::RetentionCheck => {
                    if let Some(delta) = delta_vs_static_unfiltered_bps {
                        if delta < -(spec.budgets.max_retention_drop_bps as i64) {
                            retention_preserved = false;
                        }
                    } else {
                        retention_preserved = false;
                    }
                }
                CohortRole::CompositeTransfer | CohortRole::HarderGeneralization => {
                    transfer_passes_total += agg.passed;
                    transfer_cohort_deltas.push(delta_vs_static_unfiltered_bps);
                }
            }

            cohort_summaries.push(ArmCohortSummary {
                cohort_id: cohort.cohort_id.clone(),
                role: cohort.role,
                runs_observed: agg.runs_observed,
                exact_same_eval_set,
                planned: agg.planned,
                passed: agg.passed,
                failed: agg.failed,
                timeouts: agg.timeouts,
                unverified_unknown: agg.unverified_unknown,
                missing: agg.missing,
                pass_rate_bps: arm_rate,
                delta_vs_static_unfiltered_bps,
                delta_vs_filtered_no_chain_bps,
            });
        }

        let rollouts_per_transfer_pass_milli = if transfer_passes_total == 0 {
            None
        } else {
            Some((actual_total_rollouts * 1_000) / transfer_passes_total)
        };
        let label_units_per_transfer_pass_milli = if transfer_passes_total == 0 {
            None
        } else {
            Some((actual_total_label_units * 1_000) / transfer_passes_total)
        };

        // Strict verdict precedence:
        // 1. Hidden calibration-budget cheating check
        // 2. Definite budget overflow (BEFORE incomplete cost!)
        // 3. Incomplete 6-dim costs (unknown != 0)
        // 4. Default-off inactive
        // 5. Over-chaining collapse
        // 6. Baseline / Gain / Regression / Inconclusive
        let verdict = if hidden_calibration_detected {
            ArmVerdict::DisqualifiedHiddenCalibrationBudget
        } else if definite_budget_exceeded {
            ArmVerdict::InconclusiveBudgetExceeded
        } else if !all_costs_complete {
            ArmVerdict::InconclusiveIncompleteCost
        } else if arm.kind == ChainingArmKind::RolloutCalibratedChaining && !arm.chaining_opt_in {
            ArmVerdict::DefaultOffInactive
        } else if exec.chaining_active
            && (over_chained_too_hard_count > 0
                || in_target_band_rate_bps < spec.budgets.min_target_band_rate_bps)
        {
            ArmVerdict::CollapsedOverChained
        } else if arm.kind == ChainingArmKind::StaticUnfilteredPool {
            ArmVerdict::Baseline
        } else if !split_isolation_verified || !all_eval_sets_exact || !all_outcomes_verified {
            ArmVerdict::Inconclusive
        } else {
            let all_gain = transfer_cohort_deltas
                .iter()
                .all(|d| d.is_some_and(|v| v >= spec.budgets.min_heldout_gain_bps as i64));
            let any_regression = !retention_preserved
                || transfer_cohort_deltas
                    .iter()
                    .any(|d| d.is_some_and(|v| v < 0));
            if all_gain && retention_preserved {
                ArmVerdict::Gain
            } else if any_regression {
                ArmVerdict::Regression
            } else {
                ArmVerdict::Inconclusive
            }
        };

        arm_reports.push(ChainingArmReport {
            arm_id: arm.arm_id.clone(),
            kind: arm.kind,
            chaining_opt_in: arm.chaining_opt_in,
            chaining_active: exec.chaining_active,
            calibration_probing_active: exec.calibration_probing_active,
            atomic_tasks_probed: exec.atomic_tasks_probed,
            composite_tasks_probed: exec.composite_tasks_probed,
            chains_formed: exec.formed_chains.len(),
            chains_in_target_band,
            over_chained_too_hard_count,
            trained_atomic_in_band_count: exec.trained_atomic_in_band_count,
            trained_composite_in_band_count: exec.trained_composite_in_band_count,
            trained_out_of_band_count: exec.trained_out_of_band_count,
            trained_total_count,
            in_target_band_rate_bps,
            actual_calibration_probe_rollouts: exec.actual_calibration_probe_rollouts,
            actual_train_rollouts: exec.actual_train_rollouts,
            actual_total_rollouts,
            in_band_train_rollouts: exec.in_band_train_rollouts,
            wasted_out_of_band_train_rollouts: exec.wasted_out_of_band_train_rollouts,
            effective_band_rollout_yield_bps,
            actual_calibration_label_units: exec.actual_calibration_label_units,
            actual_train_label_units: exec.actual_train_label_units,
            actual_total_label_units,
            all_costs_complete,
            known_six_dim_cost_floor_units,
            exact_six_dim_cost_units,
            definite_budget_exceeded,
            hidden_calibration_detected,
            retention_preserved,
            rollouts_per_transfer_pass_milli,
            label_units_per_transfer_pass_milli,
            formed_chains: exec.formed_chains,
            cohort_summaries,
            verdict,
        });
    }

    Ok(RolloutChainingReport {
        experiment_id: spec.experiment_id.clone(),
        execution_mode: spec.execution_mode.clone(),
        default_off_enforced: spec.default_off_enforced,
        live_rl_execution_enabled: spec.live_rl_execution_enabled,
        author_claims_non_gating: spec.pins.author_claims_non_gating,
        split_isolation_verified,
        static_unfiltered_arm_id: static_unfiltered_arm.arm_id.clone(),
        filtered_no_chain_arm_id: filtered_no_chain_arm.map(|a| a.arm_id.clone()),
        pool_conservation,
        task_eligibility,
        default_off_runtime_check_passed,
        arms: arm_reports,
    })
}

fn parse_bool_array(arr: &[JsonValue], what: &str) -> Result<Vec<bool>, String> {
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        match item {
            JsonValue::Bool(b) => out.push(*b),
            _ => return Err(format!("{what}[{idx}] must be a boolean")),
        }
    }
    Ok(out)
}

fn parse_str_array(arr: &[JsonValue], what: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        match item {
            JsonValue::String(s) => out.push(s.clone()),
            _ => return Err(format!("{what}[{idx}] must be a string")),
        }
    }
    Ok(out)
}

fn parse_cost_measurement(obj: &JsonObject, what: &str) -> Result<CostMeasurement, String> {
    reject_unknown_keys(obj, &["amount", "status", "unit", "attribution"], what)?;
    Ok(CostMeasurement {
        amount: opt_u64(obj, "amount", what)?,
        status: CostStatus::parse(&req_str(obj, "status", what)?)?,
        unit: req_str(obj, "unit", what)?,
        attribution: req_str(obj, "attribution", what)?,
    })
}

fn parse_six_dim_costs(obj: &JsonObject, what: &str) -> Result<ChainingSixDimCosts, String> {
    reject_unknown_keys(
        obj,
        &[
            "acquisition",
            "generation",
            "labeling",
            "filtering",
            "training",
            "evaluation",
        ],
        what,
    )?;
    Ok(ChainingSixDimCosts {
        acquisition: parse_cost_measurement(
            req_object(obj, "acquisition", what)?,
            &format!("{what}.acquisition"),
        )?,
        generation: parse_cost_measurement(
            req_object(obj, "generation", what)?,
            &format!("{what}.generation"),
        )?,
        labeling: parse_cost_measurement(
            req_object(obj, "labeling", what)?,
            &format!("{what}.labeling"),
        )?,
        filtering: parse_cost_measurement(
            req_object(obj, "filtering", what)?,
            &format!("{what}.filtering"),
        )?,
        training: parse_cost_measurement(
            req_object(obj, "training", what)?,
            &format!("{what}.training"),
        )?,
        evaluation: parse_cost_measurement(
            req_object(obj, "evaluation", what)?,
            &format!("{what}.evaluation"),
        )?,
    })
}

pub fn parse_rollout_chaining_json(raw: &str) -> Result<RolloutChainingSpec, String> {
    let root_val = parse_json(raw)?;
    let root = as_object(&root_val, "rollout_chaining")?;
    reject_unknown_keys(
        root,
        &[
            "schema",
            "experiment_id",
            "execution_mode",
            "default_off_enforced",
            "live_rl_execution_enabled",
            "pins",
            "calibration",
            "budgets",
            "tasks",
            "held_out_cohorts",
            "arms",
        ],
        "rollout_chaining",
    )?;
    let schema = req_str(root, "schema", "rollout_chaining")?;
    if schema != ROLLOUT_CHAINING_INPUT_SCHEMA {
        return Err(format!(
            "unsupported schema {schema:?}; expected {ROLLOUT_CHAINING_INPUT_SCHEMA:?}"
        ));
    }

    let pins_obj = req_object(root, "pins", "rollout_chaining")?;
    reject_unknown_keys(
        pins_obj,
        &[
            "ibragim_post_url",
            "ibragim_photo_url",
            "radixark_post_url",
            "triage_note",
            "author_claims_non_gating",
            "no_unverified_speedup_targets",
        ],
        "pins",
    )?;
    let pins = RolloutChainingSourcePins {
        ibragim_post_url: req_str(pins_obj, "ibragim_post_url", "pins")?,
        ibragim_photo_url: req_str(pins_obj, "ibragim_photo_url", "pins")?,
        radixark_post_url: req_str(pins_obj, "radixark_post_url", "pins")?,
        triage_note: req_str(pins_obj, "triage_note", "pins")?,
        author_claims_non_gating: req_bool(pins_obj, "author_claims_non_gating", "pins")?,
        no_unverified_speedup_targets: req_bool(pins_obj, "no_unverified_speedup_targets", "pins")?,
    };

    let cal_obj = req_object(root, "calibration", "rollout_chaining")?;
    reject_unknown_keys(
        cal_obj,
        &[
            "target_min_solve_rate_bps",
            "target_max_solve_rate_bps",
            "min_chain_depth",
            "max_chain_depth",
            "handoff_penalty_bps",
            "probe_rollouts_per_atomic_task",
            "probe_rollouts_per_composite_task",
            "probe_label_units_per_task",
            "probe_label_units_per_composite",
            "train_rollouts_per_selected_task",
        ],
        "calibration",
    )?;
    let calibration = RolloutCalibrationConfig {
        target_min_solve_rate_bps: req_u64(cal_obj, "target_min_solve_rate_bps", "calibration")?,
        target_max_solve_rate_bps: req_u64(cal_obj, "target_max_solve_rate_bps", "calibration")?,
        min_chain_depth: req_u64(cal_obj, "min_chain_depth", "calibration")? as usize,
        max_chain_depth: req_u64(cal_obj, "max_chain_depth", "calibration")? as usize,
        handoff_penalty_bps: req_u64(cal_obj, "handoff_penalty_bps", "calibration")?,
        probe_rollouts_per_atomic_task: req_u64(
            cal_obj,
            "probe_rollouts_per_atomic_task",
            "calibration",
        )?,
        probe_rollouts_per_composite_task: req_u64(
            cal_obj,
            "probe_rollouts_per_composite_task",
            "calibration",
        )?,
        probe_label_units_per_task: req_u64(cal_obj, "probe_label_units_per_task", "calibration")?,
        probe_label_units_per_composite: req_u64(
            cal_obj,
            "probe_label_units_per_composite",
            "calibration",
        )?,
        train_rollouts_per_selected_task: req_u64(
            cal_obj,
            "train_rollouts_per_selected_task",
            "calibration",
        )?,
    };

    let budgets_obj = req_object(root, "budgets", "rollout_chaining")?;
    reject_unknown_keys(
        budgets_obj,
        &[
            "matched_total_rollout_budget",
            "matched_total_label_budget_units",
            "matched_total_six_dim_cost_budget_units",
            "min_heldout_gain_bps",
            "max_retention_drop_bps",
            "min_target_band_rate_bps",
        ],
        "budgets",
    )?;
    let budgets = RolloutChainingBudgets {
        matched_total_rollout_budget: req_u64(
            budgets_obj,
            "matched_total_rollout_budget",
            "budgets",
        )?,
        matched_total_label_budget_units: req_u64(
            budgets_obj,
            "matched_total_label_budget_units",
            "budgets",
        )?,
        matched_total_six_dim_cost_budget_units: req_u64(
            budgets_obj,
            "matched_total_six_dim_cost_budget_units",
            "budgets",
        )?,
        min_heldout_gain_bps: req_u64(budgets_obj, "min_heldout_gain_bps", "budgets")?,
        max_retention_drop_bps: req_u64(budgets_obj, "max_retention_drop_bps", "budgets")?,
        min_target_band_rate_bps: req_u64(budgets_obj, "min_target_band_rate_bps", "budgets")?,
    };

    let tasks_raw = req_array(root, "tasks", "rollout_chaining")?;
    let mut tasks = Vec::with_capacity(tasks_raw.len());
    for (idx, item) in tasks_raw.iter().enumerate() {
        let what = format!("tasks[{idx}]");
        let obj = as_object(item, &what)?;
        reject_unknown_keys(
            obj,
            &[
                "task_id",
                "domain",
                "family",
                "content_key",
                "parent_task_id",
                "split",
                "input_schema",
                "output_schema",
                "chainable",
                "payload_summary",
                "declared_content_sha256",
                "probe_outcomes",
                "label_cost_units",
            ],
            &what,
        )?;
        tasks.push(AtomicTaskSpec {
            task_id: req_str(obj, "task_id", &what)?,
            domain: req_str(obj, "domain", &what)?,
            family: req_str(obj, "family", &what)?,
            content_key: req_str(obj, "content_key", &what)?,
            parent_task_id: opt_str(obj, "parent_task_id", &what)?,
            split: TaskSplit::parse(&req_str(obj, "split", &what)?)?,
            input_schema: req_str(obj, "input_schema", &what)?,
            output_schema: req_str(obj, "output_schema", &what)?,
            chainable: req_bool(obj, "chainable", &what)?,
            payload_summary: req_str(obj, "payload_summary", &what)?,
            declared_content_sha256: req_str(obj, "declared_content_sha256", &what)?,
            probe_outcomes: parse_bool_array(
                req_array(obj, "probe_outcomes", &what)?,
                &format!("{what}.probe_outcomes"),
            )?,
            label_cost_units: opt_u64(obj, "label_cost_units", &what)?,
        });
    }

    let cohorts_raw = req_array(root, "held_out_cohorts", "rollout_chaining")?;
    let mut held_out_cohorts = Vec::with_capacity(cohorts_raw.len());
    for (idx, item) in cohorts_raw.iter().enumerate() {
        let what = format!("held_out_cohorts[{idx}]");
        let obj = as_object(item, &what)?;
        reject_unknown_keys(
            obj,
            &[
                "cohort_id",
                "domain",
                "role",
                "evaluated_set_sha256",
                "held_out_families",
            ],
            &what,
        )?;
        held_out_cohorts.push(HeldOutCohortSpec {
            cohort_id: req_str(obj, "cohort_id", &what)?,
            domain: req_str(obj, "domain", &what)?,
            role: CohortRole::parse(&req_str(obj, "role", &what)?)?,
            evaluated_set_sha256: req_str(obj, "evaluated_set_sha256", &what)?,
            held_out_families: parse_str_array(
                req_array(obj, "held_out_families", &what)?,
                &format!("{what}.held_out_families"),
            )?,
        });
    }

    let arms_raw = req_array(root, "arms", "rollout_chaining")?;
    let mut arms = Vec::with_capacity(arms_raw.len());
    for (idx, item) in arms_raw.iter().enumerate() {
        let what = format!("arms[{idx}]");
        let obj = as_object(item, &what)?;
        reject_unknown_keys(
            obj,
            &[
                "arm_id",
                "kind",
                "chaining_opt_in",
                "count_calibration_in_budget",
                "reported_calibration_probe_rollouts",
                "overchain_target_depth",
                "costs",
                "run_outcomes",
            ],
            &what,
        )?;
        let runs_raw = req_array(obj, "run_outcomes", &what)?;
        let mut run_outcomes = Vec::with_capacity(runs_raw.len());
        for (ridx, rval) in runs_raw.iter().enumerate() {
            let rwhat = format!("{what}.run_outcomes[{ridx}]");
            let robj = as_object(rval, &rwhat)?;
            reject_unknown_keys(
                robj,
                &[
                    "run_id",
                    "ordering",
                    "cohort_id",
                    "evaluated_set_sha256",
                    "planned",
                    "passed",
                    "failed",
                    "timeouts",
                    "unverified_unknown",
                    "missing",
                ],
                &rwhat,
            )?;
            run_outcomes.push(PairedRunOutcome {
                run_id: req_str(robj, "run_id", &rwhat)?,
                ordering: req_str(robj, "ordering", &rwhat)?,
                cohort_id: req_str(robj, "cohort_id", &rwhat)?,
                evaluated_set_sha256: req_str(robj, "evaluated_set_sha256", &rwhat)?,
                planned: req_u64(robj, "planned", &rwhat)?,
                passed: req_u64(robj, "passed", &rwhat)?,
                failed: req_u64(robj, "failed", &rwhat)?,
                timeouts: req_u64(robj, "timeouts", &rwhat)?,
                unverified_unknown: req_u64(robj, "unverified_unknown", &rwhat)?,
                missing: req_u64(robj, "missing", &rwhat)?,
            });
        }
        arms.push(ChainingArmSpec {
            arm_id: req_str(obj, "arm_id", &what)?,
            kind: ChainingArmKind::parse(&req_str(obj, "kind", &what)?)?,
            chaining_opt_in: req_bool(obj, "chaining_opt_in", &what)?,
            count_calibration_in_budget: req_bool(obj, "count_calibration_in_budget", &what)?,
            reported_calibration_probe_rollouts: opt_u64(
                obj,
                "reported_calibration_probe_rollouts",
                &what,
            )?,
            overchain_target_depth: opt_u64(obj, "overchain_target_depth", &what)?
                .map(|d| d as usize),
            costs: parse_six_dim_costs(req_object(obj, "costs", &what)?, &format!("{what}.costs"))?,
            run_outcomes,
        });
    }

    let spec = RolloutChainingSpec {
        experiment_id: req_str(root, "experiment_id", "rollout_chaining")?,
        execution_mode: req_str(root, "execution_mode", "rollout_chaining")?,
        default_off_enforced: req_bool(root, "default_off_enforced", "rollout_chaining")?,
        live_rl_execution_enabled: req_bool(root, "live_rl_execution_enabled", "rollout_chaining")?,
        pins,
        calibration,
        budgets,
        tasks,
        held_out_cohorts,
        arms,
    };
    validate_rollout_chaining_spec(&spec)?;
    Ok(spec)
}

fn cost_measurement_json(m: &CostMeasurement) -> String {
    format!(
        "{{\"amount\":{},\"status\":{},\"unit\":{},\"attribution\":{}}}",
        fmt_opt_u64(m.amount),
        quoted(m.status.name()),
        quoted(&m.unit),
        quoted(&m.attribution)
    )
}

fn six_dim_costs_json(c: &ChainingSixDimCosts) -> String {
    format!(
        "{{\"acquisition\":{},\"generation\":{},\"labeling\":{},\"filtering\":{},\"training\":{},\"evaluation\":{}}}",
        cost_measurement_json(&c.acquisition),
        cost_measurement_json(&c.generation),
        cost_measurement_json(&c.labeling),
        cost_measurement_json(&c.filtering),
        cost_measurement_json(&c.training),
        cost_measurement_json(&c.evaluation)
    )
}

pub fn rollout_chaining_input_json(spec: &RolloutChainingSpec) -> String {
    let tasks: Vec<String> = spec
        .tasks
        .iter()
        .map(|t| {
            let probes: Vec<&str> = t
                .probe_outcomes
                .iter()
                .map(|&b| if b { "true" } else { "false" })
                .collect();
            format!(
                "{{\"task_id\":{},\"domain\":{},\"family\":{},\"content_key\":{},\"parent_task_id\":{},\"split\":{},\"input_schema\":{},\"output_schema\":{},\"chainable\":{},\"payload_summary\":{},\"declared_content_sha256\":{},\"probe_outcomes\":[{}],\"label_cost_units\":{}}}",
                quoted(&t.task_id),
                quoted(&t.domain),
                quoted(&t.family),
                quoted(&t.content_key),
                opt_quoted(t.parent_task_id.as_deref()),
                quoted(t.split.name()),
                quoted(&t.input_schema),
                quoted(&t.output_schema),
                t.chainable,
                quoted(&t.payload_summary),
                quoted(&t.declared_content_sha256),
                probes.join(","),
                fmt_opt_u64(t.label_cost_units)
            )
        })
        .collect();
    let cohorts: Vec<String> = spec
        .held_out_cohorts
        .iter()
        .map(|c| {
            let fams: Vec<String> = c.held_out_families.iter().map(|f| quoted(f)).collect();
            format!(
                "{{\"cohort_id\":{},\"domain\":{},\"role\":{},\"evaluated_set_sha256\":{},\"held_out_families\":[{}]}}",
                quoted(&c.cohort_id),
                quoted(&c.domain),
                quoted(c.role.name()),
                quoted(&c.evaluated_set_sha256),
                fams.join(",")
            )
        })
        .collect();
    let arms: Vec<String> = spec
        .arms
        .iter()
        .map(|a| {
            let runs: Vec<String> = a
                .run_outcomes
                .iter()
                .map(|r| {
                    format!(
                        "{{\"run_id\":{},\"ordering\":{},\"cohort_id\":{},\"evaluated_set_sha256\":{},\"planned\":{},\"passed\":{},\"failed\":{},\"timeouts\":{},\"unverified_unknown\":{},\"missing\":{}}}",
                        quoted(&r.run_id),
                        quoted(&r.ordering),
                        quoted(&r.cohort_id),
                        quoted(&r.evaluated_set_sha256),
                        r.planned,
                        r.passed,
                        r.failed,
                        r.timeouts,
                        r.unverified_unknown,
                        r.missing
                    )
                })
                .collect();
            format!(
                "{{\"arm_id\":{},\"kind\":{},\"chaining_opt_in\":{},\"count_calibration_in_budget\":{},\"reported_calibration_probe_rollouts\":{},\"overchain_target_depth\":{},\"costs\":{},\"run_outcomes\":[{}]}}",
                quoted(&a.arm_id),
                quoted(a.kind.name()),
                a.chaining_opt_in,
                a.count_calibration_in_budget,
                fmt_opt_u64(a.reported_calibration_probe_rollouts),
                fmt_opt_u64(a.overchain_target_depth.map(|d| d as u64)),
                six_dim_costs_json(&a.costs),
                runs.join(",\n")
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"execution_mode\":{},\"default_off_enforced\":{},\"live_rl_execution_enabled\":{},\"pins\":{{\"ibragim_post_url\":{},\"ibragim_photo_url\":{},\"radixark_post_url\":{},\"triage_note\":{},\"author_claims_non_gating\":{},\"no_unverified_speedup_targets\":{}}},\"calibration\":{{\"target_min_solve_rate_bps\":{},\"target_max_solve_rate_bps\":{},\"min_chain_depth\":{},\"max_chain_depth\":{},\"handoff_penalty_bps\":{},\"probe_rollouts_per_atomic_task\":{},\"probe_rollouts_per_composite_task\":{},\"probe_label_units_per_task\":{},\"probe_label_units_per_composite\":{},\"train_rollouts_per_selected_task\":{}}},\"budgets\":{{\"matched_total_rollout_budget\":{},\"matched_total_label_budget_units\":{},\"matched_total_six_dim_cost_budget_units\":{},\"min_heldout_gain_bps\":{},\"max_retention_drop_bps\":{},\"min_target_band_rate_bps\":{}}},\"tasks\":[{}],\"held_out_cohorts\":[{}],\"arms\":[{}]}}\n",
        quoted(ROLLOUT_CHAINING_INPUT_SCHEMA),
        quoted(&spec.experiment_id),
        quoted(&spec.execution_mode),
        spec.default_off_enforced,
        spec.live_rl_execution_enabled,
        quoted(&spec.pins.ibragim_post_url),
        quoted(&spec.pins.ibragim_photo_url),
        quoted(&spec.pins.radixark_post_url),
        quoted(&spec.pins.triage_note),
        spec.pins.author_claims_non_gating,
        spec.pins.no_unverified_speedup_targets,
        spec.calibration.target_min_solve_rate_bps,
        spec.calibration.target_max_solve_rate_bps,
        spec.calibration.min_chain_depth,
        spec.calibration.max_chain_depth,
        spec.calibration.handoff_penalty_bps,
        spec.calibration.probe_rollouts_per_atomic_task,
        spec.calibration.probe_rollouts_per_composite_task,
        spec.calibration.probe_label_units_per_task,
        spec.calibration.probe_label_units_per_composite,
        spec.calibration.train_rollouts_per_selected_task,
        spec.budgets.matched_total_rollout_budget,
        spec.budgets.matched_total_label_budget_units,
        spec.budgets.matched_total_six_dim_cost_budget_units,
        spec.budgets.min_heldout_gain_bps,
        spec.budgets.max_retention_drop_bps,
        spec.budgets.min_target_band_rate_bps,
        tasks.join(",\n"),
        cohorts.join(",\n"),
        arms.join(",\n")
    )
}

pub fn rollout_chaining_results_json(report: &RolloutChainingReport) -> String {
    let tasks: Vec<String> = report
        .task_eligibility
        .iter()
        .map(|t| {
            format!(
                "{{\"task_id\":{},\"split\":{},\"component_id\":{},\"disposition\":{},\"duplicate_of\":{},\"solve_rate_bps\":{},\"difficulty_band\":{}}}",
                quoted(&t.task_id),
                quoted(t.split.name()),
                quoted(&t.component_id),
                quoted(t.disposition.name()),
                opt_quoted(t.duplicate_of.as_deref()),
                fmt_opt_u64(t.solve_rate_bps),
                opt_quoted(t.difficulty_band.map(|b| b.name()))
            )
        })
        .collect();
    let arms: Vec<String> = report
        .arms
        .iter()
        .map(|a| {
            let chains: Vec<String> = a
                .formed_chains
                .iter()
                .map(|c| {
                    let comp_ids: Vec<String> =
                        c.component_task_ids.iter().map(|s| quoted(s)).collect();
                    format!(
                        "{{\"composite_id\":{},\"component_task_ids\":[{}],\"chain_depth\":{},\"composed_solve_rate_bps\":{},\"band\":{},\"label_cost_units\":{},\"composite_content_sha256\":{}}}",
                        quoted(&c.composite_id),
                        comp_ids.join(","),
                        c.chain_depth,
                        c.composed_solve_rate_bps,
                        quoted(c.band.name()),
                        c.label_cost_units,
                        quoted(&c.composite_content_sha256)
                    )
                })
                .collect();
            let cohorts: Vec<String> = a
                .cohort_summaries
                .iter()
                .map(|c| {
                    format!(
                        "{{\"cohort_id\":{},\"role\":{},\"runs_observed\":{},\"exact_same_eval_set\":{},\"planned\":{},\"passed\":{},\"failed\":{},\"timeouts\":{},\"unverified_unknown\":{},\"missing\":{},\"pass_rate_bps\":{},\"delta_vs_static_unfiltered_bps\":{},\"delta_vs_filtered_no_chain_bps\":{}}}",
                        quoted(&c.cohort_id),
                        quoted(c.role.name()),
                        c.runs_observed,
                        c.exact_same_eval_set,
                        c.planned,
                        c.passed,
                        c.failed,
                        c.timeouts,
                        c.unverified_unknown,
                        c.missing,
                        c.pass_rate_bps,
                        fmt_opt_i64(c.delta_vs_static_unfiltered_bps),
                        fmt_opt_i64(c.delta_vs_filtered_no_chain_bps)
                    )
                })
                .collect();
            format!(
                "{{\"arm_id\":{},\"kind\":{},\"chaining_opt_in\":{},\"chaining_active\":{},\"calibration_probing_active\":{},\"atomic_tasks_probed\":{},\"composite_tasks_probed\":{},\"chains_formed\":{},\"chains_in_target_band\":{},\"over_chained_too_hard_count\":{},\"trained_atomic_in_band_count\":{},\"trained_composite_in_band_count\":{},\"trained_out_of_band_count\":{},\"trained_total_count\":{},\"in_target_band_rate_bps\":{},\"actual_calibration_probe_rollouts\":{},\"actual_train_rollouts\":{},\"actual_total_rollouts\":{},\"in_band_train_rollouts\":{},\"wasted_out_of_band_train_rollouts\":{},\"effective_band_rollout_yield_bps\":{},\"actual_calibration_label_units\":{},\"actual_train_label_units\":{},\"actual_total_label_units\":{},\"all_costs_complete\":{},\"known_six_dim_cost_floor_units\":{},\"exact_six_dim_cost_units\":{},\"definite_budget_exceeded\":{},\"hidden_calibration_detected\":{},\"retention_preserved\":{},\"rollouts_per_transfer_pass_milli\":{},\"label_units_per_transfer_pass_milli\":{},\"formed_chains\":[{}],\"cohort_summaries\":[{}],\"verdict\":{}}}",
                quoted(&a.arm_id),
                quoted(a.kind.name()),
                a.chaining_opt_in,
                a.chaining_active,
                a.calibration_probing_active,
                a.atomic_tasks_probed,
                a.composite_tasks_probed,
                a.chains_formed,
                a.chains_in_target_band,
                a.over_chained_too_hard_count,
                a.trained_atomic_in_band_count,
                a.trained_composite_in_band_count,
                a.trained_out_of_band_count,
                a.trained_total_count,
                a.in_target_band_rate_bps,
                a.actual_calibration_probe_rollouts,
                a.actual_train_rollouts,
                a.actual_total_rollouts,
                a.in_band_train_rollouts,
                a.wasted_out_of_band_train_rollouts,
                a.effective_band_rollout_yield_bps,
                a.actual_calibration_label_units,
                a.actual_train_label_units,
                a.actual_total_label_units,
                a.all_costs_complete,
                a.known_six_dim_cost_floor_units,
                fmt_opt_u64(a.exact_six_dim_cost_units),
                a.definite_budget_exceeded,
                a.hidden_calibration_detected,
                a.retention_preserved,
                fmt_opt_u64(a.rollouts_per_transfer_pass_milli),
                fmt_opt_u64(a.label_units_per_transfer_pass_milli),
                chains.join(",\n"),
                cohorts.join(",\n"),
                quoted(a.verdict.name())
            )
        })
        .collect();
    let pc = &report.pool_conservation;
    format!(
        "{{\"schema\":{},\"package_version\":{},\"experiment_id\":{},\"execution_mode\":{},\"default_off_enforced\":{},\"live_rl_execution_enabled\":{},\"author_claims_non_gating\":{},\"split_isolation_verified\":{},\"default_off_runtime_check_passed\":{},\"static_unfiltered_arm_id\":{},\"filtered_no_chain_arm_id\":{},\"pool_conservation\":{{\"total_tasks\":{},\"held_out\":{},\"cross_split_quarantined\":{},\"unknown_cost_excluded\":{},\"duplicate_excluded\":{},\"eligible_train\":{},\"too_easy_eligible\":{},\"in_target_band_eligible\":{},\"too_hard_eligible\":{}}},\"task_eligibility\":[{}],\"arms\":[{}]}}\n",
        quoted(ROLLOUT_CHAINING_REPORT_SCHEMA),
        quoted(env!("CARGO_PKG_VERSION")),
        quoted(&report.experiment_id),
        quoted(&report.execution_mode),
        report.default_off_enforced,
        report.live_rl_execution_enabled,
        report.author_claims_non_gating,
        report.split_isolation_verified,
        report.default_off_runtime_check_passed,
        quoted(&report.static_unfiltered_arm_id),
        opt_quoted(report.filtered_no_chain_arm_id.as_deref()),
        pc.total_tasks,
        pc.held_out,
        pc.cross_split_quarantined,
        pc.unknown_cost_excluded,
        pc.duplicate_excluded,
        pc.eligible_train,
        pc.too_easy_eligible,
        pc.in_target_band_eligible,
        pc.too_hard_eligible,
        tasks.join(",\n"),
        arms.join(",\n")
    )
}

pub fn rollout_chaining_summary_markdown(report: &RolloutChainingReport) -> String {
    let pc = &report.pool_conservation;
    let mut text = format!(
        "# Rollout-calibrated mechanical task chaining vs static task pools (`#15`)\n\nExperiment `{}` (`mode = {}`, `default_off_enforced = {}`, `live_rl_execution_enabled = {}`, `author_claims_non_gating = {}`, `split_isolation_verified = {}`, `default_off_runtime_check_passed = {}`).\n\nPool conservation: `{}` total = `{}` held-out + `{}` cross-split quarantined + `{}` unknown cost + `{}` duplicate + `{}` eligible train (`{}` too-easy, `{}` in-target-band, `{}` too-hard).\n\n| Arm | Kind | Chains (in-band/formed) | Trained in-band/total (bps) | Probe + Train = Total rollouts | Effective band rollout yield (bps) | Total label units | 6-dim cost (exact/floor) | Verdict |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n",
        report.experiment_id,
        report.execution_mode,
        report.default_off_enforced,
        report.live_rl_execution_enabled,
        report.author_claims_non_gating,
        report.split_isolation_verified,
        report.default_off_runtime_check_passed,
        pc.total_tasks,
        pc.held_out,
        pc.cross_split_quarantined,
        pc.unknown_cost_excluded,
        pc.duplicate_excluded,
        pc.eligible_train,
        pc.too_easy_eligible,
        pc.in_target_band_eligible,
        pc.too_hard_eligible
    );
    for a in &report.arms {
        let trained_in_band = a.trained_atomic_in_band_count + a.trained_composite_in_band_count;
        let cost_str = match a.exact_six_dim_cost_units {
            Some(exact) => format!("{exact}"),
            None => format!("unknown (floor {})", a.known_six_dim_cost_floor_units),
        };
        writeln!(
            text,
            "| {} | {} | {}/{} | {}/{} ({}) | {} + {} = {} | {} | {} | {} | {} |",
            a.arm_id,
            a.kind.name(),
            a.chains_in_target_band,
            a.chains_formed,
            trained_in_band,
            a.trained_total_count,
            a.in_target_band_rate_bps,
            a.actual_calibration_probe_rollouts,
            a.actual_train_rollouts,
            a.actual_total_rollouts,
            a.effective_band_rollout_yield_bps,
            a.actual_total_label_units,
            cost_str,
            a.verdict.name()
        )
        .expect("String write");
    }

    text.push_str("\n## Held-out cohort outcomes (paired runs & retention)\n\n| Arm | Cohort | Role | Runs | Passed/Planned (bps) | Delta vs unfiltered (bps) | Delta vs filtered-no-chain (bps) | Exact eval set |\n| --- | --- | --- | --- | --- | --- | --- | --- |\n");
    for a in &report.arms {
        for c in &a.cohort_summaries {
            let d_unfilt = c
                .delta_vs_static_unfiltered_bps
                .map_or_else(|| "null".into(), |v| v.to_string());
            let d_filt = c
                .delta_vs_filtered_no_chain_bps
                .map_or_else(|| "null".into(), |v| v.to_string());
            writeln!(
                text,
                "| {} | {} | {} | {} | {}/{} ({}) | {} | {} | {} |",
                a.arm_id,
                c.cohort_id,
                c.role.name(),
                c.runs_observed,
                c.passed,
                c.planned,
                c.pass_rate_bps,
                d_unfilt,
                d_filt,
                c.exact_same_eval_set
            )
            .expect("String write");
        }
    }
    text.push_str("\nEvery calibration probe rollout and labeling unit is charged directly against the shared matched budgets. Unverified author claims from `@ibragim_bad` / `@radixark` remain strictly non-gating.\n");
    text
}
