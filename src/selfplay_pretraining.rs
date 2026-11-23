//! Pure, bounded evaluation harness for self-play pretraining from zero data
//! / synthetic-seed curricula versus human-curated fixed corpora (`#10`,
//! building on `#3`).
//!
//! No UTM interpreter, GPU pretraining, or live learner executes here.
//! Accounts for all six `#3` cost dimensions (`unknown != 0`) across full-
//! funnel program/episode rollouts (preserving non-halting/timeouts, syntax/
//! runtime invalid programs, trivial constant outputs, and duplicates), runs
//! deterministic per-round collapse/diversity diagnostics so high internal
//! self-play win rates on collapsed programs cannot masquerade as learning
//! progress, verifies split isolation against `>= 2` disjoint external held-
//! out cohorts, and frames the post-only source as speculative and non-gating.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;

use crate::cost_accounting::{CostMeasurement, CostStatus};
use crate::json::{
    as_object, fmt_opt_i64, fmt_opt_u64, opt_u64, parse_json, quoted, reject_unknown_keys,
    req_array, req_bool, req_object, req_str, req_u64, JsonObject, JsonValue,
};
use crate::rsi_splits::is_sha256_hex;

pub const SELFPLAY_PRETRAINING_INPUT_SCHEMA: &str = "data-lab.selfplay-pretraining-input.v1";
pub const SELFPLAY_PRETRAINING_REPORT_SCHEMA: &str = "data-lab.selfplay-pretraining.v1";

pub const MAX_ARMS: usize = 8;
pub const MAX_ROUNDS: usize = 64;
pub const MAX_COHORTS: usize = 8;
pub const MAX_FIELD_BYTES: usize = 256;

fn bounded(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_FIELD_BYTES
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SelfPlayArmKind {
    HumanCuratedFixedCorpus,
    SelfPlayZeroDataUtm,
    SelfPlaySyntheticSeedCurriculum,
    SelfPlayCollapsedDiagnostic,
}

impl SelfPlayArmKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::HumanCuratedFixedCorpus => "human_curated_fixed_corpus",
            Self::SelfPlayZeroDataUtm => "selfplay_zero_data_utm",
            Self::SelfPlaySyntheticSeedCurriculum => "selfplay_synthetic_seed_curriculum",
            Self::SelfPlayCollapsedDiagnostic => "selfplay_collapsed_diagnostic",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "human_curated_fixed_corpus" => Ok(Self::HumanCuratedFixedCorpus),
            "selfplay_zero_data_utm" => Ok(Self::SelfPlayZeroDataUtm),
            "selfplay_synthetic_seed_curriculum" => Ok(Self::SelfPlaySyntheticSeedCurriculum),
            "selfplay_collapsed_diagnostic" => Ok(Self::SelfPlayCollapsedDiagnostic),
            _ => Err(format!("invalid self-play arm kind {value:?}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollapseStatus {
    Healthy,
    DiversityWarning,
    Collapsed,
}

impl CollapseStatus {
    pub fn name(self) -> &'static str {
        match self {
            Self::Healthy => "healthy",
            Self::DiversityWarning => "diversity_warning",
            Self::Collapsed => "collapsed",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelfPlayVerdict {
    Gain,
    Regression,
    Inconclusive,
    InconclusiveCollapsed,
    InconclusiveIncompleteCost,
    InconclusiveBudgetExceeded,
}

impl SelfPlayVerdict {
    pub fn name(self) -> &'static str {
        match self {
            Self::Gain => "gain",
            Self::Regression => "regression",
            Self::Inconclusive => "inconclusive",
            Self::InconclusiveCollapsed => "inconclusive_collapsed",
            Self::InconclusiveIncompleteCost => "inconclusive_incomplete_cost",
            Self::InconclusiveBudgetExceeded => "inconclusive_budget_exceeded",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelfPlayBudgetsAndThresholds {
    pub matched_total_budget_units: u64,
    pub min_gain_bps: u64,
    pub min_unique_program_ratio_bps: u64,
    pub max_trivial_rate_bps: u64,
    pub min_novelty_rate_bps: u64,
    pub max_consecutive_collapse_rounds: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelfPlaySixDimCosts {
    pub acquisition: CostMeasurement,
    pub generation: CostMeasurement,
    pub labeling: CostMeasurement,
    pub filtering: CostMeasurement,
    pub training: CostMeasurement,
    pub evaluation: CostMeasurement,
}

impl SelfPlaySixDimCosts {
    fn pre_eval_items(&self) -> [(&'static str, &CostMeasurement); 5] {
        [
            ("acquisition", &self.acquisition),
            ("generation", &self.generation),
            ("labeling", &self.labeling),
            ("filtering", &self.filtering),
            ("training", &self.training),
        ]
    }

    pub fn validate(&self, what: &str) -> Result<(), String> {
        let mut floor: u64 = 0;
        for (name, m) in self.pre_eval_items() {
            m.validate(&format!("{what}.{name}"))?;
            if let Some(v) = m.amount {
                floor = floor
                    .checked_add(v)
                    .ok_or_else(|| format!("{what} pre-eval cost sum overflow"))?;
            }
        }
        self.evaluation.validate(&format!("{what}.evaluation"))?;
        if let Some(eval_amt) = self.evaluation.amount {
            floor
                .checked_add(eval_amt)
                .ok_or_else(|| format!("{what} total 6-dimension cost sum overflow"))?;
        }
        Ok(())
    }

    pub fn pre_eval_complete(&self) -> bool {
        self.pre_eval_items()
            .into_iter()
            .all(|(_, m)| m.status != CostStatus::Unknown)
    }

    pub fn all_complete(&self) -> bool {
        self.pre_eval_complete() && self.evaluation.status != CostStatus::Unknown
    }

    pub fn pre_eval_known_floor(&self) -> u64 {
        self.pre_eval_items()
            .into_iter()
            .filter_map(|(_, m)| m.amount)
            .try_fold(0u64, u64::checked_add)
            .expect("validated pre-eval cost sum")
    }

    pub fn exact_total_all_six(&self) -> Option<u64> {
        if self.all_complete() {
            self.pre_eval_known_floor()
                .checked_add(self.evaluation.amount?)
        } else {
            None
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramFunnelCounts {
    pub attempted_programs: u64,
    pub non_halting_or_timeout: u64,
    pub syntax_or_runtime_invalid: u64,
    pub trivial_constant_output: u64,
    pub duplicate_program_or_trace: u64,
    pub verified_unique_usable: u64,
    pub selected_for_training: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelfPlayRoundTelemetry {
    pub round_index: u64,
    pub generated_count: u64,
    pub unique_canonical_programs: u64,
    pub unique_output_signatures: u64,
    pub novelty_rate_bps: u64,
    pub entropy_proxy_bps: u64,
    pub trivial_rate_bps: u64,
    pub self_play_win_rate_bps: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternalHeldOutCohort {
    pub cohort_id: String,
    pub domain: String,
    pub held_out_content_sha256s: Vec<String>,
    pub held_out_families: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelfPlayHeldOutOutcome {
    pub cohort_id: String,
    pub planned: u64,
    pub passed: u64,
    pub failed: u64,
    pub timeouts: u64,
    pub unverified_unknown: u64,
    pub missing: u64,
}

impl SelfPlayHeldOutOutcome {
    pub fn pass_rate_bps(&self) -> u64 {
        if self.planned == 0 {
            0
        } else {
            (self.passed * 10_000) / self.planned
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelfPlayArmSpec {
    pub arm_id: String,
    pub kind: SelfPlayArmKind,
    pub generated_or_seed_sha256s: Vec<String>,
    pub generated_or_seed_families: Vec<String>,
    pub funnel: ProgramFunnelCounts,
    pub costs: SelfPlaySixDimCosts,
    pub rounds: Vec<SelfPlayRoundTelemetry>,
    pub held_out_outcomes: Vec<SelfPlayHeldOutOutcome>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelfPlayPretrainingSpec {
    pub experiment_id: String,
    pub execution_mode: String,
    pub source_bookmark_url: String,
    pub primary_paper_status: String,
    pub upstream_claims_non_gating: bool,
    pub budgets: SelfPlayBudgetsAndThresholds,
    pub held_out_cohorts: Vec<ExternalHeldOutCohort>,
    pub arms: Vec<SelfPlayArmSpec>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelfPlayCohortVerdict {
    pub cohort_id: String,
    pub planned: u64,
    pub passed: u64,
    pub failed: u64,
    pub timeouts: u64,
    pub unverified_unknown: u64,
    pub missing: u64,
    pub pass_rate_bps: u64,
    pub delta_vs_human_baseline_bps: i64,
    pub verdict: SelfPlayVerdict,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelfPlayArmReport {
    pub arm_id: String,
    pub kind: SelfPlayArmKind,
    pub pre_eval_complete: bool,
    pub all_costs_complete: bool,
    pub pre_eval_known_floor_units: u64,
    pub exact_total_all_six_units: Option<u64>,
    pub budget_within_ceiling: bool,
    pub usable_yield_bps: u64,
    pub wasted_rollout_count: u64,
    pub cost_per_usable_experience: Option<u64>,
    pub cost_per_heldout_pass: Option<u64>,
    pub collapse_status: CollapseStatus,
    pub collapse_flagged_rounds: usize,
    pub max_consecutive_collapse_rounds_observed: usize,
    pub peak_internal_selfplay_win_rate_bps: u64,
    pub cohort_verdicts: Vec<SelfPlayCohortVerdict>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelfPlayPretrainingReport {
    pub experiment_id: String,
    pub execution_mode: String,
    pub primary_paper_status: String,
    pub upstream_claims_non_gating: bool,
    pub split_isolation_verified: bool,
    pub human_baseline_arm_id: String,
    pub held_out_cohort_count: usize,
    pub arms: Vec<SelfPlayArmReport>,
}

pub fn validate_selfplay_spec(spec: &SelfPlayPretrainingSpec) -> Result<(), String> {
    if !bounded(&spec.experiment_id)
        || !matches!(
            spec.execution_mode.as_str(),
            "authored_contract_fixture" | "external_owner_receipt"
        )
        || !bounded(&spec.source_bookmark_url)
        || !bounded(&spec.primary_paper_status)
    {
        return Err("invalid self-play pretraining header fields".into());
    }
    if !spec.upstream_claims_non_gating {
        return Err("upstream_claims_non_gating must be true".into());
    }
    if spec.budgets.matched_total_budget_units == 0 {
        return Err("matched_total_budget_units must be positive".into());
    }
    if spec.budgets.min_gain_bps > 10_000
        || spec.budgets.min_unique_program_ratio_bps > 10_000
        || spec.budgets.max_trivial_rate_bps > 10_000
        || spec.budgets.min_novelty_rate_bps > 10_000
    {
        return Err("all bps budget/collapse thresholds must be <= 10000".into());
    }
    if spec.held_out_cohorts.len() < 2 || spec.held_out_cohorts.len() > MAX_COHORTS {
        return Err(format!(
            "held_out_cohorts must contain 2..={MAX_COHORTS} disjoint external cohorts"
        ));
    }

    let mut cohort_ids = Vec::new();
    let mut cohort_set = BTreeSet::new();
    let mut protected_hashes = BTreeSet::new();
    let mut protected_families = BTreeSet::new();
    for c in &spec.held_out_cohorts {
        if !bounded(&c.cohort_id)
            || !cohort_set.insert(c.cohort_id.as_str())
            || !bounded(&c.domain)
            || c.held_out_content_sha256s.is_empty()
        {
            return Err(format!("invalid held_out_cohort {:?}", c.cohort_id));
        }
        let mut cohort_local_hashes = BTreeSet::new();
        for h in &c.held_out_content_sha256s {
            if !is_sha256_hex(h) {
                return Err(format!(
                    "held_out_cohort {:?} has invalid SHA-256 {h:?}",
                    c.cohort_id
                ));
            }
            if cohort_local_hashes.insert(h.as_str()) && !protected_hashes.insert(h.as_str()) {
                return Err(format!(
                    "held_out_cohorts must be mutually disjoint: content hash {h} shared with another held-out cohort"
                ));
            }
        }
        let mut cohort_local_fams = BTreeSet::new();
        for f in &c.held_out_families {
            if !bounded(f) {
                return Err(format!("invalid held_out_family in {:?}", c.cohort_id));
            }
            if cohort_local_fams.insert(f.as_str()) && !protected_families.insert(f.as_str()) {
                return Err(format!(
                    "held_out_cohorts must be mutually disjoint: family {f:?} shared with another held-out cohort"
                ));
            }
        }
        cohort_ids.push(c.cohort_id.clone());
    }

    if spec.arms.len() < 2 || spec.arms.len() > MAX_ARMS {
        return Err(format!("arms must contain 2..={MAX_ARMS} arms"));
    }
    let mut arm_ids = BTreeSet::new();
    let mut has_human = false;
    let mut has_zero_data = false;

    for arm in &spec.arms {
        if !bounded(&arm.arm_id) || !arm_ids.insert(arm.arm_id.as_str()) {
            return Err(format!("invalid or duplicate arm_id {:?}", arm.arm_id));
        }
        if arm.kind == SelfPlayArmKind::HumanCuratedFixedCorpus {
            has_human = true;
        }
        if arm.kind == SelfPlayArmKind::SelfPlayZeroDataUtm {
            has_zero_data = true;
        }
        arm.costs.validate(&format!("arm.{}.costs", arm.arm_id))?;

        let f = &arm.funnel;
        let funnel_sum = f
            .non_halting_or_timeout
            .checked_add(f.syntax_or_runtime_invalid)
            .and_then(|v| v.checked_add(f.trivial_constant_output))
            .and_then(|v| v.checked_add(f.duplicate_program_or_trace))
            .and_then(|v| v.checked_add(f.verified_unique_usable))
            .ok_or_else(|| format!("arm {:?} program funnel count overflow", arm.arm_id))?;
        if f.attempted_programs == 0
            || funnel_sum != f.attempted_programs
            || f.selected_for_training > f.verified_unique_usable
        {
            return Err(format!(
                "arm {:?} program funnel does not conserve attempts ({funnel_sum} != {}) or selected > usable",
                arm.arm_id, f.attempted_programs
            ));
        }

        for h in &arm.generated_or_seed_sha256s {
            if !is_sha256_hex(h) {
                return Err(format!(
                    "arm {:?} has invalid generated_or_seed_sha256 {h:?}",
                    arm.arm_id
                ));
            }
            if protected_hashes.contains(h.as_str()) {
                return Err(format!(
                    "split isolation violation: arm {:?} seed/generated pool contains held-out hash {h}",
                    arm.arm_id
                ));
            }
        }
        for fam in &arm.generated_or_seed_families {
            if protected_families.contains(fam.as_str()) {
                return Err(format!(
                    "split isolation violation: arm {:?} seed/generated pool contains held-out family {fam:?}",
                    arm.arm_id
                ));
            }
        }

        if arm.rounds.len() > MAX_ROUNDS {
            return Err(format!(
                "arm {:?} exceeds MAX_ROUNDS ({MAX_ROUNDS})",
                arm.arm_id
            ));
        }
        for (idx, r) in arm.rounds.iter().enumerate() {
            if r.round_index != (idx as u64) + 1
                || r.generated_count == 0
                || r.unique_canonical_programs > r.generated_count
                || r.unique_output_signatures > r.generated_count
                || r.novelty_rate_bps > 10_000
                || r.entropy_proxy_bps > 10_000
                || r.trivial_rate_bps > 10_000
                || r.self_play_win_rate_bps > 10_000
            {
                return Err(format!(
                    "arm {:?} round {} has invalid telemetry",
                    arm.arm_id, r.round_index
                ));
            }
        }

        let obs_ids: Vec<String> = arm
            .held_out_outcomes
            .iter()
            .map(|o| o.cohort_id.clone())
            .collect();
        if obs_ids != cohort_ids {
            return Err(format!(
                "arm {:?} held_out_outcomes must match declared held_out_cohorts order",
                arm.arm_id
            ));
        }
        for o in &arm.held_out_outcomes {
            let sum = o
                .passed
                .checked_add(o.failed)
                .and_then(|v| v.checked_add(o.timeouts))
                .and_then(|v| v.checked_add(o.unverified_unknown))
                .and_then(|v| v.checked_add(o.missing))
                .ok_or_else(|| {
                    format!(
                        "arm {:?} cohort {:?} outcome count overflow",
                        arm.arm_id, o.cohort_id
                    )
                })?;
            if o.planned == 0 || sum != o.planned {
                return Err(format!(
                    "arm {:?} cohort {:?} outcome sum ({sum}) != planned ({})",
                    arm.arm_id, o.cohort_id, o.planned
                ));
            }
        }
    }

    if !has_human || !has_zero_data {
        return Err(
            "self-play evaluation requires human_curated_fixed_corpus and selfplay_zero_data_utm arms"
                .into(),
        );
    }
    Ok(())
}

pub fn evaluate_selfplay_pretraining(
    spec: &SelfPlayPretrainingSpec,
) -> Result<SelfPlayPretrainingReport, String> {
    validate_selfplay_spec(spec)?;

    let human_arm = spec
        .arms
        .iter()
        .find(|a| a.kind == SelfPlayArmKind::HumanCuratedFixedCorpus)
        .expect("validated human baseline");
    let human_rates: BTreeMap<&str, u64> = human_arm
        .held_out_outcomes
        .iter()
        .map(|o| (o.cohort_id.as_str(), o.pass_rate_bps()))
        .collect();

    let mut arm_reports = Vec::with_capacity(spec.arms.len());
    for arm in &spec.arms {
        let pre_eval_complete = arm.costs.pre_eval_complete();
        let all_costs_complete = arm.costs.all_complete();
        let pre_eval_floor = arm.costs.pre_eval_known_floor();
        let exact_all_six = arm.costs.exact_total_all_six();
        // unknown != 0: incomplete pre-eval cost cannot assert within-ceiling!
        let budget_within =
            pre_eval_complete && pre_eval_floor <= spec.budgets.matched_total_budget_units;
        let definite_budget_exceeded = pre_eval_floor > spec.budgets.matched_total_budget_units;

        let usable_yield_bps =
            (arm.funnel.verified_unique_usable * 10_000) / arm.funnel.attempted_programs;
        let wasted_rollout_count = arm.funnel.non_halting_or_timeout
            + arm.funnel.syntax_or_runtime_invalid
            + arm.funnel.trivial_constant_output
            + arm.funnel.duplicate_program_or_trace;

        let total_passed: u64 = arm
            .held_out_outcomes
            .iter()
            .try_fold(0u64, |acc, o| acc.checked_add(o.passed))
            .ok_or_else(|| format!("arm {:?} total_passed overflow", arm.arm_id))?;
        let cost_per_usable = if all_costs_complete && arm.funnel.verified_unique_usable > 0 {
            Some(pre_eval_floor / arm.funnel.verified_unique_usable)
        } else {
            None
        };
        let cost_per_pass = if let Some(total) = exact_all_six {
            if total_passed > 0 {
                Some(total / total_passed)
            } else {
                None
            }
        } else {
            None
        };

        let mut flagged_rounds = 0usize;
        let mut cur_streak = 0usize;
        let mut max_streak = 0usize;
        let mut peak_win_bps = 0u64;
        for r in &arm.rounds {
            peak_win_bps = peak_win_bps.max(r.self_play_win_rate_bps);
            let uniq_ratio_bps = (r.unique_canonical_programs * 10_000) / r.generated_count;
            let collapsed_round = uniq_ratio_bps < spec.budgets.min_unique_program_ratio_bps
                || r.trivial_rate_bps > spec.budgets.max_trivial_rate_bps
                || r.novelty_rate_bps < spec.budgets.min_novelty_rate_bps;
            if collapsed_round {
                flagged_rounds += 1;
                cur_streak += 1;
                max_streak = max_streak.max(cur_streak);
            } else {
                cur_streak = 0;
            }
        }
        let collapse_status = if max_streak >= spec.budgets.max_consecutive_collapse_rounds
            && spec.budgets.max_consecutive_collapse_rounds > 0
        {
            CollapseStatus::Collapsed
        } else if flagged_rounds > 0 {
            CollapseStatus::DiversityWarning
        } else {
            CollapseStatus::Healthy
        };

        let mut cohort_verdicts = Vec::with_capacity(arm.held_out_outcomes.len());
        for o in &arm.held_out_outcomes {
            let rate = o.pass_rate_bps();
            let base = human_rates[o.cohort_id.as_str()];
            let delta = (rate as i64) - (base as i64);

            // Definite known-floor budget overrun takes precedence over incomplete cost!
            let verdict = if definite_budget_exceeded {
                SelfPlayVerdict::InconclusiveBudgetExceeded
            } else if !all_costs_complete {
                SelfPlayVerdict::InconclusiveIncompleteCost
            } else if !budget_within {
                SelfPlayVerdict::InconclusiveBudgetExceeded
            } else if collapse_status == CollapseStatus::Collapsed {
                if delta <= -(spec.budgets.min_gain_bps as i64) {
                    SelfPlayVerdict::Regression
                } else {
                    SelfPlayVerdict::InconclusiveCollapsed
                }
            } else if o.missing > 0 || o.timeouts > 0 || o.unverified_unknown > 0 {
                SelfPlayVerdict::Inconclusive
            } else if delta >= spec.budgets.min_gain_bps as i64 {
                SelfPlayVerdict::Gain
            } else if delta <= -(spec.budgets.min_gain_bps as i64) {
                SelfPlayVerdict::Regression
            } else {
                SelfPlayVerdict::Inconclusive
            };

            cohort_verdicts.push(SelfPlayCohortVerdict {
                cohort_id: o.cohort_id.clone(),
                planned: o.planned,
                passed: o.passed,
                failed: o.failed,
                timeouts: o.timeouts,
                unverified_unknown: o.unverified_unknown,
                missing: o.missing,
                pass_rate_bps: rate,
                delta_vs_human_baseline_bps: delta,
                verdict,
            });
        }

        arm_reports.push(SelfPlayArmReport {
            arm_id: arm.arm_id.clone(),
            kind: arm.kind,
            pre_eval_complete,
            all_costs_complete,
            pre_eval_known_floor_units: pre_eval_floor,
            exact_total_all_six_units: exact_all_six,
            budget_within_ceiling: budget_within,
            usable_yield_bps,
            wasted_rollout_count,
            cost_per_usable_experience: cost_per_usable,
            cost_per_heldout_pass: cost_per_pass,
            collapse_status,
            collapse_flagged_rounds: flagged_rounds,
            max_consecutive_collapse_rounds_observed: max_streak,
            peak_internal_selfplay_win_rate_bps: peak_win_bps,
            cohort_verdicts,
        });
    }

    Ok(SelfPlayPretrainingReport {
        experiment_id: spec.experiment_id.clone(),
        execution_mode: spec.execution_mode.clone(),
        primary_paper_status: spec.primary_paper_status.clone(),
        upstream_claims_non_gating: spec.upstream_claims_non_gating,
        split_isolation_verified: true,
        human_baseline_arm_id: human_arm.arm_id.clone(),
        held_out_cohort_count: spec.held_out_cohorts.len(),
        arms: arm_reports,
    })
}

fn parse_str_array(obj: &JsonObject, key: &str, what: &str) -> Result<Vec<String>, String> {
    let arr = req_array(obj, key, what)?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, v) in arr.iter().enumerate() {
        match v {
            JsonValue::String(s) => out.push(s.clone()),
            _ => return Err(format!("{what}.{key}[{i}] must be a string")),
        }
    }
    Ok(out)
}

fn parse_cost(obj: &JsonObject, what: &str) -> Result<CostMeasurement, String> {
    reject_unknown_keys(obj, &["amount", "status", "unit", "attribution"], what)?;
    let m = CostMeasurement {
        amount: opt_u64(obj, "amount", what)?,
        status: CostStatus::parse(&req_str(obj, "status", what)?)?,
        unit: req_str(obj, "unit", what)?,
        attribution: req_str(obj, "attribution", what)?,
    };
    m.validate(what)?;
    Ok(m)
}

pub fn parse_selfplay_pretraining_json(input: &str) -> Result<SelfPlayPretrainingSpec, String> {
    let root = parse_json(input)?;
    let obj = as_object(&root, "selfplay_pretraining")?;
    reject_unknown_keys(
        obj,
        &[
            "schema",
            "experiment_id",
            "execution_mode",
            "source_bookmark_url",
            "primary_paper_status",
            "upstream_claims_non_gating",
            "budgets",
            "held_out_cohorts",
            "arms",
        ],
        "selfplay_pretraining",
    )?;
    let schema = req_str(obj, "schema", "selfplay_pretraining")?;
    if schema != SELFPLAY_PRETRAINING_INPUT_SCHEMA {
        return Err(format!(
            "unsupported schema {schema:?}; expected {SELFPLAY_PRETRAINING_INPUT_SCHEMA:?}"
        ));
    }

    let b = req_object(obj, "budgets", "selfplay_pretraining")?;
    reject_unknown_keys(
        b,
        &[
            "matched_total_budget_units",
            "min_gain_bps",
            "min_unique_program_ratio_bps",
            "max_trivial_rate_bps",
            "min_novelty_rate_bps",
            "max_consecutive_collapse_rounds",
        ],
        "budgets",
    )?;
    let budgets = SelfPlayBudgetsAndThresholds {
        matched_total_budget_units: req_u64(b, "matched_total_budget_units", "budgets")?,
        min_gain_bps: req_u64(b, "min_gain_bps", "budgets")?,
        min_unique_program_ratio_bps: req_u64(b, "min_unique_program_ratio_bps", "budgets")?,
        max_trivial_rate_bps: req_u64(b, "max_trivial_rate_bps", "budgets")?,
        min_novelty_rate_bps: req_u64(b, "min_novelty_rate_bps", "budgets")?,
        max_consecutive_collapse_rounds: req_u64(b, "max_consecutive_collapse_rounds", "budgets")?
            as usize,
    };

    let mut held_out_cohorts = Vec::new();
    for (i, item) in req_array(obj, "held_out_cohorts", "selfplay_pretraining")?
        .iter()
        .enumerate()
    {
        let label = format!("held_out_cohorts[{i}]");
        let c = as_object(item, &label)?;
        reject_unknown_keys(
            c,
            &[
                "cohort_id",
                "domain",
                "held_out_content_sha256s",
                "held_out_families",
            ],
            &label,
        )?;
        held_out_cohorts.push(ExternalHeldOutCohort {
            cohort_id: req_str(c, "cohort_id", &label)?,
            domain: req_str(c, "domain", &label)?,
            held_out_content_sha256s: parse_str_array(c, "held_out_content_sha256s", &label)?,
            held_out_families: parse_str_array(c, "held_out_families", &label)?,
        });
    }

    let mut arms = Vec::new();
    for (i, item) in req_array(obj, "arms", "selfplay_pretraining")?
        .iter()
        .enumerate()
    {
        let label = format!("arms[{i}]");
        let a = as_object(item, &label)?;
        reject_unknown_keys(
            a,
            &[
                "arm_id",
                "kind",
                "generated_or_seed_sha256s",
                "generated_or_seed_families",
                "funnel",
                "costs",
                "rounds",
                "held_out_outcomes",
            ],
            &label,
        )?;
        let f = req_object(a, "funnel", &label)?;
        reject_unknown_keys(
            f,
            &[
                "attempted_programs",
                "non_halting_or_timeout",
                "syntax_or_runtime_invalid",
                "trivial_constant_output",
                "duplicate_program_or_trace",
                "verified_unique_usable",
                "selected_for_training",
            ],
            &format!("{label}.funnel"),
        )?;
        let funnel = ProgramFunnelCounts {
            attempted_programs: req_u64(f, "attempted_programs", &format!("{label}.funnel"))?,
            non_halting_or_timeout: req_u64(
                f,
                "non_halting_or_timeout",
                &format!("{label}.funnel"),
            )?,
            syntax_or_runtime_invalid: req_u64(
                f,
                "syntax_or_runtime_invalid",
                &format!("{label}.funnel"),
            )?,
            trivial_constant_output: req_u64(
                f,
                "trivial_constant_output",
                &format!("{label}.funnel"),
            )?,
            duplicate_program_or_trace: req_u64(
                f,
                "duplicate_program_or_trace",
                &format!("{label}.funnel"),
            )?,
            verified_unique_usable: req_u64(
                f,
                "verified_unique_usable",
                &format!("{label}.funnel"),
            )?,
            selected_for_training: req_u64(f, "selected_for_training", &format!("{label}.funnel"))?,
        };

        let c_obj = req_object(a, "costs", &label)?;
        reject_unknown_keys(
            c_obj,
            &[
                "acquisition",
                "generation",
                "labeling",
                "filtering",
                "training",
                "evaluation",
            ],
            &format!("{label}.costs"),
        )?;
        let costs = SelfPlaySixDimCosts {
            acquisition: parse_cost(
                req_object(c_obj, "acquisition", &format!("{label}.costs"))?,
                &format!("{label}.costs.acquisition"),
            )?,
            generation: parse_cost(
                req_object(c_obj, "generation", &format!("{label}.costs"))?,
                &format!("{label}.costs.generation"),
            )?,
            labeling: parse_cost(
                req_object(c_obj, "labeling", &format!("{label}.costs"))?,
                &format!("{label}.costs.labeling"),
            )?,
            filtering: parse_cost(
                req_object(c_obj, "filtering", &format!("{label}.costs"))?,
                &format!("{label}.costs.filtering"),
            )?,
            training: parse_cost(
                req_object(c_obj, "training", &format!("{label}.costs"))?,
                &format!("{label}.costs.training"),
            )?,
            evaluation: parse_cost(
                req_object(c_obj, "evaluation", &format!("{label}.costs"))?,
                &format!("{label}.costs.evaluation"),
            )?,
        };

        let mut rounds = Vec::new();
        for (j, rv) in req_array(a, "rounds", &label)?.iter().enumerate() {
            let rl = format!("{label}.rounds[{j}]");
            let r = as_object(rv, &rl)?;
            reject_unknown_keys(
                r,
                &[
                    "round_index",
                    "generated_count",
                    "unique_canonical_programs",
                    "unique_output_signatures",
                    "novelty_rate_bps",
                    "entropy_proxy_bps",
                    "trivial_rate_bps",
                    "self_play_win_rate_bps",
                ],
                &rl,
            )?;
            rounds.push(SelfPlayRoundTelemetry {
                round_index: req_u64(r, "round_index", &rl)?,
                generated_count: req_u64(r, "generated_count", &rl)?,
                unique_canonical_programs: req_u64(r, "unique_canonical_programs", &rl)?,
                unique_output_signatures: req_u64(r, "unique_output_signatures", &rl)?,
                novelty_rate_bps: req_u64(r, "novelty_rate_bps", &rl)?,
                entropy_proxy_bps: req_u64(r, "entropy_proxy_bps", &rl)?,
                trivial_rate_bps: req_u64(r, "trivial_rate_bps", &rl)?,
                self_play_win_rate_bps: req_u64(r, "self_play_win_rate_bps", &rl)?,
            });
        }

        let mut held_out_outcomes = Vec::new();
        for (j, ov) in req_array(a, "held_out_outcomes", &label)?
            .iter()
            .enumerate()
        {
            let ol = format!("{label}.held_out_outcomes[{j}]");
            let o = as_object(ov, &ol)?;
            reject_unknown_keys(
                o,
                &[
                    "cohort_id",
                    "planned",
                    "passed",
                    "failed",
                    "timeouts",
                    "unverified_unknown",
                    "missing",
                ],
                &ol,
            )?;
            held_out_outcomes.push(SelfPlayHeldOutOutcome {
                cohort_id: req_str(o, "cohort_id", &ol)?,
                planned: req_u64(o, "planned", &ol)?,
                passed: req_u64(o, "passed", &ol)?,
                failed: req_u64(o, "failed", &ol)?,
                timeouts: req_u64(o, "timeouts", &ol)?,
                unverified_unknown: req_u64(o, "unverified_unknown", &ol)?,
                missing: req_u64(o, "missing", &ol)?,
            });
        }

        arms.push(SelfPlayArmSpec {
            arm_id: req_str(a, "arm_id", &label)?,
            kind: SelfPlayArmKind::parse(&req_str(a, "kind", &label)?)?,
            generated_or_seed_sha256s: parse_str_array(a, "generated_or_seed_sha256s", &label)?,
            generated_or_seed_families: parse_str_array(a, "generated_or_seed_families", &label)?,
            funnel,
            costs,
            rounds,
            held_out_outcomes,
        });
    }

    let spec = SelfPlayPretrainingSpec {
        experiment_id: req_str(obj, "experiment_id", "selfplay_pretraining")?,
        execution_mode: req_str(obj, "execution_mode", "selfplay_pretraining")?,
        source_bookmark_url: req_str(obj, "source_bookmark_url", "selfplay_pretraining")?,
        primary_paper_status: req_str(obj, "primary_paper_status", "selfplay_pretraining")?,
        upstream_claims_non_gating: req_bool(
            obj,
            "upstream_claims_non_gating",
            "selfplay_pretraining",
        )?,
        budgets,
        held_out_cohorts,
        arms,
    };
    validate_selfplay_spec(&spec)?;
    Ok(spec)
}

fn cost_json(m: &CostMeasurement) -> String {
    format!(
        "{{\"amount\":{},\"status\":{},\"unit\":{},\"attribution\":{}}}",
        fmt_opt_u64(m.amount),
        quoted(m.status.name()),
        quoted(&m.unit),
        quoted(&m.attribution)
    )
}

fn str_arr_json(items: &[String]) -> String {
    format!(
        "[{}]",
        items
            .iter()
            .map(|s| quoted(s))
            .collect::<Vec<_>>()
            .join(",")
    )
}

pub fn selfplay_pretraining_input_json(spec: &SelfPlayPretrainingSpec) -> String {
    let cohorts: Vec<String> = spec
        .held_out_cohorts
        .iter()
        .map(|c| {
            format!(
                "{{\"cohort_id\":{},\"domain\":{},\"held_out_content_sha256s\":{},\"held_out_families\":{}}}",
                quoted(&c.cohort_id),
                quoted(&c.domain),
                str_arr_json(&c.held_out_content_sha256s),
                str_arr_json(&c.held_out_families)
            )
        })
        .collect();
    let arms: Vec<String> = spec
        .arms
        .iter()
        .map(|a| {
            let rounds: Vec<String> = a
                .rounds
                .iter()
                .map(|r| {
                    format!(
                        "{{\"round_index\":{},\"generated_count\":{},\"unique_canonical_programs\":{},\"unique_output_signatures\":{},\"novelty_rate_bps\":{},\"entropy_proxy_bps\":{},\"trivial_rate_bps\":{},\"self_play_win_rate_bps\":{}}}",
                        r.round_index,
                        r.generated_count,
                        r.unique_canonical_programs,
                        r.unique_output_signatures,
                        r.novelty_rate_bps,
                        r.entropy_proxy_bps,
                        r.trivial_rate_bps,
                        r.self_play_win_rate_bps
                    )
                })
                .collect();
            let outcomes: Vec<String> = a
                .held_out_outcomes
                .iter()
                .map(|o| {
                    format!(
                        "{{\"cohort_id\":{},\"planned\":{},\"passed\":{},\"failed\":{},\"timeouts\":{},\"unverified_unknown\":{},\"missing\":{}}}",
                        quoted(&o.cohort_id),
                        o.planned,
                        o.passed,
                        o.failed,
                        o.timeouts,
                        o.unverified_unknown,
                        o.missing
                    )
                })
                .collect();
            format!(
                "{{\"arm_id\":{},\"kind\":{},\"generated_or_seed_sha256s\":{},\"generated_or_seed_families\":{},\"funnel\":{{\"attempted_programs\":{},\"non_halting_or_timeout\":{},\"syntax_or_runtime_invalid\":{},\"trivial_constant_output\":{},\"duplicate_program_or_trace\":{},\"verified_unique_usable\":{},\"selected_for_training\":{}}},\"costs\":{{\"acquisition\":{},\"generation\":{},\"labeling\":{},\"filtering\":{},\"training\":{},\"evaluation\":{}}},\"rounds\":[{}],\"held_out_outcomes\":[{}]}}",
                quoted(&a.arm_id),
                quoted(a.kind.name()),
                str_arr_json(&a.generated_or_seed_sha256s),
                str_arr_json(&a.generated_or_seed_families),
                a.funnel.attempted_programs,
                a.funnel.non_halting_or_timeout,
                a.funnel.syntax_or_runtime_invalid,
                a.funnel.trivial_constant_output,
                a.funnel.duplicate_program_or_trace,
                a.funnel.verified_unique_usable,
                a.funnel.selected_for_training,
                cost_json(&a.costs.acquisition),
                cost_json(&a.costs.generation),
                cost_json(&a.costs.labeling),
                cost_json(&a.costs.filtering),
                cost_json(&a.costs.training),
                cost_json(&a.costs.evaluation),
                rounds.join(","),
                outcomes.join(",")
            )
        })
        .collect();
    let b = &spec.budgets;
    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"execution_mode\":{},\"source_bookmark_url\":{},\"primary_paper_status\":{},\"upstream_claims_non_gating\":{},\"budgets\":{{\"matched_total_budget_units\":{},\"min_gain_bps\":{},\"min_unique_program_ratio_bps\":{},\"max_trivial_rate_bps\":{},\"min_novelty_rate_bps\":{},\"max_consecutive_collapse_rounds\":{}}},\"held_out_cohorts\":[{}],\"arms\":[{}]}}\n",
        quoted(SELFPLAY_PRETRAINING_INPUT_SCHEMA),
        quoted(&spec.experiment_id),
        quoted(&spec.execution_mode),
        quoted(&spec.source_bookmark_url),
        quoted(&spec.primary_paper_status),
        spec.upstream_claims_non_gating,
        b.matched_total_budget_units,
        b.min_gain_bps,
        b.min_unique_program_ratio_bps,
        b.max_trivial_rate_bps,
        b.min_novelty_rate_bps,
        b.max_consecutive_collapse_rounds,
        cohorts.join(",\n"),
        arms.join(",\n")
    )
}

pub fn selfplay_pretraining_results_json(report: &SelfPlayPretrainingReport) -> String {
    let arms: Vec<String> = report
        .arms
        .iter()
        .map(|a| {
            let cvs: Vec<String> = a
                .cohort_verdicts
                .iter()
                .map(|cv| {
                    format!(
                        "{{\"cohort_id\":{},\"planned\":{},\"passed\":{},\"failed\":{},\"timeouts\":{},\"unverified_unknown\":{},\"missing\":{},\"pass_rate_bps\":{},\"delta_vs_human_baseline_bps\":{},\"verdict\":{}}}",
                        quoted(&cv.cohort_id),
                        cv.planned,
                        cv.passed,
                        cv.failed,
                        cv.timeouts,
                        cv.unverified_unknown,
                        cv.missing,
                        cv.pass_rate_bps,
                        fmt_opt_i64(Some(cv.delta_vs_human_baseline_bps)),
                        quoted(cv.verdict.name())
                    )
                })
                .collect();
            format!(
                "{{\"arm_id\":{},\"kind\":{},\"pre_eval_complete\":{},\"all_costs_complete\":{},\"pre_eval_known_floor_units\":{},\"exact_total_all_six_units\":{},\"budget_within_ceiling\":{},\"usable_yield_bps\":{},\"wasted_rollout_count\":{},\"cost_per_usable_experience\":{},\"cost_per_heldout_pass\":{},\"collapse_status\":{},\"collapse_flagged_rounds\":{},\"max_consecutive_collapse_rounds_observed\":{},\"peak_internal_selfplay_win_rate_bps\":{},\"cohort_verdicts\":[{}]}}",
                quoted(&a.arm_id),
                quoted(a.kind.name()),
                a.pre_eval_complete,
                a.all_costs_complete,
                a.pre_eval_known_floor_units,
                fmt_opt_u64(a.exact_total_all_six_units),
                a.budget_within_ceiling,
                a.usable_yield_bps,
                a.wasted_rollout_count,
                fmt_opt_u64(a.cost_per_usable_experience),
                fmt_opt_u64(a.cost_per_heldout_pass),
                quoted(a.collapse_status.name()),
                a.collapse_flagged_rounds,
                a.max_consecutive_collapse_rounds_observed,
                a.peak_internal_selfplay_win_rate_bps,
                cvs.join(",")
            )
        })
        .collect();
    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"execution_mode\":{},\"package_version\":{},\"primary_paper_status\":{},\"upstream_claims_non_gating\":{},\"split_isolation_verified\":{},\"human_baseline_arm_id\":{},\"held_out_cohort_count\":{},\"arms\":[{}]}}\n",
        quoted(SELFPLAY_PRETRAINING_REPORT_SCHEMA),
        quoted(&report.experiment_id),
        quoted(&report.execution_mode),
        quoted(env!("CARGO_PKG_VERSION")),
        quoted(&report.primary_paper_status),
        report.upstream_claims_non_gating,
        report.split_isolation_verified,
        quoted(&report.human_baseline_arm_id),
        report.held_out_cohort_count,
        arms.join(",\n")
    )
}

pub fn selfplay_pretraining_summary_markdown(report: &SelfPlayPretrainingReport) -> String {
    let mut text = format!(
        "# Data Lab self-play pretraining from zero data evaluation (`#10`)\n\nExperiment `{}` (`execution_mode`: `{}`). Source status: `{}` (non-gating). Split isolation verified against {} disjoint external held-out cohorts. Human-curated baseline: `{}`.\n\n## Generation funnel, `#3` costs, and collapse diagnostics\n\n| Arm | Kind | Pre-Eval Cost | Exact All-6 | Usable Yield (bps) | Wasted Rollouts | Cost/Usable | Collapse | Peak Internal Win (bps) |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n",
        report.experiment_id,
        report.execution_mode,
        report.primary_paper_status,
        report.held_out_cohort_count,
        report.human_baseline_arm_id
    );
    for a in &report.arms {
        let pre_eval_str = if a.pre_eval_complete {
            a.pre_eval_known_floor_units.to_string()
        } else {
            format!(">={} (unknown)", a.pre_eval_known_floor_units)
        };
        let all6 = a
            .exact_total_all_six_units
            .map_or_else(|| "unknown".into(), |v| v.to_string());
        let cpu = a
            .cost_per_usable_experience
            .map_or_else(|| "null".into(), |v| v.to_string());
        writeln!(
            text,
            "| {} | {} | {} | {} | {} | {} | {} | `{}` | {} |",
            a.arm_id,
            a.kind.name(),
            pre_eval_str,
            all6,
            a.usable_yield_bps,
            a.wasted_rollout_count,
            cpu,
            a.collapse_status.name(),
            a.peak_internal_selfplay_win_rate_bps
        )
        .expect("String write");
    }
    text.push_str("\n## Disjoint external held-out cohort outcomes\n\n| Arm | Cohort | Passed/Planned | Rate (bps) | Delta vs Human (bps) | Verdict |\n| --- | --- | --- | --- | --- | --- |\n");
    for a in &report.arms {
        for cv in &a.cohort_verdicts {
            writeln!(
                text,
                "| {} | {} | {}/{} | {} | {} | `{}` |",
                a.arm_id,
                cv.cohort_id,
                cv.passed,
                cv.planned,
                cv.pass_rate_bps,
                cv.delta_vs_human_baseline_bps,
                cv.verdict.name()
            )
            .expect("String write");
        }
    }
    text.push_str("\nScope boundary: built-in `authored_contract_fixture` verifies Data Lab's `#10` generation-cost and collapse-detection harness offline in pure Rust. Zero-data UTM self-play claims are speculative post-only related work; no UTM pretraining or learner execution ran in Data Lab.\n");
    text
}
