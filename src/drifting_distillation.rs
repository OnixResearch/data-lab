//! Pure, bounded evaluation harness for dataset distillation via drifting /
//! distributional matching versus selection-based curation under matched
//! compute and storage budgets (`#8`, building on `#2` and `#4`).
//!
//! No image classification, GPU optimization, or external training runs here.
//! Tests synthesized versus selected data contracts: enforces transitive
//! content/family split isolation across source pools and drifting target
//! statistics, accounts for compute (acquisition, synthesis/distillation,
//! filtering/selection, learner training, evaluation) and storage bytes with
//! `unknown != 0`, retains coverage, compression, drift-gap, and synthesis
//! failure metrics separately from independently checked held-out outcomes
//! across `>= 2` cohorts, and frames upstream ImageNet/10-images-per-class
//! claims strictly as unverified non-gating related work.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;

use crate::cost_accounting::{CostMeasurement, CostStatus};
use crate::json::{
    as_object, fmt_opt_i64, fmt_opt_u64, opt_u64, parse_json, quoted, reject_unknown_keys,
    req_array, req_bool, req_object, req_str, req_u64, JsonObject, JsonValue,
};
use crate::rsi_splits::is_sha256_hex;

pub const DRIFTING_DISTILLATION_INPUT_SCHEMA: &str = "data-lab.drifting-distillation-input.v1";
pub const DRIFTING_DISTILLATION_REPORT_SCHEMA: &str = "data-lab.drifting-distillation.v1";

pub const MAX_SOURCE_RECORDS: usize = 256;
pub const MAX_ARMS: usize = 8;
pub const MAX_COHORTS: usize = 8;
pub const MAX_FIELD_BYTES: usize = 256;

fn bounded(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_FIELD_BYTES
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DistillationSplit {
    Train,
    Validation,
    Test,
}

impl DistillationSplit {
    pub fn name(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Validation => "validation",
            Self::Test => "test",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "train" => Ok(Self::Train),
            "validation" => Ok(Self::Validation),
            "test" => Ok(Self::Test),
            _ => Err(format!("invalid split {value:?}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DistillationArmKind {
    SelectionInputOrder,
    SelectionDomainBalanced,
    DistillationDriftingSynthetic,
    DistillationDiagnosticIncompleteCost,
}

impl DistillationArmKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::SelectionInputOrder => "selection_input_order",
            Self::SelectionDomainBalanced => "selection_domain_balanced",
            Self::DistillationDriftingSynthetic => "distillation_drifting_synthetic",
            Self::DistillationDiagnosticIncompleteCost => "distillation_diagnostic_incomplete_cost",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "selection_input_order" => Ok(Self::SelectionInputOrder),
            "selection_domain_balanced" => Ok(Self::SelectionDomainBalanced),
            "distillation_drifting_synthetic" => Ok(Self::DistillationDriftingSynthetic),
            "distillation_diagnostic_incomplete_cost" => {
                Ok(Self::DistillationDiagnosticIncompleteCost)
            }
            _ => Err(format!("invalid distillation arm kind {value:?}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DistillationVerdict {
    Gain,
    Regression,
    Inconclusive,
    InconclusiveIncompleteCost,
    InconclusiveBudgetExceeded,
    InconclusiveSynthesisFailure,
}

impl DistillationVerdict {
    pub fn name(self) -> &'static str {
        match self {
            Self::Gain => "gain",
            Self::Regression => "regression",
            Self::Inconclusive => "inconclusive",
            Self::InconclusiveIncompleteCost => "inconclusive_incomplete_cost",
            Self::InconclusiveBudgetExceeded => "inconclusive_budget_exceeded",
            Self::InconclusiveSynthesisFailure => "inconclusive_synthesis_failure",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceCorpusItem {
    pub record_id: String,
    pub domain_or_class: String,
    pub family: String,
    pub content_sha256: String,
    pub split: DistillationSplit,
    pub byte_size: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchedDistillationBudgets {
    pub compute_budget_units: u64,
    pub storage_budget_bytes: u64,
    pub evaluation_budget_units: u64,
    pub min_gain_bps: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DistillationCosts {
    pub acquisition: CostMeasurement,
    pub synthesis_distillation: CostMeasurement,
    pub filtering_selection: CostMeasurement,
    pub learner_training: CostMeasurement,
    pub evaluation: CostMeasurement,
}

impl DistillationCosts {
    fn compute_items(&self) -> [(&'static str, &CostMeasurement); 4] {
        [
            ("acquisition", &self.acquisition),
            ("synthesis_distillation", &self.synthesis_distillation),
            ("filtering_selection", &self.filtering_selection),
            ("learner_training", &self.learner_training),
        ]
    }

    pub fn validate(&self, what: &str) -> Result<(), String> {
        let mut floor: u64 = 0;
        for (name, m) in self.compute_items() {
            m.validate(&format!("{what}.{name}"))?;
            if let Some(v) = m.amount {
                floor = floor
                    .checked_add(v)
                    .ok_or_else(|| format!("{what} compute cost sum overflow"))?;
            }
        }
        self.evaluation.validate(&format!("{what}.evaluation"))
    }

    pub fn compute_complete(&self) -> bool {
        self.compute_items()
            .into_iter()
            .all(|(_, m)| m.status != CostStatus::Unknown)
    }

    pub fn all_complete(&self) -> bool {
        self.compute_complete() && self.evaluation.status != CostStatus::Unknown
    }

    pub fn compute_known_floor(&self) -> u64 {
        self.compute_items()
            .into_iter()
            .filter_map(|(_, m)| m.amount)
            .try_fold(0u64, u64::checked_add)
            .expect("validated compute cost sum")
    }

    pub fn exact_compute_total(&self) -> Option<u64> {
        if self.compute_complete() {
            Some(self.compute_known_floor())
        } else {
            None
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DistillationFailureCounts {
    pub synthesis_diverged: u64,
    pub mode_collapsed: u64,
    pub nan_or_invalid_sample: u64,
    pub budget_exceeded_skipped: u64,
    pub quarantined_contaminated: u64,
    pub timeout_or_eval_failure: u64,
}

impl DistillationFailureCounts {
    pub fn total_synthesis_failures(&self) -> u64 {
        self.synthesis_diverged + self.mode_collapsed + self.nan_or_invalid_sample
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DistillationIntermediateMetrics {
    pub retained_sample_count: u64,
    pub covered_classes: u64,
    pub total_eligible_classes: u64,
    pub storage_bytes_used: u64,
    pub drift_gap_bps: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DistillationCohortOutcome {
    pub cohort_id: String,
    pub transfer_regime: String,
    pub planned: u64,
    pub passed: u64,
    pub failed: u64,
    pub timeouts: u64,
    pub unverified_unknown: u64,
    pub missing: u64,
}

impl DistillationCohortOutcome {
    pub fn pass_rate_bps(&self) -> u64 {
        if self.planned == 0 {
            0
        } else {
            (self.passed * 10_000) / self.planned
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DistillationArmSpec {
    pub arm_id: String,
    pub kind: DistillationArmKind,
    pub reference_content_sha256s: Vec<String>,
    pub reference_families: Vec<String>,
    pub costs: DistillationCosts,
    pub intermediate: DistillationIntermediateMetrics,
    pub failures: DistillationFailureCounts,
    pub cohort_outcomes: Vec<DistillationCohortOutcome>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriftingDistillationSpec {
    pub experiment_id: String,
    pub execution_mode: String,
    pub upstream_bookmark_url: String,
    pub upstream_author_thread_url: String,
    pub upstream_claims_non_gating: bool,
    pub budgets: MatchedDistillationBudgets,
    pub source_records: Vec<SourceCorpusItem>,
    pub arms: Vec<DistillationArmSpec>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CohortVerdictReport {
    pub cohort_id: String,
    pub transfer_regime: String,
    pub planned: u64,
    pub passed: u64,
    pub failed: u64,
    pub timeouts: u64,
    pub unverified_unknown: u64,
    pub missing: u64,
    pub pass_rate_bps: u64,
    pub delta_vs_baseline_bps: i64,
    pub verdict: DistillationVerdict,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DistillationArmReport {
    pub arm_id: String,
    pub kind: DistillationArmKind,
    pub compute_complete: bool,
    pub all_costs_complete: bool,
    pub compute_known_floor_units: u64,
    pub exact_compute_units: Option<u64>,
    pub evaluation_cost_units: Option<u64>,
    pub storage_bytes_used: u64,
    pub compression_ratio_x100: u64,
    pub compute_within_ceiling: bool,
    pub storage_within_ceiling: bool,
    pub evaluation_within_ceiling: bool,
    pub coverage_bps: u64,
    pub drift_gap_bps: u64,
    pub retained_sample_count: u64,
    pub failures: DistillationFailureCounts,
    pub cohort_verdicts: Vec<CohortVerdictReport>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriftingDistillationReport {
    pub experiment_id: String,
    pub execution_mode: String,
    pub upstream_claims_non_gating: bool,
    pub total_source_records: usize,
    pub eligible_train_records: usize,
    pub quarantined_train_records: usize,
    pub held_out_records: usize,
    pub total_eligible_source_bytes: u64,
    pub split_isolation_verified: bool,
    pub baseline_arm_id: String,
    pub arms: Vec<DistillationArmReport>,
}

fn dsu_root(parents: &[usize], mut idx: usize) -> usize {
    while parents[idx] != idx {
        idx = parents[idx];
    }
    idx
}

pub fn validate_drifting_distillation_spec(
    spec: &DriftingDistillationSpec,
) -> Result<(usize, usize, usize, u64), String> {
    if !bounded(&spec.experiment_id)
        || !matches!(
            spec.execution_mode.as_str(),
            "authored_contract_fixture" | "external_owner_receipt"
        )
        || !bounded(&spec.upstream_bookmark_url)
        || !bounded(&spec.upstream_author_thread_url)
    {
        return Err("invalid drifting distillation header fields".into());
    }
    if !spec.upstream_claims_non_gating {
        return Err(
            "upstream_claims_non_gating must be true (author claims cannot act as lab acceptance thresholds)"
                .into(),
        );
    }
    if spec.budgets.compute_budget_units == 0
        || spec.budgets.storage_budget_bytes == 0
        || spec.budgets.evaluation_budget_units == 0
    {
        return Err(
            "compute_budget_units, storage_budget_bytes, and evaluation_budget_units must be positive"
                .into(),
        );
    }
    if spec.budgets.min_gain_bps > 10_000 {
        return Err("budgets.min_gain_bps must be <= 10000".into());
    }
    if spec.source_records.is_empty() || spec.source_records.len() > MAX_SOURCE_RECORDS {
        return Err(format!(
            "source_records must contain 1..={MAX_SOURCE_RECORDS} records"
        ));
    }

    let mut rec_ids = BTreeSet::new();
    for r in &spec.source_records {
        if !bounded(&r.record_id)
            || !rec_ids.insert(r.record_id.as_str())
            || !bounded(&r.domain_or_class)
            || !bounded(&r.family)
            || !is_sha256_hex(&r.content_sha256)
            || r.byte_size == 0
        {
            return Err(format!("invalid source record {:?}", r.record_id));
        }
    }

    // Transitive split quarantine across family and content_sha256.
    let n = spec.source_records.len();
    let mut parents: Vec<usize> = (0..n).collect();
    for i in 0..n {
        for j in 0..i {
            if spec.source_records[i].family == spec.source_records[j].family
                || spec.source_records[i].content_sha256 == spec.source_records[j].content_sha256
            {
                let a = dsu_root(&parents, i);
                let b = dsu_root(&parents, j);
                parents[a.max(b)] = a.min(b);
            }
        }
    }
    let held_out_comps: BTreeSet<usize> = spec
        .source_records
        .iter()
        .enumerate()
        .filter(|(_, r)| r.split != DistillationSplit::Train)
        .map(|(i, _)| dsu_root(&parents, i))
        .collect();

    let mut protected_hashes = BTreeSet::new();
    let mut protected_families = BTreeSet::new();
    let mut eligible_train = 0usize;
    let mut quarantined_train = 0usize;
    let mut held_out = 0usize;
    let mut eligible_bytes = 0u64;

    for (i, r) in spec.source_records.iter().enumerate() {
        let comp = dsu_root(&parents, i);
        if r.split != DistillationSplit::Train {
            held_out += 1;
            protected_hashes.insert(r.content_sha256.as_str());
            protected_families.insert(r.family.as_str());
        } else if held_out_comps.contains(&comp) {
            quarantined_train += 1;
            protected_hashes.insert(r.content_sha256.as_str());
            protected_families.insert(r.family.as_str());
        } else {
            eligible_train += 1;
            eligible_bytes = eligible_bytes
                .checked_add(r.byte_size)
                .ok_or_else(|| "eligible source byte_size sum overflow".to_string())?;
        }
    }
    if held_out == 0 || eligible_train == 0 {
        return Err("source_records must include both eligible train and held-out records".into());
    }

    if spec.arms.len() < 2 || spec.arms.len() > MAX_ARMS {
        return Err(format!("arms must contain 2..={MAX_ARMS} arms"));
    }
    let mut arm_ids = BTreeSet::new();
    let mut has_selection = false;
    let mut has_distillation = false;
    let mut expected_cohorts: Option<Vec<String>> = None;

    for arm in &spec.arms {
        if !bounded(&arm.arm_id) || !arm_ids.insert(arm.arm_id.as_str()) {
            return Err(format!("invalid or duplicate arm_id {:?}", arm.arm_id));
        }
        arm.costs.validate(&format!("arm.{}.costs", arm.arm_id))?;
        if matches!(
            arm.kind,
            DistillationArmKind::SelectionInputOrder | DistillationArmKind::SelectionDomainBalanced
        ) {
            has_selection = true;
        }
        if arm.kind == DistillationArmKind::DistillationDriftingSynthetic {
            has_distillation = true;
        }
        if arm.reference_content_sha256s.len() > MAX_SOURCE_RECORDS
            || arm.reference_families.len() > MAX_SOURCE_RECORDS
        {
            return Err(format!(
                "arm {:?} reference lists exceed MAX_SOURCE_RECORDS ({MAX_SOURCE_RECORDS})",
                arm.arm_id
            ));
        }
        for h in &arm.reference_content_sha256s {
            if !is_sha256_hex(h) {
                return Err(format!(
                    "arm {:?} has invalid reference_content_sha256 {h:?}",
                    arm.arm_id
                ));
            }
            if protected_hashes.contains(h.as_str()) {
                return Err(format!(
                    "split isolation violation: arm {:?} reference set contains protected/held-out content hash {h}",
                    arm.arm_id
                ));
            }
        }
        for fam in &arm.reference_families {
            if protected_families.contains(fam.as_str()) {
                return Err(format!(
                    "split isolation violation: arm {:?} reference set contains protected/held-out family {fam:?}",
                    arm.arm_id
                ));
            }
        }
        if arm.intermediate.covered_classes > arm.intermediate.total_eligible_classes
            || arm.intermediate.total_eligible_classes == 0
            || arm.intermediate.drift_gap_bps > 10_000
        {
            return Err(format!(
                "arm {:?} has invalid covered_classes/total_eligible_classes or drift_gap_bps > 10000",
                arm.arm_id
            ));
        }
        if arm.cohort_outcomes.len() < 2 || arm.cohort_outcomes.len() > MAX_COHORTS {
            return Err(format!(
                "arm {:?} must report 2..={MAX_COHORTS} distinct held-out cohorts",
                arm.arm_id
            ));
        }
        let mut c_ids = Vec::new();
        let mut c_set = BTreeSet::new();
        for co in &arm.cohort_outcomes {
            if !bounded(&co.cohort_id)
                || !c_set.insert(co.cohort_id.as_str())
                || !bounded(&co.transfer_regime)
            {
                return Err(format!(
                    "arm {:?} has invalid or duplicate cohort_id {:?}",
                    arm.arm_id, co.cohort_id
                ));
            }
            let sum = co
                .passed
                .checked_add(co.failed)
                .and_then(|v| v.checked_add(co.timeouts))
                .and_then(|v| v.checked_add(co.unverified_unknown))
                .and_then(|v| v.checked_add(co.missing))
                .ok_or_else(|| {
                    format!(
                        "arm {:?} cohort {:?} outcome count overflow",
                        arm.arm_id, co.cohort_id
                    )
                })?;
            if co.planned == 0 || sum != co.planned {
                return Err(format!(
                    "arm {:?} cohort {:?} outcome sum ({sum}) != planned ({})",
                    arm.arm_id, co.cohort_id, co.planned
                ));
            }
            c_ids.push(co.cohort_id.clone());
        }
        match &expected_cohorts {
            None => expected_cohorts = Some(c_ids),
            Some(prev) if prev != &c_ids => {
                return Err("all arms must evaluate the exact same ordered cohort_id list".into());
            }
            Some(_) => {}
        }
    }
    if !has_selection || !has_distillation {
        return Err(
            "drifting distillation evaluation requires at least one selection baseline and one distillation_drifting_synthetic arm"
                .into(),
        );
    }

    Ok((eligible_train, quarantined_train, held_out, eligible_bytes))
}

pub fn evaluate_drifting_distillation(
    spec: &DriftingDistillationSpec,
) -> Result<DriftingDistillationReport, String> {
    let (eligible_train, quarantined_train, held_out, eligible_bytes) =
        validate_drifting_distillation_spec(spec)?;

    let baseline_arm = spec
        .arms
        .iter()
        .find(|a| a.kind == DistillationArmKind::SelectionDomainBalanced)
        .or_else(|| {
            spec.arms
                .iter()
                .find(|a| a.kind == DistillationArmKind::SelectionInputOrder)
        })
        .expect("validated selection baseline");
    let baseline_rates: BTreeMap<&str, u64> = baseline_arm
        .cohort_outcomes
        .iter()
        .map(|c| (c.cohort_id.as_str(), c.pass_rate_bps()))
        .collect();

    let mut arm_reports = Vec::with_capacity(spec.arms.len());
    for arm in &spec.arms {
        let compute_complete = arm.costs.compute_complete();
        let all_costs_complete = arm.costs.all_complete();
        let compute_floor = arm.costs.compute_known_floor();
        let exact_compute = arm.costs.exact_compute_total();
        let eval_cost = arm.costs.evaluation.amount;
        // unknown != 0: incomplete costs cannot assert within-ceiling!
        let compute_within = compute_complete && compute_floor <= spec.budgets.compute_budget_units;
        let storage_within =
            arm.intermediate.storage_bytes_used <= spec.budgets.storage_budget_bytes;
        let eval_within = eval_cost.is_some_and(|v| v <= spec.budgets.evaluation_budget_units);
        let definite_budget_exceeded = compute_floor > spec.budgets.compute_budget_units
            || !storage_within
            || eval_cost.is_some_and(|v| v > spec.budgets.evaluation_budget_units);
        let compression_x100 = if arm.intermediate.storage_bytes_used == 0 {
            0
        } else {
            (eligible_bytes * 100) / arm.intermediate.storage_bytes_used
        };
        let coverage_bps =
            (arm.intermediate.covered_classes * 10_000) / arm.intermediate.total_eligible_classes;

        let mut cohort_verdicts = Vec::with_capacity(arm.cohort_outcomes.len());
        for co in &arm.cohort_outcomes {
            let rate = co.pass_rate_bps();
            let base_rate = baseline_rates[co.cohort_id.as_str()];
            let delta = (rate as i64) - (base_rate as i64);

            // Definite budget overflow takes precedence over incomplete cost!
            let verdict = if definite_budget_exceeded {
                DistillationVerdict::InconclusiveBudgetExceeded
            } else if !all_costs_complete {
                DistillationVerdict::InconclusiveIncompleteCost
            } else if !compute_within || !storage_within || !eval_within {
                DistillationVerdict::InconclusiveBudgetExceeded
            } else if arm.failures.total_synthesis_failures() > 0 && delta > 0 {
                DistillationVerdict::InconclusiveSynthesisFailure
            } else if co.missing > 0 || co.timeouts > 0 || co.unverified_unknown > 0 {
                DistillationVerdict::Inconclusive
            } else if delta >= spec.budgets.min_gain_bps as i64 {
                DistillationVerdict::Gain
            } else if delta <= -(spec.budgets.min_gain_bps as i64) {
                DistillationVerdict::Regression
            } else {
                DistillationVerdict::Inconclusive
            };

            cohort_verdicts.push(CohortVerdictReport {
                cohort_id: co.cohort_id.clone(),
                transfer_regime: co.transfer_regime.clone(),
                planned: co.planned,
                passed: co.passed,
                failed: co.failed,
                timeouts: co.timeouts,
                unverified_unknown: co.unverified_unknown,
                missing: co.missing,
                pass_rate_bps: rate,
                delta_vs_baseline_bps: delta,
                verdict,
            });
        }

        arm_reports.push(DistillationArmReport {
            arm_id: arm.arm_id.clone(),
            kind: arm.kind,
            compute_complete,
            all_costs_complete,
            compute_known_floor_units: compute_floor,
            exact_compute_units: exact_compute,
            evaluation_cost_units: eval_cost,
            storage_bytes_used: arm.intermediate.storage_bytes_used,
            compression_ratio_x100: compression_x100,
            compute_within_ceiling: compute_within,
            storage_within_ceiling: storage_within,
            evaluation_within_ceiling: eval_within,
            coverage_bps,
            drift_gap_bps: arm.intermediate.drift_gap_bps,
            retained_sample_count: arm.intermediate.retained_sample_count,
            failures: arm.failures.clone(),
            cohort_verdicts,
        });
    }

    Ok(DriftingDistillationReport {
        experiment_id: spec.experiment_id.clone(),
        execution_mode: spec.execution_mode.clone(),
        upstream_claims_non_gating: spec.upstream_claims_non_gating,
        total_source_records: spec.source_records.len(),
        eligible_train_records: eligible_train,
        quarantined_train_records: quarantined_train,
        held_out_records: held_out,
        total_eligible_source_bytes: eligible_bytes,
        split_isolation_verified: true,
        baseline_arm_id: baseline_arm.arm_id.clone(),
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

pub fn parse_drifting_distillation_json(input: &str) -> Result<DriftingDistillationSpec, String> {
    let root = parse_json(input)?;
    let obj = as_object(&root, "drifting_distillation")?;
    reject_unknown_keys(
        obj,
        &[
            "schema",
            "experiment_id",
            "execution_mode",
            "upstream_bookmark_url",
            "upstream_author_thread_url",
            "upstream_claims_non_gating",
            "budgets",
            "source_records",
            "arms",
        ],
        "drifting_distillation",
    )?;
    let schema = req_str(obj, "schema", "drifting_distillation")?;
    if schema != DRIFTING_DISTILLATION_INPUT_SCHEMA {
        return Err(format!(
            "unsupported schema {schema:?}; expected {DRIFTING_DISTILLATION_INPUT_SCHEMA:?}"
        ));
    }

    let b_obj = req_object(obj, "budgets", "drifting_distillation")?;
    reject_unknown_keys(
        b_obj,
        &[
            "compute_budget_units",
            "storage_budget_bytes",
            "evaluation_budget_units",
            "min_gain_bps",
        ],
        "budgets",
    )?;
    let budgets = MatchedDistillationBudgets {
        compute_budget_units: req_u64(b_obj, "compute_budget_units", "budgets")?,
        storage_budget_bytes: req_u64(b_obj, "storage_budget_bytes", "budgets")?,
        evaluation_budget_units: req_u64(b_obj, "evaluation_budget_units", "budgets")?,
        min_gain_bps: req_u64(b_obj, "min_gain_bps", "budgets")?,
    };

    let mut source_records = Vec::new();
    for (i, item) in req_array(obj, "source_records", "drifting_distillation")?
        .iter()
        .enumerate()
    {
        let label = format!("source_records[{i}]");
        let r = as_object(item, &label)?;
        reject_unknown_keys(
            r,
            &[
                "record_id",
                "domain_or_class",
                "family",
                "content_sha256",
                "split",
                "byte_size",
            ],
            &label,
        )?;
        source_records.push(SourceCorpusItem {
            record_id: req_str(r, "record_id", &label)?,
            domain_or_class: req_str(r, "domain_or_class", &label)?,
            family: req_str(r, "family", &label)?,
            content_sha256: req_str(r, "content_sha256", &label)?,
            split: DistillationSplit::parse(&req_str(r, "split", &label)?)?,
            byte_size: req_u64(r, "byte_size", &label)?,
        });
    }

    let mut arms = Vec::new();
    for (i, item) in req_array(obj, "arms", "drifting_distillation")?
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
                "reference_content_sha256s",
                "reference_families",
                "costs",
                "intermediate",
                "failures",
                "cohort_outcomes",
            ],
            &label,
        )?;
        let c_obj = req_object(a, "costs", &label)?;
        reject_unknown_keys(
            c_obj,
            &[
                "acquisition",
                "synthesis_distillation",
                "filtering_selection",
                "learner_training",
                "evaluation",
            ],
            &format!("{label}.costs"),
        )?;
        let costs = DistillationCosts {
            acquisition: parse_cost(
                req_object(c_obj, "acquisition", &format!("{label}.costs"))?,
                &format!("{label}.costs.acquisition"),
            )?,
            synthesis_distillation: parse_cost(
                req_object(c_obj, "synthesis_distillation", &format!("{label}.costs"))?,
                &format!("{label}.costs.synthesis_distillation"),
            )?,
            filtering_selection: parse_cost(
                req_object(c_obj, "filtering_selection", &format!("{label}.costs"))?,
                &format!("{label}.costs.filtering_selection"),
            )?,
            learner_training: parse_cost(
                req_object(c_obj, "learner_training", &format!("{label}.costs"))?,
                &format!("{label}.costs.learner_training"),
            )?,
            evaluation: parse_cost(
                req_object(c_obj, "evaluation", &format!("{label}.costs"))?,
                &format!("{label}.costs.evaluation"),
            )?,
        };
        let im_obj = req_object(a, "intermediate", &label)?;
        reject_unknown_keys(
            im_obj,
            &[
                "retained_sample_count",
                "covered_classes",
                "total_eligible_classes",
                "storage_bytes_used",
                "drift_gap_bps",
            ],
            &format!("{label}.intermediate"),
        )?;
        let intermediate = DistillationIntermediateMetrics {
            retained_sample_count: req_u64(
                im_obj,
                "retained_sample_count",
                &format!("{label}.intermediate"),
            )?,
            covered_classes: req_u64(im_obj, "covered_classes", &format!("{label}.intermediate"))?,
            total_eligible_classes: req_u64(
                im_obj,
                "total_eligible_classes",
                &format!("{label}.intermediate"),
            )?,
            storage_bytes_used: req_u64(
                im_obj,
                "storage_bytes_used",
                &format!("{label}.intermediate"),
            )?,
            drift_gap_bps: req_u64(im_obj, "drift_gap_bps", &format!("{label}.intermediate"))?,
        };
        let f_obj = req_object(a, "failures", &label)?;
        reject_unknown_keys(
            f_obj,
            &[
                "synthesis_diverged",
                "mode_collapsed",
                "nan_or_invalid_sample",
                "budget_exceeded_skipped",
                "quarantined_contaminated",
                "timeout_or_eval_failure",
            ],
            &format!("{label}.failures"),
        )?;
        let failures = DistillationFailureCounts {
            synthesis_diverged: req_u64(f_obj, "synthesis_diverged", &format!("{label}.failures"))?,
            mode_collapsed: req_u64(f_obj, "mode_collapsed", &format!("{label}.failures"))?,
            nan_or_invalid_sample: req_u64(
                f_obj,
                "nan_or_invalid_sample",
                &format!("{label}.failures"),
            )?,
            budget_exceeded_skipped: req_u64(
                f_obj,
                "budget_exceeded_skipped",
                &format!("{label}.failures"),
            )?,
            quarantined_contaminated: req_u64(
                f_obj,
                "quarantined_contaminated",
                &format!("{label}.failures"),
            )?,
            timeout_or_eval_failure: req_u64(
                f_obj,
                "timeout_or_eval_failure",
                &format!("{label}.failures"),
            )?,
        };
        let mut cohort_outcomes = Vec::new();
        for (j, co_val) in req_array(a, "cohort_outcomes", &label)?.iter().enumerate() {
            let cl = format!("{label}.cohort_outcomes[{j}]");
            let co = as_object(co_val, &cl)?;
            reject_unknown_keys(
                co,
                &[
                    "cohort_id",
                    "transfer_regime",
                    "planned",
                    "passed",
                    "failed",
                    "timeouts",
                    "unverified_unknown",
                    "missing",
                ],
                &cl,
            )?;
            cohort_outcomes.push(DistillationCohortOutcome {
                cohort_id: req_str(co, "cohort_id", &cl)?,
                transfer_regime: req_str(co, "transfer_regime", &cl)?,
                planned: req_u64(co, "planned", &cl)?,
                passed: req_u64(co, "passed", &cl)?,
                failed: req_u64(co, "failed", &cl)?,
                timeouts: req_u64(co, "timeouts", &cl)?,
                unverified_unknown: req_u64(co, "unverified_unknown", &cl)?,
                missing: req_u64(co, "missing", &cl)?,
            });
        }
        arms.push(DistillationArmSpec {
            arm_id: req_str(a, "arm_id", &label)?,
            kind: DistillationArmKind::parse(&req_str(a, "kind", &label)?)?,
            reference_content_sha256s: parse_str_array(a, "reference_content_sha256s", &label)?,
            reference_families: parse_str_array(a, "reference_families", &label)?,
            costs,
            intermediate,
            failures,
            cohort_outcomes,
        });
    }

    let spec = DriftingDistillationSpec {
        experiment_id: req_str(obj, "experiment_id", "drifting_distillation")?,
        execution_mode: req_str(obj, "execution_mode", "drifting_distillation")?,
        upstream_bookmark_url: req_str(obj, "upstream_bookmark_url", "drifting_distillation")?,
        upstream_author_thread_url: req_str(
            obj,
            "upstream_author_thread_url",
            "drifting_distillation",
        )?,
        upstream_claims_non_gating: req_bool(
            obj,
            "upstream_claims_non_gating",
            "drifting_distillation",
        )?,
        budgets,
        source_records,
        arms,
    };
    validate_drifting_distillation_spec(&spec)?;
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

pub fn drifting_distillation_input_json(spec: &DriftingDistillationSpec) -> String {
    let recs: Vec<String> = spec
        .source_records
        .iter()
        .map(|r| {
            format!(
                "{{\"record_id\":{},\"domain_or_class\":{},\"family\":{},\"content_sha256\":{},\"split\":{},\"byte_size\":{}}}",
                quoted(&r.record_id),
                quoted(&r.domain_or_class),
                quoted(&r.family),
                quoted(&r.content_sha256),
                quoted(r.split.name()),
                r.byte_size
            )
        })
        .collect();
    let arms: Vec<String> = spec
        .arms
        .iter()
        .map(|a| {
            let cos: Vec<String> = a
                .cohort_outcomes
                .iter()
                .map(|co| {
                    format!(
                        "{{\"cohort_id\":{},\"transfer_regime\":{},\"planned\":{},\"passed\":{},\"failed\":{},\"timeouts\":{},\"unverified_unknown\":{},\"missing\":{}}}",
                        quoted(&co.cohort_id),
                        quoted(&co.transfer_regime),
                        co.planned,
                        co.passed,
                        co.failed,
                        co.timeouts,
                        co.unverified_unknown,
                        co.missing
                    )
                })
                .collect();
            format!(
                "{{\"arm_id\":{},\"kind\":{},\"reference_content_sha256s\":{},\"reference_families\":{},\"costs\":{{\"acquisition\":{},\"synthesis_distillation\":{},\"filtering_selection\":{},\"learner_training\":{},\"evaluation\":{}}},\"intermediate\":{{\"retained_sample_count\":{},\"covered_classes\":{},\"total_eligible_classes\":{},\"storage_bytes_used\":{},\"drift_gap_bps\":{}}},\"failures\":{{\"synthesis_diverged\":{},\"mode_collapsed\":{},\"nan_or_invalid_sample\":{},\"budget_exceeded_skipped\":{},\"quarantined_contaminated\":{},\"timeout_or_eval_failure\":{}}},\"cohort_outcomes\":[{}]}}",
                quoted(&a.arm_id),
                quoted(a.kind.name()),
                str_arr_json(&a.reference_content_sha256s),
                str_arr_json(&a.reference_families),
                cost_json(&a.costs.acquisition),
                cost_json(&a.costs.synthesis_distillation),
                cost_json(&a.costs.filtering_selection),
                cost_json(&a.costs.learner_training),
                cost_json(&a.costs.evaluation),
                a.intermediate.retained_sample_count,
                a.intermediate.covered_classes,
                a.intermediate.total_eligible_classes,
                a.intermediate.storage_bytes_used,
                a.intermediate.drift_gap_bps,
                a.failures.synthesis_diverged,
                a.failures.mode_collapsed,
                a.failures.nan_or_invalid_sample,
                a.failures.budget_exceeded_skipped,
                a.failures.quarantined_contaminated,
                a.failures.timeout_or_eval_failure,
                cos.join(",")
            )
        })
        .collect();
    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"execution_mode\":{},\"upstream_bookmark_url\":{},\"upstream_author_thread_url\":{},\"upstream_claims_non_gating\":{},\"budgets\":{{\"compute_budget_units\":{},\"storage_budget_bytes\":{},\"evaluation_budget_units\":{},\"min_gain_bps\":{}}},\"source_records\":[{}],\"arms\":[{}]}}\n",
        quoted(DRIFTING_DISTILLATION_INPUT_SCHEMA),
        quoted(&spec.experiment_id),
        quoted(&spec.execution_mode),
        quoted(&spec.upstream_bookmark_url),
        quoted(&spec.upstream_author_thread_url),
        spec.upstream_claims_non_gating,
        spec.budgets.compute_budget_units,
        spec.budgets.storage_budget_bytes,
        spec.budgets.evaluation_budget_units,
        spec.budgets.min_gain_bps,
        recs.join(",\n"),
        arms.join(",\n")
    )
}

pub fn drifting_distillation_results_json(report: &DriftingDistillationReport) -> String {
    let arms: Vec<String> = report
        .arms
        .iter()
        .map(|a| {
            let cvs: Vec<String> = a
                .cohort_verdicts
                .iter()
                .map(|cv| {
                    format!(
                        "{{\"cohort_id\":{},\"transfer_regime\":{},\"planned\":{},\"passed\":{},\"failed\":{},\"timeouts\":{},\"unverified_unknown\":{},\"missing\":{},\"pass_rate_bps\":{},\"delta_vs_baseline_bps\":{},\"verdict\":{}}}",
                        quoted(&cv.cohort_id),
                        quoted(&cv.transfer_regime),
                        cv.planned,
                        cv.passed,
                        cv.failed,
                        cv.timeouts,
                        cv.unverified_unknown,
                        cv.missing,
                        cv.pass_rate_bps,
                        fmt_opt_i64(Some(cv.delta_vs_baseline_bps)),
                        quoted(cv.verdict.name())
                    )
                })
                .collect();
            format!(
                "{{\"arm_id\":{},\"kind\":{},\"compute_complete\":{},\"all_costs_complete\":{},\"compute_known_floor_units\":{},\"exact_compute_units\":{},\"evaluation_cost_units\":{},\"storage_bytes_used\":{},\"compression_ratio_x100\":{},\"compute_within_ceiling\":{},\"storage_within_ceiling\":{},\"evaluation_within_ceiling\":{},\"coverage_bps\":{},\"drift_gap_bps\":{},\"retained_sample_count\":{},\"failures\":{{\"synthesis_diverged\":{},\"mode_collapsed\":{},\"nan_or_invalid_sample\":{},\"budget_exceeded_skipped\":{},\"quarantined_contaminated\":{},\"timeout_or_eval_failure\":{}}},\"cohort_verdicts\":[{}]}}",
                quoted(&a.arm_id),
                quoted(a.kind.name()),
                a.compute_complete,
                a.all_costs_complete,
                a.compute_known_floor_units,
                fmt_opt_u64(a.exact_compute_units),
                fmt_opt_u64(a.evaluation_cost_units),
                a.storage_bytes_used,
                a.compression_ratio_x100,
                a.compute_within_ceiling,
                a.storage_within_ceiling,
                a.evaluation_within_ceiling,
                a.coverage_bps,
                a.drift_gap_bps,
                a.retained_sample_count,
                a.failures.synthesis_diverged,
                a.failures.mode_collapsed,
                a.failures.nan_or_invalid_sample,
                a.failures.budget_exceeded_skipped,
                a.failures.quarantined_contaminated,
                a.failures.timeout_or_eval_failure,
                cvs.join(",")
            )
        })
        .collect();
    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"execution_mode\":{},\"package_version\":{},\"upstream_claims_non_gating\":{},\"total_source_records\":{},\"eligible_train_records\":{},\"quarantined_train_records\":{},\"held_out_records\":{},\"total_eligible_source_bytes\":{},\"split_isolation_verified\":{},\"baseline_arm_id\":{},\"arms\":[{}]}}\n",
        quoted(DRIFTING_DISTILLATION_REPORT_SCHEMA),
        quoted(&report.experiment_id),
        quoted(&report.execution_mode),
        quoted(env!("CARGO_PKG_VERSION")),
        report.upstream_claims_non_gating,
        report.total_source_records,
        report.eligible_train_records,
        report.quarantined_train_records,
        report.held_out_records,
        report.total_eligible_source_bytes,
        report.split_isolation_verified,
        quoted(&report.baseline_arm_id),
        arms.join(",\n")
    )
}

pub fn drifting_distillation_summary_markdown(report: &DriftingDistillationReport) -> String {
    let mut text = format!(
        "# Data Lab drifting dataset distillation evaluation (`#8`)\n\nExperiment `{}` (`execution_mode`: `{}`). Source records: {} ({} eligible train, {} quarantined train, {} held-out; {} eligible bytes). Split isolation verified (zero held-out leakage into selection or drifting target statistics). Selection baseline: `{}`.\n\n## Intermediate coverage, budgets, and failures (non-acceptance)\n\n| Arm | Kind | Compute | Storage (B) | Coverage (bps) | Drift Gap (bps) | Synth Fails (Div/Coll/NaN) | Budget OK |\n| --- | --- | --- | --- | --- | --- | --- | --- |\n",
        report.experiment_id,
        report.execution_mode,
        report.total_source_records,
        report.eligible_train_records,
        report.quarantined_train_records,
        report.held_out_records,
        report.total_eligible_source_bytes,
        report.baseline_arm_id
    );
    for a in &report.arms {
        let comp = a.exact_compute_units.map_or_else(
            || format!(">={} (unknown)", a.compute_known_floor_units),
            |v| v.to_string(),
        );
        writeln!(
            text,
            "| {} | {} | {} | {} | {} | {} | {}/{}/{} | {} |",
            a.arm_id,
            a.kind.name(),
            comp,
            a.storage_bytes_used,
            a.coverage_bps,
            a.drift_gap_bps,
            a.failures.synthesis_diverged,
            a.failures.mode_collapsed,
            a.failures.nan_or_invalid_sample,
            a.compute_within_ceiling && a.storage_within_ceiling && a.evaluation_within_ceiling
        )
        .expect("String write");
    }
    text.push_str("\n## Independently checked held-out cohort outcomes\n\n| Arm | Cohort | Regime | Passed/Planned | Rate (bps) | Delta vs Baseline (bps) | Verdict |\n| --- | --- | --- | --- | --- | --- | --- |\n");
    for a in &report.arms {
        for cv in &a.cohort_verdicts {
            writeln!(
                text,
                "| {} | {} | {} | {}/{} | {} | {} | `{}` |",
                a.arm_id,
                cv.cohort_id,
                cv.transfer_regime,
                cv.passed,
                cv.planned,
                cv.pass_rate_bps,
                cv.delta_vs_baseline_bps,
                cv.verdict.name()
            )
            .expect("String write");
        }
    }
    text.push_str("\nScope boundary: built-in `authored_contract_fixture` verifies Data Lab's `#8` synthesized-vs-selected contract offline in pure Rust. Upstream ImageNet/10-images-per-class claims are logged as unverified non-gating related work; no GPU distillation or image-classification training ran in Data Lab.\n");
    text
}
