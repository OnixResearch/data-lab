//! Pure, bounded 6-dimension experience generation, labeling, filtering,
//! training, and evaluation cost accounting (`#3`).
//!
//! Keeps every cost dimension separate, enforces `unknown != 0`, preserves
//! failed generation, interrupted attempts, rejected labels, duplicate outputs,
//! and budget-excluded rows, deduplicates shared-resource / overlapping-timer
//! leases, tracks optional amortized rule-authoring labeling cost separately
//! from selection-budget debits, enforces anti-gaming invariants for retries,
//! duplicate acknowledgements, and extra record IDs, and reports exact
//! cost-per-accepted-outcome denominators.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;

use crate::json::{
    as_object, fmt_opt_u64, opt_quoted, opt_u64, parse_json, quoted, reject_unknown_keys,
    req_array, req_object, req_str, req_u64, JsonObject, JsonValue,
};
use crate::rsi_splits::is_sha256_hex;

pub const COST_ACCOUNTING_INPUT_SCHEMA: &str = "data-lab.experience-cost-accounting-input.v1";
pub const COST_ACCOUNTING_REPORT_SCHEMA: &str = "data-lab.experience-cost-accounting.v1";
pub const MAX_ARMS: usize = 8;
pub const MAX_ATTEMPTS_PER_ARM: usize = 256;
pub const MAX_SHARED_LEASES: usize = 64;
pub const MAX_FIELD_BYTES: usize = 128;
pub const MAX_COST_UNITS: u64 = 10_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CostStatus {
    Measured,
    Derived,
    Estimated,
    Unknown,
}

impl CostStatus {
    pub fn name(self) -> &'static str {
        match self {
            Self::Measured => "measured",
            Self::Derived => "derived",
            Self::Estimated => "estimated",
            Self::Unknown => "unknown",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "measured" => Ok(Self::Measured),
            "derived" => Ok(Self::Derived),
            "estimated" => Ok(Self::Estimated),
            "unknown" => Ok(Self::Unknown),
            _ => Err(format!(
                "invalid cost status {value:?}; expected measured, derived, estimated, or unknown"
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CostMeasurement {
    pub amount: Option<u64>,
    pub status: CostStatus,
    pub unit: String,
    pub attribution: String,
}

impl CostMeasurement {
    pub fn validate(&self, what: &str) -> Result<(), String> {
        if !bounded(&self.unit) || !bounded(&self.attribution) {
            return Err(format!(
                "{what} unit and attribution must be 1..={MAX_FIELD_BYTES} bytes"
            ));
        }
        match (self.status, self.amount) {
            (CostStatus::Unknown, None) => Ok(()),
            (CostStatus::Unknown, Some(_)) => Err(format!(
                "{what} has status=unknown but non-null amount (unknown cost must be null, never coerced)"
            )),
            (_, None) => Err(format!(
                "{what} has status={} but null amount (missing cost must use status=unknown)",
                self.status.name()
            )),
            (_, Some(v)) if v > MAX_COST_UNITS => Err(format!(
                "{what} amount {v} exceeds maximum bound ({MAX_COST_UNITS})"
            )),
            (_, Some(_)) => Ok(()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SixDimCosts {
    pub acquisition: CostMeasurement,
    pub generation: CostMeasurement,
    pub labeling: CostMeasurement,
    pub filtering: CostMeasurement,
    pub training: CostMeasurement,
    pub evaluation: CostMeasurement,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AttemptStageOutcome {
    FailedGeneration,
    InterruptedAttempt,
    RejectedLabel,
    DuplicateOutput,
    IneligibleQuarantined,
    BudgetExcluded,
    SelectedAccepted,
}

impl AttemptStageOutcome {
    pub fn name(self) -> &'static str {
        match self {
            Self::FailedGeneration => "failed_generation",
            Self::InterruptedAttempt => "interrupted_attempt",
            Self::RejectedLabel => "rejected_label",
            Self::DuplicateOutput => "duplicate_output",
            Self::IneligibleQuarantined => "ineligible_quarantined",
            Self::BudgetExcluded => "budget_excluded",
            Self::SelectedAccepted => "selected_accepted",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "failed_generation" => Ok(Self::FailedGeneration),
            "interrupted_attempt" => Ok(Self::InterruptedAttempt),
            "rejected_label" => Ok(Self::RejectedLabel),
            "duplicate_output" => Ok(Self::DuplicateOutput),
            "ineligible_quarantined" => Ok(Self::IneligibleQuarantined),
            "budget_excluded" => Ok(Self::BudgetExcluded),
            "selected_accepted" => Ok(Self::SelectedAccepted),
            _ => Err(format!(
                "invalid stage_outcome {value:?}; expected failed_generation, interrupted_attempt, rejected_label, duplicate_output, ineligible_quarantined, budget_excluded, or selected_accepted"
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterLimits {
    pub max_requests: usize,
    pub max_records: usize,
    pub max_retries_per_request: u64,
    pub max_wall_ms: u64,
    pub max_output_bytes: u64,
    pub max_resource_units: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterIdentities {
    pub source_id: String,
    pub source_revision: String,
    pub model_backend_id: String,
    pub prompt_config_sha256: String,
    pub label_contract_id: String,
    pub instrument_id: String,
    pub cost_unit_label: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedResourceLease {
    pub lease_id: String,
    pub resource_kind: String,
    pub start_ms: u64,
    pub end_ms: u64,
    pub cost_per_ms_units: Option<u64>,
    pub cost_status: CostStatus,
    pub attributed_arms: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExperienceAttempt {
    pub attempt_id: String,
    pub request_id: String,
    pub logical_experience_id: String,
    pub retry_index: u64,
    pub ack_token: String,
    pub wall_ms: u64,
    pub output_bytes: u64,
    pub resource_units: u64,
    pub stage_outcome: AttemptStageOutcome,
    pub selection_budget_debit: Option<u64>,
    pub costs: SixDimCosts,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CostedArmSpec {
    pub arm_id: String,
    pub policy_name: String,
    pub selection_budget_ceiling: u64,
    pub amortized_rule_authoring_cost: Option<CostMeasurement>,
    pub attempts: Vec<ExperienceAttempt>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExperienceCostAccountingSpec {
    pub experiment_id: String,
    pub source_demand_id: String,
    pub cost_contract_id: String,
    pub limits: AdapterLimits,
    pub identities: AdapterIdentities,
    pub shared_leases: Vec<SharedResourceLease>,
    pub arms: Vec<CostedArmSpec>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FunnelCounts {
    pub attempted: usize,
    pub produced: usize,
    pub independently_checked: usize,
    pub unique: usize,
    pub eligible: usize,
    pub selected_accepted: usize,
    pub failed_generation: usize,
    pub interrupted_attempt: usize,
    pub rejected_label: usize,
    pub duplicate_output: usize,
    pub ineligible_quarantined: usize,
    pub budget_excluded: usize,
    pub retry_attempts: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DimensionSummary {
    pub dimension: &'static str,
    pub known_sum: u64,
    pub exact_total: Option<u64>,
    pub measured_rows: usize,
    pub derived_rows: usize,
    pub estimated_rows: usize,
    pub unknown_rows: usize,
    pub known_coverage_bps: u64,
    pub discarded_work_known_sum: u64,
    pub cost_per_accepted_exact: Option<u64>,
    pub cost_per_accepted_status: &'static str,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedLeaseDeduplicationReport {
    pub raw_lease_count: usize,
    pub unique_resource_kinds: usize,
    pub raw_total_wall_ms: u64,
    pub deduplicated_wall_ms: u64,
    pub overlap_eliminated_ms: u64,
    pub deduplicated_known_cost_units: u64,
    pub has_unknown_lease_cost: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CostComparisonStatus {
    CompleteComparable,
    QualifiedZeroAccepted,
    QualifiedInconclusiveIncompleteCost,
}

impl CostComparisonStatus {
    pub fn name(self) -> &'static str {
        match self {
            Self::CompleteComparable => "complete_comparable",
            Self::QualifiedZeroAccepted => "qualified_zero_accepted",
            Self::QualifiedInconclusiveIncompleteCost => "qualified_inconclusive_incomplete_cost",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CostedArmReport {
    pub arm_id: String,
    pub policy_name: String,
    pub funnel: FunnelCounts,
    pub selection_budget_ceiling: u64,
    pub selection_budget_debited: u64,
    pub selection_budget_remaining: u64,
    pub amortized_rule_authoring_total: Option<u64>,
    pub amortized_rule_authoring_per_checked_item: Option<u64>,
    pub amortized_rule_authoring_status: Option<CostStatus>,
    pub dimensions: Vec<DimensionSummary>,
    pub total_known_experiment_cost: u64,
    pub total_exact_experiment_cost: Option<u64>,
    pub total_unknown_dimension_entries: usize,
    pub total_known_cost_coverage_bps: u64,
    pub total_cost_per_accepted_exact: Option<u64>,
    pub total_cost_per_accepted_status: &'static str,
    pub retry_prior_costs_preserved: bool,
    pub comparison_status: CostComparisonStatus,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExperienceCostAccountingResult {
    pub experiment_id: String,
    pub source_demand_id: String,
    pub cost_contract_id: String,
    pub limits: AdapterLimits,
    pub identities: AdapterIdentities,
    pub shared_leases_report: SharedLeaseDeduplicationReport,
    pub selection_budgets_matched: bool,
    pub arm_reports: Vec<CostedArmReport>,
}

fn bounded(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_FIELD_BYTES
}

pub fn validate_cost_accounting(spec: &ExperienceCostAccountingSpec) -> Result<(), String> {
    if !bounded(&spec.experiment_id)
        || !bounded(&spec.source_demand_id)
        || !bounded(&spec.cost_contract_id)
    {
        return Err(
            "experiment_id, source_demand_id, and cost_contract_id must be 1..=128 bytes".into(),
        );
    }
    if !bounded(&spec.identities.source_id)
        || !bounded(&spec.identities.source_revision)
        || !bounded(&spec.identities.model_backend_id)
        || !is_sha256_hex(&spec.identities.prompt_config_sha256)
        || !bounded(&spec.identities.label_contract_id)
        || !bounded(&spec.identities.instrument_id)
        || !bounded(&spec.identities.cost_unit_label)
    {
        return Err("adapter identities must be bounded with 64-hex prompt_config_sha256".into());
    }
    if spec.limits.max_requests == 0
        || spec.limits.max_records == 0
        || spec.limits.max_records > MAX_ATTEMPTS_PER_ARM
    {
        return Err(format!(
            "adapter_limits must declare 1..={MAX_ATTEMPTS_PER_ARM} max_records and positive max_requests"
        ));
    }
    if spec.arms.is_empty() || spec.arms.len() > MAX_ARMS {
        return Err(format!("requires 1..={MAX_ARMS} arms"));
    }
    if spec.shared_leases.len() > MAX_SHARED_LEASES {
        return Err(format!(
            "shared_leases exceeds maximum ({MAX_SHARED_LEASES})"
        ));
    }

    let declared_arm_ids: BTreeSet<&str> = spec.arms.iter().map(|a| a.arm_id.as_str()).collect();
    let mut seen_leases = BTreeSet::new();
    for lease in &spec.shared_leases {
        if !bounded(&lease.lease_id)
            || !bounded(&lease.resource_kind)
            || !seen_leases.insert(lease.lease_id.as_str())
        {
            return Err(format!(
                "invalid or duplicate shared lease_id {:?}",
                lease.lease_id
            ));
        }
        if lease.end_ms < lease.start_ms {
            return Err(format!(
                "shared lease {:?} has end_ms < start_ms",
                lease.lease_id
            ));
        }
        if lease.attributed_arms.is_empty() || lease.attributed_arms.len() > MAX_ARMS {
            return Err(format!(
                "shared lease {:?} attributed_arms must contain 1..={MAX_ARMS} arm IDs",
                lease.lease_id
            ));
        }
        let mut seen_attr = BTreeSet::new();
        for arm_id in &lease.attributed_arms {
            if !bounded(arm_id)
                || !declared_arm_ids.contains(arm_id.as_str())
                || !seen_attr.insert(arm_id.as_str())
            {
                return Err(format!(
                    "shared lease {:?} attributed_arms contains invalid, duplicate, or unknown arm_id {:?}",
                    lease.lease_id, arm_id
                ));
            }
        }
        match (lease.cost_status, lease.cost_per_ms_units) {
            (CostStatus::Unknown, None) => {}
            (CostStatus::Unknown, Some(_)) => {
                return Err(format!(
                    "shared lease {:?} unknown cost must be null",
                    lease.lease_id
                ));
            }
            (_, None) => {
                return Err(format!(
                    "shared lease {:?} non-unknown status requires non-null cost_per_ms_units",
                    lease.lease_id
                ));
            }
            (_, Some(v)) if v > MAX_COST_UNITS => {
                return Err(format!(
                    "shared lease {:?} cost exceeds bound",
                    lease.lease_id
                ));
            }
            _ => {}
        }
    }

    let mut seen_arm_ids = BTreeSet::new();
    for arm in &spec.arms {
        if !bounded(&arm.arm_id)
            || !bounded(&arm.policy_name)
            || !seen_arm_ids.insert(arm.arm_id.as_str())
        {
            return Err(format!("invalid or duplicate arm_id {:?}", arm.arm_id));
        }
        if arm.selection_budget_ceiling > MAX_COST_UNITS {
            return Err(format!(
                "arm {:?} selection_budget_ceiling exceeds bound",
                arm.arm_id
            ));
        }
        if let Some(rule_cost) = &arm.amortized_rule_authoring_cost {
            rule_cost.validate(&format!("arm {}.amortized_rule_authoring_cost", arm.arm_id))?;
        }
        if arm.attempts.is_empty() || arm.attempts.len() > spec.limits.max_records {
            return Err(format!(
                "arm {:?} attempt count ({}) outside 1..={}",
                arm.arm_id,
                arm.attempts.len(),
                spec.limits.max_records
            ));
        }

        let mut seen_attempt_ids = BTreeSet::new();
        let mut seen_ack_pairs = BTreeSet::new();
        let mut request_retries: BTreeMap<&str, BTreeSet<u64>> = BTreeMap::new();
        let mut accepted_logical_ids = BTreeSet::new();
        let mut total_wall_ms = 0u64;
        let mut total_output_bytes = 0u64;
        let mut total_resource_units = 0u64;
        let mut total_selection_debit = 0u64;

        for att in &arm.attempts {
            if !bounded(&att.attempt_id)
                || !bounded(&att.request_id)
                || !bounded(&att.logical_experience_id)
                || !bounded(&att.ack_token)
            {
                return Err(format!(
                    "arm {:?} attempt {:?} has empty or oversized ID/ack field",
                    arm.arm_id, att.attempt_id
                ));
            }
            if !seen_attempt_ids.insert(att.attempt_id.as_str()) {
                return Err(format!(
                    "duplicate attempt_id {:?} in arm {:?} (cannot replay attempt receipts)",
                    att.attempt_id, arm.arm_id
                ));
            }
            if !seen_ack_pairs.insert((att.request_id.as_str(), att.ack_token.as_str())) {
                return Err(format!(
                    "duplicated acknowledgement ({:?}, {:?}) in arm {:?} rejected: cannot create budget or hide cost",
                    att.request_id, att.ack_token, arm.arm_id
                ));
            }
            if att.retry_index > spec.limits.max_retries_per_request {
                return Err(format!(
                    "attempt {:?} retry_index {} exceeds max_retries_per_request ({})",
                    att.attempt_id, att.retry_index, spec.limits.max_retries_per_request
                ));
            }
            if !request_retries
                .entry(att.request_id.as_str())
                .or_default()
                .insert(att.retry_index)
            {
                return Err(format!(
                    "duplicate retry_index {} for request {:?} in arm {:?}",
                    att.retry_index, att.request_id, arm.arm_id
                ));
            }

            total_wall_ms = total_wall_ms.saturating_add(att.wall_ms);
            total_output_bytes = total_output_bytes.saturating_add(att.output_bytes);
            total_resource_units = total_resource_units.saturating_add(att.resource_units);

            att.costs
                .acquisition
                .validate(&format!("{}.acquisition", att.attempt_id))?;
            att.costs
                .generation
                .validate(&format!("{}.generation", att.attempt_id))?;
            att.costs
                .labeling
                .validate(&format!("{}.labeling", att.attempt_id))?;
            att.costs
                .filtering
                .validate(&format!("{}.filtering", att.attempt_id))?;
            att.costs
                .training
                .validate(&format!("{}.training", att.attempt_id))?;
            att.costs
                .evaluation
                .validate(&format!("{}.evaluation", att.attempt_id))?;

            if att.stage_outcome == AttemptStageOutcome::SelectedAccepted {
                if !accepted_logical_ids.insert(att.logical_experience_id.as_str()) {
                    return Err(format!(
                        "extra record/attempt ID {:?} attempted to accept duplicate logical_experience_id {:?} in arm {:?}",
                        att.attempt_id, att.logical_experience_id, arm.arm_id
                    ));
                }
                let debit = att.selection_budget_debit.ok_or_else(|| {
                    format!(
                        "selected attempt {:?} in arm {:?} cannot have unknown selection_budget_debit",
                        att.attempt_id, arm.arm_id
                    )
                })?;
                total_selection_debit = total_selection_debit.saturating_add(debit);
            } else if att.selection_budget_debit.is_some_and(|d| d > 0) {
                return Err(format!(
                    "non-selected attempt {:?} in arm {:?} must not carry a positive selection_budget_debit (keep total experiment cost separate)",
                    att.attempt_id, arm.arm_id
                ));
            }
        }

        // Verify retries never erase earlier failed attempts (retry_index must form 0..=max_retry).
        for (req_id, retries) in &request_retries {
            let max_r = *retries.iter().next_back().unwrap_or(&0);
            for expected in 0..=max_r {
                if !retries.contains(&expected) {
                    return Err(format!(
                        "request {:?} in arm {:?} is missing retry_index {expected} (retries cannot hide previous attempt costs)",
                        req_id, arm.arm_id
                    ));
                }
            }
        }

        if request_retries.len() > spec.limits.max_requests {
            return Err(format!(
                "arm {:?} unique requests ({}) exceeds max_requests ({})",
                arm.arm_id,
                request_retries.len(),
                spec.limits.max_requests
            ));
        }
        if total_wall_ms > spec.limits.max_wall_ms {
            return Err(format!(
                "arm {:?} total wall_ms ({total_wall_ms}) exceeds max_wall_ms ({})",
                arm.arm_id, spec.limits.max_wall_ms
            ));
        }
        if total_output_bytes > spec.limits.max_output_bytes {
            return Err(format!(
                "arm {:?} total output_bytes ({total_output_bytes}) exceeds max_output_bytes ({})",
                arm.arm_id, spec.limits.max_output_bytes
            ));
        }
        if total_resource_units > spec.limits.max_resource_units {
            return Err(format!(
                "arm {:?} total resource_units ({total_resource_units}) exceeds max_resource_units ({})",
                arm.arm_id, spec.limits.max_resource_units
            ));
        }
        if total_selection_debit > arm.selection_budget_ceiling {
            return Err(format!(
                "arm {:?} selection_budget_debited ({total_selection_debit}) exceeds ceiling ({})",
                arm.arm_id, arm.selection_budget_ceiling
            ));
        }
    }
    Ok(())
}

type LeaseInterval = (u64, u64, Option<u64>);

fn deduplicate_shared_leases(leases: &[SharedResourceLease]) -> SharedLeaseDeduplicationReport {
    let mut by_resource: BTreeMap<&str, Vec<LeaseInterval>> = BTreeMap::new();
    let mut raw_total_wall_ms = 0u64;
    let mut has_unknown_lease_cost = false;

    for lease in leases {
        raw_total_wall_ms = raw_total_wall_ms.saturating_add(lease.end_ms - lease.start_ms);
        if lease.cost_status == CostStatus::Unknown || lease.cost_per_ms_units.is_none() {
            has_unknown_lease_cost = true;
        }
        by_resource
            .entry(lease.resource_kind.as_str())
            .or_default()
            .push((lease.start_ms, lease.end_ms, lease.cost_per_ms_units));
    }

    let mut deduplicated_wall_ms = 0u64;
    let mut deduplicated_known_cost_units = 0u64;
    for intervals in by_resource.values() {
        let mut points: Vec<u64> = Vec::with_capacity(intervals.len() * 2);
        for &(s, e, _) in intervals {
            points.push(s);
            points.push(e);
        }
        points.sort_unstable();
        points.dedup();
        for pair in points.windows(2) {
            let seg_start = pair[0];
            let seg_end = pair[1];
            let dur = seg_end - seg_start;
            if dur == 0 {
                continue;
            }
            let mut active = false;
            let mut seg_has_unknown = false;
            let mut seg_max_rate: Option<u64> = None;
            for &(s, e, rate) in intervals {
                if s <= seg_start && e >= seg_end {
                    active = true;
                    match rate {
                        Some(r) => {
                            seg_max_rate = Some(seg_max_rate.map_or(r, |cur| cur.max(r)));
                        }
                        None => {
                            seg_has_unknown = true;
                        }
                    }
                }
            }
            if active {
                deduplicated_wall_ms = deduplicated_wall_ms.saturating_add(dur);
                if !seg_has_unknown {
                    if let Some(r) = seg_max_rate {
                        deduplicated_known_cost_units =
                            deduplicated_known_cost_units.saturating_add(dur.saturating_mul(r));
                    }
                }
            }
        }
    }

    SharedLeaseDeduplicationReport {
        raw_lease_count: leases.len(),
        unique_resource_kinds: by_resource.len(),
        raw_total_wall_ms,
        deduplicated_wall_ms,
        overlap_eliminated_ms: raw_total_wall_ms.saturating_sub(deduplicated_wall_ms),
        deduplicated_known_cost_units,
        has_unknown_lease_cost,
    }
}

fn summarize_dimension(
    dimension: &'static str,
    attempts: &[ExperienceAttempt],
    accepted: usize,
    extract: impl Fn(&SixDimCosts) -> &CostMeasurement,
) -> DimensionSummary {
    let mut known_sum = 0u64;
    let mut discarded_work_known_sum = 0u64;
    let mut measured_rows = 0usize;
    let mut derived_rows = 0usize;
    let mut estimated_rows = 0usize;
    let mut unknown_rows = 0usize;

    for att in attempts {
        let m = extract(&att.costs);
        match m.status {
            CostStatus::Measured => measured_rows += 1,
            CostStatus::Derived => derived_rows += 1,
            CostStatus::Estimated => estimated_rows += 1,
            CostStatus::Unknown => unknown_rows += 1,
        }
        if let Some(val) = m.amount {
            known_sum = known_sum.saturating_add(val);
            if att.stage_outcome != AttemptStageOutcome::SelectedAccepted {
                discarded_work_known_sum = discarded_work_known_sum.saturating_add(val);
            }
        }
    }

    let known_rows = attempts.len() - unknown_rows;
    let known_coverage_bps = if attempts.is_empty() {
        0
    } else {
        (known_rows as u64 * 10_000) / attempts.len() as u64
    };
    let exact_total = if unknown_rows == 0 {
        Some(known_sum)
    } else {
        None
    };

    let (cost_per_accepted_exact, cost_per_accepted_status) = if accepted == 0 {
        (None, "zero_accepted")
    } else if let Some(total) = exact_total {
        (Some(total / accepted as u64), "exact")
    } else {
        (None, "incomplete_unknown_cost")
    };

    DimensionSummary {
        dimension,
        known_sum,
        exact_total,
        measured_rows,
        derived_rows,
        estimated_rows,
        unknown_rows,
        known_coverage_bps,
        discarded_work_known_sum,
        cost_per_accepted_exact,
        cost_per_accepted_status,
    }
}

pub fn account_experience_costs(
    spec: &ExperienceCostAccountingSpec,
) -> Result<ExperienceCostAccountingResult, String> {
    validate_cost_accounting(spec)?;

    let shared_leases_report = deduplicate_shared_leases(&spec.shared_leases);
    let first_ceiling = spec.arms[0].selection_budget_ceiling;
    let selection_budgets_matched = spec
        .arms
        .iter()
        .all(|a| a.selection_budget_ceiling == first_ceiling);

    let mut arm_reports = Vec::with_capacity(spec.arms.len());
    for arm in &spec.arms {
        let mut funnel = FunnelCounts::default();
        let mut selection_budget_debited = 0u64;
        for att in &arm.attempts {
            funnel.attempted += 1;
            if att.retry_index > 0 {
                funnel.retry_attempts += 1;
            }
            match att.stage_outcome {
                AttemptStageOutcome::FailedGeneration => funnel.failed_generation += 1,
                AttemptStageOutcome::InterruptedAttempt => funnel.interrupted_attempt += 1,
                AttemptStageOutcome::RejectedLabel => {
                    funnel.produced += 1;
                    funnel.independently_checked += 1;
                    funnel.rejected_label += 1;
                }
                AttemptStageOutcome::DuplicateOutput => {
                    funnel.produced += 1;
                    funnel.independently_checked += 1;
                    funnel.duplicate_output += 1;
                }
                AttemptStageOutcome::IneligibleQuarantined => {
                    funnel.produced += 1;
                    funnel.independently_checked += 1;
                    funnel.unique += 1;
                    funnel.ineligible_quarantined += 1;
                }
                AttemptStageOutcome::BudgetExcluded => {
                    funnel.produced += 1;
                    funnel.independently_checked += 1;
                    funnel.unique += 1;
                    funnel.eligible += 1;
                    funnel.budget_excluded += 1;
                }
                AttemptStageOutcome::SelectedAccepted => {
                    funnel.produced += 1;
                    funnel.independently_checked += 1;
                    funnel.unique += 1;
                    funnel.eligible += 1;
                    funnel.selected_accepted += 1;
                    selection_budget_debited = selection_budget_debited
                        .saturating_add(att.selection_budget_debit.unwrap_or(0));
                }
            }
        }

        let dimensions = vec![
            summarize_dimension(
                "acquisition",
                &arm.attempts,
                funnel.selected_accepted,
                |c| &c.acquisition,
            ),
            summarize_dimension("generation", &arm.attempts, funnel.selected_accepted, |c| {
                &c.generation
            }),
            summarize_dimension("labeling", &arm.attempts, funnel.selected_accepted, |c| {
                &c.labeling
            }),
            summarize_dimension("filtering", &arm.attempts, funnel.selected_accepted, |c| {
                &c.filtering
            }),
            summarize_dimension("training", &arm.attempts, funnel.selected_accepted, |c| {
                &c.training
            }),
            summarize_dimension("evaluation", &arm.attempts, funnel.selected_accepted, |c| {
                &c.evaluation
            }),
        ];

        let (
            amortized_rule_authoring_total,
            amortized_rule_authoring_per_checked_item,
            amortized_rule_authoring_status,
        ) = match &arm.amortized_rule_authoring_cost {
            Some(m) => {
                let per_item = m.amount.and_then(|v| {
                    if funnel.independently_checked > 0 {
                        Some(v / funnel.independently_checked as u64)
                    } else {
                        None
                    }
                });
                (m.amount, per_item, Some(m.status))
            }
            None => (None, None, None),
        };

        let rule_present = arm.amortized_rule_authoring_cost.is_some();
        let rule_unknown = amortized_rule_authoring_status == Some(CostStatus::Unknown);
        let total_known_experiment_cost: u64 = dimensions
            .iter()
            .map(|d| d.known_sum)
            .sum::<u64>()
            .saturating_add(amortized_rule_authoring_total.unwrap_or(0));
        let total_unknown_dimension_entries: usize =
            dimensions.iter().map(|d| d.unknown_rows).sum::<usize>() + usize::from(rule_unknown);
        let total_entries = arm.attempts.len() * 6 + usize::from(rule_present);
        let total_known_cost_coverage_bps = if total_entries == 0 {
            0
        } else {
            ((total_entries - total_unknown_dimension_entries) as u64 * 10_000)
                / total_entries as u64
        };
        let total_exact_experiment_cost = if total_unknown_dimension_entries == 0 {
            Some(total_known_experiment_cost)
        } else {
            None
        };

        let (total_cost_per_accepted_exact, total_cost_per_accepted_status) =
            if funnel.selected_accepted == 0 {
                (None, "zero_accepted")
            } else if let Some(total) = total_exact_experiment_cost {
                (Some(total / funnel.selected_accepted as u64), "exact")
            } else {
                (None, "incomplete_unknown_cost")
            };

        let comparison_status = if total_exact_experiment_cost.is_none() {
            CostComparisonStatus::QualifiedInconclusiveIncompleteCost
        } else if funnel.selected_accepted == 0 {
            CostComparisonStatus::QualifiedZeroAccepted
        } else {
            CostComparisonStatus::CompleteComparable
        };

        arm_reports.push(CostedArmReport {
            arm_id: arm.arm_id.clone(),
            policy_name: arm.policy_name.clone(),
            funnel,
            selection_budget_ceiling: arm.selection_budget_ceiling,
            selection_budget_debited,
            selection_budget_remaining: arm.selection_budget_ceiling - selection_budget_debited,
            amortized_rule_authoring_total,
            amortized_rule_authoring_per_checked_item,
            amortized_rule_authoring_status,
            dimensions,
            total_known_experiment_cost,
            total_exact_experiment_cost,
            total_unknown_dimension_entries,
            total_known_cost_coverage_bps,
            total_cost_per_accepted_exact,
            total_cost_per_accepted_status,
            retry_prior_costs_preserved: true,
            comparison_status,
        });
    }

    Ok(ExperienceCostAccountingResult {
        experiment_id: spec.experiment_id.clone(),
        source_demand_id: spec.source_demand_id.clone(),
        cost_contract_id: spec.cost_contract_id.clone(),
        limits: spec.limits.clone(),
        identities: spec.identities.clone(),
        shared_leases_report,
        selection_budgets_matched,
        arm_reports,
    })
}

fn parse_measurement(obj: &JsonObject, what: &str) -> Result<CostMeasurement, String> {
    reject_unknown_keys(obj, &["amount", "status", "unit", "attribution"], what)?;
    Ok(CostMeasurement {
        amount: opt_u64(obj, "amount", what)?,
        status: CostStatus::parse(&req_str(obj, "status", what)?)?,
        unit: req_str(obj, "unit", what)?,
        attribution: req_str(obj, "attribution", what)?,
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

pub fn parse_cost_accounting_json(input: &str) -> Result<ExperienceCostAccountingSpec, String> {
    let root = parse_json(input)?;
    let obj = as_object(&root, "experience cost accounting input")?;
    reject_unknown_keys(
        obj,
        &[
            "schema",
            "experiment_id",
            "source_demand_id",
            "cost_contract_id",
            "limits",
            "identities",
            "shared_leases",
            "arms",
        ],
        "experience cost accounting input",
    )?;
    let schema = req_str(obj, "schema", "experience cost accounting input")?;
    if schema != COST_ACCOUNTING_INPUT_SCHEMA {
        return Err(format!(
            "unsupported schema {schema:?}; expected {COST_ACCOUNTING_INPUT_SCHEMA:?}"
        ));
    }

    let l_obj = req_object(obj, "limits", "experience cost accounting input")?;
    reject_unknown_keys(
        l_obj,
        &[
            "max_requests",
            "max_records",
            "max_retries_per_request",
            "max_wall_ms",
            "max_output_bytes",
            "max_resource_units",
        ],
        "limits",
    )?;
    let limits = AdapterLimits {
        max_requests: req_u64(l_obj, "max_requests", "limits")? as usize,
        max_records: req_u64(l_obj, "max_records", "limits")? as usize,
        max_retries_per_request: req_u64(l_obj, "max_retries_per_request", "limits")?,
        max_wall_ms: req_u64(l_obj, "max_wall_ms", "limits")?,
        max_output_bytes: req_u64(l_obj, "max_output_bytes", "limits")?,
        max_resource_units: req_u64(l_obj, "max_resource_units", "limits")?,
    };

    let id_obj = req_object(obj, "identities", "experience cost accounting input")?;
    reject_unknown_keys(
        id_obj,
        &[
            "source_id",
            "source_revision",
            "model_backend_id",
            "prompt_config_sha256",
            "label_contract_id",
            "instrument_id",
            "cost_unit_label",
        ],
        "identities",
    )?;
    let identities = AdapterIdentities {
        source_id: req_str(id_obj, "source_id", "identities")?,
        source_revision: req_str(id_obj, "source_revision", "identities")?,
        model_backend_id: req_str(id_obj, "model_backend_id", "identities")?,
        prompt_config_sha256: req_str(id_obj, "prompt_config_sha256", "identities")?,
        label_contract_id: req_str(id_obj, "label_contract_id", "identities")?,
        instrument_id: req_str(id_obj, "instrument_id", "identities")?,
        cost_unit_label: req_str(id_obj, "cost_unit_label", "identities")?,
    };

    let raw_leases = req_array(obj, "shared_leases", "experience cost accounting input")?;
    let mut shared_leases = Vec::with_capacity(raw_leases.len());
    for (li, item) in raw_leases.iter().enumerate() {
        let what = format!("shared_leases[{li}]");
        let l = as_object(item, &what)?;
        reject_unknown_keys(
            l,
            &[
                "lease_id",
                "resource_kind",
                "start_ms",
                "end_ms",
                "cost_per_ms_units",
                "cost_status",
                "attributed_arms",
            ],
            &what,
        )?;
        shared_leases.push(SharedResourceLease {
            lease_id: req_str(l, "lease_id", &what)?,
            resource_kind: req_str(l, "resource_kind", &what)?,
            start_ms: req_u64(l, "start_ms", &what)?,
            end_ms: req_u64(l, "end_ms", &what)?,
            cost_per_ms_units: opt_u64(l, "cost_per_ms_units", &what)?,
            cost_status: CostStatus::parse(&req_str(l, "cost_status", &what)?)?,
            attributed_arms: parse_string_list(
                req_array(l, "attributed_arms", &what)?,
                &format!("{what}.attributed_arms"),
            )?,
        });
    }

    let raw_arms = req_array(obj, "arms", "experience cost accounting input")?;
    let mut arms = Vec::with_capacity(raw_arms.len());
    for (ai, item) in raw_arms.iter().enumerate() {
        let what = format!("arms[{ai}]");
        let a = as_object(item, &what)?;
        reject_unknown_keys(
            a,
            &[
                "arm_id",
                "policy_name",
                "selection_budget_ceiling",
                "amortized_rule_authoring_cost",
                "attempts",
            ],
            &what,
        )?;
        let amortized_rule_authoring_cost = match a.get("amortized_rule_authoring_cost") {
            None | Some(JsonValue::Null) => None,
            Some(JsonValue::Object(m)) => Some(parse_measurement(
                m,
                &format!("{what}.amortized_rule_authoring_cost"),
            )?),
            Some(_) => {
                return Err(format!(
                    "{what}.amortized_rule_authoring_cost must be an object or null"
                ))
            }
        };
        let raw_attempts = req_array(a, "attempts", &what)?;
        let mut attempts = Vec::with_capacity(raw_attempts.len());
        for (ti, t_val) in raw_attempts.iter().enumerate() {
            let t_what = format!("{what}.attempts[{ti}]");
            let t = as_object(t_val, &t_what)?;
            reject_unknown_keys(
                t,
                &[
                    "attempt_id",
                    "request_id",
                    "logical_experience_id",
                    "retry_index",
                    "ack_token",
                    "wall_ms",
                    "output_bytes",
                    "resource_units",
                    "stage_outcome",
                    "selection_budget_debit",
                    "costs",
                ],
                &t_what,
            )?;
            let c_obj = req_object(t, "costs", &t_what)?;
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
                &format!("{t_what}.costs"),
            )?;
            attempts.push(ExperienceAttempt {
                attempt_id: req_str(t, "attempt_id", &t_what)?,
                request_id: req_str(t, "request_id", &t_what)?,
                logical_experience_id: req_str(t, "logical_experience_id", &t_what)?,
                retry_index: req_u64(t, "retry_index", &t_what)?,
                ack_token: req_str(t, "ack_token", &t_what)?,
                wall_ms: req_u64(t, "wall_ms", &t_what)?,
                output_bytes: req_u64(t, "output_bytes", &t_what)?,
                resource_units: req_u64(t, "resource_units", &t_what)?,
                stage_outcome: AttemptStageOutcome::parse(&req_str(t, "stage_outcome", &t_what)?)?,
                selection_budget_debit: opt_u64(t, "selection_budget_debit", &t_what)?,
                costs: SixDimCosts {
                    acquisition: parse_measurement(
                        req_object(c_obj, "acquisition", &format!("{t_what}.costs"))?,
                        &format!("{t_what}.costs.acquisition"),
                    )?,
                    generation: parse_measurement(
                        req_object(c_obj, "generation", &format!("{t_what}.costs"))?,
                        &format!("{t_what}.costs.generation"),
                    )?,
                    labeling: parse_measurement(
                        req_object(c_obj, "labeling", &format!("{t_what}.costs"))?,
                        &format!("{t_what}.costs.labeling"),
                    )?,
                    filtering: parse_measurement(
                        req_object(c_obj, "filtering", &format!("{t_what}.costs"))?,
                        &format!("{t_what}.costs.filtering"),
                    )?,
                    training: parse_measurement(
                        req_object(c_obj, "training", &format!("{t_what}.costs"))?,
                        &format!("{t_what}.costs.training"),
                    )?,
                    evaluation: parse_measurement(
                        req_object(c_obj, "evaluation", &format!("{t_what}.costs"))?,
                        &format!("{t_what}.costs.evaluation"),
                    )?,
                },
            });
        }

        arms.push(CostedArmSpec {
            arm_id: req_str(a, "arm_id", &what)?,
            policy_name: req_str(a, "policy_name", &what)?,
            selection_budget_ceiling: req_u64(a, "selection_budget_ceiling", &what)?,
            amortized_rule_authoring_cost,
            attempts,
        });
    }

    let spec = ExperienceCostAccountingSpec {
        experiment_id: req_str(obj, "experiment_id", "experience cost accounting input")?,
        source_demand_id: req_str(obj, "source_demand_id", "experience cost accounting input")?,
        cost_contract_id: req_str(obj, "cost_contract_id", "experience cost accounting input")?,
        limits,
        identities,
        shared_leases,
        arms,
    };
    validate_cost_accounting(&spec)?;
    Ok(spec)
}

fn measurement_json(m: &CostMeasurement) -> String {
    format!(
        "{{\"amount\":{},\"status\":{},\"unit\":{},\"attribution\":{}}}",
        fmt_opt_u64(m.amount),
        quoted(m.status.name()),
        quoted(&m.unit),
        quoted(&m.attribution),
    )
}

fn fmt_str_array(items: &[String]) -> String {
    let parts: Vec<String> = items.iter().map(|s| quoted(s)).collect();
    format!("[{}]", parts.join(","))
}

pub fn cost_accounting_input_json(spec: &ExperienceCostAccountingSpec) -> String {
    let leases: Vec<String> = spec
        .shared_leases
        .iter()
        .map(|l| {
            format!(
                "{{\"lease_id\":{},\"resource_kind\":{},\"start_ms\":{},\"end_ms\":{},\"cost_per_ms_units\":{},\"cost_status\":{},\"attributed_arms\":{}}}",
                quoted(&l.lease_id),
                quoted(&l.resource_kind),
                l.start_ms,
                l.end_ms,
                fmt_opt_u64(l.cost_per_ms_units),
                quoted(l.cost_status.name()),
                fmt_str_array(&l.attributed_arms),
            )
        })
        .collect();

    let arms: Vec<String> = spec
        .arms
        .iter()
        .map(|a| {
            let attempts: Vec<String> = a
                .attempts
                .iter()
                .map(|t| {
                    format!(
                        "{{\"attempt_id\":{},\"request_id\":{},\"logical_experience_id\":{},\"retry_index\":{},\"ack_token\":{},\"wall_ms\":{},\"output_bytes\":{},\"resource_units\":{},\"stage_outcome\":{},\"selection_budget_debit\":{},\"costs\":{{\"acquisition\":{},\"generation\":{},\"labeling\":{},\"filtering\":{},\"training\":{},\"evaluation\":{}}}}}",
                        quoted(&t.attempt_id),
                        quoted(&t.request_id),
                        quoted(&t.logical_experience_id),
                        t.retry_index,
                        quoted(&t.ack_token),
                        t.wall_ms,
                        t.output_bytes,
                        t.resource_units,
                        quoted(t.stage_outcome.name()),
                        fmt_opt_u64(t.selection_budget_debit),
                        measurement_json(&t.costs.acquisition),
                        measurement_json(&t.costs.generation),
                        measurement_json(&t.costs.labeling),
                        measurement_json(&t.costs.filtering),
                        measurement_json(&t.costs.training),
                        measurement_json(&t.costs.evaluation),
                    )
                })
                .collect();
            format!(
                "{{\"arm_id\":{},\"policy_name\":{},\"selection_budget_ceiling\":{},\"amortized_rule_authoring_cost\":{},\"attempts\":[{}]}}",
                quoted(&a.arm_id),
                quoted(&a.policy_name),
                a.selection_budget_ceiling,
                a.amortized_rule_authoring_cost
                    .as_ref()
                    .map_or_else(|| "null".into(), measurement_json),
                attempts.join(",\n"),
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"source_demand_id\":{},\"cost_contract_id\":{},\"limits\":{{\"max_requests\":{},\"max_records\":{},\"max_retries_per_request\":{},\"max_wall_ms\":{},\"max_output_bytes\":{},\"max_resource_units\":{}}},\"identities\":{{\"source_id\":{},\"source_revision\":{},\"model_backend_id\":{},\"prompt_config_sha256\":{},\"label_contract_id\":{},\"instrument_id\":{},\"cost_unit_label\":{}}},\"shared_leases\":[{}],\"arms\":[{}]}}\n",
        quoted(COST_ACCOUNTING_INPUT_SCHEMA),
        quoted(&spec.experiment_id),
        quoted(&spec.source_demand_id),
        quoted(&spec.cost_contract_id),
        spec.limits.max_requests,
        spec.limits.max_records,
        spec.limits.max_retries_per_request,
        spec.limits.max_wall_ms,
        spec.limits.max_output_bytes,
        spec.limits.max_resource_units,
        quoted(&spec.identities.source_id),
        quoted(&spec.identities.source_revision),
        quoted(&spec.identities.model_backend_id),
        quoted(&spec.identities.prompt_config_sha256),
        quoted(&spec.identities.label_contract_id),
        quoted(&spec.identities.instrument_id),
        quoted(&spec.identities.cost_unit_label),
        leases.join(",\n"),
        arms.join(",\n"),
    )
}

pub fn cost_accounting_results_json(result: &ExperienceCostAccountingResult) -> String {
    let sl = &result.shared_leases_report;
    let arms: Vec<String> = result
        .arm_reports
        .iter()
        .map(|a| {
            let f = &a.funnel;
            let dims: Vec<String> = a
                .dimensions
                .iter()
                .map(|d| {
                    format!(
                        "{{\"dimension\":{},\"known_sum\":{},\"exact_total\":{},\"measured_rows\":{},\"derived_rows\":{},\"estimated_rows\":{},\"unknown_rows\":{},\"known_coverage_bps\":{},\"discarded_work_known_sum\":{},\"cost_per_accepted_exact\":{},\"cost_per_accepted_status\":{}}}",
                        quoted(d.dimension),
                        d.known_sum,
                        fmt_opt_u64(d.exact_total),
                        d.measured_rows,
                        d.derived_rows,
                        d.estimated_rows,
                        d.unknown_rows,
                        d.known_coverage_bps,
                        d.discarded_work_known_sum,
                        fmt_opt_u64(d.cost_per_accepted_exact),
                        quoted(d.cost_per_accepted_status),
                    )
                })
                .collect();
            format!(
                "{{\"arm_id\":{},\"policy_name\":{},\"funnel\":{{\"attempted\":{},\"produced\":{},\"independently_checked\":{},\"unique\":{},\"eligible\":{},\"selected_accepted\":{},\"failed_generation\":{},\"interrupted_attempt\":{},\"rejected_label\":{},\"duplicate_output\":{},\"ineligible_quarantined\":{},\"budget_excluded\":{},\"retry_attempts\":{}}},\"selection_budget_ceiling\":{},\"selection_budget_debited\":{},\"selection_budget_remaining\":{},\"amortized_rule_authoring_total\":{},\"amortized_rule_authoring_per_checked_item\":{},\"amortized_rule_authoring_status\":{},\"dimensions\":[{}],\"total_known_experiment_cost\":{},\"total_exact_experiment_cost\":{},\"total_unknown_dimension_entries\":{},\"total_known_cost_coverage_bps\":{},\"total_cost_per_accepted_exact\":{},\"total_cost_per_accepted_status\":{},\"retry_prior_costs_preserved\":{},\"comparison_status\":{}}}",
                quoted(&a.arm_id),
                quoted(&a.policy_name),
                f.attempted,
                f.produced,
                f.independently_checked,
                f.unique,
                f.eligible,
                f.selected_accepted,
                f.failed_generation,
                f.interrupted_attempt,
                f.rejected_label,
                f.duplicate_output,
                f.ineligible_quarantined,
                f.budget_excluded,
                f.retry_attempts,
                a.selection_budget_ceiling,
                a.selection_budget_debited,
                a.selection_budget_remaining,
                fmt_opt_u64(a.amortized_rule_authoring_total),
                fmt_opt_u64(a.amortized_rule_authoring_per_checked_item),
                opt_quoted(a.amortized_rule_authoring_status.map(CostStatus::name)),
                dims.join(",\n"),
                a.total_known_experiment_cost,
                fmt_opt_u64(a.total_exact_experiment_cost),
                a.total_unknown_dimension_entries,
                a.total_known_cost_coverage_bps,
                fmt_opt_u64(a.total_cost_per_accepted_exact),
                quoted(a.total_cost_per_accepted_status),
                a.retry_prior_costs_preserved,
                quoted(a.comparison_status.name()),
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"source_demand_id\":{},\"cost_contract_id\":{},\"package_version\":{},\"measurement_scope\":\"bounded 6-dimension experience cost accounting separating selection-budget debits from full-funnel experiment cost; unknown != 0; no paid provider execution\",\"selection_budgets_matched\":{},\"shared_leases_report\":{{\"raw_lease_count\":{},\"unique_resource_kinds\":{},\"raw_total_wall_ms\":{},\"deduplicated_wall_ms\":{},\"overlap_eliminated_ms\":{},\"deduplicated_known_cost_units\":{},\"has_unknown_lease_cost\":{}}},\"arm_reports\":[{}]}}\n",
        quoted(COST_ACCOUNTING_REPORT_SCHEMA),
        quoted(&result.experiment_id),
        quoted(&result.source_demand_id),
        quoted(&result.cost_contract_id),
        quoted(env!("CARGO_PKG_VERSION")),
        result.selection_budgets_matched,
        sl.raw_lease_count,
        sl.unique_resource_kinds,
        sl.raw_total_wall_ms,
        sl.deduplicated_wall_ms,
        sl.overlap_eliminated_ms,
        sl.deduplicated_known_cost_units,
        sl.has_unknown_lease_cost,
        arms.join(",\n"),
    )
}

pub fn cost_accounting_summary_markdown(result: &ExperienceCostAccountingResult) -> String {
    let sl = &result.shared_leases_report;
    let mut text = format!(
        "# Data Lab bounded experience cost accounting report\n\n\
        Experiment `{}` (source demand `{}`, cost contract `{}`).\n\
        Pinned adapter: source `{}` @ `{}` | backend `{}` | label contract `{}` | instrument `{}` | unit `{}`.\n\
        Shared-resource lease deduplication: `{}` raw leases across `{}` resource kind(s), `{}` ms raw -> `{}` ms deduplicated (`{}` ms overlapping timer prevented from double-counting; deduplicated known cost `{}`; unknown lease cost `{}`).\n\n\
        ## Arm comparison (selection-budget debit vs full-funnel experiment cost)\n\n\
        | Arm | Attempted -> Accepted | Discarded/Failed | Selection debit/ceiling | Known total cost | Exact total cost | Cost/accepted | Coverage (bps) | Status |\n\
        | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n",
        result.experiment_id,
        result.source_demand_id,
        result.cost_contract_id,
        result.identities.source_id,
        result.identities.source_revision,
        result.identities.model_backend_id,
        result.identities.label_contract_id,
        result.identities.instrument_id,
        result.identities.cost_unit_label,
        sl.raw_lease_count,
        sl.unique_resource_kinds,
        sl.raw_total_wall_ms,
        sl.deduplicated_wall_ms,
        sl.overlap_eliminated_ms,
        sl.deduplicated_known_cost_units,
        sl.has_unknown_lease_cost,
    );

    for arm in &result.arm_reports {
        let f = &arm.funnel;
        let discarded = f.failed_generation
            + f.interrupted_attempt
            + f.rejected_label
            + f.duplicate_output
            + f.ineligible_quarantined
            + f.budget_excluded;
        let exact_str = arm
            .total_exact_experiment_cost
            .map_or_else(|| "unknown".into(), |v| v.to_string());
        let cpa_str = arm.total_cost_per_accepted_exact.map_or_else(
            || arm.total_cost_per_accepted_status.into(),
            |v| v.to_string(),
        );
        writeln!(
            text,
            "| {} | {} -> {} -> {} -> {} -> {} -> {} | {} | {}/{} | {} | {} | {} | {} | `{}` |",
            arm.arm_id,
            f.attempted,
            f.produced,
            f.independently_checked,
            f.unique,
            f.eligible,
            f.selected_accepted,
            discarded,
            arm.selection_budget_debited,
            arm.selection_budget_ceiling,
            arm.total_known_experiment_cost,
            exact_str,
            cpa_str,
            arm.total_known_cost_coverage_bps,
            arm.comparison_status.name(),
        )
        .expect("String write");
    }

    text.push_str("\n## Per-dimension cost breakdown (unknown != 0)\n\n");
    for arm in &result.arm_reports {
        writeln!(text, "### Arm `{}` (`{}`)\n", arm.arm_id, arm.policy_name).expect("String write");
        if let Some(st) = arm.amortized_rule_authoring_status {
            writeln!(
                text,
                "- Amortized rule-authoring labeling cost (kept separate from selection-budget debit): total `{}` | per-checked-item `{}` | status `{}`\n",
                arm.amortized_rule_authoring_total
                    .map_or_else(|| "unknown".into(), |v| v.to_string()),
                arm.amortized_rule_authoring_per_checked_item
                    .map_or_else(|| "n/a".into(), |v| v.to_string()),
                st.name(),
            )
            .expect("String write");
        }
        text.push_str(
            "| Dimension | Known sum | Exact total | Discarded-work sum | Measured/Derived/Est/Unknown | Cost/accepted |\n\
            | --- | --- | --- | --- | --- | --- |\n",
        );
        for d in &arm.dimensions {
            let exact = d
                .exact_total
                .map_or_else(|| "unknown".into(), |v| v.to_string());
            let cpa = d
                .cost_per_accepted_exact
                .map_or_else(|| d.cost_per_accepted_status.into(), |v| v.to_string());
            writeln!(
                text,
                "| {} | {} | {} | {} | {}/{}/{}/{} | {} |",
                d.dimension,
                d.known_sum,
                exact,
                d.discarded_work_known_sum,
                d.measured_rows,
                d.derived_rows,
                d.estimated_rows,
                d.unknown_rows,
                cpa,
            )
            .expect("String write");
        }
        text.push('\n');
    }

    text.push_str(
        "Scope note: Selection-budget debits are kept strictly separate from total experiment costs. Failed generation, interrupted attempts, rejected labels, duplicate outputs, retries, and unknown-cost rows are preserved in full. Unknown cost (`null`) is never coerced to `0`, and incomplete-cost arms remain `qualified_inconclusive_incomplete_cost`. No paid external provider run occurred. Empty `COMPLETE` confirms artifact publication only.\n",
    );
    text
}
