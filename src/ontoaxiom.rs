//! Pure, bounded, default-off external benchmark cohort import and comparison
//! for OntoAxiom (`arXiv:2512.05594`, `#16`) beside Auto Ontology (`#6`),
//! with `#3` 6-dimension cost accounting, `#4` transitive split quarantine +
//! FIPS 180-4 SHA-256 lineage, and `#17` functorial Kan-extension migration
//! round-trip checks (`arXiv:1602.03501`).
//!
//! No live LLM API, external network fetch, clock, or filesystem effects run here.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;

use crate::cost_accounting::{CostMeasurement, CostStatus};
use crate::equivalence::{
    check_functorial_migration_invariants, AlgebraicInstance, AlgebraicObject, AlgebraicRow,
    AlgebraicSchema, ForeignKeyEdge, FunctorialMigrationReport, MigrationViolationKind,
    PathEquation, SchemaMappingFunctor,
};
use crate::json::{
    as_object, fmt_opt_i64, fmt_opt_u64, opt_quoted, opt_str, opt_u64, parse_json, quoted,
    reject_unknown_keys, req_array, req_bool, req_object, req_str, req_u64, JsonObject, JsonValue,
};
use crate::rsi_splits::is_sha256_hex;
use crate::sha256::sha256_hex;

pub const ONTOAXIOM_INPUT_SCHEMA: &str = "data-lab.ontoaxiom-comparison-input.v1";
pub const ONTOAXIOM_REPORT_SCHEMA: &str = "data-lab.ontoaxiom-comparison.v1";

pub const PINNED_ONTOAXIOM_PAPER_URL: &str = "https://arxiv.org/abs/2512.05594";
pub const PINNED_FUNCTORIAL_PAPER_URL: &str = "https://arxiv.org/abs/1602.03501";
pub const PINNED_SCHEMA_MIGRATION_CORE_REPO: &str =
    "https://github.com/OnixResearch/schema-migration-core";

pub const MAX_AXIOM_RECORDS: usize = 128;
pub const MAX_ARMS: usize = 8;
pub const MAX_PREDICTIONS_PER_ARM: usize = 128;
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
pub enum AxiomType {
    Subclass,
    Disjoint,
    Subproperty,
    Domain,
    Range,
}

impl AxiomType {
    pub fn all() -> [Self; 5] {
        [
            Self::Subclass,
            Self::Disjoint,
            Self::Subproperty,
            Self::Domain,
            Self::Range,
        ]
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Subclass => "subclass",
            Self::Disjoint => "disjoint",
            Self::Subproperty => "subproperty",
            Self::Domain => "domain",
            Self::Range => "range",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "subclass" => Ok(Self::Subclass),
            "disjoint" => Ok(Self::Disjoint),
            "subproperty" => Ok(Self::Subproperty),
            "domain" => Ok(Self::Domain),
            "range" => Ok(Self::Range),
            _ => Err(format!(
                "invalid axiom_type {value:?}; expected subclass, disjoint, subproperty, domain, or range"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum OntoCohortSplit {
    Train,
    Validation,
    Test,
    Lockbox,
}

impl OntoCohortSplit {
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
pub enum OntoRecordDisposition {
    TrainAdmitted,
    CrossSplitQuarantined,
    UnknownCostExcluded,
    DuplicateExcluded,
    HeldOutEval,
}

impl OntoRecordDisposition {
    pub fn name(self) -> &'static str {
        match self {
            Self::TrainAdmitted => "train_admitted",
            Self::CrossSplitQuarantined => "cross_split_quarantined",
            Self::UnknownCostExcluded => "unknown_cost_excluded",
            Self::DuplicateExcluded => "duplicate_excluded",
            Self::HeldOutEval => "held_out_eval",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum OntoAxiomArmKind {
    SchemaCuratedBaseline,
    AutoOntology,
    BoundedAxiomInduction,
    UnavailableExternalRuntime,
}

impl OntoAxiomArmKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::SchemaCuratedBaseline => "schema_curated_baseline",
            Self::AutoOntology => "auto_ontology",
            Self::BoundedAxiomInduction => "bounded_axiom_induction",
            Self::UnavailableExternalRuntime => "unavailable_external_runtime",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "schema_curated_baseline" => Ok(Self::SchemaCuratedBaseline),
            "auto_ontology" => Ok(Self::AutoOntology),
            "bounded_axiom_induction" => Ok(Self::BoundedAxiomInduction),
            "unavailable_external_runtime" => Ok(Self::UnavailableExternalRuntime),
            _ => Err(format!("invalid OntoAxiom arm kind {value:?}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AxiomPredictionState {
    PredictTrue,
    PredictFalse,
    Abstain,
    UnavailableRuntime,
}

impl AxiomPredictionState {
    pub fn name(self) -> &'static str {
        match self {
            Self::PredictTrue => "predict_true",
            Self::PredictFalse => "predict_false",
            Self::Abstain => "abstain",
            Self::UnavailableRuntime => "unavailable_runtime",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "predict_true" => Ok(Self::PredictTrue),
            "predict_false" => Ok(Self::PredictFalse),
            "abstain" => Ok(Self::Abstain),
            "unavailable_runtime" => Ok(Self::UnavailableRuntime),
            _ => Err(format!("invalid prediction state {value:?}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum OntoAxiomArmVerdict {
    Baseline,
    Gain,
    Regression,
    UnavailableExternalRuntime,
    DefaultOffInactive,
    InconclusiveBudgetExceeded,
    InconclusiveIncompleteCost,
    Inconclusive,
}

impl OntoAxiomArmVerdict {
    pub fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Gain => "gain",
            Self::Regression => "regression",
            Self::UnavailableExternalRuntime => "unavailable_external_runtime",
            Self::DefaultOffInactive => "default_off_inactive",
            Self::InconclusiveBudgetExceeded => "inconclusive_budget_exceeded",
            Self::InconclusiveIncompleteCost => "inconclusive_incomplete_cost",
            Self::Inconclusive => "inconclusive",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OntoAxiomSourcePins {
    pub ontoaxiom_paper_url: String,
    pub functorial_migration_paper_url: String,
    pub schema_migration_core_repo: String,
    pub cohort_pin_tag: String,
    pub author_claims_non_gating: bool,
    pub no_unverified_f1_targets: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OntoAxiomCandidate {
    pub axiom_id: String,
    pub source_ontology: String,
    pub family: String,
    pub content_key: String,
    pub parent_axiom_id: Option<String>,
    pub entity_signature: String,
    pub axiom_type: AxiomType,
    pub split: OntoCohortSplit,
    pub statement: String,
    pub gold_holds: bool,
    pub declared_content_sha256: String,
    pub label_cost_units: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OntoAxiomSixDimCosts {
    pub acquisition: CostMeasurement,
    pub generation: CostMeasurement,
    pub labeling: CostMeasurement,
    pub filtering: CostMeasurement,
    pub training: CostMeasurement,
    pub evaluation: CostMeasurement,
}

impl OntoAxiomSixDimCosts {
    fn all_items(&self) -> [(&'static str, &CostMeasurement); 6] {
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
        let mut sum = 0u64;
        for (name, item) in self.all_items() {
            item.validate(&format!("{what}.{name}"))?;
            if let Some(v) = item.amount {
                sum = sum
                    .checked_add(v)
                    .ok_or_else(|| format!("{what} 6-dim cost sum overflow"))?;
            }
        }
        Ok(())
    }

    pub fn is_complete(&self) -> bool {
        self.all_items()
            .into_iter()
            .all(|(_, m)| m.status != CostStatus::Unknown)
    }

    pub fn known_floor_sum(&self) -> u64 {
        self.all_items()
            .into_iter()
            .filter_map(|(_, m)| m.amount)
            .try_fold(0u64, u64::checked_add)
            .expect("validated OntoAxiom 6-dim cost sum")
    }

    pub fn exact_total(&self) -> Option<u64> {
        if self.is_complete() {
            Some(self.known_floor_sum())
        } else {
            None
        }
    }

    pub fn unknown_count(&self) -> usize {
        self.all_items()
            .into_iter()
            .filter(|(_, m)| m.status == CostStatus::Unknown)
            .count()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AxiomPrediction {
    pub axiom_id: String,
    pub state: AxiomPredictionState,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OntoAxiomArmSpec {
    pub arm_id: String,
    pub kind: OntoAxiomArmKind,
    pub runtime_available: bool,
    pub induction_opt_in: bool,
    pub evaluated_set_sha256: String,
    pub extra_label_units: u64,
    pub costs: OntoAxiomSixDimCosts,
    pub predictions: Vec<AxiomPrediction>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OntoAxiomBudgets {
    pub matched_label_budget_units: u64,
    pub matched_six_dim_cost_budget_units: u64,
    pub min_f1_gain_bps: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OntoAxiomSpec {
    pub experiment_id: String,
    pub execution_mode: String,
    pub default_off_enforced: bool,
    pub live_llm_execution_enabled: bool,
    pub external_network_fetch_enabled: bool,
    pub gold_withheld_from_inducer: bool,
    pub pins: OntoAxiomSourcePins,
    pub budgets: OntoAxiomBudgets,
    pub held_out_families: Vec<String>,
    pub records: Vec<OntoAxiomCandidate>,
    pub arms: Vec<OntoAxiomArmSpec>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AxiomEligibilityRow {
    pub axiom_id: String,
    pub source_ontology: String,
    pub axiom_type: AxiomType,
    pub split: OntoCohortSplit,
    pub component_id: String,
    pub disposition: OntoRecordDisposition,
    pub duplicate_of: Option<String>,
    pub label_cost_units: Option<u64>,
    pub declared_content_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OntoCohortConservation {
    pub total_records: usize,
    pub train_admitted: usize,
    pub cross_split_quarantined: usize,
    pub unknown_cost_excluded: usize,
    pub duplicate_excluded: usize,
    pub held_out_eval: usize,
    pub eval_by_type: BTreeMap<AxiomType, usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AxiomTypeMetrics {
    pub axiom_type: AxiomType,
    pub support: usize,
    pub tp: usize,
    pub fp: usize,
    pub fn_count: usize,
    pub tn: usize,
    pub abstained: usize,
    pub unavailable: usize,
    pub precision_bps: Option<u64>,
    pub recall_bps: Option<u64>,
    pub f1_bps: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OntoAxiomArmReport {
    pub arm_id: String,
    pub kind: OntoAxiomArmKind,
    pub runtime_available: bool,
    pub induction_active: bool,
    pub evaluated_set_sha256: String,
    pub exact_same_eval_set: bool,
    pub eval_total: usize,
    pub evaluated_count: usize,
    pub abstained_count: usize,
    pub unavailable_count: usize,
    pub tp: usize,
    pub fp: usize,
    pub fn_count: usize,
    pub tn: usize,
    pub precision_bps: Option<u64>,
    pub recall_bps: Option<u64>,
    pub f1_bps: Option<u64>,
    pub delta_f1_vs_schema_curated_bps: Option<i64>,
    pub delta_f1_vs_auto_ontology_bps: Option<i64>,
    pub per_axiom_type: Vec<AxiomTypeMetrics>,
    pub actual_label_units: u64,
    pub label_units_per_tp_milli: Option<u64>,
    pub six_dim_known_cost_floor: u64,
    pub six_dim_exact_cost_total: Option<u64>,
    pub six_dim_unknown_dimensions: usize,
    pub six_dim_cost_per_tp_milli: Option<u64>,
    pub all_costs_complete: bool,
    pub definite_budget_exceeded: bool,
    pub verdict: OntoAxiomArmVerdict,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OntoAxiomNegativeControls {
    pub default_off_runtime_check_passed: bool,
    pub leakage_quarantine_check_passed: bool,
    pub lossless_migration_check_passed: bool,
    pub lossy_orphan_migration_caught: bool,
    pub lossy_violation_kinds: Vec<MigrationViolationKind>,
    pub unavailable_runtime_separated: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OntoAxiomReport {
    pub experiment_id: String,
    pub execution_mode: String,
    pub default_off_enforced: bool,
    pub live_llm_execution_enabled: bool,
    pub external_network_fetch_enabled: bool,
    pub gold_withheld_from_inducer: bool,
    pub author_claims_non_gating: bool,
    pub split_isolation_verified: bool,
    pub expected_eval_set_sha256: String,
    pub cohort_conservation: OntoCohortConservation,
    pub record_eligibility: Vec<AxiomEligibilityRow>,
    pub functorial_migration: FunctorialMigrationReport,
    pub negative_controls: OntoAxiomNegativeControls,
    pub arms: Vec<OntoAxiomArmReport>,
}

pub fn compute_ontoaxiom_sha256(
    axiom_id: &str,
    source_ontology: &str,
    axiom_type: AxiomType,
    split: OntoCohortSplit,
    entity_signature: &str,
    statement: &str,
    gold_holds: bool,
) -> String {
    let payload = format!(
        "{axiom_id}|{source_ontology}|{}|{}|{entity_signature}|{statement}|{gold_holds}",
        axiom_type.name(),
        split.name()
    );
    sha256_hex(payload.as_bytes())
}

pub fn compute_eval_set_sha256(eval_records: &[&OntoAxiomCandidate]) -> String {
    let mut parts: Vec<String> = eval_records
        .iter()
        .map(|r| {
            format!(
                "{}|{}|{}",
                r.axiom_id,
                r.axiom_type.name(),
                r.declared_content_sha256
            )
        })
        .collect();
    parts.sort();
    sha256_hex(parts.join("\n").as_bytes())
}

fn rate_bps(num: usize, den: usize) -> Option<u64> {
    if den == 0 {
        None
    } else {
        Some((num as u64).saturating_mul(10_000) / (den as u64))
    }
}

fn f1_bps(tp: usize, fp: usize, fn_count: usize) -> Option<u64> {
    let denom = 2usize.saturating_mul(tp) + fp + fn_count;
    if denom == 0 {
        None
    } else {
        Some((2u64).saturating_mul(tp as u64).saturating_mul(10_000) / (denom as u64))
    }
}

fn cost_per_tp_milli(cost: u64, tp: usize) -> Option<u64> {
    if tp == 0 {
        None
    } else {
        Some(cost.saturating_mul(1_000) / (tp as u64))
    }
}

fn root(parents: &[usize], mut idx: usize) -> usize {
    while parents[idx] != idx {
        idx = parents[idx];
    }
    idx
}

fn compute_components(records: &[OntoAxiomCandidate]) -> Vec<usize> {
    let mut parents: Vec<_> = (0..records.len()).collect();
    let id_to_idx: BTreeMap<&str, usize> = records
        .iter()
        .enumerate()
        .map(|(i, r)| (r.axiom_id.as_str(), i))
        .collect();
    for (i, rec) in records.iter().enumerate() {
        if let Some(parent_id) = &rec.parent_axiom_id {
            if let Some(&j) = id_to_idx.get(parent_id.as_str()) {
                let a = root(&parents, i);
                let b = root(&parents, j);
                parents[a.max(b)] = a.min(b);
            }
        }
        for (j, other) in records.iter().enumerate().take(i) {
            if rec.family == other.family
                || rec.content_key == other.content_key
                || rec.entity_signature == other.entity_signature
            {
                let a = root(&parents, i);
                let b = root(&parents, j);
                parents[a.max(b)] = a.min(b);
            }
        }
    }
    (0..records.len()).map(|i| root(&parents, i)).collect()
}

pub fn validate_ontoaxiom_spec(spec: &OntoAxiomSpec) -> Result<(), String> {
    if !bounded(&spec.experiment_id) || !bounded(&spec.execution_mode) {
        return Err("experiment_id and execution_mode must be 1..=256 bytes".into());
    }
    if !spec.default_off_enforced {
        return Err("default_off_enforced must remain true for OntoAxiom comparisons".into());
    }
    if spec.live_llm_execution_enabled {
        return Err("live_llm_execution_enabled must be false in Data Lab".into());
    }
    if spec.external_network_fetch_enabled {
        return Err("external_network_fetch_enabled must be false in Data Lab".into());
    }
    if !spec.gold_withheld_from_inducer {
        return Err("gold_withheld_from_inducer must be true".into());
    }
    if !spec.pins.author_claims_non_gating || !spec.pins.no_unverified_f1_targets {
        return Err(
            "author claims and upstream F1 figures must be marked strictly non-gating".into(),
        );
    }
    if !bounded(&spec.pins.ontoaxiom_paper_url)
        || !bounded(&spec.pins.functorial_migration_paper_url)
        || !bounded(&spec.pins.schema_migration_core_repo)
        || !bounded(&spec.pins.cohort_pin_tag)
    {
        return Err("source pin URLs and cohort_pin_tag must be 1..=256 bytes".into());
    }
    if spec.budgets.matched_label_budget_units > MAX_COST_UNITS
        || spec.budgets.matched_six_dim_cost_budget_units > MAX_COST_UNITS
    {
        return Err("budget limits exceed MAX_COST_UNITS".into());
    }
    if spec.records.is_empty() || spec.records.len() > MAX_AXIOM_RECORDS {
        return Err(format!(
            "records must contain 1..={MAX_AXIOM_RECORDS} candidates"
        ));
    }
    if spec.arms.is_empty() || spec.arms.len() > MAX_ARMS {
        return Err(format!("arms must contain 1..={MAX_ARMS} arms"));
    }

    let mut record_ids = BTreeSet::new();
    for rec in &spec.records {
        if !bounded(&rec.axiom_id)
            || !bounded(&rec.source_ontology)
            || !bounded(&rec.family)
            || !bounded(&rec.content_key)
            || !bounded(&rec.entity_signature)
            || !bounded_text(&rec.statement)
            || !record_ids.insert(rec.axiom_id.as_str())
        {
            return Err(format!(
                "invalid, empty, oversized, or duplicate axiom_id {:?}",
                rec.axiom_id
            ));
        }
        if !is_sha256_hex(&rec.declared_content_sha256) {
            return Err(format!(
                "axiom {:?} declared_content_sha256 must be 64 lowercase hex chars",
                rec.axiom_id
            ));
        }
        let expected_sha = compute_ontoaxiom_sha256(
            &rec.axiom_id,
            &rec.source_ontology,
            rec.axiom_type,
            rec.split,
            &rec.entity_signature,
            &rec.statement,
            rec.gold_holds,
        );
        if rec.declared_content_sha256 != expected_sha {
            return Err(format!(
                "axiom {:?} SHA-256 mismatch: declared {} != computed {expected_sha}",
                rec.axiom_id, rec.declared_content_sha256
            ));
        }
        if rec.label_cost_units.is_some_and(|c| c > MAX_COST_UNITS) {
            return Err(format!(
                "axiom {:?} label_cost_units exceeds MAX_COST_UNITS",
                rec.axiom_id
            ));
        }
    }

    let held_out_records: Vec<&OntoAxiomCandidate> = spec
        .records
        .iter()
        .filter(|r| r.split.is_held_out())
        .collect();
    if held_out_records.is_empty() {
        return Err("OntoAxiom cohort requires at least one held-out evaluation axiom".into());
    }
    for ty in AxiomType::all() {
        if !held_out_records.iter().any(|r| r.axiom_type == ty) {
            return Err(format!(
                "held-out OntoAxiom cohort missing axiom type {:?}",
                ty.name()
            ));
        }
    }

    let held_out_ids: BTreeSet<&str> = held_out_records
        .iter()
        .map(|r| r.axiom_id.as_str())
        .collect();
    let mut arm_ids = BTreeSet::new();
    for arm in &spec.arms {
        if !bounded(&arm.arm_id) || !arm_ids.insert(arm.arm_id.as_str()) {
            return Err(format!("invalid or duplicate arm_id {:?}", arm.arm_id));
        }
        if !is_sha256_hex(&arm.evaluated_set_sha256) {
            return Err(format!(
                "arm {:?} evaluated_set_sha256 must be 64 lowercase hex chars",
                arm.arm_id
            ));
        }
        if arm.extra_label_units > MAX_COST_UNITS {
            return Err(format!(
                "arm {:?} extra_label_units exceeds MAX_COST_UNITS",
                arm.arm_id
            ));
        }
        arm.costs.validate(&format!("arm.{}", arm.arm_id))?;
        if arm.predictions.len() > MAX_PREDICTIONS_PER_ARM {
            return Err(format!(
                "arm {:?} predictions exceed {MAX_PREDICTIONS_PER_ARM}",
                arm.arm_id
            ));
        }
        let mut pred_ids = BTreeSet::new();
        for pred in &arm.predictions {
            if !held_out_ids.contains(pred.axiom_id.as_str())
                || !pred_ids.insert(pred.axiom_id.as_str())
            {
                return Err(format!(
                    "arm {:?} prediction {:?} must reference each held-out eval axiom at most once",
                    arm.arm_id, pred.axiom_id
                ));
            }
        }
    }
    Ok(())
}

fn build_cohort_schemas() -> (AlgebraicSchema, AlgebraicSchema) {
    let v1 = AlgebraicSchema {
        schema_id: "ontoaxiom-cohort-v1".into(),
        objects: vec![
            AlgebraicObject {
                name: "ontology".into(),
                attributes: vec!["source_ontology".into()],
                foreign_keys: vec![],
            },
            AlgebraicObject {
                name: "axiom".into(),
                attributes: vec!["axiom_type".into(), "entity_signature".into()],
                foreign_keys: vec![ForeignKeyEdge {
                    name: "in_ontology".into(),
                    target_object: "ontology".into(),
                }],
            },
            AlgebraicObject {
                name: "cohort_entry".into(),
                attributes: vec!["disposition".into()],
                foreign_keys: vec![
                    ForeignKeyEdge {
                        name: "for_axiom".into(),
                        target_object: "axiom".into(),
                    },
                    ForeignKeyEdge {
                        name: "for_ontology".into(),
                        target_object: "ontology".into(),
                    },
                ],
            },
        ],
        equations: vec![PathEquation {
            name: "entry_ontology_commutes".into(),
            source_object: "cohort_entry".into(),
            lhs_path: vec!["for_axiom".into(), "in_ontology".into()],
            rhs_path: vec!["for_ontology".into()],
        }],
    };

    let v2 = AlgebraicSchema {
        schema_id: "ontoaxiom-cohort-v2".into(),
        objects: vec![
            AlgebraicObject {
                name: "ontology_v2".into(),
                attributes: vec!["source_ontology".into(), "pin_tag".into()],
                foreign_keys: vec![],
            },
            AlgebraicObject {
                name: "axiom_v2".into(),
                attributes: vec![
                    "axiom_type".into(),
                    "entity_signature".into(),
                    "owl_profile".into(),
                ],
                foreign_keys: vec![ForeignKeyEdge {
                    name: "in_ontology_v2".into(),
                    target_object: "ontology_v2".into(),
                }],
            },
            AlgebraicObject {
                name: "cohort_entry_v2".into(),
                attributes: vec!["disposition".into()],
                foreign_keys: vec![
                    ForeignKeyEdge {
                        name: "for_axiom_v2".into(),
                        target_object: "axiom_v2".into(),
                    },
                    ForeignKeyEdge {
                        name: "for_ontology_v2".into(),
                        target_object: "ontology_v2".into(),
                    },
                ],
            },
        ],
        equations: vec![PathEquation {
            name: "entry_ontology_commutes_v2".into(),
            source_object: "cohort_entry_v2".into(),
            lhs_path: vec!["for_axiom_v2".into(), "in_ontology_v2".into()],
            rhs_path: vec!["for_ontology_v2".into()],
        }],
    };
    (v1, v2)
}

fn verify_cohort_functorial_migration(
    spec: &OntoAxiomSpec,
    eligibility: &[AxiomEligibilityRow],
) -> Result<(FunctorialMigrationReport, bool, Vec<MigrationViolationKind>), String> {
    let (v1, v2) = build_cohort_schemas();
    let lossless_mapping = SchemaMappingFunctor {
        mapping_id: "ontoaxiom-v1-to-v2-lossless".into(),
        source_schema: v1.clone(),
        target_schema: v2,
        object_map: BTreeMap::from([
            ("ontology".into(), "ontology_v2".into()),
            ("axiom".into(), "axiom_v2".into()),
            ("cohort_entry".into(), "cohort_entry_v2".into()),
        ]),
        morphism_map: BTreeMap::from([
            ("axiom.in_ontology".into(), "in_ontology_v2".into()),
            ("cohort_entry.for_axiom".into(), "for_axiom_v2".into()),
            ("cohort_entry.for_ontology".into(), "for_ontology_v2".into()),
        ]),
        attribute_map: BTreeMap::from([
            ("ontology.source_ontology".into(), "source_ontology".into()),
            ("axiom.axiom_type".into(), "axiom_type".into()),
            ("axiom.entity_signature".into(), "entity_signature".into()),
            ("cohort_entry.disposition".into(), "disposition".into()),
        ]),
    };

    let mut rows = Vec::new();
    let mut ontologies = BTreeSet::new();
    for rec in &spec.records {
        if ontologies.insert(rec.source_ontology.as_str()) {
            rows.push(AlgebraicRow {
                object: "ontology".into(),
                row_key: rec.source_ontology.clone(),
                lineage_key: format!("ont:{}", rec.source_ontology),
                content_sha256: sha256_hex(rec.source_ontology.as_bytes()),
                split: "shared_schema".into(),
                attributes: BTreeMap::from([(
                    "source_ontology".into(),
                    rec.source_ontology.clone(),
                )]),
                foreign_keys: BTreeMap::new(),
            });
        }
    }
    for (rec, row_elig) in spec.records.iter().zip(eligibility.iter()) {
        rows.push(AlgebraicRow {
            object: "axiom".into(),
            row_key: rec.axiom_id.clone(),
            lineage_key: format!("ax:{}:{}", rec.family, rec.content_key),
            content_sha256: rec.declared_content_sha256.clone(),
            split: rec.split.name().into(),
            attributes: BTreeMap::from([
                ("axiom_type".into(), rec.axiom_type.name().into()),
                ("entity_signature".into(), rec.entity_signature.clone()),
            ]),
            foreign_keys: BTreeMap::from([("in_ontology".into(), rec.source_ontology.clone())]),
        });
        rows.push(AlgebraicRow {
            object: "cohort_entry".into(),
            row_key: format!("entry:{}", rec.axiom_id),
            lineage_key: format!("entry:{}:{}", row_elig.component_id, rec.content_key),
            content_sha256: sha256_hex(
                format!(
                    "{}:{}",
                    rec.declared_content_sha256,
                    row_elig.disposition.name()
                )
                .as_bytes(),
            ),
            split: rec.split.name().into(),
            attributes: BTreeMap::from([(
                "disposition".into(),
                row_elig.disposition.name().into(),
            )]),
            foreign_keys: BTreeMap::from([
                ("for_axiom".into(), rec.axiom_id.clone()),
                ("for_ontology".into(), rec.source_ontology.clone()),
            ]),
        });
    }

    let instance = AlgebraicInstance {
        instance_id: format!("inst-{}", spec.experiment_id),
        schema_id: "ontoaxiom-cohort-v1".into(),
        rows,
    };
    let lossless_report = check_functorial_migration_invariants(&lossless_mapping, &instance)?;

    // Negative control: lossy schema merge collapsing `ontology` & `axiom` + orphan FK!
    let lossy_tgt = AlgebraicSchema {
        schema_id: "ontoaxiom-lossy-merged".into(),
        objects: vec![
            AlgebraicObject {
                name: "merged_entity".into(),
                attributes: vec![],
                foreign_keys: vec![ForeignKeyEdge {
                    name: "self_ref".into(),
                    target_object: "merged_entity".into(),
                }],
            },
            AlgebraicObject {
                name: "entry_lossy".into(),
                attributes: vec!["disposition".into()],
                foreign_keys: vec![
                    ForeignKeyEdge {
                        name: "for_axiom".into(),
                        target_object: "merged_entity".into(),
                    },
                    ForeignKeyEdge {
                        name: "for_ontology".into(),
                        target_object: "merged_entity".into(),
                    },
                ],
            },
        ],
        equations: vec![],
    };
    let lossy_mapping = SchemaMappingFunctor {
        mapping_id: "ontoaxiom-lossy-negative-control".into(),
        source_schema: v1,
        target_schema: lossy_tgt,
        object_map: BTreeMap::from([
            ("ontology".into(), "merged_entity".into()),
            ("axiom".into(), "merged_entity".into()),
            ("cohort_entry".into(), "entry_lossy".into()),
        ]),
        morphism_map: BTreeMap::from([
            ("axiom.in_ontology".into(), "self_ref".into()),
            ("cohort_entry.for_axiom".into(), "for_axiom".into()),
            ("cohort_entry.for_ontology".into(), "for_ontology".into()),
        ]),
        attribute_map: BTreeMap::from([("cohort_entry.disposition".into(), "disposition".into())]),
    };
    let mut bad_instance = AlgebraicInstance {
        instance_id: "lossy-neg-ctrl".into(),
        schema_id: "ontoaxiom-cohort-v1".into(),
        rows: vec![
            AlgebraicRow {
                object: "ontology".into(),
                row_key: "shared-key".into(),
                lineage_key: "lin-ont".into(),
                content_sha256: sha256_hex(b"neg-ont"),
                split: "train".into(),
                attributes: BTreeMap::from([("source_ontology".into(), "pizza".into())]),
                foreign_keys: BTreeMap::new(),
            },
            AlgebraicRow {
                object: "axiom".into(),
                row_key: "shared-key".into(),
                lineage_key: "lin-ax".into(),
                content_sha256: sha256_hex(b"neg-ax"),
                split: "test".into(),
                attributes: BTreeMap::from([
                    ("axiom_type".into(), "disjoint".into()),
                    ("entity_signature".into(), "Pizza|disjoint|IceCream".into()),
                ]),
                foreign_keys: BTreeMap::from([("in_ontology".into(), "missing-ont".into())]),
            },
        ],
    };
    // Ensure cohort_entry references stay valid in negative control schema while testing orphan axiom FK.
    bad_instance.rows.push(AlgebraicRow {
        object: "cohort_entry".into(),
        row_key: "entry-shared".into(),
        lineage_key: "lin-entry".into(),
        content_sha256: sha256_hex(b"neg-entry"),
        split: "test".into(),
        attributes: BTreeMap::from([("disposition".into(), "held_out_eval".into())]),
        foreign_keys: BTreeMap::from([
            ("for_axiom".into(), "shared-key".into()),
            ("for_ontology".into(), "shared-key".into()),
        ]),
    });

    let lossy_report = check_functorial_migration_invariants(&lossy_mapping, &bad_instance)?;
    let mut kinds: Vec<MigrationViolationKind> =
        lossy_report.violations.iter().map(|v| v.kind).collect();
    kinds.sort();
    kinds.dedup();
    let caught = !lossy_report.lossless
        && !lossy_report.referential_integrity_ok
        && !lossy_report.functor_injective_on_objects
        && kinds.contains(&MigrationViolationKind::OrphanForeignKey)
        && kinds.contains(&MigrationViolationKind::CollapsedDistinctKeys);

    Ok((lossless_report, caught, kinds))
}

#[derive(Clone, Copy, Default)]
struct AxiomTypeCounts {
    support: usize,
    tp: usize,
    fp: usize,
    fn_count: usize,
    tn: usize,
    abstained: usize,
    unavailable: usize,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_arm(
    arm: &OntoAxiomArmSpec,
    eval_records: &[&OntoAxiomCandidate],
    expected_eval_sha: &str,
    train_label_units: u64,
    budgets: &OntoAxiomBudgets,
) -> OntoAxiomArmReport {
    let eval_total = eval_records.len();
    let exact_same_eval_set = arm.evaluated_set_sha256 == expected_eval_sha;

    let induction_active = match arm.kind {
        OntoAxiomArmKind::BoundedAxiomInduction => arm.induction_opt_in && arm.runtime_available,
        OntoAxiomArmKind::UnavailableExternalRuntime => false,
        OntoAxiomArmKind::SchemaCuratedBaseline | OntoAxiomArmKind::AutoOntology => {
            arm.runtime_available
        }
    };

    let pred_map: BTreeMap<&str, AxiomPredictionState> = arm
        .predictions
        .iter()
        .map(|p| (p.axiom_id.as_str(), p.state))
        .collect();

    let mut per_type_acc: BTreeMap<AxiomType, AxiomTypeCounts> = BTreeMap::new();
    for ty in AxiomType::all() {
        per_type_acc.insert(ty, AxiomTypeCounts::default());
    }

    let mut evaluated_count = 0usize;
    let mut abstained_count = 0usize;
    let mut unavailable_count = 0usize;
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut fn_count = 0usize;
    let mut tn = 0usize;

    for rec in eval_records {
        let entry = per_type_acc.get_mut(&rec.axiom_type).expect("all 5 types");
        entry.support += 1;

        if arm.kind == OntoAxiomArmKind::BoundedAxiomInduction && !arm.induction_opt_in {
            abstained_count += 1;
            entry.abstained += 1;
            continue;
        }
        if !arm.runtime_available || arm.kind == OntoAxiomArmKind::UnavailableExternalRuntime {
            unavailable_count += 1;
            entry.unavailable += 1;
            continue;
        }
        match pred_map.get(rec.axiom_id.as_str()).copied() {
            Some(AxiomPredictionState::PredictTrue) => {
                evaluated_count += 1;
                if rec.gold_holds {
                    tp += 1;
                    entry.tp += 1;
                } else {
                    fp += 1;
                    entry.fp += 1;
                }
            }
            Some(AxiomPredictionState::PredictFalse) => {
                evaluated_count += 1;
                if rec.gold_holds {
                    fn_count += 1;
                    entry.fn_count += 1;
                } else {
                    tn += 1;
                    entry.tn += 1;
                }
            }
            Some(AxiomPredictionState::Abstain) | None => {
                abstained_count += 1;
                entry.abstained += 1;
            }
            Some(AxiomPredictionState::UnavailableRuntime) => {
                unavailable_count += 1;
                entry.unavailable += 1;
            }
        }
    }

    let per_axiom_type: Vec<AxiomTypeMetrics> = AxiomType::all()
        .into_iter()
        .map(|ty| {
            let c = per_type_acc[&ty];
            let (prec, rec, f1) = if c.tp + c.fp + c.fn_count + c.tn == 0 {
                (None, None, None)
            } else {
                (
                    rate_bps(c.tp, c.tp + c.fp),
                    rate_bps(c.tp, c.tp + c.fn_count),
                    f1_bps(c.tp, c.fp, c.fn_count),
                )
            };
            AxiomTypeMetrics {
                axiom_type: ty,
                support: c.support,
                tp: c.tp,
                fp: c.fp,
                fn_count: c.fn_count,
                tn: c.tn,
                abstained: c.abstained,
                unavailable: c.unavailable,
                precision_bps: prec,
                recall_bps: rec,
                f1_bps: f1,
            }
        })
        .collect();

    let (precision_bps, recall_bps, overall_f1_bps) = if evaluated_count == 0 {
        (None, None, None)
    } else {
        (
            rate_bps(tp, tp + fp),
            rate_bps(tp, tp + fn_count),
            f1_bps(tp, fp, fn_count),
        )
    };

    let actual_label_units = if !induction_active {
        0
    } else if arm.kind == OntoAxiomArmKind::SchemaCuratedBaseline {
        arm.extra_label_units
    } else {
        train_label_units.saturating_add(arm.extra_label_units)
    };

    let six_dim_known_cost_floor = arm.costs.known_floor_sum();
    let six_dim_exact_cost_total = arm.costs.exact_total();
    let six_dim_unknown_dimensions = arm.costs.unknown_count();
    let all_costs_complete = arm.costs.is_complete();

    let definite_budget_exceeded = actual_label_units > budgets.matched_label_budget_units
        || six_dim_known_cost_floor > budgets.matched_six_dim_cost_budget_units;

    let label_units_per_tp_milli = cost_per_tp_milli(actual_label_units, tp);
    let six_dim_cost_per_tp_milli =
        six_dim_exact_cost_total.and_then(|total| cost_per_tp_milli(total, tp));

    let provisional_verdict = if arm.kind == OntoAxiomArmKind::BoundedAxiomInduction
        && !arm.induction_opt_in
    {
        OntoAxiomArmVerdict::DefaultOffInactive
    } else if !arm.runtime_available || arm.kind == OntoAxiomArmKind::UnavailableExternalRuntime {
        OntoAxiomArmVerdict::UnavailableExternalRuntime
    } else if definite_budget_exceeded {
        OntoAxiomArmVerdict::InconclusiveBudgetExceeded
    } else if !all_costs_complete {
        OntoAxiomArmVerdict::InconclusiveIncompleteCost
    } else if !exact_same_eval_set {
        OntoAxiomArmVerdict::Inconclusive
    } else if arm.kind == OntoAxiomArmKind::SchemaCuratedBaseline {
        OntoAxiomArmVerdict::Baseline
    } else {
        OntoAxiomArmVerdict::Inconclusive
    };

    OntoAxiomArmReport {
        arm_id: arm.arm_id.clone(),
        kind: arm.kind,
        runtime_available: arm.runtime_available,
        induction_active,
        evaluated_set_sha256: arm.evaluated_set_sha256.clone(),
        exact_same_eval_set,
        eval_total,
        evaluated_count,
        abstained_count,
        unavailable_count,
        tp,
        fp,
        fn_count,
        tn,
        precision_bps,
        recall_bps,
        f1_bps: overall_f1_bps,
        delta_f1_vs_schema_curated_bps: None,
        delta_f1_vs_auto_ontology_bps: None,
        per_axiom_type,
        actual_label_units,
        label_units_per_tp_milli,
        six_dim_known_cost_floor,
        six_dim_exact_cost_total,
        six_dim_unknown_dimensions,
        six_dim_cost_per_tp_milli,
        all_costs_complete,
        definite_budget_exceeded,
        verdict: provisional_verdict,
    }
}

pub fn compare_ontoaxiom(spec: &OntoAxiomSpec) -> Result<OntoAxiomReport, String> {
    validate_ontoaxiom_spec(spec)?;

    let comps = compute_components(&spec.records);
    let held_out_families_set: BTreeSet<&str> =
        spec.held_out_families.iter().map(String::as_str).collect();
    let held_out_components: BTreeSet<usize> = spec
        .records
        .iter()
        .enumerate()
        .filter(|(_, r)| r.split.is_held_out() || held_out_families_set.contains(r.family.as_str()))
        .map(|(i, _)| comps[i])
        .collect();

    let mut first_train_by_content: BTreeMap<&str, usize> = BTreeMap::new();
    let mut eligibility = Vec::with_capacity(spec.records.len());
    let mut conservation = OntoCohortConservation {
        total_records: spec.records.len(),
        train_admitted: 0,
        cross_split_quarantined: 0,
        unknown_cost_excluded: 0,
        duplicate_excluded: 0,
        held_out_eval: 0,
        eval_by_type: BTreeMap::new(),
    };
    for ty in AxiomType::all() {
        conservation.eval_by_type.insert(ty, 0);
    }

    let mut train_label_units = 0u64;
    let mut eval_records = Vec::new();
    for (idx, rec) in spec.records.iter().enumerate() {
        let mut duplicate_of = None;
        let disposition = if rec.split.is_held_out() {
            conservation.held_out_eval += 1;
            *conservation.eval_by_type.entry(rec.axiom_type).or_insert(0) += 1;
            eval_records.push(rec);
            OntoRecordDisposition::HeldOutEval
        } else if held_out_components.contains(&comps[idx]) {
            conservation.cross_split_quarantined += 1;
            OntoRecordDisposition::CrossSplitQuarantined
        } else if rec.label_cost_units.is_none() {
            conservation.unknown_cost_excluded += 1;
            OntoRecordDisposition::UnknownCostExcluded
        } else if let Some(&canon_idx) = first_train_by_content.get(rec.content_key.as_str()) {
            duplicate_of = Some(spec.records[canon_idx].axiom_id.clone());
            conservation.duplicate_excluded += 1;
            OntoRecordDisposition::DuplicateExcluded
        } else {
            first_train_by_content.insert(rec.content_key.as_str(), idx);
            conservation.train_admitted += 1;
            train_label_units = train_label_units.saturating_add(rec.label_cost_units.unwrap_or(0));
            OntoRecordDisposition::TrainAdmitted
        };

        eligibility.push(AxiomEligibilityRow {
            axiom_id: rec.axiom_id.clone(),
            source_ontology: rec.source_ontology.clone(),
            axiom_type: rec.axiom_type,
            split: rec.split,
            component_id: spec.records[comps[idx]].axiom_id.clone(),
            disposition,
            duplicate_of,
            label_cost_units: rec.label_cost_units,
            declared_content_sha256: rec.declared_content_sha256.clone(),
        });
    }

    let expected_eval_set_sha256 = compute_eval_set_sha256(&eval_records);
    let (functorial_migration, lossy_orphan_migration_caught, lossy_violation_kinds) =
        verify_cohort_functorial_migration(spec, &eligibility)?;

    // Runtime default-off check: BoundedAxiomInduction with induction_opt_in = false must yield
    // 0 evaluated predictions, 0 charged label units, and DefaultOffInactive.
    let default_off_probe_arm = OntoAxiomArmSpec {
        arm_id: "default-off-runtime-check".into(),
        kind: OntoAxiomArmKind::BoundedAxiomInduction,
        runtime_available: true,
        induction_opt_in: false,
        evaluated_set_sha256: expected_eval_set_sha256.clone(),
        extra_label_units: 10,
        costs: spec.arms[0].costs.clone(),
        predictions: eval_records
            .iter()
            .map(|r| AxiomPrediction {
                axiom_id: r.axiom_id.clone(),
                state: AxiomPredictionState::PredictTrue,
            })
            .collect(),
    };
    let default_off_probe = evaluate_arm(
        &default_off_probe_arm,
        &eval_records,
        &expected_eval_set_sha256,
        train_label_units,
        &spec.budgets,
    );
    let default_off_runtime_check_passed = !default_off_probe.induction_active
        && default_off_probe.evaluated_count == 0
        && default_off_probe.actual_label_units == 0
        && default_off_probe.verdict == OntoAxiomArmVerdict::DefaultOffInactive;

    let mut arms: Vec<OntoAxiomArmReport> = spec
        .arms
        .iter()
        .map(|arm| {
            evaluate_arm(
                arm,
                &eval_records,
                &expected_eval_set_sha256,
                train_label_units,
                &spec.budgets,
            )
        })
        .collect();

    let schema_f1 = arms
        .iter()
        .find(|a| a.kind == OntoAxiomArmKind::SchemaCuratedBaseline && a.exact_same_eval_set)
        .and_then(|a| a.f1_bps);
    let auto_f1 = arms
        .iter()
        .find(|a| a.kind == OntoAxiomArmKind::AutoOntology && a.exact_same_eval_set)
        .and_then(|a| a.f1_bps);

    for arm in &mut arms {
        if arm.exact_same_eval_set && arm.evaluated_count > 0 {
            if let (Some(f1), Some(base)) = (arm.f1_bps, schema_f1) {
                arm.delta_f1_vs_schema_curated_bps = Some(f1 as i64 - base as i64);
            }
            if let (Some(f1), Some(auto)) = (arm.f1_bps, auto_f1) {
                arm.delta_f1_vs_auto_ontology_bps = Some(f1 as i64 - auto as i64);
            }
        }
        if arm.verdict == OntoAxiomArmVerdict::Inconclusive
            && arm.kind != OntoAxiomArmKind::SchemaCuratedBaseline
            && arm.exact_same_eval_set
        {
            let reference_f1 = match arm.kind {
                OntoAxiomArmKind::BoundedAxiomInduction => auto_f1.or(schema_f1),
                OntoAxiomArmKind::AutoOntology => schema_f1,
                OntoAxiomArmKind::SchemaCuratedBaseline
                | OntoAxiomArmKind::UnavailableExternalRuntime => None,
            };
            if let (Some(f1), Some(ref_f1)) = (arm.f1_bps, reference_f1) {
                if f1 >= ref_f1.saturating_add(spec.budgets.min_f1_gain_bps) {
                    arm.verdict = OntoAxiomArmVerdict::Gain;
                } else if f1 < ref_f1 {
                    arm.verdict = OntoAxiomArmVerdict::Regression;
                }
            }
        }
    }

    let unavailable_runtime_separated = arms.iter().any(|a| {
        a.kind == OntoAxiomArmKind::UnavailableExternalRuntime
            && a.verdict == OntoAxiomArmVerdict::UnavailableExternalRuntime
            && a.evaluated_count == 0
            && a.unavailable_count == eval_records.len()
            && a.f1_bps.is_none()
    });

    let negative_controls = OntoAxiomNegativeControls {
        default_off_runtime_check_passed,
        leakage_quarantine_check_passed: spec.gold_withheld_from_inducer
            && conservation.total_records
                == conservation.train_admitted
                    + conservation.cross_split_quarantined
                    + conservation.unknown_cost_excluded
                    + conservation.duplicate_excluded
                    + conservation.held_out_eval,
        lossless_migration_check_passed: functorial_migration.lossless
            && functorial_migration.round_trip_unit_isomorphism
            && functorial_migration.lineage_equivalence_preserved,
        lossy_orphan_migration_caught,
        lossy_violation_kinds,
        unavailable_runtime_separated,
    };

    Ok(OntoAxiomReport {
        experiment_id: spec.experiment_id.clone(),
        execution_mode: spec.execution_mode.clone(),
        default_off_enforced: spec.default_off_enforced,
        live_llm_execution_enabled: spec.live_llm_execution_enabled,
        external_network_fetch_enabled: spec.external_network_fetch_enabled,
        gold_withheld_from_inducer: spec.gold_withheld_from_inducer,
        author_claims_non_gating: spec.pins.author_claims_non_gating,
        split_isolation_verified: negative_controls.leakage_quarantine_check_passed,
        expected_eval_set_sha256,
        cohort_conservation: conservation,
        record_eligibility: eligibility,
        functorial_migration,
        negative_controls,
        arms,
    })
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

fn parse_six_dim_costs(obj: &JsonObject, what: &str) -> Result<OntoAxiomSixDimCosts, String> {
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
    Ok(OntoAxiomSixDimCosts {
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

pub fn parse_ontoaxiom_json(input: &str) -> Result<OntoAxiomSpec, String> {
    let root_val = parse_json(input)?;
    let root_obj = as_object(&root_val, "ontoaxiom input")?;
    reject_unknown_keys(
        root_obj,
        &[
            "schema",
            "experiment_id",
            "execution_mode",
            "default_off_enforced",
            "live_llm_execution_enabled",
            "external_network_fetch_enabled",
            "gold_withheld_from_inducer",
            "pins",
            "budgets",
            "held_out_families",
            "records",
            "arms",
        ],
        "ontoaxiom input",
    )?;

    let schema = req_str(root_obj, "schema", "ontoaxiom input")?;
    if schema != ONTOAXIOM_INPUT_SCHEMA {
        return Err(format!(
            "unsupported schema {schema:?}; expected {ONTOAXIOM_INPUT_SCHEMA:?}"
        ));
    }

    let pins_obj = req_object(root_obj, "pins", "ontoaxiom input")?;
    reject_unknown_keys(
        pins_obj,
        &[
            "ontoaxiom_paper_url",
            "functorial_migration_paper_url",
            "schema_migration_core_repo",
            "cohort_pin_tag",
            "author_claims_non_gating",
            "no_unverified_f1_targets",
        ],
        "pins",
    )?;
    let pins = OntoAxiomSourcePins {
        ontoaxiom_paper_url: req_str(pins_obj, "ontoaxiom_paper_url", "pins")?,
        functorial_migration_paper_url: req_str(
            pins_obj,
            "functorial_migration_paper_url",
            "pins",
        )?,
        schema_migration_core_repo: req_str(pins_obj, "schema_migration_core_repo", "pins")?,
        cohort_pin_tag: req_str(pins_obj, "cohort_pin_tag", "pins")?,
        author_claims_non_gating: req_bool(pins_obj, "author_claims_non_gating", "pins")?,
        no_unverified_f1_targets: req_bool(pins_obj, "no_unverified_f1_targets", "pins")?,
    };

    let budgets_obj = req_object(root_obj, "budgets", "ontoaxiom input")?;
    reject_unknown_keys(
        budgets_obj,
        &[
            "matched_label_budget_units",
            "matched_six_dim_cost_budget_units",
            "min_f1_gain_bps",
        ],
        "budgets",
    )?;
    let budgets = OntoAxiomBudgets {
        matched_label_budget_units: req_u64(budgets_obj, "matched_label_budget_units", "budgets")?,
        matched_six_dim_cost_budget_units: req_u64(
            budgets_obj,
            "matched_six_dim_cost_budget_units",
            "budgets",
        )?,
        min_f1_gain_bps: req_u64(budgets_obj, "min_f1_gain_bps", "budgets")?,
    };

    let held_out_families_raw = req_array(root_obj, "held_out_families", "ontoaxiom input")?;
    let mut held_out_families = Vec::with_capacity(held_out_families_raw.len());
    for (i, item) in held_out_families_raw.iter().enumerate() {
        match item {
            JsonValue::String(s) if bounded(s) => held_out_families.push(s.clone()),
            _ => return Err(format!("held_out_families[{i}] must be a bounded string")),
        }
    }

    let records_raw = req_array(root_obj, "records", "ontoaxiom input")?;
    let mut records = Vec::with_capacity(records_raw.len());
    for (i, item) in records_raw.iter().enumerate() {
        let what = format!("records[{i}]");
        let obj = as_object(item, &what)?;
        reject_unknown_keys(
            obj,
            &[
                "axiom_id",
                "source_ontology",
                "family",
                "content_key",
                "parent_axiom_id",
                "entity_signature",
                "axiom_type",
                "split",
                "statement",
                "gold_holds",
                "declared_content_sha256",
                "label_cost_units",
            ],
            &what,
        )?;
        records.push(OntoAxiomCandidate {
            axiom_id: req_str(obj, "axiom_id", &what)?,
            source_ontology: req_str(obj, "source_ontology", &what)?,
            family: req_str(obj, "family", &what)?,
            content_key: req_str(obj, "content_key", &what)?,
            parent_axiom_id: opt_str(obj, "parent_axiom_id", &what)?,
            entity_signature: req_str(obj, "entity_signature", &what)?,
            axiom_type: AxiomType::parse(&req_str(obj, "axiom_type", &what)?)?,
            split: OntoCohortSplit::parse(&req_str(obj, "split", &what)?)?,
            statement: req_str(obj, "statement", &what)?,
            gold_holds: req_bool(obj, "gold_holds", &what)?,
            declared_content_sha256: req_str(obj, "declared_content_sha256", &what)?,
            label_cost_units: opt_u64(obj, "label_cost_units", &what)?,
        });
    }

    let arms_raw = req_array(root_obj, "arms", "ontoaxiom input")?;
    let mut arms = Vec::with_capacity(arms_raw.len());
    for (i, item) in arms_raw.iter().enumerate() {
        let what = format!("arms[{i}]");
        let obj = as_object(item, &what)?;
        reject_unknown_keys(
            obj,
            &[
                "arm_id",
                "kind",
                "runtime_available",
                "induction_opt_in",
                "evaluated_set_sha256",
                "extra_label_units",
                "costs",
                "predictions",
            ],
            &what,
        )?;
        let preds_raw = req_array(obj, "predictions", &what)?;
        let mut predictions = Vec::with_capacity(preds_raw.len());
        for (j, p_val) in preds_raw.iter().enumerate() {
            let p_what = format!("{what}.predictions[{j}]");
            let p_obj = as_object(p_val, &p_what)?;
            reject_unknown_keys(p_obj, &["axiom_id", "state"], &p_what)?;
            predictions.push(AxiomPrediction {
                axiom_id: req_str(p_obj, "axiom_id", &p_what)?,
                state: AxiomPredictionState::parse(&req_str(p_obj, "state", &p_what)?)?,
            });
        }
        arms.push(OntoAxiomArmSpec {
            arm_id: req_str(obj, "arm_id", &what)?,
            kind: OntoAxiomArmKind::parse(&req_str(obj, "kind", &what)?)?,
            runtime_available: req_bool(obj, "runtime_available", &what)?,
            induction_opt_in: req_bool(obj, "induction_opt_in", &what)?,
            evaluated_set_sha256: req_str(obj, "evaluated_set_sha256", &what)?,
            extra_label_units: req_u64(obj, "extra_label_units", &what)?,
            costs: parse_six_dim_costs(req_object(obj, "costs", &what)?, &format!("{what}.costs"))?,
            predictions,
        });
    }

    let spec = OntoAxiomSpec {
        experiment_id: req_str(root_obj, "experiment_id", "ontoaxiom input")?,
        execution_mode: req_str(root_obj, "execution_mode", "ontoaxiom input")?,
        default_off_enforced: req_bool(root_obj, "default_off_enforced", "ontoaxiom input")?,
        live_llm_execution_enabled: req_bool(
            root_obj,
            "live_llm_execution_enabled",
            "ontoaxiom input",
        )?,
        external_network_fetch_enabled: req_bool(
            root_obj,
            "external_network_fetch_enabled",
            "ontoaxiom input",
        )?,
        gold_withheld_from_inducer: req_bool(
            root_obj,
            "gold_withheld_from_inducer",
            "ontoaxiom input",
        )?,
        pins,
        budgets,
        held_out_families,
        records,
        arms,
    };
    validate_ontoaxiom_spec(&spec)?;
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

fn six_dim_costs_json(c: &OntoAxiomSixDimCosts) -> String {
    format!(
        "{{\"acquisition\":{},\"generation\":{},\"labeling\":{},\"filtering\":{},\"training\":{},\"evaluation\":{}}}",
        cost_measurement_json(&c.acquisition),
        cost_measurement_json(&c.generation),
        cost_measurement_json(&c.labeling),
        cost_measurement_json(&c.filtering),
        cost_measurement_json(&c.training),
        cost_measurement_json(&c.evaluation),
    )
}

pub fn ontoaxiom_input_json(spec: &OntoAxiomSpec) -> String {
    let families: Vec<String> = spec.held_out_families.iter().map(|f| quoted(f)).collect();
    let records: Vec<String> = spec
        .records
        .iter()
        .map(|r| {
            format!(
                "{{\"axiom_id\":{},\"source_ontology\":{},\"family\":{},\"content_key\":{},\"parent_axiom_id\":{},\"entity_signature\":{},\"axiom_type\":{},\"split\":{},\"statement\":{},\"gold_holds\":{},\"declared_content_sha256\":{},\"label_cost_units\":{}}}",
                quoted(&r.axiom_id),
                quoted(&r.source_ontology),
                quoted(&r.family),
                quoted(&r.content_key),
                opt_quoted(r.parent_axiom_id.as_deref()),
                quoted(&r.entity_signature),
                quoted(r.axiom_type.name()),
                quoted(r.split.name()),
                quoted(&r.statement),
                r.gold_holds,
                quoted(&r.declared_content_sha256),
                fmt_opt_u64(r.label_cost_units),
            )
        })
        .collect();
    let arms: Vec<String> = spec
        .arms
        .iter()
        .map(|a| {
            let preds: Vec<String> = a
                .predictions
                .iter()
                .map(|p| {
                    format!(
                        "{{\"axiom_id\":{},\"state\":{}}}",
                        quoted(&p.axiom_id),
                        quoted(p.state.name())
                    )
                })
                .collect();
            format!(
                "{{\"arm_id\":{},\"kind\":{},\"runtime_available\":{},\"induction_opt_in\":{},\"evaluated_set_sha256\":{},\"extra_label_units\":{},\"costs\":{},\"predictions\":[{}]}}",
                quoted(&a.arm_id),
                quoted(a.kind.name()),
                a.runtime_available,
                a.induction_opt_in,
                quoted(&a.evaluated_set_sha256),
                a.extra_label_units,
                six_dim_costs_json(&a.costs),
                preds.join(",")
            )
        })
        .collect();
    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"execution_mode\":{},\"default_off_enforced\":{},\"live_llm_execution_enabled\":{},\"external_network_fetch_enabled\":{},\"gold_withheld_from_inducer\":{},\"pins\":{{\"ontoaxiom_paper_url\":{},\"functorial_migration_paper_url\":{},\"schema_migration_core_repo\":{},\"cohort_pin_tag\":{},\"author_claims_non_gating\":{},\"no_unverified_f1_targets\":{}}},\"budgets\":{{\"matched_label_budget_units\":{},\"matched_six_dim_cost_budget_units\":{},\"min_f1_gain_bps\":{}}},\"held_out_families\":[{}],\"records\":[{}],\"arms\":[{}]}}\n",
        quoted(ONTOAXIOM_INPUT_SCHEMA),
        quoted(&spec.experiment_id),
        quoted(&spec.execution_mode),
        spec.default_off_enforced,
        spec.live_llm_execution_enabled,
        spec.external_network_fetch_enabled,
        spec.gold_withheld_from_inducer,
        quoted(&spec.pins.ontoaxiom_paper_url),
        quoted(&spec.pins.functorial_migration_paper_url),
        quoted(&spec.pins.schema_migration_core_repo),
        quoted(&spec.pins.cohort_pin_tag),
        spec.pins.author_claims_non_gating,
        spec.pins.no_unverified_f1_targets,
        spec.budgets.matched_label_budget_units,
        spec.budgets.matched_six_dim_cost_budget_units,
        spec.budgets.min_f1_gain_bps,
        families.join(","),
        records.join(",\n"),
        arms.join(",\n"),
    )
}

pub fn ontoaxiom_results_json(report: &OntoAxiomReport) -> String {
    let cc = &report.cohort_conservation;
    let eval_by_type: Vec<String> = AxiomType::all()
        .into_iter()
        .map(|ty| {
            format!(
                "{{\"axiom_type\":{},\"eval_count\":{}}}",
                quoted(ty.name()),
                cc.eval_by_type.get(&ty).copied().unwrap_or(0)
            )
        })
        .collect();
    let elig_rows: Vec<String> = report
        .record_eligibility
        .iter()
        .map(|r| {
            format!(
                "{{\"axiom_id\":{},\"source_ontology\":{},\"axiom_type\":{},\"split\":{},\"component_id\":{},\"disposition\":{},\"duplicate_of\":{},\"label_cost_units\":{},\"declared_content_sha256\":{}}}",
                quoted(&r.axiom_id),
                quoted(&r.source_ontology),
                quoted(r.axiom_type.name()),
                quoted(r.split.name()),
                quoted(&r.component_id),
                quoted(r.disposition.name()),
                opt_quoted(r.duplicate_of.as_deref()),
                fmt_opt_u64(r.label_cost_units),
                quoted(&r.declared_content_sha256),
            )
        })
        .collect();
    let fm = &report.functorial_migration;
    let nc = &report.negative_controls;
    let lossy_kinds: Vec<String> = nc
        .lossy_violation_kinds
        .iter()
        .map(|k| quoted(k.name()))
        .collect();
    let arms_json: Vec<String> = report
        .arms
        .iter()
        .map(|a| {
            let per_type: Vec<String> = a
                .per_axiom_type
                .iter()
                .map(|m| {
                    format!(
                        "{{\"axiom_type\":{},\"support\":{},\"tp\":{},\"fp\":{},\"fn\":{},\"tn\":{},\"abstained\":{},\"unavailable\":{},\"precision_bps\":{},\"recall_bps\":{},\"f1_bps\":{}}}",
                        quoted(m.axiom_type.name()),
                        m.support,
                        m.tp,
                        m.fp,
                        m.fn_count,
                        m.tn,
                        m.abstained,
                        m.unavailable,
                        fmt_opt_u64(m.precision_bps),
                        fmt_opt_u64(m.recall_bps),
                        fmt_opt_u64(m.f1_bps),
                    )
                })
                .collect();
            format!(
                "{{\"arm_id\":{},\"kind\":{},\"runtime_available\":{},\"induction_active\":{},\"evaluated_set_sha256\":{},\"exact_same_eval_set\":{},\"eval_total\":{},\"evaluated_count\":{},\"abstained_count\":{},\"unavailable_count\":{},\"tp\":{},\"fp\":{},\"fn\":{},\"tn\":{},\"precision_bps\":{},\"recall_bps\":{},\"f1_bps\":{},\"delta_f1_vs_schema_curated_bps\":{},\"delta_f1_vs_auto_ontology_bps\":{},\"actual_label_units\":{},\"label_units_per_tp_milli\":{},\"six_dim_known_cost_floor\":{},\"six_dim_exact_cost_total\":{},\"six_dim_unknown_dimensions\":{},\"six_dim_cost_per_tp_milli\":{},\"all_costs_complete\":{},\"definite_budget_exceeded\":{},\"verdict\":{},\"per_axiom_type\":[{}]}}",
                quoted(&a.arm_id),
                quoted(a.kind.name()),
                a.runtime_available,
                a.induction_active,
                quoted(&a.evaluated_set_sha256),
                a.exact_same_eval_set,
                a.eval_total,
                a.evaluated_count,
                a.abstained_count,
                a.unavailable_count,
                a.tp,
                a.fp,
                a.fn_count,
                a.tn,
                fmt_opt_u64(a.precision_bps),
                fmt_opt_u64(a.recall_bps),
                fmt_opt_u64(a.f1_bps),
                fmt_opt_i64(a.delta_f1_vs_schema_curated_bps),
                fmt_opt_i64(a.delta_f1_vs_auto_ontology_bps),
                a.actual_label_units,
                fmt_opt_u64(a.label_units_per_tp_milli),
                a.six_dim_known_cost_floor,
                fmt_opt_u64(a.six_dim_exact_cost_total),
                a.six_dim_unknown_dimensions,
                fmt_opt_u64(a.six_dim_cost_per_tp_milli),
                a.all_costs_complete,
                a.definite_budget_exceeded,
                quoted(a.verdict.name()),
                per_type.join(","),
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"execution_mode\":{},\"package_version\":{},\"default_off_enforced\":{},\"live_llm_execution_enabled\":{},\"external_network_fetch_enabled\":{},\"gold_withheld_from_inducer\":{},\"author_claims_non_gating\":{},\"split_isolation_verified\":{},\"expected_eval_set_sha256\":{},\"cohort_conservation\":{{\"total_records\":{},\"train_admitted\":{},\"cross_split_quarantined\":{},\"unknown_cost_excluded\":{},\"duplicate_excluded\":{},\"held_out_eval\":{},\"eval_by_type\":[{}]}},\"functorial_migration\":{{\"mapping_id\":{},\"source_schema_id\":{},\"target_schema_id\":{},\"source_row_count\":{},\"sigma_row_count\":{},\"delta_sigma_row_count\":{},\"pi_row_count\":{},\"pi_dropped_rows\":{},\"referential_integrity_ok\":{},\"path_equations_preserved\":{},\"functor_injective_on_objects\":{},\"round_trip_unit_isomorphism\":{},\"lineage_equivalence_preserved\":{},\"lossless\":{},\"source_lineage_digest\":{},\"round_trip_lineage_digest\":{},\"violation_count\":{}}},\"negative_controls\":{{\"default_off_runtime_check_passed\":{},\"leakage_quarantine_check_passed\":{},\"lossless_migration_check_passed\":{},\"lossy_orphan_migration_caught\":{},\"lossy_violation_kinds\":[{}],\"unavailable_runtime_separated\":{}}},\"arms\":[{}],\"record_eligibility\":[{}]}}\n",
        quoted(ONTOAXIOM_REPORT_SCHEMA),
        quoted(&report.experiment_id),
        quoted(&report.execution_mode),
        quoted(env!("CARGO_PKG_VERSION")),
        report.default_off_enforced,
        report.live_llm_execution_enabled,
        report.external_network_fetch_enabled,
        report.gold_withheld_from_inducer,
        report.author_claims_non_gating,
        report.split_isolation_verified,
        quoted(&report.expected_eval_set_sha256),
        cc.total_records,
        cc.train_admitted,
        cc.cross_split_quarantined,
        cc.unknown_cost_excluded,
        cc.duplicate_excluded,
        cc.held_out_eval,
        eval_by_type.join(","),
        quoted(&fm.mapping_id),
        quoted(&fm.source_schema_id),
        quoted(&fm.target_schema_id),
        fm.source_row_count,
        fm.sigma_row_count,
        fm.delta_sigma_row_count,
        fm.pi_row_count,
        fm.pi_dropped_rows,
        fm.referential_integrity_ok,
        fm.path_equations_preserved,
        fm.functor_injective_on_objects,
        fm.round_trip_unit_isomorphism,
        fm.lineage_equivalence_preserved,
        fm.lossless,
        quoted(&fm.source_lineage_digest),
        quoted(&fm.round_trip_lineage_digest),
        fm.violations.len(),
        nc.default_off_runtime_check_passed,
        nc.leakage_quarantine_check_passed,
        nc.lossless_migration_check_passed,
        nc.lossy_orphan_migration_caught,
        lossy_kinds.join(","),
        nc.unavailable_runtime_separated,
        arms_json.join(",\n"),
        elig_rows.join(",\n"),
    )
}

pub fn ontoaxiom_summary_markdown(report: &OntoAxiomReport) -> String {
    let cc = &report.cohort_conservation;
    let fm = &report.functorial_migration;
    let nc = &report.negative_controls;
    let mut md = format!(
        "# Data Lab OntoAxiom (`arXiv:2512.05594`) & Functorial Migration (`arXiv:1602.03501`) Report\n\n\
        Experiment `{}` (`{}`). Default-off enforced: `{}` | Live LLM enabled: `{}` | External network enabled: `{}` | Gold withheld: `{}` | Author claims non-gating: `{}`.\n\n\
        ## Cohort Conservation & Transitive Split Quarantine (`#4`)\n\n\
        - Total pinned axioms: `{}` = `{}` train_admitted + `{}` cross_split_quarantined + `{}` unknown_cost_excluded + `{}` duplicate_excluded + `{}` held_out_eval\n\
        - Held-out `evaluated_set_sha256`: `{}`\n\n\
        ## Arm Comparison across 5 OntoAxiom Axiom Types (`subclass`, `disjoint`, `subproperty`, `domain`, `range`)\n\n\
        | Arm | Kind | Verdict | Eval/Total | TP/FP/FN/TN | Precision (bps) | Recall (bps) | F1 (bps) | Delta vs Schema (bps) | Delta vs AutoOnto (bps) | Label Units | 6-Dim Cost | Cost/TP (milli) |\n\
        | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n",
        report.experiment_id,
        report.execution_mode,
        report.default_off_enforced,
        report.live_llm_execution_enabled,
        report.external_network_fetch_enabled,
        report.gold_withheld_from_inducer,
        report.author_claims_non_gating,
        cc.total_records,
        cc.train_admitted,
        cc.cross_split_quarantined,
        cc.unknown_cost_excluded,
        cc.duplicate_excluded,
        cc.held_out_eval,
        report.expected_eval_set_sha256,
    );

    for a in &report.arms {
        writeln!(
            md,
            "| {} | {} | {} | {}/{} | {}/{}/{}/{} | {} | {} | {} | {} | {} | {} | {} ({} unknown) | {} |",
            a.arm_id,
            a.kind.name(),
            a.verdict.name(),
            a.evaluated_count,
            a.eval_total,
            a.tp,
            a.fp,
            a.fn_count,
            a.tn,
            a.precision_bps.map_or_else(|| "n/a".into(), |v| v.to_string()),
            a.recall_bps.map_or_else(|| "n/a".into(), |v| v.to_string()),
            a.f1_bps.map_or_else(|| "n/a".into(), |v| v.to_string()),
            a.delta_f1_vs_schema_curated_bps
                .map_or_else(|| "n/a".into(), |v| v.to_string()),
            a.delta_f1_vs_auto_ontology_bps
                .map_or_else(|| "n/a".into(), |v| v.to_string()),
            a.actual_label_units,
            a.six_dim_exact_cost_total
                .map_or_else(|| format!("floor {}", a.six_dim_known_cost_floor), |v| v.to_string()),
            a.six_dim_unknown_dimensions,
            a.six_dim_cost_per_tp_milli
                .map_or_else(|| "n/a".into(), |v| v.to_string()),
        )
        .expect("String write");
    }

    md.push_str("\n## Functorial Migration & Negative Controls (`#17` / `#16`)\n\n");
    writeln!(
        md,
        "- Cohort import/evolution `{}` (`{} -> {}`): rows `source={}`, `Sigma_F={}`, `Delta_F(Sigma_F)={}`, `Pi_F={}` (dropped `{}`), `lossless={}`, `round_trip_unit_isomorphism={}`, `lineage_equivalence_preserved={}`\n\
        - Negative controls: `default_off_runtime_check_passed={}`, `leakage_quarantine_check_passed={}`, `lossless_migration_check_passed={}`, `lossy_orphan_migration_caught={}`, `unavailable_runtime_separated={}`\n",
        fm.mapping_id,
        fm.source_schema_id,
        fm.target_schema_id,
        fm.source_row_count,
        fm.sigma_row_count,
        fm.delta_sigma_row_count,
        fm.pi_row_count,
        fm.pi_dropped_rows,
        fm.lossless,
        fm.round_trip_unit_isomorphism,
        fm.lineage_equivalence_preserved,
        nc.default_off_runtime_check_passed,
        nc.leakage_quarantine_check_passed,
        nc.lossless_migration_check_passed,
        nc.lossy_orphan_migration_caught,
        nc.unavailable_runtime_separated,
    )
    .expect("String write");

    md.push_str(
        "Scope note: Pinned OntoAxiom (`arXiv:2512.05594`) and Functorial Data Migration (`arXiv:1602.03501`) references are strictly non-gating. No live external LLM API or network download executed. Empty `COMPLETE` confirms artifact publication only.\n",
    );
    md
}
