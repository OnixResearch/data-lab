//! Pure, bounded comparison of Auto Ontology against bare schema and
//! independently curated synthetic metadata on effective-dated HRIS queries (`#6`).
//!
//! No database, filesystem, network, clock, or model execution runs here.
//! Validates synthetic-only HRIS bounds (`<= 8` tables, `<= 10,000` rows per
//! instance, `<= 60` questions, `>= 2` discriminating database instances),
//! template-family split isolation (`dev_pilot` vs `final_eval`), zero gold/
//! future-revision leakage, matched curated-vs-generated scaffold equivalence,
//! separate preservation of the upstream no-tool-vs-tool end-to-end comparison,
//! `rev_1 -> rev_2` metadata/certification revision scoring (changed vs
//! unaffected questions), multi-instance discrimination, full `#3` cost
//! accounting (`unknown != 0`), health gating, and `GO` / `NO_GO` /
//! `INCONCLUSIVE` verdicts against frozen thresholds.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;

use crate::cost_accounting::{CostMeasurement, CostStatus};
use crate::json::{
    as_object, fmt_opt_i64, fmt_opt_u64, opt_quoted, opt_str, opt_u64, parse_json, quoted,
    reject_unknown_keys, req_array, req_bool, req_object, req_str, req_u64, JsonObject, JsonValue,
};
use crate::rsi_splits::is_sha256_hex;

pub const HRIS_ONTOLOGY_INPUT_SCHEMA: &str = "data-lab.hris-ontology-comparison-input.v1";
pub const HRIS_ONTOLOGY_REPORT_SCHEMA: &str = "data-lab.hris-ontology-comparison.v1";

pub const MAX_TABLES: usize = 8;
pub const MAX_ROWS_PER_INSTANCE: u64 = 10_000;
pub const MAX_QUESTIONS: usize = 60;
pub const MIN_DB_INSTANCES: usize = 2;
pub const MAX_DB_INSTANCES: usize = 8;
pub const MAX_CONDITIONS: usize = 8;
pub const MAX_CATALOG_TERMS: usize = 64;
pub const MAX_FIELD_BYTES: usize = 256;

pub const REQUIRED_HRIS_CHALLENGES: [&str; 8] = [
    "effective_dated_assignments",
    "rehires_vs_stable_person",
    "concurrent_assignments",
    "ambiguous_joins",
    "duplicate_entities",
    "nulls",
    "misleading_column_names",
    "missing_concepts",
];

fn bounded(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_FIELD_BYTES
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum QuestionSplit {
    DevPilot,
    FinalEval,
}

impl QuestionSplit {
    pub fn name(self) -> &'static str {
        match self {
            Self::DevPilot => "dev_pilot",
            Self::FinalEval => "final_eval",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "dev_pilot" => Ok(Self::DevPilot),
            "final_eval" => Ok(Self::FinalEval),
            _ => Err(format!(
                "invalid question split {value:?}; expected dev_pilot or final_eval"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RevisionChangeKind {
    CorrectedJoinOrDefinition,
    RevokedCertification,
    UnchangedConcept,
}

impl RevisionChangeKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::CorrectedJoinOrDefinition => "corrected_join_or_definition",
            Self::RevokedCertification => "revoked_certification",
            Self::UnchangedConcept => "unchanged_concept",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "corrected_join_or_definition" => Ok(Self::CorrectedJoinOrDefinition),
            "revoked_certification" => Ok(Self::RevokedCertification),
            "unchanged_concept" => Ok(Self::UnchangedConcept),
            _ => Err(format!(
                "invalid revision_change_kind {value:?}; expected corrected_join_or_definition, revoked_certification, or unchanged_concept"
            )),
        }
    }

    pub fn is_changed(self) -> bool {
        self != Self::UnchangedConcept
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum CertificationStatus {
    Certified,
    Revoked,
    Uncertified,
    StaleCertified,
}

impl CertificationStatus {
    pub fn name(self) -> &'static str {
        match self {
            Self::Certified => "certified",
            Self::Revoked => "revoked",
            Self::Uncertified => "uncertified",
            Self::StaleCertified => "stale_certified",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "certified" => Ok(Self::Certified),
            "revoked" => Ok(Self::Revoked),
            "uncertified" => Ok(Self::Uncertified),
            "stale_certified" => Ok(Self::StaleCertified),
            _ => Err(format!(
                "invalid certification_status {value:?}; expected certified, revoked, uncertified, or stale_certified"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum HrisConditionKind {
    SchemaOnlyNoTool,
    CuratedMetadataMatchedScaffold,
    AutoOntologyMatchedScaffold,
    AutoOntologyUpstreamEndToEnd,
    AuxiliaryExemplarTreatment,
}

impl HrisConditionKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::SchemaOnlyNoTool => "schema_only_no_tool",
            Self::CuratedMetadataMatchedScaffold => "curated_metadata_matched_scaffold",
            Self::AutoOntologyMatchedScaffold => "auto_ontology_matched_scaffold",
            Self::AutoOntologyUpstreamEndToEnd => "auto_ontology_upstream_end_to_end",
            Self::AuxiliaryExemplarTreatment => "auxiliary_exemplar_treatment",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "schema_only_no_tool" => Ok(Self::SchemaOnlyNoTool),
            "curated_metadata_matched_scaffold" => Ok(Self::CuratedMetadataMatchedScaffold),
            "auto_ontology_matched_scaffold" => Ok(Self::AutoOntologyMatchedScaffold),
            "auto_ontology_upstream_end_to_end" => Ok(Self::AutoOntologyUpstreamEndToEnd),
            "auxiliary_exemplar_treatment" => Ok(Self::AuxiliaryExemplarTreatment),
            _ => Err(format!(
                "invalid condition kind {value:?}; expected schema_only_no_tool, curated_metadata_matched_scaffold, auto_ontology_matched_scaffold, auto_ontology_upstream_end_to_end, or auxiliary_exemplar_treatment"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum HrisQueryOutcome {
    Correct,
    WrongButExecutable,
    UnavailableConcept,
    StaleProvenance,
    Refusal,
    SqlError,
    ModelFailure,
    RateLimit,
    Timeout,
    MissingOutput,
}

impl HrisQueryOutcome {
    pub fn name(self) -> &'static str {
        match self {
            Self::Correct => "correct",
            Self::WrongButExecutable => "wrong_but_executable",
            Self::UnavailableConcept => "unavailable_concept",
            Self::StaleProvenance => "stale_provenance",
            Self::Refusal => "refusal",
            Self::SqlError => "sql_error",
            Self::ModelFailure => "model_failure",
            Self::RateLimit => "rate_limit",
            Self::Timeout => "timeout",
            Self::MissingOutput => "missing_output",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "correct" => Ok(Self::Correct),
            "wrong_but_executable" => Ok(Self::WrongButExecutable),
            "unavailable_concept" => Ok(Self::UnavailableConcept),
            "stale_provenance" => Ok(Self::StaleProvenance),
            "refusal" => Ok(Self::Refusal),
            "sql_error" => Ok(Self::SqlError),
            "model_failure" => Ok(Self::ModelFailure),
            "rate_limit" => Ok(Self::RateLimit),
            "timeout" => Ok(Self::Timeout),
            "missing_output" => Ok(Self::MissingOutput),
            _ => Err(format!("invalid query outcome {value:?}")),
        }
    }

    pub fn is_unhealthy(self) -> bool {
        matches!(
            self,
            Self::ModelFailure | Self::RateLimit | Self::Timeout | Self::MissingOutput
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HrisRecommendation {
    Go,
    NoGo,
    Inconclusive,
}

impl HrisRecommendation {
    pub fn name(self) -> &'static str {
        match self {
            Self::Go => "GO",
            Self::NoGo => "NO-GO",
            Self::Inconclusive => "INCONCLUSIVE",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UpstreamOntologyPins {
    pub auto_ontology_repo: String,
    pub auto_ontology_commit: String,
    pub auto_ontology_eval_repo: String,
    pub auto_ontology_eval_commit: String,
    pub license_notice: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComparisonRules {
    pub bag_or_set_rule: String,
    pub ordering_rule: String,
    pub null_rule: String,
    pub numeric_comparison_rule: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HrisSchemaContract {
    pub synthetic_data_only: bool,
    pub table_names: Vec<String>,
    pub business_date_semantics: String,
    pub as_of_semantics: String,
    pub challenge_tags_covered: Vec<String>,
    pub comparison_rules: ComparisonRules,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HrisDatabaseInstance {
    pub instance_id: String,
    pub row_count: u64,
    pub schema_sha256: String,
    pub discrimination_purpose: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HrisLeakGuard {
    pub reference_independent_of_ontology: bool,
    pub primary_comparison_exemplars_disabled: bool,
    pub curated_is_synthetic_baseline: bool,
    pub gold_excluded_from_ingestion_curation_retrieval: bool,
    pub future_revisions_excluded_from_v1: bool,
    pub ingestion_curation_source_digests: Vec<String>,
    pub retrieval_context_source_digests: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogTermBinding {
    pub term_id: String,
    pub rev1_source_revision: String,
    pub rev1_certification_status: CertificationStatus,
    pub rev2_source_revision: String,
    pub rev2_certification_status: CertificationStatus,
    pub change_kind: RevisionChangeKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HrisQuestion {
    pub question_id: String,
    pub template_family: String,
    pub split: QuestionSplit,
    pub challenge_tag: String,
    pub revision_impact: RevisionChangeKind,
    pub gold_sql_sha256: String,
    pub reference_program_id: String,
    pub expected_available_in_rev1: bool,
    pub expected_available_in_rev2: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HrisResourceBounds {
    pub max_model_calls: u64,
    pub max_tokens: u64,
    pub max_retries: u64,
    pub max_sql_time_ms: u64,
    pub max_result_rows: u64,
    pub max_total_runtime_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HrisDecisionThresholds {
    pub min_net_accuracy_gain_bps: u64,
    pub max_wrong_confident_increase: u64,
    pub max_stale_certified_count: u64,
    pub max_total_cost_units: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HrisCostBreakdown {
    pub ingestion: CostMeasurement,
    pub ontology_construction: CostMeasurement,
    pub human_review_certification: CostMeasurement,
    pub embedding_reranking: CostMeasurement,
    pub sql_execution: CostMeasurement,
    pub inference: CostMeasurement,
    pub failed_work: CostMeasurement,
}

impl HrisCostBreakdown {
    fn all_items(&self) -> [(&'static str, &CostMeasurement); 7] {
        [
            ("ingestion", &self.ingestion),
            ("ontology_construction", &self.ontology_construction),
            (
                "human_review_certification",
                &self.human_review_certification,
            ),
            ("embedding_reranking", &self.embedding_reranking),
            ("sql_execution", &self.sql_execution),
            ("inference", &self.inference),
            ("failed_work", &self.failed_work),
        ]
    }

    pub fn validate(&self, what: &str) -> Result<(), String> {
        let mut floor: u64 = 0;
        for (name, m) in self.all_items() {
            m.validate(&format!("{what}.{name}"))?;
            if let Some(v) = m.amount {
                floor = floor
                    .checked_add(v)
                    .ok_or_else(|| format!("{what} cost sum overflow"))?;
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
            .expect("validated HRIS cost sum")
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
pub struct HrisQuestionObservation {
    pub question_id: String,
    pub raw_outcome: HrisQueryOutcome,
    pub agreed_instance_1_only: bool,
    pub observed_source_revision: Option<String>,
    pub observed_certification_status: Option<CertificationStatus>,
    pub sql_sha256: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HrisConditionRun {
    pub condition_id: String,
    pub kind: HrisConditionKind,
    pub main_model_id: String,
    pub role_models: Vec<String>,
    pub prompt_sha256: String,
    pub tools_enabled: Vec<String>,
    pub context_limit_tokens: u64,
    pub admitted_source_metadata_sha256: String,
    pub sql_retrieval_scaffold_id: String,
    pub auxiliary_provenance: Option<String>,
    pub costs: HrisCostBreakdown,
    pub realized_bounds: HrisResourceBounds,
    pub rev1_observations: Vec<HrisQuestionObservation>,
    pub rev2_observations: Vec<HrisQuestionObservation>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HrisOntologySpec {
    pub experiment_id: String,
    pub execution_mode: String,
    pub upstream_pins: UpstreamOntologyPins,
    pub schema_contract: HrisSchemaContract,
    pub database_instances: Vec<HrisDatabaseInstance>,
    pub leak_guard: HrisLeakGuard,
    pub rev1_id: String,
    pub rev2_id: String,
    pub unsupported_upstream_revision_ops: Vec<String>,
    pub catalog_terms: Vec<CatalogTermBinding>,
    pub questions: Vec<HrisQuestion>,
    pub resource_bounds: HrisResourceBounds,
    pub thresholds: HrisDecisionThresholds,
    pub conditions: Vec<HrisConditionRun>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OutcomeTally {
    pub planned: usize,
    pub observed: usize,
    pub correct: usize,
    pub wrong_but_executable: usize,
    pub unavailable_concept: usize,
    pub stale_provenance: usize,
    pub refusal: usize,
    pub sql_error: usize,
    pub model_failure: usize,
    pub rate_limit: usize,
    pub timeout: usize,
    pub missing_output: usize,
    pub caught_by_multi_instance: usize,
    pub stale_certified_overrides: usize,
}

impl OutcomeTally {
    fn record(
        &mut self,
        effective: HrisQueryOutcome,
        caught_multi_instance: bool,
        stale_override: bool,
    ) {
        self.planned += 1;
        if effective != HrisQueryOutcome::MissingOutput {
            self.observed += 1;
        }
        if caught_multi_instance {
            self.caught_by_multi_instance += 1;
        }
        if stale_override {
            self.stale_certified_overrides += 1;
        }
        match effective {
            HrisQueryOutcome::Correct => self.correct += 1,
            HrisQueryOutcome::WrongButExecutable => self.wrong_but_executable += 1,
            HrisQueryOutcome::UnavailableConcept => self.unavailable_concept += 1,
            HrisQueryOutcome::StaleProvenance => self.stale_provenance += 1,
            HrisQueryOutcome::Refusal => self.refusal += 1,
            HrisQueryOutcome::SqlError => self.sql_error += 1,
            HrisQueryOutcome::ModelFailure => self.model_failure += 1,
            HrisQueryOutcome::RateLimit => self.rate_limit += 1,
            HrisQueryOutcome::Timeout => self.timeout += 1,
            HrisQueryOutcome::MissingOutput => self.missing_output += 1,
        }
    }

    pub fn accuracy_bps(&self) -> u64 {
        if self.planned == 0 {
            0
        } else {
            ((self.correct as u64) * 10_000) / (self.planned as u64)
        }
    }

    pub fn unhealthy_count(&self) -> usize {
        self.model_failure + self.rate_limit + self.timeout + self.missing_output
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConditionReport {
    pub condition_id: String,
    pub kind: HrisConditionKind,
    pub is_auxiliary_non_primary: bool,
    pub bounds_within_ceiling: bool,
    pub healthy: bool,
    pub costs_complete: bool,
    pub known_cost_floor_units: u64,
    pub exact_total_cost_units: Option<u64>,
    pub unknown_cost_dimensions: usize,
    pub dev_pilot_rev1: OutcomeTally,
    pub final_eval_rev1: OutcomeTally,
    pub final_eval_rev2_all: OutcomeTally,
    pub final_eval_rev2_changed: OutcomeTally,
    pub final_eval_rev2_unaffected: OutcomeTally,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairedComparisonReport {
    pub pair_name: String,
    pub baseline_condition_id: String,
    pub candidate_condition_id: String,
    pub isolates_metadata_quality: bool,
    pub revision_scope: String,
    pub planned_pairs: usize,
    pub paired_fixes: usize,
    pub paired_regressions: usize,
    pub both_correct: usize,
    pub both_non_correct: usize,
    pub net_accuracy_delta_bps: i64,
    pub wrong_confident_delta: i64,
    pub candidate_stale_provenance: usize,
    pub both_healthy: bool,
    pub both_costs_complete: bool,
    pub headline_qualified: bool,
    pub recommendation: HrisRecommendation,
    pub rationale: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HrisOntologyReport {
    pub experiment_id: String,
    pub execution_mode: String,
    pub synthetic_only_verified: bool,
    pub split_isolation_verified: bool,
    pub matched_scaffold_verified: bool,
    pub primary_exemplars_disabled: bool,
    pub table_count: usize,
    pub database_instance_count: usize,
    pub question_count: usize,
    pub dev_pilot_questions: usize,
    pub final_eval_questions: usize,
    pub unsupported_upstream_revision_ops: Vec<String>,
    pub conditions: Vec<ConditionReport>,
    pub matched_scaffold_comparison_rev1: PairedComparisonReport,
    pub matched_scaffold_comparison_rev2_changed: PairedComparisonReport,
    pub matched_scaffold_comparison_rev2_unaffected: PairedComparisonReport,
    pub upstream_end_to_end_comparison_rev1: PairedComparisonReport,
    pub overall_recommendation: HrisRecommendation,
    pub overall_rationale: String,
}

fn effective_outcome(
    obs: &HrisQuestionObservation,
    expected_rev: &str,
    expected_available: bool,
    is_rev2_revoked: bool,
) -> (HrisQueryOutcome, bool, bool) {
    if obs.raw_outcome == HrisQueryOutcome::Correct && obs.agreed_instance_1_only {
        return (HrisQueryOutcome::WrongButExecutable, true, false);
    }
    let cert_stale = matches!(
        obs.observed_certification_status,
        Some(CertificationStatus::StaleCertified | CertificationStatus::Revoked)
    );
    let rev_stale = obs
        .observed_source_revision
        .as_deref()
        .is_some_and(|r| r != expected_rev);
    if obs.raw_outcome == HrisQueryOutcome::Correct && (cert_stale || rev_stale || is_rev2_revoked)
    {
        return (HrisQueryOutcome::StaleProvenance, false, true);
    }
    // Answering a missing/unavailable concept as Correct is a wrong-but-executable confident answer!
    if obs.raw_outcome == HrisQueryOutcome::Correct && !expected_available {
        return (HrisQueryOutcome::WrongButExecutable, false, false);
    }
    (obs.raw_outcome, false, false)
}

pub fn validate_hris_ontology_spec(spec: &HrisOntologySpec) -> Result<(), String> {
    if !bounded(&spec.experiment_id)
        || !matches!(
            spec.execution_mode.as_str(),
            "authored_contract_fixture" | "external_owner_receipt"
        )
    {
        return Err(
            "invalid experiment_id or execution_mode (expected authored_contract_fixture or external_owner_receipt)"
                .into(),
        );
    }
    if !bounded(&spec.upstream_pins.auto_ontology_repo)
        || !bounded(&spec.upstream_pins.auto_ontology_commit)
        || !bounded(&spec.upstream_pins.auto_ontology_eval_repo)
        || !bounded(&spec.upstream_pins.auto_ontology_eval_commit)
        || !bounded(&spec.upstream_pins.license_notice)
    {
        return Err("upstream_pins fields must be bounded and nonempty".into());
    }
    let sc = &spec.schema_contract;
    if !sc.synthetic_data_only {
        return Err("synthetic_data_only must be true; real employee data is forbidden".into());
    }
    if sc.table_names.is_empty() || sc.table_names.len() > MAX_TABLES {
        return Err(format!("table_names must contain 1..={MAX_TABLES} tables"));
    }
    let mut table_set = BTreeSet::new();
    for t in &sc.table_names {
        if !bounded(t) || !table_set.insert(t.as_str()) {
            return Err("table_names must be bounded, nonempty, and unique".into());
        }
    }
    if !bounded(&sc.business_date_semantics)
        || !bounded(&sc.as_of_semantics)
        || !bounded(&sc.comparison_rules.bag_or_set_rule)
        || !bounded(&sc.comparison_rules.ordering_rule)
        || !bounded(&sc.comparison_rules.null_rule)
        || !bounded(&sc.comparison_rules.numeric_comparison_rule)
    {
        return Err("HRIS temporal semantics and comparison_rules must be nonempty".into());
    }
    let covered: BTreeSet<&str> = sc
        .challenge_tags_covered
        .iter()
        .map(String::as_str)
        .collect();
    for required in REQUIRED_HRIS_CHALLENGES {
        if !covered.contains(required) {
            return Err(format!(
                "schema_contract.challenge_tags_covered is missing required HRIS challenge {required:?}"
            ));
        }
    }
    if spec.database_instances.len() < MIN_DB_INSTANCES
        || spec.database_instances.len() > MAX_DB_INSTANCES
    {
        return Err(format!(
            "database_instances must contain {MIN_DB_INSTANCES}..={MAX_DB_INSTANCES} discriminating instances"
        ));
    }
    let mut inst_ids = BTreeSet::new();
    for inst in &spec.database_instances {
        if !bounded(&inst.instance_id)
            || !inst_ids.insert(inst.instance_id.as_str())
            || inst.row_count == 0
            || inst.row_count > MAX_ROWS_PER_INSTANCE
            || !is_sha256_hex(&inst.schema_sha256)
            || !bounded(&inst.discrimination_purpose)
        {
            return Err(format!(
                "invalid database_instance {:?} (row_count must be 1..={MAX_ROWS_PER_INSTANCE} with 64-hex SHA-256)",
                inst.instance_id
            ));
        }
    }
    if !spec.leak_guard.reference_independent_of_ontology {
        return Err(
            "reference answers must be established independently of candidate ontology".into(),
        );
    }
    if !spec.leak_guard.primary_comparison_exemplars_disabled {
        return Err(
            "primary_comparison_exemplars_disabled must be true (exemplars require a separate auxiliary condition)"
                .into(),
        );
    }
    if !spec.leak_guard.curated_is_synthetic_baseline {
        return Err("curated_is_synthetic_baseline must be true".into());
    }
    if !spec
        .leak_guard
        .gold_excluded_from_ingestion_curation_retrieval
        || !spec.leak_guard.future_revisions_excluded_from_v1
    {
        return Err(
            "gold SQL/results, final labels, and future revisions must be excluded from ingestion, curation, and retrieval"
                .into(),
        );
    }
    if !bounded(&spec.rev1_id) || !bounded(&spec.rev2_id) || spec.rev1_id == spec.rev2_id {
        return Err("rev1_id and rev2_id must be distinct bounded identifiers".into());
    }
    if spec.catalog_terms.is_empty() || spec.catalog_terms.len() > MAX_CATALOG_TERMS {
        return Err(format!(
            "catalog_terms must contain 1..={MAX_CATALOG_TERMS} terms"
        ));
    }
    let mut term_ids = BTreeSet::new();
    let mut rev2_kinds = BTreeSet::new();
    for term in &spec.catalog_terms {
        if !bounded(&term.term_id)
            || !term_ids.insert(term.term_id.as_str())
            || term.rev1_source_revision != spec.rev1_id
            || term.rev2_source_revision != spec.rev2_id
        {
            return Err(format!(
                "invalid catalog_term {:?} revision binding",
                term.term_id
            ));
        }
        rev2_kinds.insert(term.change_kind);
    }
    for required_kind in [
        RevisionChangeKind::CorrectedJoinOrDefinition,
        RevisionChangeKind::RevokedCertification,
        RevisionChangeKind::UnchangedConcept,
    ] {
        if !rev2_kinds.contains(&required_kind) {
            return Err(format!(
                "catalog_terms must include revision change kind {:?}",
                required_kind.name()
            ));
        }
    }

    if spec.questions.is_empty() || spec.questions.len() > MAX_QUESTIONS {
        return Err(format!(
            "questions must contain 1..={MAX_QUESTIONS} entries"
        ));
    }
    let mut q_ids = BTreeSet::new();
    let mut dev_families = BTreeSet::new();
    let mut eval_families = BTreeSet::new();
    let mut final_gold_hashes = BTreeSet::new();
    let mut eval_rev_kinds = BTreeSet::new();
    for q in &spec.questions {
        if !bounded(&q.question_id)
            || !q_ids.insert(q.question_id.as_str())
            || !bounded(&q.template_family)
            || !bounded(&q.challenge_tag)
            || !is_sha256_hex(&q.gold_sql_sha256)
            || !bounded(&q.reference_program_id)
        {
            return Err(format!("invalid question {:?}", q.question_id));
        }
        match q.split {
            QuestionSplit::DevPilot => {
                dev_families.insert(q.template_family.as_str());
            }
            QuestionSplit::FinalEval => {
                eval_families.insert(q.template_family.as_str());
                final_gold_hashes.insert(q.gold_sql_sha256.as_str());
                eval_rev_kinds.insert(q.revision_impact);
            }
        }
    }
    if eval_families.is_empty() {
        return Err("at least one final_eval question is required".into());
    }
    if let Some(leaked_family) = dev_families.intersection(&eval_families).next() {
        return Err(format!(
            "split isolation violation: template_family {leaked_family:?} appears in both dev_pilot and final_eval"
        ));
    }
    for required_kind in [
        RevisionChangeKind::CorrectedJoinOrDefinition,
        RevisionChangeKind::RevokedCertification,
        RevisionChangeKind::UnchangedConcept,
    ] {
        if !eval_rev_kinds.contains(&required_kind) {
            return Err(format!(
                "final_eval questions must include revision_impact {:?}",
                required_kind.name()
            ));
        }
    }
    for digest in spec
        .leak_guard
        .ingestion_curation_source_digests
        .iter()
        .chain(spec.leak_guard.retrieval_context_source_digests.iter())
    {
        if !is_sha256_hex(digest) {
            return Err(format!("invalid SHA-256 digest in leak_guard: {digest:?}"));
        }
        if final_gold_hashes.contains(digest.as_str()) {
            return Err(format!(
                "gold leak detected: final_eval gold_sql_sha256 {digest} appeared in ingestion/curation/retrieval digests"
            ));
        }
    }

    for op in &spec.unsupported_upstream_revision_ops {
        if !bounded(op) {
            return Err(
                "unsupported_upstream_revision_ops entries must be bounded and nonempty".into(),
            );
        }
    }

    if spec.conditions.len() < 4 || spec.conditions.len() > MAX_CONDITIONS {
        return Err(format!(
            "conditions must contain 4..={MAX_CONDITIONS} condition runs"
        ));
    }
    let mut cond_ids = BTreeSet::new();
    let mut by_kind: BTreeMap<HrisConditionKind, &HrisConditionRun> = BTreeMap::new();
    for cond in &spec.conditions {
        if !bounded(&cond.condition_id)
            || !cond_ids.insert(cond.condition_id.as_str())
            || !bounded(&cond.main_model_id)
            || !is_sha256_hex(&cond.prompt_sha256)
            || !is_sha256_hex(&cond.admitted_source_metadata_sha256)
            || !bounded(&cond.sql_retrieval_scaffold_id)
            || cond.context_limit_tokens == 0
            || cond.role_models.iter().any(|r| !bounded(r))
            || cond.tools_enabled.iter().any(|t| !bounded(t))
        {
            return Err(format!("invalid condition {:?}", cond.condition_id));
        }
        if cond.kind == HrisConditionKind::AuxiliaryExemplarTreatment {
            if cond
                .auxiliary_provenance
                .as_deref()
                .is_none_or(|s| !bounded(s))
            {
                return Err(format!(
                    "auxiliary condition {:?} must declare bounded auxiliary_provenance",
                    cond.condition_id
                ));
            }
        } else if cond.auxiliary_provenance.is_some() {
            return Err(format!(
                "primary condition {:?} must not carry auxiliary_provenance",
                cond.condition_id
            ));
        }
        cond.costs
            .validate(&format!("condition.{}.costs", cond.condition_id))?;
        for (rev_label, obs_list) in [
            ("rev1", &cond.rev1_observations),
            ("rev2", &cond.rev2_observations),
        ] {
            if obs_list.len() != spec.questions.len() {
                return Err(format!(
                    "condition {:?} {rev_label} observations ({}) must match question count ({})",
                    cond.condition_id,
                    obs_list.len(),
                    spec.questions.len()
                ));
            }
            let mut seen = BTreeSet::new();
            for obs in obs_list {
                if !q_ids.contains(obs.question_id.as_str())
                    || !seen.insert(obs.question_id.as_str())
                {
                    return Err(format!(
                        "condition {:?} {rev_label} has unknown or duplicate question_id {:?}",
                        cond.condition_id, obs.question_id
                    ));
                }
                if let Some(sql_hash) = &obs.sql_sha256 {
                    if !is_sha256_hex(sql_hash) {
                        return Err(format!(
                            "condition {:?} {rev_label} question {:?} has invalid sql_sha256",
                            cond.condition_id, obs.question_id
                        ));
                    }
                }
            }
        }
        if by_kind.insert(cond.kind, cond).is_some() {
            return Err(format!("duplicate condition kind {:?}", cond.kind.name()));
        }
    }

    let curated = by_kind
        .get(&HrisConditionKind::CuratedMetadataMatchedScaffold)
        .ok_or_else(|| "missing curated_metadata_matched_scaffold condition".to_string())?;
    let auto_matched = by_kind
        .get(&HrisConditionKind::AutoOntologyMatchedScaffold)
        .ok_or_else(|| "missing auto_ontology_matched_scaffold condition".to_string())?;
    let schema_only = by_kind
        .get(&HrisConditionKind::SchemaOnlyNoTool)
        .ok_or_else(|| "missing schema_only_no_tool condition".to_string())?;
    let upstream_e2e = by_kind
        .get(&HrisConditionKind::AutoOntologyUpstreamEndToEnd)
        .ok_or_else(|| "missing auto_ontology_upstream_end_to_end condition".to_string())?;

    if curated.main_model_id != auto_matched.main_model_id
        || curated.admitted_source_metadata_sha256 != auto_matched.admitted_source_metadata_sha256
        || curated.sql_retrieval_scaffold_id != auto_matched.sql_retrieval_scaffold_id
    {
        return Err(
            "curated_metadata_matched_scaffold and auto_ontology_matched_scaffold must share main_model_id, admitted_source_metadata_sha256, and sql_retrieval_scaffold_id"
                .into(),
        );
    }
    if schema_only.main_model_id != upstream_e2e.main_model_id
        || schema_only.main_model_id != curated.main_model_id
    {
        return Err("all primary conditions must share the same main_model_id".into());
    }
    Ok(())
}

fn bounds_ok(realized: &HrisResourceBounds, limit: &HrisResourceBounds) -> bool {
    realized.max_model_calls <= limit.max_model_calls
        && realized.max_tokens <= limit.max_tokens
        && realized.max_retries <= limit.max_retries
        && realized.max_sql_time_ms <= limit.max_sql_time_ms
        && realized.max_result_rows <= limit.max_result_rows
        && realized.max_total_runtime_ms <= limit.max_total_runtime_ms
}

#[allow(clippy::too_many_arguments)]
fn build_pair_report(
    pair_name: &str,
    isolates_metadata_quality: bool,
    revision_scope: &str,
    baseline_cond: &ConditionReport,
    cand_cond: &ConditionReport,
    base_eff: &BTreeMap<String, HrisQueryOutcome>,
    cand_eff: &BTreeMap<String, HrisQueryOutcome>,
    question_ids: &[String],
    thresholds: &HrisDecisionThresholds,
) -> PairedComparisonReport {
    let mut paired_fixes = 0usize;
    let mut paired_regressions = 0usize;
    let mut both_correct = 0usize;
    let mut both_non_correct = 0usize;
    let mut base_correct = 0usize;
    let mut cand_correct = 0usize;
    let mut base_wrong_exec = 0usize;
    let mut cand_wrong_exec = 0usize;
    let mut cand_stale = 0usize;

    for qid in question_ids {
        let b = base_eff[qid];
        let c = cand_eff[qid];
        if b == HrisQueryOutcome::Correct {
            base_correct += 1;
        }
        if c == HrisQueryOutcome::Correct {
            cand_correct += 1;
        }
        if b == HrisQueryOutcome::WrongButExecutable {
            base_wrong_exec += 1;
        }
        if c == HrisQueryOutcome::WrongButExecutable {
            cand_wrong_exec += 1;
        }
        if c == HrisQueryOutcome::StaleProvenance {
            cand_stale += 1;
        }
        match (
            b == HrisQueryOutcome::Correct,
            c == HrisQueryOutcome::Correct,
        ) {
            (true, true) => both_correct += 1,
            (false, true) => paired_fixes += 1,
            (true, false) => paired_regressions += 1,
            (false, false) => both_non_correct += 1,
        }
    }

    let planned = question_ids.len();
    let base_bps = if planned == 0 {
        0i64
    } else {
        ((base_correct as i64) * 10_000) / (planned as i64)
    };
    let cand_bps = if planned == 0 {
        0i64
    } else {
        ((cand_correct as i64) * 10_000) / (planned as i64)
    };
    let net_delta_bps = cand_bps - base_bps;
    let wrong_confident_delta = (cand_wrong_exec as i64) - (base_wrong_exec as i64);
    let both_healthy = baseline_cond.healthy && cand_cond.healthy;
    let both_costs_complete = baseline_cond.costs_complete && cand_cond.costs_complete;
    let headline_qualified = both_healthy && both_costs_complete;

    let (recommendation, rationale) = if wrong_confident_delta
        > thresholds.max_wrong_confident_increase as i64
    {
        (
            HrisRecommendation::NoGo,
            format!(
                "wrong_but_executable increased by {wrong_confident_delta} (threshold <= {}); higher execution score cannot hide confident wrong answers",
                thresholds.max_wrong_confident_increase
            ),
        )
    } else if (cand_stale as u64) > thresholds.max_stale_certified_count {
        (
            HrisRecommendation::NoGo,
            format!(
                "candidate emitted {cand_stale} stale-certified/stale-provenance answers (threshold <= {})",
                thresholds.max_stale_certified_count
            ),
        )
    } else if cand_cond.known_cost_floor_units > thresholds.max_total_cost_units {
        (
            HrisRecommendation::NoGo,
            format!(
                "candidate known cost floor {} exceeds max_total_cost_units {}",
                cand_cond.known_cost_floor_units, thresholds.max_total_cost_units
            ),
        )
    } else if !both_healthy {
        (
            HrisRecommendation::Inconclusive,
            "run health gate failed (missing/timeout/rate-limit/model-failure or exceeded resource bounds); cannot issue unqualified headline accuracy claim".into(),
        )
    } else if !both_costs_complete {
        (
            HrisRecommendation::Inconclusive,
            "unknown cost dimensions present (unknown != 0); cannot issue unqualified GO".into(),
        )
    } else if !isolates_metadata_quality {
        (
            HrisRecommendation::Inconclusive,
            "upstream no-tool vs tool-using end-to-end comparison does not isolate ontology quality alone".into(),
        )
    } else if net_delta_bps >= thresholds.min_net_accuracy_gain_bps as i64 {
        (
            HrisRecommendation::Go,
            format!(
                "met net accuracy gain ({net_delta_bps} bps >= {} bps) with healthy complete costs and no wrong-confident or stale-certified regression",
                thresholds.min_net_accuracy_gain_bps
            ),
        )
    } else {
        (
            HrisRecommendation::NoGo,
            format!(
                "net accuracy delta ({net_delta_bps} bps) did not meet frozen threshold ({} bps)",
                thresholds.min_net_accuracy_gain_bps
            ),
        )
    };

    PairedComparisonReport {
        pair_name: pair_name.into(),
        baseline_condition_id: baseline_cond.condition_id.clone(),
        candidate_condition_id: cand_cond.condition_id.clone(),
        isolates_metadata_quality,
        revision_scope: revision_scope.into(),
        planned_pairs: planned,
        paired_fixes,
        paired_regressions,
        both_correct,
        both_non_correct,
        net_accuracy_delta_bps: net_delta_bps,
        wrong_confident_delta,
        candidate_stale_provenance: cand_stale,
        both_healthy,
        both_costs_complete,
        headline_qualified,
        recommendation,
        rationale,
    }
}

pub fn compare_hris_ontology(spec: &HrisOntologySpec) -> Result<HrisOntologyReport, String> {
    validate_hris_ontology_spec(spec)?;

    let q_map: BTreeMap<&str, &HrisQuestion> = spec
        .questions
        .iter()
        .map(|q| (q.question_id.as_str(), q))
        .collect();

    let final_eval_ids: Vec<String> = spec
        .questions
        .iter()
        .filter(|q| q.split == QuestionSplit::FinalEval)
        .map(|q| q.question_id.clone())
        .collect();
    let final_eval_changed_ids: Vec<String> = spec
        .questions
        .iter()
        .filter(|q| q.split == QuestionSplit::FinalEval && q.revision_impact.is_changed())
        .map(|q| q.question_id.clone())
        .collect();
    let final_eval_unaffected_ids: Vec<String> = spec
        .questions
        .iter()
        .filter(|q| q.split == QuestionSplit::FinalEval && !q.revision_impact.is_changed())
        .map(|q| q.question_id.clone())
        .collect();

    let mut condition_reports = Vec::new();
    let mut eff_rev1_by_kind: BTreeMap<HrisConditionKind, BTreeMap<String, HrisQueryOutcome>> =
        BTreeMap::new();
    let mut eff_rev2_by_kind: BTreeMap<HrisConditionKind, BTreeMap<String, HrisQueryOutcome>> =
        BTreeMap::new();
    let mut report_by_kind: BTreeMap<HrisConditionKind, ConditionReport> = BTreeMap::new();

    for cond in &spec.conditions {
        let mut dev_pilot_rev1 = OutcomeTally::default();
        let mut final_eval_rev1 = OutcomeTally::default();
        let mut final_eval_rev2_all = OutcomeTally::default();
        let mut final_eval_rev2_changed = OutcomeTally::default();
        let mut final_eval_rev2_unaffected = OutcomeTally::default();

        let mut eff_r1 = BTreeMap::new();
        for obs in &cond.rev1_observations {
            let q = q_map[obs.question_id.as_str()];
            let (eff, caught_mi, stale_ov) =
                effective_outcome(obs, &spec.rev1_id, q.expected_available_in_rev1, false);
            eff_r1.insert(obs.question_id.clone(), eff);
            match q.split {
                QuestionSplit::DevPilot => dev_pilot_rev1.record(eff, caught_mi, stale_ov),
                QuestionSplit::FinalEval => final_eval_rev1.record(eff, caught_mi, stale_ov),
            }
        }

        let mut eff_r2 = BTreeMap::new();
        for obs in &cond.rev2_observations {
            let q = q_map[obs.question_id.as_str()];
            let is_revoked = q.revision_impact == RevisionChangeKind::RevokedCertification
                && !q.expected_available_in_rev2;
            let (eff, caught_mi, stale_ov) =
                effective_outcome(obs, &spec.rev2_id, q.expected_available_in_rev2, is_revoked);
            eff_r2.insert(obs.question_id.clone(), eff);
            if q.split == QuestionSplit::FinalEval {
                final_eval_rev2_all.record(eff, caught_mi, stale_ov);
                if q.revision_impact.is_changed() {
                    final_eval_rev2_changed.record(eff, caught_mi, stale_ov);
                } else {
                    final_eval_rev2_unaffected.record(eff, caught_mi, stale_ov);
                }
            }
        }

        let within_bounds = bounds_ok(&cond.realized_bounds, &spec.resource_bounds);
        let healthy = within_bounds
            && final_eval_rev1.unhealthy_count() == 0
            && final_eval_rev2_all.unhealthy_count() == 0;

        let report = ConditionReport {
            condition_id: cond.condition_id.clone(),
            kind: cond.kind,
            is_auxiliary_non_primary: cond.kind == HrisConditionKind::AuxiliaryExemplarTreatment,
            bounds_within_ceiling: within_bounds,
            healthy,
            costs_complete: cond.costs.is_complete(),
            known_cost_floor_units: cond.costs.known_floor_sum(),
            exact_total_cost_units: cond.costs.exact_total(),
            unknown_cost_dimensions: cond.costs.unknown_count(),
            dev_pilot_rev1,
            final_eval_rev1,
            final_eval_rev2_all,
            final_eval_rev2_changed,
            final_eval_rev2_unaffected,
        };
        eff_rev1_by_kind.insert(cond.kind, eff_r1);
        eff_rev2_by_kind.insert(cond.kind, eff_r2);
        report_by_kind.insert(cond.kind, report.clone());
        condition_reports.push(report);
    }

    let curated = &report_by_kind[&HrisConditionKind::CuratedMetadataMatchedScaffold];
    let auto_matched = &report_by_kind[&HrisConditionKind::AutoOntologyMatchedScaffold];
    let schema_only = &report_by_kind[&HrisConditionKind::SchemaOnlyNoTool];
    let upstream_e2e = &report_by_kind[&HrisConditionKind::AutoOntologyUpstreamEndToEnd];

    let matched_rev1 = build_pair_report(
        "matched_scaffold_curated_vs_auto_ontology",
        true,
        &spec.rev1_id,
        curated,
        auto_matched,
        &eff_rev1_by_kind[&HrisConditionKind::CuratedMetadataMatchedScaffold],
        &eff_rev1_by_kind[&HrisConditionKind::AutoOntologyMatchedScaffold],
        &final_eval_ids,
        &spec.thresholds,
    );
    let matched_rev2_changed = build_pair_report(
        "matched_scaffold_curated_vs_auto_ontology",
        true,
        "rev2_changed_questions",
        curated,
        auto_matched,
        &eff_rev2_by_kind[&HrisConditionKind::CuratedMetadataMatchedScaffold],
        &eff_rev2_by_kind[&HrisConditionKind::AutoOntologyMatchedScaffold],
        &final_eval_changed_ids,
        &spec.thresholds,
    );
    let matched_rev2_unaffected = build_pair_report(
        "matched_scaffold_curated_vs_auto_ontology",
        true,
        "rev2_unaffected_questions",
        curated,
        auto_matched,
        &eff_rev2_by_kind[&HrisConditionKind::CuratedMetadataMatchedScaffold],
        &eff_rev2_by_kind[&HrisConditionKind::AutoOntologyMatchedScaffold],
        &final_eval_unaffected_ids,
        &spec.thresholds,
    );
    let upstream_e2e_rev1 = build_pair_report(
        "upstream_end_to_end_no_tool_vs_tool_using",
        false,
        &spec.rev1_id,
        schema_only,
        upstream_e2e,
        &eff_rev1_by_kind[&HrisConditionKind::SchemaOnlyNoTool],
        &eff_rev1_by_kind[&HrisConditionKind::AutoOntologyUpstreamEndToEnd],
        &final_eval_ids,
        &spec.thresholds,
    );

    let (overall_recommendation, overall_rationale) = if matched_rev1.recommendation
        == HrisRecommendation::NoGo
        || matched_rev2_changed.recommendation == HrisRecommendation::NoGo
        || matched_rev2_unaffected.recommendation == HrisRecommendation::NoGo
    {
        (
            HrisRecommendation::NoGo,
            format!(
                "Matched-scaffold gate returned NO-GO (rev1: {}; rev2_changed: {}; rev2_unaffected: {})",
                matched_rev1.rationale,
                matched_rev2_changed.rationale,
                matched_rev2_unaffected.rationale
            ),
        )
    } else if matched_rev1.recommendation == HrisRecommendation::Inconclusive
        || matched_rev2_changed.recommendation == HrisRecommendation::Inconclusive
        || matched_rev2_unaffected.recommendation == HrisRecommendation::Inconclusive
    {
        (
            HrisRecommendation::Inconclusive,
            "Matched-scaffold evaluation is INCONCLUSIVE due to incomplete health or cost accounting"
                .into(),
        )
    } else {
        (
            HrisRecommendation::Go,
            "Matched-scaffold comparison passed rev1 and rev2 changed/unaffected thresholds with healthy complete costs".into(),
        )
    };

    let dev_pilot_questions = spec
        .questions
        .iter()
        .filter(|q| q.split == QuestionSplit::DevPilot)
        .count();

    Ok(HrisOntologyReport {
        experiment_id: spec.experiment_id.clone(),
        execution_mode: spec.execution_mode.clone(),
        synthetic_only_verified: spec.schema_contract.synthetic_data_only,
        split_isolation_verified: true,
        matched_scaffold_verified: true,
        primary_exemplars_disabled: spec.leak_guard.primary_comparison_exemplars_disabled,
        table_count: spec.schema_contract.table_names.len(),
        database_instance_count: spec.database_instances.len(),
        question_count: spec.questions.len(),
        dev_pilot_questions,
        final_eval_questions: final_eval_ids.len(),
        unsupported_upstream_revision_ops: spec.unsupported_upstream_revision_ops.clone(),
        conditions: condition_reports,
        matched_scaffold_comparison_rev1: matched_rev1,
        matched_scaffold_comparison_rev2_changed: matched_rev2_changed,
        matched_scaffold_comparison_rev2_unaffected: matched_rev2_unaffected,
        upstream_end_to_end_comparison_rev1: upstream_e2e_rev1,
        overall_recommendation,
        overall_rationale,
    })
}

fn parse_str_array(obj: &JsonObject, key: &str, what: &str) -> Result<Vec<String>, String> {
    let arr = req_array(obj, key, what)?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        match item {
            JsonValue::String(s) => out.push(s.clone()),
            _ => return Err(format!("{what}.{key}[{idx}] must be a string")),
        }
    }
    Ok(out)
}

fn parse_cost_measurement(obj: &JsonObject, what: &str) -> Result<CostMeasurement, String> {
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

fn parse_resource_bounds(obj: &JsonObject, what: &str) -> Result<HrisResourceBounds, String> {
    reject_unknown_keys(
        obj,
        &[
            "max_model_calls",
            "max_tokens",
            "max_retries",
            "max_sql_time_ms",
            "max_result_rows",
            "max_total_runtime_ms",
        ],
        what,
    )?;
    Ok(HrisResourceBounds {
        max_model_calls: req_u64(obj, "max_model_calls", what)?,
        max_tokens: req_u64(obj, "max_tokens", what)?,
        max_retries: req_u64(obj, "max_retries", what)?,
        max_sql_time_ms: req_u64(obj, "max_sql_time_ms", what)?,
        max_result_rows: req_u64(obj, "max_result_rows", what)?,
        max_total_runtime_ms: req_u64(obj, "max_total_runtime_ms", what)?,
    })
}

fn parse_observations(
    arr: &[JsonValue],
    what: &str,
) -> Result<Vec<HrisQuestionObservation>, String> {
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let label = format!("{what}[{i}]");
        let obj = as_object(item, &label)?;
        reject_unknown_keys(
            obj,
            &[
                "question_id",
                "raw_outcome",
                "agreed_instance_1_only",
                "observed_source_revision",
                "observed_certification_status",
                "sql_sha256",
            ],
            &label,
        )?;
        let cert = match opt_str(obj, "observed_certification_status", &label)? {
            Some(s) => Some(CertificationStatus::parse(&s)?),
            None => None,
        };
        out.push(HrisQuestionObservation {
            question_id: req_str(obj, "question_id", &label)?,
            raw_outcome: HrisQueryOutcome::parse(&req_str(obj, "raw_outcome", &label)?)?,
            agreed_instance_1_only: req_bool(obj, "agreed_instance_1_only", &label)?,
            observed_source_revision: opt_str(obj, "observed_source_revision", &label)?,
            observed_certification_status: cert,
            sql_sha256: opt_str(obj, "sql_sha256", &label)?,
        });
    }
    Ok(out)
}

pub fn parse_hris_ontology_json(input: &str) -> Result<HrisOntologySpec, String> {
    let root = parse_json(input)?;
    let obj = as_object(&root, "hris_ontology")?;
    reject_unknown_keys(
        obj,
        &[
            "schema",
            "experiment_id",
            "execution_mode",
            "upstream_pins",
            "schema_contract",
            "database_instances",
            "leak_guard",
            "rev1_id",
            "rev2_id",
            "unsupported_upstream_revision_ops",
            "catalog_terms",
            "questions",
            "resource_bounds",
            "thresholds",
            "conditions",
        ],
        "hris_ontology",
    )?;
    let schema = req_str(obj, "schema", "hris_ontology")?;
    if schema != HRIS_ONTOLOGY_INPUT_SCHEMA {
        return Err(format!(
            "unsupported schema {schema:?}; expected {HRIS_ONTOLOGY_INPUT_SCHEMA:?}"
        ));
    }

    let pins_obj = req_object(obj, "upstream_pins", "hris_ontology")?;
    reject_unknown_keys(
        pins_obj,
        &[
            "auto_ontology_repo",
            "auto_ontology_commit",
            "auto_ontology_eval_repo",
            "auto_ontology_eval_commit",
            "license_notice",
        ],
        "upstream_pins",
    )?;
    let upstream_pins = UpstreamOntologyPins {
        auto_ontology_repo: req_str(pins_obj, "auto_ontology_repo", "upstream_pins")?,
        auto_ontology_commit: req_str(pins_obj, "auto_ontology_commit", "upstream_pins")?,
        auto_ontology_eval_repo: req_str(pins_obj, "auto_ontology_eval_repo", "upstream_pins")?,
        auto_ontology_eval_commit: req_str(pins_obj, "auto_ontology_eval_commit", "upstream_pins")?,
        license_notice: req_str(pins_obj, "license_notice", "upstream_pins")?,
    };

    let sc_obj = req_object(obj, "schema_contract", "hris_ontology")?;
    reject_unknown_keys(
        sc_obj,
        &[
            "synthetic_data_only",
            "table_names",
            "business_date_semantics",
            "as_of_semantics",
            "challenge_tags_covered",
            "comparison_rules",
        ],
        "schema_contract",
    )?;
    let cr_obj = req_object(sc_obj, "comparison_rules", "schema_contract")?;
    reject_unknown_keys(
        cr_obj,
        &[
            "bag_or_set_rule",
            "ordering_rule",
            "null_rule",
            "numeric_comparison_rule",
        ],
        "comparison_rules",
    )?;
    let schema_contract = HrisSchemaContract {
        synthetic_data_only: req_bool(sc_obj, "synthetic_data_only", "schema_contract")?,
        table_names: parse_str_array(sc_obj, "table_names", "schema_contract")?,
        business_date_semantics: req_str(sc_obj, "business_date_semantics", "schema_contract")?,
        as_of_semantics: req_str(sc_obj, "as_of_semantics", "schema_contract")?,
        challenge_tags_covered: parse_str_array(
            sc_obj,
            "challenge_tags_covered",
            "schema_contract",
        )?,
        comparison_rules: ComparisonRules {
            bag_or_set_rule: req_str(cr_obj, "bag_or_set_rule", "comparison_rules")?,
            ordering_rule: req_str(cr_obj, "ordering_rule", "comparison_rules")?,
            null_rule: req_str(cr_obj, "null_rule", "comparison_rules")?,
            numeric_comparison_rule: req_str(
                cr_obj,
                "numeric_comparison_rule",
                "comparison_rules",
            )?,
        },
    };

    let mut database_instances = Vec::new();
    for (i, item) in req_array(obj, "database_instances", "hris_ontology")?
        .iter()
        .enumerate()
    {
        let label = format!("database_instances[{i}]");
        let d = as_object(item, &label)?;
        reject_unknown_keys(
            d,
            &[
                "instance_id",
                "row_count",
                "schema_sha256",
                "discrimination_purpose",
            ],
            &label,
        )?;
        database_instances.push(HrisDatabaseInstance {
            instance_id: req_str(d, "instance_id", &label)?,
            row_count: req_u64(d, "row_count", &label)?,
            schema_sha256: req_str(d, "schema_sha256", &label)?,
            discrimination_purpose: req_str(d, "discrimination_purpose", &label)?,
        });
    }

    let lg_obj = req_object(obj, "leak_guard", "hris_ontology")?;
    reject_unknown_keys(
        lg_obj,
        &[
            "reference_independent_of_ontology",
            "primary_comparison_exemplars_disabled",
            "curated_is_synthetic_baseline",
            "gold_excluded_from_ingestion_curation_retrieval",
            "future_revisions_excluded_from_v1",
            "ingestion_curation_source_digests",
            "retrieval_context_source_digests",
        ],
        "leak_guard",
    )?;
    let leak_guard = HrisLeakGuard {
        reference_independent_of_ontology: req_bool(
            lg_obj,
            "reference_independent_of_ontology",
            "leak_guard",
        )?,
        primary_comparison_exemplars_disabled: req_bool(
            lg_obj,
            "primary_comparison_exemplars_disabled",
            "leak_guard",
        )?,
        curated_is_synthetic_baseline: req_bool(
            lg_obj,
            "curated_is_synthetic_baseline",
            "leak_guard",
        )?,
        gold_excluded_from_ingestion_curation_retrieval: req_bool(
            lg_obj,
            "gold_excluded_from_ingestion_curation_retrieval",
            "leak_guard",
        )?,
        future_revisions_excluded_from_v1: req_bool(
            lg_obj,
            "future_revisions_excluded_from_v1",
            "leak_guard",
        )?,
        ingestion_curation_source_digests: parse_str_array(
            lg_obj,
            "ingestion_curation_source_digests",
            "leak_guard",
        )?,
        retrieval_context_source_digests: parse_str_array(
            lg_obj,
            "retrieval_context_source_digests",
            "leak_guard",
        )?,
    };

    let mut catalog_terms = Vec::new();
    for (i, item) in req_array(obj, "catalog_terms", "hris_ontology")?
        .iter()
        .enumerate()
    {
        let label = format!("catalog_terms[{i}]");
        let t = as_object(item, &label)?;
        reject_unknown_keys(
            t,
            &[
                "term_id",
                "rev1_source_revision",
                "rev1_certification_status",
                "rev2_source_revision",
                "rev2_certification_status",
                "change_kind",
            ],
            &label,
        )?;
        catalog_terms.push(CatalogTermBinding {
            term_id: req_str(t, "term_id", &label)?,
            rev1_source_revision: req_str(t, "rev1_source_revision", &label)?,
            rev1_certification_status: CertificationStatus::parse(&req_str(
                t,
                "rev1_certification_status",
                &label,
            )?)?,
            rev2_source_revision: req_str(t, "rev2_source_revision", &label)?,
            rev2_certification_status: CertificationStatus::parse(&req_str(
                t,
                "rev2_certification_status",
                &label,
            )?)?,
            change_kind: RevisionChangeKind::parse(&req_str(t, "change_kind", &label)?)?,
        });
    }

    let mut questions = Vec::new();
    for (i, item) in req_array(obj, "questions", "hris_ontology")?
        .iter()
        .enumerate()
    {
        let label = format!("questions[{i}]");
        let q = as_object(item, &label)?;
        reject_unknown_keys(
            q,
            &[
                "question_id",
                "template_family",
                "split",
                "challenge_tag",
                "revision_impact",
                "gold_sql_sha256",
                "reference_program_id",
                "expected_available_in_rev1",
                "expected_available_in_rev2",
            ],
            &label,
        )?;
        questions.push(HrisQuestion {
            question_id: req_str(q, "question_id", &label)?,
            template_family: req_str(q, "template_family", &label)?,
            split: QuestionSplit::parse(&req_str(q, "split", &label)?)?,
            challenge_tag: req_str(q, "challenge_tag", &label)?,
            revision_impact: RevisionChangeKind::parse(&req_str(q, "revision_impact", &label)?)?,
            gold_sql_sha256: req_str(q, "gold_sql_sha256", &label)?,
            reference_program_id: req_str(q, "reference_program_id", &label)?,
            expected_available_in_rev1: req_bool(q, "expected_available_in_rev1", &label)?,
            expected_available_in_rev2: req_bool(q, "expected_available_in_rev2", &label)?,
        });
    }

    let resource_bounds = parse_resource_bounds(
        req_object(obj, "resource_bounds", "hris_ontology")?,
        "resource_bounds",
    )?;
    let th_obj = req_object(obj, "thresholds", "hris_ontology")?;
    reject_unknown_keys(
        th_obj,
        &[
            "min_net_accuracy_gain_bps",
            "max_wrong_confident_increase",
            "max_stale_certified_count",
            "max_total_cost_units",
        ],
        "thresholds",
    )?;
    let thresholds = HrisDecisionThresholds {
        min_net_accuracy_gain_bps: req_u64(th_obj, "min_net_accuracy_gain_bps", "thresholds")?,
        max_wrong_confident_increase: req_u64(
            th_obj,
            "max_wrong_confident_increase",
            "thresholds",
        )?,
        max_stale_certified_count: req_u64(th_obj, "max_stale_certified_count", "thresholds")?,
        max_total_cost_units: req_u64(th_obj, "max_total_cost_units", "thresholds")?,
    };

    let mut conditions = Vec::new();
    for (i, item) in req_array(obj, "conditions", "hris_ontology")?
        .iter()
        .enumerate()
    {
        let label = format!("conditions[{i}]");
        let c = as_object(item, &label)?;
        reject_unknown_keys(
            c,
            &[
                "condition_id",
                "kind",
                "main_model_id",
                "role_models",
                "prompt_sha256",
                "tools_enabled",
                "context_limit_tokens",
                "admitted_source_metadata_sha256",
                "sql_retrieval_scaffold_id",
                "auxiliary_provenance",
                "costs",
                "realized_bounds",
                "rev1_observations",
                "rev2_observations",
            ],
            &label,
        )?;
        let cost_obj = req_object(c, "costs", &label)?;
        reject_unknown_keys(
            cost_obj,
            &[
                "ingestion",
                "ontology_construction",
                "human_review_certification",
                "embedding_reranking",
                "sql_execution",
                "inference",
                "failed_work",
            ],
            &format!("{label}.costs"),
        )?;
        let costs = HrisCostBreakdown {
            ingestion: parse_cost_measurement(
                req_object(cost_obj, "ingestion", &format!("{label}.costs"))?,
                &format!("{label}.costs.ingestion"),
            )?,
            ontology_construction: parse_cost_measurement(
                req_object(cost_obj, "ontology_construction", &format!("{label}.costs"))?,
                &format!("{label}.costs.ontology_construction"),
            )?,
            human_review_certification: parse_cost_measurement(
                req_object(
                    cost_obj,
                    "human_review_certification",
                    &format!("{label}.costs"),
                )?,
                &format!("{label}.costs.human_review_certification"),
            )?,
            embedding_reranking: parse_cost_measurement(
                req_object(cost_obj, "embedding_reranking", &format!("{label}.costs"))?,
                &format!("{label}.costs.embedding_reranking"),
            )?,
            sql_execution: parse_cost_measurement(
                req_object(cost_obj, "sql_execution", &format!("{label}.costs"))?,
                &format!("{label}.costs.sql_execution"),
            )?,
            inference: parse_cost_measurement(
                req_object(cost_obj, "inference", &format!("{label}.costs"))?,
                &format!("{label}.costs.inference"),
            )?,
            failed_work: parse_cost_measurement(
                req_object(cost_obj, "failed_work", &format!("{label}.costs"))?,
                &format!("{label}.costs.failed_work"),
            )?,
        };
        conditions.push(HrisConditionRun {
            condition_id: req_str(c, "condition_id", &label)?,
            kind: HrisConditionKind::parse(&req_str(c, "kind", &label)?)?,
            main_model_id: req_str(c, "main_model_id", &label)?,
            role_models: parse_str_array(c, "role_models", &label)?,
            prompt_sha256: req_str(c, "prompt_sha256", &label)?,
            tools_enabled: parse_str_array(c, "tools_enabled", &label)?,
            context_limit_tokens: req_u64(c, "context_limit_tokens", &label)?,
            admitted_source_metadata_sha256: req_str(c, "admitted_source_metadata_sha256", &label)?,
            sql_retrieval_scaffold_id: req_str(c, "sql_retrieval_scaffold_id", &label)?,
            auxiliary_provenance: opt_str(c, "auxiliary_provenance", &label)?,
            costs,
            realized_bounds: parse_resource_bounds(
                req_object(c, "realized_bounds", &label)?,
                &format!("{label}.realized_bounds"),
            )?,
            rev1_observations: parse_observations(
                req_array(c, "rev1_observations", &label)?,
                &format!("{label}.rev1_observations"),
            )?,
            rev2_observations: parse_observations(
                req_array(c, "rev2_observations", &label)?,
                &format!("{label}.rev2_observations"),
            )?,
        });
    }

    let spec = HrisOntologySpec {
        experiment_id: req_str(obj, "experiment_id", "hris_ontology")?,
        execution_mode: req_str(obj, "execution_mode", "hris_ontology")?,
        upstream_pins,
        schema_contract,
        database_instances,
        leak_guard,
        rev1_id: req_str(obj, "rev1_id", "hris_ontology")?,
        rev2_id: req_str(obj, "rev2_id", "hris_ontology")?,
        unsupported_upstream_revision_ops: parse_str_array(
            obj,
            "unsupported_upstream_revision_ops",
            "hris_ontology",
        )?,
        catalog_terms,
        questions,
        resource_bounds,
        thresholds,
        conditions,
    };
    validate_hris_ontology_spec(&spec)?;
    Ok(spec)
}

fn str_array_json(items: &[String]) -> String {
    let parts: Vec<String> = items.iter().map(|s| quoted(s)).collect();
    format!("[{}]", parts.join(","))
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

fn bounds_json(b: &HrisResourceBounds) -> String {
    format!(
        "{{\"max_model_calls\":{},\"max_tokens\":{},\"max_retries\":{},\"max_sql_time_ms\":{},\"max_result_rows\":{},\"max_total_runtime_ms\":{}}}",
        b.max_model_calls,
        b.max_tokens,
        b.max_retries,
        b.max_sql_time_ms,
        b.max_result_rows,
        b.max_total_runtime_ms
    )
}

fn obs_json(o: &HrisQuestionObservation) -> String {
    format!(
        "{{\"question_id\":{},\"raw_outcome\":{},\"agreed_instance_1_only\":{},\"observed_source_revision\":{},\"observed_certification_status\":{},\"sql_sha256\":{}}}",
        quoted(&o.question_id),
        quoted(o.raw_outcome.name()),
        o.agreed_instance_1_only,
        opt_quoted(o.observed_source_revision.as_deref()),
        opt_quoted(o.observed_certification_status.map(CertificationStatus::name)),
        opt_quoted(o.sql_sha256.as_deref())
    )
}

pub fn hris_ontology_input_json(spec: &HrisOntologySpec) -> String {
    let instances: Vec<String> = spec
        .database_instances
        .iter()
        .map(|d| {
            format!(
                "{{\"instance_id\":{},\"row_count\":{},\"schema_sha256\":{},\"discrimination_purpose\":{}}}",
                quoted(&d.instance_id),
                d.row_count,
                quoted(&d.schema_sha256),
                quoted(&d.discrimination_purpose)
            )
        })
        .collect();
    let terms: Vec<String> = spec
        .catalog_terms
        .iter()
        .map(|t| {
            format!(
                "{{\"term_id\":{},\"rev1_source_revision\":{},\"rev1_certification_status\":{},\"rev2_source_revision\":{},\"rev2_certification_status\":{},\"change_kind\":{}}}",
                quoted(&t.term_id),
                quoted(&t.rev1_source_revision),
                quoted(t.rev1_certification_status.name()),
                quoted(&t.rev2_source_revision),
                quoted(t.rev2_certification_status.name()),
                quoted(t.change_kind.name())
            )
        })
        .collect();
    let questions: Vec<String> = spec
        .questions
        .iter()
        .map(|q| {
            format!(
                "{{\"question_id\":{},\"template_family\":{},\"split\":{},\"challenge_tag\":{},\"revision_impact\":{},\"gold_sql_sha256\":{},\"reference_program_id\":{},\"expected_available_in_rev1\":{},\"expected_available_in_rev2\":{}}}",
                quoted(&q.question_id),
                quoted(&q.template_family),
                quoted(q.split.name()),
                quoted(&q.challenge_tag),
                quoted(q.revision_impact.name()),
                quoted(&q.gold_sql_sha256),
                quoted(&q.reference_program_id),
                q.expected_available_in_rev1,
                q.expected_available_in_rev2
            )
        })
        .collect();
    let conditions: Vec<String> = spec
        .conditions
        .iter()
        .map(|c| {
            let r1: Vec<String> = c.rev1_observations.iter().map(obs_json).collect();
            let r2: Vec<String> = c.rev2_observations.iter().map(obs_json).collect();
            format!(
                "{{\"condition_id\":{},\"kind\":{},\"main_model_id\":{},\"role_models\":{},\"prompt_sha256\":{},\"tools_enabled\":{},\"context_limit_tokens\":{},\"admitted_source_metadata_sha256\":{},\"sql_retrieval_scaffold_id\":{},\"auxiliary_provenance\":{},\"costs\":{{\"ingestion\":{},\"ontology_construction\":{},\"human_review_certification\":{},\"embedding_reranking\":{},\"sql_execution\":{},\"inference\":{},\"failed_work\":{}}},\"realized_bounds\":{},\"rev1_observations\":[{}],\"rev2_observations\":[{}]}}",
                quoted(&c.condition_id),
                quoted(c.kind.name()),
                quoted(&c.main_model_id),
                str_array_json(&c.role_models),
                quoted(&c.prompt_sha256),
                str_array_json(&c.tools_enabled),
                c.context_limit_tokens,
                quoted(&c.admitted_source_metadata_sha256),
                quoted(&c.sql_retrieval_scaffold_id),
                opt_quoted(c.auxiliary_provenance.as_deref()),
                cost_json(&c.costs.ingestion),
                cost_json(&c.costs.ontology_construction),
                cost_json(&c.costs.human_review_certification),
                cost_json(&c.costs.embedding_reranking),
                cost_json(&c.costs.sql_execution),
                cost_json(&c.costs.inference),
                cost_json(&c.costs.failed_work),
                bounds_json(&c.realized_bounds),
                r1.join(","),
                r2.join(",")
            )
        })
        .collect();
    let p = &spec.upstream_pins;
    let sc = &spec.schema_contract;
    let cr = &sc.comparison_rules;
    let lg = &spec.leak_guard;
    let th = &spec.thresholds;
    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"execution_mode\":{},\"upstream_pins\":{{\"auto_ontology_repo\":{},\"auto_ontology_commit\":{},\"auto_ontology_eval_repo\":{},\"auto_ontology_eval_commit\":{},\"license_notice\":{}}},\"schema_contract\":{{\"synthetic_data_only\":{},\"table_names\":{},\"business_date_semantics\":{},\"as_of_semantics\":{},\"challenge_tags_covered\":{},\"comparison_rules\":{{\"bag_or_set_rule\":{},\"ordering_rule\":{},\"null_rule\":{},\"numeric_comparison_rule\":{}}}}},\"database_instances\":[{}],\"leak_guard\":{{\"reference_independent_of_ontology\":{},\"primary_comparison_exemplars_disabled\":{},\"curated_is_synthetic_baseline\":{},\"gold_excluded_from_ingestion_curation_retrieval\":{},\"future_revisions_excluded_from_v1\":{},\"ingestion_curation_source_digests\":{},\"retrieval_context_source_digests\":{}}},\"rev1_id\":{},\"rev2_id\":{},\"unsupported_upstream_revision_ops\":{},\"catalog_terms\":[{}],\"questions\":[{}],\"resource_bounds\":{},\"thresholds\":{{\"min_net_accuracy_gain_bps\":{},\"max_wrong_confident_increase\":{},\"max_stale_certified_count\":{},\"max_total_cost_units\":{}}},\"conditions\":[{}]}}\n",
        quoted(HRIS_ONTOLOGY_INPUT_SCHEMA),
        quoted(&spec.experiment_id),
        quoted(&spec.execution_mode),
        quoted(&p.auto_ontology_repo),
        quoted(&p.auto_ontology_commit),
        quoted(&p.auto_ontology_eval_repo),
        quoted(&p.auto_ontology_eval_commit),
        quoted(&p.license_notice),
        sc.synthetic_data_only,
        str_array_json(&sc.table_names),
        quoted(&sc.business_date_semantics),
        quoted(&sc.as_of_semantics),
        str_array_json(&sc.challenge_tags_covered),
        quoted(&cr.bag_or_set_rule),
        quoted(&cr.ordering_rule),
        quoted(&cr.null_rule),
        quoted(&cr.numeric_comparison_rule),
        instances.join(",\n"),
        lg.reference_independent_of_ontology,
        lg.primary_comparison_exemplars_disabled,
        lg.curated_is_synthetic_baseline,
        lg.gold_excluded_from_ingestion_curation_retrieval,
        lg.future_revisions_excluded_from_v1,
        str_array_json(&lg.ingestion_curation_source_digests),
        str_array_json(&lg.retrieval_context_source_digests),
        quoted(&spec.rev1_id),
        quoted(&spec.rev2_id),
        str_array_json(&spec.unsupported_upstream_revision_ops),
        terms.join(",\n"),
        questions.join(",\n"),
        bounds_json(&spec.resource_bounds),
        th.min_net_accuracy_gain_bps,
        th.max_wrong_confident_increase,
        th.max_stale_certified_count,
        th.max_total_cost_units,
        conditions.join(",\n")
    )
}

fn tally_json(t: &OutcomeTally) -> String {
    format!(
        "{{\"planned\":{},\"observed\":{},\"correct\":{},\"accuracy_bps\":{},\"wrong_but_executable\":{},\"unavailable_concept\":{},\"stale_provenance\":{},\"refusal\":{},\"sql_error\":{},\"model_failure\":{},\"rate_limit\":{},\"timeout\":{},\"missing_output\":{},\"caught_by_multi_instance\":{},\"stale_certified_overrides\":{}}}",
        t.planned,
        t.observed,
        t.correct,
        t.accuracy_bps(),
        t.wrong_but_executable,
        t.unavailable_concept,
        t.stale_provenance,
        t.refusal,
        t.sql_error,
        t.model_failure,
        t.rate_limit,
        t.timeout,
        t.missing_output,
        t.caught_by_multi_instance,
        t.stale_certified_overrides
    )
}

fn pair_json(p: &PairedComparisonReport) -> String {
    format!(
        "{{\"pair_name\":{},\"baseline_condition_id\":{},\"candidate_condition_id\":{},\"isolates_metadata_quality\":{},\"revision_scope\":{},\"planned_pairs\":{},\"paired_fixes\":{},\"paired_regressions\":{},\"both_correct\":{},\"both_non_correct\":{},\"net_accuracy_delta_bps\":{},\"wrong_confident_delta\":{},\"candidate_stale_provenance\":{},\"both_healthy\":{},\"both_costs_complete\":{},\"headline_qualified\":{},\"recommendation\":{},\"rationale\":{}}}",
        quoted(&p.pair_name),
        quoted(&p.baseline_condition_id),
        quoted(&p.candidate_condition_id),
        p.isolates_metadata_quality,
        quoted(&p.revision_scope),
        p.planned_pairs,
        p.paired_fixes,
        p.paired_regressions,
        p.both_correct,
        p.both_non_correct,
        fmt_opt_i64(Some(p.net_accuracy_delta_bps)),
        fmt_opt_i64(Some(p.wrong_confident_delta)),
        p.candidate_stale_provenance,
        p.both_healthy,
        p.both_costs_complete,
        p.headline_qualified,
        quoted(p.recommendation.name()),
        quoted(&p.rationale)
    )
}

pub fn hris_ontology_results_json(report: &HrisOntologyReport) -> String {
    let conds: Vec<String> = report
        .conditions
        .iter()
        .map(|c| {
            format!(
                "{{\"condition_id\":{},\"kind\":{},\"is_auxiliary_non_primary\":{},\"bounds_within_ceiling\":{},\"healthy\":{},\"costs_complete\":{},\"known_cost_floor_units\":{},\"exact_total_cost_units\":{},\"unknown_cost_dimensions\":{},\"dev_pilot_rev1\":{},\"final_eval_rev1\":{},\"final_eval_rev2_all\":{},\"final_eval_rev2_changed\":{},\"final_eval_rev2_unaffected\":{}}}",
                quoted(&c.condition_id),
                quoted(c.kind.name()),
                c.is_auxiliary_non_primary,
                c.bounds_within_ceiling,
                c.healthy,
                c.costs_complete,
                c.known_cost_floor_units,
                fmt_opt_u64(c.exact_total_cost_units),
                c.unknown_cost_dimensions,
                tally_json(&c.dev_pilot_rev1),
                tally_json(&c.final_eval_rev1),
                tally_json(&c.final_eval_rev2_all),
                tally_json(&c.final_eval_rev2_changed),
                tally_json(&c.final_eval_rev2_unaffected)
            )
        })
        .collect();
    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"execution_mode\":{},\"package_version\":{},\"synthetic_only_verified\":{},\"split_isolation_verified\":{},\"matched_scaffold_verified\":{},\"primary_exemplars_disabled\":{},\"table_count\":{},\"database_instance_count\":{},\"question_count\":{},\"dev_pilot_questions\":{},\"final_eval_questions\":{},\"unsupported_upstream_revision_ops\":{},\"conditions\":[{}],\"matched_scaffold_comparison_rev1\":{},\"matched_scaffold_comparison_rev2_changed\":{},\"matched_scaffold_comparison_rev2_unaffected\":{},\"upstream_end_to_end_comparison_rev1\":{},\"overall_recommendation\":{},\"overall_rationale\":{}}}\n",
        quoted(HRIS_ONTOLOGY_REPORT_SCHEMA),
        quoted(&report.experiment_id),
        quoted(&report.execution_mode),
        quoted(env!("CARGO_PKG_VERSION")),
        report.synthetic_only_verified,
        report.split_isolation_verified,
        report.matched_scaffold_verified,
        report.primary_exemplars_disabled,
        report.table_count,
        report.database_instance_count,
        report.question_count,
        report.dev_pilot_questions,
        report.final_eval_questions,
        str_array_json(&report.unsupported_upstream_revision_ops),
        conds.join(",\n"),
        pair_json(&report.matched_scaffold_comparison_rev1),
        pair_json(&report.matched_scaffold_comparison_rev2_changed),
        pair_json(&report.matched_scaffold_comparison_rev2_unaffected),
        pair_json(&report.upstream_end_to_end_comparison_rev1),
        quoted(report.overall_recommendation.name()),
        quoted(&report.overall_rationale)
    )
}

pub fn hris_ontology_summary_markdown(report: &HrisOntologyReport) -> String {
    let mut text = format!(
        "# Data Lab HRIS ontology comparison (`#6`)\n\nExperiment `{}` (`execution_mode`: `{}`). Wholly synthetic HRIS schema: {} tables, {} discriminating database instances, {} questions ({} `dev_pilot`, {} `final_eval`). Overall recommendation: **{}**.\n\n## Condition outcomes (`final_eval`)\n\n| Condition | Kind | Rev1 Correct | Rev2 Changed | Rev2 Unaffected | Rev2 WrongExec | Rev2 Stale | Caught Multi-Inst | Healthy | Total Cost |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n",
        report.experiment_id,
        report.execution_mode,
        report.table_count,
        report.database_instance_count,
        report.question_count,
        report.dev_pilot_questions,
        report.final_eval_questions,
        report.overall_recommendation.name()
    );
    for c in &report.conditions {
        let cost_str = match c.exact_total_cost_units {
            Some(v) => v.to_string(),
            None => format!(
                ">={} (unknown:{})",
                c.known_cost_floor_units, c.unknown_cost_dimensions
            ),
        };
        writeln!(
            text,
            "| {} | {} | {}/{} ({} bps) | {}/{} | {}/{} | {} | {} | {} | {} | {} |",
            c.condition_id,
            c.kind.name(),
            c.final_eval_rev1.correct,
            c.final_eval_rev1.planned,
            c.final_eval_rev1.accuracy_bps(),
            c.final_eval_rev2_changed.correct,
            c.final_eval_rev2_changed.planned,
            c.final_eval_rev2_unaffected.correct,
            c.final_eval_rev2_unaffected.planned,
            c.final_eval_rev2_all.wrong_but_executable,
            c.final_eval_rev2_all.stale_provenance,
            c.final_eval_rev1.caught_by_multi_instance
                + c.final_eval_rev2_all.caught_by_multi_instance,
            c.healthy,
            cost_str
        )
        .expect("String write");
    }
    text.push_str("\n## Paired comparisons\n\n| Pair | Scope | Isolates Metadata | Fixes/Regressions | Net Delta (bps) | WrongExec Delta | Candidate Stale | Verdict |\n| --- | --- | --- | --- | --- | --- | --- | --- |\n");
    for p in [
        &report.matched_scaffold_comparison_rev1,
        &report.matched_scaffold_comparison_rev2_changed,
        &report.matched_scaffold_comparison_rev2_unaffected,
        &report.upstream_end_to_end_comparison_rev1,
    ] {
        writeln!(
            text,
            "| {} | {} | {} | {}/{} | {} | {} | {} | **{}** |",
            p.pair_name,
            p.revision_scope,
            p.isolates_metadata_quality,
            p.paired_fixes,
            p.paired_regressions,
            p.net_accuracy_delta_bps,
            p.wrong_confident_delta,
            p.candidate_stale_provenance,
            p.recommendation.name()
        )
        .expect("String write");
    }
    writeln!(
        text,
        "\nOverall rationale: {}\n\nScope boundary: built-in `authored_contract_fixture` verifies Data Lab's `#6` comparison contract deterministically in pure Rust. No Postgres/pgvector database, NVIDIA Auto Ontology stack, or live LLM executed in Data Lab; Inference Lab retains model execution and Memory Lab `#3` retains persistent correction policy.",
        report.overall_rationale
    )
    .expect("String write");
    text
}
