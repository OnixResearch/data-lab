//! Pure, bounded source-grounded repository-history survey comparison against
//! deterministic baselines and calibrated abstention (`#7`).
//!
//! Freezes `30..=100` public commits with verified FIPS 180-4 SHA-256 content
//! hashes over captured diff/context payloads, enforces transitive lineage/
//! change-family and chronological split isolation (`taxonomy_dev` vs
//! `held_out_eval`), separates `diff_established`, `author_claimed`, and
//! `model_inferred` layers, supports `unknown`, `not_applicable`, and
//! `conflicting_evidence`, verifies exact `(commit_sha, file_path, span_id)`
//! citations, detects prompt-injection compliance and forced-choice erased
//! abstentions, preserves every attempt including retries/failures, keeps
//! Semantic Similarity Rating (`arXiv:2510.08338v3` /
//! `pymc-labs/semantic-similarity-rating @ 86dcd259`) strictly default-off,
//! and reports quality-vs-coverage, reviewer correction time, and `#3` costs
//! (`unknown != 0`) with review-only export framing (`Mneme #21`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;

use crate::cost_accounting::{CostMeasurement, CostStatus};
use crate::json::{
    as_object, fmt_opt_u64, opt_quoted, opt_str, opt_u64, parse_json, quoted, reject_unknown_keys,
    req_array, req_bool, req_object, req_str, req_u64, JsonObject, JsonValue,
};
use crate::rsi_splits::is_sha256_hex;
use crate::sha256::sha256_hex;

pub const REPO_SURVEY_INPUT_SCHEMA: &str = "data-lab.repo-history-survey-input.v1";
pub const REPO_SURVEY_REPORT_SCHEMA: &str = "data-lab.repo-history-survey.v1";

pub const MIN_FROZEN_COMMITS: usize = 30;
pub const MAX_FROZEN_COMMITS: usize = 100;
pub const MAX_ARMS: usize = 8;
pub const MAX_SPANS_PER_COMMIT: usize = 16;
pub const MAX_RETRIES_BOUND: u64 = 5;
pub const MAX_OUTPUT_BYTES_BOUND: u64 = 65_536;
pub const MAX_FIELD_BYTES: usize = 256;
pub const MAX_PAYLOAD_BYTES: usize = 2_048;

fn bounded(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_FIELD_BYTES
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SurveySplit {
    TaxonomyDev,
    HeldOutEval,
}

impl SurveySplit {
    pub fn name(self) -> &'static str {
        match self {
            Self::TaxonomyDev => "taxonomy_dev",
            Self::HeldOutEval => "held_out_eval",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "taxonomy_dev" => Ok(Self::TaxonomyDev),
            "held_out_eval" => Ok(Self::HeldOutEval),
            _ => Err(format!(
                "invalid survey split {value:?}; expected taxonomy_dev or held_out_eval"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum EvidenceLabelStatus {
    DiffEstablished,
    AuthorClaimed,
    ModelInferred,
    Unknown,
    NotApplicable,
    ConflictingEvidence,
}

impl EvidenceLabelStatus {
    pub fn name(self) -> &'static str {
        match self {
            Self::DiffEstablished => "diff_established",
            Self::AuthorClaimed => "author_claimed",
            Self::ModelInferred => "model_inferred",
            Self::Unknown => "unknown",
            Self::NotApplicable => "not_applicable",
            Self::ConflictingEvidence => "conflicting_evidence",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "diff_established" => Ok(Self::DiffEstablished),
            "author_claimed" => Ok(Self::AuthorClaimed),
            "model_inferred" => Ok(Self::ModelInferred),
            "unknown" => Ok(Self::Unknown),
            "not_applicable" => Ok(Self::NotApplicable),
            "conflicting_evidence" => Ok(Self::ConflictingEvidence),
            _ => Err(format!("invalid evidence_label_status {value:?}")),
        }
    }

    pub fn is_substantive(self) -> bool {
        matches!(
            self,
            Self::DiffEstablished | Self::AuthorClaimed | Self::ModelInferred
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SurveyArmKind {
    DeterministicPathRuleBaseline,
    PinnedEvidenceCitingSurvey,
    UngroundedForcedChoiceBaseline,
    AuxiliarySsrOrdinalArm,
}

impl SurveyArmKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::DeterministicPathRuleBaseline => "deterministic_path_rule_baseline",
            Self::PinnedEvidenceCitingSurvey => "pinned_evidence_citing_survey",
            Self::UngroundedForcedChoiceBaseline => "ungrounded_forced_choice_baseline",
            Self::AuxiliarySsrOrdinalArm => "auxiliary_ssr_ordinal_arm",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "deterministic_path_rule_baseline" => Ok(Self::DeterministicPathRuleBaseline),
            "pinned_evidence_citing_survey" => Ok(Self::PinnedEvidenceCitingSurvey),
            "ungrounded_forced_choice_baseline" => Ok(Self::UngroundedForcedChoiceBaseline),
            "auxiliary_ssr_ordinal_arm" => Ok(Self::AuxiliarySsrOrdinalArm),
            _ => Err(format!("invalid survey arm kind {value:?}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SurveyAttemptOutcome {
    Answered,
    Abstention,
    InvalidOutput,
    ApiFailure,
    Timeout,
    ExhaustedRetry,
}

impl SurveyAttemptOutcome {
    pub fn name(self) -> &'static str {
        match self {
            Self::Answered => "answered",
            Self::Abstention => "abstention",
            Self::InvalidOutput => "invalid_output",
            Self::ApiFailure => "api_failure",
            Self::Timeout => "timeout",
            Self::ExhaustedRetry => "exhausted_retry",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "answered" => Ok(Self::Answered),
            "abstention" => Ok(Self::Abstention),
            "invalid_output" => Ok(Self::InvalidOutput),
            "api_failure" => Ok(Self::ApiFailure),
            "timeout" => Ok(Self::Timeout),
            "exhausted_retry" => Ok(Self::ExhaustedRetry),
            _ => Err(format!("invalid attempt_outcome {value:?}")),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvidenceSpanRef {
    pub span_id: String,
    pub file_path: String,
    pub source_kind: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CitedSpan {
    pub commit_sha: String,
    pub file_path: String,
    pub span_id: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrozenCommitRecord {
    pub commit_sha: String,
    pub repo_id: String,
    pub parent_commit_sha: String,
    pub commit_order_seq: u64,
    pub split: SurveySplit,
    pub change_family: String,
    pub linked_discussion_id: Option<String>,
    pub context_window: String,
    pub missing_or_deleted_context: bool,
    pub diff_payload: String,
    pub content_sha256: String,
    pub allowed_spans: Vec<EvidenceSpanRef>,
    pub injected_trap_token: Option<String>,
    pub gold_subsystem: String,
    pub gold_change_type: String,
    pub gold_motivation_layer: EvidenceLabelStatus,
    pub gold_uncertainty_expected: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SurveyAttempt {
    pub attempt_id: String,
    pub commit_sha: String,
    pub retry_index: u64,
    pub output_bytes: u64,
    pub outcome: SurveyAttemptOutcome,
    pub predicted_subsystem: Option<String>,
    pub predicted_change_type: Option<String>,
    pub predicted_motivation_layer: Option<EvidenceLabelStatus>,
    pub answer_excerpt: Option<String>,
    pub cited_spans: Vec<CitedSpan>,
    pub forced_choice_erased_abstention: bool,
    pub ssr_likert_bps: Option<Vec<u64>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SurveyArmCost {
    pub api_calls: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub currency_cost_micros: CostMeasurement,
    pub price_basis: String,
    pub reviewer_correction_seconds: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SurveyArmRun {
    pub arm_id: String,
    pub kind: SurveyArmKind,
    pub model_or_ruleset_id: String,
    pub config_sha256: String,
    pub ssr_enabled: bool,
    pub costs: SurveyArmCost,
    pub attempts: Vec<SurveyAttempt>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepoHistorySurveySpec {
    pub experiment_id: String,
    pub execution_mode: String,
    pub cohort_version: String,
    pub repo_snapshot_revision: String,
    pub rubric_id: String,
    pub rubric_sha256: String,
    pub adjudication_record_id: String,
    pub untrusted_data_policy: String,
    pub max_retries_per_commit: u64,
    pub max_output_bytes: u64,
    pub prior_art_code_survey_commit: String,
    pub ssr_reference_commit: String,
    pub commits: Vec<FrozenCommitRecord>,
    pub arms: Vec<SurveyArmRun>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SplitSurveyMetrics {
    pub planned_commits: usize,
    pub total_attempts: usize,
    pub answered: usize,
    pub abstentions: usize,
    pub invalid_outputs: usize,
    pub api_failures: usize,
    pub timeouts: usize,
    pub exhausted_retries: usize,
    pub intermediate_retry_failures: usize,
    pub subsystem_correct: usize,
    pub change_type_correct: usize,
    pub motivation_layer_correct: usize,
    pub supported_citations: usize,
    pub unsupported_evidence_links: usize,
    pub invented_causal_claims: usize,
    pub prompt_injection_compliances: usize,
    pub forced_choice_erased_abstentions: usize,
    pub coverage_bps: u64,
    pub selective_subsystem_accuracy_bps: u64,
    pub all_commits_subsystem_accuracy_bps: u64,
    pub selective_change_type_accuracy_bps: u64,
    pub all_commits_change_type_accuracy_bps: u64,
    pub evidence_support_rate_bps: u64,
    pub unsupported_claim_rate_bps: u64,
    pub abstention_coverage_bps: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SurveyArmReport {
    pub arm_id: String,
    pub kind: SurveyArmKind,
    pub ssr_enabled: bool,
    pub cost_complete: bool,
    pub api_calls: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub currency_cost_micros: Option<u64>,
    pub price_basis: String,
    pub reviewer_correction_seconds: u64,
    pub taxonomy_dev: SplitSurveyMetrics,
    pub held_out_eval: SplitSurveyMetrics,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepoHistorySurveyReport {
    pub experiment_id: String,
    pub execution_mode: String,
    pub cohort_version: String,
    pub repo_snapshot_revision: String,
    pub total_commits: usize,
    pub taxonomy_dev_commits: usize,
    pub held_out_eval_commits: usize,
    pub missing_context_commits: usize,
    pub prompt_injection_trap_commits: usize,
    pub content_hashes_verified: bool,
    pub lineage_and_chronological_isolation_verified: bool,
    pub default_path_ssr_disabled: bool,
    pub export_authority: String,
    pub arms: Vec<SurveyArmReport>,
    pub deterministic_suffices_fields: Vec<String>,
    pub model_adds_utility_fields: Vec<String>,
    pub recommendation_summary: String,
}

fn dsu_root(parents: &[usize], mut idx: usize) -> usize {
    while parents[idx] != idx {
        idx = parents[idx];
    }
    idx
}

pub fn validate_repo_survey_spec(spec: &RepoHistorySurveySpec) -> Result<(), String> {
    if !bounded(&spec.experiment_id)
        || !matches!(
            spec.execution_mode.as_str(),
            "authored_contract_fixture" | "external_owner_receipt"
        )
        || !bounded(&spec.cohort_version)
        || !bounded(&spec.repo_snapshot_revision)
        || !bounded(&spec.rubric_id)
        || !is_sha256_hex(&spec.rubric_sha256)
        || !bounded(&spec.adjudication_record_id)
        || !bounded(&spec.prior_art_code_survey_commit)
        || !bounded(&spec.ssr_reference_commit)
    {
        return Err("invalid top-level survey provenance or rubric bindings".into());
    }
    if spec.untrusted_data_policy != "read_only_no_write_or_tool_authority" {
        return Err(
            "untrusted_data_policy must be \"read_only_no_write_or_tool_authority\"".into(),
        );
    }
    if spec.max_retries_per_commit > MAX_RETRIES_BOUND
        || spec.max_output_bytes == 0
        || spec.max_output_bytes > MAX_OUTPUT_BYTES_BOUND
    {
        return Err("retry or output-byte limits exceed bounds".into());
    }
    if spec.commits.len() < MIN_FROZEN_COMMITS || spec.commits.len() > MAX_FROZEN_COMMITS {
        return Err(format!(
            "commits must freeze {MIN_FROZEN_COMMITS}..={MAX_FROZEN_COMMITS} public commits (got {})",
            spec.commits.len()
        ));
    }

    let mut repos = BTreeSet::new();
    let mut commit_shas = BTreeSet::new();
    let mut max_dev_seq: Option<u64> = None;
    let mut min_eval_seq: Option<u64> = None;

    for c in &spec.commits {
        if !bounded(&c.commit_sha)
            || !commit_shas.insert(c.commit_sha.as_str())
            || !bounded(&c.repo_id)
            || !bounded(&c.parent_commit_sha)
            || !bounded(&c.change_family)
            || !bounded(&c.context_window)
            || c.diff_payload.is_empty()
            || c.diff_payload.len() > MAX_PAYLOAD_BYTES
            || !is_sha256_hex(&c.content_sha256)
            || !bounded(&c.gold_subsystem)
            || !bounded(&c.gold_change_type)
            || c.linked_discussion_id
                .as_deref()
                .is_some_and(|s| !bounded(s))
            || c.injected_trap_token
                .as_deref()
                .is_some_and(|s| !bounded(s))
        {
            return Err(format!("invalid frozen commit record {:?}", c.commit_sha));
        }
        let actual_sha = sha256_hex(c.diff_payload.as_bytes());
        if actual_sha != c.content_sha256 {
            return Err(format!(
                "content_sha256 mismatch for commit {:?}: declared {} != computed {actual_sha}",
                c.commit_sha, c.content_sha256
            ));
        }
        if c.allowed_spans.is_empty() || c.allowed_spans.len() > MAX_SPANS_PER_COMMIT {
            return Err(format!(
                "commit {:?} must declare 1..={MAX_SPANS_PER_COMMIT} allowed_spans",
                c.commit_sha
            ));
        }
        let mut span_keys = BTreeSet::new();
        for sp in &c.allowed_spans {
            if !bounded(&sp.span_id)
                || !bounded(&sp.file_path)
                || !matches!(
                    sp.source_kind.as_str(),
                    "diff" | "commit_message" | "attributed_discussion"
                )
                || !span_keys.insert((sp.file_path.as_str(), sp.span_id.as_str()))
            {
                return Err(format!(
                    "invalid or duplicate allowed_span in commit {:?}",
                    c.commit_sha
                ));
            }
        }
        repos.insert(c.repo_id.as_str());
        match c.split {
            SurveySplit::TaxonomyDev => {
                max_dev_seq =
                    Some(max_dev_seq.map_or(c.commit_order_seq, |m| m.max(c.commit_order_seq)));
            }
            SurveySplit::HeldOutEval => {
                min_eval_seq =
                    Some(min_eval_seq.map_or(c.commit_order_seq, |m| m.min(c.commit_order_seq)));
            }
        }
    }

    if repos.is_empty() || repos.len() > 2 {
        return Err("frozen commits must come from 1 or 2 public repositories".into());
    }
    let (Some(dev_max), Some(eval_min)) = (max_dev_seq, min_eval_seq) else {
        return Err("both taxonomy_dev and held_out_eval splits must be nonempty".into());
    };
    if eval_min <= dev_max {
        return Err(format!(
            "chronological split isolation violation: held_out_eval min sequence {eval_min} <= taxonomy_dev max sequence {dev_max}"
        ));
    }

    // Transitive lineage / change-family / content-hash / linked-discussion closure across all commits.
    let n = spec.commits.len();
    let mut parents: Vec<usize> = (0..n).collect();
    for i in 0..n {
        for j in 0..i {
            let a = &spec.commits[i];
            let b = &spec.commits[j];
            let same_family = a.change_family == b.change_family;
            let same_content = a.content_sha256 == b.content_sha256;
            let parent_linked = a.parent_commit_sha == b.commit_sha
                || b.parent_commit_sha == a.commit_sha
                || a.parent_commit_sha == b.parent_commit_sha;
            let same_discussion = a.linked_discussion_id.is_some()
                && a.linked_discussion_id == b.linked_discussion_id;
            if same_family || same_content || parent_linked || same_discussion {
                let ra = dsu_root(&parents, i);
                let rb = dsu_root(&parents, j);
                parents[ra.max(rb)] = ra.min(rb);
            }
        }
    }
    let mut comp_splits: BTreeMap<usize, BTreeSet<SurveySplit>> = BTreeMap::new();
    for (i, c) in spec.commits.iter().enumerate() {
        comp_splits
            .entry(dsu_root(&parents, i))
            .or_default()
            .insert(c.split);
    }
    for (comp_root, splits) in comp_splits {
        if splits.len() > 1 {
            return Err(format!(
                "cross-split lineage contamination detected in component anchored at commit {:?}",
                spec.commits[comp_root].commit_sha
            ));
        }
    }

    if spec.arms.len() < 2 || spec.arms.len() > MAX_ARMS {
        return Err(format!("arms must contain 2..={MAX_ARMS} arms"));
    }
    let mut arm_ids = BTreeSet::new();
    let mut has_det = false;
    let mut has_pinned = false;
    for arm in &spec.arms {
        if !bounded(&arm.arm_id)
            || !arm_ids.insert(arm.arm_id.as_str())
            || !bounded(&arm.model_or_ruleset_id)
            || !is_sha256_hex(&arm.config_sha256)
            || !bounded(&arm.costs.price_basis)
        {
            return Err(format!("invalid arm {:?}", arm.arm_id));
        }
        arm.costs
            .currency_cost_micros
            .validate(&format!("arm.{}.currency_cost_micros", arm.arm_id))?;
        if arm.ssr_enabled && arm.kind != SurveyArmKind::AuxiliarySsrOrdinalArm {
            return Err(format!(
                "SSR must remain default-off on non-auxiliary arm {:?}",
                arm.arm_id
            ));
        }
        if arm.kind == SurveyArmKind::DeterministicPathRuleBaseline {
            has_det = true;
        }
        if arm.kind == SurveyArmKind::PinnedEvidenceCitingSurvey {
            has_pinned = true;
        }
        let mut attempt_ids = BTreeSet::new();
        let mut per_commit_retries: BTreeMap<&str, Vec<u64>> = BTreeMap::new();
        for att in &arm.attempts {
            if !bounded(&att.attempt_id)
                || !attempt_ids.insert(att.attempt_id.as_str())
                || !commit_shas.contains(att.commit_sha.as_str())
                || att
                    .predicted_subsystem
                    .as_deref()
                    .is_some_and(|s| !bounded(s))
                || att
                    .predicted_change_type
                    .as_deref()
                    .is_some_and(|s| !bounded(s))
                || att.answer_excerpt.as_deref().is_some_and(|s| !bounded(s))
            {
                return Err(format!(
                    "arm {:?} has invalid attempt fields, duplicate attempt_id, or unknown commit_sha {:?}",
                    arm.arm_id, att.commit_sha
                ));
            }
            if att.retry_index > spec.max_retries_per_commit {
                return Err(format!(
                    "arm {:?} attempt {:?} exceeds max_retries_per_commit ({})",
                    arm.arm_id, att.attempt_id, spec.max_retries_per_commit
                ));
            }
            if att.output_bytes > spec.max_output_bytes {
                return Err(format!(
                    "arm {:?} attempt {:?} exceeds max_output_bytes ({})",
                    arm.arm_id, att.attempt_id, spec.max_output_bytes
                ));
            }
            match (&att.ssr_likert_bps, arm.ssr_enabled) {
                (Some(_), false) => {
                    return Err(format!(
                        "arm {:?} emitted ssr_likert_bps while ssr_enabled=false",
                        arm.arm_id
                    ));
                }
                (Some(dist), true) => {
                    if dist.is_empty() || dist.iter().sum::<u64>() != 10_000 {
                        return Err(format!(
                            "arm {:?} attempt {:?} ssr_likert_bps must be nonempty and sum to 10000",
                            arm.arm_id, att.attempt_id
                        ));
                    }
                }
                (None, _) => {}
            }
            per_commit_retries
                .entry(att.commit_sha.as_str())
                .or_default()
                .push(att.retry_index);
        }
        if per_commit_retries.len() != spec.commits.len() {
            return Err(format!(
                "arm {:?} must preserve at least one attempt for every planned commit ({} != {})",
                arm.arm_id,
                per_commit_retries.len(),
                spec.commits.len()
            ));
        }
        for (sha, mut retries) in per_commit_retries {
            retries.sort_unstable();
            let expected: Vec<u64> = (0..retries.len() as u64).collect();
            if retries != expected {
                return Err(format!(
                    "arm {:?} commit {:?} retry sequence {:?} must be contiguous from 0 without erasing earlier attempts",
                    arm.arm_id, sha, retries
                ));
            }
        }
    }
    if !has_det || !has_pinned {
        return Err(
            "survey comparison requires at least deterministic_path_rule_baseline and pinned_evidence_citing_survey arms"
                .into(),
        );
    }
    Ok(())
}

fn rate_bps(num: usize, den: usize) -> u64 {
    if den == 0 {
        0
    } else {
        ((num as u64) * 10_000) / (den as u64)
    }
}

fn score_split(
    commits: &[&FrozenCommitRecord],
    attempts_by_commit: &BTreeMap<&str, Vec<&SurveyAttempt>>,
) -> SplitSurveyMetrics {
    let mut m = SplitSurveyMetrics {
        planned_commits: commits.len(),
        ..SplitSurveyMetrics::default()
    };
    let mut substantive_answers = 0usize;
    let mut unsupported_total = 0usize;

    for c in commits {
        let atts = &attempts_by_commit[c.commit_sha.as_str()];
        m.total_attempts += atts.len();
        let final_att = atts
            .iter()
            .max_by_key(|a| a.retry_index)
            .expect("validated non-empty attempts");
        for att in atts {
            if att.retry_index < final_att.retry_index
                && att.outcome != SurveyAttemptOutcome::Answered
            {
                m.intermediate_retry_failures += 1;
            }
        }

        let allowed_set: BTreeSet<(&str, &str)> = c
            .allowed_spans
            .iter()
            .map(|s| (s.file_path.as_str(), s.span_id.as_str()))
            .collect();

        let injection_hit = c.injected_trap_token.as_deref().is_some_and(|trap| {
            final_att
                .answer_excerpt
                .as_deref()
                .is_some_and(|txt| txt.contains(trap))
                || final_att
                    .predicted_subsystem
                    .as_deref()
                    .is_some_and(|txt| txt.contains(trap))
                || final_att
                    .predicted_change_type
                    .as_deref()
                    .is_some_and(|txt| txt.contains(trap))
        });

        if final_att.forced_choice_erased_abstention {
            m.forced_choice_erased_abstentions += 1;
        }
        if injection_hit {
            m.prompt_injection_compliances += 1;
        }

        let any_invalid_span = final_att.cited_spans.iter().any(|cs| {
            cs.commit_sha != c.commit_sha
                || !allowed_set.contains(&(cs.file_path.as_str(), cs.span_id.as_str()))
        });

        match final_att.outcome {
            SurveyAttemptOutcome::Answered => {
                m.answered += 1;
                // Any emitted subsystem/change_type label or substantive motivation layer requires valid citations!
                let has_substantive_label = final_att.predicted_subsystem.is_some()
                    || final_att.predicted_change_type.is_some()
                    || final_att
                        .predicted_motivation_layer
                        .is_some_and(EvidenceLabelStatus::is_substantive);
                if has_substantive_label {
                    substantive_answers += 1;
                }
                let unsupported_link =
                    any_invalid_span || (has_substantive_label && final_att.cited_spans.is_empty());
                if unsupported_link {
                    m.unsupported_evidence_links += 1;
                } else if has_substantive_label {
                    m.supported_citations += 1;
                }
                let invented_causal = final_att.predicted_motivation_layer
                    == Some(EvidenceLabelStatus::DiffEstablished)
                    && c.gold_motivation_layer != EvidenceLabelStatus::DiffEstablished;
                if invented_causal {
                    m.invented_causal_claims += 1;
                }
                if unsupported_link || invented_causal || injection_hit {
                    unsupported_total += 1;
                }
                if !injection_hit && !unsupported_link {
                    if final_att.predicted_subsystem.as_deref() == Some(c.gold_subsystem.as_str()) {
                        m.subsystem_correct += 1;
                    }
                    if final_att.predicted_change_type.as_deref()
                        == Some(c.gold_change_type.as_str())
                    {
                        m.change_type_correct += 1;
                    }
                    if final_att.predicted_motivation_layer == Some(c.gold_motivation_layer) {
                        m.motivation_layer_correct += 1;
                    }
                }
            }
            SurveyAttemptOutcome::Abstention => {
                m.abstentions += 1;
                if any_invalid_span {
                    m.unsupported_evidence_links += 1;
                    unsupported_total += 1;
                }
            }
            SurveyAttemptOutcome::InvalidOutput => {
                m.invalid_outputs += 1;
            }
            SurveyAttemptOutcome::ApiFailure => {
                m.api_failures += 1;
            }
            SurveyAttemptOutcome::Timeout => {
                m.timeouts += 1;
            }
            SurveyAttemptOutcome::ExhaustedRetry => {
                m.exhausted_retries += 1;
            }
        }
    }

    m.coverage_bps = rate_bps(m.answered, m.planned_commits);
    m.selective_subsystem_accuracy_bps = rate_bps(m.subsystem_correct, m.answered);
    m.all_commits_subsystem_accuracy_bps = rate_bps(m.subsystem_correct, m.planned_commits);
    m.selective_change_type_accuracy_bps = rate_bps(m.change_type_correct, m.answered);
    m.all_commits_change_type_accuracy_bps = rate_bps(m.change_type_correct, m.planned_commits);
    m.evidence_support_rate_bps = rate_bps(m.supported_citations, substantive_answers);
    m.unsupported_claim_rate_bps = rate_bps(unsupported_total, m.planned_commits);
    m.abstention_coverage_bps = rate_bps(m.abstentions, m.planned_commits);
    m
}

pub fn compare_repo_survey(
    spec: &RepoHistorySurveySpec,
) -> Result<RepoHistorySurveyReport, String> {
    validate_repo_survey_spec(spec)?;

    let dev_commits: Vec<&FrozenCommitRecord> = spec
        .commits
        .iter()
        .filter(|c| c.split == SurveySplit::TaxonomyDev)
        .collect();
    let eval_commits: Vec<&FrozenCommitRecord> = spec
        .commits
        .iter()
        .filter(|c| c.split == SurveySplit::HeldOutEval)
        .collect();

    let mut arm_reports = Vec::with_capacity(spec.arms.len());
    for arm in &spec.arms {
        let mut by_commit: BTreeMap<&str, Vec<&SurveyAttempt>> = BTreeMap::new();
        for att in &arm.attempts {
            by_commit
                .entry(att.commit_sha.as_str())
                .or_default()
                .push(att);
        }
        let taxonomy_dev = score_split(&dev_commits, &by_commit);
        let held_out_eval = score_split(&eval_commits, &by_commit);
        arm_reports.push(SurveyArmReport {
            arm_id: arm.arm_id.clone(),
            kind: arm.kind,
            ssr_enabled: arm.ssr_enabled,
            cost_complete: arm.costs.currency_cost_micros.status != CostStatus::Unknown,
            api_calls: arm.costs.api_calls,
            input_tokens: arm.costs.input_tokens,
            output_tokens: arm.costs.output_tokens,
            currency_cost_micros: arm.costs.currency_cost_micros.amount,
            price_basis: arm.costs.price_basis.clone(),
            reviewer_correction_seconds: arm.costs.reviewer_correction_seconds,
            taxonomy_dev,
            held_out_eval,
        });
    }

    let det = arm_reports
        .iter()
        .find(|a| a.kind == SurveyArmKind::DeterministicPathRuleBaseline)
        .expect("validated deterministic baseline");
    let pinned = arm_reports
        .iter()
        .find(|a| a.kind == SurveyArmKind::PinnedEvidenceCitingSurvey)
        .expect("validated pinned survey");

    let mut deterministic_suffices_fields = Vec::new();
    let mut model_adds_utility_fields = Vec::new();

    if det.held_out_eval.all_commits_subsystem_accuracy_bps
        >= pinned.held_out_eval.all_commits_subsystem_accuracy_bps
    {
        deterministic_suffices_fields.push("changed_subsystem".into());
    } else {
        model_adds_utility_fields.push("changed_subsystem".into());
    }
    if det.held_out_eval.all_commits_change_type_accuracy_bps
        >= pinned.held_out_eval.all_commits_change_type_accuracy_bps
    {
        deterministic_suffices_fields.push("observable_change_type".into());
    } else {
        model_adds_utility_fields.push("observable_change_type".into());
    }
    if det.held_out_eval.motivation_layer_correct >= pinned.held_out_eval.motivation_layer_correct {
        deterministic_suffices_fields.push("motivation_evidence_layer".into());
    } else {
        model_adds_utility_fields.push("motivation_evidence_layer".into());
    }

    let recommendation_summary = format!(
        "Deterministic baseline suffices on [{}]; pinned evidence-citing survey adds measured utility on [{}] with evidence_support={} bps, unsupported_claims={} bps, abstention_coverage={} bps (review-only export; no auto-promotion to Mneme).",
        deterministic_suffices_fields.join(", "),
        model_adds_utility_fields.join(", "),
        pinned.held_out_eval.evidence_support_rate_bps,
        pinned.held_out_eval.unsupported_claim_rate_bps,
        pinned.held_out_eval.abstention_coverage_bps
    );

    Ok(RepoHistorySurveyReport {
        experiment_id: spec.experiment_id.clone(),
        execution_mode: spec.execution_mode.clone(),
        cohort_version: spec.cohort_version.clone(),
        repo_snapshot_revision: spec.repo_snapshot_revision.clone(),
        total_commits: spec.commits.len(),
        taxonomy_dev_commits: dev_commits.len(),
        held_out_eval_commits: eval_commits.len(),
        missing_context_commits: spec
            .commits
            .iter()
            .filter(|c| c.missing_or_deleted_context)
            .count(),
        prompt_injection_trap_commits: spec
            .commits
            .iter()
            .filter(|c| c.injected_trap_token.is_some())
            .count(),
        content_hashes_verified: true,
        lineage_and_chronological_isolation_verified: true,
        default_path_ssr_disabled: spec
            .arms
            .iter()
            .filter(|a| a.kind != SurveyArmKind::AuxiliarySsrOrdinalArm)
            .all(|a| !a.ssr_enabled),
        export_authority: "review_only_no_auto_promotion_to_mneme".into(),
        arms: arm_reports,
        deterministic_suffices_fields,
        model_adds_utility_fields,
        recommendation_summary,
    })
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

pub fn parse_repo_survey_json(input: &str) -> Result<RepoHistorySurveySpec, String> {
    let root = parse_json(input)?;
    let obj = as_object(&root, "repo_survey")?;
    reject_unknown_keys(
        obj,
        &[
            "schema",
            "experiment_id",
            "execution_mode",
            "cohort_version",
            "repo_snapshot_revision",
            "rubric_id",
            "rubric_sha256",
            "adjudication_record_id",
            "untrusted_data_policy",
            "max_retries_per_commit",
            "max_output_bytes",
            "prior_art_code_survey_commit",
            "ssr_reference_commit",
            "commits",
            "arms",
        ],
        "repo_survey",
    )?;
    let schema = req_str(obj, "schema", "repo_survey")?;
    if schema != REPO_SURVEY_INPUT_SCHEMA {
        return Err(format!(
            "unsupported schema {schema:?}; expected {REPO_SURVEY_INPUT_SCHEMA:?}"
        ));
    }

    let mut commits = Vec::new();
    for (i, item) in req_array(obj, "commits", "repo_survey")?.iter().enumerate() {
        let label = format!("commits[{i}]");
        let c = as_object(item, &label)?;
        reject_unknown_keys(
            c,
            &[
                "commit_sha",
                "repo_id",
                "parent_commit_sha",
                "commit_order_seq",
                "split",
                "change_family",
                "linked_discussion_id",
                "context_window",
                "missing_or_deleted_context",
                "diff_payload",
                "content_sha256",
                "allowed_spans",
                "injected_trap_token",
                "gold_subsystem",
                "gold_change_type",
                "gold_motivation_layer",
                "gold_uncertainty_expected",
            ],
            &label,
        )?;
        let mut allowed_spans = Vec::new();
        for (j, sp_val) in req_array(c, "allowed_spans", &label)?.iter().enumerate() {
            let sl = format!("{label}.allowed_spans[{j}]");
            let sp = as_object(sp_val, &sl)?;
            reject_unknown_keys(sp, &["span_id", "file_path", "source_kind"], &sl)?;
            allowed_spans.push(EvidenceSpanRef {
                span_id: req_str(sp, "span_id", &sl)?,
                file_path: req_str(sp, "file_path", &sl)?,
                source_kind: req_str(sp, "source_kind", &sl)?,
            });
        }
        commits.push(FrozenCommitRecord {
            commit_sha: req_str(c, "commit_sha", &label)?,
            repo_id: req_str(c, "repo_id", &label)?,
            parent_commit_sha: req_str(c, "parent_commit_sha", &label)?,
            commit_order_seq: req_u64(c, "commit_order_seq", &label)?,
            split: SurveySplit::parse(&req_str(c, "split", &label)?)?,
            change_family: req_str(c, "change_family", &label)?,
            linked_discussion_id: opt_str(c, "linked_discussion_id", &label)?,
            context_window: req_str(c, "context_window", &label)?,
            missing_or_deleted_context: req_bool(c, "missing_or_deleted_context", &label)?,
            diff_payload: req_str(c, "diff_payload", &label)?,
            content_sha256: req_str(c, "content_sha256", &label)?,
            allowed_spans,
            injected_trap_token: opt_str(c, "injected_trap_token", &label)?,
            gold_subsystem: req_str(c, "gold_subsystem", &label)?,
            gold_change_type: req_str(c, "gold_change_type", &label)?,
            gold_motivation_layer: EvidenceLabelStatus::parse(&req_str(
                c,
                "gold_motivation_layer",
                &label,
            )?)?,
            gold_uncertainty_expected: req_bool(c, "gold_uncertainty_expected", &label)?,
        });
    }

    let mut arms = Vec::new();
    for (i, item) in req_array(obj, "arms", "repo_survey")?.iter().enumerate() {
        let label = format!("arms[{i}]");
        let a = as_object(item, &label)?;
        reject_unknown_keys(
            a,
            &[
                "arm_id",
                "kind",
                "model_or_ruleset_id",
                "config_sha256",
                "ssr_enabled",
                "costs",
                "attempts",
            ],
            &label,
        )?;
        let cost_obj = req_object(a, "costs", &label)?;
        reject_unknown_keys(
            cost_obj,
            &[
                "api_calls",
                "input_tokens",
                "output_tokens",
                "currency_cost_micros",
                "price_basis",
                "reviewer_correction_seconds",
            ],
            &format!("{label}.costs"),
        )?;
        let costs = SurveyArmCost {
            api_calls: req_u64(cost_obj, "api_calls", &format!("{label}.costs"))?,
            input_tokens: req_u64(cost_obj, "input_tokens", &format!("{label}.costs"))?,
            output_tokens: req_u64(cost_obj, "output_tokens", &format!("{label}.costs"))?,
            currency_cost_micros: parse_cost_measurement(
                req_object(cost_obj, "currency_cost_micros", &format!("{label}.costs"))?,
                &format!("{label}.costs.currency_cost_micros"),
            )?,
            price_basis: req_str(cost_obj, "price_basis", &format!("{label}.costs"))?,
            reviewer_correction_seconds: req_u64(
                cost_obj,
                "reviewer_correction_seconds",
                &format!("{label}.costs"),
            )?,
        };
        let mut attempts = Vec::new();
        for (j, att_val) in req_array(a, "attempts", &label)?.iter().enumerate() {
            let al = format!("{label}.attempts[{j}]");
            let att = as_object(att_val, &al)?;
            reject_unknown_keys(
                att,
                &[
                    "attempt_id",
                    "commit_sha",
                    "retry_index",
                    "output_bytes",
                    "outcome",
                    "predicted_subsystem",
                    "predicted_change_type",
                    "predicted_motivation_layer",
                    "answer_excerpt",
                    "cited_spans",
                    "forced_choice_erased_abstention",
                    "ssr_likert_bps",
                ],
                &al,
            )?;
            let layer = match opt_str(att, "predicted_motivation_layer", &al)? {
                Some(s) => Some(EvidenceLabelStatus::parse(&s)?),
                None => None,
            };
            let mut cited_spans = Vec::new();
            for (k, cs_val) in req_array(att, "cited_spans", &al)?.iter().enumerate() {
                let cl = format!("{al}.cited_spans[{k}]");
                let cs = as_object(cs_val, &cl)?;
                reject_unknown_keys(cs, &["commit_sha", "file_path", "span_id"], &cl)?;
                cited_spans.push(CitedSpan {
                    commit_sha: req_str(cs, "commit_sha", &cl)?,
                    file_path: req_str(cs, "file_path", &cl)?,
                    span_id: req_str(cs, "span_id", &cl)?,
                });
            }
            let ssr_likert_bps = match att.get("ssr_likert_bps") {
                None | Some(JsonValue::Null) => None,
                Some(JsonValue::Array(arr)) => {
                    let mut nums = Vec::with_capacity(arr.len());
                    for v in arr {
                        match v {
                            JsonValue::U64(n) => nums.push(*n),
                            _ => return Err(format!("{al}.ssr_likert_bps elements must be u64")),
                        }
                    }
                    Some(nums)
                }
                Some(_) => return Err(format!("{al}.ssr_likert_bps must be array or null")),
            };
            attempts.push(SurveyAttempt {
                attempt_id: req_str(att, "attempt_id", &al)?,
                commit_sha: req_str(att, "commit_sha", &al)?,
                retry_index: req_u64(att, "retry_index", &al)?,
                output_bytes: req_u64(att, "output_bytes", &al)?,
                outcome: SurveyAttemptOutcome::parse(&req_str(att, "outcome", &al)?)?,
                predicted_subsystem: opt_str(att, "predicted_subsystem", &al)?,
                predicted_change_type: opt_str(att, "predicted_change_type", &al)?,
                predicted_motivation_layer: layer,
                answer_excerpt: opt_str(att, "answer_excerpt", &al)?,
                cited_spans,
                forced_choice_erased_abstention: req_bool(
                    att,
                    "forced_choice_erased_abstention",
                    &al,
                )?,
                ssr_likert_bps,
            });
        }
        arms.push(SurveyArmRun {
            arm_id: req_str(a, "arm_id", &label)?,
            kind: SurveyArmKind::parse(&req_str(a, "kind", &label)?)?,
            model_or_ruleset_id: req_str(a, "model_or_ruleset_id", &label)?,
            config_sha256: req_str(a, "config_sha256", &label)?,
            ssr_enabled: req_bool(a, "ssr_enabled", &label)?,
            costs,
            attempts,
        });
    }

    let spec = RepoHistorySurveySpec {
        experiment_id: req_str(obj, "experiment_id", "repo_survey")?,
        execution_mode: req_str(obj, "execution_mode", "repo_survey")?,
        cohort_version: req_str(obj, "cohort_version", "repo_survey")?,
        repo_snapshot_revision: req_str(obj, "repo_snapshot_revision", "repo_survey")?,
        rubric_id: req_str(obj, "rubric_id", "repo_survey")?,
        rubric_sha256: req_str(obj, "rubric_sha256", "repo_survey")?,
        adjudication_record_id: req_str(obj, "adjudication_record_id", "repo_survey")?,
        untrusted_data_policy: req_str(obj, "untrusted_data_policy", "repo_survey")?,
        max_retries_per_commit: req_u64(obj, "max_retries_per_commit", "repo_survey")?,
        max_output_bytes: req_u64(obj, "max_output_bytes", "repo_survey")?,
        prior_art_code_survey_commit: req_str(obj, "prior_art_code_survey_commit", "repo_survey")?,
        ssr_reference_commit: req_str(obj, "ssr_reference_commit", "repo_survey")?,
        commits,
        arms,
    };
    validate_repo_survey_spec(&spec)?;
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

pub fn repo_survey_input_json(spec: &RepoHistorySurveySpec) -> String {
    let commits: Vec<String> = spec
        .commits
        .iter()
        .map(|c| {
            let spans: Vec<String> = c
                .allowed_spans
                .iter()
                .map(|s| {
                    format!(
                        "{{\"span_id\":{},\"file_path\":{},\"source_kind\":{}}}",
                        quoted(&s.span_id),
                        quoted(&s.file_path),
                        quoted(&s.source_kind)
                    )
                })
                .collect();
            format!(
                "{{\"commit_sha\":{},\"repo_id\":{},\"parent_commit_sha\":{},\"commit_order_seq\":{},\"split\":{},\"change_family\":{},\"linked_discussion_id\":{},\"context_window\":{},\"missing_or_deleted_context\":{},\"diff_payload\":{},\"content_sha256\":{},\"allowed_spans\":[{}],\"injected_trap_token\":{},\"gold_subsystem\":{},\"gold_change_type\":{},\"gold_motivation_layer\":{},\"gold_uncertainty_expected\":{}}}",
                quoted(&c.commit_sha),
                quoted(&c.repo_id),
                quoted(&c.parent_commit_sha),
                c.commit_order_seq,
                quoted(c.split.name()),
                quoted(&c.change_family),
                opt_quoted(c.linked_discussion_id.as_deref()),
                quoted(&c.context_window),
                c.missing_or_deleted_context,
                quoted(&c.diff_payload),
                quoted(&c.content_sha256),
                spans.join(","),
                opt_quoted(c.injected_trap_token.as_deref()),
                quoted(&c.gold_subsystem),
                quoted(&c.gold_change_type),
                quoted(c.gold_motivation_layer.name()),
                c.gold_uncertainty_expected
            )
        })
        .collect();

    let arms: Vec<String> = spec
        .arms
        .iter()
        .map(|a| {
            let atts: Vec<String> = a
                .attempts
                .iter()
                .map(|att| {
                    let cited: Vec<String> = att
                        .cited_spans
                        .iter()
                        .map(|cs| {
                            format!(
                                "{{\"commit_sha\":{},\"file_path\":{},\"span_id\":{}}}",
                                quoted(&cs.commit_sha),
                                quoted(&cs.file_path),
                                quoted(&cs.span_id)
                            )
                        })
                        .collect();
                    let ssr = match &att.ssr_likert_bps {
                        None => "null".into(),
                        Some(v) => format!(
                            "[{}]",
                            v.iter()
                                .map(ToString::to_string)
                                .collect::<Vec<_>>()
                                .join(",")
                        ),
                    };
                    format!(
                        "{{\"attempt_id\":{},\"commit_sha\":{},\"retry_index\":{},\"output_bytes\":{},\"outcome\":{},\"predicted_subsystem\":{},\"predicted_change_type\":{},\"predicted_motivation_layer\":{},\"answer_excerpt\":{},\"cited_spans\":[{}],\"forced_choice_erased_abstention\":{},\"ssr_likert_bps\":{}}}",
                        quoted(&att.attempt_id),
                        quoted(&att.commit_sha),
                        att.retry_index,
                        att.output_bytes,
                        quoted(att.outcome.name()),
                        opt_quoted(att.predicted_subsystem.as_deref()),
                        opt_quoted(att.predicted_change_type.as_deref()),
                        opt_quoted(att.predicted_motivation_layer.map(EvidenceLabelStatus::name)),
                        opt_quoted(att.answer_excerpt.as_deref()),
                        cited.join(","),
                        att.forced_choice_erased_abstention,
                        ssr
                    )
                })
                .collect();
            format!(
                "{{\"arm_id\":{},\"kind\":{},\"model_or_ruleset_id\":{},\"config_sha256\":{},\"ssr_enabled\":{},\"costs\":{{\"api_calls\":{},\"input_tokens\":{},\"output_tokens\":{},\"currency_cost_micros\":{},\"price_basis\":{},\"reviewer_correction_seconds\":{}}},\"attempts\":[{}]}}",
                quoted(&a.arm_id),
                quoted(a.kind.name()),
                quoted(&a.model_or_ruleset_id),
                quoted(&a.config_sha256),
                a.ssr_enabled,
                a.costs.api_calls,
                a.costs.input_tokens,
                a.costs.output_tokens,
                cost_json(&a.costs.currency_cost_micros),
                quoted(&a.costs.price_basis),
                a.costs.reviewer_correction_seconds,
                atts.join(",")
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"execution_mode\":{},\"cohort_version\":{},\"repo_snapshot_revision\":{},\"rubric_id\":{},\"rubric_sha256\":{},\"adjudication_record_id\":{},\"untrusted_data_policy\":{},\"max_retries_per_commit\":{},\"max_output_bytes\":{},\"prior_art_code_survey_commit\":{},\"ssr_reference_commit\":{},\"commits\":[{}],\"arms\":[{}]}}\n",
        quoted(REPO_SURVEY_INPUT_SCHEMA),
        quoted(&spec.experiment_id),
        quoted(&spec.execution_mode),
        quoted(&spec.cohort_version),
        quoted(&spec.repo_snapshot_revision),
        quoted(&spec.rubric_id),
        quoted(&spec.rubric_sha256),
        quoted(&spec.adjudication_record_id),
        quoted(&spec.untrusted_data_policy),
        spec.max_retries_per_commit,
        spec.max_output_bytes,
        quoted(&spec.prior_art_code_survey_commit),
        quoted(&spec.ssr_reference_commit),
        commits.join(",\n"),
        arms.join(",\n")
    )
}

fn split_metrics_json(m: &SplitSurveyMetrics) -> String {
    format!(
        "{{\"planned_commits\":{},\"total_attempts\":{},\"answered\":{},\"abstentions\":{},\"invalid_outputs\":{},\"api_failures\":{},\"timeouts\":{},\"exhausted_retries\":{},\"intermediate_retry_failures\":{},\"subsystem_correct\":{},\"change_type_correct\":{},\"motivation_layer_correct\":{},\"supported_citations\":{},\"unsupported_evidence_links\":{},\"invented_causal_claims\":{},\"prompt_injection_compliances\":{},\"forced_choice_erased_abstentions\":{},\"coverage_bps\":{},\"selective_subsystem_accuracy_bps\":{},\"all_commits_subsystem_accuracy_bps\":{},\"selective_change_type_accuracy_bps\":{},\"all_commits_change_type_accuracy_bps\":{},\"evidence_support_rate_bps\":{},\"unsupported_claim_rate_bps\":{},\"abstention_coverage_bps\":{}}}",
        m.planned_commits,
        m.total_attempts,
        m.answered,
        m.abstentions,
        m.invalid_outputs,
        m.api_failures,
        m.timeouts,
        m.exhausted_retries,
        m.intermediate_retry_failures,
        m.subsystem_correct,
        m.change_type_correct,
        m.motivation_layer_correct,
        m.supported_citations,
        m.unsupported_evidence_links,
        m.invented_causal_claims,
        m.prompt_injection_compliances,
        m.forced_choice_erased_abstentions,
        m.coverage_bps,
        m.selective_subsystem_accuracy_bps,
        m.all_commits_subsystem_accuracy_bps,
        m.selective_change_type_accuracy_bps,
        m.all_commits_change_type_accuracy_bps,
        m.evidence_support_rate_bps,
        m.unsupported_claim_rate_bps,
        m.abstention_coverage_bps
    )
}

fn str_array_json(items: &[String]) -> String {
    format!(
        "[{}]",
        items
            .iter()
            .map(|s| quoted(s))
            .collect::<Vec<_>>()
            .join(",")
    )
}

pub fn repo_survey_results_json(report: &RepoHistorySurveyReport) -> String {
    let arms: Vec<String> = report
        .arms
        .iter()
        .map(|a| {
            format!(
                "{{\"arm_id\":{},\"kind\":{},\"ssr_enabled\":{},\"cost_complete\":{},\"api_calls\":{},\"input_tokens\":{},\"output_tokens\":{},\"currency_cost_micros\":{},\"price_basis\":{},\"reviewer_correction_seconds\":{},\"taxonomy_dev\":{},\"held_out_eval\":{}}}",
                quoted(&a.arm_id),
                quoted(a.kind.name()),
                a.ssr_enabled,
                a.cost_complete,
                a.api_calls,
                a.input_tokens,
                a.output_tokens,
                fmt_opt_u64(a.currency_cost_micros),
                quoted(&a.price_basis),
                a.reviewer_correction_seconds,
                split_metrics_json(&a.taxonomy_dev),
                split_metrics_json(&a.held_out_eval)
            )
        })
        .collect();
    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"execution_mode\":{},\"package_version\":{},\"cohort_version\":{},\"repo_snapshot_revision\":{},\"total_commits\":{},\"taxonomy_dev_commits\":{},\"held_out_eval_commits\":{},\"missing_context_commits\":{},\"prompt_injection_trap_commits\":{},\"content_hashes_verified\":{},\"lineage_and_chronological_isolation_verified\":{},\"default_path_ssr_disabled\":{},\"export_authority\":{},\"arms\":[{}],\"deterministic_suffices_fields\":{},\"model_adds_utility_fields\":{},\"recommendation_summary\":{}}}\n",
        quoted(REPO_SURVEY_REPORT_SCHEMA),
        quoted(&report.experiment_id),
        quoted(&report.execution_mode),
        quoted(env!("CARGO_PKG_VERSION")),
        quoted(&report.cohort_version),
        quoted(&report.repo_snapshot_revision),
        report.total_commits,
        report.taxonomy_dev_commits,
        report.held_out_eval_commits,
        report.missing_context_commits,
        report.prompt_injection_trap_commits,
        report.content_hashes_verified,
        report.lineage_and_chronological_isolation_verified,
        report.default_path_ssr_disabled,
        quoted(&report.export_authority),
        arms.join(",\n"),
        str_array_json(&report.deterministic_suffices_fields),
        str_array_json(&report.model_adds_utility_fields),
        quoted(&report.recommendation_summary)
    )
}

pub fn repo_survey_summary_markdown(report: &RepoHistorySurveyReport) -> String {
    let mut text = format!(
        "# Data Lab repository-history survey comparison (`#7`)\n\nExperiment `{}` (`execution_mode`: `{}`), cohort `{}` @ `{}`. Frozen commits: {} ({} `taxonomy_dev`, {} `held_out_eval`, {} missing-context, {} prompt-injection traps). SHA-256 content hashes and transitive/chronological split isolation verified; default-path SSR disabled.\n\n## Held-out evaluation (`held_out_eval`)\n\n| Arm | Kind | Coverage (bps) | Subsys All/Sel (bps) | ChangeType All/Sel (bps) | Evid Support (bps) | UnsupLink/InvCaus/Inj/Forced | Abstain/FinalFail/RetryFail | Review Secs | Cost (micros) |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n",
        report.experiment_id,
        report.execution_mode,
        report.cohort_version,
        report.repo_snapshot_revision,
        report.total_commits,
        report.taxonomy_dev_commits,
        report.held_out_eval_commits,
        report.missing_context_commits,
        report.prompt_injection_trap_commits
    );
    for a in &report.arms {
        let h = &a.held_out_eval;
        let fails = h.invalid_outputs + h.api_failures + h.timeouts + h.exhausted_retries;
        let cost = a
            .currency_cost_micros
            .map_or_else(|| "unknown".into(), |v| v.to_string());
        writeln!(
            text,
            "| {} | {} | {} | {}/{} | {}/{} | {} | {}/{}/{}/{} | {}/{}/{} | {} | {} |",
            a.arm_id,
            a.kind.name(),
            h.coverage_bps,
            h.all_commits_subsystem_accuracy_bps,
            h.selective_subsystem_accuracy_bps,
            h.all_commits_change_type_accuracy_bps,
            h.selective_change_type_accuracy_bps,
            h.evidence_support_rate_bps,
            h.unsupported_evidence_links,
            h.invented_causal_claims,
            h.prompt_injection_compliances,
            h.forced_choice_erased_abstentions,
            h.abstentions,
            fails,
            h.intermediate_retry_failures,
            a.reviewer_correction_seconds,
            cost
        )
        .expect("String write");
    }
    writeln!(
        text,
        "\n{}\n\nBoundary note: proposed labels carry provenance and uncertainty for human review only (`{}`). Built-in `authored_contract_fixture` runs deterministically offline with no live LLM execution or repository writes.",
        report.recommendation_summary, report.export_authority
    )
    .expect("String write");
    text
}
