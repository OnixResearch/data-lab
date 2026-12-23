//! Pure, deterministic Multi-Generation Autonomous Self-Distillation Lineage &
//! Contamination Auditor (`G0* -> G1 -> G2 -> ...` vs `DEV_GUARD` / `EVAL_CONFIRM` / `LOCKBOX`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external crates, zero filesystem,
//! clock, network, or randomness effects. Zero non-test `unwrap()`/`expect()`/`panic!()`,
//! zero safety-lint suppressions, exhaustive typed enums, and checked integer bounds.
//!
//! Guarantees:
//! - Structural alpha-normalized `noble-ssa/0` duplicate detection within each
//!   mined generation and control arm, and across generations (`%p0/%p1`, `%v0/%v1`,
//!   function name erased to `_`), reusing `noble_ssa_nwsp::alpha_normalize_noble_ssa`.
//! - Cross-generation overlap detection (`G_i` vs `G_j`, `i != j`) across
//!   `record_id`, `alpha_ssa_sha256`, `content_sha256`, `declared_fingerprint`,
//!   `scope`, and `normalized_prompt`, while allowing matched-budget control arms
//!   (`frozen_*`, `placebo*`, `control_*`, `ablation_*`, `baseline*`) to share DEV
//!   prompts with mined generations without triggering `E_LINEAGE_CROSS_GEN_OVERLAP`.
//! - Per-generation family imbalance detection using exact integer basis-point
//!   cross-multiplication (flagging whenever one family exceeds `max_family_share_bps`,
//!   default `5000` bps = `> 50%` of raw records or unique recoveries).
//! - Fail-closed `teacher_calls != 0` contamination detection (catching positive,
//!   negative, or non-integer `teacher_calls`, plus optional strict presence checks)
//!   across both mined generations and control arms.
//! - Fail-closed `0%` leakage enforcement between mined generations / control arms
//!   and held-out splits (`DEV_GUARD`, `EVAL_CONFIRM`, `LOCKBOX`), as well as between
//!   distinct held-out splits (including mandatory `LockboxFamily` disjointness).
//! - Deterministic SHA-256-sealed `lineage_manifest.json` with zero host paths.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;

use crate::json::{opt_quoted, quoted};
use crate::noble_ssa_nwsp::{
    alpha_normalize_noble_ssa, extract_noble_ssa_blocks, obj_fingerprint_seed,
    parse_flex_json_bounded, FlexJson, MAX_CORPUS_BYTES, MAX_JSONL_LINE_BYTES,
    MAX_RECORD_JSON_NODES,
};
use crate::sha256::sha256_hex;

pub const MULTIGEN_INPUT_SCHEMA: &str = "data-lab.multigen-lineage-input.v1";
pub const MULTIGEN_REPORT_SCHEMA: &str = "data-lab.multigen-lineage-report.v1";
pub const MULTIGEN_MANIFEST_SCHEMA: &str = "data-lab.multigen-lineage-manifest.v1";

pub const MAX_GENERATION_INDEX: u32 = 64;
pub const MAX_CONTROL_ARM_LABEL_BYTES: usize = 64;
pub const MAX_MULTIGEN_RECORDS: usize = 65_536;
pub const MAX_MULTIGEN_SOURCES: usize = 1_024;
pub const MAX_SPEC_JSON_NODES: usize = 524_288;
pub const DEFAULT_MAX_FAMILY_SHARE_BPS: u32 = 5_000;
pub const DEFAULT_MIN_RECORDS_FOR_FAMILY_CHECK: usize = 2;

pub const E_LINEAGE_HELDOUT_LEAKAGE: &str = "E_LINEAGE_HELDOUT_LEAKAGE";
pub const E_LINEAGE_CROSS_HELDOUT_OVERLAP: &str = "E_LINEAGE_CROSS_HELDOUT_OVERLAP";
pub const E_LINEAGE_PRIOR_EXPOSED_LEAK: &str = "E_LINEAGE_PRIOR_EXPOSED_LEAK";
pub const E_LINEAGE_TEACHER_CONTAMINATION: &str = "E_LINEAGE_TEACHER_CONTAMINATION";
pub const E_LINEAGE_CROSS_GEN_OVERLAP: &str = "E_LINEAGE_CROSS_GEN_OVERLAP";
pub const E_LINEAGE_FAMILY_IMBALANCE: &str = "E_LINEAGE_FAMILY_IMBALANCE";
pub const E_LINEAGE_ALPHA_SSA_DUPLICATE: &str = "E_LINEAGE_ALPHA_SSA_DUPLICATE";

// ---------------------------------------------------------------------------
// Exhaustive Typed Domain Model
// ---------------------------------------------------------------------------

/// Bounded 1-based autonomous self-distillation generation identifier (`G1..=G64`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GenerationId(u32);

impl GenerationId {
    pub fn new(index: u32) -> Result<Self, String> {
        if index == 0 || index > MAX_GENERATION_INDEX {
            return Err(format!(
                "generation index must be in 1..={MAX_GENERATION_INDEX}, got {index}"
            ));
        }
        Ok(Self(index))
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        let lower = trimmed.to_ascii_lowercase();
        let digits = lower
            .strip_prefix("dev_rsi_g")
            .or_else(|| lower.strip_prefix("gen_"))
            .or_else(|| lower.strip_prefix("gen-"))
            .or_else(|| lower.strip_prefix("gen"))
            .or_else(|| lower.strip_prefix('g'))
            .unwrap_or(lower.as_str());
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!(
                "invalid generation label {raw:?}; expected G1..G{MAX_GENERATION_INDEX}"
            ));
        }
        let parsed = digits
            .parse::<u32>()
            .map_err(|_| format!("generation index overflow in {raw:?}"))?;
        Self::new(parsed)
    }

    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }

    #[must_use]
    pub fn label(self) -> String {
        format!("G{}", self.0)
    }
}

/// Exhaustive classification of non-sequential experimental control arms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ControlArmKind {
    Frozen,
    Placebo,
    Control,
    Ablation,
    Baseline,
    ThetaDelta,
    LinearDelta,
}

impl ControlArmKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Frozen => "frozen",
            Self::Placebo => "placebo",
            Self::Control => "control",
            Self::Ablation => "ablation",
            Self::Baseline => "baseline",
            Self::ThetaDelta => "theta_delta",
            Self::LinearDelta => "linear_delta",
        }
    }
}

/// Bounded validated control-arm identifier (e.g. `frozen_G0`, `placebo_shuffled`,
/// `placebo_shuffled_latent`, `theta_delta_refined`, `theta_delta_latent_midpoint`,
/// `linear_delta_child`, `linear_midpoint`, `control_*`, `ablation_*`, `baseline_*`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ControlArmId {
    label: String,
    kind: ControlArmKind,
}

impl ControlArmId {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.len() > MAX_CONTROL_ARM_LABEL_BYTES {
            return Err(format!(
                "invalid control arm label {raw:?}; length must be 1..={MAX_CONTROL_ARM_LABEL_BYTES} bytes"
            ));
        }
        if !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(format!(
                "invalid control arm label {raw:?}; only ASCII letters, digits, '_', and '-' are allowed"
            ));
        }
        if trimmed.starts_with('_')
            || trimmed.starts_with('-')
            || trimmed.ends_with('_')
            || trimmed.ends_with('-')
        {
            return Err(format!(
                "invalid control arm label {raw:?}; must not start or end with '_' or '-'"
            ));
        }
        for pair in trimmed.as_bytes().windows(2) {
            if matches!(pair[0], b'_' | b'-') && matches!(pair[1], b'_' | b'-') {
                return Err(format!(
                    "invalid control arm label {raw:?}; consecutive separators are not allowed"
                ));
            }
        }

        let lower = trimmed.to_ascii_lowercase();
        let has_prefixed_suffix = |prefix: &str| -> bool {
            lower.strip_prefix(prefix).is_some_and(|rest| {
                rest.strip_prefix('_')
                    .or_else(|| rest.strip_prefix('-'))
                    .is_some_and(|suffix| !suffix.is_empty())
            })
        };

        let kind = if has_prefixed_suffix("frozen") {
            ControlArmKind::Frozen
        } else if lower == "placebo" || has_prefixed_suffix("placebo") {
            ControlArmKind::Placebo
        } else if has_prefixed_suffix("control") {
            ControlArmKind::Control
        } else if has_prefixed_suffix("ablation") {
            ControlArmKind::Ablation
        } else if lower == "baseline" || has_prefixed_suffix("baseline") {
            ControlArmKind::Baseline
        } else if has_prefixed_suffix("theta_delta") || has_prefixed_suffix("theta-delta") {
            ControlArmKind::ThetaDelta
        } else if has_prefixed_suffix("linear_delta")
            || has_prefixed_suffix("linear-delta")
            || lower == "linear_midpoint"
            || lower == "linear-midpoint"
            || has_prefixed_suffix("linear_midpoint")
            || has_prefixed_suffix("linear-midpoint")
        {
            ControlArmKind::LinearDelta
        } else {
            return Err(format!(
                "invalid control arm label {raw:?}; expected frozen_<suffix>, placebo[_<suffix>], control_<suffix>, ablation_<suffix>, baseline[_<suffix>], theta_delta_<suffix>, linear_delta_<suffix>, or linear_midpoint[_<suffix>]"
            ));
        };

        Ok(Self {
            label: trimmed.to_string(),
            kind,
        })
    }

    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    #[must_use]
    pub const fn kind(&self) -> ControlArmKind {
        self.kind
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SplitRole<'a> {
    MinedGeneration(GenerationId),
    ControlArm(&'a ControlArmId),
    HeldOut,
    PriorExposed,
}

/// Exhaustive split classification for multi-generation self-distillation audits.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LineageSplitKind {
    MinedGeneration(GenerationId),
    ControlArm(ControlArmId),
    DevGuard,
    EvalConfirm,
    Lockbox,
    PriorExposed,
}

impl LineageSplitKind {
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::MinedGeneration(g) => g.label(),
            Self::ControlArm(c) => c.label().to_string(),
            Self::DevGuard => "dev_guard".to_string(),
            Self::EvalConfirm => "eval_confirm".to_string(),
            Self::Lockbox => "lockbox".to_string(),
            Self::PriorExposed => "prior_exposed".to_string(),
        }
    }

    #[must_use]
    pub const fn is_held_out(&self) -> bool {
        match self {
            Self::MinedGeneration(_) | Self::ControlArm(_) | Self::PriorExposed => false,
            Self::DevGuard | Self::EvalConfirm | Self::Lockbox => true,
        }
    }

    #[must_use]
    pub const fn is_prior_exposed(&self) -> bool {
        match self {
            Self::PriorExposed => true,
            Self::MinedGeneration(_)
            | Self::ControlArm(_)
            | Self::DevGuard
            | Self::EvalConfirm
            | Self::Lockbox => false,
        }
    }

    #[must_use]
    pub const fn is_control_arm(&self) -> bool {
        match self {
            Self::ControlArm(_) => true,
            Self::MinedGeneration(_)
            | Self::DevGuard
            | Self::EvalConfirm
            | Self::Lockbox
            | Self::PriorExposed => false,
        }
    }

    #[must_use]
    pub const fn is_mined_generation(&self) -> bool {
        match self {
            Self::MinedGeneration(_) => true,
            Self::ControlArm(_)
            | Self::DevGuard
            | Self::EvalConfirm
            | Self::Lockbox
            | Self::PriorExposed => false,
        }
    }

    #[must_use]
    pub const fn is_lockbox(&self) -> bool {
        match self {
            Self::Lockbox => true,
            Self::MinedGeneration(_)
            | Self::ControlArm(_)
            | Self::DevGuard
            | Self::EvalConfirm
            | Self::PriorExposed => false,
        }
    }

    #[must_use]
    pub const fn generation(&self) -> Option<GenerationId> {
        match self {
            Self::MinedGeneration(g) => Some(*g),
            Self::ControlArm(_)
            | Self::DevGuard
            | Self::EvalConfirm
            | Self::Lockbox
            | Self::PriorExposed => None,
        }
    }

    #[must_use]
    pub const fn control_arm(&self) -> Option<&ControlArmId> {
        match self {
            Self::ControlArm(c) => Some(c),
            Self::MinedGeneration(_)
            | Self::DevGuard
            | Self::EvalConfirm
            | Self::Lockbox
            | Self::PriorExposed => None,
        }
    }

    const fn role(&self) -> SplitRole<'_> {
        match self {
            Self::MinedGeneration(g) => SplitRole::MinedGeneration(*g),
            Self::ControlArm(c) => SplitRole::ControlArm(c),
            Self::DevGuard | Self::EvalConfirm | Self::Lockbox => SplitRole::HeldOut,
            Self::PriorExposed => SplitRole::PriorExposed,
        }
    }

    /// Parses either a sequential mined generation (`G1..=G64`) or a typed control
    /// arm (`frozen_*`, `placebo*`, `control_*`, `ablation_*`, `baseline*`).
    pub fn parse_training_arm(raw: &str) -> Result<Self, String> {
        if let Ok(gen_id) = GenerationId::parse(raw) {
            return Ok(Self::MinedGeneration(gen_id));
        }
        if let Ok(control_id) = ControlArmId::parse(raw) {
            return Ok(Self::ControlArm(control_id));
        }
        Err(format!(
            "invalid generation or control arm label {raw:?}; expected G1..G{MAX_GENERATION_INDEX} or a control arm (frozen_<suffix>, placebo[_<suffix>], control_<suffix>, ablation_<suffix>, baseline[_<suffix>])"
        ))
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        let lower = raw.trim().to_ascii_lowercase();
        match lower.as_str() {
            "dev_guard" | "dev-guard" | "guard" => Ok(Self::DevGuard),
            "eval_confirm" | "eval-confirm" | "confirm" | "eval" | "val" => Ok(Self::EvalConfirm),
            "lockbox" | "blind_lockbox" | "blind-lockbox" | "test_lockbox" => Ok(Self::Lockbox),
            "prior_exposed" | "prior-exposed" => Ok(Self::PriorExposed),
            _ => Self::parse_training_arm(raw).map_err(|_| {
                format!(
                    "invalid lineage split {raw:?}; expected G1..G{MAX_GENERATION_INDEX}, a control arm (frozen_*, placebo*, control_*, ablation_*, baseline*), dev_guard, eval_confirm, lockbox, or prior_exposed"
                )
            }),
        }
    }
}

/// Lossless observation of `teacher_calls` metadata on a record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TeacherCallsObservation {
    Absent,
    Zero,
    NonZero(i64),
    InvalidType(String),
}

impl TeacherCallsObservation {
    #[must_use]
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Absent => "absent",
            Self::Zero => "zero",
            Self::NonZero(_) => "non_zero",
            Self::InvalidType(_) => "invalid_type",
        }
    }
}

/// Exhaustive overlap / leakage detection channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LeakageChannel {
    RecordId,
    AlphaSsaSha256,
    ContentSha256,
    DeclaredFingerprint,
    Scope,
    NormalizedPrompt,
    LockboxFamily,
    HeldOutFamily,
}

impl LeakageChannel {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RecordId => "record_id",
            Self::AlphaSsaSha256 => "alpha_ssa_sha256",
            Self::ContentSha256 => "content_sha256",
            Self::DeclaredFingerprint => "declared_fingerprint",
            Self::Scope => "scope",
            Self::NormalizedPrompt => "normalized_prompt",
            Self::LockboxFamily => "lockbox_family",
            Self::HeldOutFamily => "held_out_family",
        }
    }

    #[must_use]
    pub const fn all() -> [Self; 8] {
        [
            Self::RecordId,
            Self::AlphaSsaSha256,
            Self::ContentSha256,
            Self::DeclaredFingerprint,
            Self::Scope,
            Self::NormalizedPrompt,
            Self::LockboxFamily,
            Self::HeldOutFamily,
        ]
    }
}

/// Exact fail-closed / policy error codes (`AGENTS.md §7.2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ViolationCode {
    HeldOutLeakage,
    CrossHeldOutOverlap,
    PriorExposedLeak,
    TeacherContamination,
    CrossGenerationOverlap,
    FamilyImbalance,
    AlphaSsaDuplicate,
}

impl ViolationCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HeldOutLeakage => E_LINEAGE_HELDOUT_LEAKAGE,
            Self::CrossHeldOutOverlap => E_LINEAGE_CROSS_HELDOUT_OVERLAP,
            Self::PriorExposedLeak => E_LINEAGE_PRIOR_EXPOSED_LEAK,
            Self::TeacherContamination => E_LINEAGE_TEACHER_CONTAMINATION,
            Self::CrossGenerationOverlap => E_LINEAGE_CROSS_GEN_OVERLAP,
            Self::FamilyImbalance => E_LINEAGE_FAMILY_IMBALANCE,
            Self::AlphaSsaDuplicate => E_LINEAGE_ALPHA_SSA_DUPLICATE,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TeacherContaminationKind {
    NonZeroCount,
    InvalidType,
    MissingRequiredField,
}

impl TeacherContaminationKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NonZeroCount => "non_zero_count",
            Self::InvalidType => "invalid_type",
            Self::MissingRequiredField => "missing_required_field",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImbalanceBasis {
    RawRecords,
    UniqueRecoveries,
    RawAndUnique,
}

impl ImbalanceBasis {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RawRecords => "raw_records",
            Self::UniqueRecoveries => "unique_recoveries",
            Self::RawAndUnique => "raw_and_unique",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuditVerdict {
    Pass,
    PassWithWarnings,
    FailClosed,
}

impl AuditVerdict {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::PassWithWarnings => "PASS_WITH_WARNINGS",
            Self::FailClosed => "FAIL_CLOSED",
        }
    }
}

/// Bounded explicit policy governing multi-generation lineage auditing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineageAuditPolicy {
    pub max_family_share_bps: u32,
    pub min_records_for_family_check: usize,
    pub require_explicit_teacher_calls: bool,
    pub fail_on_cross_generation_overlap: bool,
    pub fail_on_family_imbalance: bool,
    pub fail_on_within_generation_duplicates: bool,
    pub forbid_held_out_family_overlap: bool,
}

impl LineageAuditPolicy {
    #[must_use]
    pub const fn default_strict() -> Self {
        Self {
            max_family_share_bps: DEFAULT_MAX_FAMILY_SHARE_BPS,
            min_records_for_family_check: DEFAULT_MIN_RECORDS_FOR_FAMILY_CHECK,
            require_explicit_teacher_calls: false,
            fail_on_cross_generation_overlap: true,
            fail_on_family_imbalance: false,
            fail_on_within_generation_duplicates: false,
            forbid_held_out_family_overlap: false,
        }
    }

    pub fn validate(self) -> Result<Self, String> {
        if self.max_family_share_bps == 0 || self.max_family_share_bps > 10_000 {
            return Err(format!(
                "max_family_share_bps must be in 1..=10000, got {}",
                self.max_family_share_bps
            ));
        }
        if self.min_records_for_family_check == 0
            || self.min_records_for_family_check > MAX_MULTIGEN_RECORDS
        {
            return Err(format!(
                "min_records_for_family_check must be in 1..={MAX_MULTIGEN_RECORDS}, got {}",
                self.min_records_for_family_check
            ));
        }
        Ok(self)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LineageSourceDigest {
    pub label: String,
    pub split: LineageSplitKind,
    pub sha256: String,
    pub record_count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LineageRecord {
    pub id: String,
    pub split: LineageSplitKind,
    pub source_label: String,
    pub family: Option<String>,
    pub scope: Option<String>,
    pub provenance: Option<String>,
    pub teacher_calls: TeacherCallsObservation,
    pub declared_fingerprints: Vec<String>,
    pub prompt_texts: Vec<String>,
    pub ssa_sources: Vec<String>,
    pub precomputed_alpha_ssa_hashes: Vec<String>,
    pub content_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultigenLineageSpec {
    pub corpus_id: String,
    pub policy: LineageAuditPolicy,
    pub sources: Vec<LineageSourceDigest>,
    pub records: Vec<LineageRecord>,
}

// ---------------------------------------------------------------------------
// Audit Finding & Summary Types
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WithinGenerationSsaDuplicate {
    pub generation: GenerationId,
    pub canonical_record_id: String,
    pub duplicate_record_id: String,
    pub alpha_ssa_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WithinControlArmSsaDuplicate {
    pub control_arm: ControlArmId,
    pub canonical_record_id: String,
    pub duplicate_record_id: String,
    pub alpha_ssa_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CrossGenerationOverlap {
    pub channel: LeakageChannel,
    pub key: String,
    pub earlier_generation: GenerationId,
    pub earlier_record_id: String,
    pub later_generation: GenerationId,
    pub later_record_id: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeldOutLeakViolation {
    pub channel: LeakageChannel,
    pub key: String,
    pub left_split: LineageSplitKind,
    pub left_record_id: String,
    pub right_split: LineageSplitKind,
    pub right_record_id: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TeacherContaminationViolation {
    pub split: LineageSplitKind,
    pub record_id: String,
    pub kind: TeacherContaminationKind,
    pub observed_value: String,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FamilyImbalanceFlag {
    pub generation: GenerationId,
    pub dominant_family: String,
    pub dominant_count: usize,
    pub total_records: usize,
    pub dominant_share_bps: u32,
    pub dominant_unique_family: String,
    pub dominant_unique_count: usize,
    pub total_unique_recoveries: usize,
    pub dominant_unique_share_bps: u32,
    pub max_family_share_bps: u32,
    pub basis: ImbalanceBasis,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenerationAuditSummary {
    pub generation: GenerationId,
    pub record_count: usize,
    pub unique_content_sha256_count: usize,
    pub ssa_functions_extracted: usize,
    pub unique_alpha_ssa_fingerprints: usize,
    pub within_generation_alpha_ssa_duplicates: usize,
    pub duplicate_rate_bps: u32,
    pub zero_teacher_verified_count: usize,
    pub missing_teacher_calls_count: usize,
    pub teacher_contamination_count: usize,
    pub distinct_families: usize,
    pub dominant_family: Option<String>,
    pub dominant_family_share_bps: u32,
    pub dominant_unique_family: Option<String>,
    pub dominant_unique_family_share_bps: u32,
    pub family_imbalance_flagged: bool,
    pub family_counts: BTreeMap<String, usize>,
    pub unique_recovery_family_counts: BTreeMap<String, usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ControlArmAuditSummary {
    pub control_arm: ControlArmId,
    pub record_count: usize,
    pub unique_content_sha256_count: usize,
    pub ssa_functions_extracted: usize,
    pub unique_alpha_ssa_fingerprints: usize,
    pub within_arm_alpha_ssa_duplicates: usize,
    pub duplicate_rate_bps: u32,
    pub zero_teacher_verified_count: usize,
    pub missing_teacher_calls_count: usize,
    pub teacher_contamination_count: usize,
    pub distinct_families: usize,
    pub dominant_family: Option<String>,
    pub dominant_family_share_bps: u32,
    pub dominant_unique_family: Option<String>,
    pub dominant_unique_family_share_bps: u32,
    pub family_counts: BTreeMap<String, usize>,
    pub unique_recovery_family_counts: BTreeMap<String, usize>,
    pub shared_dev_overlap_with_generations: BTreeMap<String, usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeldOutSplitSummary {
    pub split: LineageSplitKind,
    pub record_count: usize,
    pub unique_content_sha256_count: usize,
    pub ssa_functions_extracted: usize,
    pub unique_alpha_ssa_fingerprints: usize,
    pub distinct_families: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LineageAuditRow {
    pub id: String,
    pub split: LineageSplitKind,
    pub source_label: String,
    pub family: Option<String>,
    pub provenance: Option<String>,
    pub teacher_calls: TeacherCallsObservation,
    pub content_sha256: String,
    pub alpha_ssa_fingerprints: Vec<String>,
    pub held_out_leaked: bool,
    pub prior_exposed_leaked: bool,
    pub cross_generation_overlapped: bool,
    pub within_generation_duplicate_of: Option<String>,
    pub teacher_contaminated: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultigenLineageAuditReport {
    pub corpus_id: String,
    pub policy: LineageAuditPolicy,
    pub verdict: AuditVerdict,
    pub passed: bool,
    pub clean: bool,
    pub violation_codes: Vec<ViolationCode>,
    pub zero_held_out_leakage: bool,
    pub zero_cross_held_out_overlap: bool,
    pub zero_prior_exposed_leakage: bool,
    pub zero_cross_generation_overlap: bool,
    pub zero_teacher_contamination: bool,
    pub family_imbalance_flagged: bool,
    pub total_records: usize,
    pub mined_generation_count: usize,
    pub control_arm_count: usize,
    pub held_out_split_count: usize,
    pub prior_exposed_record_count: usize,
    pub sources: Vec<LineageSourceDigest>,
    pub generation_summaries: Vec<GenerationAuditSummary>,
    pub control_arm_summaries: Vec<ControlArmAuditSummary>,
    pub held_out_summaries: Vec<HeldOutSplitSummary>,
    pub leakage_channel_counts: BTreeMap<LeakageChannel, usize>,
    pub held_out_leaks: Vec<HeldOutLeakViolation>,
    pub cross_held_out_overlaps: Vec<HeldOutLeakViolation>,
    pub prior_exposed_leaks: Vec<HeldOutLeakViolation>,
    pub cross_generation_overlaps: Vec<CrossGenerationOverlap>,
    pub within_generation_ssa_duplicates: Vec<WithinGenerationSsaDuplicate>,
    pub within_control_arm_ssa_duplicates: Vec<WithinControlArmSsaDuplicate>,
    pub teacher_contaminations: Vec<TeacherContaminationViolation>,
    pub family_imbalance_flags: Vec<FamilyImbalanceFlag>,
    pub rows: Vec<LineageAuditRow>,
    pub corpus_fingerprint_sha256: String,
    pub manifest_sha256: String,
}

// ---------------------------------------------------------------------------
// Bounded Ingestion (JSONL, Task Manifest, Sealed Hash-Only Lockbox)
// ---------------------------------------------------------------------------

fn normalize_ws(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn push_unique(vec: &mut Vec<String>, item: String) {
    if !item.is_empty() && !vec.contains(&item) {
        vec.push(item);
    }
}

fn observe_teacher_calls_value(val: &FlexJson) -> TeacherCallsObservation {
    match val {
        FlexJson::Int(0) => TeacherCallsObservation::Zero,
        FlexJson::Int(n) => TeacherCallsObservation::NonZero(*n),
        FlexJson::Null => TeacherCallsObservation::InvalidType("null".to_string()),
        FlexJson::Bool(b) => TeacherCallsObservation::InvalidType(format!("bool({b})")),
        FlexJson::FloatToken(f) => TeacherCallsObservation::InvalidType(format!("float({f})")),
        FlexJson::String(s) => TeacherCallsObservation::InvalidType(format!("string({s})")),
        FlexJson::Array(a) => TeacherCallsObservation::InvalidType(format!("array({})", a.len())),
        FlexJson::Object(m) => TeacherCallsObservation::InvalidType(format!("object({})", m.len())),
    }
}

fn extract_teacher_calls(
    obj: &BTreeMap<String, FlexJson>,
    inherited: &TeacherCallsObservation,
) -> TeacherCallsObservation {
    if let Some(val) = obj.get("teacher_calls") {
        return observe_teacher_calls_value(val);
    }
    if let Some(meta) = obj.get("metadata").and_then(FlexJson::as_obj) {
        if let Some(val) = meta.get("teacher_calls") {
            return observe_teacher_calls_value(val);
        }
    }
    inherited.clone()
}

fn record_from_json_object(
    obj: &BTreeMap<String, FlexJson>,
    split: LineageSplitKind,
    source_label: &str,
    line_idx: usize,
    raw_line: &str,
    inherited_teacher_calls: &TeacherCallsObservation,
) -> LineageRecord {
    let id = obj
        .get("id")
        .or_else(|| obj.get("task_id"))
        .or_else(|| obj.get("scenario_id"))
        .and_then(FlexJson::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("{}:{}:line_{line_idx}", split.label(), source_label));

    let family = obj
        .get("family")
        .and_then(FlexJson::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let scope = obj
        .get("scope")
        .and_then(FlexJson::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let provenance = obj
        .get("provenance")
        .and_then(FlexJson::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let teacher_calls = extract_teacher_calls(obj, inherited_teacher_calls);

    let mut declared_fingerprints = Vec::new();
    for fp_key in [
        "content_fingerprint",
        "reference_fixed_sha256",
        "fixed_sha256",
        "sha256",
        "normalized_parent",
        "scenario_fingerprint",
    ] {
        if let Some(s) = obj.get(fp_key).and_then(FlexJson::as_str) {
            let t = s.trim();
            if !t.is_empty() {
                push_unique(&mut declared_fingerprints, t.to_string());
            }
        }
    }

    let mut precomputed_alpha_ssa_hashes = Vec::new();
    for akey in ["alpha_normalized_sha256", "alpha_ssa_sha256"] {
        if let Some(s) = obj.get(akey).and_then(FlexJson::as_str) {
            let t = s.trim();
            if !t.is_empty() {
                push_unique(&mut precomputed_alpha_ssa_hashes, t.to_string());
            }
        }
    }

    let mut ssa_sources = Vec::new();
    for ssa_key in [
        "initial_ssa",
        "buggy_ssa",
        "fixed_ssa",
        "candidate_ssa",
        "repaired_ssa",
        "admitted_code",
        "ssa_source",
        "noble_ssa",
        "code",
        "source",
    ] {
        if let Some(s) = obj.get(ssa_key).and_then(FlexJson::as_str) {
            if !s.trim().is_empty() {
                push_unique(&mut ssa_sources, s.to_string());
            }
        }
    }

    let mut prompt_texts = Vec::new();
    if let Some(prompt) = obj.get("prompt").and_then(FlexJson::as_str) {
        if !prompt.trim().is_empty() {
            push_unique(&mut prompt_texts, prompt.to_string());
            for blk in extract_noble_ssa_blocks(prompt) {
                push_unique(&mut ssa_sources, blk);
            }
        }
    }

    // Extract SSA from user & assistant turns only (deliberately skip `system`
    // turns so shared system-prompt instructions never cause false SSA collisions).
    if let Some(msgs) = obj.get("messages").and_then(FlexJson::as_array) {
        for msg_val in msgs {
            let Some(msg_obj) = msg_val.as_obj() else {
                continue;
            };
            let role = msg_obj.get("role").and_then(FlexJson::as_str).unwrap_or("");
            let content = msg_obj
                .get("content")
                .and_then(FlexJson::as_str)
                .unwrap_or("");
            if content.trim().is_empty() {
                continue;
            }
            if role == "user" {
                push_unique(&mut prompt_texts, content.to_string());
                for blk in extract_noble_ssa_blocks(content) {
                    push_unique(&mut ssa_sources, blk);
                }
            } else if role == "assistant" {
                for blk in extract_noble_ssa_blocks(content) {
                    push_unique(&mut ssa_sources, blk);
                }
            }
        }
    }

    let content_sha256 = sha256_hex(raw_line.trim().as_bytes());

    LineageRecord {
        id,
        split,
        source_label: source_label.to_string(),
        family,
        scope,
        provenance,
        teacher_calls,
        declared_fingerprints,
        prompt_texts,
        ssa_sources,
        precomputed_alpha_ssa_hashes,
        content_sha256,
    }
}

/// Parses a JSONL self-mined generation dataset OR single-object JSON held-out/lockbox
/// manifest into bounded `LineageRecord`s.
pub fn ingest_lineage_dataset_text(
    source_label: &str,
    split: LineageSplitKind,
    content: &str,
) -> Result<(LineageSourceDigest, Vec<LineageRecord>), String> {
    if content.len() > MAX_CORPUS_BYTES {
        return Err(format!(
            "dataset {source_label:?} exceeds maximum bounded size ({MAX_CORPUS_BYTES} bytes)"
        ));
    }
    let file_sha256 = sha256_hex(content.as_bytes());
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return Err(format!("dataset {source_label:?} is empty"));
    }

    // Attempt single-object JSON manifest parse first when content is a single JSON object.
    if trimmed.starts_with('{') && trimmed.ends_with('}') && !trimmed.contains("\n{") {
        if let Ok(FlexJson::Object(root)) =
            parse_flex_json_bounded(trimmed, MAX_CORPUS_BYTES, MAX_SPEC_JSON_NODES)
        {
            if let Some(records) = try_ingest_lineage_manifest(&root, &split, source_label)? {
                if records.is_empty() {
                    return Err(format!("manifest {source_label:?} contained zero records"));
                }
                let digest = LineageSourceDigest {
                    label: source_label.to_string(),
                    split,
                    sha256: file_sha256,
                    record_count: records.len(),
                };
                return Ok((digest, records));
            }
        }
    }

    // Standard JSONL parsing (one JSON object per non-empty line).
    let mut records = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        if records.len() >= MAX_MULTIGEN_RECORDS {
            return Err(format!(
                "dataset {source_label:?} exceeds maximum record bound ({MAX_MULTIGEN_RECORDS})"
            ));
        }
        let val = parse_flex_json_bounded(s, MAX_JSONL_LINE_BYTES, MAX_RECORD_JSON_NODES)
            .map_err(|e| format!("{source_label}: line {}: {e}", idx + 1))?;
        let Some(obj) = val.as_obj() else {
            return Err(format!(
                "{source_label}: line {}: expected JSON object",
                idx + 1
            ));
        };
        records.push(record_from_json_object(
            obj,
            split.clone(),
            source_label,
            idx + 1,
            s,
            &TeacherCallsObservation::Absent,
        ));
    }

    if records.is_empty() {
        return Err(format!("dataset {source_label:?} contained zero records"));
    }

    let digest = LineageSourceDigest {
        label: source_label.to_string(),
        split,
        sha256: file_sha256,
        record_count: records.len(),
    };
    Ok((digest, records))
}

fn try_ingest_lineage_manifest(
    root: &BTreeMap<String, FlexJson>,
    split: &LineageSplitKind,
    source_label: &str,
) -> Result<Option<Vec<LineageRecord>>, String> {
    let inherited_teacher = root
        .get("teacher_calls")
        .map_or(TeacherCallsObservation::Absent, observe_teacher_calls_value);

    // Format A: `{"tasks": [...]}` or `{"items": [...]}` or `{"records": [...]}`
    for list_key in ["tasks", "items", "records"] {
        if let Some(arr) = root.get(list_key).and_then(FlexJson::as_array) {
            if arr.len() > MAX_MULTIGEN_RECORDS {
                return Err(format!(
                    "{source_label}: {list_key} exceeds maximum record bound ({MAX_MULTIGEN_RECORDS})"
                ));
            }
            let mut records = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                let Some(obj) = item.as_obj() else {
                    return Err(format!(
                        "{source_label}: {list_key}[{idx}] must be a JSON object"
                    ));
                };
                let synthetic_raw = format!(
                    "{source_label}:{list_key}:{idx}:{}",
                    obj_fingerprint_seed(obj)
                );
                records.push(record_from_json_object(
                    obj,
                    split.clone(),
                    source_label,
                    idx + 1,
                    &synthetic_raw,
                    &inherited_teacher,
                ));
            }
            return Ok(Some(records));
        }
    }

    // Format B: Sealed aggregate lockbox/held-out manifest
    // (`{"ids": [...], "families": [...], "fingerprints": [...], "alpha_ssa_hashes": [...], "scopes": [...]}`)
    let has_sealed_lists = [
        "ids",
        "families",
        "fingerprints",
        "alpha_ssa_hashes",
        "scopes",
    ]
    .iter()
    .any(|k| root.contains_key(*k));

    if has_sealed_lists {
        let collect_strs = |key: &str| -> Vec<String> {
            root.get(key)
                .and_then(FlexJson::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(FlexJson::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default()
        };
        let ids = collect_strs("ids");
        let families = collect_strs("families");
        let fps = collect_strs("fingerprints");
        let alphas = collect_strs("alpha_ssa_hashes");
        let scopes = collect_strs("scopes");
        let max_len = ids
            .len()
            .max(families.len())
            .max(fps.len())
            .max(alphas.len())
            .max(scopes.len());
        if max_len > MAX_MULTIGEN_RECORDS {
            return Err(format!(
                "{source_label}: sealed manifest exceeds maximum record bound ({MAX_MULTIGEN_RECORDS})"
            ));
        }
        let mut records = Vec::with_capacity(max_len);
        for i in 0..max_len {
            let id = ids
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("{source_label}:sealed_{i:04}"));
            let family = families.get(i).cloned();
            let scope = scopes.get(i).cloned();
            let mut declared_fingerprints = Vec::new();
            if let Some(fp) = fps.get(i) {
                declared_fingerprints.push(fp.clone());
            }
            let mut precomputed_alpha_ssa_hashes = Vec::new();
            if let Some(a) = alphas.get(i) {
                precomputed_alpha_ssa_hashes.push(a.clone());
            }
            let seed = format!(
                "{}|{}|{}|{}|{}",
                id,
                family.as_deref().unwrap_or(""),
                scope.as_deref().unwrap_or(""),
                declared_fingerprints.first().map_or("", String::as_str),
                precomputed_alpha_ssa_hashes
                    .first()
                    .map_or("", String::as_str)
            );
            records.push(LineageRecord {
                id,
                split: split.clone(),
                source_label: source_label.to_string(),
                family,
                scope,
                provenance: Some("sealed_manifest".to_string()),
                teacher_calls: inherited_teacher.clone(),
                declared_fingerprints,
                prompt_texts: Vec::new(),
                ssa_sources: Vec::new(),
                precomputed_alpha_ssa_hashes,
                content_sha256: sha256_hex(seed.as_bytes()),
            });
        }
        return Ok(Some(records));
    }

    Ok(None)
}

// ---------------------------------------------------------------------------
// Pure Core Multi-Generation Lineage & Contamination Engine
// ---------------------------------------------------------------------------

fn share_bps(count: usize, total: usize) -> u32 {
    if total == 0 {
        return 0;
    }
    let scaled = (count as u128).saturating_mul(10_000) / (total as u128);
    u32::try_from(scaled).unwrap_or(10_000)
}

fn exceeds_share_bps(count: usize, total: usize, max_share_bps: u32) -> bool {
    if total == 0 {
        return false;
    }
    let lhs = (count as u128).saturating_mul(10_000);
    let rhs = (total as u128).saturating_mul(u128::from(max_share_bps));
    lhs > rhs
}

fn dominant_entry(counts: &BTreeMap<String, usize>) -> (Option<String>, usize) {
    let mut best: Option<(&String, usize)> = None;
    for (fam, &cnt) in counts {
        match best {
            None => best = Some((fam, cnt)),
            Some((_, best_cnt)) if cnt > best_cnt => best = Some((fam, cnt)),
            Some(_) => {}
        }
    }
    match best {
        Some((fam, cnt)) => (Some(fam.clone()), cnt),
        None => (None, 0),
    }
}

struct ArmAccumulator {
    record_count: usize,
    content_set: BTreeSet<String>,
    ssa_extracted: usize,
    alpha_set: BTreeSet<String>,
    within_dups: usize,
    dup_record_ids: BTreeSet<String>,
    zero_teacher_verified: usize,
    missing_teacher_calls: usize,
    teacher_contaminated: usize,
    family_counts: BTreeMap<String, usize>,
    unique_recovery_keys: BTreeMap<String, BTreeSet<String>>,
}

impl ArmAccumulator {
    fn new() -> Self {
        Self {
            record_count: 0,
            content_set: BTreeSet::new(),
            ssa_extracted: 0,
            alpha_set: BTreeSet::new(),
            within_dups: 0,
            dup_record_ids: BTreeSet::new(),
            zero_teacher_verified: 0,
            missing_teacher_calls: 0,
            teacher_contaminated: 0,
            family_counts: BTreeMap::new(),
            unique_recovery_keys: BTreeMap::new(),
        }
    }

    fn record_common(
        &mut self,
        rec: &LineageRecord,
        ssa_extracted_for_row: usize,
        rec_alpha_fps: &[String],
        teacher_contaminated: bool,
    ) {
        self.record_count += 1;
        self.content_set.insert(rec.content_sha256.clone());
        self.ssa_extracted += ssa_extracted_for_row;

        match rec.teacher_calls {
            TeacherCallsObservation::Zero => self.zero_teacher_verified += 1,
            TeacherCallsObservation::Absent => self.missing_teacher_calls += 1,
            TeacherCallsObservation::NonZero(_) | TeacherCallsObservation::InvalidType(_) => {}
        }
        if teacher_contaminated {
            self.teacher_contaminated += 1;
        }

        let fam_key = rec
            .family
            .clone()
            .unwrap_or_else(|| "<unlabeled>".to_string());
        *self.family_counts.entry(fam_key.clone()).or_insert(0) += 1;
        let unique_recovery_id = rec_alpha_fps
            .first()
            .cloned()
            .unwrap_or_else(|| rec.content_sha256.clone());
        self.unique_recovery_keys
            .entry(fam_key)
            .or_default()
            .insert(unique_recovery_id);
    }
}

struct HeldOutAccumulator {
    record_count: usize,
    content_set: BTreeSet<String>,
    ssa_extracted: usize,
    alpha_set: BTreeSet<String>,
    families: BTreeSet<String>,
}

impl HeldOutAccumulator {
    fn new() -> Self {
        Self {
            record_count: 0,
            content_set: BTreeSet::new(),
            ssa_extracted: 0,
            alpha_set: BTreeSet::new(),
            families: BTreeSet::new(),
        }
    }
}

/// Runs the pure deterministic multi-generation lineage & contamination audit.
pub fn audit_multigen_lineage(
    spec: &MultigenLineageSpec,
) -> Result<MultigenLineageAuditReport, String> {
    if spec.corpus_id.is_empty() || spec.corpus_id.len() > 128 {
        return Err("corpus_id must be 1..=128 bytes".into());
    }
    let policy = spec.policy.validate()?;
    if spec.sources.len() > MAX_MULTIGEN_SOURCES {
        return Err(format!(
            "source count exceeds maximum bound ({MAX_MULTIGEN_SOURCES})"
        ));
    }
    if spec.records.is_empty() || spec.records.len() > MAX_MULTIGEN_RECORDS {
        return Err(format!(
            "corpus must contain 1..={MAX_MULTIGEN_RECORDS} records"
        ));
    }

    // Channel index: (channel, key) -> first record_id seen per LineageSplitKind.
    let mut channel_owners: BTreeMap<(LeakageChannel, String), BTreeMap<LineageSplitKind, String>> =
        BTreeMap::new();
    let mut family_owners: BTreeMap<String, BTreeMap<LineageSplitKind, String>> = BTreeMap::new();
    let mut within_gen_ssa_first: BTreeMap<(GenerationId, String), String> = BTreeMap::new();
    let mut within_control_ssa_first: BTreeMap<(ControlArmId, String), String> = BTreeMap::new();

    let mut within_generation_ssa_duplicates: Vec<WithinGenerationSsaDuplicate> = Vec::new();
    let mut within_control_arm_ssa_duplicates: Vec<WithinControlArmSsaDuplicate> = Vec::new();
    let mut teacher_contaminations: Vec<TeacherContaminationViolation> = Vec::new();
    let mut gen_accs: BTreeMap<GenerationId, ArmAccumulator> = BTreeMap::new();
    let mut control_accs: BTreeMap<ControlArmId, ArmAccumulator> = BTreeMap::new();
    let mut held_out_accs: BTreeMap<LineageSplitKind, HeldOutAccumulator> = BTreeMap::new();
    let mut prior_exposed_record_count: usize = 0;
    let mut rows: Vec<LineageAuditRow> = Vec::with_capacity(spec.records.len());

    let mut register_channel =
        |channel: LeakageChannel, key: String, split: &LineageSplitKind, record_id: &str| {
            if key.is_empty() {
                return;
            }
            channel_owners
                .entry((channel, key))
                .or_default()
                .entry(split.clone())
                .or_insert_with(|| record_id.to_string());
        };

    for rec in &spec.records {
        // Positional `RecordId` and path-shaped `Scope` are intentionally NOT registered
        // for `PriorExposed` because independent experimental waves legitimately reuse
        // positional slot IDs and scope paths (e.g. `dev_cgate_g1_0000`, `.../dev_cgate_g1_0000.py`),
        // while semantic scenario identity channels (`ContentSha256`, `DeclaredFingerprint`,
        // `NormalizedPrompt`, `AlphaSsaSha256`) enforce strict 0% cross-wave scenario reuse.
        if !rec.split.is_prior_exposed() {
            register_channel(
                LeakageChannel::RecordId,
                rec.id.clone(),
                &rec.split,
                &rec.id,
            );
            if let Some(sc) = &rec.scope {
                register_channel(LeakageChannel::Scope, sc.clone(), &rec.split, &rec.id);
            }
        }
        register_channel(
            LeakageChannel::ContentSha256,
            rec.content_sha256.clone(),
            &rec.split,
            &rec.id,
        );
        for fp in &rec.declared_fingerprints {
            register_channel(
                LeakageChannel::DeclaredFingerprint,
                fp.clone(),
                &rec.split,
                &rec.id,
            );
        }
        for prompt in &rec.prompt_texts {
            let norm = normalize_ws(prompt);
            if !norm.is_empty() {
                register_channel(
                    LeakageChannel::NormalizedPrompt,
                    sha256_hex(norm.as_bytes()),
                    &rec.split,
                    &rec.id,
                );
            }
        }
        if !rec.split.is_prior_exposed() {
            if let Some(fam) = &rec.family {
                family_owners
                    .entry(fam.clone())
                    .or_default()
                    .entry(rec.split.clone())
                    .or_insert_with(|| rec.id.clone());
            }
        }

        // Alpha-normalize every noble-ssa/0 block present in the record.
        let mut rec_alpha_fps: Vec<String> = Vec::new();
        for hash in &rec.precomputed_alpha_ssa_hashes {
            push_unique(&mut rec_alpha_fps, hash.clone());
        }
        let mut ssa_extracted_for_row: usize = 0;
        for ssa_src in &rec.ssa_sources {
            match alpha_normalize_noble_ssa(ssa_src) {
                Ok(fp) => {
                    ssa_extracted_for_row += 1;
                    push_unique(&mut rec_alpha_fps, fp.alpha_sha256);
                }
                Err(_) => {
                    let fallback = sha256_hex(normalize_ws(ssa_src).as_bytes());
                    push_unique(&mut rec_alpha_fps, fallback);
                }
            }
        }
        for alpha_hash in &rec_alpha_fps {
            register_channel(
                LeakageChannel::AlphaSsaSha256,
                alpha_hash.clone(),
                &rec.split,
                &rec.id,
            );
        }

        // Teacher contamination check (`teacher_calls != 0` always fails closed on active-wave splits;
        // `PriorExposed` historical manifests are exclusion references, not active training records).
        let mut teacher_contaminated = false;
        if !rec.split.is_prior_exposed() {
            match &rec.teacher_calls {
                TeacherCallsObservation::Zero => {}
                TeacherCallsObservation::NonZero(count) => {
                    teacher_contaminated = true;
                    teacher_contaminations.push(TeacherContaminationViolation {
                        split: rec.split.clone(),
                        record_id: rec.id.clone(),
                        kind: TeacherContaminationKind::NonZeroCount,
                        observed_value: count.to_string(),
                        detail: format!(
                            "record {}:{} reported teacher_calls={count} (strictly 0 required)",
                            rec.split.label(),
                            rec.id
                        ),
                    });
                }
                TeacherCallsObservation::InvalidType(desc) => {
                    teacher_contaminated = true;
                    teacher_contaminations.push(TeacherContaminationViolation {
                        split: rec.split.clone(),
                        record_id: rec.id.clone(),
                        kind: TeacherContaminationKind::InvalidType,
                        observed_value: desc.clone(),
                        detail: format!(
                            "record {}:{} has non-integer teacher_calls ({desc})",
                            rec.split.label(),
                            rec.id
                        ),
                    });
                }
                TeacherCallsObservation::Absent => {
                    let arm_kind_desc = match &rec.split {
                        LineageSplitKind::MinedGeneration(_) => Some("mined generation"),
                        LineageSplitKind::ControlArm(_) => Some("control arm"),
                        LineageSplitKind::DevGuard
                        | LineageSplitKind::EvalConfirm
                        | LineageSplitKind::Lockbox
                        | LineageSplitKind::PriorExposed => None,
                    };
                    if let Some(kind_desc) = arm_kind_desc {
                        if policy.require_explicit_teacher_calls {
                            teacher_contaminated = true;
                            teacher_contaminations.push(TeacherContaminationViolation {
                                split: rec.split.clone(),
                                record_id: rec.id.clone(),
                                kind: TeacherContaminationKind::MissingRequiredField,
                                observed_value: "absent".to_string(),
                                detail: format!(
                                    "{kind_desc} record {}:{} omitted required teacher_calls=0 field",
                                    rec.split.label(),
                                    rec.id
                                ),
                            });
                        }
                    }
                }
            }
        }

        // Update per-split / per-generation / per-control-arm accumulators and detect within-arm alpha-SSA duplicates.
        let mut within_dup_of: Option<String> = None;
        match &rec.split {
            LineageSplitKind::MinedGeneration(gen_id) => {
                let gen_id = *gen_id;
                let acc = gen_accs.entry(gen_id).or_insert_with(ArmAccumulator::new);
                acc.record_common(
                    rec,
                    ssa_extracted_for_row,
                    &rec_alpha_fps,
                    teacher_contaminated,
                );

                for alpha_hash in &rec_alpha_fps {
                    acc.alpha_set.insert(alpha_hash.clone());
                    let key = (gen_id, alpha_hash.clone());
                    if let Some(first_id) = within_gen_ssa_first.get(&key) {
                        if first_id != &rec.id {
                            acc.within_dups += 1;
                            acc.dup_record_ids.insert(rec.id.clone());
                            if within_dup_of.is_none() {
                                within_dup_of = Some(first_id.clone());
                            }
                            within_generation_ssa_duplicates.push(WithinGenerationSsaDuplicate {
                                generation: gen_id,
                                canonical_record_id: first_id.clone(),
                                duplicate_record_id: rec.id.clone(),
                                alpha_ssa_sha256: alpha_hash.clone(),
                            });
                        }
                    } else {
                        within_gen_ssa_first.insert(key, rec.id.clone());
                    }
                }
            }
            LineageSplitKind::ControlArm(ctrl_id) => {
                let acc = control_accs
                    .entry(ctrl_id.clone())
                    .or_insert_with(ArmAccumulator::new);
                acc.record_common(
                    rec,
                    ssa_extracted_for_row,
                    &rec_alpha_fps,
                    teacher_contaminated,
                );

                for alpha_hash in &rec_alpha_fps {
                    acc.alpha_set.insert(alpha_hash.clone());
                    let key = (ctrl_id.clone(), alpha_hash.clone());
                    if let Some(first_id) = within_control_ssa_first.get(&key) {
                        if first_id != &rec.id {
                            acc.within_dups += 1;
                            acc.dup_record_ids.insert(rec.id.clone());
                            if within_dup_of.is_none() {
                                within_dup_of = Some(first_id.clone());
                            }
                            within_control_arm_ssa_duplicates.push(WithinControlArmSsaDuplicate {
                                control_arm: ctrl_id.clone(),
                                canonical_record_id: first_id.clone(),
                                duplicate_record_id: rec.id.clone(),
                                alpha_ssa_sha256: alpha_hash.clone(),
                            });
                        }
                    } else {
                        within_control_ssa_first.insert(key, rec.id.clone());
                    }
                }
            }
            LineageSplitKind::DevGuard
            | LineageSplitKind::EvalConfirm
            | LineageSplitKind::Lockbox => {
                let acc = held_out_accs
                    .entry(rec.split.clone())
                    .or_insert_with(HeldOutAccumulator::new);
                acc.record_count += 1;
                acc.content_set.insert(rec.content_sha256.clone());
                acc.ssa_extracted += ssa_extracted_for_row;
                for alpha_hash in &rec_alpha_fps {
                    acc.alpha_set.insert(alpha_hash.clone());
                }
                if let Some(fam) = &rec.family {
                    acc.families.insert(fam.clone());
                }
            }
            LineageSplitKind::PriorExposed => {
                prior_exposed_record_count += 1;
            }
        }

        rows.push(LineageAuditRow {
            id: rec.id.clone(),
            split: rec.split.clone(),
            source_label: rec.source_label.clone(),
            family: rec.family.clone(),
            provenance: rec.provenance.clone(),
            teacher_calls: rec.teacher_calls.clone(),
            content_sha256: rec.content_sha256.clone(),
            alpha_ssa_fingerprints: rec_alpha_fps,
            held_out_leaked: false,
            prior_exposed_leaked: false,
            cross_generation_overlapped: false,
            within_generation_duplicate_of: within_dup_of,
            teacher_contaminated,
        });
    }

    // Evaluate cross-generation overlaps, held-out leaks, cross-held-out overlaps,
    // prior-exposed leaks, and allowed matched-budget control-arm sharing against mined generations.
    let mut leakage_channel_counts: BTreeMap<LeakageChannel, usize> = LeakageChannel::all()
        .into_iter()
        .map(|c| (c, 0usize))
        .collect();
    let mut held_out_leaks: Vec<HeldOutLeakViolation> = Vec::new();
    let mut cross_held_out_overlaps: Vec<HeldOutLeakViolation> = Vec::new();
    let mut prior_exposed_leaks: Vec<HeldOutLeakViolation> = Vec::new();
    let mut cross_generation_overlaps: Vec<CrossGenerationOverlap> = Vec::new();
    let mut control_shared_gen_overlaps: BTreeMap<ControlArmId, BTreeMap<String, usize>> =
        BTreeMap::new();

    let mut held_out_leaked_records: BTreeSet<(LineageSplitKind, String)> = BTreeSet::new();
    let mut prior_exposed_leaked_records: BTreeSet<(LineageSplitKind, String)> = BTreeSet::new();
    let mut cross_gen_overlapped_records: BTreeSet<(LineageSplitKind, String)> = BTreeSet::new();

    for ((channel, key), owners) in &channel_owners {
        if owners.len() <= 1 {
            continue;
        }
        let entries: Vec<(&LineageSplitKind, &String)> = owners.iter().collect();
        for i in 0..entries.len() {
            for j in (i + 1)..entries.len() {
                let (ls, lid) = entries[i];
                let (rs, rid) = entries[j];
                match (ls.role(), rs.role()) {
                    (SplitRole::MinedGeneration(g1), SplitRole::MinedGeneration(g2)) => {
                        *leakage_channel_counts.entry(*channel).or_insert(0) += 1;
                        cross_gen_overlapped_records.insert((ls.clone(), lid.clone()));
                        cross_gen_overlapped_records.insert((rs.clone(), rid.clone()));
                        cross_generation_overlaps.push(CrossGenerationOverlap {
                            channel: *channel,
                            key: key.clone(),
                            earlier_generation: g1,
                            earlier_record_id: lid.clone(),
                            later_generation: g2,
                            later_record_id: rid.clone(),
                        });
                    }
                    (SplitRole::HeldOut, SplitRole::HeldOut) => {
                        *leakage_channel_counts.entry(*channel).or_insert(0) += 1;
                        held_out_leaked_records.insert((ls.clone(), lid.clone()));
                        held_out_leaked_records.insert((rs.clone(), rid.clone()));
                        cross_held_out_overlaps.push(HeldOutLeakViolation {
                            channel: *channel,
                            key: key.clone(),
                            left_split: ls.clone(),
                            left_record_id: lid.clone(),
                            right_split: rs.clone(),
                            right_record_id: rid.clone(),
                        });
                    }
                    (SplitRole::MinedGeneration(_), SplitRole::HeldOut)
                    | (SplitRole::HeldOut, SplitRole::MinedGeneration(_))
                    | (SplitRole::ControlArm(_), SplitRole::HeldOut)
                    | (SplitRole::HeldOut, SplitRole::ControlArm(_)) => {
                        *leakage_channel_counts.entry(*channel).or_insert(0) += 1;
                        held_out_leaked_records.insert((ls.clone(), lid.clone()));
                        held_out_leaked_records.insert((rs.clone(), rid.clone()));
                        held_out_leaks.push(HeldOutLeakViolation {
                            channel: *channel,
                            key: key.clone(),
                            left_split: ls.clone(),
                            left_record_id: lid.clone(),
                            right_split: rs.clone(),
                            right_record_id: rid.clone(),
                        });
                    }
                    (SplitRole::PriorExposed, SplitRole::MinedGeneration(_))
                    | (SplitRole::MinedGeneration(_), SplitRole::PriorExposed)
                    | (SplitRole::PriorExposed, SplitRole::ControlArm(_))
                    | (SplitRole::ControlArm(_), SplitRole::PriorExposed)
                    | (SplitRole::PriorExposed, SplitRole::HeldOut)
                    | (SplitRole::HeldOut, SplitRole::PriorExposed) => {
                        *leakage_channel_counts.entry(*channel).or_insert(0) += 1;
                        prior_exposed_leaked_records.insert((ls.clone(), lid.clone()));
                        prior_exposed_leaked_records.insert((rs.clone(), rid.clone()));
                        prior_exposed_leaks.push(HeldOutLeakViolation {
                            channel: *channel,
                            key: key.clone(),
                            left_split: ls.clone(),
                            left_record_id: lid.clone(),
                            right_split: rs.clone(),
                            right_record_id: rid.clone(),
                        });
                    }
                    (SplitRole::PriorExposed, SplitRole::PriorExposed) => {
                        // Multiple historical prior-exposed manifests may overlap with each other.
                    }
                    (SplitRole::MinedGeneration(g), SplitRole::ControlArm(c))
                    | (SplitRole::ControlArm(c), SplitRole::MinedGeneration(g)) => {
                        // Control arms (e.g. `frozen_G0`, `placebo_*`) run matched-budget search
                        // on the same DEV prompts as mined generations; record for transparency
                        // without triggering `E_LINEAGE_CROSS_GEN_OVERLAP`.
                        *control_shared_gen_overlaps
                            .entry(c.clone())
                            .or_default()
                            .entry(g.label())
                            .or_insert(0) += 1;
                    }
                    (SplitRole::ControlArm(_), SplitRole::ControlArm(_)) => {
                        // Distinct control arms may share matched-budget DEV prompts cleanly.
                    }
                }
            }
        }
    }

    // Family-level held-out isolation:
    // - Lockbox families MUST ALWAYS be 0%-overlapping with every other split (`LockboxFamily`).
    // - `DEV_GUARD` / `EVAL_CONFIRM` family overlap is checked when `forbid_held_out_family_overlap` is enabled.
    for (fam, owners) in &family_owners {
        if owners.len() <= 1 {
            continue;
        }
        let entries: Vec<(&LineageSplitKind, &String)> = owners.iter().collect();
        for i in 0..entries.len() {
            for j in (i + 1)..entries.len() {
                let (ls, lid) = entries[i];
                let (rs, rid) = entries[j];
                let involves_lockbox = ls.is_lockbox() || rs.is_lockbox();
                let involves_held_out = ls.is_held_out() || rs.is_held_out();
                if involves_lockbox {
                    let ch = LeakageChannel::LockboxFamily;
                    *leakage_channel_counts.entry(ch).or_insert(0) += 1;
                    held_out_leaked_records.insert((ls.clone(), lid.clone()));
                    held_out_leaked_records.insert((rs.clone(), rid.clone()));
                    let violation = HeldOutLeakViolation {
                        channel: ch,
                        key: fam.clone(),
                        left_split: ls.clone(),
                        left_record_id: lid.clone(),
                        right_split: rs.clone(),
                        right_record_id: rid.clone(),
                    };
                    if ls.is_held_out() && rs.is_held_out() {
                        cross_held_out_overlaps.push(violation);
                    } else {
                        held_out_leaks.push(violation);
                    }
                } else if policy.forbid_held_out_family_overlap
                    && involves_held_out
                    && !(ls.is_held_out() && rs.is_held_out())
                {
                    let ch = LeakageChannel::HeldOutFamily;
                    *leakage_channel_counts.entry(ch).or_insert(0) += 1;
                    held_out_leaked_records.insert((ls.clone(), lid.clone()));
                    held_out_leaked_records.insert((rs.clone(), rid.clone()));
                    held_out_leaks.push(HeldOutLeakViolation {
                        channel: ch,
                        key: fam.clone(),
                        left_split: ls.clone(),
                        left_record_id: lid.clone(),
                        right_split: rs.clone(),
                        right_record_id: rid.clone(),
                    });
                }
            }
        }
    }

    for row in &mut rows {
        if held_out_leaked_records.contains(&(row.split.clone(), row.id.clone())) {
            row.held_out_leaked = true;
        }
        if prior_exposed_leaked_records.contains(&(row.split.clone(), row.id.clone())) {
            row.prior_exposed_leaked = true;
        }
        if cross_gen_overlapped_records.contains(&(row.split.clone(), row.id.clone())) {
            row.cross_generation_overlapped = true;
        }
    }

    // Build per-generation summaries and check family imbalance (> max_family_share_bps).
    let mut generation_summaries: Vec<GenerationAuditSummary> = Vec::with_capacity(gen_accs.len());
    let mut family_imbalance_flags: Vec<FamilyImbalanceFlag> = Vec::new();

    for (gen_id, acc) in gen_accs {
        let unique_recovery_family_counts: BTreeMap<String, usize> = acc
            .unique_recovery_keys
            .iter()
            .map(|(fam, keys)| (fam.clone(), keys.len()))
            .collect();
        let total_unique_recoveries: usize = unique_recovery_family_counts.values().copied().sum();

        let (dom_fam, dom_cnt) = dominant_entry(&acc.family_counts);
        let dom_share_bps = share_bps(dom_cnt, acc.record_count);
        let (dom_uniq_fam, dom_uniq_cnt) = dominant_entry(&unique_recovery_family_counts);
        let dom_uniq_share_bps = share_bps(dom_uniq_cnt, total_unique_recoveries);

        let raw_imbalanced = acc.record_count >= policy.min_records_for_family_check
            && exceeds_share_bps(dom_cnt, acc.record_count, policy.max_family_share_bps);
        let unique_imbalanced = total_unique_recoveries >= policy.min_records_for_family_check
            && exceeds_share_bps(
                dom_uniq_cnt,
                total_unique_recoveries,
                policy.max_family_share_bps,
            );

        let imbalance_basis = match (raw_imbalanced, unique_imbalanced) {
            (true, true) => Some(ImbalanceBasis::RawAndUnique),
            (true, false) => Some(ImbalanceBasis::RawRecords),
            (false, true) => Some(ImbalanceBasis::UniqueRecoveries),
            (false, false) => None,
        };

        if let Some(basis) = imbalance_basis {
            family_imbalance_flags.push(FamilyImbalanceFlag {
                generation: gen_id,
                dominant_family: dom_fam.clone().unwrap_or_else(|| "<unlabeled>".to_string()),
                dominant_count: dom_cnt,
                total_records: acc.record_count,
                dominant_share_bps: dom_share_bps,
                dominant_unique_family: dom_uniq_fam
                    .clone()
                    .unwrap_or_else(|| "<unlabeled>".to_string()),
                dominant_unique_count: dom_uniq_cnt,
                total_unique_recoveries,
                dominant_unique_share_bps: dom_uniq_share_bps,
                max_family_share_bps: policy.max_family_share_bps,
                basis,
            });
        }

        generation_summaries.push(GenerationAuditSummary {
            generation: gen_id,
            record_count: acc.record_count,
            unique_content_sha256_count: acc.content_set.len(),
            ssa_functions_extracted: acc.ssa_extracted,
            unique_alpha_ssa_fingerprints: acc.alpha_set.len(),
            within_generation_alpha_ssa_duplicates: acc.within_dups,
            duplicate_rate_bps: share_bps(acc.dup_record_ids.len(), acc.record_count),
            zero_teacher_verified_count: acc.zero_teacher_verified,
            missing_teacher_calls_count: acc.missing_teacher_calls,
            teacher_contamination_count: acc.teacher_contaminated,
            distinct_families: acc.family_counts.len(),
            dominant_family: dom_fam,
            dominant_family_share_bps: dom_share_bps,
            dominant_unique_family: dom_uniq_fam,
            dominant_unique_family_share_bps: dom_uniq_share_bps,
            family_imbalance_flagged: imbalance_basis.is_some(),
            family_counts: acc.family_counts,
            unique_recovery_family_counts,
        });
    }

    let mut control_arm_summaries: Vec<ControlArmAuditSummary> =
        Vec::with_capacity(control_accs.len());
    for (ctrl_id, acc) in control_accs {
        let unique_recovery_family_counts: BTreeMap<String, usize> = acc
            .unique_recovery_keys
            .iter()
            .map(|(fam, keys)| (fam.clone(), keys.len()))
            .collect();
        let total_unique_recoveries: usize = unique_recovery_family_counts.values().copied().sum();

        let (dom_fam, dom_cnt) = dominant_entry(&acc.family_counts);
        let dom_share_bps = share_bps(dom_cnt, acc.record_count);
        let (dom_uniq_fam, dom_uniq_cnt) = dominant_entry(&unique_recovery_family_counts);
        let dom_uniq_share_bps = share_bps(dom_uniq_cnt, total_unique_recoveries);
        let shared_dev_overlap_with_generations = control_shared_gen_overlaps
            .remove(&ctrl_id)
            .unwrap_or_default();

        control_arm_summaries.push(ControlArmAuditSummary {
            control_arm: ctrl_id,
            record_count: acc.record_count,
            unique_content_sha256_count: acc.content_set.len(),
            ssa_functions_extracted: acc.ssa_extracted,
            unique_alpha_ssa_fingerprints: acc.alpha_set.len(),
            within_arm_alpha_ssa_duplicates: acc.within_dups,
            duplicate_rate_bps: share_bps(acc.dup_record_ids.len(), acc.record_count),
            zero_teacher_verified_count: acc.zero_teacher_verified,
            missing_teacher_calls_count: acc.missing_teacher_calls,
            teacher_contamination_count: acc.teacher_contaminated,
            distinct_families: acc.family_counts.len(),
            dominant_family: dom_fam,
            dominant_family_share_bps: dom_share_bps,
            dominant_unique_family: dom_uniq_fam,
            dominant_unique_family_share_bps: dom_uniq_share_bps,
            family_counts: acc.family_counts,
            unique_recovery_family_counts,
            shared_dev_overlap_with_generations,
        });
    }

    let held_out_summaries: Vec<HeldOutSplitSummary> = held_out_accs
        .into_iter()
        .map(|(split, acc)| HeldOutSplitSummary {
            split,
            record_count: acc.record_count,
            unique_content_sha256_count: acc.content_set.len(),
            ssa_functions_extracted: acc.ssa_extracted,
            unique_alpha_ssa_fingerprints: acc.alpha_set.len(),
            distinct_families: acc.families.len(),
        })
        .collect();

    // Compute exact violation codes & verdict.
    let zero_held_out_leakage = held_out_leaks.is_empty();
    let zero_cross_held_out_overlap = cross_held_out_overlaps.is_empty();
    let zero_prior_exposed_leakage = prior_exposed_leaks.is_empty();
    let zero_cross_generation_overlap = cross_generation_overlaps.is_empty();
    let zero_teacher_contamination = teacher_contaminations.is_empty();
    let family_imbalance_flagged = !family_imbalance_flags.is_empty();
    let has_within_arm_dups = !within_generation_ssa_duplicates.is_empty()
        || !within_control_arm_ssa_duplicates.is_empty();

    let mut violation_codes: Vec<ViolationCode> = Vec::new();
    if !zero_held_out_leakage {
        violation_codes.push(ViolationCode::HeldOutLeakage);
    }
    if !zero_cross_held_out_overlap {
        violation_codes.push(ViolationCode::CrossHeldOutOverlap);
    }
    if !zero_prior_exposed_leakage {
        violation_codes.push(ViolationCode::PriorExposedLeak);
    }
    if !zero_teacher_contamination {
        violation_codes.push(ViolationCode::TeacherContamination);
    }
    if !zero_cross_generation_overlap && policy.fail_on_cross_generation_overlap {
        violation_codes.push(ViolationCode::CrossGenerationOverlap);
    }
    if family_imbalance_flagged && policy.fail_on_family_imbalance {
        violation_codes.push(ViolationCode::FamilyImbalance);
    }
    if has_within_arm_dups && policy.fail_on_within_generation_duplicates {
        violation_codes.push(ViolationCode::AlphaSsaDuplicate);
    }

    let has_warnings = family_imbalance_flagged
        || (!zero_cross_generation_overlap && !policy.fail_on_cross_generation_overlap);

    let verdict = if !violation_codes.is_empty() {
        AuditVerdict::FailClosed
    } else if has_warnings {
        AuditVerdict::PassWithWarnings
    } else {
        AuditVerdict::Pass
    };

    let passed = match verdict {
        AuditVerdict::Pass | AuditVerdict::PassWithWarnings => true,
        AuditVerdict::FailClosed => false,
    };
    let clean = match verdict {
        AuditVerdict::Pass => true,
        AuditVerdict::PassWithWarnings | AuditVerdict::FailClosed => false,
    };

    // Deterministic corpus fingerprint SHA-256 across sorted rows.
    let mut fp_lines: Vec<String> = rows
        .iter()
        .map(|r| {
            format!(
                "{}|{}|{}|{}|{}",
                r.split.label(),
                r.id,
                r.content_sha256,
                r.teacher_calls.kind_name(),
                r.alpha_ssa_fingerprints.join(",")
            )
        })
        .collect();
    fp_lines.sort();
    let corpus_fingerprint_sha256 = sha256_hex(fp_lines.join("\n").as_bytes());

    let mined_generation_count = generation_summaries.len();
    let control_arm_count = control_arm_summaries.len();
    let held_out_split_count = held_out_summaries.len();
    let total_records = rows.len();

    let mut report = MultigenLineageAuditReport {
        corpus_id: spec.corpus_id.clone(),
        policy,
        verdict,
        passed,
        clean,
        violation_codes,
        zero_held_out_leakage,
        zero_cross_held_out_overlap,
        zero_prior_exposed_leakage,
        zero_cross_generation_overlap,
        zero_teacher_contamination,
        family_imbalance_flagged,
        total_records,
        mined_generation_count,
        control_arm_count,
        held_out_split_count,
        prior_exposed_record_count,
        sources: spec.sources.clone(),
        generation_summaries,
        control_arm_summaries,
        held_out_summaries,
        leakage_channel_counts,
        held_out_leaks,
        cross_held_out_overlaps,
        prior_exposed_leaks,
        cross_generation_overlaps,
        within_generation_ssa_duplicates,
        within_control_arm_ssa_duplicates,
        teacher_contaminations,
        family_imbalance_flags,
        rows,
        corpus_fingerprint_sha256,
        manifest_sha256: String::new(),
    };

    let unsealed = lineage_manifest_body_json(&report);
    report.manifest_sha256 = sha256_hex(unsealed.as_bytes());
    Ok(report)
}

// ---------------------------------------------------------------------------
// Deterministic JSON / Markdown Serialization & Spec Round-Trip Parser
// ---------------------------------------------------------------------------

fn format_policy_json(p: &LineageAuditPolicy) -> String {
    format!(
        "{{\"max_family_share_bps\":{},\"min_records_for_family_check\":{},\"require_explicit_teacher_calls\":{},\"fail_on_cross_generation_overlap\":{},\"fail_on_family_imbalance\":{},\"fail_on_within_generation_duplicates\":{},\"forbid_held_out_family_overlap\":{}}}",
        p.max_family_share_bps,
        p.min_records_for_family_check,
        p.require_explicit_teacher_calls,
        p.fail_on_cross_generation_overlap,
        p.fail_on_family_imbalance,
        p.fail_on_within_generation_duplicates,
        p.forbid_held_out_family_overlap
    )
}

fn format_teacher_obs_json(obs: &TeacherCallsObservation) -> String {
    match obs {
        TeacherCallsObservation::Absent => "{\"kind\":\"absent\",\"value\":null}".to_string(),
        TeacherCallsObservation::Zero => "{\"kind\":\"zero\",\"value\":0}".to_string(),
        TeacherCallsObservation::NonZero(n) => {
            format!("{{\"kind\":\"non_zero\",\"value\":{n}}}")
        }
        TeacherCallsObservation::InvalidType(desc) => {
            format!("{{\"kind\":\"invalid_type\",\"value\":{}}}", quoted(desc))
        }
    }
}

fn format_sources_json(sources: &[LineageSourceDigest]) -> String {
    let items: Vec<String> = sources
        .iter()
        .map(|s| {
            format!(
                "{{\"label\":{},\"split\":{},\"sha256\":{},\"record_count\":{}}}",
                quoted(&s.label),
                quoted(&s.split.label()),
                quoted(&s.sha256),
                s.record_count
            )
        })
        .collect();
    format!("[{}]", items.join(",\n"))
}

fn format_str_count_map(map: &BTreeMap<String, usize>) -> String {
    let entries: Vec<String> = map
        .iter()
        .map(|(k, v)| format!("{}:{v}", quoted(k)))
        .collect();
    format!("{{{}}}", entries.join(","))
}

fn format_generation_summaries_json(summaries: &[GenerationAuditSummary]) -> String {
    let items: Vec<String> = summaries
        .iter()
        .map(|g| {
            format!(
                "{{\"generation\":{},\"generation_index\":{},\"record_count\":{},\"unique_content_sha256_count\":{},\"ssa_functions_extracted\":{},\"unique_alpha_ssa_fingerprints\":{},\"within_generation_alpha_ssa_duplicates\":{},\"duplicate_rate_bps\":{},\"zero_teacher_verified_count\":{},\"missing_teacher_calls_count\":{},\"teacher_contamination_count\":{},\"distinct_families\":{},\"dominant_family\":{},\"dominant_family_share_bps\":{},\"dominant_unique_family\":{},\"dominant_unique_family_share_bps\":{},\"family_imbalance_flagged\":{},\"family_counts\":{},\"unique_recovery_family_counts\":{}}}",
                quoted(&g.generation.label()),
                g.generation.index(),
                g.record_count,
                g.unique_content_sha256_count,
                g.ssa_functions_extracted,
                g.unique_alpha_ssa_fingerprints,
                g.within_generation_alpha_ssa_duplicates,
                g.duplicate_rate_bps,
                g.zero_teacher_verified_count,
                g.missing_teacher_calls_count,
                g.teacher_contamination_count,
                g.distinct_families,
                opt_quoted(g.dominant_family.as_deref()),
                g.dominant_family_share_bps,
                opt_quoted(g.dominant_unique_family.as_deref()),
                g.dominant_unique_family_share_bps,
                g.family_imbalance_flagged,
                format_str_count_map(&g.family_counts),
                format_str_count_map(&g.unique_recovery_family_counts),
            )
        })
        .collect();
    format!("[{}]", items.join(",\n"))
}

fn format_control_arm_summaries_json(summaries: &[ControlArmAuditSummary]) -> String {
    let items: Vec<String> = summaries
        .iter()
        .map(|c| {
            format!(
                "{{\"control_arm\":{},\"control_kind\":{},\"record_count\":{},\"unique_content_sha256_count\":{},\"ssa_functions_extracted\":{},\"unique_alpha_ssa_fingerprints\":{},\"within_arm_alpha_ssa_duplicates\":{},\"duplicate_rate_bps\":{},\"zero_teacher_verified_count\":{},\"missing_teacher_calls_count\":{},\"teacher_contamination_count\":{},\"distinct_families\":{},\"dominant_family\":{},\"dominant_family_share_bps\":{},\"dominant_unique_family\":{},\"dominant_unique_family_share_bps\":{},\"family_counts\":{},\"unique_recovery_family_counts\":{},\"shared_dev_overlap_with_generations\":{}}}",
                quoted(c.control_arm.label()),
                quoted(c.control_arm.kind().as_str()),
                c.record_count,
                c.unique_content_sha256_count,
                c.ssa_functions_extracted,
                c.unique_alpha_ssa_fingerprints,
                c.within_arm_alpha_ssa_duplicates,
                c.duplicate_rate_bps,
                c.zero_teacher_verified_count,
                c.missing_teacher_calls_count,
                c.teacher_contamination_count,
                c.distinct_families,
                opt_quoted(c.dominant_family.as_deref()),
                c.dominant_family_share_bps,
                opt_quoted(c.dominant_unique_family.as_deref()),
                c.dominant_unique_family_share_bps,
                format_str_count_map(&c.family_counts),
                format_str_count_map(&c.unique_recovery_family_counts),
                format_str_count_map(&c.shared_dev_overlap_with_generations),
            )
        })
        .collect();
    format!("[{}]", items.join(",\n"))
}

fn format_held_out_summaries_json(summaries: &[HeldOutSplitSummary]) -> String {
    let items: Vec<String> = summaries
        .iter()
        .map(|h| {
            format!(
                "{{\"split\":{},\"record_count\":{},\"unique_content_sha256_count\":{},\"ssa_functions_extracted\":{},\"unique_alpha_ssa_fingerprints\":{},\"distinct_families\":{}}}",
                quoted(&h.split.label()),
                h.record_count,
                h.unique_content_sha256_count,
                h.ssa_functions_extracted,
                h.unique_alpha_ssa_fingerprints,
                h.distinct_families
            )
        })
        .collect();
    format!("[{}]", items.join(",\n"))
}

fn format_channel_counts_json(counts: &BTreeMap<LeakageChannel, usize>) -> String {
    let entries: Vec<String> = counts
        .iter()
        .map(|(k, v)| format!("{}:{v}", quoted(k.as_str())))
        .collect();
    format!("{{{}}}", entries.join(","))
}

fn format_held_out_leaks_json(leaks: &[HeldOutLeakViolation]) -> String {
    let items: Vec<String> = leaks
        .iter()
        .map(|v| {
            format!(
                "{{\"channel\":{},\"key\":{},\"left_split\":{},\"left_record_id\":{},\"right_split\":{},\"right_record_id\":{}}}",
                quoted(v.channel.as_str()),
                quoted(&v.key),
                quoted(&v.left_split.label()),
                quoted(&v.left_record_id),
                quoted(&v.right_split.label()),
                quoted(&v.right_record_id)
            )
        })
        .collect();
    format!("[{}]", items.join(",\n"))
}

fn format_cross_gen_overlaps_json(overlaps: &[CrossGenerationOverlap]) -> String {
    let items: Vec<String> = overlaps
        .iter()
        .map(|v| {
            format!(
                "{{\"channel\":{},\"key\":{},\"earlier_generation\":{},\"earlier_record_id\":{},\"later_generation\":{},\"later_record_id\":{}}}",
                quoted(v.channel.as_str()),
                quoted(&v.key),
                quoted(&v.earlier_generation.label()),
                quoted(&v.earlier_record_id),
                quoted(&v.later_generation.label()),
                quoted(&v.later_record_id)
            )
        })
        .collect();
    format!("[{}]", items.join(",\n"))
}

fn format_within_gen_dups_json(dups: &[WithinGenerationSsaDuplicate]) -> String {
    let items: Vec<String> = dups
        .iter()
        .map(|d| {
            format!(
                "{{\"generation\":{},\"canonical_record_id\":{},\"duplicate_record_id\":{},\"alpha_ssa_sha256\":{}}}",
                quoted(&d.generation.label()),
                quoted(&d.canonical_record_id),
                quoted(&d.duplicate_record_id),
                quoted(&d.alpha_ssa_sha256)
            )
        })
        .collect();
    format!("[{}]", items.join(",\n"))
}

fn format_within_control_arm_dups_json(dups: &[WithinControlArmSsaDuplicate]) -> String {
    let items: Vec<String> = dups
        .iter()
        .map(|d| {
            format!(
                "{{\"control_arm\":{},\"control_kind\":{},\"canonical_record_id\":{},\"duplicate_record_id\":{},\"alpha_ssa_sha256\":{}}}",
                quoted(d.control_arm.label()),
                quoted(d.control_arm.kind().as_str()),
                quoted(&d.canonical_record_id),
                quoted(&d.duplicate_record_id),
                quoted(&d.alpha_ssa_sha256)
            )
        })
        .collect();
    format!("[{}]", items.join(",\n"))
}

fn format_teacher_contaminations_json(items: &[TeacherContaminationViolation]) -> String {
    let rows: Vec<String> = items
        .iter()
        .map(|v| {
            format!(
                "{{\"split\":{},\"record_id\":{},\"kind\":{},\"observed_value\":{},\"detail\":{}}}",
                quoted(&v.split.label()),
                quoted(&v.record_id),
                quoted(v.kind.as_str()),
                quoted(&v.observed_value),
                quoted(&v.detail)
            )
        })
        .collect();
    format!("[{}]", rows.join(",\n"))
}

fn format_family_imbalance_flags_json(flags: &[FamilyImbalanceFlag]) -> String {
    let rows: Vec<String> = flags
        .iter()
        .map(|f| {
            format!(
                "{{\"generation\":{},\"dominant_family\":{},\"dominant_count\":{},\"total_records\":{},\"dominant_share_bps\":{},\"dominant_unique_family\":{},\"dominant_unique_count\":{},\"total_unique_recoveries\":{},\"dominant_unique_share_bps\":{},\"max_family_share_bps\":{},\"basis\":{}}}",
                quoted(&f.generation.label()),
                quoted(&f.dominant_family),
                f.dominant_count,
                f.total_records,
                f.dominant_share_bps,
                quoted(&f.dominant_unique_family),
                f.dominant_unique_count,
                f.total_unique_recoveries,
                f.dominant_unique_share_bps,
                f.max_family_share_bps,
                quoted(f.basis.as_str())
            )
        })
        .collect();
    format!("[{}]", rows.join(",\n"))
}

fn format_violation_codes_json(codes: &[ViolationCode]) -> String {
    let items: Vec<String> = codes.iter().map(|c| quoted(c.as_str())).collect();
    format!("[{}]", items.join(","))
}

/// Emits canonical round-trippable `inputs.json`.
pub fn multigen_lineage_input_json(spec: &MultigenLineageSpec) -> String {
    let records: Vec<String> = spec
        .records
        .iter()
        .map(|r| {
            let fps: Vec<String> = r.declared_fingerprints.iter().map(|x| quoted(x)).collect();
            let prompts: Vec<String> = r.prompt_texts.iter().map(|x| quoted(x)).collect();
            let ssas: Vec<String> = r.ssa_sources.iter().map(|x| quoted(x)).collect();
            let pre_alphas: Vec<String> = r
                .precomputed_alpha_ssa_hashes
                .iter()
                .map(|x| quoted(x))
                .collect();
            format!(
                "{{\"id\":{},\"split\":{},\"source_label\":{},\"family\":{},\"scope\":{},\"provenance\":{},\"teacher_calls\":{},\"declared_fingerprints\":[{}],\"prompt_texts\":[{}],\"ssa_sources\":[{}],\"precomputed_alpha_ssa_hashes\":[{}],\"content_sha256\":{}}}",
                quoted(&r.id),
                quoted(&r.split.label()),
                quoted(&r.source_label),
                opt_quoted(r.family.as_deref()),
                opt_quoted(r.scope.as_deref()),
                opt_quoted(r.provenance.as_deref()),
                format_teacher_obs_json(&r.teacher_calls),
                fps.join(","),
                prompts.join(","),
                ssas.join(","),
                pre_alphas.join(","),
                quoted(&r.content_sha256)
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"corpus_id\":{},\"policy\":{},\"sources\":{},\"records\":[{}]}}\n",
        quoted(MULTIGEN_INPUT_SCHEMA),
        quoted(&spec.corpus_id),
        format_policy_json(&spec.policy),
        format_sources_json(&spec.sources),
        records.join(",\n")
    )
}

/// Parses a `MULTIGEN_INPUT_SCHEMA` spec JSON back into `MultigenLineageSpec`.
pub fn parse_multigen_lineage_spec_json(input: &str) -> Result<MultigenLineageSpec, String> {
    let val = parse_flex_json_bounded(input, MAX_CORPUS_BYTES, MAX_SPEC_JSON_NODES)?;
    let Some(root) = val.as_obj() else {
        return Err("multigen lineage spec root must be a JSON object".into());
    };
    let schema = root
        .get("schema")
        .and_then(FlexJson::as_str)
        .ok_or_else(|| "missing required string field 'schema'".to_string())?;
    if schema != MULTIGEN_INPUT_SCHEMA {
        return Err(format!(
            "unexpected schema {schema:?}; expected {MULTIGEN_INPUT_SCHEMA:?}"
        ));
    }
    let corpus_id = root
        .get("corpus_id")
        .and_then(FlexJson::as_str)
        .ok_or_else(|| "missing required string field 'corpus_id'".to_string())?
        .to_string();

    let policy = if let Some(pobj) = root.get("policy").and_then(FlexJson::as_obj) {
        let req_bool = |k: &str| -> Result<bool, String> {
            pobj.get(k)
                .and_then(FlexJson::as_bool)
                .ok_or_else(|| format!("policy.{k} must be boolean"))
        };
        let max_family_share_bps = pobj
            .get("max_family_share_bps")
            .and_then(FlexJson::as_i64)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| "policy.max_family_share_bps must be u32".to_string())?;
        let min_records_for_family_check = pobj
            .get("min_records_for_family_check")
            .and_then(FlexJson::as_i64)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| "policy.min_records_for_family_check must be usize".to_string())?;
        LineageAuditPolicy {
            max_family_share_bps,
            min_records_for_family_check,
            require_explicit_teacher_calls: req_bool("require_explicit_teacher_calls")?,
            fail_on_cross_generation_overlap: req_bool("fail_on_cross_generation_overlap")?,
            fail_on_family_imbalance: req_bool("fail_on_family_imbalance")?,
            fail_on_within_generation_duplicates: req_bool("fail_on_within_generation_duplicates")?,
            forbid_held_out_family_overlap: req_bool("forbid_held_out_family_overlap")?,
        }
        .validate()?
    } else {
        LineageAuditPolicy::default_strict()
    };

    let raw_sources = root
        .get("sources")
        .and_then(FlexJson::as_array)
        .ok_or_else(|| "missing required array field 'sources'".to_string())?;
    let mut sources = Vec::with_capacity(raw_sources.len());
    for (idx, item) in raw_sources.iter().enumerate() {
        let obj = item
            .as_obj()
            .ok_or_else(|| format!("sources[{idx}] must be an object"))?;
        let label = obj
            .get("label")
            .and_then(FlexJson::as_str)
            .ok_or_else(|| format!("sources[{idx}].label must be string"))?
            .to_string();
        let split_str = obj
            .get("split")
            .and_then(FlexJson::as_str)
            .ok_or_else(|| format!("sources[{idx}].split must be string"))?;
        let sha256 = obj
            .get("sha256")
            .and_then(FlexJson::as_str)
            .ok_or_else(|| format!("sources[{idx}].sha256 must be string"))?
            .to_string();
        let record_count = obj
            .get("record_count")
            .and_then(FlexJson::as_i64)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("sources[{idx}].record_count must be non-negative int"))?;
        sources.push(LineageSourceDigest {
            label,
            split: LineageSplitKind::parse(split_str)?,
            sha256,
            record_count,
        });
    }

    let raw_records = root
        .get("records")
        .and_then(FlexJson::as_array)
        .ok_or_else(|| "missing required array field 'records'".to_string())?;
    let mut records = Vec::with_capacity(raw_records.len());

    let get_str_vec =
        |obj: &BTreeMap<String, FlexJson>, key: &str| -> Result<Vec<String>, String> {
            let Some(arr) = obj.get(key).and_then(FlexJson::as_array) else {
                return Err(format!("missing required array field {key:?}"));
            };
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item
                    .as_str()
                    .ok_or_else(|| format!("array {key:?} must contain strings"))?;
                out.push(s.to_string());
            }
            Ok(out)
        };

    for (idx, item) in raw_records.iter().enumerate() {
        let obj = item
            .as_obj()
            .ok_or_else(|| format!("records[{idx}] must be an object"))?;
        let id = obj
            .get("id")
            .and_then(FlexJson::as_str)
            .ok_or_else(|| format!("records[{idx}].id must be string"))?
            .to_string();
        let split = LineageSplitKind::parse(
            obj.get("split")
                .and_then(FlexJson::as_str)
                .ok_or_else(|| format!("records[{idx}].split must be string"))?,
        )?;
        let source_label = obj
            .get("source_label")
            .and_then(FlexJson::as_str)
            .ok_or_else(|| format!("records[{idx}].source_label must be string"))?
            .to_string();
        let family = match obj.get("family") {
            None | Some(FlexJson::Null) => None,
            Some(FlexJson::String(s)) => Some(s.clone()),
            _ => return Err(format!("records[{idx}].family must be string or null")),
        };
        let scope = match obj.get("scope") {
            None | Some(FlexJson::Null) => None,
            Some(FlexJson::String(s)) => Some(s.clone()),
            _ => return Err(format!("records[{idx}].scope must be string or null")),
        };
        let provenance = match obj.get("provenance") {
            None | Some(FlexJson::Null) => None,
            Some(FlexJson::String(s)) => Some(s.clone()),
            _ => return Err(format!("records[{idx}].provenance must be string or null")),
        };
        let teacher_calls =
            match obj.get("teacher_calls") {
                None => TeacherCallsObservation::Absent,
                Some(FlexJson::Object(tc_obj)) => {
                    let kind = tc_obj
                        .get("kind")
                        .and_then(FlexJson::as_str)
                        .ok_or_else(|| {
                            format!("records[{idx}].teacher_calls.kind must be string")
                        })?;
                    match kind {
                        "absent" => TeacherCallsObservation::Absent,
                        "zero" => TeacherCallsObservation::Zero,
                        "non_zero" => {
                            let n = tc_obj.get("value").and_then(FlexJson::as_i64).ok_or_else(
                                || format!("records[{idx}].teacher_calls.value must be int"),
                            )?;
                            TeacherCallsObservation::NonZero(n)
                        }
                        "invalid_type" => {
                            let d = tc_obj
                                .get("value")
                                .and_then(FlexJson::as_str)
                                .ok_or_else(|| {
                                    format!("records[{idx}].teacher_calls.value must be string")
                                })?
                                .to_string();
                            TeacherCallsObservation::InvalidType(d)
                        }
                        other => {
                            return Err(format!(
                                "records[{idx}].teacher_calls.kind unknown value {other:?}"
                            ));
                        }
                    }
                }
                Some(other) => observe_teacher_calls_value(other),
            };
        let content_sha256 = obj
            .get("content_sha256")
            .and_then(FlexJson::as_str)
            .ok_or_else(|| format!("records[{idx}].content_sha256 must be string"))?
            .to_string();

        records.push(LineageRecord {
            id,
            split,
            source_label,
            family,
            scope,
            provenance,
            teacher_calls,
            declared_fingerprints: get_str_vec(obj, "declared_fingerprints")?,
            prompt_texts: get_str_vec(obj, "prompt_texts")?,
            ssa_sources: get_str_vec(obj, "ssa_sources")?,
            precomputed_alpha_ssa_hashes: get_str_vec(obj, "precomputed_alpha_ssa_hashes")?,
            content_sha256,
        });
    }

    Ok(MultigenLineageSpec {
        corpus_id,
        policy,
        sources,
        records,
    })
}

fn lineage_manifest_body_json(report: &MultigenLineageAuditReport) -> String {
    format!(
        "{{\"schema\":{},\"package_version\":{},\"corpus_id\":{},\"policy\":{},\"verdict\":{},\"passed\":{},\"clean\":{},\"violation_codes\":{},\"zero_held_out_leakage\":{},\"held_out_leak_count\":{},\"zero_cross_held_out_overlap\":{},\"cross_held_out_overlap_count\":{},\"zero_prior_exposed_leakage\":{},\"prior_exposed_leak_count\":{},\"zero_cross_generation_overlap\":{},\"cross_generation_overlap_count\":{},\"within_generation_alpha_ssa_duplicate_count\":{},\"within_control_arm_alpha_ssa_duplicate_count\":{},\"zero_teacher_contamination\":{},\"teacher_contamination_count\":{},\"family_imbalance_flagged\":{},\"family_imbalance_flag_count\":{},\"total_records\":{},\"mined_generation_count\":{},\"control_arm_count\":{},\"held_out_split_count\":{},\"prior_exposed_record_count\":{},\"sources\":{},\"generation_summaries\":{},\"control_arm_summaries\":{},\"held_out_summaries\":{},\"leakage_channel_counts\":{},\"held_out_leaks\":{},\"cross_held_out_overlaps\":{},\"prior_exposed_leaks\":{},\"cross_generation_overlaps\":{},\"within_generation_ssa_duplicates\":{},\"within_control_arm_ssa_duplicates\":{},\"teacher_contaminations\":{},\"family_imbalance_flags\":{},\"corpus_fingerprint_sha256\":{}}}",
        quoted(MULTIGEN_MANIFEST_SCHEMA),
        quoted(env!("CARGO_PKG_VERSION")),
        quoted(&report.corpus_id),
        format_policy_json(&report.policy),
        quoted(report.verdict.as_str()),
        report.passed,
        report.clean,
        format_violation_codes_json(&report.violation_codes),
        report.zero_held_out_leakage,
        report.held_out_leaks.len(),
        report.zero_cross_held_out_overlap,
        report.cross_held_out_overlaps.len(),
        report.zero_prior_exposed_leakage,
        report.prior_exposed_leaks.len(),
        report.zero_cross_generation_overlap,
        report.cross_generation_overlaps.len(),
        report.within_generation_ssa_duplicates.len(),
        report.within_control_arm_ssa_duplicates.len(),
        report.zero_teacher_contamination,
        report.teacher_contaminations.len(),
        report.family_imbalance_flagged,
        report.family_imbalance_flags.len(),
        report.total_records,
        report.mined_generation_count,
        report.control_arm_count,
        report.held_out_split_count,
        report.prior_exposed_record_count,
        format_sources_json(&report.sources),
        format_generation_summaries_json(&report.generation_summaries),
        format_control_arm_summaries_json(&report.control_arm_summaries),
        format_held_out_summaries_json(&report.held_out_summaries),
        format_channel_counts_json(&report.leakage_channel_counts),
        format_held_out_leaks_json(&report.held_out_leaks),
        format_cross_held_out_json(&report.cross_held_out_overlaps),
        format_held_out_leaks_json(&report.prior_exposed_leaks),
        format_cross_gen_overlaps_json(&report.cross_generation_overlaps),
        format_within_gen_dups_json(&report.within_generation_ssa_duplicates),
        format_within_control_arm_dups_json(&report.within_control_arm_ssa_duplicates),
        format_teacher_contaminations_json(&report.teacher_contaminations),
        format_family_imbalance_flags_json(&report.family_imbalance_flags),
        quoted(&report.corpus_fingerprint_sha256)
    )
}

fn format_cross_held_out_json(items: &[HeldOutLeakViolation]) -> String {
    format_held_out_leaks_json(items)
}

/// Emits the deterministic SHA-256-sealed `lineage_manifest.json`.
pub fn multigen_lineage_manifest_json(report: &MultigenLineageAuditReport) -> String {
    let body = lineage_manifest_body_json(report);
    let prefix = body.strip_suffix('}').unwrap_or(&body);
    format!(
        "{prefix},\"manifest_sha256\":{}}}\n",
        quoted(&report.manifest_sha256)
    )
}

/// Emits `results.json` preserving every candidate row and complete lineage accounting.
pub fn multigen_lineage_results_json(report: &MultigenLineageAuditReport) -> String {
    let rows: Vec<String> = report
        .rows
        .iter()
        .map(|r| {
            let alphas: Vec<String> = r.alpha_ssa_fingerprints.iter().map(|h| quoted(h)).collect();
            format!(
                "{{\"id\":{},\"split\":{},\"source_label\":{},\"family\":{},\"provenance\":{},\"teacher_calls\":{},\"content_sha256\":{},\"alpha_ssa_fingerprints\":[{}],\"held_out_leaked\":{},\"prior_exposed_leaked\":{},\"cross_generation_overlapped\":{},\"within_generation_duplicate_of\":{},\"teacher_contaminated\":{}}}",
                quoted(&r.id),
                quoted(&r.split.label()),
                quoted(&r.source_label),
                opt_quoted(r.family.as_deref()),
                opt_quoted(r.provenance.as_deref()),
                format_teacher_obs_json(&r.teacher_calls),
                quoted(&r.content_sha256),
                alphas.join(","),
                r.held_out_leaked,
                r.prior_exposed_leaked,
                r.cross_generation_overlapped,
                opt_quoted(r.within_generation_duplicate_of.as_deref()),
                r.teacher_contaminated
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"package_version\":{},\"corpus_id\":{},\"policy\":{},\"verdict\":{},\"passed\":{},\"clean\":{},\"violation_codes\":{},\"zero_held_out_leakage\":{},\"held_out_leak_count\":{},\"zero_cross_held_out_overlap\":{},\"cross_held_out_overlap_count\":{},\"zero_prior_exposed_leakage\":{},\"prior_exposed_leak_count\":{},\"zero_cross_generation_overlap\":{},\"cross_generation_overlap_count\":{},\"within_generation_alpha_ssa_duplicate_count\":{},\"within_control_arm_alpha_ssa_duplicate_count\":{},\"zero_teacher_contamination\":{},\"teacher_contamination_count\":{},\"family_imbalance_flagged\":{},\"family_imbalance_flag_count\":{},\"total_records\":{},\"mined_generation_count\":{},\"control_arm_count\":{},\"held_out_split_count\":{},\"prior_exposed_record_count\":{},\"sources\":{},\"generation_summaries\":{},\"control_arm_summaries\":{},\"held_out_summaries\":{},\"leakage_channel_counts\":{},\"held_out_leaks\":{},\"cross_held_out_overlaps\":{},\"prior_exposed_leaks\":{},\"cross_generation_overlaps\":{},\"within_generation_ssa_duplicates\":{},\"within_control_arm_ssa_duplicates\":{},\"teacher_contaminations\":{},\"family_imbalance_flags\":{},\"corpus_fingerprint_sha256\":{},\"manifest_sha256\":{},\"rows\":[{}]}}\n",
        quoted(MULTIGEN_REPORT_SCHEMA),
        quoted(env!("CARGO_PKG_VERSION")),
        quoted(&report.corpus_id),
        format_policy_json(&report.policy),
        quoted(report.verdict.as_str()),
        report.passed,
        report.clean,
        format_violation_codes_json(&report.violation_codes),
        report.zero_held_out_leakage,
        report.held_out_leaks.len(),
        report.zero_cross_held_out_overlap,
        report.cross_held_out_overlaps.len(),
        report.zero_prior_exposed_leakage,
        report.prior_exposed_leaks.len(),
        report.zero_cross_generation_overlap,
        report.cross_generation_overlaps.len(),
        report.within_generation_ssa_duplicates.len(),
        report.within_control_arm_ssa_duplicates.len(),
        report.zero_teacher_contamination,
        report.teacher_contaminations.len(),
        report.family_imbalance_flagged,
        report.family_imbalance_flags.len(),
        report.total_records,
        report.mined_generation_count,
        report.control_arm_count,
        report.held_out_split_count,
        report.prior_exposed_record_count,
        format_sources_json(&report.sources),
        format_generation_summaries_json(&report.generation_summaries),
        format_control_arm_summaries_json(&report.control_arm_summaries),
        format_held_out_summaries_json(&report.held_out_summaries),
        format_channel_counts_json(&report.leakage_channel_counts),
        format_held_out_leaks_json(&report.held_out_leaks),
        format_held_out_leaks_json(&report.cross_held_out_overlaps),
        format_held_out_leaks_json(&report.prior_exposed_leaks),
        format_cross_gen_overlaps_json(&report.cross_generation_overlaps),
        format_within_gen_dups_json(&report.within_generation_ssa_duplicates),
        format_within_control_arm_dups_json(&report.within_control_arm_ssa_duplicates),
        format_teacher_contaminations_json(&report.teacher_contaminations),
        format_family_imbalance_flags_json(&report.family_imbalance_flags),
        quoted(&report.corpus_fingerprint_sha256),
        quoted(&report.manifest_sha256),
        rows.join(",\n")
    )
}

pub fn multigen_lineage_summary_markdown(report: &MultigenLineageAuditReport) -> String {
    let mut text = format!(
        "# Data Lab Multi-Generation Self-Distillation Lineage & Contamination Report\n\n- **Corpus ID:** `{}`\n- **Verdict:** `{}` (`passed = {}`, `clean = {}`)\n- **Held-Out Leakage Violations:** `{}` (`zero_held_out_leakage = {}`)\n- **Cross-Held-Out Overlap Violations:** `{}` (`zero_cross_held_out_overlap = {}`)\n- **Prior-Exposed Leakage Violations:** `{}` (`zero_prior_exposed_leakage = {}`, `{} prior-exposed reference record(s)`)\n- **Cross-Generation Overlap Violations:** `{}` (`zero_cross_generation_overlap = {}`)\n- **Within-Generation Alpha-SSA Duplicates:** `{}`\n- **Within-Control-Arm Alpha-SSA Duplicates:** `{}`\n- **Teacher Contamination (`teacher_calls != 0`):** `{}` (`zero_teacher_contamination = {}`)\n- **Family Imbalance Flags (`> {} bps`):** `{}`\n- **Total Records Audited:** `{}` (`{} mined generation(s)`, `{} control arm(s)`, `{} held-out split(s)`, `{} prior-exposed record(s)`)\n- **Corpus Fingerprint SHA-256:** `{}`\n- **Sealed Manifest SHA-256:** `{}`\n",
        report.corpus_id,
        report.verdict.as_str(),
        report.passed,
        report.clean,
        report.held_out_leaks.len(),
        report.zero_held_out_leakage,
        report.cross_held_out_overlaps.len(),
        report.zero_cross_held_out_overlap,
        report.prior_exposed_leaks.len(),
        report.zero_prior_exposed_leakage,
        report.prior_exposed_record_count,
        report.cross_generation_overlaps.len(),
        report.zero_cross_generation_overlap,
        report.within_generation_ssa_duplicates.len(),
        report.within_control_arm_ssa_duplicates.len(),
        report.teacher_contaminations.len(),
        report.zero_teacher_contamination,
        report.policy.max_family_share_bps,
        report.family_imbalance_flags.len(),
        report.total_records,
        report.mined_generation_count,
        report.control_arm_count,
        report.held_out_split_count,
        report.prior_exposed_record_count,
        report.corpus_fingerprint_sha256,
        report.manifest_sha256,
    );

    if !report.generation_summaries.is_empty() {
        text.push_str("\n## Mined Generations\n\n| Generation | Records | Unique Alpha-SSA | Within-Gen Dups | Teacher=0 Verified | Teacher Contam | Distinct Families | Dominant Family (Raw / Unique bps) | Imbalance Flag |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |\n");
        for g in &report.generation_summaries {
            let _ = writeln!(
                text,
                "| {} | {} | {} | {} | {} | {} | {} | {} ({} / {}) | {} |",
                g.generation.label(),
                g.record_count,
                g.unique_alpha_ssa_fingerprints,
                g.within_generation_alpha_ssa_duplicates,
                g.zero_teacher_verified_count,
                g.teacher_contamination_count,
                g.distinct_families,
                g.dominant_family.as_deref().unwrap_or("-"),
                g.dominant_family_share_bps,
                g.dominant_unique_family_share_bps,
                g.family_imbalance_flagged
            );
        }
    }

    if !report.control_arm_summaries.is_empty() {
        text.push_str("\n## Control Arms\n\n| Control Arm | Kind | Records | Unique Alpha-SSA | Within-Arm Dups | Teacher=0 Verified | Teacher Contam | Distinct Families | Dominant Family (Raw / Unique bps) | Shared DEV w/ Mined Gens (Allowed) |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |\n");
        for c in &report.control_arm_summaries {
            let shared_desc = if c.shared_dev_overlap_with_generations.is_empty() {
                "none".to_string()
            } else {
                c.shared_dev_overlap_with_generations
                    .iter()
                    .map(|(gen_label, count)| format!("{gen_label}:{count}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let _ = writeln!(
                text,
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} ({} / {}) | {} |",
                c.control_arm.label(),
                c.control_arm.kind().as_str(),
                c.record_count,
                c.unique_alpha_ssa_fingerprints,
                c.within_arm_alpha_ssa_duplicates,
                c.zero_teacher_verified_count,
                c.teacher_contamination_count,
                c.distinct_families,
                c.dominant_family.as_deref().unwrap_or("-"),
                c.dominant_family_share_bps,
                c.dominant_unique_family_share_bps,
                shared_desc
            );
        }
    }

    if !report.held_out_summaries.is_empty() {
        text.push_str("\n## Held-Out Splits\n\n| Split | Records | Unique Content SHA-256 | SSA Extracted | Unique Alpha-SSA | Distinct Families |\n| --- | ---: | ---: | ---: | ---: | ---: |\n");
        for h in &report.held_out_summaries {
            let _ = writeln!(
                text,
                "| {} | {} | {} | {} | {} | {} |",
                h.split.label(),
                h.record_count,
                h.unique_content_sha256_count,
                h.ssa_functions_extracted,
                h.unique_alpha_ssa_fingerprints,
                h.distinct_families
            );
        }
    }

    if !report.held_out_leaks.is_empty() {
        text.push_str("\n## Held-Out Leakage Violations (FAIL-CLOSED)\n\n");
        for v in &report.held_out_leaks {
            let _ = writeln!(
                text,
                "- `{}` collision on `{}` between `{}:{}` and `{}:{}`",
                v.channel.as_str(),
                v.key,
                v.left_split.label(),
                v.left_record_id,
                v.right_split.label(),
                v.right_record_id
            );
        }
    }

    if !report.cross_held_out_overlaps.is_empty() {
        text.push_str("\n## Cross-Held-Out Overlap Violations (FAIL-CLOSED)\n\n");
        for v in &report.cross_held_out_overlaps {
            let _ = writeln!(
                text,
                "- `{}` collision on `{}` between `{}:{}` and `{}:{}`",
                v.channel.as_str(),
                v.key,
                v.left_split.label(),
                v.left_record_id,
                v.right_split.label(),
                v.right_record_id
            );
        }
    }

    if !report.prior_exposed_leaks.is_empty() {
        text.push_str("\n## Prior-Exposed Leakage Violations (FAIL-CLOSED)\n\n");
        for v in &report.prior_exposed_leaks {
            let _ = writeln!(
                text,
                "- `{}` collision on `{}` between `{}:{}` and `{}:{}`",
                v.channel.as_str(),
                v.key,
                v.left_split.label(),
                v.left_record_id,
                v.right_split.label(),
                v.right_record_id
            );
        }
    }

    if !report.cross_generation_overlaps.is_empty() {
        text.push_str("\n## Cross-Generation Overlap Violations\n\n");
        for v in &report.cross_generation_overlaps {
            let _ = writeln!(
                text,
                "- `{}` collision on `{}` between `{}:{}` and `{}:{}`",
                v.channel.as_str(),
                v.key,
                v.earlier_generation.label(),
                v.earlier_record_id,
                v.later_generation.label(),
                v.later_record_id
            );
        }
    }

    if !report.teacher_contaminations.is_empty() {
        text.push_str("\n## Teacher Contamination Violations (FAIL-CLOSED)\n\n");
        for v in &report.teacher_contaminations {
            let _ = writeln!(
                text,
                "- `{}:{}` (`{}`): observed `{}` — {}",
                v.split.label(),
                v.record_id,
                v.kind.as_str(),
                v.observed_value,
                v.detail
            );
        }
    }

    if !report.family_imbalance_flags.is_empty() {
        text.push_str("\n## Family Imbalance Flags\n\n");
        for f in &report.family_imbalance_flags {
            let _ = writeln!(
                text,
                "- `{}` (`{}`): dominant family `{}` = {}/{} ({} bps raw), unique `{}` = {}/{} ({} bps unique), threshold `<= {} bps`",
                f.generation.label(),
                f.basis.as_str(),
                f.dominant_family,
                f.dominant_count,
                f.total_records,
                f.dominant_share_bps,
                f.dominant_unique_family,
                f.dominant_unique_count,
                f.total_unique_recoveries,
                f.dominant_unique_share_bps,
                f.max_family_share_bps
            );
        }
    }

    if !report.within_control_arm_ssa_duplicates.is_empty() {
        text.push_str("\n## Within-Control-Arm Alpha-SSA Duplicates\n\n");
        for d in &report.within_control_arm_ssa_duplicates {
            let _ = writeln!(
                text,
                "- `{}` (`{}`): `{}` duplicates `{}` on alpha-SSA `{}`",
                d.control_arm.label(),
                d.control_arm.kind().as_str(),
                d.duplicate_record_id,
                d.canonical_record_id,
                d.alpha_ssa_sha256
            );
        }
    }

    text
}

// ---------------------------------------------------------------------------
// Deterministic Built-In Fixture (`G1`, `G2`, `DEV_GUARD`, `EVAL_CONFIRM`, `LOCKBOX`)
// ---------------------------------------------------------------------------

/// Built-in deterministic clean multi-generation fixture (`G1`, `G2`, `DEV_GUARD`,
/// `EVAL_CONFIRM`, `LOCKBOX`) with `teacher_calls = 0`, balanced families (`<= 50%`),
/// and `0%` cross-generation / held-out overlap.
pub fn default_multigen_lineage_spec() -> Result<MultigenLineageSpec, String> {
    let g1_jsonl = concat!(
        r#"{"id":"g1-self-000","split":"DEV_RSI_G1","family":"p3_unsigned_min3","scope":"phase3/g1/min3_00.nssa","provenance":"autonomous_swarm_self_discovery","teacher_calls":0,"messages":[{"role":"user","content":"Repair:\nfn g1_min3_00(%a: i64, %b: i64, %c: i64) -> i64 {\n  %c1 = i64.lt %a, %b\n  %m1 = i64.select %c1, %a, %b\n  %out = i64.add %m1, 3\n  ret %out\n}"},{"role":"assistant","content":"fn g1_min3_00(%a: i64, %b: i64, %c: i64) -> i64 {\n  %c1 = i64.ult %a, %b\n  %m1 = i64.select %c1, %a, %b\n  %out = i64.add %m1, 3\n  ret %out\n}"}]}"#,
        "\n",
        r#"{"id":"g1-self-001","split":"DEV_RSI_G1","family":"p3_horner_poly","scope":"phase3/g1/horner_01.nssa","provenance":"autonomous_swarm_self_discovery","teacher_calls":0,"messages":[{"role":"user","content":"Repair:\nfn g1_horner_01(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.mul %a, 5\n  %out = i64.sub %t0, %b\n  ret %out\n}"},{"role":"assistant","content":"fn g1_horner_01(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.mul %a, 5\n  %out = i64.add %t0, %b\n  ret %out\n}"}]}"#,
        "\n",
        r#"{"id":"g1-self-002","split":"DEV_RSI_G1","family":"p3_rot_mix_mask","scope":"phase3/g1/rot_02.nssa","provenance":"autonomous_swarm_self_discovery","teacher_calls":0,"messages":[{"role":"user","content":"Repair:\nfn g1_rot_02(%a: i64, %b: i64) -> i64 {\n  %s0 = i64.shl %a, 3\n  %out = i64.or %s0, %b\n  ret %out\n}"},{"role":"assistant","content":"fn g1_rot_02(%a: i64, %b: i64) -> i64 {\n  %s0 = i64.shl %a, 3\n  %out = i64.xor %s0, %b\n  ret %out\n}"}]}"#,
        "\n"
    );

    let g2_jsonl = concat!(
        r#"{"id":"g2-self-000","split":"DEV_RSI_G2","family":"p3_unsigned_min3","scope":"phase3/g2/min3_100.nssa","provenance":"autonomous_swarm_self_discovery","teacher_calls":0,"messages":[{"role":"user","content":"Repair:\nfn g2_min3_100(%a: i64, %b: i64, %c: i64) -> i64 {\n  %c1 = i64.lt %a, %b\n  %m1 = i64.select %c1, %b, %a\n  %out = i64.add %m1, 11\n  ret %out\n}"},{"role":"assistant","content":"fn g2_min3_100(%a: i64, %b: i64, %c: i64) -> i64 {\n  %c1 = i64.ult %a, %b\n  %m1 = i64.select %c1, %a, %b\n  %out = i64.add %m1, 11\n  ret %out\n}"}]}"#,
        "\n",
        r#"{"id":"g2-self-001","split":"DEV_RSI_G2","family":"p3_dual_shift_blend","scope":"phase3/g2/shift_101.nssa","provenance":"autonomous_swarm_self_discovery","teacher_calls":0,"messages":[{"role":"user","content":"Repair:\nfn g2_shift_101(%a: i64, %b: i64) -> i64 {\n  %s0 = i64.lshr %a, 4\n  %out = i64.and %s0, %b\n  ret %out\n}"},{"role":"assistant","content":"fn g2_shift_101(%a: i64, %b: i64) -> i64 {\n  %s0 = i64.ashr %a, 4\n  %out = i64.xor %s0, %b\n  ret %out\n}"}]}"#,
        "\n",
        r#"{"id":"g2-self-002","split":"DEV_RSI_G2","family":"p3_ternary_mux_arith","scope":"phase3/g2/mux_102.nssa","provenance":"autonomous_swarm_self_discovery","teacher_calls":0,"messages":[{"role":"user","content":"Repair:\nfn g2_mux_102(%a: i64, %b: i64, %c: i64) -> i64 {\n  %cmp = i64.lt %a, %c\n  %out = i64.select %cmp, %b, %c\n  ret %out\n}"},{"role":"assistant","content":"fn g2_mux_102(%a: i64, %b: i64, %c: i64) -> i64 {\n  %cmp = i64.ult %a, %c\n  %out = i64.select %cmp, %b, %c\n  ret %out\n}"}]}"#,
        "\n"
    );

    let dev_guard_jsonl = r#"{"id":"p3-grd-000","split":"DEV_GUARD","family":"p3_unsigned_min3","scope":"phase3/guard/min3_200.nssa","initial_ssa":"fn grd_min3_200(%a: i64, %b: i64) -> i64 {\n  %c1 = i64.lt %a, %b\n  %m1 = i64.select %c1, %a, %b\n  %out = i64.add %m1, 17\n  ret %out\n}\n"}"#;
    let eval_confirm_jsonl = r#"{"id":"p3-evc-000","split":"EVAL_CONFIRM","family":"p3_horner_poly","scope":"phase3/confirm/horner_300.nssa","initial_ssa":"fn evc_horner_300(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.mul %a, 19\n  %out = i64.sub %t0, %b\n  ret %out\n}\n"}"#;
    let lockbox_json = r#"{"tasks":[{"id":"envlab-lb-000","family":"envlab_blind_crc_fold","scope":"lockbox/crc_000.nssa","initial_ssa":"fn lb_crc_000(%x: i64, %y: i64) -> i64 {\n  %t0 = i64.xor %x, 29\n  %t1 = i64.shl %t0, 5\n  %out = i64.xor %t1, %y\n  ret %out\n}\n","expected":{}}]}"#;

    let g1 = LineageSplitKind::MinedGeneration(GenerationId::new(1)?);
    let g2 = LineageSplitKind::MinedGeneration(GenerationId::new(2)?);

    let (d_g1, mut recs) = ingest_lineage_dataset_text("fixture_g1.jsonl", g1, g1_jsonl)?;
    let (d_g2, r_g2) = ingest_lineage_dataset_text("fixture_g2.jsonl", g2, g2_jsonl)?;
    let (d_grd, r_grd) = ingest_lineage_dataset_text(
        "fixture_dev_guard.jsonl",
        LineageSplitKind::DevGuard,
        dev_guard_jsonl,
    )?;
    let (d_evc, r_evc) = ingest_lineage_dataset_text(
        "fixture_eval_confirm.jsonl",
        LineageSplitKind::EvalConfirm,
        eval_confirm_jsonl,
    )?;
    let (d_lb, r_lb) = ingest_lineage_dataset_text(
        "fixture_lockbox.json",
        LineageSplitKind::Lockbox,
        lockbox_json,
    )?;

    recs.extend(r_g2);
    recs.extend(r_grd);
    recs.extend(r_evc);
    recs.extend(r_lb);

    Ok(MultigenLineageSpec {
        corpus_id: "multigen-self-rsi-fixture-v1".to_string(),
        policy: LineageAuditPolicy::default_strict(),
        sources: vec![d_g1, d_g2, d_grd, d_evc, d_lb],
        records: recs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_fixture_passes_cleanly_and_roundtrips() {
        let spec = default_multigen_lineage_spec().unwrap();
        let report = audit_multigen_lineage(&spec).unwrap();
        assert!(report.passed);
        assert!(report.clean);
        assert_eq!(report.verdict, AuditVerdict::Pass);
        assert!(report.violation_codes.is_empty());
        assert!(report.zero_held_out_leakage);
        assert!(report.zero_cross_held_out_overlap);
        assert!(report.zero_cross_generation_overlap);
        assert!(report.zero_teacher_contamination);
        assert!(!report.family_imbalance_flagged);
        assert_eq!(report.mined_generation_count, 2);
        assert_eq!(report.held_out_split_count, 3);

        let serialized = multigen_lineage_input_json(&spec);
        let reparsed = parse_multigen_lineage_spec_json(&serialized).unwrap();
        assert_eq!(spec, reparsed);
        let report2 = audit_multigen_lineage(&reparsed).unwrap();
        assert_eq!(report.manifest_sha256, report2.manifest_sha256);
    }

    #[test]
    fn catches_cross_generation_renamed_ssa_overlap_fail_closed() {
        let g1 = r#"{"id":"g1-001","family":"p3_a","scope":"g1/a.nssa","teacher_calls":0,"initial_ssa":"fn g1_a(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.mul %a, 7\n  %out = i64.xor %t0, %b\n  ret %out\n}"}"#;
        // Same SSA structure in G2 with completely renamed function, params, and registers!
        let g2 = r#"{"id":"g2-001","family":"p3_b","scope":"g2/b.nssa","teacher_calls":0,"initial_ssa":"fn g2_disguised(%x: i64, %y: i64) -> i64 {\n  %r9 = i64.mul %x, 7\n  %ans = i64.xor %r9, %y\n  ret %ans\n}"}"#;
        let s1 = LineageSplitKind::MinedGeneration(GenerationId::new(1).unwrap());
        let s2 = LineageSplitKind::MinedGeneration(GenerationId::new(2).unwrap());
        let (d1, mut recs) = ingest_lineage_dataset_text("g1.jsonl", s1, g1).unwrap();
        let (d2, r2) = ingest_lineage_dataset_text("g2.jsonl", s2, g2).unwrap();
        recs.extend(r2);

        let report = audit_multigen_lineage(&MultigenLineageSpec {
            corpus_id: "cross-gen-overlap".into(),
            policy: LineageAuditPolicy::default_strict(),
            sources: vec![d1, d2],
            records: recs,
        })
        .unwrap();

        assert!(!report.passed);
        assert_eq!(report.verdict, AuditVerdict::FailClosed);
        assert!(!report.zero_cross_generation_overlap);
        assert!(report
            .violation_codes
            .contains(&ViolationCode::CrossGenerationOverlap));
        assert_eq!(report.cross_generation_overlaps.len(), 1);
        assert_eq!(
            report.cross_generation_overlaps[0].channel,
            LeakageChannel::AlphaSsaSha256
        );
    }

    #[test]
    fn catches_teacher_calls_nonzero_and_invalid_type_fail_closed() {
        let g1 = concat!(
            r#"{"id":"g1-clean","family":"p3_a","teacher_calls":0,"initial_ssa":"fn ok(%a: i64) -> i64 {\n  %v = i64.not %a\n  ret %v\n}"}"#,
            "\n",
            r#"{"id":"g1-teacher","family":"p3_b","teacher_calls":1,"initial_ssa":"fn bad(%a: i64) -> i64 {\n  %v = i64.neg %a\n  ret %v\n}"}"#,
            "\n",
            r#"{"id":"g1-badtype","family":"p3_c","teacher_calls":"0","initial_ssa":"fn badt(%a: i64) -> i64 {\n  %v = i64.add %a, 1\n  ret %v\n}"}"#,
            "\n"
        );
        let s1 = LineageSplitKind::MinedGeneration(GenerationId::new(1).unwrap());
        let (d1, recs) = ingest_lineage_dataset_text("g1.jsonl", s1, g1).unwrap();

        let report = audit_multigen_lineage(&MultigenLineageSpec {
            corpus_id: "teacher-contam".into(),
            policy: LineageAuditPolicy::default_strict(),
            sources: vec![d1],
            records: recs,
        })
        .unwrap();

        assert!(!report.passed);
        assert_eq!(report.verdict, AuditVerdict::FailClosed);
        assert!(!report.zero_teacher_contamination);
        assert!(report
            .violation_codes
            .contains(&ViolationCode::TeacherContamination));
        assert_eq!(report.teacher_contaminations.len(), 2);
        assert_eq!(
            report.teacher_contaminations[0].kind,
            TeacherContaminationKind::NonZeroCount
        );
        assert_eq!(
            report.teacher_contaminations[1].kind,
            TeacherContaminationKind::InvalidType
        );
    }

    #[test]
    fn flags_family_imbalance_above_50_percent_and_enforces_strict_mode() {
        // 3 of 5 recoveries (60% = 6000 bps > 5000 bps) come from fam_dom.
        let g1 = concat!(
            r#"{"id":"g1-0","family":"fam_dom","teacher_calls":0,"initial_ssa":"fn f0(%a: i64) -> i64 {\n  %v = i64.add %a, 1\n  ret %v\n}"}"#,
            "\n",
            r#"{"id":"g1-1","family":"fam_dom","teacher_calls":0,"initial_ssa":"fn f1(%a: i64) -> i64 {\n  %v = i64.add %a, 2\n  ret %v\n}"}"#,
            "\n",
            r#"{"id":"g1-2","family":"fam_dom","teacher_calls":0,"initial_ssa":"fn f2(%a: i64) -> i64 {\n  %v = i64.add %a, 3\n  ret %v\n}"}"#,
            "\n",
            r#"{"id":"g1-3","family":"fam_alt1","teacher_calls":0,"initial_ssa":"fn f3(%a: i64) -> i64 {\n  %v = i64.add %a, 4\n  ret %v\n}"}"#,
            "\n",
            r#"{"id":"g1-4","family":"fam_alt2","teacher_calls":0,"initial_ssa":"fn f4(%a: i64) -> i64 {\n  %v = i64.add %a, 5\n  ret %v\n}"}"#,
            "\n"
        );
        let s1 = LineageSplitKind::MinedGeneration(GenerationId::new(1).unwrap());
        let (d1, recs) = ingest_lineage_dataset_text("g1.jsonl", s1, g1).unwrap();

        // Default policy flags with PASS_WITH_WARNINGS.
        let warn_report = audit_multigen_lineage(&MultigenLineageSpec {
            corpus_id: "imbalance-warn".into(),
            policy: LineageAuditPolicy::default_strict(),
            sources: vec![d1.clone()],
            records: recs.clone(),
        })
        .unwrap();
        assert!(warn_report.passed);
        assert!(!warn_report.clean);
        assert_eq!(warn_report.verdict, AuditVerdict::PassWithWarnings);
        assert!(warn_report.family_imbalance_flagged);
        assert_eq!(warn_report.family_imbalance_flags.len(), 1);
        assert_eq!(
            warn_report.family_imbalance_flags[0].dominant_family,
            "fam_dom"
        );
        assert_eq!(
            warn_report.family_imbalance_flags[0].dominant_share_bps,
            6_000
        );
        assert_eq!(
            warn_report.family_imbalance_flags[0].basis,
            ImbalanceBasis::RawAndUnique
        );

        // Strict policy fails closed with E_LINEAGE_FAMILY_IMBALANCE.
        let mut strict_policy = LineageAuditPolicy::default_strict();
        strict_policy.fail_on_family_imbalance = true;
        let fail_report = audit_multigen_lineage(&MultigenLineageSpec {
            corpus_id: "imbalance-fail".into(),
            policy: strict_policy,
            sources: vec![d1],
            records: recs,
        })
        .unwrap();
        assert!(!fail_report.passed);
        assert_eq!(fail_report.verdict, AuditVerdict::FailClosed);
        assert!(fail_report
            .violation_codes
            .contains(&ViolationCode::FamilyImbalance));
    }

    #[test]
    fn catches_held_out_and_lockbox_leakage_fail_closed() {
        let g1 = r#"{"id":"g1-0","family":"p3_alpha","scope":"g1/0.nssa","teacher_calls":0,"initial_ssa":"fn g1_fn(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.mul %a, 13\n  %out = i64.sub %t0, %b\n  ret %out\n}"}"#;
        let eval_confirm = r#"{"id":"evc-0","family":"p3_alpha","scope":"evc/0.nssa","initial_ssa":"fn evc_renamed(%x: i64, %y: i64) -> i64 {\n  %k0 = i64.mul %x, 13\n  %res = i64.sub %k0, %y\n  ret %res\n}"}"#;
        let lockbox = r#"{"tasks":[{"id":"lb-0","family":"p3_alpha","scope":"lb/0.nssa","initial_ssa":"fn lb_fn(%a: i64) -> i64 {\n  %v = i64.not %a\n  ret %v\n}"}]}"#;

        let s1 = LineageSplitKind::MinedGeneration(GenerationId::new(1).unwrap());
        let (d1, mut recs) = ingest_lineage_dataset_text("g1.jsonl", s1, g1).unwrap();
        let (de, re) = ingest_lineage_dataset_text(
            "eval_confirm.jsonl",
            LineageSplitKind::EvalConfirm,
            eval_confirm,
        )
        .unwrap();
        let (dl, rl) =
            ingest_lineage_dataset_text("lockbox.json", LineageSplitKind::Lockbox, lockbox)
                .unwrap();
        recs.extend(re);
        recs.extend(rl);

        let report = audit_multigen_lineage(&MultigenLineageSpec {
            corpus_id: "heldout-leak".into(),
            policy: LineageAuditPolicy::default_strict(),
            sources: vec![d1, de, dl],
            records: recs,
        })
        .unwrap();

        assert!(!report.passed);
        assert_eq!(report.verdict, AuditVerdict::FailClosed);
        assert!(!report.zero_held_out_leakage);
        assert!(report
            .violation_codes
            .contains(&ViolationCode::HeldOutLeakage));
        // Caught BOTH the renamed alpha-SSA leak to EVAL_CONFIRM AND the LockboxFamily leak!
        assert!(report
            .held_out_leaks
            .iter()
            .any(|v| v.channel == LeakageChannel::AlphaSsaSha256));
        assert!(report
            .held_out_leaks
            .iter()
            .any(|v| v.channel == LeakageChannel::LockboxFamily));
    }

    #[test]
    fn control_arm_id_parsing_accepts_valid_labels_and_rejects_malformed() {
        let valid_cases = [
            ("frozen_G0", ControlArmKind::Frozen, "frozen_G0"),
            ("frozen_g0_fork", ControlArmKind::Frozen, "frozen_g0_fork"),
            ("frozen-g0", ControlArmKind::Frozen, "frozen-g0"),
            ("placebo", ControlArmKind::Placebo, "placebo"),
            (
                "placebo_shuffled",
                ControlArmKind::Placebo,
                "placebo_shuffled",
            ),
            (
                "placebo_wrong_route",
                ControlArmKind::Placebo,
                "placebo_wrong_route",
            ),
            (
                "control_matched_budget",
                ControlArmKind::Control,
                "control_matched_budget",
            ),
            (
                "ablation_no_router",
                ControlArmKind::Ablation,
                "ablation_no_router",
            ),
            ("baseline", ControlArmKind::Baseline, "baseline"),
            ("baseline_g0", ControlArmKind::Baseline, "baseline_g0"),
            (
                "theta_delta_refined",
                ControlArmKind::ThetaDelta,
                "theta_delta_refined",
            ),
            (
                "theta_delta_latent_midpoint",
                ControlArmKind::ThetaDelta,
                "theta_delta_latent_midpoint",
            ),
            (
                "placebo_shuffled_latent",
                ControlArmKind::Placebo,
                "placebo_shuffled_latent",
            ),
            (
                "linear_delta_child",
                ControlArmKind::LinearDelta,
                "linear_delta_child",
            ),
            (
                "linear_midpoint",
                ControlArmKind::LinearDelta,
                "linear_midpoint",
            ),
        ];
        for (raw, expected_kind, expected_label) in valid_cases {
            let parsed = ControlArmId::parse(raw)
                .unwrap_or_else(|e| panic!("expected {raw:?} to parse: {e}"));
            assert_eq!(parsed.kind(), expected_kind);
            assert_eq!(parsed.label(), expected_label);
            let split = LineageSplitKind::parse_training_arm(raw).unwrap();
            assert_eq!(split, LineageSplitKind::ControlArm(parsed.clone()));
            assert!(split.is_control_arm());
            assert!(!split.is_held_out());
            assert!(!split.is_mined_generation());
            assert_eq!(LineageSplitKind::parse(raw).unwrap(), split);
        }

        let invalid_control_cases = [
            "",
            "   ",
            "G0",
            "G1",
            "G65",
            "frozen",
            "frozen_",
            "frozen-",
            "control",
            "control_",
            "ablation",
            "placebo__dup",
            "placebo_-bad",
            "_frozen_G0",
            "frozen_G0_",
            "frozen_G0/bad",
            "frozen G0",
            "dev_guard",
            "eval_confirm",
            "lockbox",
            "random_arm",
            "theta_delta",
            "theta_delta_",
            "linear_delta",
            "linear_delta_",
        ];
        for raw in invalid_control_cases {
            assert!(
                ControlArmId::parse(raw).is_err(),
                "expected ControlArmId::parse({raw:?}) to fail"
            );
        }

        // Held-out splits and malformed labels must be rejected by parse_training_arm.
        for raw in ["G0", "G65", "dev_guard", "eval_confirm", "lockbox", "bad"] {
            assert!(
                LineageSplitKind::parse_training_arm(raw).is_err(),
                "expected parse_training_arm({raw:?}) to fail"
            );
        }

        let too_long = format!("control_{}", "a".repeat(MAX_CONTROL_ARM_LABEL_BYTES));
        assert!(ControlArmId::parse(&too_long).is_err());
    }

    #[test]
    fn control_arm_overlapping_mined_generation_passes_while_cross_gen_overlap_fails() {
        let g1_jsonl = concat!(
            r#"{"id":"g1-0","family":"fam_a","scope":"dev/g1_0.nssa","teacher_calls":0,"prompt":"Repair g1_0","initial_ssa":"fn g1_0(%a: i64) -> i64 {\n  %v = i64.add %a, 1\n  ret %v\n}"}"#,
            "\n",
            r#"{"id":"g1-1","family":"fam_b","scope":"dev/g1_1.nssa","teacher_calls":0,"prompt":"Repair g1_1","initial_ssa":"fn g1_1(%a: i64) -> i64 {\n  %v = i64.add %a, 2\n  ret %v\n}"}"#,
            "\n"
        );
        let g2_jsonl = concat!(
            r#"{"id":"g2-0","family":"fam_a","scope":"dev/g2_0.nssa","teacher_calls":0,"prompt":"Repair g2_0","initial_ssa":"fn g2_0(%a: i64) -> i64 {\n  %v = i64.xor %a, 3\n  ret %v\n}"}"#,
            "\n",
            r#"{"id":"g2-1","family":"fam_b","scope":"dev/g2_1.nssa","teacher_calls":0,"prompt":"Repair g2_1","initial_ssa":"fn g2_1(%a: i64) -> i64 {\n  %v = i64.xor %a, 4\n  ret %v\n}"}"#,
            "\n"
        );
        // frozen_G0 and placebo_shuffled run matched-budget search on the exact same DEV tasks as G2!
        let frozen_g0_jsonl = r#"{"id":"g2-0","family":"fam_a","scope":"dev/g2_0.nssa","teacher_calls":0,"prompt":"Repair g2_0","initial_ssa":"fn fg0_0(%x: i64) -> i64 {\n  %r = i64.xor %x, 3\n  ret %r\n}"}"#;
        let placebo_jsonl = r#"{"id":"g2-0","family":"fam_a","scope":"dev/g2_0.nssa","teacher_calls":0,"prompt":"Repair g2_0","initial_ssa":"fn pl_0(%z: i64) -> i64 {\n  %k = i64.xor %z, 3\n  ret %k\n}"}"#;
        let eval_confirm = r#"{"id":"evc-0","family":"fam_a","scope":"eval/0.nssa","initial_ssa":"fn evc_0(%a: i64) -> i64 {\n  %v = i64.mul %a, 11\n  ret %v\n}"}"#;

        let s_g1 = LineageSplitKind::MinedGeneration(GenerationId::new(1).unwrap());
        let s_g2 = LineageSplitKind::MinedGeneration(GenerationId::new(2).unwrap());
        let s_fg0 = LineageSplitKind::ControlArm(ControlArmId::parse("frozen_G0").unwrap());
        let s_pl = LineageSplitKind::ControlArm(ControlArmId::parse("placebo_shuffled").unwrap());

        let (d1, mut recs) =
            ingest_lineage_dataset_text("g1.jsonl", s_g1.clone(), g1_jsonl).unwrap();
        let (d2, r2) = ingest_lineage_dataset_text("g2.jsonl", s_g2.clone(), g2_jsonl).unwrap();
        let (df, rf) =
            ingest_lineage_dataset_text("frozen_g0.jsonl", s_fg0.clone(), frozen_g0_jsonl).unwrap();
        let (dp, rp) =
            ingest_lineage_dataset_text("placebo.jsonl", s_pl.clone(), placebo_jsonl).unwrap();
        let (de, re) = ingest_lineage_dataset_text(
            "eval_confirm.jsonl",
            LineageSplitKind::EvalConfirm,
            eval_confirm,
        )
        .unwrap();
        recs.extend(r2);
        recs.extend(rf);
        recs.extend(rp);
        recs.extend(re);

        let mut policy = LineageAuditPolicy::default_strict();
        policy.require_explicit_teacher_calls = true;

        let spec = MultigenLineageSpec {
            corpus_id: "control-arm-clean".into(),
            policy,
            sources: vec![d1, d2, df, dp, de],
            records: recs,
        };
        let report = audit_multigen_lineage(&spec).unwrap();
        assert!(report.passed);
        assert!(report.clean);
        assert_eq!(report.verdict, AuditVerdict::Pass);
        assert!(report.zero_cross_generation_overlap);
        assert!(report.zero_held_out_leakage);
        assert!(report.zero_teacher_contamination);
        assert_eq!(report.mined_generation_count, 2);
        assert_eq!(report.control_arm_count, 2);
        assert_eq!(report.control_arm_summaries.len(), 2);

        let fg0_summary = report
            .control_arm_summaries
            .iter()
            .find(|c| c.control_arm.label() == "frozen_G0")
            .unwrap();
        assert_eq!(fg0_summary.control_arm.kind(), ControlArmKind::Frozen);
        assert!(
            fg0_summary
                .shared_dev_overlap_with_generations
                .get("G2")
                .copied()
                .unwrap_or(0)
                > 0
        );

        // Spec with control arms must roundtrip deterministically through inputs.json.
        let serialized = multigen_lineage_input_json(&spec);
        let reparsed = parse_multigen_lineage_spec_json(&serialized).unwrap();
        assert_eq!(spec, reparsed);
        let report2 = audit_multigen_lineage(&reparsed).unwrap();
        assert_eq!(report.manifest_sha256, report2.manifest_sha256);

        // Now inject an overlap between G1 and G2 while frozen_G0 is still present:
        // G1 vs G2 MUST still fail closed with E_LINEAGE_CROSS_GEN_OVERLAP!
        let g2_overlap_jsonl = r#"{"id":"g2-dup-g1","family":"fam_b","scope":"dev/g2_dup.nssa","teacher_calls":0,"initial_ssa":"fn g2_copy(%z: i64) -> i64 {\n  %w = i64.add %z, 1\n  ret %w\n}"}"#;
        let (d2_dup, r2_dup) =
            ingest_lineage_dataset_text("g2_dup.jsonl", s_g2, g2_overlap_jsonl).unwrap();
        let mut bad_spec = spec;
        bad_spec.sources.push(d2_dup);
        bad_spec.records.extend(r2_dup);

        let bad_report = audit_multigen_lineage(&bad_spec).unwrap();
        assert!(!bad_report.passed);
        assert_eq!(bad_report.verdict, AuditVerdict::FailClosed);
        assert!(!bad_report.zero_cross_generation_overlap);
        assert!(bad_report
            .violation_codes
            .contains(&ViolationCode::CrossGenerationOverlap));
        assert_eq!(bad_report.cross_generation_overlaps.len(), 1);
    }

    #[test]
    fn control_arm_held_out_leakage_teacher_contamination_and_within_arm_dups_are_caught() {
        let g1 = r#"{"id":"g1-0","family":"fam_a","scope":"dev/g1_0.nssa","teacher_calls":0,"initial_ssa":"fn g1_0(%a: i64) -> i64 {\n  %v = i64.add %a, 5\n  ret %v\n}"}"#;
        // frozen_G0 has:
        // 1) alpha-SSA leak with eval_confirm
        // 2) LockboxFamily leak with lockbox
        // 3) teacher_calls=1 contamination
        // 4) missing teacher_calls under require_explicit_teacher_calls=true
        // 5) within-arm alpha-SSA duplicate
        let frozen_g0 = concat!(
            r#"{"id":"fg0-leak","family":"fam_lb","scope":"ctrl/0.nssa","teacher_calls":1,"initial_ssa":"fn fg0_a(%a: i64) -> i64 {\n  %v = i64.mul %a, 29\n  ret %v\n}"}"#,
            "\n",
            r#"{"id":"fg0-dup","family":"fam_a","scope":"ctrl/1.nssa","initial_ssa":"fn fg0_a_renamed(%x: i64) -> i64 {\n  %r = i64.mul %x, 29\n  ret %r\n}"}"#,
            "\n"
        );
        let eval_confirm = r#"{"id":"evc-0","family":"fam_a","scope":"eval/0.nssa","initial_ssa":"fn evc_a(%z: i64) -> i64 {\n  %k = i64.mul %z, 29\n  ret %k\n}"}"#;
        let lockbox = r#"{"tasks":[{"id":"lb-0","family":"fam_lb","scope":"lb/0.nssa","initial_ssa":"fn lb_0(%a: i64) -> i64 {\n  %v = i64.not %a\n  ret %v\n}"}]}"#;

        let s_g1 = LineageSplitKind::MinedGeneration(GenerationId::new(1).unwrap());
        let s_fg0 = LineageSplitKind::ControlArm(ControlArmId::parse("frozen_G0").unwrap());
        let (d1, mut recs) = ingest_lineage_dataset_text("g1.jsonl", s_g1, g1).unwrap();
        let (df, rf) = ingest_lineage_dataset_text("fg0.jsonl", s_fg0, frozen_g0).unwrap();
        let (de, re) = ingest_lineage_dataset_text(
            "eval_confirm.jsonl",
            LineageSplitKind::EvalConfirm,
            eval_confirm,
        )
        .unwrap();
        let (dl, rl) =
            ingest_lineage_dataset_text("lockbox.json", LineageSplitKind::Lockbox, lockbox)
                .unwrap();
        recs.extend(rf);
        recs.extend(re);
        recs.extend(rl);

        let mut policy = LineageAuditPolicy::default_strict();
        policy.require_explicit_teacher_calls = true;
        policy.fail_on_within_generation_duplicates = true;

        let report = audit_multigen_lineage(&MultigenLineageSpec {
            corpus_id: "control-arm-violations".into(),
            policy,
            sources: vec![d1, df, de, dl],
            records: recs,
        })
        .unwrap();

        assert!(!report.passed);
        assert_eq!(report.verdict, AuditVerdict::FailClosed);
        assert!(!report.zero_held_out_leakage);
        assert!(!report.zero_teacher_contamination);
        assert!(report
            .violation_codes
            .contains(&ViolationCode::HeldOutLeakage));
        assert!(report
            .violation_codes
            .contains(&ViolationCode::TeacherContamination));
        assert!(report
            .violation_codes
            .contains(&ViolationCode::AlphaSsaDuplicate));
        assert!(report
            .held_out_leaks
            .iter()
            .any(|v| v.channel == LeakageChannel::AlphaSsaSha256));
        assert!(report
            .held_out_leaks
            .iter()
            .any(|v| v.channel == LeakageChannel::LockboxFamily));
        assert_eq!(report.teacher_contaminations.len(), 2);
        assert_eq!(report.within_control_arm_ssa_duplicates.len(), 1);
        assert_eq!(
            report.within_control_arm_ssa_duplicates[0].duplicate_record_id,
            "fg0-dup"
        );
    }

    #[test]
    fn prior_exposed_cross_wave_audit_passes_disjoint_and_fails_closed_on_reuse() {
        // Prior wave legitimately reuses positional IDs (`dev_0000`, `eval_0000`), positional
        // `scope` paths, and same families, and may omit `teacher_calls` without false positives.
        let prior_jsonl = concat!(
            r#"{"id":"dev_0000","family":"noble_t1_tlv","scope":"bench/noble_t1_tlv/dev_0000.py","normalized_parent":"prior-fp-001","prompt":"Prior wave TLV prompt alpha=11"}"#,
            "\n",
            r#"{"id":"eval_0000","family":"noble_t2_gemv","scope":"bench/noble_t2_gemv/eval_0000.py","normalized_parent":"prior-fp-002","prompt":"Prior wave GEMV prompt beta=22"}"#,
            "\n"
        );
        let g1_clean = r#"{"id":"dev_0000","family":"noble_t1_tlv","scope":"bench/noble_t1_tlv/dev_0000.py","normalized_parent":"fresh-fp-101","teacher_calls":0,"prompt":"Fresh wave TLV prompt alpha=99"}"#;
        let eval_clean = r#"{"id":"eval_0000","family":"noble_t2_gemv","scope":"bench/noble_t2_gemv/eval_0000.py","normalized_parent":"fresh-fp-102","prompt":"Fresh wave GEMV prompt beta=88"}"#;

        let s_g1 = LineageSplitKind::MinedGeneration(GenerationId::new(1).unwrap());
        let (dp, rp) = ingest_lineage_dataset_text(
            "prior_v1.jsonl",
            LineageSplitKind::PriorExposed,
            prior_jsonl,
        )
        .unwrap();
        let (dg, rg) = ingest_lineage_dataset_text("g1.jsonl", s_g1.clone(), g1_clean).unwrap();
        let (de, re) =
            ingest_lineage_dataset_text("eval.jsonl", LineageSplitKind::EvalConfirm, eval_clean)
                .unwrap();

        let mut recs = Vec::new();
        recs.extend(rp);
        recs.extend(rg);
        recs.extend(re);

        let mut policy = LineageAuditPolicy::default_strict();
        policy.require_explicit_teacher_calls = true;

        let spec = MultigenLineageSpec {
            corpus_id: "cross-wave-clean".into(),
            policy,
            sources: vec![dp, dg, de],
            records: recs,
        };
        let report = audit_multigen_lineage(&spec).unwrap();
        assert!(report.passed);
        assert_eq!(report.verdict, AuditVerdict::Pass);
        assert!(report.zero_prior_exposed_leakage);
        assert_eq!(report.prior_exposed_record_count, 2);
        assert!(report.prior_exposed_leaks.is_empty());
        assert!(report.zero_teacher_contamination);

        // Spec round-trip with PriorExposed must be deterministic.
        let serialized = multigen_lineage_input_json(&spec);
        let reparsed = parse_multigen_lineage_spec_json(&serialized).unwrap();
        assert_eq!(spec, reparsed);
        assert_eq!(
            report.manifest_sha256,
            audit_multigen_lineage(&reparsed).unwrap().manifest_sha256
        );

        // Negative control: inject a fresh EVAL record colliding with prior_exposed via `normalized_parent`.
        let leaked_eval = r#"{"id":"eval_9999","family":"noble_t2_gemv","normalized_parent":"prior-fp-002","prompt":"Different text same normalized_parent"}"#;
        let (dl, rl) = ingest_lineage_dataset_text(
            "eval_leaked.jsonl",
            LineageSplitKind::EvalConfirm,
            leaked_eval,
        )
        .unwrap();
        let mut bad_spec = spec;
        bad_spec.sources.push(dl);
        bad_spec.records.extend(rl);

        let bad_report = audit_multigen_lineage(&bad_spec).unwrap();
        assert!(!bad_report.passed);
        assert_eq!(bad_report.verdict, AuditVerdict::FailClosed);
        assert!(!bad_report.zero_prior_exposed_leakage);
        assert!(bad_report
            .violation_codes
            .contains(&ViolationCode::PriorExposedLeak));
        assert_eq!(bad_report.prior_exposed_leaks.len(), 1);
        assert_eq!(
            bad_report.prior_exposed_leaks[0].channel,
            LeakageChannel::DeclaredFingerprint
        );
        assert!(bad_report.rows.iter().any(|r| r.prior_exposed_leaked));
    }

    #[test]
    fn long_campaign_over_128_prior_exposed_sources_succeeds_and_bound_still_enforced() {
        let mut sources = Vec::with_capacity(132);
        let mut records = Vec::with_capacity(132);
        for i in 0..130usize {
            let line = format!(
                r#"{{"id":"prior_{i:03}","family":"noble_t1_ct_fold","normalized_parent":"prior-fp-{i:03}","prompt":"Prior wave {i}"}}"#
            );
            let (d, r) = ingest_lineage_dataset_text(
                &format!("prior_{i:03}.jsonl"),
                LineageSplitKind::PriorExposed,
                &line,
            )
            .unwrap();
            sources.push(d);
            records.extend(r);
        }
        let s_g1 = LineageSplitKind::MinedGeneration(GenerationId::new(1).unwrap());
        let (dg, rg) = ingest_lineage_dataset_text(
            "g1.jsonl",
            s_g1,
            r#"{"id":"g1_0001","family":"noble_t1_ct_fold","teacher_calls":0,"normalized_parent":"g1-fp-001","prompt":"Fresh G1 task"}"#,
        )
        .unwrap();
        let (de, re) = ingest_lineage_dataset_text(
            "eval.jsonl",
            LineageSplitKind::EvalConfirm,
            r#"{"id":"eval_0001","family":"noble_t2_gemv","normalized_parent":"eval-fp-001","prompt":"Fresh EVAL task"}"#,
        )
        .unwrap();
        sources.push(dg);
        sources.push(de);
        records.extend(rg);
        records.extend(re);

        let spec = MultigenLineageSpec {
            corpus_id: "long-campaign-132-sources".into(),
            policy: LineageAuditPolicy::default_strict(),
            sources: sources.clone(),
            records,
        };
        let report = audit_multigen_lineage(&spec).unwrap();
        assert!(report.passed);
        assert_eq!(report.prior_exposed_record_count, 130);

        // Bound must still fail closed above MAX_MULTIGEN_SOURCES.
        let template = sources[0].clone();
        let overflow_sources = (0..=MAX_MULTIGEN_SOURCES)
            .map(|_| template.clone())
            .collect();
        let overflow_spec = MultigenLineageSpec {
            corpus_id: "overflow-sources".into(),
            policy: LineageAuditPolicy::default_strict(),
            sources: overflow_sources,
            records: Vec::new(),
        };
        let err = audit_multigen_lineage(&overflow_spec).unwrap_err();
        assert!(
            err.contains(&format!(
                "source count exceeds maximum bound ({MAX_MULTIGEN_SOURCES})"
            )),
            "unexpected error: {err}"
        );
    }
}
