//! Pure, deterministic Weight-Space Delta Lineage & Theta Latent Placebo
//! Screening Auditor (`parent`, `linear_delta_child`, `theta_delta_refined`,
//! `theta_delta_latent_midpoint`, `placebo_shuffled_latent`, plus optional
//! null-space retention-projected arms).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external crates, zero filesystem,
//! clock, network, or randomness effects. Zero non-test `unwrap()`/`expect()`/`panic!()`,
//! zero safety-lint suppressions, exhaustive typed enums, and bounded sizes.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;

use crate::json::quoted;
use crate::noble_ssa_nwsp::{parse_flex_json_bounded, FlexJson};
use crate::sha256::sha256_hex;

pub const THETA_DELTA_INPUT_SCHEMA: &str = "rsi-lab.theta-delta-dev-experiment.v1";
pub const THETA_DELTA_REPORT_SCHEMA: &str = "data-lab.theta-delta-lineage-report.v1";
pub const THETA_DELTA_MANIFEST_SCHEMA: &str = "data-lab.theta-delta-lineage-manifest.v1";

pub const MAX_THETA_DELTA_BYTES: usize = 2 * 1024 * 1024;
pub const MAX_THETA_DELTA_NODES: usize = 131_072;
pub const MAX_THETA_DELTA_ARMS: usize = 64;
pub const MAX_THETA_DELTA_STRING_BYTES: usize = 256;

pub const E_THETA_DELTA_TEACHER_CONTAMINATION: &str = "E_THETA_DELTA_TEACHER_CONTAMINATION";
pub const E_THETA_DELTA_HELDOUT_OVERLAP: &str = "E_THETA_DELTA_HELDOUT_OVERLAP";
pub const E_THETA_DELTA_ALPHA_SPENT: &str = "E_THETA_DELTA_ALPHA_SPENT";
pub const E_THETA_DELTA_NON_DEV_SPLIT: &str = "E_THETA_DELTA_NON_DEV_SPLIT";
pub const E_THETA_DELTA_MISSING_REQUIRED_ARM: &str = "E_THETA_DELTA_MISSING_REQUIRED_ARM";
pub const E_THETA_DELTA_DUPLICATE_ARM_NAME: &str = "E_THETA_DELTA_DUPLICATE_ARM_NAME";
pub const E_THETA_DELTA_FIDELITY_FLOOR: &str = "E_THETA_DELTA_FIDELITY_FLOOR";
pub const E_THETA_DELTA_MIDPOINT_DRIFT: &str = "E_THETA_DELTA_MIDPOINT_DRIFT";
pub const E_THETA_DELTA_PLACEBO_NORM_MISMATCH: &str = "E_THETA_DELTA_PLACEBO_NORM_MISMATCH";
pub const E_THETA_DELTA_PLACEBO_COLLAPSE: &str = "E_THETA_DELTA_PLACEBO_COLLAPSE";
pub const E_THETA_DELTA_PLACEBO_NOT_BEATEN: &str = "E_THETA_DELTA_PLACEBO_NOT_BEATEN";
pub const E_THETA_DELTA_SOLO_LOSS: &str = "E_THETA_DELTA_SOLO_LOSS";

// ---------------------------------------------------------------------------
// Exhaustive Typed Domain Model
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ThetaDeltaArmKind {
    ParentBaseline,
    LinearDeltaTarget,
    LinearMidpointReference,
    ThetaDeltaRefined,
    ThetaDeltaRefinedProjected,
    ThetaDeltaLatentMidpoint,
    ThetaDeltaLatentMidpointProjected,
    PlaceboShuffledLatent,
    PlaceboShuffledLatentProjected,
}

impl ThetaDeltaArmKind {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim() {
            "parent_baseline" => Ok(Self::ParentBaseline),
            "linear_delta_target" => Ok(Self::LinearDeltaTarget),
            "linear_midpoint_reference" => Ok(Self::LinearMidpointReference),
            "theta_delta_refined" => Ok(Self::ThetaDeltaRefined),
            "theta_delta_refined_projected" => Ok(Self::ThetaDeltaRefinedProjected),
            "theta_delta_latent_midpoint" => Ok(Self::ThetaDeltaLatentMidpoint),
            "theta_delta_latent_midpoint_projected" => Ok(Self::ThetaDeltaLatentMidpointProjected),
            "placebo_shuffled_latent" => Ok(Self::PlaceboShuffledLatent),
            "placebo_shuffled_latent_projected" => Ok(Self::PlaceboShuffledLatentProjected),
            other => Err(format!(
                "unknown theta delta arm_kind {other:?}; expected one of parent_baseline, linear_delta_target, linear_midpoint_reference, theta_delta_refined, theta_delta_refined_projected, theta_delta_latent_midpoint, theta_delta_latent_midpoint_projected, placebo_shuffled_latent, placebo_shuffled_latent_projected"
            )),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ParentBaseline => "parent_baseline",
            Self::LinearDeltaTarget => "linear_delta_target",
            Self::LinearMidpointReference => "linear_midpoint_reference",
            Self::ThetaDeltaRefined => "theta_delta_refined",
            Self::ThetaDeltaRefinedProjected => "theta_delta_refined_projected",
            Self::ThetaDeltaLatentMidpoint => "theta_delta_latent_midpoint",
            Self::ThetaDeltaLatentMidpointProjected => "theta_delta_latent_midpoint_projected",
            Self::PlaceboShuffledLatent => "placebo_shuffled_latent",
            Self::PlaceboShuffledLatentProjected => "placebo_shuffled_latent_projected",
        }
    }

    #[must_use]
    pub const fn required_arms() -> [Self; 5] {
        [
            Self::ParentBaseline,
            Self::LinearDeltaTarget,
            Self::ThetaDeltaRefined,
            Self::ThetaDeltaLatentMidpoint,
            Self::PlaceboShuffledLatent,
        ]
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ThetaDeltaSplit {
    TrainOnly,
    DevOnly,
    NonDevDisallowed(String),
}

impl ThetaDeltaSplit {
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        let trimmed = raw.trim();
        match trimmed.to_ascii_uppercase().as_str() {
            "TRAIN_ONLY" | "TRAIN" => Self::TrainOnly,
            "DEV_ONLY" | "DEV" => Self::DevOnly,
            _ => Self::NonDevDisallowed(trimmed.to_string()),
        }
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::TrainOnly => "TRAIN_ONLY",
            Self::DevOnly => "DEV_ONLY",
            Self::NonDevDisallowed(other) => other.as_str(),
        }
    }

    #[must_use]
    pub const fn is_dev_allowed(&self) -> bool {
        match self {
            Self::TrainOnly | Self::DevOnly => true,
            Self::NonDevDisallowed(_) => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ThetaDeltaViolationCode {
    TeacherContamination,
    HeldOutOverlap,
    AlphaSpentNonZero,
    NonDevSplit,
    MissingRequiredArm,
    DuplicateArmName,
    FidelityFloorFailed,
    MidpointCoherenceFailed,
    PlaceboNormMismatch,
    PlaceboLatentCollapse,
    PlaceboNotBeaten,
    PairedSoloEpisodeLoss,
}

impl ThetaDeltaViolationCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TeacherContamination => E_THETA_DELTA_TEACHER_CONTAMINATION,
            Self::HeldOutOverlap => E_THETA_DELTA_HELDOUT_OVERLAP,
            Self::AlphaSpentNonZero => E_THETA_DELTA_ALPHA_SPENT,
            Self::NonDevSplit => E_THETA_DELTA_NON_DEV_SPLIT,
            Self::MissingRequiredArm => E_THETA_DELTA_MISSING_REQUIRED_ARM,
            Self::DuplicateArmName => E_THETA_DELTA_DUPLICATE_ARM_NAME,
            Self::FidelityFloorFailed => E_THETA_DELTA_FIDELITY_FLOOR,
            Self::MidpointCoherenceFailed => E_THETA_DELTA_MIDPOINT_DRIFT,
            Self::PlaceboNormMismatch => E_THETA_DELTA_PLACEBO_NORM_MISMATCH,
            Self::PlaceboLatentCollapse => E_THETA_DELTA_PLACEBO_COLLAPSE,
            Self::PlaceboNotBeaten => E_THETA_DELTA_PLACEBO_NOT_BEATEN,
            Self::PairedSoloEpisodeLoss => E_THETA_DELTA_SOLO_LOSS,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThetaDeltaVerdict {
    Pass,
    FailClosed,
}

impl ThetaDeltaVerdict {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::FailClosed => "FAIL_CLOSED",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThetaDeltaAuditPolicy {
    pub min_refined_total_weight_cos: f64,
    pub min_refined_delta_cos: f64,
    pub min_refined_probe_func_cos: f64,
    pub min_midpoint_total_weight_cos: f64,
    pub min_midpoint_delta_cos: f64,
    pub max_placebo_norm_rel_err: f64,
    pub max_placebo_latent_cos: f64,
    pub min_placebo_delta_cos_margin: f64,
    pub max_paired_solo_episode_loss: usize,
    pub require_zero_solo_loss_on_unprojected: bool,
}

impl ThetaDeltaAuditPolicy {
    #[must_use]
    pub const fn default_strict() -> Self {
        Self {
            min_refined_total_weight_cos: 0.995,
            min_refined_delta_cos: 0.90,
            min_refined_probe_func_cos: 0.995,
            min_midpoint_total_weight_cos: 0.995,
            min_midpoint_delta_cos: 0.70,
            max_placebo_norm_rel_err: 1e-4,
            max_placebo_latent_cos: 0.15,
            min_placebo_delta_cos_margin: 0.50,
            max_paired_solo_episode_loss: 0,
            require_zero_solo_loss_on_unprojected: false,
        }
    }

    pub fn validate(self) -> Result<Self, String> {
        let bounded_cos = [
            (
                "min_refined_total_weight_cos",
                self.min_refined_total_weight_cos,
            ),
            ("min_refined_delta_cos", self.min_refined_delta_cos),
            (
                "min_refined_probe_func_cos",
                self.min_refined_probe_func_cos,
            ),
            (
                "min_midpoint_total_weight_cos",
                self.min_midpoint_total_weight_cos,
            ),
            ("min_midpoint_delta_cos", self.min_midpoint_delta_cos),
            ("max_placebo_latent_cos", self.max_placebo_latent_cos),
            (
                "min_placebo_delta_cos_margin",
                self.min_placebo_delta_cos_margin,
            ),
        ];
        for (name, v) in bounded_cos {
            if !v.is_finite() || !(-1.0..=1.0).contains(&v) {
                return Err(format!(
                    "policy.{name} must be finite in [-1.0, 1.0], got {v}"
                ));
            }
        }
        if !self.max_placebo_norm_rel_err.is_finite() || self.max_placebo_norm_rel_err < 0.0 {
            return Err(format!(
                "policy.max_placebo_norm_rel_err must be finite >= 0.0, got {}",
                self.max_placebo_norm_rel_err
            ));
        }
        Ok(self)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ThetaDeltaCustody {
    pub network_isolated: bool,
    pub memory_max_gb: u64,
    pub peak_vram_mb: f64,
    pub teacher_calls: i64,
    pub alpha_spent: f64,
    pub val_overlap_count: u64,
    pub eval_overlap_count: u64,
    pub lockbox_overlap_count: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ThetaDeltaLatentGeometry {
    pub window_count: usize,
    pub latent_dim_total: usize,
    pub norm_z_a: f64,
    pub norm_z_b: f64,
    pub norm_z_mid: f64,
    pub norm_z_placebo: f64,
    pub placebo_norm_rel_err: f64,
    pub cos_z_a_vs_z_b: f64,
    pub cos_z_a_vs_z_mid: f64,
    pub cos_z_b_vs_z_mid: f64,
    pub cos_z_a_vs_z_placebo: f64,
    pub cos_z_b_vs_z_placebo: f64,
    pub cos_z_mid_vs_z_placebo: f64,
    pub real_delta_weight_cos_a_vs_b: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ThetaDeltaRetentionMetrics {
    pub solo_decisions_preserved: usize,
    pub solo_decisions_total: usize,
    pub solo_episodes_preserved: usize,
    pub solo_episodes_total: usize,
    pub paired_solo_episode_loss: usize,
    pub multi_anchor_decisions_preserved: usize,
    pub multi_anchor_decisions_total: usize,
    pub total_anchors_preserved: usize,
    pub total_anchors: usize,
    pub max_anchor_rel_output_drift: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ThetaDeltaEditMetrics {
    pub edit_count: usize,
    pub positive_pairs: usize,
    pub preferred_argmax: usize,
    pub mean_normalized_margin_gain: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ThetaDeltaArmRecord {
    pub arm_name: String,
    pub arm_kind: ThetaDeltaArmKind,
    pub reference_target: String,
    pub weight_sha256: String,
    pub delta_rel_norm_to_parent: f64,
    pub total_weight_cos_vs_ref: f64,
    pub total_rel_l2_vs_ref: f64,
    pub delta_only_cos_vs_ref: f64,
    pub delta_only_rel_l2_vs_ref: f64,
    pub probe_func_cos_vs_ref: f64,
    pub top1_flip_rate_vs_ref_target: f64,
    pub retention: ThetaDeltaRetentionMetrics,
    pub edit_a: ThetaDeltaEditMetrics,
    pub edit_b: ThetaDeltaEditMetrics,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ThetaDeltaLineageSpec {
    pub backbone: String,
    pub device_name: String,
    pub split: ThetaDeltaSplit,
    pub pool_sha256: String,
    pub parent_head_sha256: String,
    pub custody: ThetaDeltaCustody,
    pub latent_geometry: ThetaDeltaLatentGeometry,
    pub arms: Vec<ThetaDeltaArmRecord>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThetaDeltaViolation {
    pub code: ThetaDeltaViolationCode,
    pub arm_name: String,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ThetaDeltaLineageReport {
    pub backbone: String,
    pub device_name: String,
    pub split: ThetaDeltaSplit,
    pub pool_sha256: String,
    pub parent_head_sha256: String,
    pub policy: ThetaDeltaAuditPolicy,
    pub verdict: ThetaDeltaVerdict,
    pub passed: bool,
    pub violation_codes: Vec<ThetaDeltaViolationCode>,
    pub violations: Vec<ThetaDeltaViolation>,
    pub arm_count: usize,
    pub refined_arm_name: Option<String>,
    pub refined_delta_only_cos: Option<f64>,
    pub midpoint_delta_only_cos: Option<f64>,
    pub placebo_delta_only_cos: Option<f64>,
    pub placebo_delta_cos_margin: Option<f64>,
    pub placebo_latent_cos: f64,
    pub placebo_norm_rel_err: f64,
    pub retention_checked_arm: Option<String>,
    pub retention_paired_solo_episode_loss: Option<usize>,
    pub arms: Vec<ThetaDeltaArmRecord>,
    pub arms_fingerprint_sha256: String,
    pub manifest_sha256: String,
}

// ---------------------------------------------------------------------------
// Bounded FlexJson Parsing
// ---------------------------------------------------------------------------

fn check_bounded_str(val: &str, what: &str) -> Result<String, String> {
    let t = val.trim();
    if t.is_empty() || t.len() > MAX_THETA_DELTA_STRING_BYTES {
        return Err(format!(
            "{what} must be 1..={MAX_THETA_DELTA_STRING_BYTES} bytes"
        ));
    }
    Ok(t.to_string())
}

fn req_obj<'a>(
    obj: &'a BTreeMap<String, FlexJson>,
    key: &str,
    what: &str,
) -> Result<&'a BTreeMap<String, FlexJson>, String> {
    obj.get(key)
        .and_then(FlexJson::as_obj)
        .ok_or_else(|| format!("{what}.{key} must be a JSON object"))
}

fn req_str(obj: &BTreeMap<String, FlexJson>, key: &str, what: &str) -> Result<String, String> {
    let raw = obj
        .get(key)
        .and_then(FlexJson::as_str)
        .ok_or_else(|| format!("{what}.{key} must be a string"))?;
    check_bounded_str(raw, &format!("{what}.{key}"))
}

fn req_bool(obj: &BTreeMap<String, FlexJson>, key: &str, what: &str) -> Result<bool, String> {
    obj.get(key)
        .and_then(FlexJson::as_bool)
        .ok_or_else(|| format!("{what}.{key} must be a boolean"))
}

fn req_i64(obj: &BTreeMap<String, FlexJson>, key: &str, what: &str) -> Result<i64, String> {
    obj.get(key)
        .and_then(FlexJson::as_i64)
        .ok_or_else(|| format!("{what}.{key} must be an integer"))
}

fn req_u64(obj: &BTreeMap<String, FlexJson>, key: &str, what: &str) -> Result<u64, String> {
    let n = req_i64(obj, key, what)?;
    u64::try_from(n).map_err(|_| format!("{what}.{key} must be non-negative, got {n}"))
}

fn req_usize(obj: &BTreeMap<String, FlexJson>, key: &str, what: &str) -> Result<usize, String> {
    let n = req_i64(obj, key, what)?;
    usize::try_from(n).map_err(|_| format!("{what}.{key} must be non-negative usize, got {n}"))
}

fn req_f64(obj: &BTreeMap<String, FlexJson>, key: &str, what: &str) -> Result<f64, String> {
    let val = obj
        .get(key)
        .ok_or_else(|| format!("{what}.{key} missing required number"))?;
    let parsed = match val {
        FlexJson::Int(n) => *n as f64,
        FlexJson::FloatToken(tok) => tok
            .parse::<f64>()
            .map_err(|_| format!("{what}.{key} invalid float token {tok:?}"))?,
        FlexJson::Null
        | FlexJson::Bool(_)
        | FlexJson::String(_)
        | FlexJson::Array(_)
        | FlexJson::Object(_) => {
            return Err(format!("{what}.{key} must be a JSON number"));
        }
    };
    if !parsed.is_finite() {
        return Err(format!("{what}.{key} must be finite, got {parsed}"));
    }
    Ok(parsed)
}

pub fn parse_theta_delta_spec_json(input: &str) -> Result<ThetaDeltaLineageSpec, String> {
    let root_val = parse_flex_json_bounded(input, MAX_THETA_DELTA_BYTES, MAX_THETA_DELTA_NODES)?;
    let root = root_val
        .as_obj()
        .ok_or_else(|| "theta delta spec root must be a JSON object".to_string())?;

    let schema = req_str(root, "schema", "spec")?;
    if schema != THETA_DELTA_INPUT_SCHEMA {
        return Err(format!(
            "unexpected schema {schema:?}; expected {THETA_DELTA_INPUT_SCHEMA:?}"
        ));
    }

    let backbone = req_str(root, "backbone", "spec")?;
    let device_name = req_str(root, "device_name", "spec")?;

    let custody_obj = req_obj(root, "custody", "spec")?;
    let custody = ThetaDeltaCustody {
        network_isolated: req_bool(custody_obj, "network_isolated", "custody")?,
        memory_max_gb: req_u64(custody_obj, "memory_max_gb", "custody")?,
        peak_vram_mb: req_f64(custody_obj, "peak_vram_mb", "custody")?,
        teacher_calls: req_i64(custody_obj, "teacher_calls", "custody")?,
        alpha_spent: req_f64(custody_obj, "alpha_spent", "custody")?,
        val_overlap_count: req_u64(custody_obj, "val_overlap_count", "custody")?,
        eval_overlap_count: req_u64(custody_obj, "eval_overlap_count", "custody")?,
        lockbox_overlap_count: req_u64(custody_obj, "lockbox_overlap_count", "custody")?,
    };

    let prov_obj = req_obj(root, "dataset_provenance", "spec")?;
    let split = ThetaDeltaSplit::parse(&req_str(prov_obj, "split", "dataset_provenance")?);
    let pool_sha256 = req_str(prov_obj, "pool_sha256", "dataset_provenance")?;
    let parent_head_sha256 = req_str(prov_obj, "parent_head_sha256", "dataset_provenance")?;

    let lat_obj = req_obj(root, "latent_geometry", "spec")?;
    let latent_geometry = ThetaDeltaLatentGeometry {
        window_count: req_usize(lat_obj, "window_count", "latent_geometry")?,
        latent_dim_total: req_usize(lat_obj, "latent_dim_total", "latent_geometry")?,
        norm_z_a: req_f64(lat_obj, "norm_z_a", "latent_geometry")?,
        norm_z_b: req_f64(lat_obj, "norm_z_b", "latent_geometry")?,
        norm_z_mid: req_f64(lat_obj, "norm_z_mid", "latent_geometry")?,
        norm_z_placebo: req_f64(lat_obj, "norm_z_placebo", "latent_geometry")?,
        placebo_norm_rel_err: req_f64(lat_obj, "placebo_norm_rel_err", "latent_geometry")?,
        cos_z_a_vs_z_b: req_f64(lat_obj, "cos_z_a_vs_z_b", "latent_geometry")?,
        cos_z_a_vs_z_mid: req_f64(lat_obj, "cos_z_a_vs_z_mid", "latent_geometry")?,
        cos_z_b_vs_z_mid: req_f64(lat_obj, "cos_z_b_vs_z_mid", "latent_geometry")?,
        cos_z_a_vs_z_placebo: req_f64(lat_obj, "cos_z_a_vs_z_placebo", "latent_geometry")?,
        cos_z_b_vs_z_placebo: req_f64(lat_obj, "cos_z_b_vs_z_placebo", "latent_geometry")?,
        cos_z_mid_vs_z_placebo: req_f64(lat_obj, "cos_z_mid_vs_z_placebo", "latent_geometry")?,
        real_delta_weight_cos_a_vs_b: req_f64(
            lat_obj,
            "real_delta_weight_cos_a_vs_b",
            "latent_geometry",
        )?,
    };

    let raw_arms = root
        .get("arms")
        .and_then(FlexJson::as_array)
        .ok_or_else(|| "spec.arms must be an array".to_string())?;
    if raw_arms.is_empty() || raw_arms.len() > MAX_THETA_DELTA_ARMS {
        return Err(format!(
            "spec.arms must contain 1..={MAX_THETA_DELTA_ARMS} entries, got {}",
            raw_arms.len()
        ));
    }

    let mut arms = Vec::with_capacity(raw_arms.len());
    for (idx, item) in raw_arms.iter().enumerate() {
        let what = format!("arms[{idx}]");
        let aobj = item
            .as_obj()
            .ok_or_else(|| format!("{what} must be a JSON object"))?;
        let arm_name = req_str(aobj, "arm_name", &what)?;
        let arm_kind = ThetaDeltaArmKind::parse(&req_str(aobj, "arm_kind", &what)?)?;
        let reference_target = req_str(aobj, "reference_target", &what)?;
        let weight_sha256 = req_str(aobj, "weight_sha256", &what)?;
        let delta_rel_norm_to_parent = req_f64(aobj, "delta_rel_norm_to_parent", &what)?;
        let total_weight_cos_vs_ref = req_f64(aobj, "total_weight_cos_vs_ref", &what)?;
        let total_rel_l2_vs_ref = req_f64(aobj, "total_rel_l2_vs_ref", &what)?;
        let delta_only_cos_vs_ref = req_f64(aobj, "delta_only_cos_vs_ref", &what)?;
        let delta_only_rel_l2_vs_ref = req_f64(aobj, "delta_only_rel_l2_vs_ref", &what)?;
        let probe_func_cos_vs_ref = req_f64(aobj, "probe_func_cos_vs_ref", &what)?;

        let probes_obj = req_obj(aobj, "probes_ranking", &what)?;
        let top1_flip_rate_vs_ref_target = req_f64(
            probes_obj,
            "top1_flip_rate_vs_ref_target",
            &format!("{what}.probes_ranking"),
        )?;

        let ret_obj = req_obj(aobj, "retention", &what)?;
        let ret_what = format!("{what}.retention");
        let retention = ThetaDeltaRetentionMetrics {
            solo_decisions_preserved: req_usize(ret_obj, "solo_decisions_preserved", &ret_what)?,
            solo_decisions_total: req_usize(ret_obj, "solo_decisions_total", &ret_what)?,
            solo_episodes_preserved: req_usize(ret_obj, "solo_episodes_preserved", &ret_what)?,
            solo_episodes_total: req_usize(ret_obj, "solo_episodes_total", &ret_what)?,
            paired_solo_episode_loss: req_usize(ret_obj, "paired_solo_episode_loss", &ret_what)?,
            multi_anchor_decisions_preserved: req_usize(
                ret_obj,
                "multi_anchor_decisions_preserved",
                &ret_what,
            )?,
            multi_anchor_decisions_total: req_usize(
                ret_obj,
                "multi_anchor_decisions_total",
                &ret_what,
            )?,
            total_anchors_preserved: req_usize(ret_obj, "total_anchors_preserved", &ret_what)?,
            total_anchors: req_usize(ret_obj, "total_anchors", &ret_what)?,
            max_anchor_rel_output_drift: req_f64(
                ret_obj,
                "max_anchor_rel_output_drift",
                &ret_what,
            )?,
        };

        let parse_edit = |key: &str| -> Result<ThetaDeltaEditMetrics, String> {
            let eobj = req_obj(aobj, key, &what)?;
            let ewhat = format!("{what}.{key}");
            Ok(ThetaDeltaEditMetrics {
                edit_count: req_usize(eobj, "edit_count", &ewhat)?,
                positive_pairs: req_usize(eobj, "positive_pairs", &ewhat)?,
                preferred_argmax: req_usize(eobj, "preferred_argmax", &ewhat)?,
                mean_normalized_margin_gain: req_f64(eobj, "mean_normalized_margin_gain", &ewhat)?,
            })
        };

        let edit_a = parse_edit("edit_a_astra0")?;
        let edit_b = parse_edit("edit_b_heuristic2")?;

        arms.push(ThetaDeltaArmRecord {
            arm_name,
            arm_kind,
            reference_target,
            weight_sha256,
            delta_rel_norm_to_parent,
            total_weight_cos_vs_ref,
            total_rel_l2_vs_ref,
            delta_only_cos_vs_ref,
            delta_only_rel_l2_vs_ref,
            probe_func_cos_vs_ref,
            top1_flip_rate_vs_ref_target,
            retention,
            edit_a,
            edit_b,
        });
    }

    Ok(ThetaDeltaLineageSpec {
        backbone,
        device_name,
        split,
        pool_sha256,
        parent_head_sha256,
        custody,
        latent_geometry,
        arms,
    })
}

// ---------------------------------------------------------------------------
// Pure Core Audit Engine
// ---------------------------------------------------------------------------

pub fn audit_theta_delta_lineage(
    spec: &ThetaDeltaLineageSpec,
    policy: ThetaDeltaAuditPolicy,
) -> Result<ThetaDeltaLineageReport, String> {
    let policy = policy.validate()?;
    if spec.arms.is_empty() || spec.arms.len() > MAX_THETA_DELTA_ARMS {
        return Err(format!(
            "spec.arms must contain 1..={MAX_THETA_DELTA_ARMS} entries"
        ));
    }

    let mut violations: Vec<ThetaDeltaViolation> = Vec::new();
    let mut violation_set: BTreeSet<ThetaDeltaViolationCode> = BTreeSet::new();
    let mut push_violation = |code: ThetaDeltaViolationCode, arm_name: &str, detail: String| {
        violation_set.insert(code);
        violations.push(ThetaDeltaViolation {
            code,
            arm_name: arm_name.to_string(),
            detail,
        });
    };

    // 1. Custody, split & contamination gates
    if spec.custody.teacher_calls != 0 {
        push_violation(
            ThetaDeltaViolationCode::TeacherContamination,
            "custody",
            format!(
                "teacher_calls={} (strictly 0 required)",
                spec.custody.teacher_calls
            ),
        );
    }
    if spec.custody.alpha_spent != 0.0 {
        push_violation(
            ThetaDeltaViolationCode::AlphaSpentNonZero,
            "custody",
            format!(
                "alpha_spent={} (strictly 0.0 required for DEV-only delta screening)",
                spec.custody.alpha_spent
            ),
        );
    }
    if spec.custody.val_overlap_count > 0
        || spec.custody.eval_overlap_count > 0
        || spec.custody.lockbox_overlap_count > 0
    {
        push_violation(
            ThetaDeltaViolationCode::HeldOutOverlap,
            "custody",
            format!(
                "non-zero held-out overlap: val={}, eval={}, lockbox={}",
                spec.custody.val_overlap_count,
                spec.custody.eval_overlap_count,
                spec.custody.lockbox_overlap_count
            ),
        );
    }
    if !spec.split.is_dev_allowed() {
        push_violation(
            ThetaDeltaViolationCode::NonDevSplit,
            "dataset_provenance",
            format!(
                "split {:?} disallowed for DEV-only delta-space prototype",
                spec.split.as_str()
            ),
        );
    }

    // 2. Duplicate arm names & required arm presence
    let mut seen_names: BTreeSet<&str> = BTreeSet::new();
    let mut seen_kinds: BTreeSet<ThetaDeltaArmKind> = BTreeSet::new();
    for arm in &spec.arms {
        if !seen_names.insert(arm.arm_name.as_str()) {
            push_violation(
                ThetaDeltaViolationCode::DuplicateArmName,
                &arm.arm_name,
                format!("duplicate arm_name {:?}", arm.arm_name),
            );
        }
        seen_kinds.insert(arm.arm_kind);
    }
    for req_kind in ThetaDeltaArmKind::required_arms() {
        if !seen_kinds.contains(&req_kind) {
            push_violation(
                ThetaDeltaViolationCode::MissingRequiredArm,
                req_kind.as_str(),
                format!("missing required arm_kind {:?}", req_kind.as_str()),
            );
        }
    }

    // 3. Locate primary arms (`theta_delta_refined`, `theta_delta_latent_midpoint`, `placebo_shuffled_latent`)
    let refined_arm = spec
        .arms
        .iter()
        .find(|a| a.arm_name == "theta_delta_refined")
        .or_else(|| {
            spec.arms
                .iter()
                .find(|a| a.arm_kind == ThetaDeltaArmKind::ThetaDeltaRefined)
        });
    let refined_proj_arm = spec
        .arms
        .iter()
        .find(|a| a.arm_kind == ThetaDeltaArmKind::ThetaDeltaRefinedProjected);
    let midpoint_arm = spec
        .arms
        .iter()
        .find(|a| a.arm_kind == ThetaDeltaArmKind::ThetaDeltaLatentMidpoint);
    let midpoint_proj_arm = spec
        .arms
        .iter()
        .find(|a| a.arm_kind == ThetaDeltaArmKind::ThetaDeltaLatentMidpointProjected);
    let placebo_arm = spec
        .arms
        .iter()
        .find(|a| a.arm_kind == ThetaDeltaArmKind::PlaceboShuffledLatent);

    // 4. Refined weight & functional fidelity gate
    if let Some(ref_arm) = refined_arm {
        if ref_arm.total_weight_cos_vs_ref < policy.min_refined_total_weight_cos
            || ref_arm.delta_only_cos_vs_ref < policy.min_refined_delta_cos
            || ref_arm.probe_func_cos_vs_ref < policy.min_refined_probe_func_cos
        {
            push_violation(
                ThetaDeltaViolationCode::FidelityFloorFailed,
                &ref_arm.arm_name,
                format!(
                    "refined fidelity below floor: total_w_cos={:.6} (min {:.6}), delta_cos={:.6} (min {:.6}), probe_func_cos={:.6} (min {:.6})",
                    ref_arm.total_weight_cos_vs_ref,
                    policy.min_refined_total_weight_cos,
                    ref_arm.delta_only_cos_vs_ref,
                    policy.min_refined_delta_cos,
                    ref_arm.probe_func_cos_vs_ref,
                    policy.min_refined_probe_func_cos,
                ),
            );
        }
    }

    // 5. Latent midpoint coherence gate
    if let Some(mid) = midpoint_arm {
        if mid.total_weight_cos_vs_ref < policy.min_midpoint_total_weight_cos
            || mid.delta_only_cos_vs_ref < policy.min_midpoint_delta_cos
        {
            push_violation(
                ThetaDeltaViolationCode::MidpointCoherenceFailed,
                &mid.arm_name,
                format!(
                    "latent midpoint below coherence floor: total_w_cos={:.6} (min {:.6}), delta_cos={:.6} (min {:.6})",
                    mid.total_weight_cos_vs_ref,
                    policy.min_midpoint_total_weight_cos,
                    mid.delta_only_cos_vs_ref,
                    policy.min_midpoint_delta_cos,
                ),
            );
        }
    }

    // 6. Placebo norm-match & latent separation gate
    if spec.latent_geometry.placebo_norm_rel_err > policy.max_placebo_norm_rel_err {
        push_violation(
            ThetaDeltaViolationCode::PlaceboNormMismatch,
            "placebo_shuffled_latent",
            format!(
                "placebo_norm_rel_err={:.6e} exceeds max {:.6e}",
                spec.latent_geometry.placebo_norm_rel_err, policy.max_placebo_norm_rel_err
            ),
        );
    }
    if spec.latent_geometry.cos_z_a_vs_z_placebo.abs() > policy.max_placebo_latent_cos {
        push_violation(
            ThetaDeltaViolationCode::PlaceboLatentCollapse,
            "placebo_shuffled_latent",
            format!(
                "|cos(z_a, z_placebo)|={:.6} exceeds max {:.6}",
                spec.latent_geometry.cos_z_a_vs_z_placebo.abs(),
                policy.max_placebo_latent_cos
            ),
        );
    }

    let mut placebo_delta_cos_margin: Option<f64> = None;
    if let (Some(ref_arm), Some(pl_arm)) = (refined_arm, placebo_arm) {
        let margin = ref_arm.delta_only_cos_vs_ref - pl_arm.delta_only_cos_vs_ref;
        placebo_delta_cos_margin = Some(margin);
        if margin < policy.min_placebo_delta_cos_margin {
            push_violation(
                ThetaDeltaViolationCode::PlaceboNotBeaten,
                &ref_arm.arm_name,
                format!(
                    "refined delta_cos ({:.6}) - placebo delta_cos ({:.6}) = {:.6} < min margin {:.6}",
                    ref_arm.delta_only_cos_vs_ref,
                    pl_arm.delta_only_cos_vs_ref,
                    margin,
                    policy.min_placebo_delta_cos_margin
                ),
            );
        }
        if ref_arm.edit_a.mean_normalized_margin_gain <= pl_arm.edit_a.mean_normalized_margin_gain {
            push_violation(
                ThetaDeltaViolationCode::PlaceboNotBeaten,
                &ref_arm.arm_name,
                format!(
                    "refined edit_a margin gain ({:.6}) did not beat placebo ({:.6})",
                    ref_arm.edit_a.mean_normalized_margin_gain,
                    pl_arm.edit_a.mean_normalized_margin_gain
                ),
            );
        }
    }

    // 7. Paired solo episode loss veto (0 solo loss target)
    let retention_target_arm = if policy.require_zero_solo_loss_on_unprojected {
        refined_arm
    } else {
        refined_proj_arm.or(refined_arm)
    };
    if let Some(arm) = retention_target_arm {
        if arm.retention.paired_solo_episode_loss > policy.max_paired_solo_episode_loss {
            push_violation(
                ThetaDeltaViolationCode::PairedSoloEpisodeLoss,
                &arm.arm_name,
                format!(
                    "paired_solo_episode_loss={} exceeds max {}",
                    arm.retention.paired_solo_episode_loss, policy.max_paired_solo_episode_loss
                ),
            );
        }
    }
    if let Some(mid_check) = if policy.require_zero_solo_loss_on_unprojected {
        midpoint_arm
    } else {
        midpoint_proj_arm.or(midpoint_arm)
    } {
        if mid_check.retention.paired_solo_episode_loss > policy.max_paired_solo_episode_loss {
            push_violation(
                ThetaDeltaViolationCode::PairedSoloEpisodeLoss,
                &mid_check.arm_name,
                format!(
                    "midpoint paired_solo_episode_loss={} exceeds max {}",
                    mid_check.retention.paired_solo_episode_loss,
                    policy.max_paired_solo_episode_loss
                ),
            );
        }
    }

    let violation_codes: Vec<ThetaDeltaViolationCode> = violation_set.into_iter().collect();
    let verdict = if violation_codes.is_empty() {
        ThetaDeltaVerdict::Pass
    } else {
        ThetaDeltaVerdict::FailClosed
    };
    let passed = matches!(verdict, ThetaDeltaVerdict::Pass);

    let mut fp_lines: Vec<String> = spec
        .arms
        .iter()
        .map(|a| {
            format!(
                "{}|{}|{}|{:.6}|{:.6}|{}",
                a.arm_name,
                a.arm_kind.as_str(),
                a.weight_sha256,
                a.total_weight_cos_vs_ref,
                a.delta_only_cos_vs_ref,
                a.retention.paired_solo_episode_loss
            )
        })
        .collect();
    fp_lines.sort();
    let arms_fingerprint_sha256 = sha256_hex(fp_lines.join("\n").as_bytes());

    let mut report = ThetaDeltaLineageReport {
        backbone: spec.backbone.clone(),
        device_name: spec.device_name.clone(),
        split: spec.split.clone(),
        pool_sha256: spec.pool_sha256.clone(),
        parent_head_sha256: spec.parent_head_sha256.clone(),
        policy,
        verdict,
        passed,
        violation_codes,
        violations,
        arm_count: spec.arms.len(),
        refined_arm_name: refined_arm.map(|a| a.arm_name.clone()),
        refined_delta_only_cos: refined_arm.map(|a| a.delta_only_cos_vs_ref),
        midpoint_delta_only_cos: midpoint_arm.map(|a| a.delta_only_cos_vs_ref),
        placebo_delta_only_cos: placebo_arm.map(|a| a.delta_only_cos_vs_ref),
        placebo_delta_cos_margin,
        placebo_latent_cos: spec.latent_geometry.cos_z_a_vs_z_placebo,
        placebo_norm_rel_err: spec.latent_geometry.placebo_norm_rel_err,
        retention_checked_arm: retention_target_arm.map(|a| a.arm_name.clone()),
        retention_paired_solo_episode_loss: retention_target_arm
            .map(|a| a.retention.paired_solo_episode_loss),
        arms: spec.arms.clone(),
        arms_fingerprint_sha256,
        manifest_sha256: String::new(),
    };

    let body = theta_delta_manifest_body_json(&report);
    report.manifest_sha256 = sha256_hex(body.as_bytes());
    Ok(report)
}

// ---------------------------------------------------------------------------
// Deterministic JSON & Markdown Serialization
// ---------------------------------------------------------------------------

fn fmt_opt_f64(val: Option<f64>) -> String {
    val.map_or_else(|| "null".to_string(), |v| format!("{v:.6}"))
}

fn fmt_opt_usize(val: Option<usize>) -> String {
    val.map_or_else(|| "null".to_string(), |v| v.to_string())
}

fn fmt_opt_str(val: Option<&str>) -> String {
    val.map_or_else(|| "null".to_string(), quoted)
}

fn format_policy_json(p: &ThetaDeltaAuditPolicy) -> String {
    format!(
        "{{\"min_refined_total_weight_cos\":{:.6},\"min_refined_delta_cos\":{:.6},\"min_refined_probe_func_cos\":{:.6},\"min_midpoint_total_weight_cos\":{:.6},\"min_midpoint_delta_cos\":{:.6},\"max_placebo_norm_rel_err\":{:.6e},\"max_placebo_latent_cos\":{:.6},\"min_placebo_delta_cos_margin\":{:.6},\"max_paired_solo_episode_loss\":{},\"require_zero_solo_loss_on_unprojected\":{}}}",
        p.min_refined_total_weight_cos,
        p.min_refined_delta_cos,
        p.min_refined_probe_func_cos,
        p.min_midpoint_total_weight_cos,
        p.min_midpoint_delta_cos,
        p.max_placebo_norm_rel_err,
        p.max_placebo_latent_cos,
        p.min_placebo_delta_cos_margin,
        p.max_paired_solo_episode_loss,
        p.require_zero_solo_loss_on_unprojected,
    )
}

fn format_arms_json(arms: &[ThetaDeltaArmRecord]) -> String {
    let items: Vec<String> = arms
        .iter()
        .map(|a| {
            format!(
                "{{\"arm_name\":{},\"arm_kind\":{},\"reference_target\":{},\"weight_sha256\":{},\"delta_rel_norm_to_parent\":{:.6},\"total_weight_cos_vs_ref\":{:.6},\"total_rel_l2_vs_ref\":{:.6},\"delta_only_cos_vs_ref\":{:.6},\"delta_only_rel_l2_vs_ref\":{:.6},\"probe_func_cos_vs_ref\":{:.6},\"probes_ranking\":{{\"top1_flip_rate_vs_ref_target\":{:.6}}},\"retention\":{{\"solo_decisions_preserved\":{},\"solo_decisions_total\":{},\"solo_episodes_preserved\":{},\"solo_episodes_total\":{},\"paired_solo_episode_loss\":{},\"multi_anchor_decisions_preserved\":{},\"multi_anchor_decisions_total\":{},\"total_anchors_preserved\":{},\"total_anchors\":{},\"max_anchor_rel_output_drift\":{:.6e}}},\"edit_a_astra0\":{{\"edit_count\":{},\"positive_pairs\":{},\"preferred_argmax\":{},\"mean_normalized_margin_gain\":{:.6}}},\"edit_b_heuristic2\":{{\"edit_count\":{},\"positive_pairs\":{},\"preferred_argmax\":{},\"mean_normalized_margin_gain\":{:.6}}}}}",
                quoted(&a.arm_name),
                quoted(a.arm_kind.as_str()),
                quoted(&a.reference_target),
                quoted(&a.weight_sha256),
                a.delta_rel_norm_to_parent,
                a.total_weight_cos_vs_ref,
                a.total_rel_l2_vs_ref,
                a.delta_only_cos_vs_ref,
                a.delta_only_rel_l2_vs_ref,
                a.probe_func_cos_vs_ref,
                a.top1_flip_rate_vs_ref_target,
                a.retention.solo_decisions_preserved,
                a.retention.solo_decisions_total,
                a.retention.solo_episodes_preserved,
                a.retention.solo_episodes_total,
                a.retention.paired_solo_episode_loss,
                a.retention.multi_anchor_decisions_preserved,
                a.retention.multi_anchor_decisions_total,
                a.retention.total_anchors_preserved,
                a.retention.total_anchors,
                a.retention.max_anchor_rel_output_drift,
                a.edit_a.edit_count,
                a.edit_a.positive_pairs,
                a.edit_a.preferred_argmax,
                a.edit_a.mean_normalized_margin_gain,
                a.edit_b.edit_count,
                a.edit_b.positive_pairs,
                a.edit_b.preferred_argmax,
                a.edit_b.mean_normalized_margin_gain,
            )
        })
        .collect();
    format!("[{}]", items.join(",\n"))
}

pub fn theta_delta_input_json(spec: &ThetaDeltaLineageSpec) -> String {
    format!(
        "{{\"schema\":{},\"backbone\":{},\"device_name\":{},\"custody\":{{\"network_isolated\":{},\"memory_max_gb\":{},\"peak_vram_mb\":{:.2},\"teacher_calls\":{},\"alpha_spent\":{:.6},\"val_overlap_count\":{},\"eval_overlap_count\":{},\"lockbox_overlap_count\":{}}},\"dataset_provenance\":{{\"split\":{},\"pool_sha256\":{},\"parent_head_sha256\":{}}},\"latent_geometry\":{{\"window_count\":{},\"latent_dim_total\":{},\"norm_z_a\":{:.6},\"norm_z_b\":{:.6},\"norm_z_mid\":{:.6},\"norm_z_placebo\":{:.6},\"placebo_norm_rel_err\":{:.6e},\"cos_z_a_vs_z_b\":{:.6},\"cos_z_a_vs_z_mid\":{:.6},\"cos_z_b_vs_z_mid\":{:.6},\"cos_z_a_vs_z_placebo\":{:.6},\"cos_z_b_vs_z_placebo\":{:.6},\"cos_z_mid_vs_z_placebo\":{:.6},\"real_delta_weight_cos_a_vs_b\":{:.6}}},\"arms\":{}}}\n",
        quoted(THETA_DELTA_INPUT_SCHEMA),
        quoted(&spec.backbone),
        quoted(&spec.device_name),
        spec.custody.network_isolated,
        spec.custody.memory_max_gb,
        spec.custody.peak_vram_mb,
        spec.custody.teacher_calls,
        spec.custody.alpha_spent,
        spec.custody.val_overlap_count,
        spec.custody.eval_overlap_count,
        spec.custody.lockbox_overlap_count,
        quoted(spec.split.as_str()),
        quoted(&spec.pool_sha256),
        quoted(&spec.parent_head_sha256),
        spec.latent_geometry.window_count,
        spec.latent_geometry.latent_dim_total,
        spec.latent_geometry.norm_z_a,
        spec.latent_geometry.norm_z_b,
        spec.latent_geometry.norm_z_mid,
        spec.latent_geometry.norm_z_placebo,
        spec.latent_geometry.placebo_norm_rel_err,
        spec.latent_geometry.cos_z_a_vs_z_b,
        spec.latent_geometry.cos_z_a_vs_z_mid,
        spec.latent_geometry.cos_z_b_vs_z_mid,
        spec.latent_geometry.cos_z_a_vs_z_placebo,
        spec.latent_geometry.cos_z_b_vs_z_placebo,
        spec.latent_geometry.cos_z_mid_vs_z_placebo,
        spec.latent_geometry.real_delta_weight_cos_a_vs_b,
        format_arms_json(&spec.arms),
    )
}

fn format_violations_json(items: &[ThetaDeltaViolation]) -> String {
    let rows: Vec<String> = items
        .iter()
        .map(|v| {
            format!(
                "{{\"code\":{},\"arm_name\":{},\"detail\":{}}}",
                quoted(v.code.as_str()),
                quoted(&v.arm_name),
                quoted(&v.detail)
            )
        })
        .collect();
    format!("[{}]", rows.join(",\n"))
}

fn format_violation_codes_json(codes: &[ThetaDeltaViolationCode]) -> String {
    let items: Vec<String> = codes.iter().map(|c| quoted(c.as_str())).collect();
    format!("[{}]", items.join(","))
}

fn theta_delta_manifest_body_json(report: &ThetaDeltaLineageReport) -> String {
    format!(
        "{{\"schema\":{},\"package_version\":{},\"backbone\":{},\"device_name\":{},\"split\":{},\"pool_sha256\":{},\"parent_head_sha256\":{},\"policy\":{},\"verdict\":{},\"passed\":{},\"violation_codes\":{},\"violation_count\":{},\"arm_count\":{},\"refined_arm_name\":{},\"refined_delta_only_cos\":{},\"midpoint_delta_only_cos\":{},\"placebo_delta_only_cos\":{},\"placebo_delta_cos_margin\":{},\"placebo_latent_cos\":{:.6},\"placebo_norm_rel_err\":{:.6e},\"retention_checked_arm\":{},\"retention_paired_solo_episode_loss\":{},\"arms_fingerprint_sha256\":{}}}",
        quoted(THETA_DELTA_MANIFEST_SCHEMA),
        quoted(env!("CARGO_PKG_VERSION")),
        quoted(&report.backbone),
        quoted(&report.device_name),
        quoted(report.split.as_str()),
        quoted(&report.pool_sha256),
        quoted(&report.parent_head_sha256),
        format_policy_json(&report.policy),
        quoted(report.verdict.as_str()),
        report.passed,
        format_violation_codes_json(&report.violation_codes),
        report.violations.len(),
        report.arm_count,
        fmt_opt_str(report.refined_arm_name.as_deref()),
        fmt_opt_f64(report.refined_delta_only_cos),
        fmt_opt_f64(report.midpoint_delta_only_cos),
        fmt_opt_f64(report.placebo_delta_only_cos),
        fmt_opt_f64(report.placebo_delta_cos_margin),
        report.placebo_latent_cos,
        report.placebo_norm_rel_err,
        fmt_opt_str(report.retention_checked_arm.as_deref()),
        fmt_opt_usize(report.retention_paired_solo_episode_loss),
        quoted(&report.arms_fingerprint_sha256),
    )
}

pub fn theta_delta_manifest_json(report: &ThetaDeltaLineageReport) -> String {
    let body = theta_delta_manifest_body_json(report);
    let prefix = body.strip_suffix('}').unwrap_or(&body);
    format!(
        "{prefix},\"manifest_sha256\":{}}}\n",
        quoted(&report.manifest_sha256)
    )
}

pub fn theta_delta_results_json(report: &ThetaDeltaLineageReport) -> String {
    format!(
        "{{\"schema\":{},\"package_version\":{},\"backbone\":{},\"device_name\":{},\"split\":{},\"pool_sha256\":{},\"parent_head_sha256\":{},\"policy\":{},\"verdict\":{},\"passed\":{},\"violation_codes\":{},\"violations\":{},\"arm_count\":{},\"refined_arm_name\":{},\"refined_delta_only_cos\":{},\"midpoint_delta_only_cos\":{},\"placebo_delta_only_cos\":{},\"placebo_delta_cos_margin\":{},\"placebo_latent_cos\":{:.6},\"placebo_norm_rel_err\":{:.6e},\"retention_checked_arm\":{},\"retention_paired_solo_episode_loss\":{},\"arms_fingerprint_sha256\":{},\"manifest_sha256\":{},\"arms\":{}}}\n",
        quoted(THETA_DELTA_REPORT_SCHEMA),
        quoted(env!("CARGO_PKG_VERSION")),
        quoted(&report.backbone),
        quoted(&report.device_name),
        quoted(report.split.as_str()),
        quoted(&report.pool_sha256),
        quoted(&report.parent_head_sha256),
        format_policy_json(&report.policy),
        quoted(report.verdict.as_str()),
        report.passed,
        format_violation_codes_json(&report.violation_codes),
        format_violations_json(&report.violations),
        report.arm_count,
        fmt_opt_str(report.refined_arm_name.as_deref()),
        fmt_opt_f64(report.refined_delta_only_cos),
        fmt_opt_f64(report.midpoint_delta_only_cos),
        fmt_opt_f64(report.placebo_delta_only_cos),
        fmt_opt_f64(report.placebo_delta_cos_margin),
        report.placebo_latent_cos,
        report.placebo_norm_rel_err,
        fmt_opt_str(report.retention_checked_arm.as_deref()),
        fmt_opt_usize(report.retention_paired_solo_episode_loss),
        quoted(&report.arms_fingerprint_sha256),
        quoted(&report.manifest_sha256),
        format_arms_json(&report.arms),
    )
}

pub fn theta_delta_summary_markdown(report: &ThetaDeltaLineageReport) -> String {
    let mut text = format!(
        "# Data Lab Weight-Space Delta Lineage & Theta Latent Placebo Screen\n\n- **Backbone:** `{}` (`{}`)\n- **Split:** `{}` (`pool_sha256 = {}`)\n- **Verdict:** `{}` (`passed = {}`)\n- **Refined Delta-Only Cosine:** `{}` vs **Placebo Delta-Only Cosine:** `{}` (margin `{}`)\n- **Latent Midpoint Delta-Only Cosine:** `{}`\n- **Placebo Latent Cosine:** `{:.6}` (norm rel err `{:.3e}`)\n- **Retention Gate Arm:** `{}` (`paired_solo_episode_loss = {}`)\n- **Arms Fingerprint SHA-256:** `{}`\n- **Sealed Manifest SHA-256:** `{}`\n\n## Arms\n\n| Arm | Kind | Total W Cos | Delta Cos | Probe Func Cos | Solo Anchors | Solo Ep Loss | Edit-A Pos / Gain | Edit-B Pos / Gain |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |\n",
        report.backbone,
        report.device_name,
        report.split.as_str(),
        report.pool_sha256,
        report.verdict.as_str(),
        report.passed,
        fmt_opt_f64(report.refined_delta_only_cos),
        fmt_opt_f64(report.placebo_delta_only_cos),
        fmt_opt_f64(report.placebo_delta_cos_margin),
        fmt_opt_f64(report.midpoint_delta_only_cos),
        report.placebo_latent_cos,
        report.placebo_norm_rel_err,
        report.retention_checked_arm.as_deref().unwrap_or("-"),
        fmt_opt_usize(report.retention_paired_solo_episode_loss),
        report.arms_fingerprint_sha256,
        report.manifest_sha256,
    );
    for a in &report.arms {
        let _ = writeln!(
            text,
            "| {} | {} | {:.6} | {:.6} | {:.6} | {}/{} | {} | {}/{} ({:+.5}) | {}/{} ({:+.5}) |",
            a.arm_name,
            a.arm_kind.as_str(),
            a.total_weight_cos_vs_ref,
            a.delta_only_cos_vs_ref,
            a.probe_func_cos_vs_ref,
            a.retention.solo_decisions_preserved,
            a.retention.solo_decisions_total,
            a.retention.paired_solo_episode_loss,
            a.edit_a.positive_pairs,
            a.edit_a.edit_count,
            a.edit_a.mean_normalized_margin_gain,
            a.edit_b.positive_pairs,
            a.edit_b.edit_count,
            a.edit_b.mean_normalized_margin_gain,
        );
    }
    if !report.violations.is_empty() {
        text.push_str("\n## Violations (FAIL-CLOSED)\n\n");
        for v in &report.violations {
            let _ = writeln!(
                text,
                "- `{}` (`{}`): {}",
                v.code.as_str(),
                v.arm_name,
                v.detail
            );
        }
    }
    text
}

// ---------------------------------------------------------------------------
// Deterministic Built-In Fixture
// ---------------------------------------------------------------------------

pub fn default_theta_delta_lineage_spec() -> ThetaDeltaLineageSpec {
    let mk_ret = |solo_ok: usize, solo_ep_ok: usize, multi_ok: usize, drift: f64| {
        ThetaDeltaRetentionMetrics {
            solo_decisions_preserved: solo_ok,
            solo_decisions_total: 54,
            solo_episodes_preserved: solo_ep_ok,
            solo_episodes_total: 9,
            paired_solo_episode_loss: 9usize.saturating_sub(solo_ep_ok),
            multi_anchor_decisions_preserved: multi_ok,
            multi_anchor_decisions_total: 85,
            total_anchors_preserved: solo_ok + multi_ok,
            total_anchors: 139,
            max_anchor_rel_output_drift: drift,
        }
    };
    ThetaDeltaLineageSpec {
        backbone: "weightspacelabs/theta-3B".to_string(),
        device_name: "NVIDIA GB10".to_string(),
        split: ThetaDeltaSplit::TrainOnly,
        pool_sha256: "9be3015091c2222f56572365fa9f398af87b3b5ebf08a5c62913832523cdfb12".to_string(),
        parent_head_sha256: "d9adc16fac776086b78f253da9aa39ad7a82096873c997d026e62c287cf83ad9"
            .to_string(),
        custody: ThetaDeltaCustody {
            network_isolated: true,
            memory_max_gb: 48,
            peak_vram_mb: 36568.4,
            teacher_calls: 0,
            alpha_spent: 0.0,
            val_overlap_count: 0,
            eval_overlap_count: 0,
            lockbox_overlap_count: 0,
        },
        latent_geometry: ThetaDeltaLatentGeometry {
            window_count: 20,
            latent_dim_total: 40_960,
            norm_z_a: 612.400_000,
            norm_z_b: 618.200_000,
            norm_z_mid: 530.100_000,
            norm_z_placebo: 612.400_000,
            placebo_norm_rel_err: 0.0,
            cos_z_a_vs_z_b: 0.482_000,
            cos_z_a_vs_z_mid: 0.861_000,
            cos_z_b_vs_z_mid: 0.864_000,
            cos_z_a_vs_z_placebo: 0.004_200,
            cos_z_b_vs_z_placebo: -0.003_100,
            cos_z_mid_vs_z_placebo: 0.001_100,
            real_delta_weight_cos_a_vs_b: 0.415_000,
        },
        arms: vec![
            ThetaDeltaArmRecord {
                arm_name: "parent".to_string(),
                arm_kind: ThetaDeltaArmKind::ParentBaseline,
                reference_target: "linear_delta_child".to_string(),
                weight_sha256: "1111111111111111111111111111111111111111111111111111111111111111"
                    .to_string(),
                delta_rel_norm_to_parent: 0.0,
                total_weight_cos_vs_ref: 0.999_928,
                total_rel_l2_vs_ref: 0.012_000,
                delta_only_cos_vs_ref: 0.0,
                delta_only_rel_l2_vs_ref: 1.0,
                probe_func_cos_vs_ref: 0.999_910,
                top1_flip_rate_vs_ref_target: 0.010_800,
                retention: mk_ret(54, 9, 85, 0.0),
                edit_a: ThetaDeltaEditMetrics {
                    edit_count: 4,
                    positive_pairs: 0,
                    preferred_argmax: 0,
                    mean_normalized_margin_gain: 0.0,
                },
                edit_b: ThetaDeltaEditMetrics {
                    edit_count: 8,
                    positive_pairs: 0,
                    preferred_argmax: 0,
                    mean_normalized_margin_gain: 0.0,
                },
            },
            ThetaDeltaArmRecord {
                arm_name: "linear_delta_child".to_string(),
                arm_kind: ThetaDeltaArmKind::LinearDeltaTarget,
                reference_target: "linear_delta_child".to_string(),
                weight_sha256: "2222222222222222222222222222222222222222222222222222222222222222"
                    .to_string(),
                delta_rel_norm_to_parent: 0.012_000,
                total_weight_cos_vs_ref: 1.0,
                total_rel_l2_vs_ref: 0.0,
                delta_only_cos_vs_ref: 1.0,
                delta_only_rel_l2_vs_ref: 0.0,
                probe_func_cos_vs_ref: 1.0,
                top1_flip_rate_vs_ref_target: 0.0,
                retention: mk_ret(54, 9, 85, 1.57e-8),
                edit_a: ThetaDeltaEditMetrics {
                    edit_count: 4,
                    positive_pairs: 1,
                    preferred_argmax: 1,
                    mean_normalized_margin_gain: 0.011_200,
                },
                edit_b: ThetaDeltaEditMetrics {
                    edit_count: 8,
                    positive_pairs: 1,
                    preferred_argmax: 1,
                    mean_normalized_margin_gain: 0.004_100,
                },
            },
            ThetaDeltaArmRecord {
                arm_name: "theta_delta_refined".to_string(),
                arm_kind: ThetaDeltaArmKind::ThetaDeltaRefined,
                reference_target: "linear_delta_child".to_string(),
                weight_sha256: "3333333333333333333333333333333333333333333333333333333333333333"
                    .to_string(),
                delta_rel_norm_to_parent: 0.011_800,
                total_weight_cos_vs_ref: 0.999_750,
                total_rel_l2_vs_ref: 0.002_350,
                delta_only_cos_vs_ref: 0.980_000,
                delta_only_rel_l2_vs_ref: 0.198_000,
                probe_func_cos_vs_ref: 0.999_994,
                top1_flip_rate_vs_ref_target: 0.0,
                retention: mk_ret(54, 9, 85, 2.1e-3),
                edit_a: ThetaDeltaEditMetrics {
                    edit_count: 4,
                    positive_pairs: 1,
                    preferred_argmax: 1,
                    mean_normalized_margin_gain: 0.010_900,
                },
                edit_b: ThetaDeltaEditMetrics {
                    edit_count: 8,
                    positive_pairs: 1,
                    preferred_argmax: 1,
                    mean_normalized_margin_gain: 0.003_900,
                },
            },
            ThetaDeltaArmRecord {
                arm_name: "theta_delta_refined_projected".to_string(),
                arm_kind: ThetaDeltaArmKind::ThetaDeltaRefinedProjected,
                reference_target: "linear_delta_child".to_string(),
                weight_sha256: "4444444444444444444444444444444444444444444444444444444444444444"
                    .to_string(),
                delta_rel_norm_to_parent: 0.011_700,
                total_weight_cos_vs_ref: 0.999_760,
                total_rel_l2_vs_ref: 0.002_280,
                delta_only_cos_vs_ref: 0.981_000,
                delta_only_rel_l2_vs_ref: 0.193_000,
                probe_func_cos_vs_ref: 0.999_996,
                top1_flip_rate_vs_ref_target: 0.0,
                retention: mk_ret(54, 9, 85, 1.8e-8),
                edit_a: ThetaDeltaEditMetrics {
                    edit_count: 4,
                    positive_pairs: 1,
                    preferred_argmax: 1,
                    mean_normalized_margin_gain: 0.010_850,
                },
                edit_b: ThetaDeltaEditMetrics {
                    edit_count: 8,
                    positive_pairs: 1,
                    preferred_argmax: 1,
                    mean_normalized_margin_gain: 0.003_850,
                },
            },
            ThetaDeltaArmRecord {
                arm_name: "theta_delta_latent_midpoint".to_string(),
                arm_kind: ThetaDeltaArmKind::ThetaDeltaLatentMidpoint,
                reference_target: "linear_midpoint".to_string(),
                weight_sha256: "5555555555555555555555555555555555555555555555555555555555555555"
                    .to_string(),
                delta_rel_norm_to_parent: 0.013_900,
                total_weight_cos_vs_ref: 0.999_620,
                total_rel_l2_vs_ref: 0.004_100,
                delta_only_cos_vs_ref: 0.925_000,
                delta_only_rel_l2_vs_ref: 0.370_000,
                probe_func_cos_vs_ref: 0.999_980,
                top1_flip_rate_vs_ref_target: 0.005_400,
                retention: mk_ret(54, 9, 85, 3.2e-3),
                edit_a: ThetaDeltaEditMetrics {
                    edit_count: 4,
                    positive_pairs: 1,
                    preferred_argmax: 1,
                    mean_normalized_margin_gain: 0.008_400,
                },
                edit_b: ThetaDeltaEditMetrics {
                    edit_count: 8,
                    positive_pairs: 2,
                    preferred_argmax: 2,
                    mean_normalized_margin_gain: 0.007_800,
                },
            },
            ThetaDeltaArmRecord {
                arm_name: "placebo_shuffled_latent".to_string(),
                arm_kind: ThetaDeltaArmKind::PlaceboShuffledLatent,
                reference_target: "linear_delta_child".to_string(),
                weight_sha256: "6666666666666666666666666666666666666666666666666666666666666666"
                    .to_string(),
                delta_rel_norm_to_parent: 0.012_100,
                total_weight_cos_vs_ref: 0.999_840,
                total_rel_l2_vs_ref: 0.017_000,
                delta_only_cos_vs_ref: 0.004_000,
                delta_only_rel_l2_vs_ref: 1.410_000,
                probe_func_cos_vs_ref: 0.999_800,
                top1_flip_rate_vs_ref_target: 0.021_600,
                retention: mk_ret(52, 8, 84, 1.4e-2),
                edit_a: ThetaDeltaEditMetrics {
                    edit_count: 4,
                    positive_pairs: 0,
                    preferred_argmax: 0,
                    mean_normalized_margin_gain: -0.000_200,
                },
                edit_b: ThetaDeltaEditMetrics {
                    edit_count: 8,
                    positive_pairs: 0,
                    preferred_argmax: 0,
                    mean_normalized_margin_gain: -0.000_400,
                },
            },
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_fixture_passes_and_roundtrips_deterministically() {
        let spec = default_theta_delta_lineage_spec();
        let report =
            audit_theta_delta_lineage(&spec, ThetaDeltaAuditPolicy::default_strict()).unwrap();
        assert!(report.passed);
        assert_eq!(report.verdict, ThetaDeltaVerdict::Pass);
        assert!(report.violation_codes.is_empty());
        assert_eq!(report.retention_paired_solo_episode_loss, Some(0));

        let serialized = theta_delta_input_json(&spec);
        let reparsed = parse_theta_delta_spec_json(&serialized).unwrap();
        let report2 =
            audit_theta_delta_lineage(&reparsed, ThetaDeltaAuditPolicy::default_strict()).unwrap();
        assert_eq!(report.manifest_sha256, report2.manifest_sha256);
    }

    #[test]
    fn fails_closed_on_heldout_overlap_teacher_calls_and_non_dev_split() {
        let mut spec = default_theta_delta_lineage_spec();
        spec.custody.teacher_calls = 1;
        spec.custody.alpha_spent = 0.01;
        spec.custody.val_overlap_count = 2;
        spec.split = ThetaDeltaSplit::parse("EVAL_CONFIRM");
        let report =
            audit_theta_delta_lineage(&spec, ThetaDeltaAuditPolicy::default_strict()).unwrap();
        assert!(!report.passed);
        assert_eq!(report.verdict, ThetaDeltaVerdict::FailClosed);
        assert!(report
            .violation_codes
            .contains(&ThetaDeltaViolationCode::TeacherContamination));
        assert!(report
            .violation_codes
            .contains(&ThetaDeltaViolationCode::AlphaSpentNonZero));
        assert!(report
            .violation_codes
            .contains(&ThetaDeltaViolationCode::HeldOutOverlap));
        assert!(report
            .violation_codes
            .contains(&ThetaDeltaViolationCode::NonDevSplit));
    }

    #[test]
    fn fails_closed_on_placebo_collapse_and_solo_episode_loss() {
        let mut spec = default_theta_delta_lineage_spec();
        spec.latent_geometry.placebo_norm_rel_err = 0.05;
        spec.latent_geometry.cos_z_a_vs_z_placebo = 0.42;
        if let Some(pl) = spec
            .arms
            .iter_mut()
            .find(|a| a.arm_kind == ThetaDeltaArmKind::PlaceboShuffledLatent)
        {
            pl.delta_only_cos_vs_ref = 0.85;
            pl.edit_a.mean_normalized_margin_gain = 0.02;
        }
        if let Some(proj) = spec
            .arms
            .iter_mut()
            .find(|a| a.arm_kind == ThetaDeltaArmKind::ThetaDeltaRefinedProjected)
        {
            proj.retention.paired_solo_episode_loss = 1;
            proj.retention.solo_episodes_preserved = 8;
        }
        let report =
            audit_theta_delta_lineage(&spec, ThetaDeltaAuditPolicy::default_strict()).unwrap();
        assert!(!report.passed);
        assert!(report
            .violation_codes
            .contains(&ThetaDeltaViolationCode::PlaceboNormMismatch));
        assert!(report
            .violation_codes
            .contains(&ThetaDeltaViolationCode::PlaceboLatentCollapse));
        assert!(report
            .violation_codes
            .contains(&ThetaDeltaViolationCode::PlaceboNotBeaten));
        assert!(report
            .violation_codes
            .contains(&ThetaDeltaViolationCode::PairedSoloEpisodeLoss));
    }

    #[test]
    fn fails_closed_when_required_arm_is_missing() {
        let mut spec = default_theta_delta_lineage_spec();
        spec.arms
            .retain(|a| a.arm_kind != ThetaDeltaArmKind::PlaceboShuffledLatent);
        let report =
            audit_theta_delta_lineage(&spec, ThetaDeltaAuditPolicy::default_strict()).unwrap();
        assert!(!report.passed);
        assert!(report
            .violation_codes
            .contains(&ThetaDeltaViolationCode::MissingRequiredArm));
    }
}
