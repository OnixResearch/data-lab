//! Pure, bounded, default-off Marin Mochi intermediate-checkpoint cohort
//! importer and lineage harness (`#12`).
//!
//! Pins a small declared subset of Open Athena's `open-athena/Marin-Mochi-535B-A23B`
//! intermediate pretraining snapshots (one snapshot per reported context phase
//! plus the final `step-393491` / `main` export), records branch name, step,
//! training phase, context length, `hf-upload-manifest.json` pin when present,
//! shard count, tokenizer (`marin-community/marin-tokenizer @ a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2`),
//! license (`OpenMDW-1.1`), absent optimizer/dataloader/post-training state,
//! unvalidated inference parity, and schema-3 Marin vLLM serving requirement.
//! Keeps weights out of git, keeps local fetch strictly default-off and
//! non-overwriting, conserves 100% of candidate snapshots, enforces `#3`
//! unknown-cost accounting (`unknown != 0`, definite overflow checked BEFORE
//! `inconclusive_incomplete_cost`), isolates probe families against reported
//! contamination leaks, and refuses to import authors' missing or withdrawn
//! benchmark scores as lab results.

use std::collections::{BTreeMap, BTreeSet};

use crate::json::{
    as_object, fmt_opt_u64, opt_quoted, opt_str, opt_u64, parse_json, quoted, reject_unknown_keys,
    req_array, req_bool, req_object, req_str, req_u64, JsonObject, JsonValue,
};
use crate::rsi_splits::is_sha256_hex;

pub const MARIN_MOCHI_INPUT_SCHEMA: &str = "data-lab.marin-mochi-import-input.v1";
pub const MARIN_MOCHI_REPORT_SCHEMA: &str = "data-lab.marin-mochi-import.v1";

pub const PINNED_TOKENIZER_REPO: &str = "marin-community/marin-tokenizer";
pub const PINNED_TOKENIZER_REV: &str = "a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2";
pub const PINNED_LICENSE_SPDX: &str = "OpenMDW-1.1";
pub const AUTHOR_REPORTED_TOTAL_CHECKPOINTS: u64 = 57;

pub const MAX_CANDIDATE_SNAPSHOTS: usize = 32;
pub const MAX_COHORT_SNAPSHOTS: usize = 8;
pub const MAX_PROBES: usize = 32;
pub const MAX_LEAKED_HASHES: usize = 64;
pub const MAX_FIELD_BYTES: usize = 256;
pub const MAX_COST_UNITS: u64 = 10_000_000;

fn bounded(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_FIELD_BYTES
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MarinSnapshotDisposition {
    RetainedInCohort,
    ExcludedOutsidePhaseSubset,
    ExcludedMissingManifestPin,
    ExcludedUnknownCost,
    QuarantinedContaminationSplitLeak,
    DuplicateSnapshot,
}

impl MarinSnapshotDisposition {
    pub fn name(self) -> &'static str {
        match self {
            Self::RetainedInCohort => "retained_in_cohort",
            Self::ExcludedOutsidePhaseSubset => "excluded_outside_phase_subset",
            Self::ExcludedMissingManifestPin => "excluded_missing_manifest_pin",
            Self::ExcludedUnknownCost => "excluded_unknown_cost",
            Self::QuarantinedContaminationSplitLeak => "quarantined_contamination_split_leak",
            Self::DuplicateSnapshot => "duplicate_snapshot",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MarinProbeOutcome {
    Evaluated,
    FailedLoad,
    ContaminationRiskBlocked,
    AbstainedUnsupported,
}

impl MarinProbeOutcome {
    pub fn name(self) -> &'static str {
        match self {
            Self::Evaluated => "evaluated",
            Self::FailedLoad => "failed_load",
            Self::ContaminationRiskBlocked => "contamination_risk_blocked",
            Self::AbstainedUnsupported => "abstained_unsupported",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "evaluated" => Ok(Self::Evaluated),
            "failed_load" => Ok(Self::FailedLoad),
            "contamination_risk_blocked" => Ok(Self::ContaminationRiskBlocked),
            "abstained_unsupported" => Ok(Self::AbstainedUnsupported),
            _ => Err(format!("invalid probe outcome {value:?}")),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MarinSourceCard {
    pub hf_repo: String,
    pub blog_url: String,
    pub bookmark_url: String,
    pub tokenizer_repo: String,
    pub tokenizer_revision: String,
    pub license_spdx: String,
    pub serving_requirement: String,
    pub author_reported_total_checkpoints: u64,
    pub author_reported_long_context_checkpoints: u64,
    pub author_reported_total_tokens_billions: u64,
    pub author_reported_benchmark_leakage_noted: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HfUploadManifestPin {
    pub manifest_present: bool,
    pub manifest_filename: Option<String>,
    pub manifest_sha256: Option<String>,
    pub branch_commit_sha: Option<String>,
    pub absent_reason: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MarinCheckpointCandidate {
    pub branch_name: String,
    pub step: u64,
    pub parent_branch: Option<String>,
    pub training_phase: String,
    pub context_length_tokens: u64,
    pub is_final_release_export: bool,
    pub in_declared_phase_subset: bool,
    pub hf_upload_manifest: HfUploadManifestPin,
    pub shard_count: u64,
    pub approx_payload_bytes: Option<u64>,
    pub optimizer_state_absent: bool,
    pub dataloader_state_absent: bool,
    pub post_training_absent: bool,
    pub inference_parity_validated: bool,
    pub contamination_split_leaked: bool,
    pub transfer_cost_units: Option<u64>,
    pub storage_cost_units: Option<u64>,
    pub eval_cost_units: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MarinProbeRecord {
    pub probe_id: String,
    pub family: String,
    pub target_branch: String,
    pub probe_sha256: String,
    pub outcome: MarinProbeOutcome,
    pub score_bps: Option<u64>,
    pub detail: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MarinEvalProbeArm {
    pub arm_id: String,
    pub loader_qualified: bool,
    pub loader_identity: String,
    pub probes: Vec<MarinProbeRecord>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MarinImportBudgets {
    pub max_cohort_snapshots: usize,
    pub max_total_payload_bytes: u64,
    pub transfer_budget_units: u64,
    pub storage_budget_units: u64,
    pub eval_budget_units: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MarinMochiImportSpec {
    pub cohort_id: String,
    pub execution_mode: String,
    pub execution_enabled: bool,
    pub local_fetch_enabled: bool,
    pub weights_in_git_forbidden: bool,
    pub overwrite_previous_checkout_forbidden: bool,
    pub author_claims_non_gating: bool,
    pub author_withdrawn_scores_imported: bool,
    pub card: MarinSourceCard,
    pub budgets: MarinImportBudgets,
    pub known_leaked_benchmark_hashes: Vec<String>,
    pub candidates: Vec<MarinCheckpointCandidate>,
    pub eval_arm: Option<MarinEvalProbeArm>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MarinCandidateReport {
    pub branch_name: String,
    pub step: u64,
    pub training_phase: String,
    pub context_length_tokens: u64,
    pub manifest_present: bool,
    pub manifest_sha256: Option<String>,
    pub shard_count: u64,
    pub approx_payload_bytes: Option<u64>,
    pub optimizer_state_absent: bool,
    pub dataloader_state_absent: bool,
    pub post_training_absent: bool,
    pub inference_parity_validated: bool,
    pub disposition: MarinSnapshotDisposition,
    pub duplicate_of: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MarinFilterCounts {
    pub total_candidates: usize,
    pub retained_in_cohort: usize,
    pub excluded_outside_phase_subset: usize,
    pub excluded_missing_manifest_pin: usize,
    pub excluded_unknown_cost: usize,
    pub quarantined_contamination_split_leak: usize,
    pub duplicate_snapshot: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MarinProbeSummary {
    pub arm_present: bool,
    pub loader_qualified: bool,
    pub total_probes: usize,
    pub evaluated: usize,
    pub failed_load: usize,
    pub contamination_risk_blocked: usize,
    pub abstained_unsupported: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MarinMochiImportReport {
    pub cohort_id: String,
    pub execution_mode: String,
    pub execution_enabled: bool,
    pub local_fetch_enabled: bool,
    pub weights_downloaded: bool,
    pub hf_repo: String,
    pub tokenizer_pin: String,
    pub license_spdx: String,
    pub counts: MarinFilterCounts,
    pub retained_phases: Vec<String>,
    pub has_final_release_export: bool,
    pub known_payload_floor_bytes: u64,
    pub payload_complete_retained: bool,
    pub known_transfer_cost_floor_units: u64,
    pub known_storage_cost_floor_units: u64,
    pub known_eval_cost_floor_units: u64,
    pub any_unknown_cost_in_subset: bool,
    pub definite_budget_exceeded: bool,
    pub probe_summary: MarinProbeSummary,
    pub verdict: String,
    pub candidates: Vec<MarinCandidateReport>,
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

pub fn validate_marin_mochi_spec(spec: &MarinMochiImportSpec) -> Result<(), String> {
    if !bounded(&spec.cohort_id)
        || !matches!(
            spec.execution_mode.as_str(),
            "default_off_external_import" | "external_manifest_receipt"
        )
    {
        return Err(
            "invalid cohort_id or execution_mode (expected default_off_external_import or external_manifest_receipt)"
                .into(),
        );
    }
    if !spec.weights_in_git_forbidden {
        return Err("weights_in_git_forbidden must be true (keep BF16 weights out of git)".into());
    }
    if !spec.overwrite_previous_checkout_forbidden {
        return Err(
            "overwrite_previous_checkout_forbidden must be true (local fetches must never overwrite previous checkouts)"
                .into(),
        );
    }
    if !spec.author_claims_non_gating {
        return Err("author_claims_non_gating must be true".into());
    }
    if spec.author_withdrawn_scores_imported {
        return Err(
            "author_withdrawn_scores_imported must be false (authors' missing/withdrawn benchmarks cannot be imported as lab scores)"
                .into(),
        );
    }
    if spec.execution_mode == "default_off_external_import"
        && (spec.execution_enabled || spec.local_fetch_enabled)
    {
        return Err(
            "default_off_external_import must keep execution_enabled=false and local_fetch_enabled=false"
                .into(),
        );
    }

    let c = &spec.card;
    if !bounded(&c.hf_repo)
        || !bounded(&c.blog_url)
        || !bounded(&c.bookmark_url)
        || c.tokenizer_repo != PINNED_TOKENIZER_REPO
        || c.tokenizer_revision != PINNED_TOKENIZER_REV
        || c.license_spdx != PINNED_LICENSE_SPDX
        || !bounded(&c.serving_requirement)
        || c.author_reported_total_checkpoints == 0
    {
        return Err(format!(
            "card must pin tokenizer {PINNED_TOKENIZER_REPO} @ {PINNED_TOKENIZER_REV} and license {PINNED_LICENSE_SPDX}"
        ));
    }

    let b = &spec.budgets;
    if b.max_cohort_snapshots == 0
        || b.max_cohort_snapshots > MAX_COHORT_SNAPSHOTS
        || (b.max_cohort_snapshots as u64) >= AUTHOR_REPORTED_TOTAL_CHECKPOINTS
        || b.max_total_payload_bytes == 0
        || b.transfer_budget_units > MAX_COST_UNITS
        || b.storage_budget_units > MAX_COST_UNITS
        || b.eval_budget_units > MAX_COST_UNITS
    {
        return Err(format!(
            "max_cohort_snapshots must be 1..={MAX_COHORT_SNAPSHOTS} (strictly bounded subset, never all 57 checkpoints) and budgets within bounds"
        ));
    }

    if spec.known_leaked_benchmark_hashes.len() > MAX_LEAKED_HASHES {
        return Err(format!(
            "known_leaked_benchmark_hashes exceeds MAX_LEAKED_HASHES ({MAX_LEAKED_HASHES})"
        ));
    }
    let mut leaked_set = BTreeSet::new();
    for h in &spec.known_leaked_benchmark_hashes {
        if !is_sha256_hex(h) {
            return Err(format!("invalid leaked benchmark SHA-256 {h:?}"));
        }
        leaked_set.insert(h.as_str());
    }

    if spec.candidates.is_empty() || spec.candidates.len() > MAX_CANDIDATE_SNAPSHOTS {
        return Err(format!(
            "candidates must contain 1..={MAX_CANDIDATE_SNAPSHOTS} snapshots"
        ));
    }

    let mut branch_steps: BTreeMap<&str, u64> = BTreeMap::new();
    for cand in &spec.candidates {
        if !bounded(&cand.branch_name)
            || !bounded(&cand.training_phase)
            || cand.context_length_tokens == 0
            || cand.shard_count == 0
        {
            return Err(format!("invalid candidate snapshot {:?}", cand.branch_name));
        }
        if branch_steps.contains_key(cand.branch_name.as_str()) {
            return Err(format!("duplicate branch_name {:?}", cand.branch_name));
        }
        branch_steps.insert(cand.branch_name.as_str(), cand.step);

        let m = &cand.hf_upload_manifest;
        if m.manifest_present {
            let Some(fname) = &m.manifest_filename else {
                return Err(format!(
                    "candidate {:?} manifest_present=true requires manifest_filename",
                    cand.branch_name
                ));
            };
            let Some(sha) = &m.manifest_sha256 else {
                return Err(format!(
                    "candidate {:?} manifest_present=true requires manifest_sha256",
                    cand.branch_name
                ));
            };
            let Some(commit) = &m.branch_commit_sha else {
                return Err(format!(
                    "candidate {:?} manifest_present=true requires branch_commit_sha",
                    cand.branch_name
                ));
            };
            if fname != "hf-upload-manifest.json" || !is_sha256_hex(sha) || !bounded(commit) {
                return Err(format!(
                    "candidate {:?} invalid hf-upload-manifest.json pin",
                    cand.branch_name
                ));
            }
            if m.absent_reason.is_some() {
                return Err(format!(
                    "candidate {:?} manifest_present=true must have absent_reason=null",
                    cand.branch_name
                ));
            }
        } else {
            if m.manifest_filename.is_some() || m.manifest_sha256.is_some() {
                return Err(format!(
                    "candidate {:?} manifest_present=false must have manifest_filename=null and manifest_sha256=null",
                    cand.branch_name
                ));
            }
            if let Some(commit) = &m.branch_commit_sha {
                if !bounded(commit) {
                    return Err(format!(
                        "candidate {:?} branch_commit_sha must be bounded and nonempty",
                        cand.branch_name
                    ));
                }
            }
            let Some(reason) = &m.absent_reason else {
                return Err(format!(
                    "candidate {:?} manifest_present=false requires absent_reason",
                    cand.branch_name
                ));
            };
            if !bounded(reason) {
                return Err(format!(
                    "candidate {:?} absent_reason must be bounded",
                    cand.branch_name
                ));
            }
        }

        if cand.approx_payload_bytes == Some(0) {
            return Err(format!(
                "candidate {:?} approx_payload_bytes cannot be 0 (use null if unknown)",
                cand.branch_name
            ));
        }

        if cand.transfer_cost_units.is_some_and(|v| v > MAX_COST_UNITS)
            || cand.storage_cost_units.is_some_and(|v| v > MAX_COST_UNITS)
            || cand.eval_cost_units.is_some_and(|v| v > MAX_COST_UNITS)
        {
            return Err(format!(
                "candidate {:?} cost exceeds MAX_COST_UNITS",
                cand.branch_name
            ));
        }
    }

    // Verify monotonic parent_branch lineage.
    for cand in &spec.candidates {
        if let Some(parent) = &cand.parent_branch {
            let Some(&parent_step) = branch_steps.get(parent.as_str()) else {
                return Err(format!(
                    "candidate {:?} references unknown parent_branch {parent:?}",
                    cand.branch_name
                ));
            };
            if parent == &cand.branch_name || parent_step >= cand.step {
                return Err(format!(
                    "candidate {:?} parent_branch {parent:?} must have strictly smaller step ({parent_step} < {})",
                    cand.branch_name, cand.step
                ));
            }
        }
    }

    if let Some(arm) = &spec.eval_arm {
        if !bounded(&arm.arm_id) || !bounded(&arm.loader_identity) {
            return Err("invalid eval_arm header fields".into());
        }
        if !spec.execution_enabled && arm.loader_qualified {
            return Err(
                "default-off mode (execution_enabled=false) cannot mark eval_arm.loader_qualified=true"
                    .into(),
            );
        }
        if arm.probes.is_empty() || arm.probes.len() > MAX_PROBES {
            return Err(format!(
                "eval_arm.probes must contain 1..={MAX_PROBES} probes"
            ));
        }
        let mut probe_ids = BTreeSet::new();
        for pr in &arm.probes {
            if !bounded(&pr.probe_id)
                || !probe_ids.insert(pr.probe_id.as_str())
                || !bounded(&pr.family)
                || !branch_steps.contains_key(pr.target_branch.as_str())
                || !is_sha256_hex(&pr.probe_sha256)
            {
                return Err(format!("invalid probe {:?}", pr.probe_id));
            }
            if let Some(detail) = &pr.detail {
                if !bounded(detail) {
                    return Err(format!("probe {:?} detail must be bounded", pr.probe_id));
                }
            }
            if pr.outcome == MarinProbeOutcome::Evaluated && !arm.loader_qualified {
                return Err(format!(
                    "probe {:?} cannot emit Evaluated when eval_arm.loader_qualified=false",
                    pr.probe_id
                ));
            }
            if leaked_set.contains(pr.probe_sha256.as_str())
                && pr.outcome == MarinProbeOutcome::Evaluated
            {
                return Err(format!(
                    "contamination isolation violation: probe {:?} matches known_leaked_benchmark_hashes and cannot be Evaluated",
                    pr.probe_id
                ));
            }
            match (pr.outcome, pr.score_bps) {
                (MarinProbeOutcome::Evaluated, Some(s)) if s <= 10_000 => {}
                (MarinProbeOutcome::Evaluated, _) => {
                    return Err(format!(
                        "probe {:?} Evaluated outcome requires score_bps in 0..=10000",
                        pr.probe_id
                    ));
                }
                (_, Some(_)) => {
                    return Err(format!(
                        "probe {:?} non-evaluated outcome {:?} must have score_bps=null",
                        pr.probe_id,
                        pr.outcome.name()
                    ));
                }
                (_, None) => {}
            }
        }
    }

    Ok(())
}

pub fn import_marin_mochi(spec: &MarinMochiImportSpec) -> Result<MarinMochiImportReport, String> {
    validate_marin_mochi_spec(spec)?;

    // Transitively propagate contamination_split_leaked down parent_branch lineage chains!
    let parent_by_branch: BTreeMap<&str, Option<&str>> = spec
        .candidates
        .iter()
        .map(|c| (c.branch_name.as_str(), c.parent_branch.as_deref()))
        .collect();
    let direct_leaked: BTreeSet<&str> = spec
        .candidates
        .iter()
        .filter(|c| c.contamination_split_leaked)
        .map(|c| c.branch_name.as_str())
        .collect();
    let mut transitive_leaked: BTreeSet<&str> = BTreeSet::new();
    for cand in &spec.candidates {
        let mut cur: Option<&str> = Some(cand.branch_name.as_str());
        while let Some(branch) = cur {
            if direct_leaked.contains(branch) {
                transitive_leaked.insert(cand.branch_name.as_str());
                break;
            }
            cur = parent_by_branch.get(branch).copied().flatten();
        }
    }

    let mut counts = MarinFilterCounts::default();
    let mut seen_manifest_hashes: BTreeMap<&str, String> = BTreeMap::new();
    let mut retained_phases_set: BTreeSet<String> = BTreeSet::new();
    let mut has_final_release_export = false;

    let mut known_payload_floor_bytes: u64 = 0;
    let mut payload_complete_retained = true;
    let mut known_transfer_floor: u64 = 0;
    let mut known_storage_floor: u64 = 0;
    let mut known_eval_floor: u64 = 0;
    let mut any_unknown_cost_in_subset = false;

    let mut cand_reports = Vec::with_capacity(spec.candidates.len());

    for cand in &spec.candidates {
        if cand.in_declared_phase_subset {
            if let Some(c) = cand.transfer_cost_units {
                known_transfer_floor = known_transfer_floor
                    .checked_add(c)
                    .ok_or_else(|| "transfer cost overflow".to_string())?;
            } else {
                any_unknown_cost_in_subset = true;
            }
            if let Some(c) = cand.storage_cost_units {
                known_storage_floor = known_storage_floor
                    .checked_add(c)
                    .ok_or_else(|| "storage cost overflow".to_string())?;
            } else {
                any_unknown_cost_in_subset = true;
            }
            if let Some(c) = cand.eval_cost_units {
                known_eval_floor = known_eval_floor
                    .checked_add(c)
                    .ok_or_else(|| "eval cost overflow".to_string())?;
            } else {
                any_unknown_cost_in_subset = true;
            }
        }

        let mut duplicate_of = None;
        let disposition = if !cand.in_declared_phase_subset {
            counts.excluded_outside_phase_subset += 1;
            MarinSnapshotDisposition::ExcludedOutsidePhaseSubset
        } else if transitive_leaked.contains(cand.branch_name.as_str()) {
            counts.quarantined_contamination_split_leak += 1;
            MarinSnapshotDisposition::QuarantinedContaminationSplitLeak
        } else if !cand.hf_upload_manifest.manifest_present {
            counts.excluded_missing_manifest_pin += 1;
            MarinSnapshotDisposition::ExcludedMissingManifestPin
        } else if cand.transfer_cost_units.is_none()
            || cand.storage_cost_units.is_none()
            || cand.eval_cost_units.is_none()
        {
            counts.excluded_unknown_cost += 1;
            MarinSnapshotDisposition::ExcludedUnknownCost
        } else if let Some(prev) = cand
            .hf_upload_manifest
            .manifest_sha256
            .as_deref()
            .and_then(|h| seen_manifest_hashes.get(h))
        {
            duplicate_of = Some(prev.clone());
            counts.duplicate_snapshot += 1;
            MarinSnapshotDisposition::DuplicateSnapshot
        } else {
            if let Some(h) = cand.hf_upload_manifest.manifest_sha256.as_deref() {
                seen_manifest_hashes.insert(h, cand.branch_name.clone());
            }
            counts.retained_in_cohort += 1;
            retained_phases_set.insert(cand.training_phase.clone());
            if cand.is_final_release_export {
                has_final_release_export = true;
            }
            match cand.approx_payload_bytes {
                Some(bytes) => {
                    known_payload_floor_bytes = known_payload_floor_bytes
                        .checked_add(bytes)
                        .ok_or_else(|| "payload bytes overflow".to_string())?;
                }
                None => payload_complete_retained = false,
            }
            MarinSnapshotDisposition::RetainedInCohort
        };

        counts.total_candidates += 1;
        cand_reports.push(MarinCandidateReport {
            branch_name: cand.branch_name.clone(),
            step: cand.step,
            training_phase: cand.training_phase.clone(),
            context_length_tokens: cand.context_length_tokens,
            manifest_present: cand.hf_upload_manifest.manifest_present,
            manifest_sha256: cand.hf_upload_manifest.manifest_sha256.clone(),
            shard_count: cand.shard_count,
            approx_payload_bytes: cand.approx_payload_bytes,
            optimizer_state_absent: cand.optimizer_state_absent,
            dataloader_state_absent: cand.dataloader_state_absent,
            post_training_absent: cand.post_training_absent,
            inference_parity_validated: cand.inference_parity_validated,
            disposition,
            duplicate_of,
        });
    }

    if counts.retained_in_cohort > spec.budgets.max_cohort_snapshots {
        return Err(format!(
            "retained snapshots ({}) exceed budgets.max_cohort_snapshots ({})",
            counts.retained_in_cohort, spec.budgets.max_cohort_snapshots
        ));
    }

    let mut retained_branches: BTreeSet<&str> = BTreeSet::new();
    for cand in &cand_reports {
        if cand.disposition == MarinSnapshotDisposition::RetainedInCohort {
            retained_branches.insert(cand.branch_name.as_str());
        }
    }

    let mut probe_summary = MarinProbeSummary::default();
    if let Some(arm) = &spec.eval_arm {
        probe_summary.arm_present = true;
        probe_summary.loader_qualified = arm.loader_qualified;
        for pr in &arm.probes {
            if pr.outcome == MarinProbeOutcome::Evaluated
                && !retained_branches.contains(pr.target_branch.as_str())
            {
                return Err(format!(
                    "probe {:?} cannot emit Evaluated on non-retained branch {:?}",
                    pr.probe_id, pr.target_branch
                ));
            }
            probe_summary.total_probes += 1;
            match pr.outcome {
                MarinProbeOutcome::Evaluated => probe_summary.evaluated += 1,
                MarinProbeOutcome::FailedLoad => probe_summary.failed_load += 1,
                MarinProbeOutcome::ContaminationRiskBlocked => {
                    probe_summary.contamination_risk_blocked += 1
                }
                MarinProbeOutcome::AbstainedUnsupported => probe_summary.abstained_unsupported += 1,
            }
        }
    }

    let definite_budget_exceeded = known_payload_floor_bytes > spec.budgets.max_total_payload_bytes
        || known_transfer_floor > spec.budgets.transfer_budget_units
        || known_storage_floor > spec.budgets.storage_budget_units
        || known_eval_floor > spec.budgets.eval_budget_units;

    // Definite budget/payload overflow takes strict precedence BEFORE inconclusive_incomplete_cost!
    let verdict = if definite_budget_exceeded {
        "inconclusive_budget_exceeded".to_string()
    } else if !has_final_release_export {
        "rejected_missing_final_release_export".to_string()
    } else if any_unknown_cost_in_subset || !payload_complete_retained {
        "inconclusive_incomplete_cost".to_string()
    } else if !spec.execution_enabled {
        "default_off_manifest_cohort_verified_no_weights_fetched".to_string()
    } else {
        "external_manifest_cohort_verified".to_string()
    };

    Ok(MarinMochiImportReport {
        cohort_id: spec.cohort_id.clone(),
        execution_mode: spec.execution_mode.clone(),
        execution_enabled: spec.execution_enabled,
        local_fetch_enabled: spec.local_fetch_enabled,
        weights_downloaded: false,
        hf_repo: spec.card.hf_repo.clone(),
        tokenizer_pin: format!(
            "{}@{}",
            spec.card.tokenizer_repo, spec.card.tokenizer_revision
        ),
        license_spdx: spec.card.license_spdx.clone(),
        counts,
        retained_phases: retained_phases_set.into_iter().collect(),
        has_final_release_export,
        known_payload_floor_bytes,
        payload_complete_retained,
        known_transfer_cost_floor_units: known_transfer_floor,
        known_storage_cost_floor_units: known_storage_floor,
        known_eval_cost_floor_units: known_eval_floor,
        any_unknown_cost_in_subset,
        definite_budget_exceeded,
        probe_summary,
        verdict,
        candidates: cand_reports,
    })
}

pub fn parse_marin_mochi_json(input: &str) -> Result<MarinMochiImportSpec, String> {
    let root = parse_json(input)?;
    let obj = as_object(&root, "marin_mochi_import")?;
    reject_unknown_keys(
        obj,
        &[
            "schema",
            "cohort_id",
            "execution_mode",
            "execution_enabled",
            "local_fetch_enabled",
            "weights_in_git_forbidden",
            "overwrite_previous_checkout_forbidden",
            "author_claims_non_gating",
            "author_withdrawn_scores_imported",
            "card",
            "budgets",
            "known_leaked_benchmark_hashes",
            "candidates",
            "eval_arm",
        ],
        "marin_mochi_import",
    )?;
    let schema = req_str(obj, "schema", "marin_mochi_import")?;
    if schema != MARIN_MOCHI_INPUT_SCHEMA {
        return Err(format!(
            "unsupported schema {schema:?}; expected {MARIN_MOCHI_INPUT_SCHEMA:?}"
        ));
    }

    let c = req_object(obj, "card", "marin_mochi_import")?;
    reject_unknown_keys(
        c,
        &[
            "hf_repo",
            "blog_url",
            "bookmark_url",
            "tokenizer_repo",
            "tokenizer_revision",
            "license_spdx",
            "serving_requirement",
            "author_reported_total_checkpoints",
            "author_reported_long_context_checkpoints",
            "author_reported_total_tokens_billions",
            "author_reported_benchmark_leakage_noted",
        ],
        "card",
    )?;
    let card = MarinSourceCard {
        hf_repo: req_str(c, "hf_repo", "card")?,
        blog_url: req_str(c, "blog_url", "card")?,
        bookmark_url: req_str(c, "bookmark_url", "card")?,
        tokenizer_repo: req_str(c, "tokenizer_repo", "card")?,
        tokenizer_revision: req_str(c, "tokenizer_revision", "card")?,
        license_spdx: req_str(c, "license_spdx", "card")?,
        serving_requirement: req_str(c, "serving_requirement", "card")?,
        author_reported_total_checkpoints: req_u64(c, "author_reported_total_checkpoints", "card")?,
        author_reported_long_context_checkpoints: req_u64(
            c,
            "author_reported_long_context_checkpoints",
            "card",
        )?,
        author_reported_total_tokens_billions: req_u64(
            c,
            "author_reported_total_tokens_billions",
            "card",
        )?,
        author_reported_benchmark_leakage_noted: req_bool(
            c,
            "author_reported_benchmark_leakage_noted",
            "card",
        )?,
    };

    let b = req_object(obj, "budgets", "marin_mochi_import")?;
    reject_unknown_keys(
        b,
        &[
            "max_cohort_snapshots",
            "max_total_payload_bytes",
            "transfer_budget_units",
            "storage_budget_units",
            "eval_budget_units",
        ],
        "budgets",
    )?;
    let budgets = MarinImportBudgets {
        max_cohort_snapshots: usize::try_from(req_u64(b, "max_cohort_snapshots", "budgets")?)
            .map_err(|_| "budgets.max_cohort_snapshots overflow".to_string())?,
        max_total_payload_bytes: req_u64(b, "max_total_payload_bytes", "budgets")?,
        transfer_budget_units: req_u64(b, "transfer_budget_units", "budgets")?,
        storage_budget_units: req_u64(b, "storage_budget_units", "budgets")?,
        eval_budget_units: req_u64(b, "eval_budget_units", "budgets")?,
    };

    let known_leaked_benchmark_hashes =
        parse_str_array(obj, "known_leaked_benchmark_hashes", "marin_mochi_import")?;

    let mut candidates = Vec::new();
    for (i, cv) in req_array(obj, "candidates", "marin_mochi_import")?
        .iter()
        .enumerate()
    {
        let cl = format!("candidates[{i}]");
        let co = as_object(cv, &cl)?;
        reject_unknown_keys(
            co,
            &[
                "branch_name",
                "step",
                "parent_branch",
                "training_phase",
                "context_length_tokens",
                "is_final_release_export",
                "in_declared_phase_subset",
                "hf_upload_manifest",
                "shard_count",
                "approx_payload_bytes",
                "optimizer_state_absent",
                "dataloader_state_absent",
                "post_training_absent",
                "inference_parity_validated",
                "contamination_split_leaked",
                "transfer_cost_units",
                "storage_cost_units",
                "eval_cost_units",
            ],
            &cl,
        )?;
        let ml = format!("{cl}.hf_upload_manifest");
        let m = req_object(co, "hf_upload_manifest", &cl)?;
        reject_unknown_keys(
            m,
            &[
                "manifest_present",
                "manifest_filename",
                "manifest_sha256",
                "branch_commit_sha",
                "absent_reason",
            ],
            &ml,
        )?;
        let hf_upload_manifest = HfUploadManifestPin {
            manifest_present: req_bool(m, "manifest_present", &ml)?,
            manifest_filename: opt_str(m, "manifest_filename", &ml)?,
            manifest_sha256: opt_str(m, "manifest_sha256", &ml)?,
            branch_commit_sha: opt_str(m, "branch_commit_sha", &ml)?,
            absent_reason: opt_str(m, "absent_reason", &ml)?,
        };
        candidates.push(MarinCheckpointCandidate {
            branch_name: req_str(co, "branch_name", &cl)?,
            step: req_u64(co, "step", &cl)?,
            parent_branch: opt_str(co, "parent_branch", &cl)?,
            training_phase: req_str(co, "training_phase", &cl)?,
            context_length_tokens: req_u64(co, "context_length_tokens", &cl)?,
            is_final_release_export: req_bool(co, "is_final_release_export", &cl)?,
            in_declared_phase_subset: req_bool(co, "in_declared_phase_subset", &cl)?,
            hf_upload_manifest,
            shard_count: req_u64(co, "shard_count", &cl)?,
            approx_payload_bytes: opt_u64(co, "approx_payload_bytes", &cl)?,
            optimizer_state_absent: req_bool(co, "optimizer_state_absent", &cl)?,
            dataloader_state_absent: req_bool(co, "dataloader_state_absent", &cl)?,
            post_training_absent: req_bool(co, "post_training_absent", &cl)?,
            inference_parity_validated: req_bool(co, "inference_parity_validated", &cl)?,
            contamination_split_leaked: req_bool(co, "contamination_split_leaked", &cl)?,
            transfer_cost_units: opt_u64(co, "transfer_cost_units", &cl)?,
            storage_cost_units: opt_u64(co, "storage_cost_units", &cl)?,
            eval_cost_units: opt_u64(co, "eval_cost_units", &cl)?,
        });
    }

    let eval_arm = match obj.get("eval_arm") {
        None | Some(JsonValue::Null) => None,
        Some(v) => {
            let ea = as_object(v, "eval_arm")?;
            reject_unknown_keys(
                ea,
                &["arm_id", "loader_qualified", "loader_identity", "probes"],
                "eval_arm",
            )?;
            let mut probes = Vec::new();
            for (i, pv) in req_array(ea, "probes", "eval_arm")?.iter().enumerate() {
                let pl = format!("eval_arm.probes[{i}]");
                let po = as_object(pv, &pl)?;
                reject_unknown_keys(
                    po,
                    &[
                        "probe_id",
                        "family",
                        "target_branch",
                        "probe_sha256",
                        "outcome",
                        "score_bps",
                        "detail",
                    ],
                    &pl,
                )?;
                probes.push(MarinProbeRecord {
                    probe_id: req_str(po, "probe_id", &pl)?,
                    family: req_str(po, "family", &pl)?,
                    target_branch: req_str(po, "target_branch", &pl)?,
                    probe_sha256: req_str(po, "probe_sha256", &pl)?,
                    outcome: MarinProbeOutcome::parse(&req_str(po, "outcome", &pl)?)?,
                    score_bps: opt_u64(po, "score_bps", &pl)?,
                    detail: opt_str(po, "detail", &pl)?,
                });
            }
            Some(MarinEvalProbeArm {
                arm_id: req_str(ea, "arm_id", "eval_arm")?,
                loader_qualified: req_bool(ea, "loader_qualified", "eval_arm")?,
                loader_identity: req_str(ea, "loader_identity", "eval_arm")?,
                probes,
            })
        }
    };

    Ok(MarinMochiImportSpec {
        cohort_id: req_str(obj, "cohort_id", "marin_mochi_import")?,
        execution_mode: req_str(obj, "execution_mode", "marin_mochi_import")?,
        execution_enabled: req_bool(obj, "execution_enabled", "marin_mochi_import")?,
        local_fetch_enabled: req_bool(obj, "local_fetch_enabled", "marin_mochi_import")?,
        weights_in_git_forbidden: req_bool(obj, "weights_in_git_forbidden", "marin_mochi_import")?,
        overwrite_previous_checkout_forbidden: req_bool(
            obj,
            "overwrite_previous_checkout_forbidden",
            "marin_mochi_import",
        )?,
        author_claims_non_gating: req_bool(obj, "author_claims_non_gating", "marin_mochi_import")?,
        author_withdrawn_scores_imported: req_bool(
            obj,
            "author_withdrawn_scores_imported",
            "marin_mochi_import",
        )?,
        card,
        budgets,
        known_leaked_benchmark_hashes,
        candidates,
        eval_arm,
    })
}

pub fn marin_mochi_input_json(spec: &MarinMochiImportSpec) -> String {
    let c = &spec.card;
    let b = &spec.budgets;
    let leaked: Vec<String> = spec
        .known_leaked_benchmark_hashes
        .iter()
        .map(|s| quoted(s))
        .collect();
    let cands: Vec<String> = spec
        .candidates
        .iter()
        .map(|cand| {
            let m = &cand.hf_upload_manifest;
            format!(
                "{{\"branch_name\":{},\"step\":{},\"parent_branch\":{},\"training_phase\":{},\"context_length_tokens\":{},\"is_final_release_export\":{},\"in_declared_phase_subset\":{},\"hf_upload_manifest\":{{\"manifest_present\":{},\"manifest_filename\":{},\"manifest_sha256\":{},\"branch_commit_sha\":{},\"absent_reason\":{}}},\"shard_count\":{},\"approx_payload_bytes\":{},\"optimizer_state_absent\":{},\"dataloader_state_absent\":{},\"post_training_absent\":{},\"inference_parity_validated\":{},\"contamination_split_leaked\":{},\"transfer_cost_units\":{},\"storage_cost_units\":{},\"eval_cost_units\":{}}}",
                quoted(&cand.branch_name),
                cand.step,
                opt_quoted(cand.parent_branch.as_deref()),
                quoted(&cand.training_phase),
                cand.context_length_tokens,
                cand.is_final_release_export,
                cand.in_declared_phase_subset,
                m.manifest_present,
                opt_quoted(m.manifest_filename.as_deref()),
                opt_quoted(m.manifest_sha256.as_deref()),
                opt_quoted(m.branch_commit_sha.as_deref()),
                opt_quoted(m.absent_reason.as_deref()),
                cand.shard_count,
                fmt_opt_u64(cand.approx_payload_bytes),
                cand.optimizer_state_absent,
                cand.dataloader_state_absent,
                cand.post_training_absent,
                cand.inference_parity_validated,
                cand.contamination_split_leaked,
                fmt_opt_u64(cand.transfer_cost_units),
                fmt_opt_u64(cand.storage_cost_units),
                fmt_opt_u64(cand.eval_cost_units),
            )
        })
        .collect();

    let eval_arm_json = match &spec.eval_arm {
        None => "null".to_string(),
        Some(arm) => {
            let probes: Vec<String> = arm
                .probes
                .iter()
                .map(|p| {
                    format!(
                        "{{\"probe_id\":{},\"family\":{},\"target_branch\":{},\"probe_sha256\":{},\"outcome\":{},\"score_bps\":{},\"detail\":{}}}",
                        quoted(&p.probe_id),
                        quoted(&p.family),
                        quoted(&p.target_branch),
                        quoted(&p.probe_sha256),
                        quoted(p.outcome.name()),
                        fmt_opt_u64(p.score_bps),
                        opt_quoted(p.detail.as_deref()),
                    )
                })
                .collect();
            format!(
                "{{\"arm_id\":{},\"loader_qualified\":{},\"loader_identity\":{},\"probes\":[{}]}}",
                quoted(&arm.arm_id),
                arm.loader_qualified,
                quoted(&arm.loader_identity),
                probes.join(",\n"),
            )
        }
    };

    format!(
        "{{\"schema\":{},\"cohort_id\":{},\"execution_mode\":{},\"execution_enabled\":{},\"local_fetch_enabled\":{},\"weights_in_git_forbidden\":{},\"overwrite_previous_checkout_forbidden\":{},\"author_claims_non_gating\":{},\"author_withdrawn_scores_imported\":{},\"card\":{{\"hf_repo\":{},\"blog_url\":{},\"bookmark_url\":{},\"tokenizer_repo\":{},\"tokenizer_revision\":{},\"license_spdx\":{},\"serving_requirement\":{},\"author_reported_total_checkpoints\":{},\"author_reported_long_context_checkpoints\":{},\"author_reported_total_tokens_billions\":{},\"author_reported_benchmark_leakage_noted\":{}}},\"budgets\":{{\"max_cohort_snapshots\":{},\"max_total_payload_bytes\":{},\"transfer_budget_units\":{},\"storage_budget_units\":{},\"eval_budget_units\":{}}},\"known_leaked_benchmark_hashes\":[{}],\"candidates\":[{}],\"eval_arm\":{}}}\n",
        quoted(MARIN_MOCHI_INPUT_SCHEMA),
        quoted(&spec.cohort_id),
        quoted(&spec.execution_mode),
        spec.execution_enabled,
        spec.local_fetch_enabled,
        spec.weights_in_git_forbidden,
        spec.overwrite_previous_checkout_forbidden,
        spec.author_claims_non_gating,
        spec.author_withdrawn_scores_imported,
        quoted(&c.hf_repo),
        quoted(&c.blog_url),
        quoted(&c.bookmark_url),
        quoted(&c.tokenizer_repo),
        quoted(&c.tokenizer_revision),
        quoted(&c.license_spdx),
        quoted(&c.serving_requirement),
        c.author_reported_total_checkpoints,
        c.author_reported_long_context_checkpoints,
        c.author_reported_total_tokens_billions,
        c.author_reported_benchmark_leakage_noted,
        b.max_cohort_snapshots,
        b.max_total_payload_bytes,
        b.transfer_budget_units,
        b.storage_budget_units,
        b.eval_budget_units,
        leaked.join(","),
        cands.join(",\n"),
        eval_arm_json,
    )
}

pub fn marin_mochi_results_json(report: &MarinMochiImportReport) -> String {
    let c = &report.counts;
    let ps = &report.probe_summary;
    let phases: Vec<String> = report.retained_phases.iter().map(|s| quoted(s)).collect();
    let cands: Vec<String> = report
        .candidates
        .iter()
        .map(|r| {
            format!(
                "{{\"branch_name\":{},\"step\":{},\"training_phase\":{},\"context_length_tokens\":{},\"manifest_present\":{},\"manifest_sha256\":{},\"shard_count\":{},\"approx_payload_bytes\":{},\"optimizer_state_absent\":{},\"dataloader_state_absent\":{},\"post_training_absent\":{},\"inference_parity_validated\":{},\"disposition\":{},\"duplicate_of\":{}}}",
                quoted(&r.branch_name),
                r.step,
                quoted(&r.training_phase),
                r.context_length_tokens,
                r.manifest_present,
                opt_quoted(r.manifest_sha256.as_deref()),
                r.shard_count,
                fmt_opt_u64(r.approx_payload_bytes),
                r.optimizer_state_absent,
                r.dataloader_state_absent,
                r.post_training_absent,
                r.inference_parity_validated,
                quoted(r.disposition.name()),
                opt_quoted(r.duplicate_of.as_deref()),
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"cohort_id\":{},\"execution_mode\":{},\"execution_enabled\":{},\"local_fetch_enabled\":{},\"weights_downloaded\":{},\"hf_repo\":{},\"tokenizer_pin\":{},\"license_spdx\":{},\"counts\":{{\"total_candidates\":{},\"retained_in_cohort\":{},\"excluded_outside_phase_subset\":{},\"excluded_missing_manifest_pin\":{},\"excluded_unknown_cost\":{},\"quarantined_contamination_split_leak\":{},\"duplicate_snapshot\":{}}},\"retained_phases\":[{}],\"has_final_release_export\":{},\"known_payload_floor_bytes\":{},\"payload_complete_retained\":{},\"known_transfer_cost_floor_units\":{},\"known_storage_cost_floor_units\":{},\"known_eval_cost_floor_units\":{},\"any_unknown_cost_in_subset\":{},\"definite_budget_exceeded\":{},\"probe_summary\":{{\"arm_present\":{},\"loader_qualified\":{},\"total_probes\":{},\"evaluated\":{},\"failed_load\":{},\"contamination_risk_blocked\":{},\"abstained_unsupported\":{}}},\"verdict\":{},\"package_version\":{},\"source_revision\":null,\"source_revision_status\":\"not_recorded\",\"candidates\":[{}]}}\n",
        quoted(MARIN_MOCHI_REPORT_SCHEMA),
        quoted(&report.cohort_id),
        quoted(&report.execution_mode),
        report.execution_enabled,
        report.local_fetch_enabled,
        report.weights_downloaded,
        quoted(&report.hf_repo),
        quoted(&report.tokenizer_pin),
        quoted(&report.license_spdx),
        c.total_candidates,
        c.retained_in_cohort,
        c.excluded_outside_phase_subset,
        c.excluded_missing_manifest_pin,
        c.excluded_unknown_cost,
        c.quarantined_contamination_split_leak,
        c.duplicate_snapshot,
        phases.join(","),
        report.has_final_release_export,
        report.known_payload_floor_bytes,
        report.payload_complete_retained,
        report.known_transfer_cost_floor_units,
        report.known_storage_cost_floor_units,
        report.known_eval_cost_floor_units,
        report.any_unknown_cost_in_subset,
        report.definite_budget_exceeded,
        ps.arm_present,
        ps.loader_qualified,
        ps.total_probes,
        ps.evaluated,
        ps.failed_load,
        ps.contamination_risk_blocked,
        ps.abstained_unsupported,
        quoted(&report.verdict),
        quoted(env!("CARGO_PKG_VERSION")),
        cands.join(",\n"),
    )
}

pub fn marin_mochi_summary_markdown(report: &MarinMochiImportReport) -> String {
    let c = &report.counts;
    let ps = &report.probe_summary;
    let mut text = format!(
        "# Data Lab Marin Mochi intermediate-checkpoint import report (`#12`)\n\n\
         Cohort `{}` | Execution mode `{}` | Execution enabled: `{}` | Local fetch enabled: `{}` | Weights downloaded: `{}`\n\n\
         - Hugging Face repo: `{}`\n\
         - Tokenizer pin: `{}` | License: `{}`\n\
         - Retained phases: `{}` | Final release export present: `{}`\n\
         - Verdict: `{}`\n\n\
         ## Complete candidate snapshot filter conservation\n\n\
         | Total | Retained | Outside phase subset | Missing manifest pin | Unknown cost | Contamination/split leak | Duplicate |\n\
         | --- | --- | --- | --- | --- | --- | --- |\n\
         | {} | {} | {} | {} | {} | {} | {} |\n\n\
         ## Cost, payload, and optional probe accounting\n\n\
         - Known payload floor (retained): `{}` bytes (complete: `{}`)\n\
         - Known cost floors (subset): transfer `{}`, storage `{}`, eval `{}` units\n\
         - Any unknown cost in subset: `{}` | Definite budget exceeded: `{}`\n\
         - Optional probe arm present: `{}` | Loader qualified: `{}` | Probes: `{}` total (`{}` evaluated, `{}` failed_load, `{}` contamination_risk_blocked, `{}` abstained_unsupported)\n\n",
        report.cohort_id,
        report.execution_mode,
        report.execution_enabled,
        report.local_fetch_enabled,
        report.weights_downloaded,
        report.hf_repo,
        report.tokenizer_pin,
        report.license_spdx,
        report.retained_phases.join(", "),
        report.has_final_release_export,
        report.verdict,
        c.total_candidates,
        c.retained_in_cohort,
        c.excluded_outside_phase_subset,
        c.excluded_missing_manifest_pin,
        c.excluded_unknown_cost,
        c.quarantined_contamination_split_leak,
        c.duplicate_snapshot,
        report.known_payload_floor_bytes,
        report.payload_complete_retained,
        report.known_transfer_cost_floor_units,
        report.known_storage_cost_floor_units,
        report.known_eval_cost_floor_units,
        report.any_unknown_cost_in_subset,
        report.definite_budget_exceeded,
        ps.arm_present,
        ps.loader_qualified,
        ps.total_probes,
        ps.evaluated,
        ps.failed_load,
        ps.contamination_risk_blocked,
        ps.abstained_unsupported,
    );
    text.push_str(
        "Weights remain out of git and local fetching is strictly default-off without overwriting prior checkouts. Authors' missing or withdrawn benchmark scores are never imported as lab results, unknown costs are never coerced to zero, definite ceiling overflow takes precedence over incomplete cost, and the empty `COMPLETE` marker denotes artifact publication only.\n",
    );
    text
}
