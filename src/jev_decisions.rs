//! Pure, bounded importer and independent-label quality harness for the public
//! Jev 720k decision dataset (`#9`).
//!
//! Pins the X source bookmark (`https://x.com/MaziyarPanahi/status/2118418069920088298`),
//! explicitly records whether the primary dataset URL and license are located
//! (forbidding unpinned network downloads), verifies FIPS 180-4 SHA-256 digests
//! over every row payload and the ordered sample manifest, enforces undirected
//! transitive split isolation across `decision_id`, `session_id`,
//! `parent_decision_id`, and `content_sha256`, conserves 100% of candidate rows,
//! enforces `#3` cost integrity (`unknown != 0`, definite budget overflow checked
//! BEFORE `inconclusive_incomplete_cost`), and audits source labels against
//! independent labels before any learning-data-value admission.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;

use crate::json::{
    as_object, fmt_opt_u64, opt_quoted, opt_str, opt_u64, parse_json, quoted, reject_unknown_keys,
    req_array, req_bool, req_object, req_str, req_u64,
};
use crate::rsi_splits::is_sha256_hex;
use crate::sha256::sha256_hex;

pub const JEV_IMPORT_INPUT_SCHEMA: &str = "data-lab.jev-decisions-import-input.v1";
pub const JEV_IMPORT_REPORT_SCHEMA: &str = "data-lab.jev-decisions-import.v1";

pub const MAX_JEV_ROWS: usize = 256;
pub const MAX_FIELD_BYTES: usize = 256;
pub const MAX_PAYLOAD_BYTES: usize = 1_024;
pub const MAX_COST_UNITS: u64 = 10_000_000;
pub const MAX_LINEAGE_DEPTH: usize = 16;

fn bounded(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_FIELD_BYTES
}

fn bounded_payload(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_PAYLOAD_BYTES
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum JevSplit {
    Train,
    Validation,
    Test,
}

impl JevSplit {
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
            _ => Err(format!(
                "invalid split {value:?}; expected train, validation, or test"
            )),
        }
    }

    pub fn is_held_out(self) -> bool {
        self != Self::Train
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum IndependentLabelStatus {
    Agreed,
    Disagreed,
    AmbiguousAbstain,
    Unaudited,
}

impl IndependentLabelStatus {
    pub fn name(self) -> &'static str {
        match self {
            Self::Agreed => "agreed",
            Self::Disagreed => "disagreed",
            Self::AmbiguousAbstain => "ambiguous_abstain",
            Self::Unaudited => "unaudited",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "agreed" => Ok(Self::Agreed),
            "disagreed" => Ok(Self::Disagreed),
            "ambiguous_abstain" => Ok(Self::AmbiguousAbstain),
            "unaudited" => Ok(Self::Unaudited),
            _ => Err(format!(
                "invalid independent_label_status {value:?}; expected agreed, disagreed, ambiguous_abstain, or unaudited"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum JevRowDisposition {
    HeldOut,
    CrossSplitLineage,
    UnknownCost,
    DuplicateContent,
    LabelDisagreed,
    LabelAmbiguousAbstain,
    LabelUnaudited,
    AdmittedVerified,
}

impl JevRowDisposition {
    pub fn name(self) -> &'static str {
        match self {
            Self::HeldOut => "held_out",
            Self::CrossSplitLineage => "cross_split_lineage",
            Self::UnknownCost => "unknown_cost",
            Self::DuplicateContent => "duplicate_content",
            Self::LabelDisagreed => "label_disagreed",
            Self::LabelAmbiguousAbstain => "label_ambiguous_abstain",
            Self::LabelUnaudited => "label_unaudited",
            Self::AdmittedVerified => "admitted_verified",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JevSourceProvenance {
    pub source_bookmark_url: String,
    pub dataset_url_located: bool,
    pub dataset_source_url: Option<String>,
    pub dataset_revision: Option<String>,
    pub license_spdx: Option<String>,
    pub license_status: String,
    pub author_claimed_total_rows: u64,
    pub declared_manifest_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JevSampleBounds {
    pub max_sample_rows: usize,
    pub label_quality_budget_units: u64,
    pub acquisition_budget_units: u64,
    pub min_independent_agreement_bps: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JevDecisionRow {
    pub row_id: String,
    pub decision_id: String,
    pub session_id: String,
    pub parent_decision_id: Option<String>,
    pub domain: String,
    pub prompt_payload: String,
    pub source_label: String,
    pub answer_payload: String,
    pub declared_content_sha256: String,
    pub split: JevSplit,
    pub independent_label: Option<String>,
    pub independent_label_status: IndependentLabelStatus,
    pub label_cost_units: Option<u64>,
    pub acquisition_cost_units: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JevDecisionsImportSpec {
    pub cohort_id: String,
    pub execution_mode: String,
    pub execution_enabled: bool,
    pub unpinned_network_download_forbidden: bool,
    pub author_claims_non_gating: bool,
    pub provenance: JevSourceProvenance,
    pub bounds: JevSampleBounds,
    pub rows: Vec<JevDecisionRow>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JevRowReport {
    pub row_id: String,
    pub decision_id: String,
    pub session_id: String,
    pub domain: String,
    pub split: JevSplit,
    pub computed_content_sha256: String,
    pub component_id: String,
    pub disposition: JevRowDisposition,
    pub duplicate_of: Option<String>,
    pub independent_label_status: IndependentLabelStatus,
    pub label_cost_units: Option<u64>,
    pub acquisition_cost_units: Option<u64>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct JevRowCounts {
    pub total: usize,
    pub held_out: usize,
    pub cross_split_lineage: usize,
    pub unknown_cost: usize,
    pub duplicate_content: usize,
    pub label_disagreed: usize,
    pub label_ambiguous_abstain: usize,
    pub label_unaudited: usize,
    pub admitted_verified: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JevDecisionsImportReport {
    pub cohort_id: String,
    pub execution_mode: String,
    pub execution_enabled: bool,
    pub live_network_download_executed: bool,
    pub source_bookmark_url: String,
    pub dataset_url_located: bool,
    pub license_status: String,
    pub author_claimed_total_rows: u64,
    pub computed_manifest_sha256: String,
    pub counts: JevRowCounts,
    pub checked_clean_train_rows: usize,
    pub clean_train_agreement_bps: Option<u64>,
    pub clean_train_disagreement_bps: Option<u64>,
    pub known_label_cost_floor_units: u64,
    pub known_acquisition_cost_floor_units: u64,
    pub label_costs_complete_all_rows: bool,
    pub acquisition_costs_complete_all_rows: bool,
    pub any_unknown_cost_in_clean_train: bool,
    pub definite_budget_exceeded: bool,
    pub external_import_status: String,
    pub label_quality_verdict: String,
    pub rows: Vec<JevRowReport>,
}

pub fn compute_jev_row_sha256(prompt: &str, source_label: &str, answer: &str) -> String {
    let payload = format!("{prompt}\n{source_label}\n{answer}");
    sha256_hex(payload.as_bytes())
}

pub fn compute_jev_manifest_sha256(rows: &[(String, String)]) -> String {
    let mut stream = String::new();
    for (row_id, content_sha) in rows {
        let _ = writeln!(stream, "{row_id}:{content_sha}");
    }
    sha256_hex(stream.as_bytes())
}

fn dsu_root(parents: &[usize], mut idx: usize) -> usize {
    while parents[idx] != idx {
        idx = parents[idx];
    }
    idx
}

pub fn validate_jev_decisions_spec(spec: &JevDecisionsImportSpec) -> Result<String, String> {
    if !bounded(&spec.cohort_id)
        || !matches!(
            spec.execution_mode.as_str(),
            "bounded_contract_fixture" | "default_off_external_import" | "external_verified_import"
        )
    {
        return Err(
            "invalid cohort_id or execution_mode (expected bounded_contract_fixture, default_off_external_import, or external_verified_import)"
                .into(),
        );
    }
    if !spec.unpinned_network_download_forbidden {
        return Err(
            "unpinned_network_download_forbidden must be true (zero unpinned network downloads allowed)"
                .into(),
        );
    }
    if !spec.author_claims_non_gating {
        return Err(
            "author_claims_non_gating must be true (720k decision release claim is unverified and non-gating)"
                .into(),
        );
    }

    let prov = &spec.provenance;
    if !bounded(&prov.source_bookmark_url)
        || !is_sha256_hex(&prov.declared_manifest_sha256)
        || !matches!(
            prov.license_status.as_str(),
            "unverified_missing_source_link" | "pinned_admitted" | "blocked_unknown_license"
        )
    {
        return Err("invalid provenance header fields or declared_manifest_sha256".into());
    }
    if !prov.dataset_url_located {
        if prov.dataset_source_url.is_some()
            || prov.dataset_revision.is_some()
            || prov.license_spdx.is_some()
        {
            return Err(
                "dataset_source_url, dataset_revision, and license_spdx must be null when dataset_url_located=false"
                    .into(),
            );
        }
        if prov.license_status != "unverified_missing_source_link" {
            return Err(
                "license_status must be unverified_missing_source_link when dataset_url_located=false"
                    .into(),
            );
        }
    } else {
        let Some(url) = &prov.dataset_source_url else {
            return Err("dataset_source_url is required when dataset_url_located=true".into());
        };
        if !bounded(url) {
            return Err("dataset_source_url must be bounded and nonempty".into());
        }
        if let Some(rev) = &prov.dataset_revision {
            if !bounded(rev) {
                return Err("dataset_revision must be bounded and nonempty".into());
            }
        }
        if prov.license_status == "unverified_missing_source_link" {
            return Err(
                "license_status cannot be unverified_missing_source_link when dataset_url_located=true"
                    .into(),
            );
        }
        if prov.license_status == "pinned_admitted" {
            let Some(spdx) = &prov.license_spdx else {
                return Err("license_spdx is required when license_status=pinned_admitted".into());
            };
            if !bounded(spdx) {
                return Err("license_spdx must be bounded and nonempty".into());
            }
        }
    }
    if let Some(spdx) = &prov.license_spdx {
        if !bounded(spdx) {
            return Err("license_spdx must be bounded and nonempty".into());
        }
    }

    if spec.execution_enabled
        && (spec.execution_mode != "external_verified_import"
            || !prov.dataset_url_located
            || prov.license_status != "pinned_admitted")
    {
        return Err(
            "execution_enabled=true requires execution_mode=external_verified_import, dataset_url_located=true, and license_status=pinned_admitted"
                .into(),
        );
    }

    if spec.bounds.max_sample_rows == 0 || spec.bounds.max_sample_rows > MAX_JEV_ROWS {
        return Err(format!(
            "bounds.max_sample_rows must be in 1..={MAX_JEV_ROWS}"
        ));
    }
    if spec.bounds.label_quality_budget_units > MAX_COST_UNITS
        || spec.bounds.acquisition_budget_units > MAX_COST_UNITS
        || spec.bounds.min_independent_agreement_bps > 10_000
    {
        return Err("invalid budget or agreement threshold bounds".into());
    }
    if spec.rows.is_empty() || spec.rows.len() > spec.bounds.max_sample_rows {
        return Err(format!(
            "rows must contain 1..={} records",
            spec.bounds.max_sample_rows
        ));
    }

    let mut row_ids = BTreeSet::new();
    let mut parent_by_decision: BTreeMap<&str, Option<&str>> = BTreeMap::new();
    let mut manifest_pairs = Vec::with_capacity(spec.rows.len());

    for row in &spec.rows {
        if !bounded(&row.row_id)
            || !row_ids.insert(row.row_id.as_str())
            || !bounded(&row.decision_id)
            || !bounded(&row.session_id)
            || !bounded(&row.domain)
            || !bounded_payload(&row.prompt_payload)
            || !bounded(&row.source_label)
            || !bounded_payload(&row.answer_payload)
            || !is_sha256_hex(&row.declared_content_sha256)
        {
            return Err(format!("invalid or duplicate row {:?}", row.row_id));
        }
        if let Some(parent_id) = &row.parent_decision_id {
            if !bounded(parent_id) || parent_id == &row.decision_id {
                return Err(format!(
                    "row {:?} has invalid or self-referential parent_decision_id",
                    row.row_id
                ));
            }
        }
        match parent_by_decision.get(row.decision_id.as_str()) {
            None => {
                parent_by_decision
                    .insert(row.decision_id.as_str(), row.parent_decision_id.as_deref());
            }
            Some(existing) if *existing != row.parent_decision_id.as_deref() => {
                return Err(format!(
                    "conflicting parent_decision_id declarations for decision_id {:?}",
                    row.decision_id
                ));
            }
            Some(_) => {}
        }

        if row.label_cost_units.is_some_and(|c| c > MAX_COST_UNITS)
            || row
                .acquisition_cost_units
                .is_some_and(|c| c > MAX_COST_UNITS)
        {
            return Err(format!("row {:?} cost exceeds MAX_COST_UNITS", row.row_id));
        }

        match (row.independent_label_status, &row.independent_label) {
            (IndependentLabelStatus::Agreed, Some(lbl)) if lbl == &row.source_label => {}
            (IndependentLabelStatus::Agreed, _) => {
                return Err(format!(
                    "row {:?} marked agreed must carry independent_label equal to source_label",
                    row.row_id
                ));
            }
            (IndependentLabelStatus::Disagreed, Some(lbl))
                if bounded(lbl) && lbl != &row.source_label => {}
            (IndependentLabelStatus::Disagreed, _) => {
                return Err(format!(
                    "row {:?} marked disagreed must carry bounded independent_label differing from source_label",
                    row.row_id
                ));
            }
            (IndependentLabelStatus::AmbiguousAbstain, None)
            | (IndependentLabelStatus::Unaudited, None) => {}
            (status, Some(_)) => {
                return Err(format!(
                    "row {:?} with status {} must have independent_label=null",
                    row.row_id,
                    status.name()
                ));
            }
        }

        let computed =
            compute_jev_row_sha256(&row.prompt_payload, &row.source_label, &row.answer_payload);
        if computed != row.declared_content_sha256 {
            return Err(format!(
                "row {:?} SHA-256 mismatch: declared {} != computed {computed}",
                row.row_id, row.declared_content_sha256
            ));
        }
        manifest_pairs.push((row.row_id.clone(), computed));
    }

    // Check acyclic bounded decision parent chains.
    for &start_dec in parent_by_decision.keys() {
        let mut cur = start_dec;
        let mut seen = BTreeSet::new();
        seen.insert(cur);
        let mut depth = 0usize;
        while let Some(Some(parent)) = parent_by_decision.get(cur) {
            depth += 1;
            if depth > MAX_LINEAGE_DEPTH {
                return Err(format!(
                    "decision_id {start_dec:?} exceeds MAX_LINEAGE_DEPTH ({MAX_LINEAGE_DEPTH})"
                ));
            }
            if !seen.insert(*parent) {
                return Err(format!(
                    "cycle detected in parent_decision_id chain starting at {start_dec:?}"
                ));
            }
            cur = *parent;
        }
    }

    let computed_manifest = compute_jev_manifest_sha256(&manifest_pairs);
    if computed_manifest != spec.provenance.declared_manifest_sha256 {
        return Err(format!(
            "manifest SHA-256 mismatch: declared {} != computed {computed_manifest}",
            spec.provenance.declared_manifest_sha256
        ));
    }

    Ok(computed_manifest)
}

pub fn import_jev_decisions(
    spec: &JevDecisionsImportSpec,
) -> Result<JevDecisionsImportReport, String> {
    let computed_manifest_sha256 = validate_jev_decisions_spec(spec)?;
    let n = spec.rows.len();

    // Undirected transitive closure joining equal decision_id, session_id,
    // computed_content_sha256, or parent_decision_id <-> decision_id.
    let mut parents: Vec<usize> = (0..n).collect();
    for i in 0..n {
        for j in 0..i {
            let ri = &spec.rows[i];
            let rj = &spec.rows[j];
            let linked = ri.decision_id == rj.decision_id
                || ri.session_id == rj.session_id
                || ri.declared_content_sha256 == rj.declared_content_sha256
                || ri.parent_decision_id.as_deref() == Some(rj.decision_id.as_str())
                || rj.parent_decision_id.as_deref() == Some(ri.decision_id.as_str())
                || (ri.parent_decision_id.is_some()
                    && ri.parent_decision_id == rj.parent_decision_id);
            if linked {
                let a = dsu_root(&parents, i);
                let b = dsu_root(&parents, j);
                parents[a.max(b)] = a.min(b);
            }
        }
    }

    let held_out_comps: BTreeSet<usize> = spec
        .rows
        .iter()
        .enumerate()
        .filter(|(_, r)| r.split.is_held_out())
        .map(|(i, _)| dsu_root(&parents, i))
        .collect();

    let mut first_canonical_by_hash: BTreeMap<&str, String> = BTreeMap::new();
    let mut counts = JevRowCounts::default();
    let mut row_reports = Vec::with_capacity(n);

    let mut known_label_cost_floor: u64 = 0;
    let mut known_acq_cost_floor: u64 = 0;
    let mut label_costs_complete_all = true;
    let mut acq_costs_complete_all = true;
    let mut any_unknown_cost_in_clean_train = false;

    let mut checked_clean_train = 0usize;
    let mut agreed_clean_train = 0usize;
    let mut disagreed_clean_train = 0usize;

    for (i, row) in spec.rows.iter().enumerate() {
        let comp_root = dsu_root(&parents, i);
        let component_id = spec.rows[comp_root].row_id.clone();

        match row.label_cost_units {
            Some(c) => {
                known_label_cost_floor = known_label_cost_floor
                    .checked_add(c)
                    .ok_or_else(|| "label cost sum overflow".to_string())?;
            }
            None => label_costs_complete_all = false,
        }
        match row.acquisition_cost_units {
            Some(c) => {
                known_acq_cost_floor = known_acq_cost_floor
                    .checked_add(c)
                    .ok_or_else(|| "acquisition cost sum overflow".to_string())?;
            }
            None => acq_costs_complete_all = false,
        }

        let mut duplicate_of = None;
        let disposition = if row.split.is_held_out() {
            counts.held_out += 1;
            JevRowDisposition::HeldOut
        } else if held_out_comps.contains(&comp_root) {
            counts.cross_split_lineage += 1;
            JevRowDisposition::CrossSplitLineage
        } else if row.label_cost_units.is_none() || row.acquisition_cost_units.is_none() {
            any_unknown_cost_in_clean_train = true;
            counts.unknown_cost += 1;
            JevRowDisposition::UnknownCost
        } else if let Some(canon_id) =
            first_canonical_by_hash.get(row.declared_content_sha256.as_str())
        {
            duplicate_of = Some(canon_id.clone());
            counts.duplicate_content += 1;
            JevRowDisposition::DuplicateContent
        } else {
            first_canonical_by_hash
                .insert(row.declared_content_sha256.as_str(), row.row_id.clone());
            match row.independent_label_status {
                IndependentLabelStatus::Disagreed => {
                    checked_clean_train += 1;
                    disagreed_clean_train += 1;
                    counts.label_disagreed += 1;
                    JevRowDisposition::LabelDisagreed
                }
                IndependentLabelStatus::AmbiguousAbstain => {
                    checked_clean_train += 1;
                    counts.label_ambiguous_abstain += 1;
                    JevRowDisposition::LabelAmbiguousAbstain
                }
                IndependentLabelStatus::Unaudited => {
                    counts.label_unaudited += 1;
                    JevRowDisposition::LabelUnaudited
                }
                IndependentLabelStatus::Agreed => {
                    checked_clean_train += 1;
                    agreed_clean_train += 1;
                    counts.admitted_verified += 1;
                    JevRowDisposition::AdmittedVerified
                }
            }
        };

        counts.total += 1;
        row_reports.push(JevRowReport {
            row_id: row.row_id.clone(),
            decision_id: row.decision_id.clone(),
            session_id: row.session_id.clone(),
            domain: row.domain.clone(),
            split: row.split,
            computed_content_sha256: row.declared_content_sha256.clone(),
            component_id,
            disposition,
            duplicate_of,
            independent_label_status: row.independent_label_status,
            label_cost_units: row.label_cost_units,
            acquisition_cost_units: row.acquisition_cost_units,
        });
    }

    let clean_train_agreement_bps = if checked_clean_train == 0 {
        None
    } else {
        Some(((agreed_clean_train as u64) * 10_000) / (checked_clean_train as u64))
    };
    let clean_train_disagreement_bps = if checked_clean_train == 0 {
        None
    } else {
        Some(((disagreed_clean_train as u64) * 10_000) / (checked_clean_train as u64))
    };

    let definite_budget_exceeded = known_label_cost_floor > spec.bounds.label_quality_budget_units
        || known_acq_cost_floor > spec.bounds.acquisition_budget_units;

    let external_import_status = if !spec.provenance.dataset_url_located {
        "blocked_source_url_not_located".to_string()
    } else if spec.provenance.license_status != "pinned_admitted" {
        "blocked_license_not_admitted".to_string()
    } else if !spec.execution_enabled {
        "default_off_pinned_not_executed".to_string()
    } else {
        "external_verified_import_audited".to_string()
    };

    // Definite budget overflow checked BEFORE inconclusive_incomplete_cost!
    // Gate incomplete_cost on all-row cost completeness (consistent with all-row cost floors).
    let label_quality_verdict = if definite_budget_exceeded {
        "inconclusive_budget_exceeded".to_string()
    } else if !label_costs_complete_all || !acq_costs_complete_all {
        "inconclusive_incomplete_cost".to_string()
    } else if checked_clean_train == 0 {
        "inconclusive_unaudited_labels".to_string()
    } else if clean_train_agreement_bps.unwrap_or(0) < spec.bounds.min_independent_agreement_bps {
        "rejected_low_independent_label_agreement".to_string()
    } else {
        "qualified_for_downstream_learning_value_eval".to_string()
    };

    Ok(JevDecisionsImportReport {
        cohort_id: spec.cohort_id.clone(),
        execution_mode: spec.execution_mode.clone(),
        execution_enabled: spec.execution_enabled,
        live_network_download_executed: false,
        source_bookmark_url: spec.provenance.source_bookmark_url.clone(),
        dataset_url_located: spec.provenance.dataset_url_located,
        license_status: spec.provenance.license_status.clone(),
        author_claimed_total_rows: spec.provenance.author_claimed_total_rows,
        computed_manifest_sha256,
        counts,
        checked_clean_train_rows: checked_clean_train,
        clean_train_agreement_bps,
        clean_train_disagreement_bps,
        known_label_cost_floor_units: known_label_cost_floor,
        known_acquisition_cost_floor_units: known_acq_cost_floor,
        label_costs_complete_all_rows: label_costs_complete_all,
        acquisition_costs_complete_all_rows: acq_costs_complete_all,
        any_unknown_cost_in_clean_train,
        definite_budget_exceeded,
        external_import_status,
        label_quality_verdict,
        rows: row_reports,
    })
}

pub fn parse_jev_decisions_json(input: &str) -> Result<JevDecisionsImportSpec, String> {
    let root = parse_json(input)?;
    let obj = as_object(&root, "jev_decisions_import")?;
    reject_unknown_keys(
        obj,
        &[
            "schema",
            "cohort_id",
            "execution_mode",
            "execution_enabled",
            "unpinned_network_download_forbidden",
            "author_claims_non_gating",
            "provenance",
            "bounds",
            "rows",
        ],
        "jev_decisions_import",
    )?;
    let schema = req_str(obj, "schema", "jev_decisions_import")?;
    if schema != JEV_IMPORT_INPUT_SCHEMA {
        return Err(format!(
            "unsupported schema {schema:?}; expected {JEV_IMPORT_INPUT_SCHEMA:?}"
        ));
    }

    let p = req_object(obj, "provenance", "jev_decisions_import")?;
    reject_unknown_keys(
        p,
        &[
            "source_bookmark_url",
            "dataset_url_located",
            "dataset_source_url",
            "dataset_revision",
            "license_spdx",
            "license_status",
            "author_claimed_total_rows",
            "declared_manifest_sha256",
        ],
        "provenance",
    )?;
    let provenance = JevSourceProvenance {
        source_bookmark_url: req_str(p, "source_bookmark_url", "provenance")?,
        dataset_url_located: req_bool(p, "dataset_url_located", "provenance")?,
        dataset_source_url: opt_str(p, "dataset_source_url", "provenance")?,
        dataset_revision: opt_str(p, "dataset_revision", "provenance")?,
        license_spdx: opt_str(p, "license_spdx", "provenance")?,
        license_status: req_str(p, "license_status", "provenance")?,
        author_claimed_total_rows: req_u64(p, "author_claimed_total_rows", "provenance")?,
        declared_manifest_sha256: req_str(p, "declared_manifest_sha256", "provenance")?,
    };

    let b = req_object(obj, "bounds", "jev_decisions_import")?;
    reject_unknown_keys(
        b,
        &[
            "max_sample_rows",
            "label_quality_budget_units",
            "acquisition_budget_units",
            "min_independent_agreement_bps",
        ],
        "bounds",
    )?;
    let bounds = JevSampleBounds {
        max_sample_rows: usize::try_from(req_u64(b, "max_sample_rows", "bounds")?)
            .map_err(|_| "bounds.max_sample_rows overflow".to_string())?,
        label_quality_budget_units: req_u64(b, "label_quality_budget_units", "bounds")?,
        acquisition_budget_units: req_u64(b, "acquisition_budget_units", "bounds")?,
        min_independent_agreement_bps: req_u64(b, "min_independent_agreement_bps", "bounds")?,
    };

    let mut rows = Vec::new();
    for (i, rv) in req_array(obj, "rows", "jev_decisions_import")?
        .iter()
        .enumerate()
    {
        let rl = format!("rows[{i}]");
        let r = as_object(rv, &rl)?;
        reject_unknown_keys(
            r,
            &[
                "row_id",
                "decision_id",
                "session_id",
                "parent_decision_id",
                "domain",
                "prompt_payload",
                "source_label",
                "answer_payload",
                "declared_content_sha256",
                "split",
                "independent_label",
                "independent_label_status",
                "label_cost_units",
                "acquisition_cost_units",
            ],
            &rl,
        )?;
        rows.push(JevDecisionRow {
            row_id: req_str(r, "row_id", &rl)?,
            decision_id: req_str(r, "decision_id", &rl)?,
            session_id: req_str(r, "session_id", &rl)?,
            parent_decision_id: opt_str(r, "parent_decision_id", &rl)?,
            domain: req_str(r, "domain", &rl)?,
            prompt_payload: req_str(r, "prompt_payload", &rl)?,
            source_label: req_str(r, "source_label", &rl)?,
            answer_payload: req_str(r, "answer_payload", &rl)?,
            declared_content_sha256: req_str(r, "declared_content_sha256", &rl)?,
            split: JevSplit::parse(&req_str(r, "split", &rl)?)?,
            independent_label: opt_str(r, "independent_label", &rl)?,
            independent_label_status: IndependentLabelStatus::parse(&req_str(
                r,
                "independent_label_status",
                &rl,
            )?)?,
            label_cost_units: opt_u64(r, "label_cost_units", &rl)?,
            acquisition_cost_units: opt_u64(r, "acquisition_cost_units", &rl)?,
        });
    }

    Ok(JevDecisionsImportSpec {
        cohort_id: req_str(obj, "cohort_id", "jev_decisions_import")?,
        execution_mode: req_str(obj, "execution_mode", "jev_decisions_import")?,
        execution_enabled: req_bool(obj, "execution_enabled", "jev_decisions_import")?,
        unpinned_network_download_forbidden: req_bool(
            obj,
            "unpinned_network_download_forbidden",
            "jev_decisions_import",
        )?,
        author_claims_non_gating: req_bool(
            obj,
            "author_claims_non_gating",
            "jev_decisions_import",
        )?,
        provenance,
        bounds,
        rows,
    })
}

pub fn jev_decisions_input_json(spec: &JevDecisionsImportSpec) -> String {
    let p = &spec.provenance;
    let b = &spec.bounds;
    let rows_json: Vec<String> = spec
        .rows
        .iter()
        .map(|r| {
            format!(
                "{{\"row_id\":{},\"decision_id\":{},\"session_id\":{},\"parent_decision_id\":{},\"domain\":{},\"prompt_payload\":{},\"source_label\":{},\"answer_payload\":{},\"declared_content_sha256\":{},\"split\":{},\"independent_label\":{},\"independent_label_status\":{},\"label_cost_units\":{},\"acquisition_cost_units\":{}}}",
                quoted(&r.row_id),
                quoted(&r.decision_id),
                quoted(&r.session_id),
                opt_quoted(r.parent_decision_id.as_deref()),
                quoted(&r.domain),
                quoted(&r.prompt_payload),
                quoted(&r.source_label),
                quoted(&r.answer_payload),
                quoted(&r.declared_content_sha256),
                quoted(r.split.name()),
                opt_quoted(r.independent_label.as_deref()),
                quoted(r.independent_label_status.name()),
                fmt_opt_u64(r.label_cost_units),
                fmt_opt_u64(r.acquisition_cost_units),
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"cohort_id\":{},\"execution_mode\":{},\"execution_enabled\":{},\"unpinned_network_download_forbidden\":{},\"author_claims_non_gating\":{},\"provenance\":{{\"source_bookmark_url\":{},\"dataset_url_located\":{},\"dataset_source_url\":{},\"dataset_revision\":{},\"license_spdx\":{},\"license_status\":{},\"author_claimed_total_rows\":{},\"declared_manifest_sha256\":{}}},\"bounds\":{{\"max_sample_rows\":{},\"label_quality_budget_units\":{},\"acquisition_budget_units\":{},\"min_independent_agreement_bps\":{}}},\"rows\":[{}]}}\n",
        quoted(JEV_IMPORT_INPUT_SCHEMA),
        quoted(&spec.cohort_id),
        quoted(&spec.execution_mode),
        spec.execution_enabled,
        spec.unpinned_network_download_forbidden,
        spec.author_claims_non_gating,
        quoted(&p.source_bookmark_url),
        p.dataset_url_located,
        opt_quoted(p.dataset_source_url.as_deref()),
        opt_quoted(p.dataset_revision.as_deref()),
        opt_quoted(p.license_spdx.as_deref()),
        quoted(&p.license_status),
        p.author_claimed_total_rows,
        quoted(&p.declared_manifest_sha256),
        b.max_sample_rows,
        b.label_quality_budget_units,
        b.acquisition_budget_units,
        b.min_independent_agreement_bps,
        rows_json.join(",\n"),
    )
}

pub fn jev_decisions_results_json(report: &JevDecisionsImportReport) -> String {
    let c = &report.counts;
    let rows_json: Vec<String> = report
        .rows
        .iter()
        .map(|r| {
            format!(
                "{{\"row_id\":{},\"decision_id\":{},\"session_id\":{},\"domain\":{},\"split\":{},\"computed_content_sha256\":{},\"component_id\":{},\"disposition\":{},\"duplicate_of\":{},\"independent_label_status\":{},\"label_cost_units\":{},\"acquisition_cost_units\":{}}}",
                quoted(&r.row_id),
                quoted(&r.decision_id),
                quoted(&r.session_id),
                quoted(&r.domain),
                quoted(r.split.name()),
                quoted(&r.computed_content_sha256),
                quoted(&r.component_id),
                quoted(r.disposition.name()),
                opt_quoted(r.duplicate_of.as_deref()),
                quoted(r.independent_label_status.name()),
                fmt_opt_u64(r.label_cost_units),
                fmt_opt_u64(r.acquisition_cost_units),
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"cohort_id\":{},\"execution_mode\":{},\"execution_enabled\":{},\"live_network_download_executed\":{},\"source_bookmark_url\":{},\"dataset_url_located\":{},\"license_status\":{},\"author_claimed_total_rows\":{},\"computed_manifest_sha256\":{},\"counts\":{{\"total\":{},\"held_out\":{},\"cross_split_lineage\":{},\"unknown_cost\":{},\"duplicate_content\":{},\"label_disagreed\":{},\"label_ambiguous_abstain\":{},\"label_unaudited\":{},\"admitted_verified\":{}}},\"checked_clean_train_rows\":{},\"clean_train_agreement_bps\":{},\"clean_train_disagreement_bps\":{},\"known_label_cost_floor_units\":{},\"known_acquisition_cost_floor_units\":{},\"label_costs_complete_all_rows\":{},\"acquisition_costs_complete_all_rows\":{},\"any_unknown_cost_in_clean_train\":{},\"definite_budget_exceeded\":{},\"external_import_status\":{},\"label_quality_verdict\":{},\"package_version\":{},\"source_revision\":null,\"source_revision_status\":\"not_recorded\",\"rows\":[{}]}}\n",
        quoted(JEV_IMPORT_REPORT_SCHEMA),
        quoted(&report.cohort_id),
        quoted(&report.execution_mode),
        report.execution_enabled,
        report.live_network_download_executed,
        quoted(&report.source_bookmark_url),
        report.dataset_url_located,
        quoted(&report.license_status),
        report.author_claimed_total_rows,
        quoted(&report.computed_manifest_sha256),
        c.total,
        c.held_out,
        c.cross_split_lineage,
        c.unknown_cost,
        c.duplicate_content,
        c.label_disagreed,
        c.label_ambiguous_abstain,
        c.label_unaudited,
        c.admitted_verified,
        report.checked_clean_train_rows,
        fmt_opt_u64(report.clean_train_agreement_bps),
        fmt_opt_u64(report.clean_train_disagreement_bps),
        report.known_label_cost_floor_units,
        report.known_acquisition_cost_floor_units,
        report.label_costs_complete_all_rows,
        report.acquisition_costs_complete_all_rows,
        report.any_unknown_cost_in_clean_train,
        report.definite_budget_exceeded,
        quoted(&report.external_import_status),
        quoted(&report.label_quality_verdict),
        quoted(env!("CARGO_PKG_VERSION")),
        rows_json.join(",\n"),
    )
}

pub fn jev_decisions_summary_markdown(report: &JevDecisionsImportReport) -> String {
    let c = &report.counts;
    let mut text = format!(
        "# Data Lab Jev 720k decision dataset import report (`#9`)\n\n\
         Cohort `{}` | Execution mode `{}` | Execution enabled: `{}` | Live network download executed: `{}`\n\n\
         - Source bookmark: `{}`\n\
         - Dataset URL located: `{}` | License status: `{}`\n\
         - Author-claimed total rows (non-gating, unverified): `{}`\n\
         - Computed sample manifest SHA-256: `{}`\n\
         - External import readiness: `{}`\n\
         - Independent label quality verdict: `{}`\n\n\
         ## Complete row conservation\n\n\
         | Total | Held out | Cross-split lineage | Unknown cost | Duplicate | Label disagreed | Ambiguous abstain | Unaudited | Admitted verified |\n\
         | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n\
         | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n\n\
         ## Independent label audit and `#3` cost accounting\n\n\
         - Checked clean canonical train rows: `{}`\n\
         - Clean train independent agreement (bps): `{}`\n\
         - Clean train independent disagreement (bps): `{}`\n\
         - Known label cost floor: `{}` units (all rows complete: `{}`)\n\
         - Known acquisition cost floor: `{}` units (all rows complete: `{}`)\n\
         - Any unknown cost in clean train: `{}` | Definite budget exceeded: `{}`\n\n",
        report.cohort_id,
        report.execution_mode,
        report.execution_enabled,
        report.live_network_download_executed,
        report.source_bookmark_url,
        report.dataset_url_located,
        report.license_status,
        report.author_claimed_total_rows,
        report.computed_manifest_sha256,
        report.external_import_status,
        report.label_quality_verdict,
        c.total,
        c.held_out,
        c.cross_split_lineage,
        c.unknown_cost,
        c.duplicate_content,
        c.label_disagreed,
        c.label_ambiguous_abstain,
        c.label_unaudited,
        c.admitted_verified,
        report.checked_clean_train_rows,
        fmt_opt_u64(report.clean_train_agreement_bps),
        fmt_opt_u64(report.clean_train_disagreement_bps),
        report.known_label_cost_floor_units,
        report.label_costs_complete_all_rows,
        report.known_acquisition_cost_floor_units,
        report.acquisition_costs_complete_all_rows,
        report.any_unknown_cost_in_clean_train,
        report.definite_budget_exceeded,
    );
    text.push_str(
        "Unpinned network downloads are forbidden. Transitive closure joins `decision_id`, `session_id`, `parent_decision_id`, and verified SHA-256 content digests before admission so no held-out decision/session leaks into training. Unknown costs are never coerced to zero, definite budget overflow takes precedence over incomplete cost, and the empty `COMPLETE` marker denotes artifact publication only.\n",
    );
    text
}
