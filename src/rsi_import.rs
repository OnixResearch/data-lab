//! Pure, bounded RSI experience cohort importer (`#1`).
//!
//! Consumes one pinned `OnixResearch/rsi-lab @ a667d4e89f82a0af880b218bee5380abbc8aaf9e`
//! episode/manifest profile (`train/data.py` & `train/recursive_curriculum.py`),
//! verifies exact immutable byte and manifest SHA-256 digests, preserves every
//! input record without rewriting split or lineage fields, reports exact
//! owner-admitted vs adapter-admitted equivalence, and runs a local curation
//! comparison (`input-order` vs `domain-balanced`) over the exact imported cohort.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;

use crate::json::{
    as_object, fmt_opt_u64, opt_quoted, opt_str, opt_u64, parse_json, quoted, reject_unknown_keys,
    req_array, req_bool, req_object, req_str, req_u64, JsonValue,
};
use crate::rsi_splits::{is_sha256_hex, SplitRowCost};
use crate::sha256::sha256_hex;
use crate::{compare, ArmResult, Record, Scenario, Split};

pub const RSI_IMPORT_INPUT_SCHEMA: &str = "data-lab.rsi-cohort-import-input.v1";
pub const RSI_IMPORT_REPORT_SCHEMA: &str = "data-lab.rsi-cohort-import.v1";
pub const MAX_IMPORT_RECORDS: usize = 256;
pub const MAX_PAYLOAD_BYTES: usize = 2_048;
pub const MAX_GRAPH_DEPTH: usize = 16;
pub const MAX_UNSUPPORTED_FIELDS: usize = 16;
pub const MAX_EXPOSURE_ENTRIES: usize = 16;
pub const MAX_FIELD_BYTES: usize = 128;
pub const MAX_COST_UNITS: u64 = 1_000_000;
pub const MAX_BUDGET_UNITS: u64 = 1_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ExecutionMode {
    SourceInspection,
    FixtureImport,
    ExternalManifestImport,
}

impl ExecutionMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::SourceInspection => "source_inspection",
            Self::FixtureImport => "fixture_import",
            Self::ExternalManifestImport => "external_manifest_import",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "source_inspection" => Ok(Self::SourceInspection),
            "fixture_import" => Ok(Self::FixtureImport),
            "external_manifest_import" => Ok(Self::ExternalManifestImport),
            _ => Err(format!(
                "invalid execution_mode {value:?}; expected source_inspection, fixture_import, or external_manifest_import"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ImportSplit {
    Train,
    Val,
    Test,
    Lockbox,
}

impl ImportSplit {
    pub fn name(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Val => "val",
            Self::Test => "test",
            Self::Lockbox => "lockbox",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "train" => Ok(Self::Train),
            "val" => Ok(Self::Val),
            "test" => Ok(Self::Test),
            "lockbox" => Ok(Self::Lockbox),
            _ => Err(format!(
                "invalid split {value:?}; expected train, val, test, or lockbox"
            )),
        }
    }

    pub fn is_held_out(self) -> bool {
        self != Self::Train
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SourceSplitFreshness {
    Fresh,
    Inherited,
    ExposedHoldout,
}

impl SourceSplitFreshness {
    pub fn name(self) -> &'static str {
        match self {
            Self::Fresh => "fresh",
            Self::Inherited => "inherited",
            Self::ExposedHoldout => "exposed_holdout",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "fresh" => Ok(Self::Fresh),
            "inherited" => Ok(Self::Inherited),
            "exposed_holdout" => Ok(Self::ExposedHoldout),
            _ => Err(format!(
                "invalid source_split {value:?}; expected fresh, inherited, or exposed_holdout"
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RsiManifestBinding {
    pub manifest_present: bool,
    pub manifest_id: String,
    pub data_file: String,
    pub declared_data_sha256: String,
    pub manifest_sha256: String,
    pub owner_admitted_count: usize,
    pub owner_rejected_count: usize,
    pub owner_validation_passed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RsiImportRecord {
    pub record_id: String,
    pub episode_id: String,
    pub task_id: String,
    pub domain: String,
    pub parent_sha256: String,
    pub normalized_parent_sha256: String,
    pub content_payload: String,
    pub declared_content_sha256: String,
    pub split: ImportSplit,
    pub source_split: SourceSplitFreshness,
    pub exposure_history: Vec<String>,
    pub source_generator: String,
    pub label_provenance: String,
    pub owner_admitted: bool,
    pub owner_rejection_reason: Option<String>,
    pub lineage_parent_record_id: Option<String>,
    pub costs: SplitRowCost,
    pub unsupported_fields: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RsiCohortImportSpec {
    pub cohort_id: String,
    pub source_repo: String,
    pub source_revision: String,
    pub source_schema: String,
    pub execution_mode: ExecutionMode,
    pub strict_admission: bool,
    pub cost_basis: String,
    pub local_curation_budget_units: u64,
    pub manifest: RsiManifestBinding,
    pub records: Vec<RsiImportRecord>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ImportDisposition {
    HeldOutSplit,
    InheritedOrExposedHoldout,
    CrossedEpisodeIdentity,
    RenamedParentLeak,
    OwnerRejected,
    UnsupportedField,
    DuplicateContent,
    UnknownCost,
    Admitted,
}

impl ImportDisposition {
    pub fn name(self) -> &'static str {
        match self {
            Self::HeldOutSplit => "held_out_split",
            Self::InheritedOrExposedHoldout => "inherited_or_exposed_holdout",
            Self::CrossedEpisodeIdentity => "crossed_episode_identity",
            Self::RenamedParentLeak => "renamed_parent_leak",
            Self::OwnerRejected => "owner_rejected",
            Self::UnsupportedField => "unsupported_field",
            Self::DuplicateContent => "duplicate_content",
            Self::UnknownCost => "unknown_cost",
            Self::Admitted => "admitted",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportedRowReceipt {
    pub record: RsiImportRecord,
    pub computed_content_sha256: String,
    pub lineage_depth: usize,
    pub disposition: ImportDisposition,
    pub duplicate_of: Option<String>,
    pub reason_detail: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImportPopulation {
    pub total_records: usize,
    pub admitted: usize,
    pub held_out_split: usize,
    pub inherited_or_exposed_holdout: usize,
    pub crossed_episode_identity: usize,
    pub renamed_parent_leak: usize,
    pub owner_rejected: usize,
    pub unsupported_field: usize,
    pub duplicate_content: usize,
    pub unknown_cost: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnerEquivalenceReceipt {
    pub owner_declared_admitted_count: usize,
    pub owner_declared_rejected_count: usize,
    pub row_flag_owner_admitted_count: usize,
    pub adapter_admitted_count: usize,
    pub adapter_non_admitted_count: usize,
    pub exact_owner_adapter_match: bool,
    pub unsupported_field_row_count: usize,
    pub unknown_cost_row_count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalCurationReceipt {
    pub executed: bool,
    pub budget_units: u64,
    pub input_record_count: usize,
    pub arms: Vec<ArmResult>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RsiCohortImportResult {
    pub cohort_id: String,
    pub source_repo: String,
    pub source_revision: String,
    pub source_schema: String,
    pub execution_mode: ExecutionMode,
    pub strict_admission: bool,
    pub cost_basis: String,
    pub manifest: RsiManifestBinding,
    pub computed_corpus_data_sha256: String,
    pub computed_manifest_sha256: String,
    pub max_observed_lineage_depth: usize,
    pub cohort_clean: bool,
    pub population: ImportPopulation,
    pub owner_equivalence: OwnerEquivalenceReceipt,
    pub rows: Vec<ImportedRowReceipt>,
    pub local_curation: LocalCurationReceipt,
}

fn bounded(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_FIELD_BYTES
}

/// Deterministic canonical SHA-256 over the immutable record payload stream.
pub fn compute_corpus_data_sha256(records: &[RsiImportRecord]) -> String {
    let mut buf = String::new();
    for rec in records {
        writeln!(
            buf,
            "{}|{}|{}|{}|{}|{}|{}",
            rec.record_id,
            rec.episode_id,
            rec.task_id,
            rec.split.name(),
            rec.parent_sha256,
            rec.normalized_parent_sha256,
            sha256_hex(rec.content_payload.as_bytes()),
        )
        .expect("String write");
    }
    sha256_hex(buf.as_bytes())
}

/// Deterministic canonical SHA-256 over manifest metadata bindings.
pub fn compute_manifest_sha256(manifest: &RsiManifestBinding) -> String {
    let payload = format!(
        "{}|{}|{}|{}|{}|{}",
        manifest.manifest_id,
        manifest.data_file,
        manifest.declared_data_sha256,
        manifest.owner_admitted_count,
        manifest.owner_rejected_count,
        manifest.owner_validation_passed
    );
    sha256_hex(payload.as_bytes())
}

fn compute_lineage_depths(records: &[RsiImportRecord]) -> Result<Vec<usize>, String> {
    let index_by_id: BTreeMap<&str, usize> = records
        .iter()
        .enumerate()
        .map(|(i, r)| (r.record_id.as_str(), i))
        .collect();
    let mut depths = vec![0usize; records.len()];
    for (start_idx, rec) in records.iter().enumerate() {
        let mut curr = rec.lineage_parent_record_id.as_deref();
        let mut visited = BTreeSet::new();
        visited.insert(start_idx);
        let mut depth = 0usize;
        while let Some(parent_id) = curr {
            let Some(&parent_idx) = index_by_id.get(parent_id) else {
                return Err(format!(
                    "malformed lineage on record {:?}: parent record {:?} does not exist",
                    rec.record_id, parent_id
                ));
            };
            if !visited.insert(parent_idx) {
                return Err(format!(
                    "malformed lineage cycle detected starting at record {:?}",
                    rec.record_id
                ));
            }
            depth += 1;
            if depth > MAX_GRAPH_DEPTH {
                return Err(format!(
                    "lineage depth for record {:?} exceeds maximum bound ({MAX_GRAPH_DEPTH})",
                    rec.record_id
                ));
            }
            curr = records[parent_idx].lineage_parent_record_id.as_deref();
        }
        depths[start_idx] = depth;
    }
    Ok(depths)
}

pub fn validate_rsi_cohort_import(
    spec: &RsiCohortImportSpec,
) -> Result<(String, String, Vec<usize>), String> {
    if !bounded(&spec.cohort_id)
        || !bounded(&spec.source_repo)
        || !bounded(&spec.source_revision)
        || !bounded(&spec.source_schema)
        || !bounded(&spec.cost_basis)
    {
        return Err("import header fields must be non-empty and <= 128 bytes".into());
    }
    if spec.local_curation_budget_units > MAX_BUDGET_UNITS {
        return Err(format!(
            "local_curation_budget_units exceeds maximum bound ({MAX_BUDGET_UNITS})"
        ));
    }
    if spec.records.is_empty() || spec.records.len() > MAX_IMPORT_RECORDS {
        return Err(format!(
            "import cohort requires 1..={MAX_IMPORT_RECORDS} records"
        ));
    }
    if !spec.manifest.manifest_present {
        return Err("missing owner manifest binding (manifest_present=false)".into());
    }
    if !bounded(&spec.manifest.manifest_id) || !bounded(&spec.manifest.data_file) {
        return Err("manifest_id and data_file must be non-empty and <= 128 bytes".into());
    }
    if !is_sha256_hex(&spec.manifest.declared_data_sha256) {
        return Err("manifest.declared_data_sha256 must be 64 lowercase hex characters".into());
    }
    if !is_sha256_hex(&spec.manifest.manifest_sha256) {
        return Err("manifest.manifest_sha256 must be 64 lowercase hex characters".into());
    }
    if spec
        .manifest
        .owner_admitted_count
        .checked_add(spec.manifest.owner_rejected_count)
        != Some(spec.records.len())
    {
        return Err(format!(
            "manifest owner counts ({} admitted + {} rejected) do not equal corpus record count ({})",
            spec.manifest.owner_admitted_count,
            spec.manifest.owner_rejected_count,
            spec.records.len()
        ));
    }

    let mut seen_record_ids = BTreeSet::new();
    for rec in &spec.records {
        if !bounded(&rec.record_id)
            || !bounded(&rec.episode_id)
            || !bounded(&rec.task_id)
            || !bounded(&rec.domain)
            || !bounded(&rec.source_generator)
            || !bounded(&rec.label_provenance)
        {
            return Err(format!(
                "record {:?} has empty or oversized metadata field",
                rec.record_id
            ));
        }
        if !seen_record_ids.insert(rec.record_id.as_str()) {
            return Err(format!("duplicate record_id {:?}", rec.record_id));
        }
        if rec.content_payload.is_empty() || rec.content_payload.len() > MAX_PAYLOAD_BYTES {
            return Err(format!(
                "record {:?} content_payload must be 1..={MAX_PAYLOAD_BYTES} bytes",
                rec.record_id
            ));
        }
        if !is_sha256_hex(&rec.parent_sha256)
            || !is_sha256_hex(&rec.normalized_parent_sha256)
            || !is_sha256_hex(&rec.declared_content_sha256)
        {
            return Err(format!(
                "record {:?} has malformed SHA-256 lineage/content digest",
                rec.record_id
            ));
        }
        let computed = sha256_hex(rec.content_payload.as_bytes());
        if computed != rec.declared_content_sha256 {
            return Err(format!(
                "record {:?} immutable payload SHA-256 mismatch: declared {} != computed {}",
                rec.record_id, rec.declared_content_sha256, computed
            ));
        }
        if rec.exposure_history.len() > MAX_EXPOSURE_ENTRIES
            || rec.exposure_history.iter().any(|e| !bounded(e))
        {
            return Err(format!(
                "record {:?} exposure_history violates bounds",
                rec.record_id
            ));
        }
        if rec.unsupported_fields.len() > MAX_UNSUPPORTED_FIELDS
            || rec.unsupported_fields.iter().any(|f| !bounded(f))
        {
            return Err(format!(
                "record {:?} unsupported_fields violates bounds",
                rec.record_id
            ));
        }
        if let Some(reason) = &rec.owner_rejection_reason {
            if !bounded(reason) {
                return Err(format!(
                    "record {:?} owner_rejection_reason must be non-empty and <= 128 bytes",
                    rec.record_id
                ));
            }
        }
        if let Some(parent_rec) = &rec.lineage_parent_record_id {
            if !bounded(parent_rec) {
                return Err(format!(
                    "record {:?} lineage_parent_record_id violates bounds",
                    rec.record_id
                ));
            }
        }
        for cost in [
            rec.costs.generation_units,
            rec.costs.labeling_units,
            rec.costs.filtering_units,
        ]
        .into_iter()
        .flatten()
        {
            if cost > MAX_COST_UNITS {
                return Err(format!(
                    "record {:?} cost {cost} exceeds maximum ({MAX_COST_UNITS})",
                    rec.record_id
                ));
            }
        }
    }

    let computed_data_sha = compute_corpus_data_sha256(&spec.records);
    if computed_data_sha != spec.manifest.declared_data_sha256 {
        return Err(format!(
            "modified manifest/corpus detected: declared data_sha256 {} != computed {}",
            spec.manifest.declared_data_sha256, computed_data_sha
        ));
    }
    let computed_manifest_sha = compute_manifest_sha256(&spec.manifest);
    if computed_manifest_sha != spec.manifest.manifest_sha256 {
        return Err(format!(
            "modified manifest metadata detected: declared manifest_sha256 {} != computed {}",
            spec.manifest.manifest_sha256, computed_manifest_sha
        ));
    }

    let depths = compute_lineage_depths(&spec.records)?;
    Ok((computed_data_sha, computed_manifest_sha, depths))
}

fn has_holdout_exposure(history: &[String]) -> bool {
    history.iter().any(|entry| {
        entry
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|tok| {
                matches!(
                    tok.to_ascii_lowercase().as_str(),
                    "val" | "validation" | "test" | "lockbox" | "holdout" | "heldout"
                )
            })
    })
}

fn lineage_uf_root(parents: &[usize], mut idx: usize) -> usize {
    while parents[idx] != idx {
        idx = parents[idx];
    }
    idx
}

pub fn import_rsi_cohort(spec: &RsiCohortImportSpec) -> Result<RsiCohortImportResult, String> {
    let (computed_corpus_data_sha256, computed_manifest_sha256, depths) =
        validate_rsi_cohort_import(spec)?;

    if spec.strict_admission && !spec.manifest.owner_validation_passed {
        return Err("strict admission rejected cohort: owner_validation_passed=false".into());
    }

    // Detect crossed episode identities, cross-split exact content, parent/normalized-parent
    // collisions, and lineage_parent_record_id connections to held-out splits.
    let mut episode_splits: BTreeMap<&str, BTreeSet<ImportSplit>> = BTreeMap::new();
    let mut episode_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut held_out_parents: BTreeSet<&str> = BTreeSet::new();
    let mut held_out_normalized_parents: BTreeSet<&str> = BTreeSet::new();
    let mut held_out_content_hashes: BTreeSet<String> = BTreeSet::new();
    let index_by_id: BTreeMap<&str, usize> = spec
        .records
        .iter()
        .enumerate()
        .map(|(i, r)| (r.record_id.as_str(), i))
        .collect();
    let mut lineage_uf: Vec<usize> = (0..spec.records.len()).collect();

    for (idx, rec) in spec.records.iter().enumerate() {
        episode_splits
            .entry(rec.episode_id.as_str())
            .or_default()
            .insert(rec.split);
        *episode_counts.entry(rec.episode_id.as_str()).or_default() += 1;
        if rec.split.is_held_out() {
            held_out_parents.insert(rec.parent_sha256.as_str());
            held_out_normalized_parents.insert(rec.normalized_parent_sha256.as_str());
            held_out_content_hashes.insert(sha256_hex(rec.content_payload.as_bytes()));
        }
        if let Some(parent_id) = rec.lineage_parent_record_id.as_deref() {
            if let Some(&p_idx) = index_by_id.get(parent_id) {
                let ra = lineage_uf_root(&lineage_uf, idx);
                let rb = lineage_uf_root(&lineage_uf, p_idx);
                lineage_uf[ra.max(rb)] = ra.min(rb);
            }
        }
    }
    let held_out_lineage_comps: BTreeSet<usize> = spec
        .records
        .iter()
        .enumerate()
        .filter(|(_, r)| r.split.is_held_out())
        .map(|(i, _)| lineage_uf_root(&lineage_uf, i))
        .collect();

    let mut rows = Vec::with_capacity(spec.records.len());
    let mut population = ImportPopulation::default();
    let mut first_content_owner: BTreeMap<String, String> = BTreeMap::new();
    let mut row_flag_owner_admitted_count = 0usize;
    let mut unsupported_field_row_count = 0usize;
    let mut unknown_cost_row_count = 0usize;

    for (idx, rec) in spec.records.iter().enumerate() {
        let computed_content_sha256 = sha256_hex(rec.content_payload.as_bytes());
        if rec.owner_admitted {
            row_flag_owner_admitted_count += 1;
        }
        if !rec.unsupported_fields.is_empty() {
            unsupported_field_row_count += 1;
        }
        if !rec.costs.is_complete() {
            unknown_cost_row_count += 1;
        }

        let crossed_episode = episode_splits
            .get(rec.episode_id.as_str())
            .is_some_and(|s| s.len() > 1)
            || episode_counts
                .get(rec.episode_id.as_str())
                .copied()
                .unwrap_or(0)
                > 1;
        let parent_or_norm_leak = !rec.split.is_held_out()
            && (held_out_parents.contains(rec.parent_sha256.as_str())
                || held_out_normalized_parents.contains(rec.normalized_parent_sha256.as_str()));
        let exact_content_split_leak =
            !rec.split.is_held_out() && held_out_content_hashes.contains(&computed_content_sha256);
        let lineage_chain_split_leak = !rec.split.is_held_out()
            && held_out_lineage_comps.contains(&lineage_uf_root(&lineage_uf, idx));
        let renamed_parent_leak =
            parent_or_norm_leak || exact_content_split_leak || lineage_chain_split_leak;
        let inherited_or_exposed = rec.source_split != SourceSplitFreshness::Fresh
            || has_holdout_exposure(&rec.exposure_history);

        let mut duplicate_of = None;
        let (disposition, reason_detail) = if rec.split.is_held_out() {
            (
                ImportDisposition::HeldOutSplit,
                format!("split={} retained outside training pool", rec.split.name()),
            )
        } else if inherited_or_exposed {
            (
                ImportDisposition::InheritedOrExposedHoldout,
                format!(
                    "source_split={} or holdout exposure history blocks fresh admission",
                    rec.source_split.name()
                ),
            )
        } else if crossed_episode {
            (
                ImportDisposition::CrossedEpisodeIdentity,
                format!(
                    "episode_id={} crosses splits or repeats across records",
                    rec.episode_id
                ),
            )
        } else if renamed_parent_leak {
            let detail = if exact_content_split_leak {
                "exact content payload SHA-256 collides with held-out split"
            } else if lineage_chain_split_leak {
                "lineage_parent_record_id chain connects to held-out split"
            } else {
                "parent_sha256 or normalized_parent_sha256 collides with held-out split"
            };
            (ImportDisposition::RenamedParentLeak, detail.into())
        } else if !rec.owner_admitted {
            (
                ImportDisposition::OwnerRejected,
                rec.owner_rejection_reason
                    .clone()
                    .unwrap_or_else(|| "rejected by owner admission gate".into()),
            )
        } else if !rec.unsupported_fields.is_empty() {
            (
                ImportDisposition::UnsupportedField,
                format!(
                    "explicit unsupported semantics preserved without silent default: {}",
                    rec.unsupported_fields.join(", ")
                ),
            )
        } else if let Some(canonical_id) = first_content_owner.get(&computed_content_sha256) {
            duplicate_of = Some(canonical_id.clone());
            (
                ImportDisposition::DuplicateContent,
                format!("exact byte duplicate of record {canonical_id}"),
            )
        } else if rec.costs.labeling_units.is_none() {
            (
                ImportDisposition::UnknownCost,
                "labeling_units is unknown (null != 0)".into(),
            )
        } else {
            first_content_owner.insert(computed_content_sha256.clone(), rec.record_id.clone());
            (
                ImportDisposition::Admitted,
                "verified manifest/bytes, fresh lineage, owner-admitted, known labeling cost"
                    .into(),
            )
        };

        population.total_records += 1;
        match disposition {
            ImportDisposition::Admitted => population.admitted += 1,
            ImportDisposition::HeldOutSplit => population.held_out_split += 1,
            ImportDisposition::InheritedOrExposedHoldout => {
                population.inherited_or_exposed_holdout += 1
            }
            ImportDisposition::CrossedEpisodeIdentity => population.crossed_episode_identity += 1,
            ImportDisposition::RenamedParentLeak => population.renamed_parent_leak += 1,
            ImportDisposition::OwnerRejected => population.owner_rejected += 1,
            ImportDisposition::UnsupportedField => population.unsupported_field += 1,
            ImportDisposition::DuplicateContent => population.duplicate_content += 1,
            ImportDisposition::UnknownCost => population.unknown_cost += 1,
        }

        rows.push(ImportedRowReceipt {
            record: rec.clone(),
            computed_content_sha256,
            lineage_depth: depths[idx],
            disposition,
            duplicate_of,
            reason_detail,
        });
    }

    if spec.strict_admission {
        if population.inherited_or_exposed_holdout > 0 {
            return Err(format!(
                "strict admission rejected {} inherited/exposed holdout record(s)",
                population.inherited_or_exposed_holdout
            ));
        }
        if population.crossed_episode_identity > 0 {
            return Err(format!(
                "strict admission rejected {} crossed episode identity record(s)",
                population.crossed_episode_identity
            ));
        }
        if population.renamed_parent_leak > 0 {
            return Err(format!(
                "strict admission rejected {} renamed-parent leakage record(s)",
                population.renamed_parent_leak
            ));
        }
    }

    let cohort_clean = spec.manifest.owner_validation_passed
        && population.inherited_or_exposed_holdout == 0
        && population.crossed_episode_identity == 0
        && population.renamed_parent_leak == 0;

    let owner_equivalence = OwnerEquivalenceReceipt {
        owner_declared_admitted_count: spec.manifest.owner_admitted_count,
        owner_declared_rejected_count: spec.manifest.owner_rejected_count,
        row_flag_owner_admitted_count,
        adapter_admitted_count: population.admitted,
        adapter_non_admitted_count: population.total_records - population.admitted,
        exact_owner_adapter_match: spec.manifest.owner_admitted_count == population.admitted
            && row_flag_owner_admitted_count == population.admitted,
        unsupported_field_row_count,
        unknown_cost_row_count,
    };

    // Run local curation comparison over the exact imported cohort (excluding
    // owner-rejected, unsupported, and contaminated records so they can never be selected).
    let local_records: Vec<Record> = rows
        .iter()
        .filter(|r| {
            matches!(
                r.disposition,
                ImportDisposition::Admitted
                    | ImportDisposition::DuplicateContent
                    | ImportDisposition::UnknownCost
                    | ImportDisposition::HeldOutSplit
            )
        })
        .map(|r| Record {
            id: r.record.record_id.clone(),
            domain: r.record.domain.clone(),
            family: r.record.normalized_parent_sha256.clone(),
            content_key: r.computed_content_sha256.clone(),
            split: match r.record.split {
                ImportSplit::Train => Split::Train,
                ImportSplit::Val => Split::Validation,
                ImportSplit::Test | ImportSplit::Lockbox => Split::Test,
            },
            label_cost_units: r.record.costs.labeling_units,
        })
        .collect();

    let local_curation =
        if spec.execution_mode == ExecutionMode::SourceInspection || local_records.is_empty() {
            LocalCurationReceipt {
                executed: false,
                budget_units: spec.local_curation_budget_units,
                input_record_count: local_records.len(),
                arms: Vec::new(),
            }
        } else {
            let local_scenario = Scenario {
                id: spec.cohort_id.clone(),
                budget_units: spec.local_curation_budget_units,
                records: local_records.clone(),
            };
            let arms = compare(&local_scenario)?;
            LocalCurationReceipt {
                executed: true,
                budget_units: spec.local_curation_budget_units,
                input_record_count: local_records.len(),
                arms,
            }
        };

    Ok(RsiCohortImportResult {
        cohort_id: spec.cohort_id.clone(),
        source_repo: spec.source_repo.clone(),
        source_revision: spec.source_revision.clone(),
        source_schema: spec.source_schema.clone(),
        execution_mode: spec.execution_mode,
        strict_admission: spec.strict_admission,
        cost_basis: spec.cost_basis.clone(),
        manifest: spec.manifest.clone(),
        computed_corpus_data_sha256,
        computed_manifest_sha256,
        max_observed_lineage_depth: depths.into_iter().max().unwrap_or(0),
        cohort_clean,
        population,
        owner_equivalence,
        rows,
        local_curation,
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

pub fn parse_rsi_cohort_import_json(input: &str) -> Result<RsiCohortImportSpec, String> {
    let root = parse_json(input)?;
    let obj = as_object(&root, "rsi cohort import input")?;
    reject_unknown_keys(
        obj,
        &[
            "schema",
            "cohort_id",
            "source_repo",
            "source_revision",
            "source_schema",
            "execution_mode",
            "strict_admission",
            "cost_basis",
            "local_curation_budget_units",
            "manifest",
            "records",
        ],
        "rsi cohort import input",
    )?;
    let schema = req_str(obj, "schema", "rsi cohort import input")?;
    if schema != RSI_IMPORT_INPUT_SCHEMA {
        return Err(format!(
            "unsupported schema {schema:?}; expected {RSI_IMPORT_INPUT_SCHEMA:?}"
        ));
    }
    let m_obj = req_object(obj, "manifest", "rsi cohort import input")?;
    reject_unknown_keys(
        m_obj,
        &[
            "manifest_present",
            "manifest_id",
            "data_file",
            "declared_data_sha256",
            "manifest_sha256",
            "owner_admitted_count",
            "owner_rejected_count",
            "owner_validation_passed",
        ],
        "manifest",
    )?;
    let manifest = RsiManifestBinding {
        manifest_present: req_bool(m_obj, "manifest_present", "manifest")?,
        manifest_id: req_str(m_obj, "manifest_id", "manifest")?,
        data_file: req_str(m_obj, "data_file", "manifest")?,
        declared_data_sha256: req_str(m_obj, "declared_data_sha256", "manifest")?,
        manifest_sha256: req_str(m_obj, "manifest_sha256", "manifest")?,
        owner_admitted_count: usize::try_from(req_u64(m_obj, "owner_admitted_count", "manifest")?)
            .map_err(|_| "manifest.owner_admitted_count overflows usize".to_string())?,
        owner_rejected_count: usize::try_from(req_u64(m_obj, "owner_rejected_count", "manifest")?)
            .map_err(|_| "manifest.owner_rejected_count overflows usize".to_string())?,
        owner_validation_passed: req_bool(m_obj, "owner_validation_passed", "manifest")?,
    };

    let raw_records = req_array(obj, "records", "rsi cohort import input")?;
    let mut records = Vec::with_capacity(raw_records.len());
    for (idx, item) in raw_records.iter().enumerate() {
        let what = format!("records[{idx}]");
        let r = as_object(item, &what)?;
        reject_unknown_keys(
            r,
            &[
                "record_id",
                "episode_id",
                "task_id",
                "domain",
                "parent_sha256",
                "normalized_parent_sha256",
                "content_payload",
                "declared_content_sha256",
                "split",
                "source_split",
                "exposure_history",
                "source_generator",
                "label_provenance",
                "owner_admitted",
                "owner_rejection_reason",
                "lineage_parent_record_id",
                "costs",
                "unsupported_fields",
            ],
            &what,
        )?;
        let c_obj = req_object(r, "costs", &what)?;
        reject_unknown_keys(
            c_obj,
            &["generation_units", "labeling_units", "filtering_units"],
            &format!("{what}.costs"),
        )?;
        records.push(RsiImportRecord {
            record_id: req_str(r, "record_id", &what)?,
            episode_id: req_str(r, "episode_id", &what)?,
            task_id: req_str(r, "task_id", &what)?,
            domain: req_str(r, "domain", &what)?,
            parent_sha256: req_str(r, "parent_sha256", &what)?,
            normalized_parent_sha256: req_str(r, "normalized_parent_sha256", &what)?,
            content_payload: req_str(r, "content_payload", &what)?,
            declared_content_sha256: req_str(r, "declared_content_sha256", &what)?,
            split: ImportSplit::parse(&req_str(r, "split", &what)?)?,
            source_split: SourceSplitFreshness::parse(&req_str(r, "source_split", &what)?)?,
            exposure_history: parse_string_list(
                req_array(r, "exposure_history", &what)?,
                &format!("{what}.exposure_history"),
            )?,
            source_generator: req_str(r, "source_generator", &what)?,
            label_provenance: req_str(r, "label_provenance", &what)?,
            owner_admitted: req_bool(r, "owner_admitted", &what)?,
            owner_rejection_reason: opt_str(r, "owner_rejection_reason", &what)?,
            lineage_parent_record_id: opt_str(r, "lineage_parent_record_id", &what)?,
            costs: SplitRowCost {
                generation_units: opt_u64(c_obj, "generation_units", &format!("{what}.costs"))?,
                labeling_units: opt_u64(c_obj, "labeling_units", &format!("{what}.costs"))?,
                filtering_units: opt_u64(c_obj, "filtering_units", &format!("{what}.costs"))?,
            },
            unsupported_fields: parse_string_list(
                req_array(r, "unsupported_fields", &what)?,
                &format!("{what}.unsupported_fields"),
            )?,
        });
    }

    let spec = RsiCohortImportSpec {
        cohort_id: req_str(obj, "cohort_id", "rsi cohort import input")?,
        source_repo: req_str(obj, "source_repo", "rsi cohort import input")?,
        source_revision: req_str(obj, "source_revision", "rsi cohort import input")?,
        source_schema: req_str(obj, "source_schema", "rsi cohort import input")?,
        execution_mode: ExecutionMode::parse(&req_str(
            obj,
            "execution_mode",
            "rsi cohort import input",
        )?)?,
        strict_admission: req_bool(obj, "strict_admission", "rsi cohort import input")?,
        cost_basis: req_str(obj, "cost_basis", "rsi cohort import input")?,
        local_curation_budget_units: req_u64(
            obj,
            "local_curation_budget_units",
            "rsi cohort import input",
        )?,
        manifest,
        records,
    };
    validate_rsi_cohort_import(&spec)?;
    Ok(spec)
}

fn fmt_str_array(items: &[String]) -> String {
    let parts: Vec<String> = items.iter().map(|s| quoted(s)).collect();
    format!("[{}]", parts.join(","))
}

fn record_input_json(rec: &RsiImportRecord) -> String {
    format!(
        "{{\"record_id\":{},\"episode_id\":{},\"task_id\":{},\"domain\":{},\"parent_sha256\":{},\"normalized_parent_sha256\":{},\"content_payload\":{},\"declared_content_sha256\":{},\"split\":{},\"source_split\":{},\"exposure_history\":{},\"source_generator\":{},\"label_provenance\":{},\"owner_admitted\":{},\"owner_rejection_reason\":{},\"lineage_parent_record_id\":{},\"costs\":{{\"generation_units\":{},\"labeling_units\":{},\"filtering_units\":{}}},\"unsupported_fields\":{}}}",
        quoted(&rec.record_id),
        quoted(&rec.episode_id),
        quoted(&rec.task_id),
        quoted(&rec.domain),
        quoted(&rec.parent_sha256),
        quoted(&rec.normalized_parent_sha256),
        quoted(&rec.content_payload),
        quoted(&rec.declared_content_sha256),
        quoted(rec.split.name()),
        quoted(rec.source_split.name()),
        fmt_str_array(&rec.exposure_history),
        quoted(&rec.source_generator),
        quoted(&rec.label_provenance),
        rec.owner_admitted,
        opt_quoted(rec.owner_rejection_reason.as_deref()),
        opt_quoted(rec.lineage_parent_record_id.as_deref()),
        fmt_opt_u64(rec.costs.generation_units),
        fmt_opt_u64(rec.costs.labeling_units),
        fmt_opt_u64(rec.costs.filtering_units),
        fmt_str_array(&rec.unsupported_fields),
    )
}

fn manifest_json(m: &RsiManifestBinding) -> String {
    format!(
        "{{\"manifest_present\":{},\"manifest_id\":{},\"data_file\":{},\"declared_data_sha256\":{},\"manifest_sha256\":{},\"owner_admitted_count\":{},\"owner_rejected_count\":{},\"owner_validation_passed\":{}}}",
        m.manifest_present,
        quoted(&m.manifest_id),
        quoted(&m.data_file),
        quoted(&m.declared_data_sha256),
        quoted(&m.manifest_sha256),
        m.owner_admitted_count,
        m.owner_rejected_count,
        m.owner_validation_passed,
    )
}

pub fn rsi_cohort_import_input_json(spec: &RsiCohortImportSpec) -> String {
    let records: Vec<String> = spec.records.iter().map(record_input_json).collect();
    format!(
        "{{\"schema\":{},\"cohort_id\":{},\"source_repo\":{},\"source_revision\":{},\"source_schema\":{},\"execution_mode\":{},\"strict_admission\":{},\"cost_basis\":{},\"local_curation_budget_units\":{},\"manifest\":{},\"records\":[{}]}}\n",
        quoted(RSI_IMPORT_INPUT_SCHEMA),
        quoted(&spec.cohort_id),
        quoted(&spec.source_repo),
        quoted(&spec.source_revision),
        quoted(&spec.source_schema),
        quoted(spec.execution_mode.name()),
        spec.strict_admission,
        quoted(&spec.cost_basis),
        spec.local_curation_budget_units,
        manifest_json(&spec.manifest),
        records.join(",\n"),
    )
}

pub fn rsi_cohort_import_results_json(result: &RsiCohortImportResult) -> String {
    let p = &result.population;
    let eq = &result.owner_equivalence;
    let rows: Vec<String> = result
        .rows
        .iter()
        .map(|row| {
            format!(
                "{{\"record\":{},\"computed_content_sha256\":{},\"lineage_depth\":{},\"disposition\":{},\"duplicate_of\":{},\"reason_detail\":{}}}",
                record_input_json(&row.record),
                quoted(&row.computed_content_sha256),
                row.lineage_depth,
                quoted(row.disposition.name()),
                opt_quoted(row.duplicate_of.as_deref()),
                quoted(&row.reason_detail),
            )
        })
        .collect();
    let arms: Vec<String> = result
        .local_curation
        .arms
        .iter()
        .map(|arm| {
            format!(
                "{{\"policy\":{},\"selected\":{},\"eligible\":{},\"selected_domains\":{},\"eligible_domains\":{},\"charged_units\":{},\"remaining_units\":{},\"budget_excluded\":{}}}",
                quoted(arm.policy.name()),
                arm.population.selected,
                arm.eligible_records,
                arm.selected_domains,
                arm.domains.len(),
                arm.charged_units,
                arm.remaining_units,
                arm.population.budget_excluded,
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"cohort_id\":{},\"source_repo\":{},\"source_revision\":{},\"source_schema\":{},\"execution_mode\":{},\"strict_admission\":{},\"cost_basis\":{},\"package_version\":{},\"measurement_scope\":\"bounded RSI cohort import receipt and local curation comparison; import success does not establish learner improvement\",\"manifest\":{},\"computed_corpus_data_sha256\":{},\"computed_manifest_sha256\":{},\"max_observed_lineage_depth\":{},\"cohort_clean\":{},\"population\":{{\"total_records\":{},\"admitted\":{},\"held_out_split\":{},\"inherited_or_exposed_holdout\":{},\"crossed_episode_identity\":{},\"renamed_parent_leak\":{},\"owner_rejected\":{},\"unsupported_field\":{},\"duplicate_content\":{},\"unknown_cost\":{}}},\"owner_equivalence\":{{\"owner_declared_admitted_count\":{},\"owner_declared_rejected_count\":{},\"row_flag_owner_admitted_count\":{},\"adapter_admitted_count\":{},\"adapter_non_admitted_count\":{},\"exact_owner_adapter_match\":{},\"unsupported_field_row_count\":{},\"unknown_cost_row_count\":{}}},\"local_curation\":{{\"executed\":{},\"budget_units\":{},\"input_record_count\":{},\"arms\":[{}]}},\"rows\":[{}]}}\n",
        quoted(RSI_IMPORT_REPORT_SCHEMA),
        quoted(&result.cohort_id),
        quoted(&result.source_repo),
        quoted(&result.source_revision),
        quoted(&result.source_schema),
        quoted(result.execution_mode.name()),
        result.strict_admission,
        quoted(&result.cost_basis),
        quoted(env!("CARGO_PKG_VERSION")),
        manifest_json(&result.manifest),
        quoted(&result.computed_corpus_data_sha256),
        quoted(&result.computed_manifest_sha256),
        result.max_observed_lineage_depth,
        result.cohort_clean,
        p.total_records,
        p.admitted,
        p.held_out_split,
        p.inherited_or_exposed_holdout,
        p.crossed_episode_identity,
        p.renamed_parent_leak,
        p.owner_rejected,
        p.unsupported_field,
        p.duplicate_content,
        p.unknown_cost,
        eq.owner_declared_admitted_count,
        eq.owner_declared_rejected_count,
        eq.row_flag_owner_admitted_count,
        eq.adapter_admitted_count,
        eq.adapter_non_admitted_count,
        eq.exact_owner_adapter_match,
        eq.unsupported_field_row_count,
        eq.unknown_cost_row_count,
        result.local_curation.executed,
        result.local_curation.budget_units,
        result.local_curation.input_record_count,
        arms.join(",\n"),
        rows.join(",\n"),
    )
}

pub fn rsi_cohort_import_summary_markdown(result: &RsiCohortImportResult) -> String {
    let p = &result.population;
    let eq = &result.owner_equivalence;
    let mut text = format!(
        "# Data Lab bounded RSI experience cohort import receipt\n\n\
        Cohort `{}` from `{}` @ `{}` (schema `{}`; execution mode `{}`; strict admission `{}`).\n\
        Manifest `{}` (`{}`) SHA-256 verified: corpus `{}` | manifest `{}`.\n\n\
        ## Complete row conservation & admission dispositions\n\n\
        | Total | Admitted | Held-out split | Inherited/exposed | Crossed episode | Renamed-parent leak | Owner rejected | Unsupported field | Duplicate | Unknown cost |\n\
        | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n\
        | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n\n\
        ## Owner vs adapter equivalence\n\n\
        - Owner declared admitted/rejected: `{}/{}` (row-level `owner_admitted=true`: `{}`)\n\
        - Adapter admitted/non-admitted: `{}/{}`\n\
        - Exact owner-adapter match: `{}`\n\
        - Cohort clean (no crossed episodes, renamed-parent leaks, or exposed holdout): `{}`\n\
        - Rows preserving unsupported fields (explicit, never defaulted): `{}`\n\
        - Rows with unknown cost component (`null != 0`): `{}`\n\
        - Max observed lineage depth: `{}` (bound `{MAX_GRAPH_DEPTH}`)\n\n",
        result.cohort_id,
        result.source_repo,
        result.source_revision,
        result.source_schema,
        result.execution_mode.name(),
        result.strict_admission,
        result.manifest.manifest_id,
        result.manifest.data_file,
        result.computed_corpus_data_sha256,
        result.computed_manifest_sha256,
        p.total_records,
        p.admitted,
        p.held_out_split,
        p.inherited_or_exposed_holdout,
        p.crossed_episode_identity,
        p.renamed_parent_leak,
        p.owner_rejected,
        p.unsupported_field,
        p.duplicate_content,
        p.unknown_cost,
        eq.owner_declared_admitted_count,
        eq.owner_declared_rejected_count,
        eq.row_flag_owner_admitted_count,
        eq.adapter_admitted_count,
        eq.adapter_non_admitted_count,
        eq.exact_owner_adapter_match,
        result.cohort_clean,
        eq.unsupported_field_row_count,
        eq.unknown_cost_row_count,
        result.max_observed_lineage_depth,
    );

    if result.local_curation.executed {
        writeln!(
            text,
            "## Local curation comparison over exact imported cohort\n\n\
            Common labeling-unit budget: `{}` over `{}` imported candidate/held-out records.\n\n\
            | Policy | Selected/eligible | Domain coverage | Charged/budget | Budget excluded |\n\
            | --- | --- | --- | --- | --- |",
            result.local_curation.budget_units, result.local_curation.input_record_count
        )
        .expect("String write");
        for arm in &result.local_curation.arms {
            writeln!(
                text,
                "| {} | {}/{} | {}/{} | {}/{} | {} |",
                arm.policy.name(),
                arm.population.selected,
                arm.eligible_records,
                arm.selected_domains,
                arm.domains.len(),
                arm.charged_units,
                result.local_curation.budget_units,
                arm.population.budget_excluded,
            )
            .expect("String write");
        }
        text.push('\n');
    }

    text.push_str(
        "Scope note: Source inspection (`source_inspection`) is kept separate from cohort import execution (`fixture_import` / `external_manifest_import`). Original split, lineage, cost, and unsupported fields are never rewritten. Import success and local domain-coverage differences do NOT claim learner improvement or production promotion. Empty `COMPLETE` confirms artifact publication only.\n",
    );
    text
}
