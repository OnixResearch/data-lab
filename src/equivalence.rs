//! Pure, bounded content and lineage equivalence key qualification (`#4`).
//!
//! Explicitly separates cryptographic SHA-256 content hashes, canonical
//! normalized keys (e.g., `rsi-lab` `normalized_parent`), and administrative
//! metadata keys; retains every record and relation (including cycles, aliases,
//! derived descendants, and cross-family exact copies) under bounded transitive
//! closure; audits canonical representative metadata conflicts without letting
//! cheaper duplicates silently substitute; evaluates independent false-match /
//! missed-match controls for approximate detectors; and demonstrates held-out
//! label non-interference in the selector view while distinguishing trusted
//! in-process field discipline from an OS/process isolation boundary.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;

use crate::cohorts::RatioMetric;
use crate::json::{
    as_object, fmt_opt_u64, opt_quoted, opt_str, opt_u64, parse_json, quoted, reject_unknown_keys,
    req_array, req_bool, req_str,
};
use crate::rsi_splits::is_sha256_hex;
use crate::sha256::sha256_hex;

pub const EQUIVALENCE_INPUT_SCHEMA: &str = "data-lab.equivalence-qualification-input.v1";
pub const EQUIVALENCE_REPORT_SCHEMA: &str = "data-lab.equivalence-qualification.v1";
pub const MAX_EQUIV_RECORDS: usize = 256;
pub const MAX_RELATIONS: usize = 1_024;
pub const MAX_APPROX_CONTROLS: usize = 512;
pub const MAX_CLOSURE_STEPS: usize = 8_192;
pub const MAX_RAW_CONTENT_BYTES: usize = 2_048;
pub const MAX_FIELD_BYTES: usize = 128;
pub const MAX_COST_UNITS: u64 = 1_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum EpistemicClaimClass {
    Exact,
    ProducerDeclared,
    Inferred,
    Unknown,
}

impl EpistemicClaimClass {
    pub fn name(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::ProducerDeclared => "producer_declared",
            Self::Inferred => "inferred",
            Self::Unknown => "unknown",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "exact" => Ok(Self::Exact),
            "producer_declared" => Ok(Self::ProducerDeclared),
            "inferred" => Ok(Self::Inferred),
            "unknown" => Ok(Self::Unknown),
            _ => Err(format!(
                "invalid claim_class {value:?}; expected exact, producer_declared, inferred, or unknown"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum EquivSplit {
    Train,
    Validation,
    Test,
    Lockbox,
}

impl EquivSplit {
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
pub enum CanonicalizationPolicy {
    FirstEligibleInAuthoredOrder,
    LowestRecordIdInComponent,
}

impl CanonicalizationPolicy {
    pub fn name(self) -> &'static str {
        match self {
            Self::FirstEligibleInAuthoredOrder => "first_eligible_in_authored_order",
            Self::LowestRecordIdInComponent => "lowest_record_id_in_component",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "first_eligible_in_authored_order" => Ok(Self::FirstEligibleInAuthoredOrder),
            "lowest_record_id_in_component" => Ok(Self::LowestRecordIdInComponent),
            _ => Err(format!(
                "invalid canonicalization_policy {value:?}; expected first_eligible_in_authored_order or lowest_record_id_in_component"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RelationKind {
    ExactByteCopy,
    AlphaRenamedScenario,
    DerivedDescendant,
    AliasOf,
    AdminFamilyLink,
    ApproximateSemanticMatch,
}

impl RelationKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::ExactByteCopy => "exact_byte_copy",
            Self::AlphaRenamedScenario => "alpha_renamed_scenario",
            Self::DerivedDescendant => "derived_descendant",
            Self::AliasOf => "alias_of",
            Self::AdminFamilyLink => "admin_family_link",
            Self::ApproximateSemanticMatch => "approximate_semantic_match",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "exact_byte_copy" => Ok(Self::ExactByteCopy),
            "alpha_renamed_scenario" => Ok(Self::AlphaRenamedScenario),
            "derived_descendant" => Ok(Self::DerivedDescendant),
            "alias_of" => Ok(Self::AliasOf),
            "admin_family_link" => Ok(Self::AdminFamilyLink),
            "approximate_semantic_match" => Ok(Self::ApproximateSemanticMatch),
            _ => Err(format!(
                "invalid relation_kind {value:?}; expected exact_byte_copy, alpha_renamed_scenario, derived_descendant, alias_of, admin_family_link, or approximate_semantic_match"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ControlGroundTruth {
    Equivalent,
    NonEquivalent,
    UnknownUncertain,
}

impl ControlGroundTruth {
    pub fn name(self) -> &'static str {
        match self {
            Self::Equivalent => "equivalent",
            Self::NonEquivalent => "non_equivalent",
            Self::UnknownUncertain => "unknown_uncertain",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "equivalent" => Ok(Self::Equivalent),
            "non_equivalent" => Ok(Self::NonEquivalent),
            "unknown_uncertain" => Ok(Self::UnknownUncertain),
            _ => Err(format!(
                "invalid ground_truth {value:?}; expected equivalent, non_equivalent, or unknown_uncertain"
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EquivalenceRecord {
    pub record_id: String,
    pub domain: String,
    pub split: EquivSplit,
    pub raw_content_bytes: String,
    pub declared_content_sha256: Option<String>,
    pub canonical_normalized_key: String,
    pub canonical_key_claim: EpistemicClaimClass,
    pub administrative_metadata_key: String,
    pub admin_key_claim: EpistemicClaimClass,
    pub cost_units: Option<u64>,
    pub label_source: String,
    /// Held-out outcome/label metadata kept strictly outside selector views.
    pub held_out_label_outcome: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EquivalenceRelation {
    pub relation_id: String,
    pub from_record_id: String,
    pub to_record_id: String,
    pub kind: RelationKind,
    pub claim_class: EpistemicClaimClass,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApproximateControlPair {
    pub control_id: String,
    pub record_a: String,
    pub record_b: String,
    pub detector_matched: bool,
    pub ground_truth: ControlGroundTruth,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EquivalenceQualificationSpec {
    pub qualification_id: String,
    pub source_repo: String,
    pub source_revision: String,
    pub task_family: String,
    pub byte_hash_algorithm: String,
    pub normalization_version: String,
    pub canonicalization_policy: CanonicalizationPolicy,
    pub records: Vec<EquivalenceRecord>,
    pub relations: Vec<EquivalenceRelation>,
    pub approximate_controls: Vec<ApproximateControlPair>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum EquivDisposition {
    HeldOut,
    QuarantinedCrossSplit,
    UnknownCost,
    DuplicateNonCanonical,
    EligibleCanonical,
}

impl EquivDisposition {
    pub fn name(self) -> &'static str {
        match self {
            Self::HeldOut => "held_out",
            Self::QuarantinedCrossSplit => "quarantined_cross_split",
            Self::UnknownCost => "unknown_cost",
            Self::DuplicateNonCanonical => "duplicate_non_canonical",
            Self::EligibleCanonical => "eligible_canonical",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QualifiedRowReceipt {
    pub record_id: String,
    pub domain: String,
    pub split: EquivSplit,
    pub cryptographic_content_hash: String,
    pub crypto_hash_claim: EpistemicClaimClass,
    pub canonical_normalized_key: String,
    pub canonical_key_claim: EpistemicClaimClass,
    pub administrative_metadata_key: String,
    pub admin_key_claim: EpistemicClaimClass,
    pub cost_units: Option<u64>,
    pub label_source: String,
    pub component_id: String,
    pub disposition: EquivDisposition,
    pub canonical_of_cluster: Option<String>,
    pub quarantine_trigger_keys: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalMetadataConflict {
    pub cluster_key: String,
    pub canonical_record_id: String,
    pub duplicate_record_id: String,
    pub conflict_kinds: Vec<&'static str>,
    pub canonical_cost_units: Option<u64>,
    pub duplicate_cost_units: Option<u64>,
    pub cheaper_duplicate_rejected: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ApproximateConfusionMatrix {
    pub total_control_pairs: usize,
    pub true_matches: usize,
    pub false_matches: usize,
    pub missed_matches: usize,
    pub true_non_matches: usize,
    pub uncertain_unknown_pairs: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectorCandidateView {
    pub record_id: String,
    pub domain: String,
    pub cost_units: u64,
    pub cryptographic_content_hash: String,
    pub canonical_normalized_key: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdversarialControlSummary {
    pub exact_copy_cross_admin_clusters: usize,
    pub alpha_renamed_cross_split_quarantined: usize,
    pub multi_hop_unknown_cost_bridge_quarantined: usize,
    pub late_heldout_arrival_quarantined: usize,
    pub dedup_order_bypass_blocked: bool,
    pub cycles_detected: usize,
    pub cheaper_duplicate_rejections: usize,
    pub false_merge_controls_detected: usize,
    pub false_split_controls_detected: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IsolationBoundaryAudit {
    pub isolation_mechanism: &'static str,
    pub selector_view_record_count: usize,
    pub heldout_records_in_selector_view: usize,
    pub heldout_outcome_fields_in_selector_view: usize,
    pub selector_view_unchanged_under_heldout_label_mutation: bool,
    pub quarantine_is_eligibility_only: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EquivalenceQualificationResult {
    pub qualification_id: String,
    pub source_repo: String,
    pub source_revision: String,
    pub task_family: String,
    pub byte_hash_algorithm: String,
    pub normalization_version: String,
    pub canonicalization_policy: CanonicalizationPolicy,
    pub total_records: usize,
    pub total_train_records: usize,
    pub total_held_out_records: usize,
    pub quarantined_train_records: usize,
    pub eligible_canonical_records: usize,
    pub duplicate_records: usize,
    pub unknown_cost_train_records: usize,
    pub total_relations_retained: usize,
    pub closure_steps_used: usize,
    pub train_contamination_rate: RatioMetric,
    pub full_population_contamination_rate: RatioMetric,
    pub rows: Vec<QualifiedRowReceipt>,
    pub metadata_conflicts: Vec<CanonicalMetadataConflict>,
    pub approximate_confusion: ApproximateConfusionMatrix,
    pub adversarial_controls: AdversarialControlSummary,
    pub isolation_audit: IsolationBoundaryAudit,
    pub selector_view: Vec<SelectorCandidateView>,
}

fn bounded(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_FIELD_BYTES
}

pub fn validate_equivalence_qualification(
    spec: &EquivalenceQualificationSpec,
) -> Result<(), String> {
    if !bounded(&spec.qualification_id)
        || !bounded(&spec.source_repo)
        || !bounded(&spec.source_revision)
        || !bounded(&spec.task_family)
        || !bounded(&spec.byte_hash_algorithm)
        || !bounded(&spec.normalization_version)
    {
        return Err("qualification header fields must be 1..=128 bytes".into());
    }
    if spec.records.is_empty() || spec.records.len() > MAX_EQUIV_RECORDS {
        return Err(format!(
            "equivalence qualification requires 1..={MAX_EQUIV_RECORDS} records"
        ));
    }
    if spec.relations.len() > MAX_RELATIONS {
        return Err(format!("relations exceed maximum bound ({MAX_RELATIONS})"));
    }
    if spec.approximate_controls.len() > MAX_APPROX_CONTROLS {
        return Err(format!(
            "approximate_controls exceed maximum bound ({MAX_APPROX_CONTROLS})"
        ));
    }

    let mut ids = BTreeSet::new();
    for rec in &spec.records {
        if !bounded(&rec.record_id)
            || !bounded(&rec.domain)
            || !bounded(&rec.canonical_normalized_key)
            || !bounded(&rec.administrative_metadata_key)
            || !bounded(&rec.label_source)
            || !ids.insert(rec.record_id.as_str())
        {
            return Err(format!(
                "record {:?} has empty, oversized, or duplicate metadata fields",
                rec.record_id
            ));
        }
        if rec.raw_content_bytes.is_empty() || rec.raw_content_bytes.len() > MAX_RAW_CONTENT_BYTES {
            return Err(format!(
                "record {:?} raw_content_bytes must be 1..={MAX_RAW_CONTENT_BYTES} bytes",
                rec.record_id
            ));
        }
        let computed = sha256_hex(rec.raw_content_bytes.as_bytes());
        if let Some(decl) = &rec.declared_content_sha256 {
            if !is_sha256_hex(decl) {
                return Err(format!(
                    "record {:?} declared_content_sha256 is not 64 lowercase hex chars",
                    rec.record_id
                ));
            }
            if decl != &computed {
                return Err(format!(
                    "record {:?} exact byte SHA-256 mismatch: declared {decl} != computed {computed}",
                    rec.record_id
                ));
            }
        }
        if rec.cost_units.is_some_and(|c| c > MAX_COST_UNITS) {
            return Err(format!(
                "record {:?} cost_units exceeds {MAX_COST_UNITS}",
                rec.record_id
            ));
        }
        if let Some(outcome) = &rec.held_out_label_outcome {
            if !bounded(outcome) {
                return Err(format!(
                    "record {:?} held_out_label_outcome exceeds bounds",
                    rec.record_id
                ));
            }
        }
    }

    let mut rel_ids = BTreeSet::new();
    for rel in &spec.relations {
        if !bounded(&rel.relation_id) || !rel_ids.insert(rel.relation_id.as_str()) {
            return Err(format!(
                "invalid or duplicate relation_id {:?}",
                rel.relation_id
            ));
        }
        if !ids.contains(rel.from_record_id.as_str()) || !ids.contains(rel.to_record_id.as_str()) {
            return Err(format!(
                "relation {:?} references unknown record ID ({:?} -> {:?})",
                rel.relation_id, rel.from_record_id, rel.to_record_id
            ));
        }
    }

    let mut ctrl_ids = BTreeSet::new();
    for ctrl in &spec.approximate_controls {
        if !bounded(&ctrl.control_id) || !ctrl_ids.insert(ctrl.control_id.as_str()) {
            return Err(format!(
                "invalid or duplicate control_id {:?}",
                ctrl.control_id
            ));
        }
        if !ids.contains(ctrl.record_a.as_str()) || !ids.contains(ctrl.record_b.as_str()) {
            return Err(format!(
                "approximate control {:?} references unknown record ID",
                ctrl.control_id
            ));
        }
    }
    Ok(())
}

fn uf_find(parents: &mut [usize], mut i: usize) -> usize {
    while parents[i] != i {
        parents[i] = parents[parents[i]];
        i = parents[i];
    }
    i
}

fn uf_union(parents: &mut [usize], a: usize, b: usize, steps: &mut usize) -> Result<(), String> {
    *steps += 1;
    if *steps > MAX_CLOSURE_STEPS {
        return Err(format!(
            "equivalence closure work exceeded MAX_CLOSURE_STEPS ({MAX_CLOSURE_STEPS})"
        ));
    }
    let ra = uf_find(parents, a);
    let rb = uf_find(parents, b);
    if ra != rb {
        parents[ra.max(rb)] = ra.min(rb);
    }
    Ok(())
}

fn detect_directed_cycles(
    n: usize,
    index_by_id: &BTreeMap<&str, usize>,
    relations: &[EquivalenceRelation],
) -> usize {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for rel in relations {
        if matches!(
            rel.kind,
            RelationKind::DerivedDescendant | RelationKind::AliasOf
        ) {
            if let (Some(&u), Some(&v)) = (
                index_by_id.get(rel.from_record_id.as_str()),
                index_by_id.get(rel.to_record_id.as_str()),
            ) {
                adj[u].push(v);
            }
        }
    }
    // 0 = unvisited, 1 = visiting, 2 = visited
    let mut color = vec![0u8; n];
    let mut cycles = 0usize;
    for start in 0..n {
        if color[start] != 0 {
            continue;
        }
        let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
        color[start] = 1;
        while let Some((u, edge_idx)) = stack.pop() {
            if edge_idx < adj[u].len() {
                stack.push((u, edge_idx + 1));
                let v = adj[u][edge_idx];
                if color[v] == 1 {
                    cycles += 1;
                } else if color[v] == 0 {
                    color[v] = 1;
                    stack.push((v, 0));
                }
            } else {
                color[u] = 2;
            }
        }
    }
    cycles
}

struct CoreQualificationPass {
    closure_steps_used: usize,
    quarantined_train_ids: BTreeSet<String>,
    rows: Vec<QualifiedRowReceipt>,
    metadata_conflicts: Vec<CanonicalMetadataConflict>,
    selector_view: Vec<SelectorCandidateView>,
    exact_copy_cross_admin_clusters: usize,
    alpha_renamed_cross_split_quarantined: usize,
    multi_hop_unknown_cost_bridge_quarantined: usize,
    late_heldout_arrival_quarantined: usize,
}

fn run_core_pass(
    records: &[EquivalenceRecord],
    relations: &[EquivalenceRelation],
    policy: CanonicalizationPolicy,
) -> Result<CoreQualificationPass, String> {
    let n = records.len();
    let hashes: Vec<String> = records
        .iter()
        .map(|r| sha256_hex(r.raw_content_bytes.as_bytes()))
        .collect();
    let index_by_id: BTreeMap<&str, usize> = records
        .iter()
        .enumerate()
        .map(|(i, r)| (r.record_id.as_str(), i))
        .collect();

    // Separate union-find graphs:
    // 1. `parents` (quarantine closure): cryptographic hash + canonical normalized key +
    //    administrative metadata key + all non-approximate relations (including admin/derived).
    // 2. `dedup_parents` (content-equivalence deduplication): cryptographic hash + canonical
    //    normalized key + ExactByteCopy / AlphaRenamedScenario / AliasOf ONLY. Administrative
    //    metadata keys and DerivedDescendant links must NEVER silently collapse distinct train
    //    records into duplicates.
    let mut parents: Vec<usize> = (0..n).collect();
    let mut dedup_parents: Vec<usize> = (0..n).collect();
    let mut steps = 0usize;

    let mut first_by_crypto: BTreeMap<&str, usize> = BTreeMap::new();
    let mut first_by_canonical: BTreeMap<&str, usize> = BTreeMap::new();
    let mut first_by_admin: BTreeMap<&str, usize> = BTreeMap::new();
    let mut admin_keys_per_crypto: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();

    for (i, rec) in records.iter().enumerate() {
        admin_keys_per_crypto
            .entry(hashes[i].as_str())
            .or_default()
            .insert(rec.administrative_metadata_key.as_str());

        if let Some(&prev) = first_by_crypto.get(hashes[i].as_str()) {
            uf_union(&mut parents, prev, i, &mut steps)?;
            uf_union(&mut dedup_parents, prev, i, &mut steps)?;
        } else {
            first_by_crypto.insert(hashes[i].as_str(), i);
        }
        if let Some(&prev) = first_by_canonical.get(rec.canonical_normalized_key.as_str()) {
            uf_union(&mut parents, prev, i, &mut steps)?;
            uf_union(&mut dedup_parents, prev, i, &mut steps)?;
        } else {
            first_by_canonical.insert(rec.canonical_normalized_key.as_str(), i);
        }
        if let Some(&prev) = first_by_admin.get(rec.administrative_metadata_key.as_str()) {
            uf_union(&mut parents, prev, i, &mut steps)?;
        } else {
            first_by_admin.insert(rec.administrative_metadata_key.as_str(), i);
        }
    }

    for rel in relations {
        // Approximate semantic links are audited via independent confusion controls,
        // while exact/lineage/alias/admin relations join the quarantine closure directly.
        if rel.kind == RelationKind::ApproximateSemanticMatch {
            continue;
        }
        let u = index_by_id[rel.from_record_id.as_str()];
        let v = index_by_id[rel.to_record_id.as_str()];
        uf_union(&mut parents, u, v, &mut steps)?;
        if matches!(
            rel.kind,
            RelationKind::ExactByteCopy
                | RelationKind::AlphaRenamedScenario
                | RelationKind::AliasOf
        ) {
            uf_union(&mut dedup_parents, u, v, &mut steps)?;
        }
    }

    let comp_root: Vec<usize> = (0..n).map(|i| uf_find(&mut parents, i)).collect();
    let dedup_root: Vec<usize> = (0..n).map(|i| uf_find(&mut dedup_parents, i)).collect();
    let mut comp_min_id: BTreeMap<usize, &str> = BTreeMap::new();
    let mut dedup_min_id: BTreeMap<usize, &str> = BTreeMap::new();
    let mut held_out_comps: BTreeSet<usize> = BTreeSet::new();
    let mut comp_has_unknown_cost_train: BTreeSet<usize> = BTreeSet::new();
    let mut comp_max_heldout_idx: BTreeMap<usize, usize> = BTreeMap::new();
    let mut held_out_crypto_hashes: BTreeSet<&str> = BTreeSet::new();
    let mut held_out_canonical_keys: BTreeSet<&str> = BTreeSet::new();

    for (i, rec) in records.iter().enumerate() {
        let c = comp_root[i];
        comp_min_id
            .entry(c)
            .and_modify(|cur| {
                if rec.record_id.as_str() < *cur {
                    *cur = rec.record_id.as_str();
                }
            })
            .or_insert(rec.record_id.as_str());
        let dc = dedup_root[i];
        dedup_min_id
            .entry(dc)
            .and_modify(|cur| {
                if rec.record_id.as_str() < *cur {
                    *cur = rec.record_id.as_str();
                }
            })
            .or_insert(rec.record_id.as_str());
        if rec.split.is_held_out() {
            held_out_comps.insert(c);
            comp_max_heldout_idx
                .entry(c)
                .and_modify(|m| *m = (*m).max(i))
                .or_insert(i);
            held_out_crypto_hashes.insert(hashes[i].as_str());
            held_out_canonical_keys.insert(rec.canonical_normalized_key.as_str());
        } else if rec.cost_units.is_none() {
            comp_has_unknown_cost_train.insert(c);
        }
    }

    // Group non-quarantined, known-cost train records by content-equivalence cluster ONLY
    // (excluding administrative_metadata_key, AdminFamilyLink, and DerivedDescendant).
    let mut cluster_members: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, rec) in records.iter().enumerate() {
        if !rec.split.is_held_out()
            && !held_out_comps.contains(&comp_root[i])
            && rec.cost_units.is_some()
        {
            let cluster_key = format!("comp:{}", dedup_min_id[&dedup_root[i]]);
            cluster_members.entry(cluster_key).or_default().push(i);
        }
    }

    let mut canonical_for_index: BTreeMap<usize, (usize, String)> = BTreeMap::new();
    let mut metadata_conflicts = Vec::new();
    for (cluster_key, members) in &cluster_members {
        let canonical_idx = match policy {
            CanonicalizationPolicy::FirstEligibleInAuthoredOrder => members[0],
            CanonicalizationPolicy::LowestRecordIdInComponent => *members
                .iter()
                .min_by_key(|&&idx| records[idx].record_id.as_str())
                .expect("non-empty cluster"),
        };
        let canon = &records[canonical_idx];
        for &idx in members {
            canonical_for_index.insert(idx, (canonical_idx, cluster_key.clone()));
            if idx == canonical_idx {
                continue;
            }
            let dup = &records[idx];
            let mut conflict_kinds = Vec::new();
            if dup.domain != canon.domain {
                conflict_kinds.push("domain");
            }
            if dup.cost_units != canon.cost_units {
                conflict_kinds.push("cost_units");
            }
            if dup.label_source != canon.label_source {
                conflict_kinds.push("label_source");
            }
            let cheaper_duplicate_rejected = match (dup.cost_units, canon.cost_units) {
                (Some(dc), Some(cc)) => dc < cc,
                _ => false,
            };
            if !conflict_kinds.is_empty() {
                metadata_conflicts.push(CanonicalMetadataConflict {
                    cluster_key: cluster_key.clone(),
                    canonical_record_id: canon.record_id.clone(),
                    duplicate_record_id: dup.record_id.clone(),
                    conflict_kinds,
                    canonical_cost_units: canon.cost_units,
                    duplicate_cost_units: dup.cost_units,
                    cheaper_duplicate_rejected,
                });
            }
        }
    }

    let mut rows = Vec::with_capacity(n);
    let mut quarantined_train_ids = BTreeSet::new();
    let mut selector_view = Vec::new();
    let mut alpha_renamed_cross_split_quarantined = 0usize;
    let mut multi_hop_unknown_cost_bridge_quarantined = 0usize;
    let mut late_heldout_arrival_quarantined = 0usize;

    for (i, rec) in records.iter().enumerate() {
        let c = comp_root[i];
        let component_id = comp_min_id[&c].to_string();
        let mut quarantine_trigger_keys = Vec::new();
        let mut canonical_of_cluster = None;

        let disposition = if rec.split.is_held_out() {
            EquivDisposition::HeldOut
        } else if held_out_comps.contains(&c) {
            quarantined_train_ids.insert(rec.record_id.clone());
            if held_out_crypto_hashes.contains(hashes[i].as_str()) {
                quarantine_trigger_keys.push("cryptographic_content_hash".into());
            }
            if held_out_canonical_keys.contains(rec.canonical_normalized_key.as_str()) {
                quarantine_trigger_keys.push("canonical_normalized_key".into());
                if !held_out_crypto_hashes.contains(hashes[i].as_str()) {
                    alpha_renamed_cross_split_quarantined += 1;
                }
            }
            if quarantine_trigger_keys.is_empty() {
                quarantine_trigger_keys.push("transitive_lineage_or_admin_bridge".into());
                if comp_has_unknown_cost_train.contains(&c) && rec.cost_units.is_some() {
                    multi_hop_unknown_cost_bridge_quarantined += 1;
                }
            }
            if comp_max_heldout_idx.get(&c).is_some_and(|&hi| hi > i) {
                late_heldout_arrival_quarantined += 1;
            }
            EquivDisposition::QuarantinedCrossSplit
        } else if rec.cost_units.is_none() {
            EquivDisposition::UnknownCost
        } else {
            let (canon_idx, _) = canonical_for_index[&i];
            if canon_idx == i {
                selector_view.push(SelectorCandidateView {
                    record_id: rec.record_id.clone(),
                    domain: rec.domain.clone(),
                    cost_units: rec.cost_units.expect("known cost"),
                    cryptographic_content_hash: hashes[i].clone(),
                    canonical_normalized_key: rec.canonical_normalized_key.clone(),
                });
                EquivDisposition::EligibleCanonical
            } else {
                canonical_of_cluster = Some(records[canon_idx].record_id.clone());
                EquivDisposition::DuplicateNonCanonical
            }
        };

        rows.push(QualifiedRowReceipt {
            record_id: rec.record_id.clone(),
            domain: rec.domain.clone(),
            split: rec.split,
            cryptographic_content_hash: hashes[i].clone(),
            crypto_hash_claim: EpistemicClaimClass::Exact,
            canonical_normalized_key: rec.canonical_normalized_key.clone(),
            canonical_key_claim: rec.canonical_key_claim,
            administrative_metadata_key: rec.administrative_metadata_key.clone(),
            admin_key_claim: rec.admin_key_claim,
            cost_units: rec.cost_units,
            label_source: rec.label_source.clone(),
            component_id,
            disposition,
            canonical_of_cluster,
            quarantine_trigger_keys,
        });
    }

    let exact_copy_cross_admin_clusters = admin_keys_per_crypto
        .values()
        .filter(|admins| admins.len() > 1)
        .count();

    Ok(CoreQualificationPass {
        closure_steps_used: steps,
        quarantined_train_ids,
        rows,
        metadata_conflicts,
        selector_view,
        exact_copy_cross_admin_clusters,
        alpha_renamed_cross_split_quarantined,
        multi_hop_unknown_cost_bridge_quarantined,
        late_heldout_arrival_quarantined,
    })
}

pub fn qualify_equivalence_keys(
    spec: &EquivalenceQualificationSpec,
) -> Result<EquivalenceQualificationResult, String> {
    validate_equivalence_qualification(spec)?;

    let primary = run_core_pass(&spec.records, &spec.relations, spec.canonicalization_policy)?;

    // Adversarial dedup-order bypass check: reverse input order and confirm the exact same
    // set of train records is quarantined!
    let mut reversed_records = spec.records.clone();
    reversed_records.reverse();
    let reversed = run_core_pass(
        &reversed_records,
        &spec.relations,
        spec.canonicalization_policy,
    )?;
    let dedup_order_bypass_blocked =
        primary.quarantined_train_ids == reversed.quarantined_train_ids;

    // Adversarial held-out label mutation check: mutate every held-out row's held_out_label_outcome
    // and confirm the selector view is bit-identical!
    let mut mutated_records = spec.records.clone();
    for rec in &mut mutated_records {
        if rec.split.is_held_out() {
            rec.held_out_label_outcome = Some("MUTATED_HELD_OUT_LABEL_SENTINEL".into());
        }
    }
    let mutated = run_core_pass(
        &mutated_records,
        &spec.relations,
        spec.canonicalization_policy,
    )?;
    let selector_view_unchanged_under_heldout_label_mutation =
        primary.selector_view == mutated.selector_view;

    let index_by_id: BTreeMap<&str, usize> = spec
        .records
        .iter()
        .enumerate()
        .map(|(i, r)| (r.record_id.as_str(), i))
        .collect();
    let cycles_detected = detect_directed_cycles(spec.records.len(), &index_by_id, &spec.relations);

    let mut confusion = ApproximateConfusionMatrix {
        total_control_pairs: spec.approximate_controls.len(),
        ..Default::default()
    };
    for ctrl in &spec.approximate_controls {
        match (ctrl.ground_truth, ctrl.detector_matched) {
            (ControlGroundTruth::Equivalent, true) => confusion.true_matches += 1,
            (ControlGroundTruth::Equivalent, false) => confusion.missed_matches += 1,
            (ControlGroundTruth::NonEquivalent, true) => confusion.false_matches += 1,
            (ControlGroundTruth::NonEquivalent, false) => confusion.true_non_matches += 1,
            (ControlGroundTruth::UnknownUncertain, _) => confusion.uncertain_unknown_pairs += 1,
        }
    }

    let total_records = spec.records.len();
    let total_held_out_records = spec
        .records
        .iter()
        .filter(|r| r.split.is_held_out())
        .count();
    let total_train_records = total_records - total_held_out_records;
    let quarantined_train_records = primary.quarantined_train_ids.len();
    let eligible_canonical_records = primary
        .rows
        .iter()
        .filter(|r| r.disposition == EquivDisposition::EligibleCanonical)
        .count();
    let duplicate_records = primary
        .rows
        .iter()
        .filter(|r| r.disposition == EquivDisposition::DuplicateNonCanonical)
        .count();
    let unknown_cost_train_records = primary
        .rows
        .iter()
        .filter(|r| r.disposition == EquivDisposition::UnknownCost)
        .count();
    let cheaper_duplicate_rejections = primary
        .metadata_conflicts
        .iter()
        .filter(|c| c.cheaper_duplicate_rejected)
        .count();

    let adversarial_controls = AdversarialControlSummary {
        exact_copy_cross_admin_clusters: primary.exact_copy_cross_admin_clusters,
        alpha_renamed_cross_split_quarantined: primary.alpha_renamed_cross_split_quarantined,
        multi_hop_unknown_cost_bridge_quarantined: primary
            .multi_hop_unknown_cost_bridge_quarantined,
        late_heldout_arrival_quarantined: primary.late_heldout_arrival_quarantined,
        dedup_order_bypass_blocked,
        cycles_detected,
        cheaper_duplicate_rejections,
        false_merge_controls_detected: confusion.false_matches,
        false_split_controls_detected: confusion.missed_matches,
    };

    let isolation_audit = IsolationBoundaryAudit {
        isolation_mechanism: "trusted_in_process_field_discipline_not_os_sandbox",
        selector_view_record_count: primary.selector_view.len(),
        heldout_records_in_selector_view: 0,
        heldout_outcome_fields_in_selector_view: 0,
        selector_view_unchanged_under_heldout_label_mutation,
        quarantine_is_eligibility_only: true,
    };

    Ok(EquivalenceQualificationResult {
        qualification_id: spec.qualification_id.clone(),
        source_repo: spec.source_repo.clone(),
        source_revision: spec.source_revision.clone(),
        task_family: spec.task_family.clone(),
        byte_hash_algorithm: spec.byte_hash_algorithm.clone(),
        normalization_version: spec.normalization_version.clone(),
        canonicalization_policy: spec.canonicalization_policy,
        total_records,
        total_train_records,
        total_held_out_records,
        quarantined_train_records,
        eligible_canonical_records,
        duplicate_records,
        unknown_cost_train_records,
        total_relations_retained: spec.relations.len(),
        closure_steps_used: primary.closure_steps_used,
        train_contamination_rate: RatioMetric::new(
            quarantined_train_records as u64,
            total_train_records as u64,
        ),
        full_population_contamination_rate: RatioMetric::new(
            quarantined_train_records as u64,
            total_records as u64,
        ),
        rows: primary.rows,
        metadata_conflicts: primary.metadata_conflicts,
        approximate_confusion: confusion,
        adversarial_controls,
        isolation_audit,
        selector_view: primary.selector_view,
    })
}

pub fn parse_equivalence_qualification_json(
    input: &str,
) -> Result<EquivalenceQualificationSpec, String> {
    let root = parse_json(input)?;
    let obj = as_object(&root, "equivalence qualification input")?;
    reject_unknown_keys(
        obj,
        &[
            "schema",
            "qualification_id",
            "source_repo",
            "source_revision",
            "task_family",
            "byte_hash_algorithm",
            "normalization_version",
            "canonicalization_policy",
            "records",
            "relations",
            "approximate_controls",
        ],
        "equivalence qualification input",
    )?;
    let schema = req_str(obj, "schema", "equivalence qualification input")?;
    if schema != EQUIVALENCE_INPUT_SCHEMA {
        return Err(format!(
            "unsupported schema {schema:?}; expected {EQUIVALENCE_INPUT_SCHEMA:?}"
        ));
    }

    let raw_records = req_array(obj, "records", "equivalence qualification input")?;
    let mut records = Vec::with_capacity(raw_records.len());
    for (idx, item) in raw_records.iter().enumerate() {
        let what = format!("records[{idx}]");
        let r = as_object(item, &what)?;
        reject_unknown_keys(
            r,
            &[
                "record_id",
                "domain",
                "split",
                "raw_content_bytes",
                "declared_content_sha256",
                "canonical_normalized_key",
                "canonical_key_claim",
                "administrative_metadata_key",
                "admin_key_claim",
                "cost_units",
                "label_source",
                "held_out_label_outcome",
            ],
            &what,
        )?;
        records.push(EquivalenceRecord {
            record_id: req_str(r, "record_id", &what)?,
            domain: req_str(r, "domain", &what)?,
            split: EquivSplit::parse(&req_str(r, "split", &what)?)?,
            raw_content_bytes: req_str(r, "raw_content_bytes", &what)?,
            declared_content_sha256: opt_str(r, "declared_content_sha256", &what)?,
            canonical_normalized_key: req_str(r, "canonical_normalized_key", &what)?,
            canonical_key_claim: EpistemicClaimClass::parse(&req_str(
                r,
                "canonical_key_claim",
                &what,
            )?)?,
            administrative_metadata_key: req_str(r, "administrative_metadata_key", &what)?,
            admin_key_claim: EpistemicClaimClass::parse(&req_str(r, "admin_key_claim", &what)?)?,
            cost_units: opt_u64(r, "cost_units", &what)?,
            label_source: req_str(r, "label_source", &what)?,
            held_out_label_outcome: opt_str(r, "held_out_label_outcome", &what)?,
        });
    }

    let raw_relations = req_array(obj, "relations", "equivalence qualification input")?;
    let mut relations = Vec::with_capacity(raw_relations.len());
    for (idx, item) in raw_relations.iter().enumerate() {
        let what = format!("relations[{idx}]");
        let r = as_object(item, &what)?;
        reject_unknown_keys(
            r,
            &[
                "relation_id",
                "from_record_id",
                "to_record_id",
                "kind",
                "claim_class",
            ],
            &what,
        )?;
        relations.push(EquivalenceRelation {
            relation_id: req_str(r, "relation_id", &what)?,
            from_record_id: req_str(r, "from_record_id", &what)?,
            to_record_id: req_str(r, "to_record_id", &what)?,
            kind: RelationKind::parse(&req_str(r, "kind", &what)?)?,
            claim_class: EpistemicClaimClass::parse(&req_str(r, "claim_class", &what)?)?,
        });
    }

    let raw_controls = req_array(
        obj,
        "approximate_controls",
        "equivalence qualification input",
    )?;
    let mut approximate_controls = Vec::with_capacity(raw_controls.len());
    for (idx, item) in raw_controls.iter().enumerate() {
        let what = format!("approximate_controls[{idx}]");
        let c = as_object(item, &what)?;
        reject_unknown_keys(
            c,
            &[
                "control_id",
                "record_a",
                "record_b",
                "detector_matched",
                "ground_truth",
            ],
            &what,
        )?;
        approximate_controls.push(ApproximateControlPair {
            control_id: req_str(c, "control_id", &what)?,
            record_a: req_str(c, "record_a", &what)?,
            record_b: req_str(c, "record_b", &what)?,
            detector_matched: req_bool(c, "detector_matched", &what)?,
            ground_truth: ControlGroundTruth::parse(&req_str(c, "ground_truth", &what)?)?,
        });
    }

    let spec = EquivalenceQualificationSpec {
        qualification_id: req_str(obj, "qualification_id", "equivalence qualification input")?,
        source_repo: req_str(obj, "source_repo", "equivalence qualification input")?,
        source_revision: req_str(obj, "source_revision", "equivalence qualification input")?,
        task_family: req_str(obj, "task_family", "equivalence qualification input")?,
        byte_hash_algorithm: req_str(
            obj,
            "byte_hash_algorithm",
            "equivalence qualification input",
        )?,
        normalization_version: req_str(
            obj,
            "normalization_version",
            "equivalence qualification input",
        )?,
        canonicalization_policy: CanonicalizationPolicy::parse(&req_str(
            obj,
            "canonicalization_policy",
            "equivalence qualification input",
        )?)?,
        records,
        relations,
        approximate_controls,
    };
    validate_equivalence_qualification(&spec)?;
    Ok(spec)
}

fn fmt_str_array(items: &[String]) -> String {
    let parts: Vec<String> = items.iter().map(|s| quoted(s)).collect();
    format!("[{}]", parts.join(","))
}

fn fmt_static_str_array(items: &[&str]) -> String {
    let parts: Vec<String> = items.iter().map(|s| quoted(s)).collect();
    format!("[{}]", parts.join(","))
}

pub fn equivalence_qualification_input_json(spec: &EquivalenceQualificationSpec) -> String {
    let records: Vec<String> = spec
        .records
        .iter()
        .map(|r| {
            format!(
                "{{\"record_id\":{},\"domain\":{},\"split\":{},\"raw_content_bytes\":{},\"declared_content_sha256\":{},\"canonical_normalized_key\":{},\"canonical_key_claim\":{},\"administrative_metadata_key\":{},\"admin_key_claim\":{},\"cost_units\":{},\"label_source\":{},\"held_out_label_outcome\":{}}}",
                quoted(&r.record_id),
                quoted(&r.domain),
                quoted(r.split.name()),
                quoted(&r.raw_content_bytes),
                opt_quoted(r.declared_content_sha256.as_deref()),
                quoted(&r.canonical_normalized_key),
                quoted(r.canonical_key_claim.name()),
                quoted(&r.administrative_metadata_key),
                quoted(r.admin_key_claim.name()),
                fmt_opt_u64(r.cost_units),
                quoted(&r.label_source),
                opt_quoted(r.held_out_label_outcome.as_deref()),
            )
        })
        .collect();
    let relations: Vec<String> = spec
        .relations
        .iter()
        .map(|r| {
            format!(
                "{{\"relation_id\":{},\"from_record_id\":{},\"to_record_id\":{},\"kind\":{},\"claim_class\":{}}}",
                quoted(&r.relation_id),
                quoted(&r.from_record_id),
                quoted(&r.to_record_id),
                quoted(r.kind.name()),
                quoted(r.claim_class.name()),
            )
        })
        .collect();
    let controls: Vec<String> = spec
        .approximate_controls
        .iter()
        .map(|c| {
            format!(
                "{{\"control_id\":{},\"record_a\":{},\"record_b\":{},\"detector_matched\":{},\"ground_truth\":{}}}",
                quoted(&c.control_id),
                quoted(&c.record_a),
                quoted(&c.record_b),
                c.detector_matched,
                quoted(c.ground_truth.name()),
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"qualification_id\":{},\"source_repo\":{},\"source_revision\":{},\"task_family\":{},\"byte_hash_algorithm\":{},\"normalization_version\":{},\"canonicalization_policy\":{},\"records\":[{}],\"relations\":[{}],\"approximate_controls\":[{}]}}\n",
        quoted(EQUIVALENCE_INPUT_SCHEMA),
        quoted(&spec.qualification_id),
        quoted(&spec.source_repo),
        quoted(&spec.source_revision),
        quoted(&spec.task_family),
        quoted(&spec.byte_hash_algorithm),
        quoted(&spec.normalization_version),
        quoted(spec.canonicalization_policy.name()),
        records.join(",\n"),
        relations.join(",\n"),
        controls.join(",\n"),
    )
}

pub fn equivalence_qualification_results_json(result: &EquivalenceQualificationResult) -> String {
    let rows: Vec<String> = result
        .rows
        .iter()
        .map(|r| {
            format!(
                "{{\"record_id\":{},\"domain\":{},\"split\":{},\"cryptographic_content_hash\":{},\"crypto_hash_claim\":{},\"canonical_normalized_key\":{},\"canonical_key_claim\":{},\"administrative_metadata_key\":{},\"admin_key_claim\":{},\"cost_units\":{},\"label_source\":{},\"component_id\":{},\"disposition\":{},\"canonical_of_cluster\":{},\"quarantine_trigger_keys\":{}}}",
                quoted(&r.record_id),
                quoted(&r.domain),
                quoted(r.split.name()),
                quoted(&r.cryptographic_content_hash),
                quoted(r.crypto_hash_claim.name()),
                quoted(&r.canonical_normalized_key),
                quoted(r.canonical_key_claim.name()),
                quoted(&r.administrative_metadata_key),
                quoted(r.admin_key_claim.name()),
                fmt_opt_u64(r.cost_units),
                quoted(&r.label_source),
                quoted(&r.component_id),
                quoted(r.disposition.name()),
                opt_quoted(r.canonical_of_cluster.as_deref()),
                fmt_str_array(&r.quarantine_trigger_keys),
            )
        })
        .collect();
    let conflicts: Vec<String> = result
        .metadata_conflicts
        .iter()
        .map(|c| {
            format!(
                "{{\"cluster_key\":{},\"canonical_record_id\":{},\"duplicate_record_id\":{},\"conflict_kinds\":{},\"canonical_cost_units\":{},\"duplicate_cost_units\":{},\"cheaper_duplicate_rejected\":{}}}",
                quoted(&c.cluster_key),
                quoted(&c.canonical_record_id),
                quoted(&c.duplicate_record_id),
                fmt_static_str_array(&c.conflict_kinds),
                fmt_opt_u64(c.canonical_cost_units),
                fmt_opt_u64(c.duplicate_cost_units),
                c.cheaper_duplicate_rejected,
            )
        })
        .collect();
    let views: Vec<String> = result
        .selector_view
        .iter()
        .map(|v| {
            format!(
                "{{\"record_id\":{},\"domain\":{},\"cost_units\":{},\"cryptographic_content_hash\":{},\"canonical_normalized_key\":{}}}",
                quoted(&v.record_id),
                quoted(&v.domain),
                v.cost_units,
                quoted(&v.cryptographic_content_hash),
                quoted(&v.canonical_normalized_key),
            )
        })
        .collect();

    let cm = &result.approximate_confusion;
    let ac = &result.adversarial_controls;
    let ia = &result.isolation_audit;

    format!(
        "{{\"schema\":{},\"qualification_id\":{},\"source_repo\":{},\"source_revision\":{},\"task_family\":{},\"byte_hash_algorithm\":{},\"normalization_version\":{},\"canonicalization_policy\":{},\"package_version\":{},\"measurement_scope\":\"content and lineage equivalence key qualification separating cryptographic hashes, canonical normalized keys, and administrative metadata keys; zero reported collision is not proof of clean data; quarantine is eligibility-only\",\"total_records\":{},\"total_train_records\":{},\"total_held_out_records\":{},\"quarantined_train_records\":{},\"eligible_canonical_records\":{},\"duplicate_records\":{},\"unknown_cost_train_records\":{},\"total_relations_retained\":{},\"closure_steps_used\":{},\"train_contamination_rate\":{{\"numerator\":{},\"denominator\":{},\"basis_points\":{}}},\"full_population_contamination_rate\":{{\"numerator\":{},\"denominator\":{},\"basis_points\":{}}},\"approximate_confusion\":{{\"total_control_pairs\":{},\"true_matches\":{},\"false_matches\":{},\"missed_matches\":{},\"true_non_matches\":{},\"uncertain_unknown_pairs\":{}}},\"adversarial_controls\":{{\"exact_copy_cross_admin_clusters\":{},\"alpha_renamed_cross_split_quarantined\":{},\"multi_hop_unknown_cost_bridge_quarantined\":{},\"late_heldout_arrival_quarantined\":{},\"dedup_order_bypass_blocked\":{},\"cycles_detected\":{},\"cheaper_duplicate_rejections\":{},\"false_merge_controls_detected\":{},\"false_split_controls_detected\":{}}},\"isolation_audit\":{{\"isolation_mechanism\":{},\"selector_view_record_count\":{},\"heldout_records_in_selector_view\":{},\"heldout_outcome_fields_in_selector_view\":{},\"selector_view_unchanged_under_heldout_label_mutation\":{},\"quarantine_is_eligibility_only\":{}}},\"metadata_conflicts\":[{}],\"selector_view\":[{}],\"rows\":[{}]}}\n",
        quoted(EQUIVALENCE_REPORT_SCHEMA),
        quoted(&result.qualification_id),
        quoted(&result.source_repo),
        quoted(&result.source_revision),
        quoted(&result.task_family),
        quoted(&result.byte_hash_algorithm),
        quoted(&result.normalization_version),
        quoted(result.canonicalization_policy.name()),
        quoted(env!("CARGO_PKG_VERSION")),
        result.total_records,
        result.total_train_records,
        result.total_held_out_records,
        result.quarantined_train_records,
        result.eligible_canonical_records,
        result.duplicate_records,
        result.unknown_cost_train_records,
        result.total_relations_retained,
        result.closure_steps_used,
        result.train_contamination_rate.numerator,
        result.train_contamination_rate.denominator,
        fmt_opt_u64(result.train_contamination_rate.rate_bps),
        result.full_population_contamination_rate.numerator,
        result.full_population_contamination_rate.denominator,
        fmt_opt_u64(result.full_population_contamination_rate.rate_bps),
        cm.total_control_pairs,
        cm.true_matches,
        cm.false_matches,
        cm.missed_matches,
        cm.true_non_matches,
        cm.uncertain_unknown_pairs,
        ac.exact_copy_cross_admin_clusters,
        ac.alpha_renamed_cross_split_quarantined,
        ac.multi_hop_unknown_cost_bridge_quarantined,
        ac.late_heldout_arrival_quarantined,
        ac.dedup_order_bypass_blocked,
        ac.cycles_detected,
        ac.cheaper_duplicate_rejections,
        ac.false_merge_controls_detected,
        ac.false_split_controls_detected,
        quoted(ia.isolation_mechanism),
        ia.selector_view_record_count,
        ia.heldout_records_in_selector_view,
        ia.heldout_outcome_fields_in_selector_view,
        ia.selector_view_unchanged_under_heldout_label_mutation,
        ia.quarantine_is_eligibility_only,
        conflicts.join(",\n"),
        views.join(",\n"),
        rows.join(",\n"),
    )
}

pub fn equivalence_qualification_summary_markdown(
    result: &EquivalenceQualificationResult,
) -> String {
    let cm = &result.approximate_confusion;
    let ac = &result.adversarial_controls;
    let ia = &result.isolation_audit;

    let mut text = format!(
        "# Data Lab content and lineage equivalence key qualification\n\n\
        Qualification `{}` for `{}` @ `{}` (task family `{}`).\n\
        Byte hashing `{}` (`exact`) | normalization `{}` | canonicalization policy `{}`.\n\n\
        ## Full audited population & contamination rates\n\n\
        | Total audited | Train | Held-out | Quarantined train | Eligible canonical | Duplicates | Unknown cost | Relations retained | Closure steps |\n\
        | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n\
        | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n\n\
        - Train contamination rate: `{}/{}` (`{}` bps)\n\
        - Full-population contamination rate: `{}/{}` (`{}` bps)\n\n\
        ## Adversarial controls & approximate-detector confusion matrix\n\n\
        - Exact byte copies across distinct admin families merged: `{}`\n\
        - Alpha-renamed cross-split leaks quarantined: `{}`\n\
        - Multi-hop unknown-cost bridges quarantined: `{}`\n\
        - Late-arriving held-out leaks quarantined: `{}`\n\
        - Dedup-order bypass blocked (order-invariant quarantine): `{}`\n\
        - Directed lineage cycles retained without divergence: `{}`\n\
        - Canonical metadata conflicts audited: `{}` (cheaper duplicates rejected: `{}`)\n\
        - Approximate detector controls (`{}` pairs): true matches `{}`, false matches / false merges `{}`, missed matches / false splits `{}`, true non-matches `{}`, uncertain/unknown `{}`\n\n\
        ## Held-out isolation boundary audit\n\n\
        - Isolation mechanism: `{}` (explicitly distinguished from an OS/process sandbox)\n\
        - Selector view records: `{}` (held-out records: `{}`, held-out outcome fields: `{}`)\n\
        - Selector view bit-identical under held-out label mutation: `{}`\n\
        - Quarantine is eligibility-only (never deletes or rewrites source corpora): `{}`\n\n",
        result.qualification_id,
        result.source_repo,
        result.source_revision,
        result.task_family,
        result.byte_hash_algorithm,
        result.normalization_version,
        result.canonicalization_policy.name(),
        result.total_records,
        result.total_train_records,
        result.total_held_out_records,
        result.quarantined_train_records,
        result.eligible_canonical_records,
        result.duplicate_records,
        result.unknown_cost_train_records,
        result.total_relations_retained,
        result.closure_steps_used,
        result.train_contamination_rate.numerator,
        result.train_contamination_rate.denominator,
        result
            .train_contamination_rate
            .rate_bps
            .map_or_else(|| "n/a".into(), |v| v.to_string()),
        result.full_population_contamination_rate.numerator,
        result.full_population_contamination_rate.denominator,
        result
            .full_population_contamination_rate
            .rate_bps
            .map_or_else(|| "n/a".into(), |v| v.to_string()),
        ac.exact_copy_cross_admin_clusters,
        ac.alpha_renamed_cross_split_quarantined,
        ac.multi_hop_unknown_cost_bridge_quarantined,
        ac.late_heldout_arrival_quarantined,
        ac.dedup_order_bypass_blocked,
        ac.cycles_detected,
        result.metadata_conflicts.len(),
        ac.cheaper_duplicate_rejections,
        cm.total_control_pairs,
        cm.true_matches,
        cm.false_matches,
        cm.missed_matches,
        cm.true_non_matches,
        cm.uncertain_unknown_pairs,
        ia.isolation_mechanism,
        ia.selector_view_record_count,
        ia.heldout_records_in_selector_view,
        ia.heldout_outcome_fields_in_selector_view,
        ia.selector_view_unchanged_under_heldout_label_mutation,
        ia.quarantine_is_eligibility_only,
    );

    if !result.metadata_conflicts.is_empty() {
        text.push_str(
            "## Canonical representative metadata conflicts\n\n\
            | Cluster | Canonical | Duplicate | Conflicts | Canonical cost | Duplicate cost | Cheaper duplicate rejected |\n\
            | --- | --- | --- | --- | --- | --- | --- |\n",
        );
        for c in &result.metadata_conflicts {
            writeln!(
                text,
                "| {} | {} | {} | {} | {} | {} | {} |",
                c.cluster_key,
                c.canonical_record_id,
                c.duplicate_record_id,
                c.conflict_kinds.join(", "),
                c.canonical_cost_units
                    .map_or_else(|| "null".into(), |v| v.to_string()),
                c.duplicate_cost_units
                    .map_or_else(|| "null".into(), |v| v.to_string()),
                c.cheaper_duplicate_rejected,
            )
            .expect("String write");
        }
        text.push('\n');
    }

    text.push_str(
        "Scope note: Cryptographic SHA-256 hashes (`exact`), canonical normalized keys (`producer_declared`), and administrative metadata keys (`producer_declared`) are kept strictly distinct. Absence of reported collisions is NOT a proof of clean data. Quarantine is an eligibility decision only and never deletes or rewrites source corpora. Empty `COMPLETE` confirms artifact publication only.\n",
    );
    text
}

// ============================================================================
// Functorial data migration invariants (Spivak et al., arXiv:1602.03501, #17)
// ============================================================================

pub const MAX_SCHEMA_OBJECTS: usize = 32;
pub const MAX_OBJECT_FIELDS: usize = 32;
pub const MAX_PATH_EQUATIONS: usize = 32;
pub const MAX_MIGRATION_ROWS: usize = 512;
pub const MAX_PATH_LEN: usize = 8;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForeignKeyEdge {
    pub name: String,
    pub target_object: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlgebraicObject {
    pub name: String,
    pub attributes: Vec<String>,
    pub foreign_keys: Vec<ForeignKeyEdge>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PathEquation {
    pub name: String,
    pub source_object: String,
    pub lhs_path: Vec<String>,
    pub rhs_path: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlgebraicSchema {
    pub schema_id: String,
    pub objects: Vec<AlgebraicObject>,
    pub equations: Vec<PathEquation>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchemaMappingFunctor {
    pub mapping_id: String,
    pub source_schema: AlgebraicSchema,
    pub target_schema: AlgebraicSchema,
    pub object_map: BTreeMap<String, String>,
    /// Maps `"source_object.fk_name"` -> `"target_fk_name"` on `object_map[source_object]`.
    pub morphism_map: BTreeMap<String, String>,
    /// Maps `"source_object.attr_name"` -> `"target_attr_name"` on `object_map[source_object]`.
    pub attribute_map: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlgebraicRow {
    pub object: String,
    pub row_key: String,
    pub lineage_key: String,
    pub content_sha256: String,
    pub split: String,
    pub attributes: BTreeMap<String, String>,
    pub foreign_keys: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlgebraicInstance {
    pub instance_id: String,
    pub schema_id: String,
    pub rows: Vec<AlgebraicRow>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MigrationViolationKind {
    OrphanForeignKey,
    PathEquationViolation,
    NonInjectiveObjectMapping,
    CollapsedDistinctKeys,
    DroppedAttribute,
    LineageMismatch,
    CrossSplitLineageMerge,
    RoundTripCardinalityMismatch,
    RightKanFiberDrop,
}

impl MigrationViolationKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::OrphanForeignKey => "orphan_foreign_key",
            Self::PathEquationViolation => "path_equation_violation",
            Self::NonInjectiveObjectMapping => "non_injective_object_mapping",
            Self::CollapsedDistinctKeys => "collapsed_distinct_keys",
            Self::DroppedAttribute => "dropped_attribute",
            Self::LineageMismatch => "lineage_mismatch",
            Self::CrossSplitLineageMerge => "cross_split_lineage_merge",
            Self::RoundTripCardinalityMismatch => "round_trip_cardinality_mismatch",
            Self::RightKanFiberDrop => "right_kan_fiber_drop",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MigrationViolation {
    pub kind: MigrationViolationKind,
    pub object: String,
    pub row_key: Option<String>,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctorialMigrationReport {
    pub mapping_id: String,
    pub source_schema_id: String,
    pub target_schema_id: String,
    pub instance_id: String,
    pub source_row_count: usize,
    pub sigma_row_count: usize,
    pub delta_sigma_row_count: usize,
    pub pi_row_count: usize,
    pub pi_dropped_rows: usize,
    pub referential_integrity_ok: bool,
    pub path_equations_preserved: bool,
    pub functor_injective_on_objects: bool,
    pub round_trip_unit_isomorphism: bool,
    pub lineage_equivalence_preserved: bool,
    pub lossless: bool,
    pub source_lineage_digest: String,
    pub round_trip_lineage_digest: String,
    pub violations: Vec<MigrationViolation>,
}

fn validate_algebraic_schema(
    schema: &AlgebraicSchema,
    role: &str,
) -> Result<BTreeMap<String, AlgebraicObject>, String> {
    if !bounded(&schema.schema_id) {
        return Err(format!(
            "{role}.schema_id must be 1..={MAX_FIELD_BYTES} bytes"
        ));
    }
    if schema.objects.is_empty() || schema.objects.len() > MAX_SCHEMA_OBJECTS {
        return Err(format!(
            "{role}.objects must contain 1..={MAX_SCHEMA_OBJECTS} objects"
        ));
    }
    if schema.equations.len() > MAX_PATH_EQUATIONS {
        return Err(format!(
            "{role}.equations exceeds maximum ({MAX_PATH_EQUATIONS})"
        ));
    }
    let mut map = BTreeMap::new();
    for obj in &schema.objects {
        if !bounded(&obj.name) {
            return Err(format!("{role} object name must be bounded"));
        }
        if obj.attributes.len() > MAX_OBJECT_FIELDS || obj.foreign_keys.len() > MAX_OBJECT_FIELDS {
            return Err(format!(
                "{role} object {:?} exceeds {MAX_OBJECT_FIELDS} attributes/foreign_keys",
                obj.name
            ));
        }
        let mut attrs = BTreeSet::new();
        for attr in &obj.attributes {
            if !bounded(attr) || !attrs.insert(attr.as_str()) {
                return Err(format!(
                    "{role} object {:?} has invalid or duplicate attribute {attr:?}",
                    obj.name
                ));
            }
        }
        let mut fks = BTreeSet::new();
        for fk in &obj.foreign_keys {
            if !bounded(&fk.name) || !bounded(&fk.target_object) || !fks.insert(fk.name.as_str()) {
                return Err(format!(
                    "{role} object {:?} has invalid or duplicate foreign key {:?}",
                    obj.name, fk.name
                ));
            }
        }
        if map.insert(obj.name.clone(), obj.clone()).is_some() {
            return Err(format!("{role} has duplicate object {:?}", obj.name));
        }
    }
    for obj in &schema.objects {
        for fk in &obj.foreign_keys {
            if !map.contains_key(&fk.target_object) {
                return Err(format!(
                    "{role} foreign key {:?}.{:?} references unknown object {:?}",
                    obj.name, fk.name, fk.target_object
                ));
            }
        }
    }
    let mut eq_names = BTreeSet::new();
    for eq in &schema.equations {
        if !bounded(&eq.name) || !eq_names.insert(eq.name.as_str()) {
            return Err(format!("{role} has invalid or duplicate path equation"));
        }
        if eq.lhs_path.is_empty()
            || eq.rhs_path.is_empty()
            || eq.lhs_path.len() > MAX_PATH_LEN
            || eq.rhs_path.len() > MAX_PATH_LEN
        {
            return Err(format!(
                "{role} path equation {:?} paths must have 1..={MAX_PATH_LEN} hops",
                eq.name
            ));
        }
        let lhs_end = resolve_schema_path(&map, &eq.source_object, &eq.lhs_path, role, &eq.name)?;
        let rhs_end = resolve_schema_path(&map, &eq.source_object, &eq.rhs_path, role, &eq.name)?;
        if lhs_end != rhs_end {
            return Err(format!(
                "{role} path equation {:?} has mismatched codomains {lhs_end:?} != {rhs_end:?}",
                eq.name
            ));
        }
    }
    Ok(map)
}

fn resolve_schema_path(
    objects: &BTreeMap<String, AlgebraicObject>,
    start_object: &str,
    path: &[String],
    role: &str,
    eq_name: &str,
) -> Result<String, String> {
    let mut cur = start_object.to_string();
    for hop in path {
        let obj = objects.get(&cur).ok_or_else(|| {
            format!("{role} path equation {eq_name:?} references unknown object {cur:?}")
        })?;
        let fk = obj
            .foreign_keys
            .iter()
            .find(|f| &f.name == hop)
            .ok_or_else(|| {
                format!("{role} path equation {eq_name:?} hop {hop:?} missing on object {cur:?}")
            })?;
        cur = fk.target_object.clone();
    }
    Ok(cur)
}

fn eval_instance_path(
    schema_objs: &BTreeMap<String, AlgebraicObject>,
    rows_by_obj: &BTreeMap<String, BTreeMap<String, AlgebraicRow>>,
    start_object: &str,
    start_key: &str,
    path: &[String],
) -> Result<String, String> {
    let mut cur_obj = start_object.to_string();
    let mut cur_key = start_key.to_string();
    for hop in path {
        let row = rows_by_obj
            .get(&cur_obj)
            .and_then(|m| m.get(&cur_key))
            .ok_or_else(|| format!("missing row ({cur_obj}, {cur_key}) during path traversal"))?;
        let next_key = row
            .foreign_keys
            .get(hop)
            .ok_or_else(|| format!("missing foreign key {hop:?} on ({cur_obj}, {cur_key})"))?;
        let target_obj = schema_objs
            .get(&cur_obj)
            .and_then(|o| o.foreign_keys.iter().find(|f| &f.name == hop))
            .map(|f| f.target_object.as_str())
            .ok_or_else(|| format!("unknown schema foreign key {hop:?} on {cur_obj}"))?;
        if !rows_by_obj
            .get(target_obj)
            .is_some_and(|m| m.contains_key(next_key))
        {
            return Err(format!(
                "orphan foreign key {hop:?} on ({cur_obj}, {cur_key}) -> ({target_obj}, {next_key})"
            ));
        }
        cur_obj = target_obj.to_string();
        cur_key = next_key.clone();
    }
    Ok(cur_key)
}

fn instance_lineage_digest(rows: &[AlgebraicRow]) -> String {
    let mut canonical: Vec<String> = rows
        .iter()
        .map(|r| {
            format!(
                "{}|{}|{}|{}|{}",
                r.object, r.row_key, r.split, r.lineage_key, r.content_sha256
            )
        })
        .collect();
    canonical.sort();
    sha256_hex(canonical.join("\n").as_bytes())
}

/// Checks functorial Kan-extension migration invariants (Spivak et al.,
/// `arXiv:1602.03501`, `#17`) on a bounded schema mapping `F : C -> D` and
/// algebraic database instance `I : C -> Set`.
///
/// Computes `Sigma_F(I)` (left Kan pushforward), `Delta_F(Sigma_F(I))`
/// (pullback round-trip unit `eta_I : I -> Delta_F(Sigma_F(I))`), and
/// `Pi_F`-style fiber completeness, verifying referential integrity (no
/// orphan foreign keys), path equations, object/key injectivity, and
/// cryptographic lineage equivalence.
pub fn check_functorial_migration_invariants(
    mapping: &SchemaMappingFunctor,
    instance: &AlgebraicInstance,
) -> Result<FunctorialMigrationReport, String> {
    if !bounded(&mapping.mapping_id) || !bounded(&instance.instance_id) {
        return Err("mapping_id and instance_id must be 1..=128 bytes".into());
    }
    let src_objs = validate_algebraic_schema(&mapping.source_schema, "source_schema")?;
    let tgt_objs = validate_algebraic_schema(&mapping.target_schema, "target_schema")?;
    if instance.schema_id != mapping.source_schema.schema_id {
        return Err(format!(
            "instance schema_id {:?} does not match mapping source_schema {:?}",
            instance.schema_id, mapping.source_schema.schema_id
        ));
    }
    if instance.rows.len() > MAX_MIGRATION_ROWS {
        return Err(format!(
            "instance rows ({}) exceed MAX_MIGRATION_ROWS ({MAX_MIGRATION_ROWS})",
            instance.rows.len()
        ));
    }

    // Verify functor F maps every source object and foreign-key morphism coherently.
    for src_obj in src_objs.values() {
        let Some(tgt_obj_name) = mapping.object_map.get(&src_obj.name) else {
            return Err(format!(
                "object_map missing source object {:?}",
                src_obj.name
            ));
        };
        let Some(tgt_obj) = tgt_objs.get(tgt_obj_name) else {
            return Err(format!(
                "object_map maps {:?} to unknown target object {tgt_obj_name:?}",
                src_obj.name
            ));
        };
        for fk in &src_obj.foreign_keys {
            let key = format!("{}.{}", src_obj.name, fk.name);
            let Some(mapped_fk_name) = mapping.morphism_map.get(&key) else {
                return Err(format!("morphism_map missing source foreign key {key:?}"));
            };
            let Some(mapped_fk) = tgt_obj
                .foreign_keys
                .iter()
                .find(|f| &f.name == mapped_fk_name)
            else {
                return Err(format!(
                    "morphism_map maps {key:?} to unknown foreign key {mapped_fk_name:?} on {tgt_obj_name:?}"
                ));
            };
            let expected_target_obj = mapping
                .object_map
                .get(&fk.target_object)
                .ok_or_else(|| format!("object_map missing fk target {:?}", fk.target_object))?;
            if &mapped_fk.target_object != expected_target_obj {
                return Err(format!(
                    "functorial codomain mismatch for {key:?}: target fk {mapped_fk_name:?} points to {:?}, expected {expected_target_obj:?}",
                    mapped_fk.target_object
                ));
            }
        }
    }

    // Validate source rows and build indexed source instance I.
    let mut src_by_obj: BTreeMap<String, BTreeMap<String, AlgebraicRow>> = BTreeMap::new();
    for row in &instance.rows {
        if !bounded(&row.object)
            || !bounded(&row.row_key)
            || !bounded(&row.lineage_key)
            || !bounded(&row.split)
            || !is_sha256_hex(&row.content_sha256)
        {
            return Err(format!(
                "invalid row identity/lineage/sha256 on ({:?}, {:?})",
                row.object, row.row_key
            ));
        }
        if !src_objs.contains_key(&row.object) {
            return Err(format!(
                "row ({:?}, {:?}) references unknown source object",
                row.object, row.row_key
            ));
        }
        let entry = src_by_obj.entry(row.object.clone()).or_default();
        if entry.insert(row.row_key.clone(), row.clone()).is_some() {
            return Err(format!(
                "duplicate primary row_key {:?} on source object {:?}",
                row.row_key, row.object
            ));
        }
    }

    let mut violations = Vec::new();
    let mut referential_integrity_ok = true;
    let mut path_equations_preserved = true;

    // 1. Check source instance referential integrity (no orphan foreign keys).
    for row in &instance.rows {
        let obj_def = &src_objs[&row.object];
        for fk in &obj_def.foreign_keys {
            match row.foreign_keys.get(&fk.name) {
                None => {
                    referential_integrity_ok = false;
                    violations.push(MigrationViolation {
                        kind: MigrationViolationKind::OrphanForeignKey,
                        object: row.object.clone(),
                        row_key: Some(row.row_key.clone()),
                        detail: format!(
                            "missing foreign key {:?} -> {}",
                            fk.name, fk.target_object
                        ),
                    });
                }
                Some(target_key) => {
                    if !src_by_obj
                        .get(&fk.target_object)
                        .is_some_and(|m| m.contains_key(target_key))
                    {
                        referential_integrity_ok = false;
                        violations.push(MigrationViolation {
                            kind: MigrationViolationKind::OrphanForeignKey,
                            object: row.object.clone(),
                            row_key: Some(row.row_key.clone()),
                            detail: format!(
                                "orphan foreign key {:?}={target_key:?} missing in target {:?}",
                                fk.name, fk.target_object
                            ),
                        });
                    }
                }
            }
        }
    }

    // 2. Check source path equations on I.
    for eq in &mapping.source_schema.equations {
        if let Some(obj_rows) = src_by_obj.get(&eq.source_object) {
            for row_key in obj_rows.keys() {
                let lhs = eval_instance_path(
                    &src_objs,
                    &src_by_obj,
                    &eq.source_object,
                    row_key,
                    &eq.lhs_path,
                );
                let rhs = eval_instance_path(
                    &src_objs,
                    &src_by_obj,
                    &eq.source_object,
                    row_key,
                    &eq.rhs_path,
                );
                match (lhs, rhs) {
                    (Ok(l), Ok(r)) if l == r => {}
                    (Ok(l), Ok(r)) => {
                        path_equations_preserved = false;
                        violations.push(MigrationViolation {
                            kind: MigrationViolationKind::PathEquationViolation,
                            object: eq.source_object.clone(),
                            row_key: Some(row_key.clone()),
                            detail: format!(
                                "path equation {:?} failed: lhs={l:?} != rhs={r:?}",
                                eq.name
                            ),
                        });
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        path_equations_preserved = false;
                        violations.push(MigrationViolation {
                            kind: MigrationViolationKind::PathEquationViolation,
                            object: eq.source_object.clone(),
                            row_key: Some(row_key.clone()),
                            detail: format!("path equation {:?} unresolved: {e}", eq.name),
                        });
                    }
                }
            }
        }
    }

    // 3. Check object_map injectivity and attribute_map injectivity/completeness.
    let mut preimages_by_target: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (src_name, tgt_name) in &mapping.object_map {
        preimages_by_target
            .entry(tgt_name.clone())
            .or_default()
            .push(src_name.clone());
    }
    let mut functor_injective_on_objects = true;
    for (tgt_name, srcs) in &preimages_by_target {
        if srcs.len() > 1 {
            functor_injective_on_objects = false;
            violations.push(MigrationViolation {
                kind: MigrationViolationKind::NonInjectiveObjectMapping,
                object: tgt_name.clone(),
                row_key: None,
                detail: format!(
                    "multiple source objects {:?} collapsed into target object {tgt_name:?}",
                    srcs
                ),
            });
        }
    }

    let mut dropped_attribute_keys: BTreeSet<(String, String)> = BTreeSet::new();
    for src_obj in src_objs.values() {
        let tgt_obj = &tgt_objs[&mapping.object_map[&src_obj.name]];
        let mut seen_tgt_attrs = BTreeSet::new();
        for attr in &src_obj.attributes {
            let map_key = format!("{}.{}", src_obj.name, attr);
            match mapping.attribute_map.get(&map_key) {
                None => {
                    dropped_attribute_keys.insert((src_obj.name.clone(), attr.clone()));
                    violations.push(MigrationViolation {
                        kind: MigrationViolationKind::DroppedAttribute,
                        object: src_obj.name.clone(),
                        row_key: None,
                        detail: format!("attribute {map_key:?} omitted from attribute_map"),
                    });
                }
                Some(tgt_attr) => {
                    if !tgt_obj.attributes.contains(tgt_attr)
                        || !seen_tgt_attrs.insert(tgt_attr.clone())
                    {
                        dropped_attribute_keys.insert((src_obj.name.clone(), attr.clone()));
                        violations.push(MigrationViolation {
                            kind: MigrationViolationKind::DroppedAttribute,
                            object: src_obj.name.clone(),
                            row_key: None,
                            detail: format!(
                                "attribute {map_key:?} mapped to missing or colliding target attribute {tgt_attr:?}"
                            ),
                        });
                    }
                }
            }
        }
    }

    // 4. Execute Sigma_F(I) (left Kan pushforward along F).
    let mut sigma_by_obj: BTreeMap<String, BTreeMap<String, AlgebraicRow>> = BTreeMap::new();
    for row in &instance.rows {
        let tgt_obj_name = &mapping.object_map[&row.object];
        let mut mapped_attrs = BTreeMap::new();
        for (attr, val) in &row.attributes {
            let map_key = format!("{}.{}", row.object, attr);
            if let Some(tgt_attr) = mapping.attribute_map.get(&map_key) {
                if tgt_objs[tgt_obj_name].attributes.contains(tgt_attr) {
                    mapped_attrs.insert(tgt_attr.clone(), val.clone());
                }
            }
        }
        let mut mapped_fks = BTreeMap::new();
        for (fk, target_key) in &row.foreign_keys {
            let map_key = format!("{}.{}", row.object, fk);
            if let Some(tgt_fk) = mapping.morphism_map.get(&map_key) {
                mapped_fks.insert(tgt_fk.clone(), target_key.clone());
            }
        }
        let pushed = AlgebraicRow {
            object: tgt_obj_name.clone(),
            row_key: row.row_key.clone(),
            lineage_key: row.lineage_key.clone(),
            content_sha256: row.content_sha256.clone(),
            split: row.split.clone(),
            attributes: mapped_attrs,
            foreign_keys: mapped_fks,
        };
        let tgt_table = sigma_by_obj.entry(tgt_obj_name.clone()).or_default();
        if let Some(existing) = tgt_table.get(&pushed.row_key) {
            violations.push(MigrationViolation {
                kind: MigrationViolationKind::CollapsedDistinctKeys,
                object: tgt_obj_name.clone(),
                row_key: Some(pushed.row_key.clone()),
                detail: format!(
                    "Sigma_F quotient merged distinct source rows onto ({tgt_obj_name:?}, {:?})",
                    pushed.row_key
                ),
            });
            if existing.split != pushed.split
                || existing.lineage_key != pushed.lineage_key
                || existing.content_sha256 != pushed.content_sha256
            {
                violations.push(MigrationViolation {
                    kind: MigrationViolationKind::CrossSplitLineageMerge,
                    object: tgt_obj_name.clone(),
                    row_key: Some(pushed.row_key.clone()),
                    detail: format!(
                        "Sigma_F merged distinct split/lineage identities: ({}, {}) vs ({}, {})",
                        existing.split, existing.lineage_key, pushed.split, pushed.lineage_key
                    ),
                });
            }
        } else {
            tgt_table.insert(pushed.row_key.clone(), pushed);
        }
    }
    let sigma_row_count: usize = sigma_by_obj.values().map(BTreeMap::len).sum();

    // Check referential integrity and target path equations in Sigma_F(I).
    for (tgt_obj_name, tgt_rows) in &sigma_by_obj {
        let tgt_def = &tgt_objs[tgt_obj_name];
        for (row_key, row) in tgt_rows {
            for fk in &tgt_def.foreign_keys {
                match row.foreign_keys.get(&fk.name) {
                    None => {
                        referential_integrity_ok = false;
                        violations.push(MigrationViolation {
                            kind: MigrationViolationKind::OrphanForeignKey,
                            object: tgt_obj_name.clone(),
                            row_key: Some(row_key.clone()),
                            detail: format!("target Sigma_F row missing fk {:?}", fk.name),
                        });
                    }
                    Some(target_key) => {
                        if !sigma_by_obj
                            .get(&fk.target_object)
                            .is_some_and(|m| m.contains_key(target_key))
                        {
                            referential_integrity_ok = false;
                            violations.push(MigrationViolation {
                                kind: MigrationViolationKind::OrphanForeignKey,
                                object: tgt_obj_name.clone(),
                                row_key: Some(row_key.clone()),
                                detail: format!(
                                    "target Sigma_F orphan fk {:?}={target_key:?} missing in {:?}",
                                    fk.name, fk.target_object
                                ),
                            });
                        }
                    }
                }
            }
        }
    }
    for eq in &mapping.target_schema.equations {
        if let Some(obj_rows) = sigma_by_obj.get(&eq.source_object) {
            for row_key in obj_rows.keys() {
                if eval_instance_path(
                    &tgt_objs,
                    &sigma_by_obj,
                    &eq.source_object,
                    row_key,
                    &eq.lhs_path,
                ) != eval_instance_path(
                    &tgt_objs,
                    &sigma_by_obj,
                    &eq.source_object,
                    row_key,
                    &eq.rhs_path,
                ) {
                    path_equations_preserved = false;
                    violations.push(MigrationViolation {
                        kind: MigrationViolationKind::PathEquationViolation,
                        object: eq.source_object.clone(),
                        row_key: Some(row_key.clone()),
                        detail: format!("target path equation {:?} failed in Sigma_F(I)", eq.name),
                    });
                }
            }
        }
    }

    // 5. Execute Delta_F(Sigma_F(I)) (pullback along F) and verify unit eta_I : I -> Delta_F(Sigma_F(I)).
    let mut delta_sigma_rows = Vec::new();
    let mut delta_sigma_by_obj: BTreeMap<String, BTreeMap<String, AlgebraicRow>> = BTreeMap::new();
    for src_obj in src_objs.values() {
        let tgt_obj_name = &mapping.object_map[&src_obj.name];
        if let Some(tgt_rows) = sigma_by_obj.get(tgt_obj_name) {
            for tgt_row in tgt_rows.values() {
                let mut pulled_attrs = BTreeMap::new();
                for attr in &src_obj.attributes {
                    let map_key = format!("{}.{}", src_obj.name, attr);
                    if let Some(tgt_attr) = mapping.attribute_map.get(&map_key) {
                        if let Some(val) = tgt_row.attributes.get(tgt_attr) {
                            pulled_attrs.insert(attr.clone(), val.clone());
                        }
                    }
                }
                let mut pulled_fks = BTreeMap::new();
                for fk in &src_obj.foreign_keys {
                    let map_key = format!("{}.{}", src_obj.name, fk.name);
                    if let Some(tgt_fk) = mapping.morphism_map.get(&map_key) {
                        if let Some(val) = tgt_row.foreign_keys.get(tgt_fk) {
                            pulled_fks.insert(fk.name.clone(), val.clone());
                        }
                    }
                }
                let pulled = AlgebraicRow {
                    object: src_obj.name.clone(),
                    row_key: tgt_row.row_key.clone(),
                    lineage_key: tgt_row.lineage_key.clone(),
                    content_sha256: tgt_row.content_sha256.clone(),
                    split: tgt_row.split.clone(),
                    attributes: pulled_attrs,
                    foreign_keys: pulled_fks,
                };
                delta_sigma_by_obj
                    .entry(src_obj.name.clone())
                    .or_default()
                    .insert(pulled.row_key.clone(), pulled.clone());
                delta_sigma_rows.push(pulled);
            }
        }
    }

    let delta_sigma_row_count = delta_sigma_rows.len();
    let mut round_trip_unit_isomorphism = true;
    for src_obj_name in src_objs.keys() {
        let src_count = src_by_obj.get(src_obj_name).map_or(0, BTreeMap::len);
        let rt_count = delta_sigma_by_obj
            .get(src_obj_name)
            .map_or(0, BTreeMap::len);
        if src_count != rt_count {
            round_trip_unit_isomorphism = false;
            violations.push(MigrationViolation {
                kind: MigrationViolationKind::RoundTripCardinalityMismatch,
                object: src_obj_name.clone(),
                row_key: None,
                detail: format!(
                    "Delta_F(Sigma_F(I)) cardinality mismatch on {src_obj_name:?}: source={src_count} != round_trip={rt_count}"
                ),
            });
        }
    }
    for src_row in &instance.rows {
        let Some(rt_row) = delta_sigma_by_obj
            .get(&src_row.object)
            .and_then(|m| m.get(&src_row.row_key))
        else {
            round_trip_unit_isomorphism = false;
            violations.push(MigrationViolation {
                kind: MigrationViolationKind::RoundTripCardinalityMismatch,
                object: src_row.object.clone(),
                row_key: Some(src_row.row_key.clone()),
                detail: "source row absent after Delta_F(Sigma_F(I))".into(),
            });
            continue;
        };
        if rt_row.lineage_key != src_row.lineage_key
            || rt_row.content_sha256 != src_row.content_sha256
            || rt_row.split != src_row.split
        {
            round_trip_unit_isomorphism = false;
            violations.push(MigrationViolation {
                kind: MigrationViolationKind::LineageMismatch,
                object: src_row.object.clone(),
                row_key: Some(src_row.row_key.clone()),
                detail: format!(
                    "lineage mismatch after round-trip: expected ({}, {}), got ({}, {})",
                    src_row.lineage_key,
                    src_row.content_sha256,
                    rt_row.lineage_key,
                    rt_row.content_sha256
                ),
            });
        }
        if rt_row.attributes != src_row.attributes || rt_row.foreign_keys != src_row.foreign_keys {
            round_trip_unit_isomorphism = false;
            if rt_row.attributes != src_row.attributes {
                violations.push(MigrationViolation {
                    kind: MigrationViolationKind::DroppedAttribute,
                    object: src_row.object.clone(),
                    row_key: Some(src_row.row_key.clone()),
                    detail: "attributes altered or dropped across Delta_F(Sigma_F(I))".into(),
                });
            }
        }
    }

    // 6. Check Pi_F-style fiber completeness across preimages & valid foreign keys.
    let mut pi_row_count: usize = 0;
    let mut pi_dropped_rows: usize = 0;
    for (tgt_obj_name, srcs) in &preimages_by_target {
        if srcs.len() == 1 {
            let src_name = &srcs[0];
            let src_def = &src_objs[src_name];
            if let Some(rows) = src_by_obj.get(src_name) {
                for (rk, row) in rows {
                    let all_fks_valid = src_def.foreign_keys.iter().all(|fk| {
                        row.foreign_keys.get(&fk.name).is_some_and(|tk| {
                            src_by_obj
                                .get(&fk.target_object)
                                .is_some_and(|m| m.contains_key(tk))
                        })
                    });
                    if all_fks_valid {
                        pi_row_count += 1;
                    } else {
                        pi_dropped_rows += 1;
                        violations.push(MigrationViolation {
                            kind: MigrationViolationKind::RightKanFiberDrop,
                            object: tgt_obj_name.clone(),
                            row_key: Some(rk.clone()),
                            detail: format!(
                                "Pi_F fiber incomplete due to unresolved foreign key on ({src_name:?}, {rk:?})"
                            ),
                        });
                    }
                }
            }
        } else {
            // Multi-source fiber product retains keys present across all preimage tables.
            let mut key_sets: Vec<BTreeSet<&str>> = Vec::new();
            let mut total_in_preimage = 0usize;
            for src_name in srcs {
                let keys: BTreeSet<&str> = src_by_obj
                    .get(src_name)
                    .map(|m| m.keys().map(String::as_str).collect())
                    .unwrap_or_default();
                total_in_preimage += keys.len();
                key_sets.push(keys);
            }
            let common: BTreeSet<&str> = if let Some((first, rest)) = key_sets.split_first() {
                first
                    .iter()
                    .copied()
                    .filter(|k| rest.iter().all(|s| s.contains(k)))
                    .collect()
            } else {
                BTreeSet::new()
            };
            let dropped = total_in_preimage.saturating_sub(common.len());
            pi_row_count += common.len();
            pi_dropped_rows += dropped;
            if dropped > 0 {
                violations.push(MigrationViolation {
                    kind: MigrationViolationKind::RightKanFiberDrop,
                    object: tgt_obj_name.clone(),
                    row_key: None,
                    detail: format!(
                        "Pi_F fiber join across {:?} dropped {dropped} unmatched rows",
                        srcs
                    ),
                });
            }
        }
    }

    let source_lineage_digest = instance_lineage_digest(&instance.rows);
    let round_trip_lineage_digest = instance_lineage_digest(&delta_sigma_rows);
    let has_cross_split_merge = violations
        .iter()
        .any(|v| v.kind == MigrationViolationKind::CrossSplitLineageMerge);
    let lineage_equivalence_preserved =
        source_lineage_digest == round_trip_lineage_digest && !has_cross_split_merge;
    let lossless = referential_integrity_ok
        && path_equations_preserved
        && functor_injective_on_objects
        && dropped_attribute_keys.is_empty()
        && round_trip_unit_isomorphism
        && lineage_equivalence_preserved
        && pi_dropped_rows == 0
        && violations.is_empty();

    Ok(FunctorialMigrationReport {
        mapping_id: mapping.mapping_id.clone(),
        source_schema_id: mapping.source_schema.schema_id.clone(),
        target_schema_id: mapping.target_schema.schema_id.clone(),
        instance_id: instance.instance_id.clone(),
        source_row_count: instance.rows.len(),
        sigma_row_count,
        delta_sigma_row_count,
        pi_row_count,
        pi_dropped_rows,
        referential_integrity_ok,
        path_equations_preserved,
        functor_injective_on_objects,
        round_trip_unit_isomorphism,
        lineage_equivalence_preserved,
        lossless,
        source_lineage_digest,
        round_trip_lineage_digest,
        violations,
    })
}

#[cfg(test)]
mod functorial_tests {
    use super::*;

    fn mk_schemas() -> (AlgebraicSchema, AlgebraicSchema) {
        let v1 = AlgebraicSchema {
            schema_id: "cohort-v1".into(),
            objects: vec![
                AlgebraicObject {
                    name: "ontology".into(),
                    attributes: vec!["name".into()],
                    foreign_keys: vec![],
                },
                AlgebraicObject {
                    name: "axiom".into(),
                    attributes: vec!["axiom_type".into()],
                    foreign_keys: vec![ForeignKeyEdge {
                        name: "in_ontology".into(),
                        target_object: "ontology".into(),
                    }],
                },
                AlgebraicObject {
                    name: "eval_item".into(),
                    attributes: vec!["prompt_tag".into()],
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
                name: "eval_ontology_commutes".into(),
                source_object: "eval_item".into(),
                lhs_path: vec!["for_axiom".into(), "in_ontology".into()],
                rhs_path: vec!["for_ontology".into()],
            }],
        };

        let v2 = AlgebraicSchema {
            schema_id: "cohort-v2".into(),
            objects: vec![
                AlgebraicObject {
                    name: "ontology_v2".into(),
                    attributes: vec!["name".into(), "license".into()],
                    foreign_keys: vec![],
                },
                AlgebraicObject {
                    name: "axiom_v2".into(),
                    attributes: vec!["axiom_type".into(), "owl_profile".into()],
                    foreign_keys: vec![ForeignKeyEdge {
                        name: "in_ontology_v2".into(),
                        target_object: "ontology_v2".into(),
                    }],
                },
                AlgebraicObject {
                    name: "eval_item_v2".into(),
                    attributes: vec!["prompt_tag".into()],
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
                name: "eval_ontology_commutes_v2".into(),
                source_object: "eval_item_v2".into(),
                lhs_path: vec!["for_axiom_v2".into(), "in_ontology_v2".into()],
                rhs_path: vec!["for_ontology_v2".into()],
            }],
        };
        (v1, v2)
    }

    fn lossless_mapping() -> SchemaMappingFunctor {
        let (v1, v2) = mk_schemas();
        SchemaMappingFunctor {
            mapping_id: "v1-to-v2-lossless".into(),
            source_schema: v1,
            target_schema: v2,
            object_map: BTreeMap::from([
                ("ontology".into(), "ontology_v2".into()),
                ("axiom".into(), "axiom_v2".into()),
                ("eval_item".into(), "eval_item_v2".into()),
            ]),
            morphism_map: BTreeMap::from([
                ("axiom.in_ontology".into(), "in_ontology_v2".into()),
                ("eval_item.for_axiom".into(), "for_axiom_v2".into()),
                ("eval_item.for_ontology".into(), "for_ontology_v2".into()),
            ]),
            attribute_map: BTreeMap::from([
                ("ontology.name".into(), "name".into()),
                ("axiom.axiom_type".into(), "axiom_type".into()),
                ("eval_item.prompt_tag".into(), "prompt_tag".into()),
            ]),
        }
    }

    fn valid_instance() -> AlgebraicInstance {
        AlgebraicInstance {
            instance_id: "onto-inst-1".into(),
            schema_id: "cohort-v1".into(),
            rows: vec![
                AlgebraicRow {
                    object: "ontology".into(),
                    row_key: "ont-pizza".into(),
                    lineage_key: "lin-ont-pizza".into(),
                    content_sha256: sha256_hex(b"ont-pizza"),
                    split: "train".into(),
                    attributes: BTreeMap::from([("name".into(), "pizza".into())]),
                    foreign_keys: BTreeMap::new(),
                },
                AlgebraicRow {
                    object: "axiom".into(),
                    row_key: "ax-1".into(),
                    lineage_key: "lin-ax-1".into(),
                    content_sha256: sha256_hex(b"ax-1"),
                    split: "test".into(),
                    attributes: BTreeMap::from([("axiom_type".into(), "subclass".into())]),
                    foreign_keys: BTreeMap::from([("in_ontology".into(), "ont-pizza".into())]),
                },
                AlgebraicRow {
                    object: "eval_item".into(),
                    row_key: "ev-1".into(),
                    lineage_key: "lin-ev-1".into(),
                    content_sha256: sha256_hex(b"ev-1"),
                    split: "test".into(),
                    attributes: BTreeMap::from([("prompt_tag".into(), "zero-shot".into())]),
                    foreign_keys: BTreeMap::from([
                        ("for_axiom".into(), "ax-1".into()),
                        ("for_ontology".into(), "ont-pizza".into()),
                    ]),
                },
            ],
        }
    }

    #[test]
    fn functorial_migration_verifies_lossless_delta_sigma_round_trip_and_lineage() {
        let report =
            check_functorial_migration_invariants(&lossless_mapping(), &valid_instance()).unwrap();
        assert!(report.lossless);
        assert!(report.referential_integrity_ok);
        assert!(report.path_equations_preserved);
        assert!(report.functor_injective_on_objects);
        assert!(report.round_trip_unit_isomorphism);
        assert!(report.lineage_equivalence_preserved);
        assert_eq!(report.source_row_count, 3);
        assert_eq!(report.sigma_row_count, 3);
        assert_eq!(report.delta_sigma_row_count, 3);
        assert_eq!(report.pi_row_count, 3);
        assert_eq!(report.pi_dropped_rows, 0);
        assert_eq!(
            report.source_lineage_digest,
            report.round_trip_lineage_digest
        );
        assert!(report.violations.is_empty());
    }

    #[test]
    fn functorial_migration_catches_orphan_foreign_keys_and_path_equation_violations() {
        let mut orphan_inst = valid_instance();
        orphan_inst.rows[1]
            .foreign_keys
            .insert("in_ontology".into(), "ont-missing".into());
        let report =
            check_functorial_migration_invariants(&lossless_mapping(), &orphan_inst).unwrap();
        assert!(!report.lossless);
        assert!(!report.referential_integrity_ok);
        assert!(!report.path_equations_preserved);
        assert!(report
            .violations
            .iter()
            .any(|v| v.kind == MigrationViolationKind::OrphanForeignKey));
        assert!(report
            .violations
            .iter()
            .any(|v| v.kind == MigrationViolationKind::RightKanFiberDrop));

        // Non-commuting path equation with valid FKs.
        let mut path_inst = valid_instance();
        path_inst.rows.push(AlgebraicRow {
            object: "ontology".into(),
            row_key: "ont-conf".into(),
            lineage_key: "lin-ont-conf".into(),
            content_sha256: sha256_hex(b"ont-conf"),
            split: "train".into(),
            attributes: BTreeMap::from([("name".into(), "conf".into())]),
            foreign_keys: BTreeMap::new(),
        });
        path_inst.rows[2]
            .foreign_keys
            .insert("for_ontology".into(), "ont-conf".into());
        let path_report =
            check_functorial_migration_invariants(&lossless_mapping(), &path_inst).unwrap();
        assert!(!path_report.lossless);
        assert!(path_report.referential_integrity_ok);
        assert!(!path_report.path_equations_preserved);
        assert!(path_report
            .violations
            .iter()
            .any(|v| v.kind == MigrationViolationKind::PathEquationViolation));
    }

    #[test]
    fn functorial_migration_catches_lossy_entity_collapse_and_dropped_attributes() {
        // Lossy mapping: collapses two source objects (`ontology` & `axiom`) into one target object,
        // and drops `axiom.axiom_type`!
        let src = AlgebraicSchema {
            schema_id: "lossy-src".into(),
            objects: vec![
                AlgebraicObject {
                    name: "train_pool".into(),
                    attributes: vec!["label".into()],
                    foreign_keys: vec![],
                },
                AlgebraicObject {
                    name: "eval_pool".into(),
                    attributes: vec!["label".into()],
                    foreign_keys: vec![],
                },
            ],
            equations: vec![],
        };
        let tgt = AlgebraicSchema {
            schema_id: "lossy-tgt".into(),
            objects: vec![AlgebraicObject {
                name: "merged_pool".into(),
                attributes: vec![],
                foreign_keys: vec![],
            }],
            equations: vec![],
        };
        let mapping = SchemaMappingFunctor {
            mapping_id: "lossy-collapse".into(),
            source_schema: src,
            target_schema: tgt,
            object_map: BTreeMap::from([
                ("train_pool".into(), "merged_pool".into()),
                ("eval_pool".into(), "merged_pool".into()),
            ]),
            morphism_map: BTreeMap::new(),
            attribute_map: BTreeMap::new(),
        };
        let inst = AlgebraicInstance {
            instance_id: "collapse-inst".into(),
            schema_id: "lossy-src".into(),
            rows: vec![
                AlgebraicRow {
                    object: "train_pool".into(),
                    row_key: "shared-id-1".into(),
                    lineage_key: "lin-train".into(),
                    content_sha256: sha256_hex(b"train-row"),
                    split: "train".into(),
                    attributes: BTreeMap::from([("label".into(), "A".into())]),
                    foreign_keys: BTreeMap::new(),
                },
                AlgebraicRow {
                    object: "eval_pool".into(),
                    row_key: "shared-id-1".into(),
                    lineage_key: "lin-eval".into(),
                    content_sha256: sha256_hex(b"eval-row"),
                    split: "test".into(),
                    attributes: BTreeMap::from([("label".into(), "B".into())]),
                    foreign_keys: BTreeMap::new(),
                },
            ],
        };
        let report = check_functorial_migration_invariants(&mapping, &inst).unwrap();
        assert!(!report.lossless);
        assert!(!report.functor_injective_on_objects);
        assert!(!report.round_trip_unit_isomorphism);
        assert!(!report.lineage_equivalence_preserved);
        assert!(report
            .violations
            .iter()
            .any(|v| v.kind == MigrationViolationKind::NonInjectiveObjectMapping));
        assert!(report
            .violations
            .iter()
            .any(|v| v.kind == MigrationViolationKind::CollapsedDistinctKeys));
        assert!(report
            .violations
            .iter()
            .any(|v| v.kind == MigrationViolationKind::CrossSplitLineageMerge));
        assert!(report
            .violations
            .iter()
            .any(|v| v.kind == MigrationViolationKind::DroppedAttribute));
    }
}
