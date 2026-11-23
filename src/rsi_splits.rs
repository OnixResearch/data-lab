//! Pure, bounded transitive split quarantine for `rsi-lab` scenario pools.
//!
//! No filesystem, clock, network or learner effects. Administrative metadata keys
//! are explicitly distinguished from cryptographic content hashes, and held-out
//! labels/outcomes are absent and never used to rank or tune training rows.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;

use crate::json::{
    as_object, fmt_opt_u64, opt_quoted, opt_str, opt_u64, parse_json, quoted, reject_unknown_keys,
    req_array, req_object, req_str, req_u64,
};

pub const RSI_SPLIT_MANIFEST_SCHEMA: &str = "data-lab.rsi-split-manifest.v1";
pub const RSI_SPLIT_REPORT_SCHEMA: &str = "data-lab.rsi-split-audit.v1";
pub const MAX_SPLIT_ROWS: usize = 1_024;
pub const MAX_FIELD_BYTES: usize = 128;
pub const MAX_COST_UNITS: u64 = 1_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RsiSplit {
    Train,
    Val,
    Lockbox,
    Excluded,
}

impl RsiSplit {
    pub fn name(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Val => "val",
            Self::Lockbox => "lockbox",
            Self::Excluded => "excluded",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "train" => Ok(Self::Train),
            "val" => Ok(Self::Val),
            "lockbox" => Ok(Self::Lockbox),
            "excluded" => Ok(Self::Excluded),
            _ => Err(format!(
                "invalid split {value:?}; expected train, val, lockbox or excluded"
            )),
        }
    }

    pub fn is_protected(self) -> bool {
        self != Self::Train
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ContentKeyKind {
    AdministrativeMetadata,
    CryptographicHash,
}

impl ContentKeyKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::AdministrativeMetadata => "administrative_metadata",
            Self::CryptographicHash => "cryptographic_hash",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "administrative_metadata" => Ok(Self::AdministrativeMetadata),
            "cryptographic_hash" => Ok(Self::CryptographicHash),
            _ => Err(format!(
                "invalid content_key_kind {value:?}; expected administrative_metadata or cryptographic_hash"
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitRowCost {
    pub generation_units: Option<u64>,
    pub labeling_units: Option<u64>,
    pub filtering_units: Option<u64>,
}

impl SplitRowCost {
    pub fn is_complete(&self) -> bool {
        self.generation_units.is_some()
            && self.labeling_units.is_some()
            && self.filtering_units.is_some()
    }

    pub fn exact_total(&self) -> Option<u64> {
        Some(self.generation_units? + self.labeling_units? + self.filtering_units?)
    }

    pub fn known_sum(&self) -> u64 {
        self.generation_units.unwrap_or(0)
            + self.labeling_units.unwrap_or(0)
            + self.filtering_units.unwrap_or(0)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RsiSplitRow {
    pub row_id: String,
    pub scenario_id: String,
    pub pool_label: String,
    pub split: RsiSplit,
    pub family: String,
    pub seed: u64,
    pub content_key: String,
    pub content_key_kind: ContentKeyKind,
    pub lineage_group: Option<String>,
    pub costs: SplitRowCost,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RsiSplitManifest {
    pub manifest_id: String,
    pub source_repo: String,
    pub source_revision: String,
    pub campaign_id: String,
    pub cost_basis: String,
    pub rows: Vec<RsiSplitRow>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SplitDisposition {
    HeldOutVal,
    HeldOutLockbox,
    ExcludedPrior,
    ExactIdCollision,
    ContentKeyLeak,
    LineageComponentLeak,
    UnknownCost,
    Duplicate,
    Eligible,
}

impl SplitDisposition {
    pub fn name(self) -> &'static str {
        match self {
            Self::HeldOutVal => "held_out_val",
            Self::HeldOutLockbox => "held_out_lockbox",
            Self::ExcludedPrior => "excluded_prior",
            Self::ExactIdCollision => "exact_id_collision",
            Self::ContentKeyLeak => "content_key_leak",
            Self::LineageComponentLeak => "lineage_component_leak",
            Self::UnknownCost => "unknown_cost",
            Self::Duplicate => "duplicate",
            Self::Eligible => "eligible",
        }
    }

    pub fn is_quarantined(self) -> bool {
        matches!(
            self,
            Self::ExactIdCollision | Self::ContentKeyLeak | Self::LineageComponentLeak
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RsiSplitRowResult {
    pub row: RsiSplitRow,
    pub component_id: String,
    pub disposition: SplitDisposition,
    pub duplicate_of: Option<String>,
    pub tainted_by_splits: Vec<RsiSplit>,
    pub leak_channels: Vec<String>,
    pub exact_total_cost_units: Option<u64>,
    pub known_cost_floor_units: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SplitAuditPopulation {
    pub total: usize,
    pub train_total: usize,
    pub held_out_val: usize,
    pub held_out_lockbox: usize,
    pub excluded_prior: usize,
    pub exact_id_collision: usize,
    pub content_key_leak: usize,
    pub lineage_component_leak: usize,
    pub quarantined_total: usize,
    pub unknown_cost: usize,
    pub duplicate: usize,
    pub eligible: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FamilyAuditSummary {
    pub family: String,
    pub total_rows: usize,
    pub train_rows: usize,
    pub eligible_rows: usize,
    pub quarantined_rows: usize,
    pub unknown_cost_rows: usize,
    pub duplicate_rows: usize,
    pub protected_rows: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyClassificationReceipt {
    pub administrative_metadata_fields: Vec<String>,
    pub cryptographic_hash_field: String,
    pub administrative_content_key_rows: usize,
    pub cryptographic_hash_content_key_rows: usize,
    pub verification_boundary: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitCostSummary {
    pub eligible_generation_units: u64,
    pub eligible_labeling_units: u64,
    pub eligible_filtering_units: u64,
    pub eligible_total_units: u64,
    pub eligible_explicit_zero_cost_rows: usize,
    pub all_train_known_cost_floor_units: u64,
    pub all_train_exact_total_units: Option<u64>,
    pub train_rows_with_any_unknown_cost: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RsiSplitAuditResult {
    pub manifest_id: String,
    pub source_repo: String,
    pub source_revision: String,
    pub campaign_id: String,
    pub cost_basis: String,
    pub population: SplitAuditPopulation,
    pub key_classification: KeyClassificationReceipt,
    pub cost_summary: SplitCostSummary,
    pub families: Vec<FamilyAuditSummary>,
    pub rows: Vec<RsiSplitRowResult>,
}

fn bounded(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_FIELD_BYTES
}

pub fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn validate_opt_cost(value: Option<u64>, field: &str) -> Result<(), String> {
    if value.is_some_and(|v| v > MAX_COST_UNITS) {
        return Err(format!("{field} exceeds maximum bound ({MAX_COST_UNITS})"));
    }
    Ok(())
}

pub fn validate_rsi_split_manifest(manifest: &RsiSplitManifest) -> Result<(), String> {
    for (label, value) in [
        ("manifest_id", &manifest.manifest_id),
        ("source_repo", &manifest.source_repo),
        ("source_revision", &manifest.source_revision),
        ("campaign_id", &manifest.campaign_id),
        ("cost_basis", &manifest.cost_basis),
    ] {
        if !bounded(value) {
            return Err(format!(
                "{label} must be nonempty and at most {MAX_FIELD_BYTES} UTF-8 bytes"
            ));
        }
    }
    if manifest.rows.is_empty() || manifest.rows.len() > MAX_SPLIT_ROWS {
        return Err(format!(
            "manifest must contain 1..={MAX_SPLIT_ROWS} rows (got {})",
            manifest.rows.len()
        ));
    }
    let mut seen_row_ids = BTreeSet::new();
    for row in &manifest.rows {
        for (label, value) in [
            ("row_id", &row.row_id),
            ("scenario_id", &row.scenario_id),
            ("pool_label", &row.pool_label),
            ("family", &row.family),
            ("content_key", &row.content_key),
        ] {
            if !bounded(value) {
                return Err(format!(
                    "row {:?} field {label} must be nonempty and <= {MAX_FIELD_BYTES} bytes",
                    row.row_id
                ));
            }
        }
        if !seen_row_ids.insert(&row.row_id) {
            return Err(format!("duplicate row_id {:?}", row.row_id));
        }
        if let Some(group) = &row.lineage_group {
            if !bounded(group) {
                return Err(format!(
                    "row {:?} lineage_group must be nonempty and <= {MAX_FIELD_BYTES} bytes",
                    row.row_id
                ));
            }
        }
        if row.content_key_kind == ContentKeyKind::CryptographicHash
            && !is_sha256_hex(&row.content_key)
        {
            return Err(format!(
                "row {:?} declares content_key_kind=cryptographic_hash but content_key is not 64 lowercase hex chars",
                row.row_id
            ));
        }
        validate_opt_cost(row.costs.generation_units, "generation_units")?;
        validate_opt_cost(row.costs.labeling_units, "labeling_units")?;
        validate_opt_cost(row.costs.filtering_units, "filtering_units")?;
    }
    Ok(())
}

pub fn parse_rsi_split_manifest_json(raw: &str) -> Result<RsiSplitManifest, String> {
    let parsed = parse_json(raw)?;
    let root = as_object(&parsed, "manifest")?;
    reject_unknown_keys(
        root,
        &[
            "schema",
            "manifest_id",
            "source_repo",
            "source_revision",
            "campaign_id",
            "cost_basis",
            "rows",
        ],
        "manifest",
    )?;
    let schema = req_str(root, "schema", "manifest")?;
    if schema != RSI_SPLIT_MANIFEST_SCHEMA {
        return Err(format!(
            "unsupported manifest schema {schema:?}; expected {RSI_SPLIT_MANIFEST_SCHEMA:?}"
        ));
    }
    let manifest_id = req_str(root, "manifest_id", "manifest")?;
    let source_repo = req_str(root, "source_repo", "manifest")?;
    let source_revision = req_str(root, "source_revision", "manifest")?;
    let campaign_id = req_str(root, "campaign_id", "manifest")?;
    let cost_basis = req_str(root, "cost_basis", "manifest")?;
    let raw_rows = req_array(root, "rows", "manifest")?;
    if raw_rows.is_empty() || raw_rows.len() > MAX_SPLIT_ROWS {
        return Err(format!(
            "manifest.rows must contain 1..={MAX_SPLIT_ROWS} rows"
        ));
    }
    let mut rows = Vec::with_capacity(raw_rows.len());
    for (idx, item) in raw_rows.iter().enumerate() {
        let label = format!("manifest.rows[{idx}]");
        let obj = as_object(item, &label)?;
        reject_unknown_keys(
            obj,
            &[
                "row_id",
                "scenario_id",
                "pool_label",
                "split",
                "family",
                "seed",
                "content_key",
                "content_key_kind",
                "lineage_group",
                "costs",
            ],
            &label,
        )?;
        let costs_label = format!("{label}.costs");
        let costs_obj = req_object(obj, "costs", &label)?;
        reject_unknown_keys(
            costs_obj,
            &["generation_units", "labeling_units", "filtering_units"],
            &costs_label,
        )?;
        rows.push(RsiSplitRow {
            row_id: req_str(obj, "row_id", &label)?,
            scenario_id: req_str(obj, "scenario_id", &label)?,
            pool_label: req_str(obj, "pool_label", &label)?,
            split: RsiSplit::parse(&req_str(obj, "split", &label)?)?,
            family: req_str(obj, "family", &label)?,
            seed: req_u64(obj, "seed", &label)?,
            content_key: req_str(obj, "content_key", &label)?,
            content_key_kind: ContentKeyKind::parse(&req_str(obj, "content_key_kind", &label)?)?,
            lineage_group: opt_str(obj, "lineage_group", &label)?,
            costs: SplitRowCost {
                generation_units: opt_u64(costs_obj, "generation_units", &costs_label)?,
                labeling_units: opt_u64(costs_obj, "labeling_units", &costs_label)?,
                filtering_units: opt_u64(costs_obj, "filtering_units", &costs_label)?,
            },
        });
    }
    let manifest = RsiSplitManifest {
        manifest_id,
        source_repo,
        source_revision,
        campaign_id,
        cost_basis,
        rows,
    };
    validate_rsi_split_manifest(&manifest)?;
    Ok(manifest)
}

fn find_root(parents: &[usize], mut index: usize) -> usize {
    while parents[index] != index {
        index = parents[index];
    }
    index
}

fn union_indices(parents: &mut [usize], a: usize, b: usize) {
    let ra = find_root(parents, a);
    let rb = find_root(parents, b);
    if ra != rb {
        parents[ra.max(rb)] = ra.min(rb);
    }
}

fn compute_components(rows: &[RsiSplitRow]) -> Vec<usize> {
    let mut parents: Vec<usize> = (0..rows.len()).collect();
    let mut by_scenario: BTreeMap<&str, usize> = BTreeMap::new();
    let mut by_seed: BTreeMap<u64, usize> = BTreeMap::new();
    let mut by_content: BTreeMap<&str, usize> = BTreeMap::new();
    let mut by_lineage: BTreeMap<&str, usize> = BTreeMap::new();

    for (i, row) in rows.iter().enumerate() {
        if let Some(&prev) = by_scenario.get(row.scenario_id.as_str()) {
            union_indices(&mut parents, prev, i);
        } else {
            by_scenario.insert(row.scenario_id.as_str(), i);
        }
        if let Some(&prev) = by_seed.get(&row.seed) {
            union_indices(&mut parents, prev, i);
        } else {
            by_seed.insert(row.seed, i);
        }
        if let Some(&prev) = by_content.get(row.content_key.as_str()) {
            union_indices(&mut parents, prev, i);
        } else {
            by_content.insert(row.content_key.as_str(), i);
        }
        if let Some(group) = row.lineage_group.as_deref() {
            if let Some(&prev) = by_lineage.get(group) {
                union_indices(&mut parents, prev, i);
            } else {
                by_lineage.insert(group, i);
            }
        }
    }
    (0..rows.len()).map(|i| find_root(&parents, i)).collect()
}

/// Audit an `rsi-lab` split manifest with full transitive split quarantine.
///
/// Primary training disposition precedence (mutually exclusive):
/// 1. `exact_id_collision` (direct `scenario_id` match with any protected split)
/// 2. `content_key_leak` (direct `content_key` match with any protected split)
/// 3. `lineage_component_leak` (direct `seed`/`lineage_group` match or transitive bridge to any protected split)
/// 4. `unknown_cost` (any absent cost field; explicit `0` is known and allowed)
/// 5. `duplicate` (later untainted known-cost training row repeating an earlier eligible `scenario_id` or `content_key`)
/// 6. `eligible`
pub fn audit_rsi_splits(manifest: &RsiSplitManifest) -> Result<RsiSplitAuditResult, String> {
    validate_rsi_split_manifest(manifest)?;
    let components = compute_components(&manifest.rows);

    let mut protected_scenarios: BTreeSet<&str> = BTreeSet::new();
    let mut protected_contents: BTreeSet<&str> = BTreeSet::new();
    let mut protected_seeds: BTreeSet<u64> = BTreeSet::new();
    let mut protected_lineages: BTreeSet<&str> = BTreeSet::new();
    let mut component_protected_splits: BTreeMap<usize, BTreeSet<RsiSplit>> = BTreeMap::new();

    for (idx, row) in manifest.rows.iter().enumerate() {
        if row.split.is_protected() {
            protected_scenarios.insert(row.scenario_id.as_str());
            protected_contents.insert(row.content_key.as_str());
            protected_seeds.insert(row.seed);
            if let Some(group) = row.lineage_group.as_deref() {
                protected_lineages.insert(group);
            }
            component_protected_splits
                .entry(components[idx])
                .or_default()
                .insert(row.split);
        }
    }

    let mut first_eligible_by_scenario: BTreeMap<&str, usize> = BTreeMap::new();
    let mut first_eligible_by_content: BTreeMap<&str, usize> = BTreeMap::new();

    let mut results = Vec::with_capacity(manifest.rows.len());
    let mut population = SplitAuditPopulation::default();
    let mut admin_key_rows = 0usize;
    let mut crypto_key_rows = 0usize;

    let mut eligible_gen = 0u64;
    let mut eligible_label = 0u64;
    let mut eligible_filter = 0u64;
    let mut eligible_zero_rows = 0usize;
    let mut all_train_known_floor = 0u64;
    let mut all_train_has_unknown = false;
    let mut train_rows_with_any_unknown = 0usize;

    for (idx, row) in manifest.rows.iter().enumerate() {
        population.total += 1;
        match row.content_key_kind {
            ContentKeyKind::AdministrativeMetadata => admin_key_rows += 1,
            ContentKeyKind::CryptographicHash => crypto_key_rows += 1,
        }

        let comp_root = components[idx];
        let tainted_splits: Vec<RsiSplit> = component_protected_splits
            .get(&comp_root)
            .map(|set| set.iter().copied().collect())
            .unwrap_or_default();

        let exact_total = row.costs.exact_total();
        let known_floor = row.costs.known_sum();

        let mut duplicate_of = None;
        let mut leak_channels = Vec::new();

        let disposition = match row.split {
            RsiSplit::Val => {
                population.held_out_val += 1;
                SplitDisposition::HeldOutVal
            }
            RsiSplit::Lockbox => {
                population.held_out_lockbox += 1;
                SplitDisposition::HeldOutLockbox
            }
            RsiSplit::Excluded => {
                population.excluded_prior += 1;
                SplitDisposition::ExcludedPrior
            }
            RsiSplit::Train => {
                population.train_total += 1;
                all_train_known_floor += known_floor;
                if !row.costs.is_complete() {
                    all_train_has_unknown = true;
                    train_rows_with_any_unknown += 1;
                }

                let direct_id = protected_scenarios.contains(row.scenario_id.as_str());
                let direct_content = protected_contents.contains(row.content_key.as_str());
                let direct_seed = protected_seeds.contains(&row.seed);
                let direct_lineage = row
                    .lineage_group
                    .as_deref()
                    .is_some_and(|g| protected_lineages.contains(g));

                if direct_id {
                    leak_channels.push("scenario_id".into());
                }
                if direct_content {
                    leak_channels.push("content_key".into());
                }
                if direct_seed {
                    leak_channels.push("seed".into());
                }
                if direct_lineage {
                    leak_channels.push("lineage_group".into());
                }
                if !tainted_splits.is_empty() && leak_channels.is_empty() {
                    leak_channels.push("transitive_component".into());
                }

                if direct_id {
                    population.exact_id_collision += 1;
                    population.quarantined_total += 1;
                    SplitDisposition::ExactIdCollision
                } else if direct_content {
                    population.content_key_leak += 1;
                    population.quarantined_total += 1;
                    SplitDisposition::ContentKeyLeak
                } else if !tainted_splits.is_empty() {
                    population.lineage_component_leak += 1;
                    population.quarantined_total += 1;
                    SplitDisposition::LineageComponentLeak
                } else if !row.costs.is_complete() {
                    population.unknown_cost += 1;
                    SplitDisposition::UnknownCost
                } else if let Some(&canonical) = first_eligible_by_scenario
                    .get(row.scenario_id.as_str())
                    .or_else(|| first_eligible_by_content.get(row.content_key.as_str()))
                {
                    duplicate_of = Some(manifest.rows[canonical].row_id.clone());
                    population.duplicate += 1;
                    SplitDisposition::Duplicate
                } else {
                    first_eligible_by_scenario.insert(row.scenario_id.as_str(), idx);
                    first_eligible_by_content.insert(row.content_key.as_str(), idx);
                    population.eligible += 1;
                    let g = row
                        .costs
                        .generation_units
                        .expect("complete generation cost");
                    let l = row.costs.labeling_units.expect("complete labeling cost");
                    let f = row.costs.filtering_units.expect("complete filtering cost");
                    eligible_gen += g;
                    eligible_label += l;
                    eligible_filter += f;
                    if g == 0 && l == 0 && f == 0 {
                        eligible_zero_rows += 1;
                    }
                    SplitDisposition::Eligible
                }
            }
        };

        results.push(RsiSplitRowResult {
            row: row.clone(),
            component_id: manifest.rows[comp_root].row_id.clone(),
            disposition,
            duplicate_of,
            tainted_by_splits: tainted_splits,
            leak_channels,
            exact_total_cost_units: exact_total,
            known_cost_floor_units: known_floor,
        });
    }

    let family_names: BTreeSet<&str> = manifest.rows.iter().map(|r| r.family.as_str()).collect();
    let families = family_names
        .into_iter()
        .map(|family| {
            let mut summary = FamilyAuditSummary {
                family: family.into(),
                total_rows: 0,
                train_rows: 0,
                eligible_rows: 0,
                quarantined_rows: 0,
                unknown_cost_rows: 0,
                duplicate_rows: 0,
                protected_rows: 0,
            };
            for r in results.iter().filter(|r| r.row.family == family) {
                summary.total_rows += 1;
                if r.row.split == RsiSplit::Train {
                    summary.train_rows += 1;
                    match r.disposition {
                        SplitDisposition::Eligible => summary.eligible_rows += 1,
                        d if d.is_quarantined() => summary.quarantined_rows += 1,
                        SplitDisposition::UnknownCost => summary.unknown_cost_rows += 1,
                        SplitDisposition::Duplicate => summary.duplicate_rows += 1,
                        _ => {}
                    }
                } else {
                    summary.protected_rows += 1;
                }
            }
            summary
        })
        .collect();

    Ok(RsiSplitAuditResult {
        manifest_id: manifest.manifest_id.clone(),
        source_repo: manifest.source_repo.clone(),
        source_revision: manifest.source_revision.clone(),
        campaign_id: manifest.campaign_id.clone(),
        cost_basis: manifest.cost_basis.clone(),
        population,
        key_classification: KeyClassificationReceipt {
            administrative_metadata_fields: vec![
                "scenario_id".into(),
                "family".into(),
                "seed".into(),
                "lineage_group".into(),
                "pool_label".into(),
            ],
            cryptographic_hash_field: "content_key (only when content_key_kind=cryptographic_hash)"
                .into(),
            administrative_content_key_rows: admin_key_rows,
            cryptographic_hash_content_key_rows: crypto_key_rows,
            verification_boundary: "Administrative metadata keys are not cryptographic hashes. Rows marked cryptographic_hash are checked for 64-char lowercase SHA-256 hex format and exact equality against upstream normalized_parent digests; Data Lab does not re-hash raw scenario bytes in manifest-only audits.".into(),
        },
        cost_summary: SplitCostSummary {
            eligible_generation_units: eligible_gen,
            eligible_labeling_units: eligible_label,
            eligible_filtering_units: eligible_filter,
            eligible_total_units: eligible_gen + eligible_label + eligible_filter,
            eligible_explicit_zero_cost_rows: eligible_zero_rows,
            all_train_known_cost_floor_units: all_train_known_floor,
            all_train_exact_total_units: if all_train_has_unknown {
                None
            } else {
                Some(all_train_known_floor)
            },
            train_rows_with_any_unknown_cost: train_rows_with_any_unknown,
        },
        families,
        rows: results,
    })
}

fn split_row_json(row: &RsiSplitRow) -> String {
    format!(
        "{{\"row_id\":{},\"scenario_id\":{},\"pool_label\":{},\"split\":{},\"family\":{},\"seed\":{},\"content_key\":{},\"content_key_kind\":{},\"lineage_group\":{},\"costs\":{{\"generation_units\":{},\"labeling_units\":{},\"filtering_units\":{}}}}}",
        quoted(&row.row_id),
        quoted(&row.scenario_id),
        quoted(&row.pool_label),
        quoted(row.split.name()),
        quoted(&row.family),
        row.seed,
        quoted(&row.content_key),
        quoted(row.content_key_kind.name()),
        opt_quoted(row.lineage_group.as_deref()),
        fmt_opt_u64(row.costs.generation_units),
        fmt_opt_u64(row.costs.labeling_units),
        fmt_opt_u64(row.costs.filtering_units)
    )
}

pub fn rsi_split_manifest_json(manifest: &RsiSplitManifest) -> String {
    let rows: Vec<_> = manifest.rows.iter().map(split_row_json).collect();
    format!(
        "{{\"schema\":{},\"manifest_id\":{},\"source_repo\":{},\"source_revision\":{},\"campaign_id\":{},\"cost_basis\":{},\"rows\":[{}]}}\n",
        quoted(RSI_SPLIT_MANIFEST_SCHEMA),
        quoted(&manifest.manifest_id),
        quoted(&manifest.source_repo),
        quoted(&manifest.source_revision),
        quoted(&manifest.campaign_id),
        quoted(&manifest.cost_basis),
        rows.join(",\n")
    )
}

pub fn rsi_split_audit_results_json(result: &RsiSplitAuditResult) -> String {
    let p = &result.population;
    let kc = &result.key_classification;
    let cs = &result.cost_summary;

    let admin_fields: Vec<_> = kc
        .administrative_metadata_fields
        .iter()
        .map(|f| quoted(f))
        .collect();
    let families: Vec<_> = result
        .families
        .iter()
        .map(|f| {
            format!(
                "{{\"family\":{},\"total_rows\":{},\"train_rows\":{},\"eligible_rows\":{},\"quarantined_rows\":{},\"unknown_cost_rows\":{},\"duplicate_rows\":{},\"protected_rows\":{}}}",
                quoted(&f.family),
                f.total_rows,
                f.train_rows,
                f.eligible_rows,
                f.quarantined_rows,
                f.unknown_cost_rows,
                f.duplicate_rows,
                f.protected_rows
            )
        })
        .collect();
    let rows: Vec<_> = result
        .rows
        .iter()
        .map(|r| {
            let splits: Vec<_> = r.tainted_by_splits.iter().map(|s| quoted(s.name())).collect();
            let channels: Vec<_> = r.leak_channels.iter().map(|c| quoted(c)).collect();
            format!(
                "{{\"row\":{},\"component_id\":{},\"disposition\":{},\"duplicate_of\":{},\"tainted_by_splits\":[{}],\"leak_channels\":[{}],\"exact_total_cost_units\":{},\"known_cost_floor_units\":{}}}",
                split_row_json(&r.row),
                quoted(&r.component_id),
                quoted(r.disposition.name()),
                opt_quoted(r.duplicate_of.as_deref()),
                splits.join(","),
                channels.join(","),
                fmt_opt_u64(r.exact_total_cost_units),
                r.known_cost_floor_units
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"manifest_id\":{},\"source_repo\":{},\"source_revision\":{},\"campaign_id\":{},\"cost_basis\":{},\"package_version\":{},\"held_out_labels_used_for_ranking\":false,\"measurement_scope\":\"transitive split quarantine and cost/duplicate eligibility audit over rsi-lab scenario pool manifests; no learner training, evaluation or raw-payload re-hashing executed\",\"primary_reason_precedence\":[\"exact_id_collision\",\"content_key_leak\",\"lineage_component_leak\",\"unknown_cost\",\"duplicate\",\"eligible\"],\"population\":{{\"total\":{},\"train_total\":{},\"held_out_val\":{},\"held_out_lockbox\":{},\"excluded_prior\":{},\"exact_id_collision\":{},\"content_key_leak\":{},\"lineage_component_leak\":{},\"quarantined_total\":{},\"unknown_cost\":{},\"duplicate\":{},\"eligible\":{}}},\"key_classification\":{{\"administrative_metadata_fields\":[{}],\"cryptographic_hash_field\":{},\"administrative_content_key_rows\":{},\"cryptographic_hash_content_key_rows\":{},\"verification_boundary\":{}}},\"cost_summary\":{{\"eligible_generation_units\":{},\"eligible_labeling_units\":{},\"eligible_filtering_units\":{},\"eligible_total_units\":{},\"eligible_explicit_zero_cost_rows\":{},\"all_train_known_cost_floor_units\":{},\"all_train_exact_total_units\":{},\"train_rows_with_any_unknown_cost\":{}}},\"families\":[{}],\"rows\":[{}]}}\n",
        quoted(RSI_SPLIT_REPORT_SCHEMA),
        quoted(&result.manifest_id),
        quoted(&result.source_repo),
        quoted(&result.source_revision),
        quoted(&result.campaign_id),
        quoted(&result.cost_basis),
        quoted(env!("CARGO_PKG_VERSION")),
        p.total,
        p.train_total,
        p.held_out_val,
        p.held_out_lockbox,
        p.excluded_prior,
        p.exact_id_collision,
        p.content_key_leak,
        p.lineage_component_leak,
        p.quarantined_total,
        p.unknown_cost,
        p.duplicate,
        p.eligible,
        admin_fields.join(","),
        quoted(&kc.cryptographic_hash_field),
        kc.administrative_content_key_rows,
        kc.cryptographic_hash_content_key_rows,
        quoted(&kc.verification_boundary),
        cs.eligible_generation_units,
        cs.eligible_labeling_units,
        cs.eligible_filtering_units,
        cs.eligible_total_units,
        cs.eligible_explicit_zero_cost_rows,
        cs.all_train_known_cost_floor_units,
        fmt_opt_u64(cs.all_train_exact_total_units),
        cs.train_rows_with_any_unknown_cost,
        families.join(",\n"),
        rows.join(",\n")
    )
}

pub fn rsi_split_audit_summary_markdown(result: &RsiSplitAuditResult) -> String {
    let p = &result.population;
    let kc = &result.key_classification;
    let cs = &result.cost_summary;
    let mut text = format!(
        "# Data Lab RSI split quarantine report\n\nManifest `{}` targeting `{} @ {}` (campaign `{}`). Cost basis: {}.\n\n## Complete population accounting\n\n| Disposition | Count | Share of population |\n| --- | --- | --- |\n| `eligible` (train) | {} | {}/{} |\n| `exact_id_collision` (train quarantined) | {} | {}/{} |\n| `content_key_leak` (train quarantined) | {} | {}/{} |\n| `lineage_component_leak` (train quarantined) | {} | {}/{} |\n| `unknown_cost` (train excluded) | {} | {}/{} |\n| `duplicate` (train excluded) | {} | {}/{} |\n| `held_out_val` | {} | {}/{} |\n| `held_out_lockbox` | {} | {}/{} |\n| `excluded_prior` | {} | {}/{} |\n| **Total rows** | **{}** | **{}/{}** |\n",
        result.manifest_id,
        result.source_repo,
        result.source_revision,
        result.campaign_id,
        result.cost_basis,
        p.eligible,
        p.eligible,
        p.total,
        p.exact_id_collision,
        p.exact_id_collision,
        p.total,
        p.content_key_leak,
        p.content_key_leak,
        p.total,
        p.lineage_component_leak,
        p.lineage_component_leak,
        p.total,
        p.unknown_cost,
        p.unknown_cost,
        p.total,
        p.duplicate,
        p.duplicate,
        p.total,
        p.held_out_val,
        p.held_out_val,
        p.total,
        p.held_out_lockbox,
        p.held_out_lockbox,
        p.total,
        p.excluded_prior,
        p.excluded_prior,
        p.total,
        p.total,
        p.total,
        p.total,
    );

    text.push_str("\n## Family breakdown\n\n| Family | Total | Train | Eligible | Quarantined | Unknown cost | Duplicate | Protected |\n| --- | --- | --- | --- | --- | --- | --- | --- |\n");
    for f in &result.families {
        writeln!(
            text,
            "| `{}` | {} | {} | {} | {} | {} | {} | {} |",
            f.family,
            f.total_rows,
            f.train_rows,
            f.eligible_rows,
            f.quarantined_rows,
            f.unknown_cost_rows,
            f.duplicate_rows,
            f.protected_rows
        )
        .expect("String write");
    }

    writeln!(
        text,
        "\n## Cost accounting and key classification\n\n- Eligible training costs (known): generation={}, labeling={}, filtering={}, total={} (includes {} explicit zero-cost eligible row(s)).\n- All training rows known-cost floor: {}; exact total across all training rows: {} ({} training row(s) have at least one unknown cost field).\n- Administrative metadata fields: `{}`.\n- Cryptographic content-hash rows: {}; administrative metadata content-key rows: {}.\n- Boundary note: {}\n\nPrimary training reason precedence is mutually exclusive: `exact_id_collision` > `content_key_leak` > `lineage_component_leak` > `unknown_cost` > `duplicate` > `eligible`. Held-out labels and outcomes are absent and never rank or tune training records. Every input row is preserved in `results.json`. The empty `COMPLETE` marker means only that the artifact set was published.\n",
        cs.eligible_generation_units,
        cs.eligible_labeling_units,
        cs.eligible_filtering_units,
        cs.eligible_total_units,
        cs.eligible_explicit_zero_cost_rows,
        cs.all_train_known_cost_floor_units,
        cs.all_train_exact_total_units
            .map_or_else(|| "unknown (null)".into(), |v| v.to_string()),
        cs.train_rows_with_any_unknown_cost,
        kc.administrative_metadata_fields.join("`, `"),
        kc.cryptographic_hash_content_key_rows,
        kc.administrative_content_key_rows,
        kc.verification_boundary,
    )
    .expect("String write");

    text
}
