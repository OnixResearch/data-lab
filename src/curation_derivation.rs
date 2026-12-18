//! Purely functional corpus curation derivation chains with per-split early cutoff.
//!
//! Models corpus curation, deterministic filtering, content deduplication,
//! split-isolation, and exclusion accounting as a 5-stage derivation chain:
//!
//! `raw_experience_append -> deterministic_filter -> content_dedup -> split_isolation -> exclusion_accounting`
//!
//! No filesystem, clock, network, or learner side effects. Uses pure-Rust FIPS 180-4
//! SHA-256 (`crate::sha256::sha256_hex`) for canonical stage and partition digests.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::json::quoted;
use crate::sha256::sha256_hex;

pub const CURATION_DERIVATION_SCHEMA: &str = "data-lab.curation-derivation.v1";
pub const MAX_EXPERIENCE_RECORDS: usize = 4_096;
pub const MAX_ID_BYTES: usize = 128;
pub const MAX_CONTENT_BYTES: usize = 16_384;
pub const MAX_QUALITY_BPS: u32 = 10_000;

/// Dataset split participating in functional curation isolation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CurationSplit {
    Train,
    Val,
    Test,
}

impl CurationSplit {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Val => "val",
            Self::Test => "test",
        }
    }

    pub const fn is_lockbox(self) -> bool {
        matches!(self, Self::Val | Self::Test)
    }

    pub const fn all() -> [Self; 3] {
        [Self::Train, Self::Val, Self::Test]
    }
}

/// Ordered stages of the purely functional curation derivation chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CurationStage {
    RawExperienceAppend,
    DeterministicFilter,
    ContentDedup,
    SplitIsolation,
    ExclusionAccounting,
}

impl CurationStage {
    pub const fn name(self) -> &'static str {
        match self {
            Self::RawExperienceAppend => "raw_experience_append",
            Self::DeterministicFilter => "deterministic_filter",
            Self::ContentDedup => "content_dedup",
            Self::SplitIsolation => "split_isolation",
            Self::ExclusionAccounting => "exclusion_accounting",
        }
    }

    pub const fn all() -> [Self; 5] {
        [
            Self::RawExperienceAppend,
            Self::DeterministicFilter,
            Self::ContentDedup,
            Self::SplitIsolation,
            Self::ExclusionAccounting,
        ]
    }
}

/// Reason a raw experience record was excluded during deterministic curation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExclusionReason {
    EmptyOrShortContent,
    BelowQualityThreshold,
    SyntheticNoise,
    BlockedDomain,
    DuplicateWithinSplit,
}

impl ExclusionReason {
    pub const fn name(self) -> &'static str {
        match self {
            Self::EmptyOrShortContent => "empty_or_short_content",
            Self::BelowQualityThreshold => "below_quality_threshold",
            Self::SyntheticNoise => "synthetic_noise",
            Self::BlockedDomain => "blocked_domain",
            Self::DuplicateWithinSplit => "duplicate_within_split",
        }
    }
}

/// Deterministic filtering policy pinned into the curation derivation chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CurationFilterPolicy {
    pub min_quality_bps: u32,
    pub min_normalized_bytes: usize,
    pub drop_synthetic_noise: bool,
    pub blocked_domains: BTreeSet<String>,
}

impl Default for CurationFilterPolicy {
    fn default() -> Self {
        Self {
            min_quality_bps: 5_000,
            min_normalized_bytes: 4,
            drop_synthetic_noise: true,
            blocked_domains: BTreeSet::new(),
        }
    }
}

impl CurationFilterPolicy {
    pub fn canonical_digest(&self) -> String {
        let mut buf = Vec::new();
        push_tag(&mut buf, "data-lab.curation-policy.v1");
        push_u32(&mut buf, self.min_quality_bps);
        push_u64(&mut buf, self.min_normalized_bytes as u64);
        buf.push(u8::from(self.drop_synthetic_noise));
        push_u64(&mut buf, self.blocked_domains.len() as u64);
        for domain in &self.blocked_domains {
            push_str(&mut buf, domain);
        }
        sha256_hex(&buf)
    }
}

/// Raw append-only experience log entry fed into `raw_experience_append`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawExperienceRecord {
    pub record_id: String,
    pub split: CurationSplit,
    pub domain: String,
    pub family: String,
    pub raw_content: String,
    /// Deterministic quality score in integer basis points (`0..=10_000`).
    pub quality_score_bps: u32,
    /// Explicit synthetic-noise marker filtered when `drop_synthetic_noise` is enabled.
    pub synthetic_noise: bool,
}

impl RawExperienceRecord {
    /// Deterministic whitespace/ASCII-case normalization used for content deduplication
    /// and cross-split contamination detection.
    pub fn normalized_content(&self) -> String {
        normalize_content(&self.raw_content)
    }

    /// Canonical SHA-256 digest of the normalized item content.
    pub fn normalized_content_digest(&self) -> String {
        let normalized = self.normalized_content();
        let mut buf = Vec::with_capacity(normalized.len() + 40);
        push_tag(&mut buf, "data-lab.normalized-item.v1");
        push_str(&mut buf, &normalized);
        sha256_hex(&buf)
    }

    /// Canonical SHA-256 digest of the raw experience record as appended.
    pub fn raw_record_digest(&self) -> String {
        let mut buf = Vec::new();
        push_tag(&mut buf, "data-lab.raw-experience.v1");
        push_str(&mut buf, &self.record_id);
        push_str(&mut buf, self.split.name());
        push_str(&mut buf, &self.domain);
        push_str(&mut buf, &self.family);
        push_str(&mut buf, &self.raw_content);
        push_u32(&mut buf, self.quality_score_bps);
        buf.push(u8::from(self.synthetic_noise));
        sha256_hex(&buf)
    }
}

/// Fail-closed error taxonomy for purely functional curation derivations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CurationDerivationError {
    EmptyBatch,
    BatchTooLarge {
        count: usize,
        max: usize,
    },
    InvalidChainId(String),
    InvalidPolicy(String),
    InvalidRecord {
        record_id: String,
        reason: String,
    },
    DuplicateRecordId(String),
    CrossSplitContamination {
        content_digest: String,
        existing_split: CurationSplit,
        conflicting_split: CurationSplit,
        existing_record_id: String,
        conflicting_record_id: String,
    },
    ExclusionAccountingMismatch {
        input_count: usize,
        kept_count: usize,
        excluded_count: usize,
        detail: String,
    },
    DigestIntegrityViolation {
        stage: String,
        expected: String,
        actual: String,
    },
}

impl fmt::Display for CurationDerivationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyBatch => write!(f, "raw experience batch must contain at least one record"),
            Self::BatchTooLarge { count, max } => {
                write!(f, "raw experience batch size {count} exceeds limit {max}")
            }
            Self::InvalidChainId(id) => write!(f, "invalid curation chain id {id:?}"),
            Self::InvalidPolicy(reason) => write!(f, "invalid curation filter policy: {reason}"),
            Self::InvalidRecord { record_id, reason } => {
                write!(f, "invalid raw experience record {record_id:?}: {reason}")
            }
            Self::DuplicateRecordId(id) => write!(f, "duplicate record_id {id:?} in raw log"),
            Self::CrossSplitContamination {
                content_digest,
                existing_split,
                conflicting_split,
                existing_record_id,
                conflicting_record_id,
            } => write!(
                f,
                "cross-split contamination for normalized content {content_digest}: \
                 split {} (record {existing_record_id:?}) collides with split {} (record {conflicting_record_id:?})",
                existing_split.name(),
                conflicting_split.name()
            ),
            Self::ExclusionAccountingMismatch {
                input_count,
                kept_count,
                excluded_count,
                detail,
            } => write!(
                f,
                "exclusion accounting mismatch (kept={kept_count} + excluded={excluded_count} vs input={input_count}): {detail}"
            ),
            Self::DigestIntegrityViolation {
                stage,
                expected,
                actual,
            } => write!(
                f,
                "derivation digest integrity violation at {stage}: expected {expected}, got {actual}"
            ),
        }
    }
}

/// Content-addressed receipt for one stage of the curation derivation chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageDerivationReceipt {
    pub stage: CurationStage,
    pub input_digest: String,
    pub output_digest: String,
    pub derivation_id: String,
}

/// Canonical isolated split partition emitted by `split_isolation`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitIsolationPartition {
    pub split: CurationSplit,
    /// Canonical surviving `(content_digest, record_id)` pairs in sorted order.
    pub kept_record_ids: Vec<String>,
    /// Sorted unique normalized content digests surviving in this split.
    pub kept_content_digests: Vec<String>,
    pub kept_count: usize,
    pub excluded_filtered_count: usize,
    pub excluded_duplicate_count: usize,
    /// Content-addressed digest of the split's kept normalized payload set.
    /// Invariant to filtered/duplicate noise and to changes in other splits.
    pub canonical_digest: String,
    /// Downstream split artifact digest derived strictly from `(split, canonical_digest, policy_digest)`.
    pub downstream_artifact_digest: String,
}

/// Per-split accounting breakdown used inside `ExclusionAccountingReceipt`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SplitAccountingCounts {
    pub input_count: usize,
    pub kept_count: usize,
    pub filtered_count: usize,
    pub duplicate_count: usize,
}

impl SplitAccountingCounts {
    pub const fn excluded_count(self) -> usize {
        self.filtered_count + self.duplicate_count
    }
}

/// Conservation-checked accounting receipt emitted by `exclusion_accounting`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExclusionAccountingReceipt {
    pub input_count: usize,
    pub kept_count: usize,
    pub filtered_count: usize,
    pub duplicate_count: usize,
    pub excluded_count: usize,
    pub per_split: BTreeMap<CurationSplit, SplitAccountingCounts>,
    pub per_reason: BTreeMap<ExclusionReason, usize>,
    pub receipt_digest: String,
}

impl ExclusionAccountingReceipt {
    /// Fail-closed conservation & digest integrity verifier:
    /// guarantees `kept + excluded == input_count`, `filtered + duplicate == excluded`,
    /// per-reason totals match `excluded_count`, and per-split sums match global totals.
    pub fn verify_conservation(&self) -> Result<(), CurationDerivationError> {
        let Some(sum) = self.kept_count.checked_add(self.excluded_count) else {
            return Err(CurationDerivationError::ExclusionAccountingMismatch {
                input_count: self.input_count,
                kept_count: self.kept_count,
                excluded_count: self.excluded_count,
                detail: "kept_count + excluded_count overflowed usize".into(),
            });
        };
        if sum != self.input_count {
            return Err(CurationDerivationError::ExclusionAccountingMismatch {
                input_count: self.input_count,
                kept_count: self.kept_count,
                excluded_count: self.excluded_count,
                detail: "kept_count + excluded_count != input_count".into(),
            });
        }
        if self.filtered_count.checked_add(self.duplicate_count) != Some(self.excluded_count) {
            return Err(CurationDerivationError::ExclusionAccountingMismatch {
                input_count: self.input_count,
                kept_count: self.kept_count,
                excluded_count: self.excluded_count,
                detail: format!(
                    "filtered_count ({}) + duplicate_count ({}) != excluded_count ({})",
                    self.filtered_count, self.duplicate_count, self.excluded_count
                ),
            });
        }
        let reason_sum: usize = self.per_reason.values().copied().sum();
        if reason_sum != self.excluded_count {
            return Err(CurationDerivationError::ExclusionAccountingMismatch {
                input_count: self.input_count,
                kept_count: self.kept_count,
                excluded_count: self.excluded_count,
                detail: format!(
                    "sum of per_reason counts ({reason_sum}) != excluded_count ({})",
                    self.excluded_count
                ),
            });
        }
        let mut split_input = 0usize;
        let mut split_kept = 0usize;
        let mut split_filtered = 0usize;
        let mut split_duplicate = 0usize;
        for split in CurationSplit::all() {
            let Some(counts) = self.per_split.get(&split) else {
                return Err(CurationDerivationError::ExclusionAccountingMismatch {
                    input_count: self.input_count,
                    kept_count: self.kept_count,
                    excluded_count: self.excluded_count,
                    detail: format!("missing split {:?} in per_split accounting", split.name()),
                });
            };
            if counts.kept_count + counts.excluded_count() != counts.input_count {
                return Err(CurationDerivationError::ExclusionAccountingMismatch {
                    input_count: self.input_count,
                    kept_count: self.kept_count,
                    excluded_count: self.excluded_count,
                    detail: format!(
                        "split {} conservation failed: kept ({}) + excluded ({}) != input ({})",
                        split.name(),
                        counts.kept_count,
                        counts.excluded_count(),
                        counts.input_count
                    ),
                });
            }
            split_input += counts.input_count;
            split_kept += counts.kept_count;
            split_filtered += counts.filtered_count;
            split_duplicate += counts.duplicate_count;
        }
        if split_input != self.input_count
            || split_kept != self.kept_count
            || split_filtered != self.filtered_count
            || split_duplicate != self.duplicate_count
        {
            return Err(CurationDerivationError::ExclusionAccountingMismatch {
                input_count: self.input_count,
                kept_count: self.kept_count,
                excluded_count: self.excluded_count,
                detail: "per-split accounting totals do not equal global totals".into(),
            });
        }
        let recomputed = compute_accounting_digest(
            self.input_count,
            self.kept_count,
            self.filtered_count,
            self.duplicate_count,
            self.excluded_count,
            &self.per_split,
            &self.per_reason,
        );
        if recomputed != self.receipt_digest {
            return Err(CurationDerivationError::DigestIntegrityViolation {
                stage: CurationStage::ExclusionAccounting.name().into(),
                expected: recomputed,
                actual: self.receipt_digest.clone(),
            });
        }
        Ok(())
    }
}

/// Early-cutoff reuse status for one split during a curation rebase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitCutoffStatus {
    /// Split's post-isolation canonical digest is identical to the prior chain;
    /// zero downstream rebuild work is required.
    EarlyCutoffReused,
    /// Split's post-isolation canonical digest changed; downstream artifact rebuilt.
    Rebuilt,
}

impl SplitCutoffStatus {
    pub const fn name(self) -> &'static str {
        match self {
            Self::EarlyCutoffReused => "early_cutoff_reused",
            Self::Rebuilt => "rebuilt",
        }
    }
}

/// Result of rebasing a curation derivation chain against an updated raw experience log.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CurationRebaseResult {
    pub prior_chain_digest: String,
    pub next_chain: CurationDerivationChainV1,
    pub split_statuses: BTreeMap<CurationSplit, SplitCutoffStatus>,
    pub early_cutoff_splits: Vec<CurationSplit>,
    pub rebuilt_splits: Vec<CurationSplit>,
    pub downstream_rebuilds: usize,
    pub all_splits_early_cutoff: bool,
    pub rebase_digest: String,
}

/// Complete purely functional 5-stage corpus curation derivation chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CurationDerivationChainV1 {
    pub chain_id: String,
    pub policy: CurationFilterPolicy,
    pub policy_digest: String,
    pub raw_records: Vec<RawExperienceRecord>,
    pub stages: Vec<StageDerivationReceipt>,
    pub partitions: BTreeMap<CurationSplit, SplitIsolationPartition>,
    pub exclusion_accounting: ExclusionAccountingReceipt,
    pub chain_digest: String,
}

impl CurationDerivationChainV1 {
    /// Executes the 5-stage purely functional curation derivation chain:
    /// `raw_experience_append -> deterministic_filter -> content_dedup -> split_isolation -> exclusion_accounting`.
    pub fn derive(
        chain_id: impl Into<String>,
        policy: CurationFilterPolicy,
        records: &[RawExperienceRecord],
    ) -> Result<Self, CurationDerivationError> {
        let chain_id = chain_id.into();
        validate_chain_id(&chain_id)?;
        validate_policy(&policy)?;
        validate_records(records)?;

        let policy_digest = policy.canonical_digest();

        // Stage 1: raw_experience_append
        let raw_input_digest = {
            let mut buf = Vec::new();
            push_tag(&mut buf, "data-lab.stage-input.raw-append.v1");
            push_str(&mut buf, &chain_id);
            push_str(&mut buf, &policy_digest);
            sha256_hex(&buf)
        };
        let raw_output_digest = {
            let mut buf = Vec::new();
            push_tag(&mut buf, "data-lab.stage-output.raw-append.v1");
            push_u64(&mut buf, records.len() as u64);
            for record in records {
                push_str(&mut buf, &record.raw_record_digest());
            }
            sha256_hex(&buf)
        };
        let stage1 = build_stage_receipt(
            CurationStage::RawExperienceAppend,
            raw_input_digest,
            raw_output_digest,
        );

        // Stage 2: deterministic_filter
        let mut per_split_counts: BTreeMap<CurationSplit, SplitAccountingCounts> =
            CurationSplit::all()
                .into_iter()
                .map(|split| (split, SplitAccountingCounts::default()))
                .collect();
        let mut per_reason_counts: BTreeMap<ExclusionReason, usize> = BTreeMap::new();
        let mut filtered_survivors: Vec<(usize, String)> = Vec::new();
        let mut filtered_count = 0usize;

        for (idx, record) in records.iter().enumerate() {
            let split_counts = per_split_counts
                .get_mut(&record.split)
                .expect("all splits initialized");
            split_counts.input_count += 1;

            let normalized = record.normalized_content();
            let reason = if policy.drop_synthetic_noise && record.synthetic_noise {
                Some(ExclusionReason::SyntheticNoise)
            } else if policy.blocked_domains.contains(&record.domain) {
                Some(ExclusionReason::BlockedDomain)
            } else if normalized.len() < policy.min_normalized_bytes {
                Some(ExclusionReason::EmptyOrShortContent)
            } else if record.quality_score_bps < policy.min_quality_bps {
                Some(ExclusionReason::BelowQualityThreshold)
            } else {
                None
            };

            if let Some(reason) = reason {
                filtered_count += 1;
                split_counts.filtered_count += 1;
                *per_reason_counts.entry(reason).or_insert(0) += 1;
            } else {
                let content_digest = record.normalized_content_digest();
                filtered_survivors.push((idx, content_digest));
            }
        }

        let filter_output_digest = {
            let mut buf = Vec::new();
            push_tag(&mut buf, "data-lab.stage-output.deterministic-filter.v1");
            push_str(&mut buf, &policy_digest);
            push_u64(&mut buf, filtered_survivors.len() as u64);
            for (idx, content_digest) in &filtered_survivors {
                let rec = &records[*idx];
                push_str(&mut buf, rec.split.name());
                push_str(&mut buf, &rec.record_id);
                push_str(&mut buf, content_digest);
            }
            sha256_hex(&buf)
        };
        let stage2 = build_stage_receipt(
            CurationStage::DeterministicFilter,
            stage1.output_digest.clone(),
            filter_output_digest,
        );

        // Stage 3: content_dedup (per-split exact normalized content dedup)
        // We detect cross-split collisions in Stage 4 after per-split canonicalization,
        // preserving deterministic duplicate attribution within each split.
        let mut seen_within_split: BTreeSet<(CurationSplit, String)> = BTreeSet::new();
        let mut dedup_survivors: Vec<(usize, String)> = Vec::new();
        let mut duplicate_count = 0usize;

        for (idx, content_digest) in filtered_survivors {
            let rec = &records[idx];
            let key = (rec.split, content_digest.clone());
            if seen_within_split.insert(key) {
                dedup_survivors.push((idx, content_digest));
            } else {
                duplicate_count += 1;
                per_split_counts
                    .get_mut(&rec.split)
                    .expect("all splits initialized")
                    .duplicate_count += 1;
                *per_reason_counts
                    .entry(ExclusionReason::DuplicateWithinSplit)
                    .or_insert(0) += 1;
            }
        }

        let dedup_output_digest = {
            let mut buf = Vec::new();
            push_tag(&mut buf, "data-lab.stage-output.content-dedup.v1");
            push_u64(&mut buf, dedup_survivors.len() as u64);
            for (idx, content_digest) in &dedup_survivors {
                let rec = &records[*idx];
                push_str(&mut buf, rec.split.name());
                push_str(&mut buf, content_digest);
            }
            sha256_hex(&buf)
        };
        let stage3 = build_stage_receipt(
            CurationStage::ContentDedup,
            stage2.output_digest.clone(),
            dedup_output_digest,
        );

        // Stage 4: split_isolation — fail closed on ANY cross-split normalized content collision.
        // In particular, identical normalized content appearing across `train` and `val`/`test`
        // lockbox splits (or between `val` and `test`) immediately aborts derivation.
        let mut content_owner: BTreeMap<String, (CurationSplit, String)> = BTreeMap::new();
        let mut split_items: BTreeMap<CurationSplit, Vec<(String, String, String, String)>> =
            CurationSplit::all()
                .into_iter()
                .map(|split| (split, Vec::new()))
                .collect();

        for (idx, content_digest) in &dedup_survivors {
            let rec = &records[*idx];
            if let Some((existing_split, existing_record_id)) = content_owner.get(content_digest) {
                if *existing_split != rec.split {
                    return Err(CurationDerivationError::CrossSplitContamination {
                        content_digest: content_digest.clone(),
                        existing_split: *existing_split,
                        conflicting_split: rec.split,
                        existing_record_id: existing_record_id.clone(),
                        conflicting_record_id: rec.record_id.clone(),
                    });
                }
            } else {
                content_owner.insert(content_digest.clone(), (rec.split, rec.record_id.clone()));
            }

            per_split_counts
                .get_mut(&rec.split)
                .expect("all splits initialized")
                .kept_count += 1;
            split_items
                .get_mut(&rec.split)
                .expect("all splits initialized")
                .push((
                    content_digest.clone(),
                    rec.record_id.clone(),
                    rec.domain.clone(),
                    rec.family.clone(),
                ));
        }

        let mut partitions = BTreeMap::new();
        for split in CurationSplit::all() {
            let mut items = split_items.remove(&split).expect("all splits initialized");
            // Sort by (content_digest, record_id) so partition canonical digest is
            // order-invariant over equivalent surviving items.
            items.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            let canonical_digest = compute_split_canonical_digest(split, &items);
            let downstream_artifact_digest =
                compute_downstream_artifact_digest(split, &canonical_digest, &policy_digest);
            let counts = per_split_counts[&split];
            let kept_content_digests: Vec<String> = items.iter().map(|i| i.0.clone()).collect();
            let kept_record_ids: Vec<String> = items.iter().map(|i| i.1.clone()).collect();

            partitions.insert(
                split,
                SplitIsolationPartition {
                    split,
                    kept_record_ids,
                    kept_content_digests,
                    kept_count: counts.kept_count,
                    excluded_filtered_count: counts.filtered_count,
                    excluded_duplicate_count: counts.duplicate_count,
                    canonical_digest,
                    downstream_artifact_digest,
                },
            );
        }

        let isolation_output_digest = {
            let mut buf = Vec::new();
            push_tag(&mut buf, "data-lab.stage-output.split-isolation.v1");
            for split in CurationSplit::all() {
                let part = &partitions[&split];
                push_str(&mut buf, split.name());
                push_str(&mut buf, &part.canonical_digest);
                push_str(&mut buf, &part.downstream_artifact_digest);
            }
            sha256_hex(&buf)
        };
        let stage4 = build_stage_receipt(
            CurationStage::SplitIsolation,
            stage3.output_digest.clone(),
            isolation_output_digest,
        );

        // Stage 5: exclusion_accounting
        let input_count = records.len();
        let kept_count = dedup_survivors.len();
        let excluded_count = filtered_count + duplicate_count;
        let receipt_digest = compute_accounting_digest(
            input_count,
            kept_count,
            filtered_count,
            duplicate_count,
            excluded_count,
            &per_split_counts,
            &per_reason_counts,
        );
        let exclusion_accounting = ExclusionAccountingReceipt {
            input_count,
            kept_count,
            filtered_count,
            duplicate_count,
            excluded_count,
            per_split: per_split_counts,
            per_reason: per_reason_counts,
            receipt_digest: receipt_digest.clone(),
        };
        exclusion_accounting.verify_conservation()?;

        let stage5 = build_stage_receipt(
            CurationStage::ExclusionAccounting,
            stage4.output_digest.clone(),
            receipt_digest,
        );

        let stages = vec![stage1, stage2, stage3, stage4, stage5];
        let chain_digest = compute_chain_digest(
            &chain_id,
            &policy_digest,
            &stages,
            &partitions,
            &exclusion_accounting,
        );

        Ok(Self {
            chain_id,
            policy,
            policy_digest,
            raw_records: records.to_vec(),
            stages,
            partitions,
            exclusion_accounting,
            chain_digest,
        })
    }

    /// Appends a new raw experience batch onto this chain's raw log and computes
    /// per-split canonical digest early cutoff against `self`.
    pub fn rebase_with_append(
        &self,
        appended_records: &[RawExperienceRecord],
    ) -> Result<CurationRebaseResult, CurationDerivationError> {
        let mut combined = Vec::with_capacity(self.raw_records.len() + appended_records.len());
        combined.extend(self.raw_records.iter().cloned());
        combined.extend(appended_records.iter().cloned());
        self.rebase_against_log(&combined)
    }

    /// Re-derives the curation chain for `next_records` and compares each split's
    /// canonical digest against `self` to determine early-cutoff reuse vs rebuild.
    pub fn rebase_against_log(
        &self,
        next_records: &[RawExperienceRecord],
    ) -> Result<CurationRebaseResult, CurationDerivationError> {
        self.verify()?;
        let next_chain = Self::derive(self.chain_id.clone(), self.policy.clone(), next_records)?;

        let mut split_statuses = BTreeMap::new();
        let mut early_cutoff_splits = Vec::new();
        let mut rebuilt_splits = Vec::new();

        for split in CurationSplit::all() {
            let prior_part = &self.partitions[&split];
            let next_part = &next_chain.partitions[&split];
            if prior_part.canonical_digest == next_part.canonical_digest
                && prior_part.downstream_artifact_digest == next_part.downstream_artifact_digest
            {
                split_statuses.insert(split, SplitCutoffStatus::EarlyCutoffReused);
                early_cutoff_splits.push(split);
            } else {
                split_statuses.insert(split, SplitCutoffStatus::Rebuilt);
                rebuilt_splits.push(split);
            }
        }

        let downstream_rebuilds = rebuilt_splits.len();
        let all_splits_early_cutoff = downstream_rebuilds == 0;
        let rebase_digest = {
            let mut buf = Vec::new();
            push_tag(&mut buf, "data-lab.curation-rebase.v1");
            push_str(&mut buf, &self.chain_digest);
            push_str(&mut buf, &next_chain.chain_digest);
            for split in CurationSplit::all() {
                push_str(&mut buf, split.name());
                push_str(&mut buf, split_statuses[&split].name());
            }
            sha256_hex(&buf)
        };

        Ok(CurationRebaseResult {
            prior_chain_digest: self.chain_digest.clone(),
            next_chain,
            split_statuses,
            early_cutoff_splits,
            rebuilt_splits,
            downstream_rebuilds,
            all_splits_early_cutoff,
            rebase_digest,
        })
    }

    /// Fail-closed integrity check verifying accounting conservation, stage linkages,
    /// partition digests, and overall chain digest.
    pub fn verify(&self) -> Result<(), CurationDerivationError> {
        self.exclusion_accounting.verify_conservation()?;
        if self.stages.len() != 5 {
            return Err(CurationDerivationError::DigestIntegrityViolation {
                stage: "stage_count".into(),
                expected: "5".into(),
                actual: self.stages.len().to_string(),
            });
        }
        let expected_stages = CurationStage::all();
        for (idx, expected_stage) in expected_stages.iter().enumerate() {
            let stage = &self.stages[idx];
            if stage.stage != *expected_stage {
                return Err(CurationDerivationError::DigestIntegrityViolation {
                    stage: expected_stage.name().into(),
                    expected: expected_stage.name().into(),
                    actual: stage.stage.name().into(),
                });
            }
            let recomputed_id =
                compute_stage_derivation_id(stage.stage, &stage.input_digest, &stage.output_digest);
            if recomputed_id != stage.derivation_id {
                return Err(CurationDerivationError::DigestIntegrityViolation {
                    stage: stage.stage.name().into(),
                    expected: recomputed_id,
                    actual: stage.derivation_id.clone(),
                });
            }
            if idx > 0 && stage.input_digest != self.stages[idx - 1].output_digest {
                return Err(CurationDerivationError::DigestIntegrityViolation {
                    stage: stage.stage.name().into(),
                    expected: self.stages[idx - 1].output_digest.clone(),
                    actual: stage.input_digest.clone(),
                });
            }
        }
        let recomputed_chain = compute_chain_digest(
            &self.chain_id,
            &self.policy_digest,
            &self.stages,
            &self.partitions,
            &self.exclusion_accounting,
        );
        if recomputed_chain != self.chain_digest {
            return Err(CurationDerivationError::DigestIntegrityViolation {
                stage: "chain_digest".into(),
                expected: recomputed_chain,
                actual: self.chain_digest.clone(),
            });
        }
        Ok(())
    }

    /// Deterministic canonical JSON representation for evidence/receipt emission.
    pub fn to_canonical_json(&self) -> String {
        let mut stages_json = Vec::with_capacity(self.stages.len());
        for s in &self.stages {
            stages_json.push(format!(
                "{{\"stage\":{},\"input_digest\":{},\"output_digest\":{},\"derivation_id\":{}}}",
                quoted(s.stage.name()),
                quoted(&s.input_digest),
                quoted(&s.output_digest),
                quoted(&s.derivation_id),
            ));
        }
        let mut parts_json = Vec::with_capacity(3);
        for split in CurationSplit::all() {
            let p = &self.partitions[&split];
            parts_json.push(format!(
                "{}:{{\"kept_count\":{},\"excluded_filtered_count\":{},\"excluded_duplicate_count\":{},\"canonical_digest\":{},\"downstream_artifact_digest\":{}}}",
                quoted(split.name()),
                p.kept_count,
                p.excluded_filtered_count,
                p.excluded_duplicate_count,
                quoted(&p.canonical_digest),
                quoted(&p.downstream_artifact_digest),
            ));
        }
        format!(
            "{{\"schema\":{},\"chain_id\":{},\"policy_digest\":{},\"chain_digest\":{},\"stages\":[{}],\"partitions\":{{{}}},\"exclusion_accounting\":{{\"input_count\":{},\"kept_count\":{},\"filtered_count\":{},\"duplicate_count\":{},\"excluded_count\":{},\"receipt_digest\":{}}}}}",
            quoted(CURATION_DERIVATION_SCHEMA),
            quoted(&self.chain_id),
            quoted(&self.policy_digest),
            quoted(&self.chain_digest),
            stages_json.join(","),
            parts_json.join(","),
            self.exclusion_accounting.input_count,
            self.exclusion_accounting.kept_count,
            self.exclusion_accounting.filtered_count,
            self.exclusion_accounting.duplicate_count,
            self.exclusion_accounting.excluded_count,
            quoted(&self.exclusion_accounting.receipt_digest),
        )
    }
}

pub fn normalize_content(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_space = true;
    for ch in raw.chars() {
        if ch.is_ascii_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch.to_ascii_lowercase());
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn validate_chain_id(chain_id: &str) -> Result<(), CurationDerivationError> {
    if chain_id.is_empty()
        || chain_id.len() > MAX_ID_BYTES
        || !chain_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(CurationDerivationError::InvalidChainId(chain_id.into()));
    }
    Ok(())
}

fn validate_policy(policy: &CurationFilterPolicy) -> Result<(), CurationDerivationError> {
    if policy.min_quality_bps > MAX_QUALITY_BPS {
        return Err(CurationDerivationError::InvalidPolicy(format!(
            "min_quality_bps {} exceeds {MAX_QUALITY_BPS}",
            policy.min_quality_bps
        )));
    }
    if policy.min_normalized_bytes > MAX_CONTENT_BYTES {
        return Err(CurationDerivationError::InvalidPolicy(format!(
            "min_normalized_bytes {} exceeds {MAX_CONTENT_BYTES}",
            policy.min_normalized_bytes
        )));
    }
    Ok(())
}

fn validate_records(records: &[RawExperienceRecord]) -> Result<(), CurationDerivationError> {
    if records.is_empty() {
        return Err(CurationDerivationError::EmptyBatch);
    }
    if records.len() > MAX_EXPERIENCE_RECORDS {
        return Err(CurationDerivationError::BatchTooLarge {
            count: records.len(),
            max: MAX_EXPERIENCE_RECORDS,
        });
    }
    let mut seen_ids = BTreeSet::new();
    for rec in records {
        if rec.record_id.is_empty() || rec.record_id.len() > MAX_ID_BYTES {
            return Err(CurationDerivationError::InvalidRecord {
                record_id: rec.record_id.clone(),
                reason: "record_id must be 1..=128 bytes".into(),
            });
        }
        if !seen_ids.insert(rec.record_id.as_str()) {
            return Err(CurationDerivationError::DuplicateRecordId(
                rec.record_id.clone(),
            ));
        }
        if rec.domain.is_empty() || rec.domain.len() > MAX_ID_BYTES {
            return Err(CurationDerivationError::InvalidRecord {
                record_id: rec.record_id.clone(),
                reason: "domain must be 1..=128 bytes".into(),
            });
        }
        if rec.family.is_empty() || rec.family.len() > MAX_ID_BYTES {
            return Err(CurationDerivationError::InvalidRecord {
                record_id: rec.record_id.clone(),
                reason: "family must be 1..=128 bytes".into(),
            });
        }
        if rec.raw_content.len() > MAX_CONTENT_BYTES {
            return Err(CurationDerivationError::InvalidRecord {
                record_id: rec.record_id.clone(),
                reason: format!("raw_content exceeds {MAX_CONTENT_BYTES} bytes"),
            });
        }
        if rec.quality_score_bps > MAX_QUALITY_BPS {
            return Err(CurationDerivationError::InvalidRecord {
                record_id: rec.record_id.clone(),
                reason: format!(
                    "quality_score_bps {} exceeds {MAX_QUALITY_BPS}",
                    rec.quality_score_bps
                ),
            });
        }
    }
    Ok(())
}

fn build_stage_receipt(
    stage: CurationStage,
    input_digest: String,
    output_digest: String,
) -> StageDerivationReceipt {
    let derivation_id = compute_stage_derivation_id(stage, &input_digest, &output_digest);
    StageDerivationReceipt {
        stage,
        input_digest,
        output_digest,
        derivation_id,
    }
}

fn compute_stage_derivation_id(
    stage: CurationStage,
    input_digest: &str,
    output_digest: &str,
) -> String {
    let mut buf = Vec::new();
    push_tag(&mut buf, "data-lab.stage-derivation.v1");
    push_str(&mut buf, stage.name());
    push_str(&mut buf, input_digest);
    push_str(&mut buf, output_digest);
    sha256_hex(&buf)
}

fn compute_split_canonical_digest(
    split: CurationSplit,
    sorted_items: &[(String, String, String, String)],
) -> String {
    let mut buf = Vec::new();
    push_tag(&mut buf, "data-lab.split-partition.v1");
    push_str(&mut buf, split.name());
    push_u64(&mut buf, sorted_items.len() as u64);
    for (content_digest, record_id, domain, family) in sorted_items {
        push_str(&mut buf, content_digest);
        push_str(&mut buf, record_id);
        push_str(&mut buf, domain);
        push_str(&mut buf, family);
    }
    sha256_hex(&buf)
}

fn compute_downstream_artifact_digest(
    split: CurationSplit,
    canonical_digest: &str,
    policy_digest: &str,
) -> String {
    let mut buf = Vec::new();
    push_tag(&mut buf, "data-lab.split-downstream-artifact.v1");
    push_str(&mut buf, split.name());
    push_str(&mut buf, canonical_digest);
    push_str(&mut buf, policy_digest);
    sha256_hex(&buf)
}

fn compute_accounting_digest(
    input_count: usize,
    kept_count: usize,
    filtered_count: usize,
    duplicate_count: usize,
    excluded_count: usize,
    per_split: &BTreeMap<CurationSplit, SplitAccountingCounts>,
    per_reason: &BTreeMap<ExclusionReason, usize>,
) -> String {
    let mut buf = Vec::new();
    push_tag(&mut buf, "data-lab.exclusion-accounting.v1");
    push_u64(&mut buf, input_count as u64);
    push_u64(&mut buf, kept_count as u64);
    push_u64(&mut buf, filtered_count as u64);
    push_u64(&mut buf, duplicate_count as u64);
    push_u64(&mut buf, excluded_count as u64);
    for (split, counts) in per_split {
        push_str(&mut buf, split.name());
        push_u64(&mut buf, counts.input_count as u64);
        push_u64(&mut buf, counts.kept_count as u64);
        push_u64(&mut buf, counts.filtered_count as u64);
        push_u64(&mut buf, counts.duplicate_count as u64);
    }
    for (reason, count) in per_reason {
        push_str(&mut buf, reason.name());
        push_u64(&mut buf, *count as u64);
    }
    sha256_hex(&buf)
}

fn compute_chain_digest(
    chain_id: &str,
    policy_digest: &str,
    stages: &[StageDerivationReceipt],
    partitions: &BTreeMap<CurationSplit, SplitIsolationPartition>,
    accounting: &ExclusionAccountingReceipt,
) -> String {
    let mut buf = Vec::new();
    push_tag(&mut buf, CURATION_DERIVATION_SCHEMA);
    push_str(&mut buf, chain_id);
    push_str(&mut buf, policy_digest);
    for s in stages {
        push_str(&mut buf, s.stage.name());
        push_str(&mut buf, &s.derivation_id);
    }
    for split in CurationSplit::all() {
        let p = &partitions[&split];
        push_str(&mut buf, split.name());
        push_str(&mut buf, &p.canonical_digest);
        push_str(&mut buf, &p.downstream_artifact_digest);
    }
    push_str(&mut buf, &accounting.receipt_digest);
    sha256_hex(&buf)
}

fn push_tag(buf: &mut Vec<u8>, tag: &str) {
    buf.extend_from_slice(tag.as_bytes());
    buf.push(0);
}

fn push_str(buf: &mut Vec<u8>, value: &str) {
    push_u64(buf, value.len() as u64);
    buf.extend_from_slice(value.as_bytes());
}

fn push_u32(buf: &mut Vec<u8>, value: u32) {
    buf.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(buf: &mut Vec<u8>, value: u64) {
    buf.extend_from_slice(&value.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(
        id: &str,
        split: CurationSplit,
        domain: &str,
        family: &str,
        content: &str,
        quality_bps: u32,
        synthetic_noise: bool,
    ) -> RawExperienceRecord {
        RawExperienceRecord {
            record_id: id.into(),
            split,
            domain: domain.into(),
            family: family.into(),
            raw_content: content.into(),
            quality_score_bps: quality_bps,
            synthetic_noise,
        }
    }

    fn base_corpus() -> Vec<RawExperienceRecord> {
        vec![
            rec(
                "tr-1",
                CurationSplit::Train,
                "rust",
                "fam-a",
                "fn add(a: i32, b: i32) -> i32 { a + b }",
                9_100,
                false,
            ),
            rec(
                "tr-2",
                CurationSplit::Train,
                "rust",
                "fam-b",
                "fn mul(a: i32, b: i32) -> i32 { a * b }",
                8_700,
                false,
            ),
            rec(
                "tr-dup",
                CurationSplit::Train,
                "rust",
                "fam-a",
                "  FN  add(a: i32, b: i32) -> i32 { a + b }  ",
                9_000,
                false,
            ),
            rec(
                "tr-lowq",
                CurationSplit::Train,
                "rust",
                "fam-c",
                "low quality snippet",
                2_000,
                false,
            ),
            rec(
                "val-1",
                CurationSplit::Val,
                "math",
                "fam-v1",
                "lemma assoc(x, y, z): (x + y) + z = x + (y + z)",
                9_400,
                false,
            ),
            rec(
                "test-1",
                CurationSplit::Test,
                "systems",
                "fam-t1",
                "invariant single_vcpu_schedule_deterministic",
                9_800,
                false,
            ),
        ]
    }

    #[test]
    fn clean_curation_derivation_chain_executes_all_five_stages_and_conserves_counts() {
        let policy = CurationFilterPolicy::default();
        let records = base_corpus();
        let chain =
            CurationDerivationChainV1::derive("wave3-curation-v1", policy.clone(), &records)
                .expect("clean curation should succeed");

        assert_eq!(chain.stages.len(), 5);
        assert_eq!(
            chain.stages.iter().map(|s| s.stage).collect::<Vec<_>>(),
            CurationStage::all().to_vec()
        );
        assert_eq!(chain.exclusion_accounting.input_count, 6);
        assert_eq!(chain.exclusion_accounting.kept_count, 4);
        assert_eq!(chain.exclusion_accounting.filtered_count, 1);
        assert_eq!(chain.exclusion_accounting.duplicate_count, 1);
        assert_eq!(chain.exclusion_accounting.excluded_count, 2);
        assert_eq!(
            chain.exclusion_accounting.kept_count + chain.exclusion_accounting.excluded_count,
            chain.exclusion_accounting.input_count
        );
        assert_eq!(chain.partitions[&CurationSplit::Train].kept_count, 2);
        assert_eq!(chain.partitions[&CurationSplit::Val].kept_count, 1);
        assert_eq!(chain.partitions[&CurationSplit::Test].kept_count, 1);
        chain.verify().expect("chain integrity must verify");

        // Exact replay determinism.
        let replay = CurationDerivationChainV1::derive("wave3-curation-v1", policy, &records)
            .expect("replay should succeed");
        assert_eq!(chain.chain_digest, replay.chain_digest);
        assert_eq!(chain.to_canonical_json(), replay.to_canonical_json());
    }

    #[test]
    fn noise_and_duplicate_only_append_hits_full_early_cutoff_across_all_splits() {
        let mut policy = CurationFilterPolicy::default();
        policy.blocked_domains.insert("spam".into());

        let base = CurationDerivationChainV1::derive("wave3-cutoff-noise", policy, &base_corpus())
            .expect("base derivation should succeed");

        let noise_batch = vec![
            rec(
                "noise-1",
                CurationSplit::Train,
                "rust",
                "fam-n1",
                "synthetic junk payload",
                9_900,
                true,
            ),
            rec(
                "noise-2",
                CurationSplit::Val,
                "spam",
                "fam-n2",
                "blocked domain payload",
                9_500,
                false,
            ),
            rec(
                "noise-3",
                CurationSplit::Test,
                "systems",
                "fam-t1",
                "  INVARIANT single_vcpu_schedule_deterministic ",
                9_800,
                false,
            ),
            rec(
                "noise-4",
                CurationSplit::Test,
                "systems",
                "fam-n4",
                "  x ",
                9_800,
                false,
            ),
        ];

        let rebased = base
            .rebase_with_append(&noise_batch)
            .expect("noise append rebase should succeed");

        assert!(rebased.all_splits_early_cutoff);
        assert_eq!(rebased.downstream_rebuilds, 0);
        assert!(rebased.rebuilt_splits.is_empty());
        assert_eq!(
            rebased.early_cutoff_splits,
            vec![
                CurationSplit::Train,
                CurationSplit::Val,
                CurationSplit::Test
            ]
        );
        for split in CurationSplit::all() {
            assert_eq!(
                base.partitions[&split].canonical_digest,
                rebased.next_chain.partitions[&split].canonical_digest
            );
            assert_eq!(
                base.partitions[&split].downstream_artifact_digest,
                rebased.next_chain.partitions[&split].downstream_artifact_digest
            );
        }
        assert_eq!(rebased.next_chain.exclusion_accounting.input_count, 10);
        assert_eq!(rebased.next_chain.exclusion_accounting.kept_count, 4);
        assert_eq!(rebased.next_chain.exclusion_accounting.excluded_count, 6);
        rebased.next_chain.verify().expect("rebased chain verifies");
    }

    #[test]
    fn single_split_train_update_reuses_val_and_test_via_early_cutoff() {
        let base = CurationDerivationChainV1::derive(
            "wave3-cutoff-single-split",
            CurationFilterPolicy::default(),
            &base_corpus(),
        )
        .expect("base derivation should succeed");

        let train_only_batch = vec![rec(
            "tr-new-1",
            CurationSplit::Train,
            "rust",
            "fam-d",
            "fn sub(a: i32, b: i32) -> i32 { a - b }",
            9_300,
            false,
        )];

        let rebased = base
            .rebase_with_append(&train_only_batch)
            .expect("train-only rebase should succeed");

        assert!(!rebased.all_splits_early_cutoff);
        assert_eq!(rebased.downstream_rebuilds, 1);
        assert_eq!(rebased.rebuilt_splits, vec![CurationSplit::Train]);
        assert_eq!(
            rebased.early_cutoff_splits,
            vec![CurationSplit::Val, CurationSplit::Test]
        );
        assert_eq!(
            rebased.split_statuses[&CurationSplit::Train],
            SplitCutoffStatus::Rebuilt
        );
        assert_eq!(
            rebased.split_statuses[&CurationSplit::Val],
            SplitCutoffStatus::EarlyCutoffReused
        );
        assert_eq!(
            rebased.split_statuses[&CurationSplit::Test],
            SplitCutoffStatus::EarlyCutoffReused
        );
        assert_ne!(
            base.partitions[&CurationSplit::Train].canonical_digest,
            rebased.next_chain.partitions[&CurationSplit::Train].canonical_digest
        );
        assert_eq!(
            base.partitions[&CurationSplit::Val].downstream_artifact_digest,
            rebased.next_chain.partitions[&CurationSplit::Val].downstream_artifact_digest
        );
        assert_eq!(
            base.partitions[&CurationSplit::Test].downstream_artifact_digest,
            rebased.next_chain.partitions[&CurationSplit::Test].downstream_artifact_digest
        );
    }

    #[test]
    fn fails_closed_on_cross_split_contamination_train_vs_lockbox() {
        let base = CurationDerivationChainV1::derive(
            "wave3-contamination",
            CurationFilterPolicy::default(),
            &base_corpus(),
        )
        .expect("base derivation should succeed");

        // Normalized collision against `test-1` leaked into `train`.
        let leaked_test_into_train = vec![rec(
            "tr-leak-test",
            CurationSplit::Train,
            "systems",
            "fam-leak",
            "  INVARIANT   single_vcpu_schedule_deterministic\n",
            9_500,
            false,
        )];
        let err = base
            .rebase_with_append(&leaked_test_into_train)
            .expect_err("train/test normalized collision must fail closed");
        assert!(matches!(
            err,
            CurationDerivationError::CrossSplitContamination {
                existing_split: CurationSplit::Test,
                conflicting_split: CurationSplit::Train,
                ..
            }
        ));

        // Normalized collision against `val-1` leaked into `train`.
        let leaked_val_into_train = vec![rec(
            "tr-leak-val",
            CurationSplit::Train,
            "math",
            "fam-leak-v",
            "LEMMA assoc(x, y, z): (x + y) + z = x + (y + z)",
            9_500,
            false,
        )];
        let err_val = base
            .rebase_with_append(&leaked_val_into_train)
            .expect_err("train/val normalized collision must fail closed");
        assert!(matches!(
            err_val,
            CurationDerivationError::CrossSplitContamination {
                existing_split: CurationSplit::Val,
                conflicting_split: CurationSplit::Train,
                ..
            }
        ));
    }

    #[test]
    fn fails_closed_on_exclusion_accounting_conservation_mismatch() {
        let mut chain = CurationDerivationChainV1::derive(
            "wave3-accounting-tamper",
            CurationFilterPolicy::default(),
            &base_corpus(),
        )
        .expect("base derivation should succeed");

        // Tamper excluded_count so kept + excluded != input_count.
        chain.exclusion_accounting.excluded_count += 1;
        let err = chain
            .exclusion_accounting
            .verify_conservation()
            .expect_err("kept + excluded != input_count must fail closed");
        assert!(matches!(
            err,
            CurationDerivationError::ExclusionAccountingMismatch { .. }
        ));
        assert!(matches!(
            chain.verify(),
            Err(CurationDerivationError::ExclusionAccountingMismatch { .. })
        ));
    }
}
