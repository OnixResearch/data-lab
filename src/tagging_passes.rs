//! Pure, bounded comparison of first-pass item tagging versus two-stage
//! folder-rulebook filing on a frozen authored fixture (`#13`).
//!
//! Pins `data-lab @ b669405fa4bb0582963de8e1340c53bf5f67707d` and Zach Lieberman's
//! three X posts as unverified, non-gating author claims. Keeps gold folder
//! labels out of both filer and rule-author inputs, requires the rule-author
//! to read folder summaries only (never held-out gold labels or filed items),
//! forbids X/Instagram scraping and paid provider APIs, handles unavailable
//! models cleanly (`unsupported_model_unavailable`), computes exact agreement,
//! precision, recall, F1, over-filing, under-filing, abstention, inter-pass
//! disagreement, exact evaluated-set-gated paired deltas, amortized
//! rule-authoring labeling cost under `#3` (`unknown != 0`, definite budget
//! overflow checked BEFORE `inconclusive_incomplete_cost`), and separate
//! downstream held-out cohort outcomes.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;

use crate::json::{
    as_object, fmt_opt_i64, fmt_opt_u64, opt_quoted, opt_str, opt_u64, parse_json, quoted,
    reject_unknown_keys, req_array, req_bool, req_object, req_str, req_u64, JsonObject, JsonValue,
};
use crate::rsi_splits::is_sha256_hex;
use crate::sha256::sha256_hex;

pub const TAGGING_PASSES_INPUT_SCHEMA: &str = "data-lab.tagging-passes-comparison-input.v1";
pub const TAGGING_PASSES_REPORT_SCHEMA: &str = "data-lab.tagging-passes-comparison.v1";

pub const PINNED_REVIEWED_DATA_LAB_COMMIT: &str = "b669405fa4bb0582963de8e1340c53bf5f67707d";
pub const MAX_FOLDERS: usize = 32;
pub const MAX_ITEMS: usize = 128;
pub const MAX_ARMS: usize = 8;
pub const MAX_DOWNSTREAM_COHORTS: usize = 8;
pub const MAX_DOWNSTREAM_PLANNED: u64 = 1_000_000;
pub const MAX_FIELD_BYTES: usize = 256;
pub const MAX_TEXT_BYTES: usize = 1_024;
pub const MAX_COST_UNITS: u64 = 10_000_000;

fn bounded(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_FIELD_BYTES
}

fn bounded_text(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_TEXT_BYTES
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TaggingArmKind {
    FirstPassItemTagging,
    TwoStageFolderRulebook,
}

impl TaggingArmKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::FirstPassItemTagging => "first_pass_item_tagging",
            Self::TwoStageFolderRulebook => "two_stage_folder_rulebook",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "first_pass_item_tagging" => Ok(Self::FirstPassItemTagging),
            "two_stage_folder_rulebook" => Ok(Self::TwoStageFolderRulebook),
            _ => Err(format!(
                "invalid tagging arm kind {value:?}; expected first_pass_item_tagging or two_stage_folder_rulebook"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TaggingModelBackend {
    DeterministicStub,
    LocalModel,
    Unavailable,
}

impl TaggingModelBackend {
    pub fn name(self) -> &'static str {
        match self {
            Self::DeterministicStub => "deterministic_stub",
            Self::LocalModel => "local_model",
            Self::Unavailable => "unavailable",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "deterministic_stub" => Ok(Self::DeterministicStub),
            "local_model" => Ok(Self::LocalModel),
            "unavailable" => Ok(Self::Unavailable),
            _ => Err(format!(
                "invalid model_backend {value:?}; paid provider APIs and scrapers are forbidden (expected deterministic_stub, local_model, or unavailable)"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ItemFilingStatus {
    Filed,
    Abstained,
    UnsupportedOrFailed,
}

impl ItemFilingStatus {
    pub fn name(self) -> &'static str {
        match self {
            Self::Filed => "filed",
            Self::Abstained => "abstained",
            Self::UnsupportedOrFailed => "unsupported_or_failed",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "filed" => Ok(Self::Filed),
            "abstained" => Ok(Self::Abstained),
            "unsupported_or_failed" => Ok(Self::UnsupportedOrFailed),
            _ => Err(format!("invalid item filing status {value:?}")),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaggingSourcePins {
    pub reviewed_data_lab_commit: String,
    pub explanation_post_url: String,
    pub quoted_sorting_post_url: String,
    pub earlier_tool_post_url: String,
    pub author_claimed_items: u64,
    pub author_claimed_api_usd_approx: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FolderNode {
    pub folder_id: String,
    pub parent_folder_id: Option<String>,
    pub folder_summary: String,
    pub gold_include_intent: String,
    pub gold_exclude_intent: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthoredArchiveItem {
    pub item_id: String,
    pub family: String,
    pub item_text: String,
    pub declared_content_sha256: String,
    pub gold_folders: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthoredFolderRule {
    pub folder_id: String,
    pub include_rule: String,
    pub exclude_rule: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ItemFilingPrediction {
    pub item_id: String,
    pub status: ItemFilingStatus,
    pub predicted_folders: Vec<String>,
    pub detail: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DownstreamCohortOutcome {
    pub cohort_id: String,
    pub planned: u64,
    pub passed: u64,
    pub failed: u64,
    pub timeouts: u64,
    pub unverified_unknown: u64,
    pub missing: u64,
}

impl DownstreamCohortOutcome {
    pub fn pass_rate_bps(&self) -> u64 {
        if self.planned == 0 {
            0
        } else {
            ((u128::from(self.passed) * 10_000) / u128::from(self.planned)) as u64
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaggingArmCosts {
    pub rule_authoring_calls: u64,
    pub filing_calls: u64,
    pub rule_authoring_tokens: Option<u64>,
    pub filing_tokens: Option<u64>,
    pub rule_authoring_cost_units: Option<u64>,
    pub filing_cost_units: Option<u64>,
    pub compute_cost_units: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaggingArmSpec {
    pub arm_id: String,
    pub kind: TaggingArmKind,
    pub model_backend: TaggingModelBackend,
    pub model_identity: String,
    pub adapter_saw_gold_labels: bool,
    pub rule_author_saw_gold_labels: bool,
    pub rule_author_saw_filed_items: bool,
    pub rulebook_used: bool,
    pub authored_rules: Vec<AuthoredFolderRule>,
    pub costs: TaggingArmCosts,
    pub predictions: Vec<ItemFilingPrediction>,
    pub downstream_cohorts: Vec<DownstreamCohortOutcome>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaggingBudgets {
    pub matched_labeling_budget_units: u64,
    pub matched_compute_budget_units: u64,
    pub min_gain_bps: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaggingPassesSpec {
    pub experiment_id: String,
    pub execution_mode: String,
    pub execution_enabled: bool,
    pub author_claims_non_gating: bool,
    pub external_scrape_forbidden: bool,
    pub paid_provider_api_forbidden: bool,
    pub separate_from_ssr_and_jev: bool,
    pub pins: TaggingSourcePins,
    pub budgets: TaggingBudgets,
    pub folders: Vec<FolderNode>,
    pub items: Vec<AuthoredArchiveItem>,
    pub arms: Vec<TaggingArmSpec>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DownstreamCohortReport {
    pub cohort_id: String,
    pub planned: u64,
    pub passed: u64,
    pub failed: u64,
    pub timeouts: u64,
    pub unverified_unknown: u64,
    pub missing: u64,
    pub pass_rate_bps: u64,
    pub delta_vs_first_pass_bps: Option<i64>,
    pub cohort_verdict: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaggingArmReport {
    pub arm_id: String,
    pub kind: TaggingArmKind,
    pub model_backend: TaggingModelBackend,
    pub rulebook_used: bool,
    pub total_items: usize,
    pub filed_items: usize,
    pub abstained_items: usize,
    pub unsupported_or_failed_items: usize,
    pub exact_match_items: usize,
    pub exact_agreement_bps: Option<u64>,
    pub tp: u64,
    pub over_filing_fp: u64,
    pub under_filing_fn: u64,
    pub precision_bps: Option<u64>,
    pub recall_bps: Option<u64>,
    pub f1_bps: Option<u64>,
    pub disagreement_vs_first_pass_items: usize,
    pub paired_common_evaluated_items: usize,
    pub paired_common_delta_exact_bps: Option<i64>,
    pub unqualified_comparison_allowed: bool,
    pub delta_exact_agreement_bps: Option<i64>,
    pub total_calls: u64,
    pub total_tokens: Option<u64>,
    pub known_labeling_cost_floor_units: u64,
    pub exact_labeling_cost_units: Option<u64>,
    pub amortized_rule_authoring_x1000: Option<u64>,
    pub known_compute_cost_floor_units: u64,
    pub costs_complete: bool,
    pub definite_budget_exceeded: bool,
    pub verdict: String,
    pub downstream_cohorts: Vec<DownstreamCohortReport>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaggingPassesReport {
    pub experiment_id: String,
    pub execution_mode: String,
    pub execution_enabled: bool,
    pub live_paid_api_executed: bool,
    pub external_archive_scraped: bool,
    pub reviewed_data_lab_commit: String,
    pub folder_count: usize,
    pub item_count: usize,
    pub baseline_arm_id: String,
    pub gold_isolation_verified: bool,
    pub arms: Vec<TaggingArmReport>,
}

pub fn compute_tagging_item_sha256(item_id: &str, item_text: &str) -> String {
    let payload = format!("{item_id}\n{item_text}");
    sha256_hex(payload.as_bytes())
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

pub fn validate_tagging_passes_spec(spec: &TaggingPassesSpec) -> Result<(), String> {
    if !bounded(&spec.experiment_id)
        || !matches!(
            spec.execution_mode.as_str(),
            "bounded_contract_fixture" | "local_model_receipt"
        )
    {
        return Err(
            "invalid experiment_id or execution_mode (expected bounded_contract_fixture or local_model_receipt)"
                .into(),
        );
    }
    if spec.execution_mode == "bounded_contract_fixture" && spec.execution_enabled {
        return Err(
            "bounded_contract_fixture must keep execution_enabled=false (default-off guard)".into(),
        );
    }
    if !spec.author_claims_non_gating {
        return Err(
            "author_claims_non_gating must be true (25k items / $10 cost / quality claims are non-gating)"
                .into(),
        );
    }
    if !spec.external_scrape_forbidden {
        return Err(
            "external_scrape_forbidden must be true (do not scrape X or Instagram archives)".into(),
        );
    }
    if !spec.paid_provider_api_forbidden {
        return Err(
            "paid_provider_api_forbidden must be true (do not require paid Anthropic/Apify calls)"
                .into(),
        );
    }
    if !spec.separate_from_ssr_and_jev {
        return Err(
            "separate_from_ssr_and_jev must be true (#13 stays separate from #14 SSR and #9 Jev)"
                .into(),
        );
    }

    let p = &spec.pins;
    if p.reviewed_data_lab_commit != PINNED_REVIEWED_DATA_LAB_COMMIT
        || !bounded(&p.explanation_post_url)
        || !bounded(&p.quoted_sorting_post_url)
        || !bounded(&p.earlier_tool_post_url)
    {
        return Err(format!(
            "pins must record reviewed_data_lab_commit={PINNED_REVIEWED_DATA_LAB_COMMIT} and all three X post URLs"
        ));
    }

    if spec.budgets.matched_labeling_budget_units == 0
        || spec.budgets.matched_labeling_budget_units > MAX_COST_UNITS
        || spec.budgets.matched_compute_budget_units == 0
        || spec.budgets.matched_compute_budget_units > MAX_COST_UNITS
        || spec.budgets.min_gain_bps > 10_000
    {
        return Err("invalid matched budget bounds".into());
    }

    if spec.folders.is_empty() || spec.folders.len() > MAX_FOLDERS {
        return Err(format!("folders must contain 1..={MAX_FOLDERS} entries"));
    }
    let mut folder_parents: BTreeMap<&str, Option<&str>> = BTreeMap::new();
    for f in &spec.folders {
        if !bounded(&f.folder_id)
            || folder_parents.contains_key(f.folder_id.as_str())
            || !bounded_text(&f.folder_summary)
            || !bounded_text(&f.gold_include_intent)
            || !bounded_text(&f.gold_exclude_intent)
        {
            return Err(format!("invalid or duplicate folder {:?}", f.folder_id));
        }
        folder_parents.insert(f.folder_id.as_str(), f.parent_folder_id.as_deref());
    }
    // Check acyclic valid parent_folder_id tree.
    for &fid in folder_parents.keys() {
        let mut cur = fid;
        let mut seen = BTreeSet::new();
        seen.insert(cur);
        while let Some(Some(parent)) = folder_parents.get(cur) {
            if !folder_parents.contains_key(parent) {
                return Err(format!(
                    "folder {fid:?} references unknown parent_folder_id {parent:?}"
                ));
            }
            if !seen.insert(*parent) {
                return Err(format!("cycle detected in folder tree at {fid:?}"));
            }
            cur = *parent;
        }
    }

    if spec.items.is_empty() || spec.items.len() > MAX_ITEMS {
        return Err(format!("items must contain 1..={MAX_ITEMS} items"));
    }
    let mut item_ids = Vec::with_capacity(spec.items.len());
    let mut item_set = BTreeSet::new();
    for it in &spec.items {
        if !bounded(&it.item_id)
            || !item_set.insert(it.item_id.as_str())
            || !bounded(&it.family)
            || !bounded_text(&it.item_text)
            || !is_sha256_hex(&it.declared_content_sha256)
        {
            return Err(format!("invalid or duplicate item {:?}", it.item_id));
        }
        let computed = compute_tagging_item_sha256(&it.item_id, &it.item_text);
        if computed != it.declared_content_sha256 {
            return Err(format!(
                "item {:?} SHA-256 mismatch: declared {} != computed {computed}",
                it.item_id, it.declared_content_sha256
            ));
        }
        let mut gold_dedup = BTreeSet::new();
        for gf in &it.gold_folders {
            if !folder_parents.contains_key(gf.as_str()) || !gold_dedup.insert(gf.as_str()) {
                return Err(format!(
                    "item {:?} has unknown or duplicate gold folder {gf:?}",
                    it.item_id
                ));
            }
        }
        item_ids.push(it.item_id.clone());
    }

    if spec.arms.len() < 2 || spec.arms.len() > MAX_ARMS {
        return Err(format!("arms must contain 2..={MAX_ARMS} arms"));
    }
    let mut arm_ids = BTreeSet::new();
    let mut has_first_pass = false;
    let mut has_two_stage = false;
    let mut expected_cohorts: Option<Vec<String>> = None;

    for arm in &spec.arms {
        if !bounded(&arm.arm_id)
            || !arm_ids.insert(arm.arm_id.as_str())
            || !bounded(&arm.model_identity)
        {
            return Err(format!("invalid or duplicate arm {:?}", arm.arm_id));
        }
        if arm.adapter_saw_gold_labels
            || arm.rule_author_saw_gold_labels
            || arm.rule_author_saw_filed_items
        {
            return Err(format!(
                "gold-label or item-isolation violation in arm {:?}: adapter and rule-author must never see gold labels, and rule-author must never see filed items",
                arm.arm_id
            ));
        }
        match arm.kind {
            TaggingArmKind::FirstPassItemTagging => {
                has_first_pass = true;
                if arm.rulebook_used
                    || !arm.authored_rules.is_empty()
                    || arm.costs.rule_authoring_calls > 0
                    || arm.costs.rule_authoring_cost_units.is_some_and(|v| v > 0)
                    || arm.costs.rule_authoring_tokens.is_some_and(|v| v > 0)
                {
                    return Err(format!(
                        "first_pass_item_tagging arm {:?} must not use a folder rulebook or non-zero rule authoring calls/tokens/costs",
                        arm.arm_id
                    ));
                }
            }
            TaggingArmKind::TwoStageFolderRulebook => {
                has_two_stage = true;
                if arm.model_backend != TaggingModelBackend::Unavailable {
                    if !arm.rulebook_used || arm.costs.rule_authoring_calls == 0 {
                        return Err(format!(
                            "two_stage_folder_rulebook arm {:?} must set rulebook_used=true and rule_authoring_calls>=1",
                            arm.arm_id
                        ));
                    }
                    let mut rule_folders = BTreeSet::new();
                    for rule in &arm.authored_rules {
                        if !folder_parents.contains_key(rule.folder_id.as_str())
                            || !rule_folders.insert(rule.folder_id.as_str())
                            || !bounded_text(&rule.include_rule)
                            || !bounded_text(&rule.exclude_rule)
                        {
                            return Err(format!(
                                "arm {:?} has invalid or duplicate authored rule for folder {:?}",
                                arm.arm_id, rule.folder_id
                            ));
                        }
                    }
                    if rule_folders.len() != folder_parents.len() {
                        return Err(format!(
                            "two_stage_folder_rulebook arm {:?} must author rules for every folder in the tree",
                            arm.arm_id
                        ));
                    }
                }
            }
        }

        if arm
            .costs
            .rule_authoring_cost_units
            .is_some_and(|v| v > MAX_COST_UNITS)
            || arm
                .costs
                .filing_cost_units
                .is_some_and(|v| v > MAX_COST_UNITS)
            || arm
                .costs
                .compute_cost_units
                .is_some_and(|v| v > MAX_COST_UNITS)
        {
            return Err(format!("arm {:?} cost exceeds MAX_COST_UNITS", arm.arm_id));
        }

        if arm.model_backend == TaggingModelBackend::Unavailable {
            if arm.rulebook_used
                || !arm.authored_rules.is_empty()
                || arm.costs.rule_authoring_calls > 0
                || arm.costs.filing_calls > 0
                || !arm.downstream_cohorts.is_empty()
            {
                return Err(format!(
                    "unavailable model arm {:?} must have rulebook_used=false, empty authored_rules, zero call counts, and empty downstream_cohorts",
                    arm.arm_id
                ));
            }
            for pred in &arm.predictions {
                if pred.status != ItemFilingStatus::UnsupportedOrFailed
                    || !pred.predicted_folders.is_empty()
                {
                    return Err(format!(
                        "unavailable model arm {:?} cannot emit Filed or Abstained predictions",
                        arm.arm_id
                    ));
                }
            }
        }

        let pred_ids: Vec<String> = arm.predictions.iter().map(|p| p.item_id.clone()).collect();
        if pred_ids != item_ids {
            return Err(format!(
                "arm {:?} predictions must cover every frozen item in exact fixture order",
                arm.arm_id
            ));
        }
        for pred in &arm.predictions {
            if let Some(d) = &pred.detail {
                if !bounded(d) {
                    return Err(format!(
                        "arm {:?} item {:?} detail must be bounded",
                        arm.arm_id, pred.item_id
                    ));
                }
            }
            let mut pset = BTreeSet::new();
            for pf in &pred.predicted_folders {
                if !folder_parents.contains_key(pf.as_str()) || !pset.insert(pf.as_str()) {
                    return Err(format!(
                        "arm {:?} item {:?} predicted unknown or duplicate folder {pf:?}",
                        arm.arm_id, pred.item_id
                    ));
                }
            }
            match pred.status {
                ItemFilingStatus::Filed => {
                    if pred.predicted_folders.is_empty() {
                        return Err(format!(
                            "arm {:?} item {:?} with status filed must predict at least one folder (use abstained for empty filing)",
                            arm.arm_id, pred.item_id
                        ));
                    }
                }
                ItemFilingStatus::Abstained | ItemFilingStatus::UnsupportedOrFailed => {
                    if !pred.predicted_folders.is_empty() {
                        return Err(format!(
                            "arm {:?} item {:?} with status {} must have empty predicted_folders",
                            arm.arm_id,
                            pred.item_id,
                            pred.status.name()
                        ));
                    }
                }
            }
        }

        if arm.downstream_cohorts.len() > MAX_DOWNSTREAM_COHORTS {
            return Err(format!(
                "arm {:?} exceeds MAX_DOWNSTREAM_COHORTS ({MAX_DOWNSTREAM_COHORTS})",
                arm.arm_id
            ));
        }
        let mut cids = Vec::with_capacity(arm.downstream_cohorts.len());
        let mut cset = BTreeSet::new();
        for co in &arm.downstream_cohorts {
            if !bounded(&co.cohort_id) || !cset.insert(co.cohort_id.as_str()) {
                return Err(format!(
                    "arm {:?} invalid or duplicate downstream cohort {:?}",
                    arm.arm_id, co.cohort_id
                ));
            }
            let sum = co
                .passed
                .checked_add(co.failed)
                .and_then(|v| v.checked_add(co.timeouts))
                .and_then(|v| v.checked_add(co.unverified_unknown))
                .and_then(|v| v.checked_add(co.missing))
                .ok_or_else(|| "downstream cohort outcome sum overflow".to_string())?;
            if co.planned == 0 || co.planned > MAX_DOWNSTREAM_PLANNED || sum != co.planned {
                return Err(format!(
                    "arm {:?} downstream cohort {:?} planned ({}) must be in 1..={MAX_DOWNSTREAM_PLANNED} and equal outcome sum ({sum})",
                    arm.arm_id, co.cohort_id, co.planned
                ));
            }
            cids.push(co.cohort_id.clone());
        }
        if arm.model_backend != TaggingModelBackend::Unavailable {
            match &expected_cohorts {
                None => expected_cohorts = Some(cids),
                Some(prev) if prev != &cids => {
                    return Err(
                        "all available arms must report the exact same ordered downstream_cohorts"
                            .into(),
                    );
                }
                Some(_) => {}
            }
        }
    }

    if !has_first_pass || !has_two_stage {
        return Err(
            "comparison requires at least one first_pass_item_tagging arm and one two_stage_folder_rulebook arm"
                .into(),
        );
    }

    Ok(())
}

pub fn compare_tagging_passes(spec: &TaggingPassesSpec) -> Result<TaggingPassesReport, String> {
    validate_tagging_passes_spec(spec)?;

    let gold_by_item: BTreeMap<&str, BTreeSet<&str>> = spec
        .items
        .iter()
        .map(|it| {
            (
                it.item_id.as_str(),
                it.gold_folders.iter().map(String::as_str).collect(),
            )
        })
        .collect();

    let baseline_arm = spec
        .arms
        .iter()
        .find(|a| {
            a.kind == TaggingArmKind::FirstPassItemTagging
                && a.model_backend != TaggingModelBackend::Unavailable
        })
        .or_else(|| {
            spec.arms
                .iter()
                .find(|a| a.kind == TaggingArmKind::FirstPassItemTagging)
        })
        .expect("validated first-pass baseline");

    let mut base_preds: BTreeMap<&str, (ItemFilingStatus, BTreeSet<&str>)> = BTreeMap::new();
    let mut base_exact_by_item: BTreeMap<&str, bool> = BTreeMap::new();
    for pred in &baseline_arm.predictions {
        let pset: BTreeSet<&str> = pred.predicted_folders.iter().map(String::as_str).collect();
        if pred.status != ItemFilingStatus::UnsupportedOrFailed {
            let exact = pset == gold_by_item[pred.item_id.as_str()];
            base_exact_by_item.insert(pred.item_id.as_str(), exact);
        }
        base_preds.insert(pred.item_id.as_str(), (pred.status, pset));
    }
    let base_cohorts: BTreeMap<&str, &DownstreamCohortOutcome> = baseline_arm
        .downstream_cohorts
        .iter()
        .map(|c| (c.cohort_id.as_str(), c))
        .collect();
    let baseline_known_labeling_floor = baseline_arm
        .costs
        .rule_authoring_cost_units
        .unwrap_or(0)
        .checked_add(baseline_arm.costs.filing_cost_units.unwrap_or(0))
        .ok_or_else(|| "baseline labeling cost floor overflow".to_string())?;
    let baseline_known_compute_floor = baseline_arm.costs.compute_cost_units.unwrap_or(0);
    let baseline_costs_complete = baseline_arm.costs.rule_authoring_cost_units.is_some()
        && baseline_arm.costs.filing_cost_units.is_some()
        && baseline_arm.costs.compute_cost_units.is_some();
    let baseline_definite_budget_exceeded = baseline_known_labeling_floor
        > spec.budgets.matched_labeling_budget_units
        || baseline_known_compute_floor > spec.budgets.matched_compute_budget_units;
    let baseline_budget_valid = baseline_arm.model_backend != TaggingModelBackend::Unavailable
        && baseline_costs_complete
        && !baseline_definite_budget_exceeded;

    let total_items = spec.items.len();
    let mut arm_reports = Vec::with_capacity(spec.arms.len());

    for arm in &spec.arms {
        let mut filed_items = 0usize;
        let mut abstained_items = 0usize;
        let mut unsupported_or_failed = 0usize;
        let mut exact_match_items = 0usize;
        let mut tp: u64 = 0;
        let mut fp: u64 = 0;
        let mut fn_count: u64 = 0;
        let mut disagreement_vs_first_pass = 0usize;
        let mut arm_exact_by_item: BTreeMap<&str, bool> = BTreeMap::new();

        for pred in &arm.predictions {
            let pset: BTreeSet<&str> = pred.predicted_folders.iter().map(String::as_str).collect();
            let gset = &gold_by_item[pred.item_id.as_str()];

            if let Some((b_status, b_set)) = base_preds.get(pred.item_id.as_str()) {
                if *b_status != pred.status || b_set != &pset {
                    disagreement_vs_first_pass += 1;
                }
            }

            match pred.status {
                ItemFilingStatus::Filed => {
                    filed_items += 1;
                    let is_exact = &pset == gset;
                    if is_exact {
                        exact_match_items += 1;
                    }
                    arm_exact_by_item.insert(pred.item_id.as_str(), is_exact);
                    let inter = pset.intersection(gset).count() as u64;
                    tp += inter;
                    fp += (pset.len() as u64) - inter;
                    fn_count += (gset.len() as u64) - inter;
                }
                ItemFilingStatus::Abstained => {
                    abstained_items += 1;
                    let is_exact = gset.is_empty();
                    if is_exact {
                        exact_match_items += 1;
                    }
                    arm_exact_by_item.insert(pred.item_id.as_str(), is_exact);
                    fn_count += gset.len() as u64;
                }
                ItemFilingStatus::UnsupportedOrFailed => {
                    unsupported_or_failed += 1;
                }
            }
        }

        let evaluated_items = filed_items + abstained_items;
        let exact_agreement_bps = if evaluated_items == 0 {
            None
        } else {
            Some(((exact_match_items as u64) * 10_000) / (evaluated_items as u64))
        };
        let precision_bps = if tp + fp == 0 {
            None
        } else {
            Some((tp * 10_000) / (tp + fp))
        };
        let recall_bps = if tp + fn_count == 0 {
            None
        } else {
            Some((tp * 10_000) / (tp + fn_count))
        };
        let f1_bps = match (precision_bps, recall_bps) {
            (Some(p), Some(r)) if p + r > 0 => Some((2 * p * r) / (p + r)),
            (Some(0), Some(0)) => Some(0),
            _ => None,
        };

        // Exact evaluated-set gating on paired deltas vs Arm A!
        let arm_eval_keys: BTreeSet<&str> = arm_exact_by_item.keys().copied().collect();
        let base_eval_keys: BTreeSet<&str> = base_exact_by_item.keys().copied().collect();
        let exact_same_eval_set = !arm_eval_keys.is_empty() && arm_eval_keys == base_eval_keys;

        let mut common_count = 0usize;
        let mut arm_common_exact = 0u64;
        let mut base_common_exact = 0u64;
        for (&iid, &a_exact) in &arm_exact_by_item {
            if let Some(&b_exact) = base_exact_by_item.get(iid) {
                common_count += 1;
                if a_exact {
                    arm_common_exact += 1;
                }
                if b_exact {
                    base_common_exact += 1;
                }
            }
        }
        let paired_common_delta_exact_bps = if common_count == 0 {
            None
        } else {
            let a_bps = (arm_common_exact * 10_000) / (common_count as u64);
            let b_bps = (base_common_exact * 10_000) / (common_count as u64);
            Some((a_bps as i64) - (b_bps as i64))
        };
        let delta_exact_agreement_bps = if exact_same_eval_set {
            paired_common_delta_exact_bps
        } else {
            None
        };

        // #3 Cost accounting: rule authoring is a labeling cost amortized across filed items.
        // Unknown cost is never zero!
        let total_calls = arm
            .costs
            .rule_authoring_calls
            .checked_add(arm.costs.filing_calls)
            .ok_or_else(|| "total_calls overflow".to_string())?;
        let total_tokens = match (arm.costs.rule_authoring_tokens, arm.costs.filing_tokens) {
            (Some(a), Some(b)) => Some(
                a.checked_add(b)
                    .ok_or_else(|| "total_tokens overflow".to_string())?,
            ),
            _ => None,
        };
        let known_labeling_floor = arm
            .costs
            .rule_authoring_cost_units
            .unwrap_or(0)
            .checked_add(arm.costs.filing_cost_units.unwrap_or(0))
            .ok_or_else(|| "labeling cost floor overflow".to_string())?;
        let exact_labeling_cost_units = match (
            arm.costs.rule_authoring_cost_units,
            arm.costs.filing_cost_units,
        ) {
            (Some(a), Some(b)) => Some(
                a.checked_add(b)
                    .ok_or_else(|| "exact labeling cost overflow".to_string())?,
            ),
            _ => None,
        };
        let amortized_rule_authoring_x1000 = if filed_items == 0 {
            None
        } else {
            arm.costs
                .rule_authoring_cost_units
                .map(|r| (r * 1_000) / (filed_items as u64))
        };
        let known_compute_floor = arm.costs.compute_cost_units.unwrap_or(0);
        let costs_complete =
            exact_labeling_cost_units.is_some() && arm.costs.compute_cost_units.is_some();
        let definite_budget_exceeded = known_labeling_floor
            > spec.budgets.matched_labeling_budget_units
            || known_compute_floor > spec.budgets.matched_compute_budget_units;

        // Unavailable model -> unsupported_model_unavailable.
        // Otherwise definite budget overflow checked BEFORE inconclusive_incomplete_cost,
        // and non-baseline gain/regression gated on valid matched baseline budget!
        let verdict = if arm.model_backend == TaggingModelBackend::Unavailable {
            "unsupported_model_unavailable".to_string()
        } else if definite_budget_exceeded {
            "inconclusive_budget_exceeded".to_string()
        } else if !costs_complete {
            "inconclusive_incomplete_cost".to_string()
        } else if arm.arm_id == baseline_arm.arm_id {
            "baseline_reference".to_string()
        } else if !baseline_budget_valid {
            "inconclusive_baseline_budget_invalid".to_string()
        } else if !exact_same_eval_set {
            "inconclusive_mismatched_evaluated_set".to_string()
        } else {
            let d = delta_exact_agreement_bps.unwrap_or(0);
            if d >= spec.budgets.min_gain_bps as i64 {
                "filing_agreement_gain".to_string()
            } else if d <= -(spec.budgets.min_gain_bps as i64) {
                "filing_agreement_regression".to_string()
            } else {
                "inconclusive_within_threshold".to_string()
            }
        };

        let mut downstream_reports = Vec::with_capacity(arm.downstream_cohorts.len());
        for co in &arm.downstream_cohorts {
            let rate = co.pass_rate_bps();
            let base_co = base_cohorts.get(co.cohort_id.as_str()).copied();
            let co_complete = co.missing == 0 && co.timeouts == 0 && co.unverified_unknown == 0;
            let paired_compatible = base_co.is_some_and(|bc| {
                bc.planned == co.planned
                    && bc.missing == 0
                    && bc.timeouts == 0
                    && bc.unverified_unknown == 0
                    && co_complete
            });
            let delta = if paired_compatible {
                base_co.map(|bc| (rate as i64) - (bc.pass_rate_bps() as i64))
            } else {
                None
            };
            let c_verdict = if arm.model_backend == TaggingModelBackend::Unavailable {
                "unsupported_model_unavailable".to_string()
            } else if definite_budget_exceeded {
                "inconclusive_budget_exceeded".to_string()
            } else if !costs_complete {
                "inconclusive_incomplete_cost".to_string()
            } else if !co_complete {
                "inconclusive_incomplete_outcomes".to_string()
            } else if arm.arm_id == baseline_arm.arm_id {
                "baseline_reference".to_string()
            } else if !baseline_budget_valid {
                "inconclusive_baseline_budget_invalid".to_string()
            } else if !paired_compatible {
                "inconclusive_mismatched_baseline_cohort".to_string()
            } else if let Some(d) = delta {
                if d >= spec.budgets.min_gain_bps as i64 {
                    "downstream_gain".to_string()
                } else if d <= -(spec.budgets.min_gain_bps as i64) {
                    "downstream_regression".to_string()
                } else {
                    "downstream_inconclusive".to_string()
                }
            } else {
                "downstream_inconclusive".to_string()
            };
            downstream_reports.push(DownstreamCohortReport {
                cohort_id: co.cohort_id.clone(),
                planned: co.planned,
                passed: co.passed,
                failed: co.failed,
                timeouts: co.timeouts,
                unverified_unknown: co.unverified_unknown,
                missing: co.missing,
                pass_rate_bps: rate,
                delta_vs_first_pass_bps: delta,
                cohort_verdict: c_verdict,
            });
        }

        arm_reports.push(TaggingArmReport {
            arm_id: arm.arm_id.clone(),
            kind: arm.kind,
            model_backend: arm.model_backend,
            rulebook_used: arm.rulebook_used,
            total_items,
            filed_items,
            abstained_items,
            unsupported_or_failed_items: unsupported_or_failed,
            exact_match_items,
            exact_agreement_bps,
            tp,
            over_filing_fp: fp,
            under_filing_fn: fn_count,
            precision_bps,
            recall_bps,
            f1_bps,
            disagreement_vs_first_pass_items: disagreement_vs_first_pass,
            paired_common_evaluated_items: common_count,
            paired_common_delta_exact_bps,
            unqualified_comparison_allowed: exact_same_eval_set,
            delta_exact_agreement_bps,
            total_calls,
            total_tokens,
            known_labeling_cost_floor_units: known_labeling_floor,
            exact_labeling_cost_units,
            amortized_rule_authoring_x1000,
            known_compute_cost_floor_units: known_compute_floor,
            costs_complete,
            definite_budget_exceeded,
            verdict,
            downstream_cohorts: downstream_reports,
        });
    }

    Ok(TaggingPassesReport {
        experiment_id: spec.experiment_id.clone(),
        execution_mode: spec.execution_mode.clone(),
        execution_enabled: spec.execution_enabled,
        live_paid_api_executed: false,
        external_archive_scraped: false,
        reviewed_data_lab_commit: spec.pins.reviewed_data_lab_commit.clone(),
        folder_count: spec.folders.len(),
        item_count: spec.items.len(),
        baseline_arm_id: baseline_arm.arm_id.clone(),
        gold_isolation_verified: true,
        arms: arm_reports,
    })
}

pub fn parse_tagging_passes_json(input: &str) -> Result<TaggingPassesSpec, String> {
    let root = parse_json(input)?;
    let obj = as_object(&root, "tagging_passes")?;
    reject_unknown_keys(
        obj,
        &[
            "schema",
            "experiment_id",
            "execution_mode",
            "execution_enabled",
            "author_claims_non_gating",
            "external_scrape_forbidden",
            "paid_provider_api_forbidden",
            "separate_from_ssr_and_jev",
            "pins",
            "budgets",
            "folders",
            "items",
            "arms",
        ],
        "tagging_passes",
    )?;
    let schema = req_str(obj, "schema", "tagging_passes")?;
    if schema != TAGGING_PASSES_INPUT_SCHEMA {
        return Err(format!(
            "unsupported schema {schema:?}; expected {TAGGING_PASSES_INPUT_SCHEMA:?}"
        ));
    }

    let p = req_object(obj, "pins", "tagging_passes")?;
    reject_unknown_keys(
        p,
        &[
            "reviewed_data_lab_commit",
            "explanation_post_url",
            "quoted_sorting_post_url",
            "earlier_tool_post_url",
            "author_claimed_items",
            "author_claimed_api_usd_approx",
        ],
        "pins",
    )?;
    let pins = TaggingSourcePins {
        reviewed_data_lab_commit: req_str(p, "reviewed_data_lab_commit", "pins")?,
        explanation_post_url: req_str(p, "explanation_post_url", "pins")?,
        quoted_sorting_post_url: req_str(p, "quoted_sorting_post_url", "pins")?,
        earlier_tool_post_url: req_str(p, "earlier_tool_post_url", "pins")?,
        author_claimed_items: req_u64(p, "author_claimed_items", "pins")?,
        author_claimed_api_usd_approx: req_u64(p, "author_claimed_api_usd_approx", "pins")?,
    };

    let b = req_object(obj, "budgets", "tagging_passes")?;
    reject_unknown_keys(
        b,
        &[
            "matched_labeling_budget_units",
            "matched_compute_budget_units",
            "min_gain_bps",
        ],
        "budgets",
    )?;
    let budgets = TaggingBudgets {
        matched_labeling_budget_units: req_u64(b, "matched_labeling_budget_units", "budgets")?,
        matched_compute_budget_units: req_u64(b, "matched_compute_budget_units", "budgets")?,
        min_gain_bps: req_u64(b, "min_gain_bps", "budgets")?,
    };

    let mut folders = Vec::new();
    for (i, fv) in req_array(obj, "folders", "tagging_passes")?
        .iter()
        .enumerate()
    {
        let fl = format!("folders[{i}]");
        let f = as_object(fv, &fl)?;
        reject_unknown_keys(
            f,
            &[
                "folder_id",
                "parent_folder_id",
                "folder_summary",
                "gold_include_intent",
                "gold_exclude_intent",
            ],
            &fl,
        )?;
        folders.push(FolderNode {
            folder_id: req_str(f, "folder_id", &fl)?,
            parent_folder_id: opt_str(f, "parent_folder_id", &fl)?,
            folder_summary: req_str(f, "folder_summary", &fl)?,
            gold_include_intent: req_str(f, "gold_include_intent", &fl)?,
            gold_exclude_intent: req_str(f, "gold_exclude_intent", &fl)?,
        });
    }

    let mut items = Vec::new();
    for (i, iv) in req_array(obj, "items", "tagging_passes")?
        .iter()
        .enumerate()
    {
        let il = format!("items[{i}]");
        let it = as_object(iv, &il)?;
        reject_unknown_keys(
            it,
            &[
                "item_id",
                "family",
                "item_text",
                "declared_content_sha256",
                "gold_folders",
            ],
            &il,
        )?;
        items.push(AuthoredArchiveItem {
            item_id: req_str(it, "item_id", &il)?,
            family: req_str(it, "family", &il)?,
            item_text: req_str(it, "item_text", &il)?,
            declared_content_sha256: req_str(it, "declared_content_sha256", &il)?,
            gold_folders: parse_str_array(it, "gold_folders", &il)?,
        });
    }

    let mut arms = Vec::new();
    for (i, av) in req_array(obj, "arms", "tagging_passes")?.iter().enumerate() {
        let al = format!("arms[{i}]");
        let a = as_object(av, &al)?;
        reject_unknown_keys(
            a,
            &[
                "arm_id",
                "kind",
                "model_backend",
                "model_identity",
                "adapter_saw_gold_labels",
                "rule_author_saw_gold_labels",
                "rule_author_saw_filed_items",
                "rulebook_used",
                "authored_rules",
                "costs",
                "predictions",
                "downstream_cohorts",
            ],
            &al,
        )?;
        let mut authored_rules = Vec::new();
        for (j, rv) in req_array(a, "authored_rules", &al)?.iter().enumerate() {
            let rl = format!("{al}.authored_rules[{j}]");
            let r = as_object(rv, &rl)?;
            reject_unknown_keys(r, &["folder_id", "include_rule", "exclude_rule"], &rl)?;
            authored_rules.push(AuthoredFolderRule {
                folder_id: req_str(r, "folder_id", &rl)?,
                include_rule: req_str(r, "include_rule", &rl)?,
                exclude_rule: req_str(r, "exclude_rule", &rl)?,
            });
        }
        let cl = format!("{al}.costs");
        let c = req_object(a, "costs", &al)?;
        reject_unknown_keys(
            c,
            &[
                "rule_authoring_calls",
                "filing_calls",
                "rule_authoring_tokens",
                "filing_tokens",
                "rule_authoring_cost_units",
                "filing_cost_units",
                "compute_cost_units",
            ],
            &cl,
        )?;
        let costs = TaggingArmCosts {
            rule_authoring_calls: req_u64(c, "rule_authoring_calls", &cl)?,
            filing_calls: req_u64(c, "filing_calls", &cl)?,
            rule_authoring_tokens: opt_u64(c, "rule_authoring_tokens", &cl)?,
            filing_tokens: opt_u64(c, "filing_tokens", &cl)?,
            rule_authoring_cost_units: opt_u64(c, "rule_authoring_cost_units", &cl)?,
            filing_cost_units: opt_u64(c, "filing_cost_units", &cl)?,
            compute_cost_units: opt_u64(c, "compute_cost_units", &cl)?,
        };
        let mut predictions = Vec::new();
        for (j, pv) in req_array(a, "predictions", &al)?.iter().enumerate() {
            let pl = format!("{al}.predictions[{j}]");
            let po = as_object(pv, &pl)?;
            reject_unknown_keys(
                po,
                &["item_id", "status", "predicted_folders", "detail"],
                &pl,
            )?;
            predictions.push(ItemFilingPrediction {
                item_id: req_str(po, "item_id", &pl)?,
                status: ItemFilingStatus::parse(&req_str(po, "status", &pl)?)?,
                predicted_folders: parse_str_array(po, "predicted_folders", &pl)?,
                detail: opt_str(po, "detail", &pl)?,
            });
        }
        let mut downstream_cohorts = Vec::new();
        for (j, dv) in req_array(a, "downstream_cohorts", &al)?.iter().enumerate() {
            let dl = format!("{al}.downstream_cohorts[{j}]");
            let d = as_object(dv, &dl)?;
            reject_unknown_keys(
                d,
                &[
                    "cohort_id",
                    "planned",
                    "passed",
                    "failed",
                    "timeouts",
                    "unverified_unknown",
                    "missing",
                ],
                &dl,
            )?;
            downstream_cohorts.push(DownstreamCohortOutcome {
                cohort_id: req_str(d, "cohort_id", &dl)?,
                planned: req_u64(d, "planned", &dl)?,
                passed: req_u64(d, "passed", &dl)?,
                failed: req_u64(d, "failed", &dl)?,
                timeouts: req_u64(d, "timeouts", &dl)?,
                unverified_unknown: req_u64(d, "unverified_unknown", &dl)?,
                missing: req_u64(d, "missing", &dl)?,
            });
        }

        arms.push(TaggingArmSpec {
            arm_id: req_str(a, "arm_id", &al)?,
            kind: TaggingArmKind::parse(&req_str(a, "kind", &al)?)?,
            model_backend: TaggingModelBackend::parse(&req_str(a, "model_backend", &al)?)?,
            model_identity: req_str(a, "model_identity", &al)?,
            adapter_saw_gold_labels: req_bool(a, "adapter_saw_gold_labels", &al)?,
            rule_author_saw_gold_labels: req_bool(a, "rule_author_saw_gold_labels", &al)?,
            rule_author_saw_filed_items: req_bool(a, "rule_author_saw_filed_items", &al)?,
            rulebook_used: req_bool(a, "rulebook_used", &al)?,
            authored_rules,
            costs,
            predictions,
            downstream_cohorts,
        });
    }

    Ok(TaggingPassesSpec {
        experiment_id: req_str(obj, "experiment_id", "tagging_passes")?,
        execution_mode: req_str(obj, "execution_mode", "tagging_passes")?,
        execution_enabled: req_bool(obj, "execution_enabled", "tagging_passes")?,
        author_claims_non_gating: req_bool(obj, "author_claims_non_gating", "tagging_passes")?,
        external_scrape_forbidden: req_bool(obj, "external_scrape_forbidden", "tagging_passes")?,
        paid_provider_api_forbidden: req_bool(
            obj,
            "paid_provider_api_forbidden",
            "tagging_passes",
        )?,
        separate_from_ssr_and_jev: req_bool(obj, "separate_from_ssr_and_jev", "tagging_passes")?,
        pins,
        budgets,
        folders,
        items,
        arms,
    })
}

pub fn tagging_passes_input_json(spec: &TaggingPassesSpec) -> String {
    let p = &spec.pins;
    let b = &spec.budgets;
    let folders: Vec<String> = spec
        .folders
        .iter()
        .map(|f| {
            format!(
                "{{\"folder_id\":{},\"parent_folder_id\":{},\"folder_summary\":{},\"gold_include_intent\":{},\"gold_exclude_intent\":{}}}",
                quoted(&f.folder_id),
                opt_quoted(f.parent_folder_id.as_deref()),
                quoted(&f.folder_summary),
                quoted(&f.gold_include_intent),
                quoted(&f.gold_exclude_intent),
            )
        })
        .collect();
    let items: Vec<String> = spec
        .items
        .iter()
        .map(|it| {
            let gf: Vec<String> = it.gold_folders.iter().map(|s| quoted(s)).collect();
            format!(
                "{{\"item_id\":{},\"family\":{},\"item_text\":{},\"declared_content_sha256\":{},\"gold_folders\":[{}]}}",
                quoted(&it.item_id),
                quoted(&it.family),
                quoted(&it.item_text),
                quoted(&it.declared_content_sha256),
                gf.join(","),
            )
        })
        .collect();
    let arms: Vec<String> = spec
        .arms
        .iter()
        .map(|a| {
            let rules: Vec<String> = a
                .authored_rules
                .iter()
                .map(|r| {
                    format!(
                        "{{\"folder_id\":{},\"include_rule\":{},\"exclude_rule\":{}}}",
                        quoted(&r.folder_id),
                        quoted(&r.include_rule),
                        quoted(&r.exclude_rule),
                    )
                })
                .collect();
            let preds: Vec<String> = a
                .predictions
                .iter()
                .map(|pr| {
                    let pf: Vec<String> = pr.predicted_folders.iter().map(|s| quoted(s)).collect();
                    format!(
                        "{{\"item_id\":{},\"status\":{},\"predicted_folders\":[{}],\"detail\":{}}}",
                        quoted(&pr.item_id),
                        quoted(pr.status.name()),
                        pf.join(","),
                        opt_quoted(pr.detail.as_deref()),
                    )
                })
                .collect();
            let dcs: Vec<String> = a
                .downstream_cohorts
                .iter()
                .map(|d| {
                    format!(
                        "{{\"cohort_id\":{},\"planned\":{},\"passed\":{},\"failed\":{},\"timeouts\":{},\"unverified_unknown\":{},\"missing\":{}}}",
                        quoted(&d.cohort_id),
                        d.planned,
                        d.passed,
                        d.failed,
                        d.timeouts,
                        d.unverified_unknown,
                        d.missing,
                    )
                })
                .collect();
            format!(
                "{{\"arm_id\":{},\"kind\":{},\"model_backend\":{},\"model_identity\":{},\"adapter_saw_gold_labels\":{},\"rule_author_saw_gold_labels\":{},\"rule_author_saw_filed_items\":{},\"rulebook_used\":{},\"authored_rules\":[{}],\"costs\":{{\"rule_authoring_calls\":{},\"filing_calls\":{},\"rule_authoring_tokens\":{},\"filing_tokens\":{},\"rule_authoring_cost_units\":{},\"filing_cost_units\":{},\"compute_cost_units\":{}}},\"predictions\":[{}],\"downstream_cohorts\":[{}]}}",
                quoted(&a.arm_id),
                quoted(a.kind.name()),
                quoted(a.model_backend.name()),
                quoted(&a.model_identity),
                a.adapter_saw_gold_labels,
                a.rule_author_saw_gold_labels,
                a.rule_author_saw_filed_items,
                a.rulebook_used,
                rules.join(",\n"),
                a.costs.rule_authoring_calls,
                a.costs.filing_calls,
                fmt_opt_u64(a.costs.rule_authoring_tokens),
                fmt_opt_u64(a.costs.filing_tokens),
                fmt_opt_u64(a.costs.rule_authoring_cost_units),
                fmt_opt_u64(a.costs.filing_cost_units),
                fmt_opt_u64(a.costs.compute_cost_units),
                preds.join(",\n"),
                dcs.join(",\n"),
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"execution_mode\":{},\"execution_enabled\":{},\"author_claims_non_gating\":{},\"external_scrape_forbidden\":{},\"paid_provider_api_forbidden\":{},\"separate_from_ssr_and_jev\":{},\"pins\":{{\"reviewed_data_lab_commit\":{},\"explanation_post_url\":{},\"quoted_sorting_post_url\":{},\"earlier_tool_post_url\":{},\"author_claimed_items\":{},\"author_claimed_api_usd_approx\":{}}},\"budgets\":{{\"matched_labeling_budget_units\":{},\"matched_compute_budget_units\":{},\"min_gain_bps\":{}}},\"folders\":[{}],\"items\":[{}],\"arms\":[{}]}}\n",
        quoted(TAGGING_PASSES_INPUT_SCHEMA),
        quoted(&spec.experiment_id),
        quoted(&spec.execution_mode),
        spec.execution_enabled,
        spec.author_claims_non_gating,
        spec.external_scrape_forbidden,
        spec.paid_provider_api_forbidden,
        spec.separate_from_ssr_and_jev,
        quoted(&p.reviewed_data_lab_commit),
        quoted(&p.explanation_post_url),
        quoted(&p.quoted_sorting_post_url),
        quoted(&p.earlier_tool_post_url),
        p.author_claimed_items,
        p.author_claimed_api_usd_approx,
        b.matched_labeling_budget_units,
        b.matched_compute_budget_units,
        b.min_gain_bps,
        folders.join(",\n"),
        items.join(",\n"),
        arms.join(",\n"),
    )
}

pub fn tagging_passes_results_json(report: &TaggingPassesReport) -> String {
    let arms: Vec<String> = report
        .arms
        .iter()
        .map(|a| {
            let dcs: Vec<String> = a
                .downstream_cohorts
                .iter()
                .map(|d| {
                    format!(
                        "{{\"cohort_id\":{},\"planned\":{},\"passed\":{},\"failed\":{},\"timeouts\":{},\"unverified_unknown\":{},\"missing\":{},\"pass_rate_bps\":{},\"delta_vs_first_pass_bps\":{},\"cohort_verdict\":{}}}",
                        quoted(&d.cohort_id),
                        d.planned,
                        d.passed,
                        d.failed,
                        d.timeouts,
                        d.unverified_unknown,
                        d.missing,
                        d.pass_rate_bps,
                        fmt_opt_i64(d.delta_vs_first_pass_bps),
                        quoted(&d.cohort_verdict),
                    )
                })
                .collect();
            format!(
                "{{\"arm_id\":{},\"kind\":{},\"model_backend\":{},\"rulebook_used\":{},\"total_items\":{},\"filed_items\":{},\"abstained_items\":{},\"unsupported_or_failed_items\":{},\"exact_match_items\":{},\"exact_agreement_bps\":{},\"tp\":{},\"over_filing_fp\":{},\"under_filing_fn\":{},\"precision_bps\":{},\"recall_bps\":{},\"f1_bps\":{},\"disagreement_vs_first_pass_items\":{},\"paired_common_evaluated_items\":{},\"paired_common_delta_exact_bps\":{},\"unqualified_comparison_allowed\":{},\"delta_exact_agreement_bps\":{},\"total_calls\":{},\"total_tokens\":{},\"known_labeling_cost_floor_units\":{},\"exact_labeling_cost_units\":{},\"amortized_rule_authoring_x1000\":{},\"known_compute_cost_floor_units\":{},\"costs_complete\":{},\"definite_budget_exceeded\":{},\"verdict\":{},\"downstream_cohorts\":[{}]}}",
                quoted(&a.arm_id),
                quoted(a.kind.name()),
                quoted(a.model_backend.name()),
                a.rulebook_used,
                a.total_items,
                a.filed_items,
                a.abstained_items,
                a.unsupported_or_failed_items,
                a.exact_match_items,
                fmt_opt_u64(a.exact_agreement_bps),
                a.tp,
                a.over_filing_fp,
                a.under_filing_fn,
                fmt_opt_u64(a.precision_bps),
                fmt_opt_u64(a.recall_bps),
                fmt_opt_u64(a.f1_bps),
                a.disagreement_vs_first_pass_items,
                a.paired_common_evaluated_items,
                fmt_opt_i64(a.paired_common_delta_exact_bps),
                a.unqualified_comparison_allowed,
                fmt_opt_i64(a.delta_exact_agreement_bps),
                a.total_calls,
                fmt_opt_u64(a.total_tokens),
                a.known_labeling_cost_floor_units,
                fmt_opt_u64(a.exact_labeling_cost_units),
                fmt_opt_u64(a.amortized_rule_authoring_x1000),
                a.known_compute_cost_floor_units,
                a.costs_complete,
                a.definite_budget_exceeded,
                quoted(&a.verdict),
                dcs.join(",\n"),
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"execution_mode\":{},\"execution_enabled\":{},\"live_paid_api_executed\":{},\"external_archive_scraped\":{},\"reviewed_data_lab_commit\":{},\"folder_count\":{},\"item_count\":{},\"baseline_arm_id\":{},\"gold_isolation_verified\":{},\"package_version\":{},\"source_revision\":null,\"source_revision_status\":\"not_recorded\",\"arms\":[{}]}}\n",
        quoted(TAGGING_PASSES_REPORT_SCHEMA),
        quoted(&report.experiment_id),
        quoted(&report.execution_mode),
        report.execution_enabled,
        report.live_paid_api_executed,
        report.external_archive_scraped,
        quoted(&report.reviewed_data_lab_commit),
        report.folder_count,
        report.item_count,
        quoted(&report.baseline_arm_id),
        report.gold_isolation_verified,
        quoted(env!("CARGO_PKG_VERSION")),
        arms.join(",\n"),
    )
}

pub fn tagging_passes_summary_markdown(report: &TaggingPassesReport) -> String {
    let mut text = format!(
        "# Data Lab first-pass tagging vs two-stage folder-rulebook report (`#13`)\n\n\
         Experiment `{}` | Execution mode `{}` | Execution enabled: `{}` | Live paid API executed: `{}` | External archive scraped: `{}`\n\n\
         - Reviewed `data-lab` commit pin: `{}` | Folder tree: `{}` folders | Frozen authored items: `{}`\n\
         - Gold-label & rule-author isolation verified: `{}` | Baseline arm: `{}`\n\n\
         ## Filing quality, abstention, disagreement, and `#3` cost accounting\n\n\
         | Arm | Kind | Backend | Filed/Abst/Unsup | Exact agree (bps) | Prec/Rec/F1 (bps) | Over/Under-filing | Disag vs A | Paired delta (bps) | Labeling floor (exact) | Amort rule (x1000) | Verdict |\n\
         | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n",
        report.experiment_id,
        report.execution_mode,
        report.execution_enabled,
        report.live_paid_api_executed,
        report.external_archive_scraped,
        report.reviewed_data_lab_commit,
        report.folder_count,
        report.item_count,
        report.gold_isolation_verified,
        report.baseline_arm_id,
    );
    for a in &report.arms {
        let _ = writeln!(
            text,
            "| {} | {} | {} | {}/{}/{} | {} | {}/{}/{} | {}/{} | {} | {} (allowed={}) | {} ({}) | {} | {} |",
            a.arm_id,
            a.kind.name(),
            a.model_backend.name(),
            a.filed_items,
            a.abstained_items,
            a.unsupported_or_failed_items,
            fmt_opt_u64(a.exact_agreement_bps),
            fmt_opt_u64(a.precision_bps),
            fmt_opt_u64(a.recall_bps),
            fmt_opt_u64(a.f1_bps),
            a.over_filing_fp,
            a.under_filing_fn,
            a.disagreement_vs_first_pass_items,
            fmt_opt_i64(a.delta_exact_agreement_bps),
            a.unqualified_comparison_allowed,
            a.known_labeling_cost_floor_units,
            fmt_opt_u64(a.exact_labeling_cost_units),
            fmt_opt_u64(a.amortized_rule_authoring_x1000),
            a.verdict,
        );
    }

    text.push_str(
        "\n## Separate downstream held-out cohort impact\n\n\
         | Arm | Cohort | Passed/Planned | Pass rate (bps) | Delta vs first-pass (bps) | Cohort verdict |\n\
         | --- | --- | --- | --- | --- | --- |\n",
    );
    for a in &report.arms {
        for d in &a.downstream_cohorts {
            let _ = writeln!(
                text,
                "| {} | {} | {}/{} | {} | {} | {} |",
                a.arm_id,
                d.cohort_id,
                d.passed,
                d.planned,
                d.pass_rate_bps,
                fmt_opt_i64(d.delta_vs_first_pass_bps),
                d.cohort_verdict,
            );
        }
    }
    text.push_str(
        "\nRule-authoring cost is counted as a labeling cost and amortized across filed items; missing or stub cost is never coerced to zero, and definite budget overflow takes precedence over incomplete cost. Tagging agreement is kept strictly separate from downstream held-out cohort impact. No X/Instagram archive was scraped, no paid Anthropic/Apify API ran, and `#13` remains separate from `#14` (SSR) and `#9` (Jev). The empty `COMPLETE` marker denotes artifact publication only.\n",
    );
    text
}
