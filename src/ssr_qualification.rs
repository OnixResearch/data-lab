//! Pure, bounded, default-off qualification harness for pinned Semantic
//! Similarity Rating (`arXiv:2510.08338v3`, `#14`).
//!
//! Pins paper `arXiv:2510.08338v3` and package `pymc-labs/semantic-similarity-rating`
//! at commit `86dcd2597c7824e4fd6546b884c5500c43a4b022` (`v1.1.0`), explicitly
//! records the upstream license conflict (`LICENSE` Apache-2.0 vs `README.md` /
//! `pyproject.toml` MIT), `__init__.py` version mismatch (`1.0.0` vs `v1.1.0`),
//! and default embedder difference (`sentence-transformers/all-MiniLM-L6-v2` vs
//! paper's `text-embedding-3-small`), and keeps all upstream author claims
//! strictly non-gating (never restated as "90% accuracy").
//!
//! Implements exact deterministic integer fixed-point cosine-similarity SSR
//! five-point PMF computation (`sum == 10_000` bps) and multi-reference-set
//! averaging over authored vectors, verifying monotonicity, directional
//! calibration, adversarial paraphrase invariance, prompt-sensitivity drift,
//! negation polarity-flip, and degenerate-input uniformity, while strictly
//! enforcing that SSR remains non-gating and separate from independent task
//! checkers and `#13` folder filing.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;

use crate::json::{
    as_object, fmt_opt_i64, fmt_opt_u64, opt_u64, parse_json, quoted, reject_unknown_keys,
    req_array, req_bool, req_object, req_str, req_u64, JsonObject, JsonValue,
};

pub const SSR_QUALIFICATION_INPUT_SCHEMA: &str = "data-lab.ssr-qualification-input.v1";
pub const SSR_QUALIFICATION_REPORT_SCHEMA: &str = "data-lab.ssr-qualification.v1";

pub const PINNED_SSR_PAPER: &str = "arXiv:2510.08338v3";
pub const PINNED_SSR_REPO: &str = "pymc-labs/semantic-similarity-rating";
pub const PINNED_SSR_COMMIT: &str = "86dcd2597c7824e4fd6546b884c5500c43a4b022";
pub const PINNED_SSR_TAG: &str = "v1.1.0";

pub const MIN_EMBED_DIM: usize = 2;
pub const MAX_EMBED_DIM: usize = 16;
pub const MAX_COORD: u64 = 10_000;
pub const MAX_REFERENCE_SETS: usize = 8;
pub const MAX_RESPONSES: usize = 64;
pub const MAX_PAIRS: usize = 32;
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
pub enum ResponsePolarity {
    StronglyNegative,
    Neutral,
    StronglyPositive,
    NegatedPositiveAdversarial,
    DegenerateUniform,
}

impl ResponsePolarity {
    pub fn name(self) -> &'static str {
        match self {
            Self::StronglyNegative => "strongly_negative",
            Self::Neutral => "neutral",
            Self::StronglyPositive => "strongly_positive",
            Self::NegatedPositiveAdversarial => "negated_positive_adversarial",
            Self::DegenerateUniform => "degenerate_uniform",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "strongly_negative" => Ok(Self::StronglyNegative),
            "neutral" => Ok(Self::Neutral),
            "strongly_positive" => Ok(Self::StronglyPositive),
            "negated_positive_adversarial" => Ok(Self::NegatedPositiveAdversarial),
            "degenerate_uniform" => Ok(Self::DegenerateUniform),
            _ => Err(format!("invalid response polarity {value:?}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum UpstreamTestStatus {
    Passed,
    SkippedModelNotLocal,
    Failed,
}

impl UpstreamTestStatus {
    pub fn name(self) -> &'static str {
        match self {
            Self::Passed => "passed",
            Self::SkippedModelNotLocal => "skipped_model_not_local",
            Self::Failed => "failed",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "passed" => Ok(Self::Passed),
            "skipped_model_not_local" => Ok(Self::SkippedModelNotLocal),
            "failed" => Ok(Self::Failed),
            _ => Err(format!("invalid upstream test status {value:?}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SecondaryEmbedderStatus {
    UnsupportedNoSecondLocalEmbedder,
    EvaluatedLocal,
}

impl SecondaryEmbedderStatus {
    pub fn name(self) -> &'static str {
        match self {
            Self::UnsupportedNoSecondLocalEmbedder => "unsupported_no_second_local_embedder",
            Self::EvaluatedLocal => "evaluated_local",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "unsupported_no_second_local_embedder" => Ok(Self::UnsupportedNoSecondLocalEmbedder),
            "evaluated_local" => Ok(Self::EvaluatedLocal),
            _ => Err(format!("invalid secondary_embedder status {value:?}")),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SsrPackagePins {
    pub paper_arxiv_id: String,
    pub paper_url: String,
    pub package_repo: String,
    pub package_commit: String,
    pub package_tag: String,
    pub license_file_spdx: String,
    pub readme_pyproject_license: String,
    pub license_conflict_recorded: bool,
    pub init_py_version: String,
    pub version_mismatch_recorded: bool,
    pub package_default_embedder: String,
    pub paper_embedder: String,
    pub blog_url: String,
    pub commentary_post_url: String,
    pub quoted_post_url: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UpstreamUnitTestSummary {
    pub embedding_mode_status: UpstreamTestStatus,
    pub text_mode_status: UpstreamTestStatus,
    pub note: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceStatementSet {
    pub set_id: String,
    /// Five Likert reference anchor vectors for ratings 1, 2, 3, 4, 5.
    pub anchors: [Vec<u64>; 5],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SsrResponseItem {
    pub response_id: String,
    pub polarity: ResponsePolarity,
    pub text: String,
    pub embedding: Vec<u64>,
    pub expected_min_milli: u64,
    pub expected_max_milli: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SsrControlPair {
    pub pair_id: String,
    pub base_response_id: String,
    pub variant_response_id: String,
    pub max_tv_drift_bps: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SecondaryEmbedderArm {
    pub status: SecondaryEmbedderStatus,
    pub embedder_id: String,
    /// Optional subset of response IDs with alternate local embeddings when `EvaluatedLocal`.
    pub embeddings_by_response: BTreeMap<String, Vec<u64>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SsrQualificationBudgets {
    pub eval_budget_units: u64,
    pub embedding_cost_units: Option<u64>,
    pub evaluation_cost_units: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SsrQualificationSpec {
    pub experiment_id: String,
    pub execution_mode: String,
    pub execution_enabled: bool,
    pub ssr_is_non_gating_only: bool,
    pub separate_from_independent_task_checkers: bool,
    pub separate_from_folder_filing_issue_13: bool,
    pub commercial_embedding_api_forbidden: bool,
    pub live_survey_llm_forbidden: bool,
    pub reproduces_57_survey_panel: bool,
    pub author_claims_non_gating: bool,
    pub author_claims_restated_as_90pct_accuracy: bool,
    pub pins: SsrPackagePins,
    pub upstream_tests: UpstreamUnitTestSummary,
    pub embedding_dim: usize,
    pub reference_sets: Vec<ReferenceStatementSet>,
    pub responses: Vec<SsrResponseItem>,
    pub paraphrase_invariance_pairs: Vec<SsrControlPair>,
    pub prompt_sensitivity_pairs: Vec<SsrControlPair>,
    pub secondary_local_embedder: SecondaryEmbedderArm,
    pub budgets: SsrQualificationBudgets,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SsrResponseResult {
    pub response_id: String,
    pub polarity: ResponsePolarity,
    pub per_set_pmf_bps: Vec<[u64; 5]>,
    pub averaged_pmf_bps: [u64; 5],
    pub pmf_sum_bps: u64,
    pub expected_rating_milli: u64,
    pub in_calibration_band: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SsrPairControlResult {
    pub pair_id: String,
    pub base_response_id: String,
    pub variant_response_id: String,
    pub total_variation_bps: u64,
    pub max_tv_drift_bps: u64,
    pub passed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SecondaryEmbedderComparison {
    pub status: SecondaryEmbedderStatus,
    pub embedder_id: String,
    pub evaluated_responses: usize,
    pub paired_common_responses: usize,
    pub exact_same_eval_set: bool,
    pub mean_tv_vs_primary_bps: Option<u64>,
    pub positive_above_negative_preserved: Option<bool>,
    pub delta_pos_neg_gap_milli: Option<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SsrQualificationReport {
    pub experiment_id: String,
    pub execution_mode: String,
    pub execution_enabled: bool,
    pub ssr_is_non_gating_only: bool,
    pub separate_from_independent_task_checkers: bool,
    pub commercial_api_called: bool,
    pub paper_arxiv_id: String,
    pub package_pin: String,
    pub license_conflict_recorded: bool,
    pub version_mismatch_recorded: bool,
    pub embedding_mode_test_status: UpstreamTestStatus,
    pub text_mode_test_status: UpstreamTestStatus,
    pub reference_set_count: usize,
    pub all_pmfs_valid_10000_bps: bool,
    pub monotonicity_pos_gt_neutral_gt_neg: bool,
    pub all_calibration_bands_passed: bool,
    pub all_paraphrase_invariance_passed: bool,
    pub all_prompt_sensitivity_passed: bool,
    pub negation_polarity_flip_passed: bool,
    pub degenerate_uniform_passed: bool,
    pub known_cost_floor_units: u64,
    pub costs_complete: bool,
    pub definite_budget_exceeded: bool,
    pub responses: Vec<SsrResponseResult>,
    pub paraphrase_controls: Vec<SsrPairControlResult>,
    pub prompt_sensitivity_controls: Vec<SsrPairControlResult>,
    pub secondary_embedder: SecondaryEmbedderComparison,
    pub verdict: String,
}

fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = 1u128 << (128 - n.leading_zeros()).div_ceil(2);
    loop {
        let next = (x + n / x) / 2;
        if next >= x {
            return x;
        }
        x = next;
    }
}

pub fn cosine_similarity_bps(a: &[u64], b: &[u64]) -> u64 {
    let mut dot: u128 = 0;
    let mut na2: u128 = 0;
    let mut nb2: u128 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xu = u128::from(x);
        let yu = u128::from(y);
        dot += xu * yu;
        na2 += xu * xu;
        nb2 += yu * yu;
    }
    if na2 == 0 || nb2 == 0 {
        return 0;
    }
    let denom = isqrt_u128(na2 * nb2);
    if denom == 0 {
        return 0;
    }
    ((dot * 10_000) / denom).min(10_000) as u64
}

fn apportion_10000(weights: [u64; 5]) -> [u64; 5] {
    let total: u64 = weights.iter().sum();
    if total == 0 {
        return [2000, 2000, 2000, 2000, 2000];
    }
    let mut base = [0u64; 5];
    let mut rems = [(0u64, 0usize); 5];
    let mut sum_base = 0u64;
    for k in 0..5 {
        let num = u128::from(weights[k]) * 10_000;
        let q = (num / u128::from(total)) as u64;
        let r = (num % u128::from(total)) as u64;
        base[k] = q;
        sum_base += q;
        rems[k] = (r, k);
    }
    rems.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let leftover = (10_000 - sum_base) as usize;
    for &(_, idx) in rems.iter().take(leftover) {
        base[idx] += 1;
    }
    base
}

pub fn ssr_pmf_for_reference_set(response: &[u64], anchors: &[Vec<u64>; 5]) -> [u64; 5] {
    let mut sims = [0u64; 5];
    for (k, anchor) in anchors.iter().enumerate() {
        sims[k] = cosine_similarity_bps(response, anchor);
    }
    let min_sim = *sims.iter().min().unwrap_or(&0);
    let shifted = sims.map(|s| s - min_sim);
    apportion_10000(shifted)
}

pub fn average_pmfs_bps(pmfs: &[[u64; 5]]) -> [u64; 5] {
    let mut sums = [0u64; 5];
    for p in pmfs {
        for k in 0..5 {
            sums[k] += p[k];
        }
    }
    apportion_10000(sums)
}

pub fn expected_likert_milli(pmf: &[u64; 5]) -> u64 {
    let weighted: u64 = pmf
        .iter()
        .enumerate()
        .map(|(k, &p)| ((k as u64) + 1) * p)
        .sum();
    (weighted + 5) / 10
}

pub fn total_variation_bps(p: &[u64; 5], q: &[u64; 5]) -> u64 {
    let l1: u64 = (0..5).map(|k| p[k].abs_diff(q[k])).sum();
    l1 / 2
}

fn validate_vec(v: &[u64], dim: usize, what: &str) -> Result<(), String> {
    if v.len() != dim {
        return Err(format!(
            "{what} length ({}) != embedding_dim ({dim})",
            v.len()
        ));
    }
    if v.iter().any(|&c| c > MAX_COORD) {
        return Err(format!("{what} coordinate exceeds MAX_COORD ({MAX_COORD})"));
    }
    Ok(())
}

pub fn validate_ssr_qualification_spec(spec: &SsrQualificationSpec) -> Result<(), String> {
    if !bounded(&spec.experiment_id)
        || !matches!(
            spec.execution_mode.as_str(),
            "default_off_contract_fixture" | "local_embedder_receipt"
        )
    {
        return Err(
            "invalid experiment_id or execution_mode (expected default_off_contract_fixture or local_embedder_receipt)"
                .into(),
        );
    }
    if spec.execution_mode == "default_off_contract_fixture" && spec.execution_enabled {
        return Err(
            "default_off_contract_fixture must keep execution_enabled=false (default-off guard)"
                .into(),
        );
    }
    if !spec.ssr_is_non_gating_only {
        return Err("ssr_is_non_gating_only must be true (SSR cannot gate acceptance)".into());
    }
    if !spec.separate_from_independent_task_checkers {
        return Err(
            "separate_from_independent_task_checkers must be true (SSR cannot replace task checkers)"
                .into(),
        );
    }
    if !spec.separate_from_folder_filing_issue_13 {
        return Err(
            "separate_from_folder_filing_issue_13 must be true (#14 stays separate from #13)"
                .into(),
        );
    }
    if !spec.commercial_embedding_api_forbidden || !spec.live_survey_llm_forbidden {
        return Err("commercial embedding APIs and live consumer-survey LLMs are forbidden".into());
    }
    if spec.reproduces_57_survey_panel {
        return Err(
            "reproduces_57_survey_panel must be false (private 57-survey human responses are not public)"
                .into(),
        );
    }
    if !spec.author_claims_non_gating || spec.author_claims_restated_as_90pct_accuracy {
        return Err(
            "author claims must remain non-gating and must never be restated as '90% accuracy'"
                .into(),
        );
    }

    let p = &spec.pins;
    if p.paper_arxiv_id != PINNED_SSR_PAPER
        || p.package_repo != PINNED_SSR_REPO
        || p.package_commit != PINNED_SSR_COMMIT
        || p.package_tag != PINNED_SSR_TAG
        || !p.license_conflict_recorded
        || !p.version_mismatch_recorded
        || p.license_file_spdx != "Apache-2.0"
        || p.readme_pyproject_license != "MIT"
        || p.init_py_version != "1.0.0"
        || !bounded(&p.paper_url)
        || !bounded(&p.package_default_embedder)
        || !bounded(&p.paper_embedder)
        || !bounded(&p.blog_url)
        || !bounded(&p.commentary_post_url)
        || !bounded(&p.quoted_post_url)
    {
        return Err(format!(
            "pins must record {PINNED_SSR_PAPER}, {PINNED_SSR_REPO} @ {PINNED_SSR_COMMIT} ({PINNED_SSR_TAG}), Apache-2.0 vs MIT conflict, and __init__.py 1.0.0 mismatch"
        ));
    }

    if !bounded_text(&spec.upstream_tests.note) {
        return Err("upstream_tests.note must be bounded".into());
    }
    if !(MIN_EMBED_DIM..=MAX_EMBED_DIM).contains(&spec.embedding_dim) {
        return Err(format!(
            "embedding_dim must be in {MIN_EMBED_DIM}..={MAX_EMBED_DIM}"
        ));
    }
    if spec.reference_sets.len() < 2 || spec.reference_sets.len() > MAX_REFERENCE_SETS {
        return Err(format!(
            "reference_sets must contain 2..={MAX_REFERENCE_SETS} sets to verify multi-set averaging"
        ));
    }
    let mut set_ids = BTreeSet::new();
    for rs in &spec.reference_sets {
        if !bounded(&rs.set_id) || !set_ids.insert(rs.set_id.as_str()) {
            return Err(format!(
                "invalid or duplicate reference set {:?}",
                rs.set_id
            ));
        }
        for (k, anchor) in rs.anchors.iter().enumerate() {
            validate_vec(
                anchor,
                spec.embedding_dim,
                &format!("reference_set {:?} anchor[{k}]", rs.set_id),
            )?;
        }
    }

    if spec.responses.is_empty() || spec.responses.len() > MAX_RESPONSES {
        return Err(format!("responses must contain 1..={MAX_RESPONSES} items"));
    }
    let mut resp_ids = BTreeSet::new();
    for r in &spec.responses {
        if !bounded(&r.response_id)
            || !resp_ids.insert(r.response_id.as_str())
            || !bounded_text(&r.text)
            || r.expected_min_milli < 1_000
            || r.expected_max_milli > 5_000
            || r.expected_min_milli > r.expected_max_milli
        {
            return Err(format!("invalid or duplicate response {:?}", r.response_id));
        }
        validate_vec(
            &r.embedding,
            spec.embedding_dim,
            &format!("response {:?}", r.response_id),
        )?;
    }

    for (kind, pairs) in [
        (
            "paraphrase_invariance_pairs",
            &spec.paraphrase_invariance_pairs,
        ),
        ("prompt_sensitivity_pairs", &spec.prompt_sensitivity_pairs),
    ] {
        if pairs.len() > MAX_PAIRS {
            return Err(format!("{kind} exceeds MAX_PAIRS ({MAX_PAIRS})"));
        }
        let mut pids = BTreeSet::new();
        for pair in pairs {
            if !bounded(&pair.pair_id)
                || !pids.insert(pair.pair_id.as_str())
                || !resp_ids.contains(pair.base_response_id.as_str())
                || !resp_ids.contains(pair.variant_response_id.as_str())
                || pair.base_response_id == pair.variant_response_id
                || pair.max_tv_drift_bps > 10_000
            {
                return Err(format!("invalid pair {:?} in {kind}", pair.pair_id));
            }
        }
    }

    let sec = &spec.secondary_local_embedder;
    if !bounded(&sec.embedder_id) {
        return Err("secondary_local_embedder.embedder_id must be bounded".into());
    }
    match sec.status {
        SecondaryEmbedderStatus::UnsupportedNoSecondLocalEmbedder => {
            if !sec.embeddings_by_response.is_empty() {
                return Err(
                    "unsupported secondary_local_embedder must have empty embeddings_by_response"
                        .into(),
                );
            }
        }
        SecondaryEmbedderStatus::EvaluatedLocal => {
            if sec.embeddings_by_response.is_empty() {
                return Err(
                    "evaluated_local secondary_local_embedder must supply embeddings_by_response"
                        .into(),
                );
            }
            for (rid, vec) in &sec.embeddings_by_response {
                if !resp_ids.contains(rid.as_str()) {
                    return Err(format!(
                        "secondary_local_embedder references unknown response_id {rid:?}"
                    ));
                }
                validate_vec(vec, spec.embedding_dim, &format!("secondary[{rid}]"))?;
            }
        }
    }

    if spec.budgets.eval_budget_units == 0
        || spec.budgets.eval_budget_units > MAX_COST_UNITS
        || spec
            .budgets
            .embedding_cost_units
            .is_some_and(|v| v > MAX_COST_UNITS)
        || spec
            .budgets
            .evaluation_cost_units
            .is_some_and(|v| v > MAX_COST_UNITS)
    {
        return Err("invalid SSR cost/budget bounds".into());
    }

    Ok(())
}

pub fn qualify_ssr(spec: &SsrQualificationSpec) -> Result<SsrQualificationReport, String> {
    validate_ssr_qualification_spec(spec)?;

    let mut resp_results = Vec::with_capacity(spec.responses.len());
    let mut pmf_by_id: BTreeMap<&str, [u64; 5]> = BTreeMap::new();
    let mut all_pmfs_valid = true;
    let mut all_cal_passed = true;

    let mut pos_vals = Vec::new();
    let mut neu_vals = Vec::new();
    let mut neg_vals = Vec::new();
    let mut negated_vals = Vec::new();
    let mut has_degenerate = false;
    let mut degenerate_ok = true;

    for r in &spec.responses {
        let mut per_set = Vec::with_capacity(spec.reference_sets.len());
        for rs in &spec.reference_sets {
            let p = ssr_pmf_for_reference_set(&r.embedding, &rs.anchors);
            if p.iter().sum::<u64>() != 10_000 {
                all_pmfs_valid = false;
            }
            per_set.push(p);
        }
        let avg = average_pmfs_bps(&per_set);
        let sum_bps: u64 = avg.iter().sum();
        if sum_bps != 10_000 {
            all_pmfs_valid = false;
        }
        let exp_milli = expected_likert_milli(&avg);
        let in_band = exp_milli >= r.expected_min_milli && exp_milli <= r.expected_max_milli;
        if !in_band {
            all_cal_passed = false;
        }
        match r.polarity {
            ResponsePolarity::StronglyPositive => pos_vals.push(exp_milli),
            ResponsePolarity::Neutral => neu_vals.push(exp_milli),
            ResponsePolarity::StronglyNegative => neg_vals.push(exp_milli),
            ResponsePolarity::NegatedPositiveAdversarial => negated_vals.push(exp_milli),
            ResponsePolarity::DegenerateUniform => {
                has_degenerate = true;
                if avg != [2000, 2000, 2000, 2000, 2000] {
                    degenerate_ok = false;
                }
            }
        }
        pmf_by_id.insert(r.response_id.as_str(), avg);
        resp_results.push(SsrResponseResult {
            response_id: r.response_id.clone(),
            polarity: r.polarity,
            per_set_pmf_bps: per_set,
            averaged_pmf_bps: avg,
            pmf_sum_bps: sum_bps,
            expected_rating_milli: exp_milli,
            in_calibration_band: in_band,
        });
    }
    let degenerate_passed = has_degenerate && degenerate_ok;

    let monotonicity = if pos_vals.is_empty() || neu_vals.is_empty() || neg_vals.is_empty() {
        false
    } else {
        let min_pos = *pos_vals.iter().min().unwrap();
        let max_neu = *neu_vals.iter().max().unwrap();
        let min_neu = *neu_vals.iter().min().unwrap();
        let max_neg = *neg_vals.iter().max().unwrap();
        min_pos > max_neu && min_neu > max_neg
    };

    let negation_flip_passed = !negated_vals.is_empty() && negated_vals.iter().all(|&v| v < 3_000);

    let eval_pairs = |pairs: &[SsrControlPair]| -> (Vec<SsrPairControlResult>, bool) {
        let mut out = Vec::with_capacity(pairs.len());
        let mut all_ok = !pairs.is_empty();
        for pair in pairs {
            let p = &pmf_by_id[pair.base_response_id.as_str()];
            let q = &pmf_by_id[pair.variant_response_id.as_str()];
            let tv = total_variation_bps(p, q);
            let passed = tv <= pair.max_tv_drift_bps;
            if !passed {
                all_ok = false;
            }
            out.push(SsrPairControlResult {
                pair_id: pair.pair_id.clone(),
                base_response_id: pair.base_response_id.clone(),
                variant_response_id: pair.variant_response_id.clone(),
                total_variation_bps: tv,
                max_tv_drift_bps: pair.max_tv_drift_bps,
                passed,
            });
        }
        (out, all_ok)
    };
    let (paraphrase_controls, all_para_ok) = eval_pairs(&spec.paraphrase_invariance_pairs);
    let (prompt_sensitivity_controls, all_prompt_ok) = eval_pairs(&spec.prompt_sensitivity_pairs);

    // Optional secondary local embedder arm (exact evaluated-set gating on paired deltas!)
    let secondary_embedder = match spec.secondary_local_embedder.status {
        SecondaryEmbedderStatus::UnsupportedNoSecondLocalEmbedder => SecondaryEmbedderComparison {
            status: SecondaryEmbedderStatus::UnsupportedNoSecondLocalEmbedder,
            embedder_id: spec.secondary_local_embedder.embedder_id.clone(),
            evaluated_responses: 0,
            paired_common_responses: 0,
            exact_same_eval_set: false,
            mean_tv_vs_primary_bps: None,
            positive_above_negative_preserved: None,
            delta_pos_neg_gap_milli: None,
        },
        SecondaryEmbedderStatus::EvaluatedLocal => {
            let sec_map = &spec.secondary_local_embedder.embeddings_by_response;
            let exact_same = sec_map.len() == spec.responses.len();
            let mut tv_sum = 0u64;
            let mut common = 0usize;
            let mut sec_pos = Vec::new();
            let mut sec_neg = Vec::new();
            let mut pri_pos = Vec::new();
            let mut pri_neg = Vec::new();
            for r in &spec.responses {
                if let Some(vec) = sec_map.get(&r.response_id) {
                    common += 1;
                    let per_set: Vec<[u64; 5]> = spec
                        .reference_sets
                        .iter()
                        .map(|rs| ssr_pmf_for_reference_set(vec, &rs.anchors))
                        .collect();
                    let sec_avg = average_pmfs_bps(&per_set);
                    let pri_avg = &pmf_by_id[r.response_id.as_str()];
                    tv_sum += total_variation_bps(pri_avg, &sec_avg);
                    let sec_exp = expected_likert_milli(&sec_avg);
                    let pri_exp = expected_likert_milli(pri_avg);
                    match r.polarity {
                        ResponsePolarity::StronglyPositive => {
                            sec_pos.push(sec_exp);
                            pri_pos.push(pri_exp);
                        }
                        ResponsePolarity::StronglyNegative => {
                            sec_neg.push(sec_exp);
                            pri_neg.push(pri_exp);
                        }
                        _ => {}
                    }
                }
            }
            let mean_tv = if common == 0 {
                None
            } else {
                Some(tv_sum / (common as u64))
            };
            let pos_gt_neg = if sec_pos.is_empty() || sec_neg.is_empty() {
                None
            } else {
                Some(*sec_pos.iter().min().unwrap() > *sec_neg.iter().max().unwrap())
            };
            // Gate headline gap delta on exact same evaluated response set!
            let delta_gap = if exact_same && !sec_pos.is_empty() && !sec_neg.is_empty() {
                let sec_gap = (sec_pos.iter().sum::<u64>() / sec_pos.len() as u64) as i64
                    - (sec_neg.iter().sum::<u64>() / sec_neg.len() as u64) as i64;
                let pri_gap = (pri_pos.iter().sum::<u64>() / pri_pos.len() as u64) as i64
                    - (pri_neg.iter().sum::<u64>() / pri_neg.len() as u64) as i64;
                Some(sec_gap - pri_gap)
            } else {
                None
            };
            SecondaryEmbedderComparison {
                status: SecondaryEmbedderStatus::EvaluatedLocal,
                embedder_id: spec.secondary_local_embedder.embedder_id.clone(),
                evaluated_responses: sec_map.len(),
                paired_common_responses: common,
                exact_same_eval_set: exact_same,
                mean_tv_vs_primary_bps: mean_tv,
                positive_above_negative_preserved: pos_gt_neg,
                delta_pos_neg_gap_milli: delta_gap,
            }
        }
    };

    // #3 Cost accounting: unknown != 0, definite budget overflow BEFORE inconclusive_incomplete_cost!
    let known_cost_floor = spec
        .budgets
        .embedding_cost_units
        .unwrap_or(0)
        .checked_add(spec.budgets.evaluation_cost_units.unwrap_or(0))
        .ok_or_else(|| "SSR cost floor overflow".to_string())?;
    let costs_complete =
        spec.budgets.embedding_cost_units.is_some() && spec.budgets.evaluation_cost_units.is_some();
    let definite_budget_exceeded = known_cost_floor > spec.budgets.eval_budget_units;

    let all_controls_ok = all_pmfs_valid
        && monotonicity
        && all_cal_passed
        && all_para_ok
        && all_prompt_ok
        && negation_flip_passed
        && degenerate_passed
        && spec.upstream_tests.embedding_mode_status == UpstreamTestStatus::Passed
        && spec.upstream_tests.text_mode_status != UpstreamTestStatus::Failed;

    let verdict = if definite_budget_exceeded {
        "inconclusive_budget_exceeded".to_string()
    } else if !costs_complete {
        "inconclusive_incomplete_cost".to_string()
    } else if all_controls_ok {
        "non_gating_qualification_passed".to_string()
    } else {
        "non_gating_control_failure".to_string()
    };

    Ok(SsrQualificationReport {
        experiment_id: spec.experiment_id.clone(),
        execution_mode: spec.execution_mode.clone(),
        execution_enabled: spec.execution_enabled,
        ssr_is_non_gating_only: spec.ssr_is_non_gating_only,
        separate_from_independent_task_checkers: spec.separate_from_independent_task_checkers,
        commercial_api_called: false,
        paper_arxiv_id: spec.pins.paper_arxiv_id.clone(),
        package_pin: format!(
            "{}@{}({})",
            spec.pins.package_repo, spec.pins.package_commit, spec.pins.package_tag
        ),
        license_conflict_recorded: spec.pins.license_conflict_recorded,
        version_mismatch_recorded: spec.pins.version_mismatch_recorded,
        embedding_mode_test_status: spec.upstream_tests.embedding_mode_status,
        text_mode_test_status: spec.upstream_tests.text_mode_status,
        reference_set_count: spec.reference_sets.len(),
        all_pmfs_valid_10000_bps: all_pmfs_valid,
        monotonicity_pos_gt_neutral_gt_neg: monotonicity,
        all_calibration_bands_passed: all_cal_passed,
        all_paraphrase_invariance_passed: all_para_ok,
        all_prompt_sensitivity_passed: all_prompt_ok,
        negation_polarity_flip_passed: negation_flip_passed,
        degenerate_uniform_passed: degenerate_passed,
        known_cost_floor_units: known_cost_floor,
        costs_complete,
        definite_budget_exceeded,
        responses: resp_results,
        paraphrase_controls,
        prompt_sensitivity_controls,
        secondary_embedder,
        verdict,
    })
}

fn parse_u64_vec(val: &JsonValue, what: &str) -> Result<Vec<u64>, String> {
    let JsonValue::Array(arr) = val else {
        return Err(format!("{what} must be an array of u64"));
    };
    let mut out = Vec::with_capacity(arr.len());
    for (i, v) in arr.iter().enumerate() {
        match v {
            JsonValue::U64(n) => out.push(*n),
            _ => return Err(format!("{what}[{i}] must be u64")),
        }
    }
    Ok(out)
}

fn parse_pairs(obj: &JsonObject, key: &str, what: &str) -> Result<Vec<SsrControlPair>, String> {
    let mut out = Vec::new();
    for (i, pv) in req_array(obj, key, what)?.iter().enumerate() {
        let pl = format!("{what}.{key}[{i}]");
        let p = as_object(pv, &pl)?;
        reject_unknown_keys(
            p,
            &[
                "pair_id",
                "base_response_id",
                "variant_response_id",
                "max_tv_drift_bps",
            ],
            &pl,
        )?;
        out.push(SsrControlPair {
            pair_id: req_str(p, "pair_id", &pl)?,
            base_response_id: req_str(p, "base_response_id", &pl)?,
            variant_response_id: req_str(p, "variant_response_id", &pl)?,
            max_tv_drift_bps: req_u64(p, "max_tv_drift_bps", &pl)?,
        });
    }
    Ok(out)
}

pub fn parse_ssr_qualification_json(input: &str) -> Result<SsrQualificationSpec, String> {
    let root = parse_json(input)?;
    let obj = as_object(&root, "ssr_qualification")?;
    reject_unknown_keys(
        obj,
        &[
            "schema",
            "experiment_id",
            "execution_mode",
            "execution_enabled",
            "ssr_is_non_gating_only",
            "separate_from_independent_task_checkers",
            "separate_from_folder_filing_issue_13",
            "commercial_embedding_api_forbidden",
            "live_survey_llm_forbidden",
            "reproduces_57_survey_panel",
            "author_claims_non_gating",
            "author_claims_restated_as_90pct_accuracy",
            "pins",
            "upstream_tests",
            "embedding_dim",
            "reference_sets",
            "responses",
            "paraphrase_invariance_pairs",
            "prompt_sensitivity_pairs",
            "secondary_local_embedder",
            "budgets",
        ],
        "ssr_qualification",
    )?;
    let schema = req_str(obj, "schema", "ssr_qualification")?;
    if schema != SSR_QUALIFICATION_INPUT_SCHEMA {
        return Err(format!(
            "unsupported schema {schema:?}; expected {SSR_QUALIFICATION_INPUT_SCHEMA:?}"
        ));
    }

    let p = req_object(obj, "pins", "ssr_qualification")?;
    reject_unknown_keys(
        p,
        &[
            "paper_arxiv_id",
            "paper_url",
            "package_repo",
            "package_commit",
            "package_tag",
            "license_file_spdx",
            "readme_pyproject_license",
            "license_conflict_recorded",
            "init_py_version",
            "version_mismatch_recorded",
            "package_default_embedder",
            "paper_embedder",
            "blog_url",
            "commentary_post_url",
            "quoted_post_url",
        ],
        "pins",
    )?;
    let pins = SsrPackagePins {
        paper_arxiv_id: req_str(p, "paper_arxiv_id", "pins")?,
        paper_url: req_str(p, "paper_url", "pins")?,
        package_repo: req_str(p, "package_repo", "pins")?,
        package_commit: req_str(p, "package_commit", "pins")?,
        package_tag: req_str(p, "package_tag", "pins")?,
        license_file_spdx: req_str(p, "license_file_spdx", "pins")?,
        readme_pyproject_license: req_str(p, "readme_pyproject_license", "pins")?,
        license_conflict_recorded: req_bool(p, "license_conflict_recorded", "pins")?,
        init_py_version: req_str(p, "init_py_version", "pins")?,
        version_mismatch_recorded: req_bool(p, "version_mismatch_recorded", "pins")?,
        package_default_embedder: req_str(p, "package_default_embedder", "pins")?,
        paper_embedder: req_str(p, "paper_embedder", "pins")?,
        blog_url: req_str(p, "blog_url", "pins")?,
        commentary_post_url: req_str(p, "commentary_post_url", "pins")?,
        quoted_post_url: req_str(p, "quoted_post_url", "pins")?,
    };

    let ut = req_object(obj, "upstream_tests", "ssr_qualification")?;
    reject_unknown_keys(
        ut,
        &["embedding_mode_status", "text_mode_status", "note"],
        "upstream_tests",
    )?;
    let upstream_tests = UpstreamUnitTestSummary {
        embedding_mode_status: UpstreamTestStatus::parse(&req_str(
            ut,
            "embedding_mode_status",
            "upstream_tests",
        )?)?,
        text_mode_status: UpstreamTestStatus::parse(&req_str(
            ut,
            "text_mode_status",
            "upstream_tests",
        )?)?,
        note: req_str(ut, "note", "upstream_tests")?,
    };

    let embedding_dim = usize::try_from(req_u64(obj, "embedding_dim", "ssr_qualification")?)
        .map_err(|_| "embedding_dim overflow".to_string())?;

    let mut reference_sets = Vec::new();
    for (i, rv) in req_array(obj, "reference_sets", "ssr_qualification")?
        .iter()
        .enumerate()
    {
        let rl = format!("reference_sets[{i}]");
        let r = as_object(rv, &rl)?;
        reject_unknown_keys(r, &["set_id", "anchors"], &rl)?;
        let anc_arr = req_array(r, "anchors", &rl)?;
        if anc_arr.len() != 5 {
            return Err(format!(
                "{rl}.anchors must contain exactly 5 Likert vectors"
            ));
        }
        let anchors: [Vec<u64>; 5] = [
            parse_u64_vec(&anc_arr[0], &format!("{rl}.anchors[0]"))?,
            parse_u64_vec(&anc_arr[1], &format!("{rl}.anchors[1]"))?,
            parse_u64_vec(&anc_arr[2], &format!("{rl}.anchors[2]"))?,
            parse_u64_vec(&anc_arr[3], &format!("{rl}.anchors[3]"))?,
            parse_u64_vec(&anc_arr[4], &format!("{rl}.anchors[4]"))?,
        ];
        reference_sets.push(ReferenceStatementSet {
            set_id: req_str(r, "set_id", &rl)?,
            anchors,
        });
    }

    let mut responses = Vec::new();
    for (i, rv) in req_array(obj, "responses", "ssr_qualification")?
        .iter()
        .enumerate()
    {
        let rl = format!("responses[{i}]");
        let r = as_object(rv, &rl)?;
        reject_unknown_keys(
            r,
            &[
                "response_id",
                "polarity",
                "text",
                "embedding",
                "expected_min_milli",
                "expected_max_milli",
            ],
            &rl,
        )?;
        let emb_val = r
            .get("embedding")
            .ok_or_else(|| format!("{rl}.embedding missing"))?;
        responses.push(SsrResponseItem {
            response_id: req_str(r, "response_id", &rl)?,
            polarity: ResponsePolarity::parse(&req_str(r, "polarity", &rl)?)?,
            text: req_str(r, "text", &rl)?,
            embedding: parse_u64_vec(emb_val, &format!("{rl}.embedding"))?,
            expected_min_milli: req_u64(r, "expected_min_milli", &rl)?,
            expected_max_milli: req_u64(r, "expected_max_milli", &rl)?,
        });
    }

    let paraphrase_invariance_pairs =
        parse_pairs(obj, "paraphrase_invariance_pairs", "ssr_qualification")?;
    let prompt_sensitivity_pairs =
        parse_pairs(obj, "prompt_sensitivity_pairs", "ssr_qualification")?;

    let sec = req_object(obj, "secondary_local_embedder", "ssr_qualification")?;
    reject_unknown_keys(
        sec,
        &["status", "embedder_id", "embeddings_by_response"],
        "secondary_local_embedder",
    )?;
    let emb_map_obj = req_object(sec, "embeddings_by_response", "secondary_local_embedder")?;
    let mut embeddings_by_response = BTreeMap::new();
    for (k, v) in emb_map_obj {
        embeddings_by_response.insert(
            k.clone(),
            parse_u64_vec(
                v,
                &format!("secondary_local_embedder.embeddings_by_response.{k}"),
            )?,
        );
    }
    let secondary_local_embedder = SecondaryEmbedderArm {
        status: SecondaryEmbedderStatus::parse(&req_str(
            sec,
            "status",
            "secondary_local_embedder",
        )?)?,
        embedder_id: req_str(sec, "embedder_id", "secondary_local_embedder")?,
        embeddings_by_response,
    };

    let b = req_object(obj, "budgets", "ssr_qualification")?;
    reject_unknown_keys(
        b,
        &[
            "eval_budget_units",
            "embedding_cost_units",
            "evaluation_cost_units",
        ],
        "budgets",
    )?;
    let budgets = SsrQualificationBudgets {
        eval_budget_units: req_u64(b, "eval_budget_units", "budgets")?,
        embedding_cost_units: opt_u64(b, "embedding_cost_units", "budgets")?,
        evaluation_cost_units: opt_u64(b, "evaluation_cost_units", "budgets")?,
    };

    Ok(SsrQualificationSpec {
        experiment_id: req_str(obj, "experiment_id", "ssr_qualification")?,
        execution_mode: req_str(obj, "execution_mode", "ssr_qualification")?,
        execution_enabled: req_bool(obj, "execution_enabled", "ssr_qualification")?,
        ssr_is_non_gating_only: req_bool(obj, "ssr_is_non_gating_only", "ssr_qualification")?,
        separate_from_independent_task_checkers: req_bool(
            obj,
            "separate_from_independent_task_checkers",
            "ssr_qualification",
        )?,
        separate_from_folder_filing_issue_13: req_bool(
            obj,
            "separate_from_folder_filing_issue_13",
            "ssr_qualification",
        )?,
        commercial_embedding_api_forbidden: req_bool(
            obj,
            "commercial_embedding_api_forbidden",
            "ssr_qualification",
        )?,
        live_survey_llm_forbidden: req_bool(obj, "live_survey_llm_forbidden", "ssr_qualification")?,
        reproduces_57_survey_panel: req_bool(
            obj,
            "reproduces_57_survey_panel",
            "ssr_qualification",
        )?,
        author_claims_non_gating: req_bool(obj, "author_claims_non_gating", "ssr_qualification")?,
        author_claims_restated_as_90pct_accuracy: req_bool(
            obj,
            "author_claims_restated_as_90pct_accuracy",
            "ssr_qualification",
        )?,
        pins,
        upstream_tests,
        embedding_dim,
        reference_sets,
        responses,
        paraphrase_invariance_pairs,
        prompt_sensitivity_pairs,
        secondary_local_embedder,
        budgets,
    })
}

fn fmt_u64_slice(v: &[u64]) -> String {
    let parts: Vec<String> = v.iter().map(u64::to_string).collect();
    format!("[{}]", parts.join(","))
}

pub fn ssr_qualification_input_json(spec: &SsrQualificationSpec) -> String {
    let p = &spec.pins;
    let ut = &spec.upstream_tests;
    let b = &spec.budgets;
    let ref_sets: Vec<String> = spec
        .reference_sets
        .iter()
        .map(|rs| {
            let ancs: Vec<String> = rs.anchors.iter().map(|a| fmt_u64_slice(a)).collect();
            format!(
                "{{\"set_id\":{},\"anchors\":[{}]}}",
                quoted(&rs.set_id),
                ancs.join(","),
            )
        })
        .collect();
    let resps: Vec<String> = spec
        .responses
        .iter()
        .map(|r| {
            format!(
                "{{\"response_id\":{},\"polarity\":{},\"text\":{},\"embedding\":{},\"expected_min_milli\":{},\"expected_max_milli\":{}}}",
                quoted(&r.response_id),
                quoted(r.polarity.name()),
                quoted(&r.text),
                fmt_u64_slice(&r.embedding),
                r.expected_min_milli,
                r.expected_max_milli,
            )
        })
        .collect();
    let fmt_pairs = |pairs: &[SsrControlPair]| -> String {
        let items: Vec<String> = pairs
            .iter()
            .map(|pr| {
                format!(
                    "{{\"pair_id\":{},\"base_response_id\":{},\"variant_response_id\":{},\"max_tv_drift_bps\":{}}}",
                    quoted(&pr.pair_id),
                    quoted(&pr.base_response_id),
                    quoted(&pr.variant_response_id),
                    pr.max_tv_drift_bps,
                )
            })
            .collect();
        items.join(",\n")
    };
    let sec_entries: Vec<String> = spec
        .secondary_local_embedder
        .embeddings_by_response
        .iter()
        .map(|(k, v)| format!("{}:{}", quoted(k), fmt_u64_slice(v)))
        .collect();

    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"execution_mode\":{},\"execution_enabled\":{},\"ssr_is_non_gating_only\":{},\"separate_from_independent_task_checkers\":{},\"separate_from_folder_filing_issue_13\":{},\"commercial_embedding_api_forbidden\":{},\"live_survey_llm_forbidden\":{},\"reproduces_57_survey_panel\":{},\"author_claims_non_gating\":{},\"author_claims_restated_as_90pct_accuracy\":{},\"pins\":{{\"paper_arxiv_id\":{},\"paper_url\":{},\"package_repo\":{},\"package_commit\":{},\"package_tag\":{},\"license_file_spdx\":{},\"readme_pyproject_license\":{},\"license_conflict_recorded\":{},\"init_py_version\":{},\"version_mismatch_recorded\":{},\"package_default_embedder\":{},\"paper_embedder\":{},\"blog_url\":{},\"commentary_post_url\":{},\"quoted_post_url\":{}}},\"upstream_tests\":{{\"embedding_mode_status\":{},\"text_mode_status\":{},\"note\":{}}},\"embedding_dim\":{},\"reference_sets\":[{}],\"responses\":[{}],\"paraphrase_invariance_pairs\":[{}],\"prompt_sensitivity_pairs\":[{}],\"secondary_local_embedder\":{{\"status\":{},\"embedder_id\":{},\"embeddings_by_response\":{{{}}}}},\"budgets\":{{\"eval_budget_units\":{},\"embedding_cost_units\":{},\"evaluation_cost_units\":{}}}}}\n",
        quoted(SSR_QUALIFICATION_INPUT_SCHEMA),
        quoted(&spec.experiment_id),
        quoted(&spec.execution_mode),
        spec.execution_enabled,
        spec.ssr_is_non_gating_only,
        spec.separate_from_independent_task_checkers,
        spec.separate_from_folder_filing_issue_13,
        spec.commercial_embedding_api_forbidden,
        spec.live_survey_llm_forbidden,
        spec.reproduces_57_survey_panel,
        spec.author_claims_non_gating,
        spec.author_claims_restated_as_90pct_accuracy,
        quoted(&p.paper_arxiv_id),
        quoted(&p.paper_url),
        quoted(&p.package_repo),
        quoted(&p.package_commit),
        quoted(&p.package_tag),
        quoted(&p.license_file_spdx),
        quoted(&p.readme_pyproject_license),
        p.license_conflict_recorded,
        quoted(&p.init_py_version),
        p.version_mismatch_recorded,
        quoted(&p.package_default_embedder),
        quoted(&p.paper_embedder),
        quoted(&p.blog_url),
        quoted(&p.commentary_post_url),
        quoted(&p.quoted_post_url),
        quoted(ut.embedding_mode_status.name()),
        quoted(ut.text_mode_status.name()),
        quoted(&ut.note),
        spec.embedding_dim,
        ref_sets.join(",\n"),
        resps.join(",\n"),
        fmt_pairs(&spec.paraphrase_invariance_pairs),
        fmt_pairs(&spec.prompt_sensitivity_pairs),
        quoted(spec.secondary_local_embedder.status.name()),
        quoted(&spec.secondary_local_embedder.embedder_id),
        sec_entries.join(","),
        b.eval_budget_units,
        fmt_opt_u64(b.embedding_cost_units),
        fmt_opt_u64(b.evaluation_cost_units),
    )
}

fn fmt_opt_bool(v: Option<bool>) -> &'static str {
    match v {
        Some(true) => "true",
        Some(false) => "false",
        None => "null",
    }
}

pub fn ssr_qualification_results_json(report: &SsrQualificationReport) -> String {
    let resps: Vec<String> = report
        .responses
        .iter()
        .map(|r| {
            let per_set: Vec<String> = r
                .per_set_pmf_bps
                .iter()
                .map(|p| fmt_u64_slice(p))
                .collect();
            format!(
                "{{\"response_id\":{},\"polarity\":{},\"per_set_pmf_bps\":[{}],\"averaged_pmf_bps\":{},\"pmf_sum_bps\":{},\"expected_rating_milli\":{},\"in_calibration_band\":{}}}",
                quoted(&r.response_id),
                quoted(r.polarity.name()),
                per_set.join(","),
                fmt_u64_slice(&r.averaged_pmf_bps),
                r.pmf_sum_bps,
                r.expected_rating_milli,
                r.in_calibration_band,
            )
        })
        .collect();
    let fmt_ctrl = |items: &[SsrPairControlResult]| -> String {
        let v: Vec<String> = items
            .iter()
            .map(|c| {
                format!(
                    "{{\"pair_id\":{},\"base_response_id\":{},\"variant_response_id\":{},\"total_variation_bps\":{},\"max_tv_drift_bps\":{},\"passed\":{}}}",
                    quoted(&c.pair_id),
                    quoted(&c.base_response_id),
                    quoted(&c.variant_response_id),
                    c.total_variation_bps,
                    c.max_tv_drift_bps,
                    c.passed,
                )
            })
            .collect();
        v.join(",\n")
    };
    let sec = &report.secondary_embedder;

    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"execution_mode\":{},\"execution_enabled\":{},\"ssr_is_non_gating_only\":{},\"separate_from_independent_task_checkers\":{},\"commercial_api_called\":{},\"paper_arxiv_id\":{},\"package_pin\":{},\"license_conflict_recorded\":{},\"version_mismatch_recorded\":{},\"embedding_mode_test_status\":{},\"text_mode_test_status\":{},\"reference_set_count\":{},\"all_pmfs_valid_10000_bps\":{},\"monotonicity_pos_gt_neutral_gt_neg\":{},\"all_calibration_bands_passed\":{},\"all_paraphrase_invariance_passed\":{},\"all_prompt_sensitivity_passed\":{},\"negation_polarity_flip_passed\":{},\"degenerate_uniform_passed\":{},\"known_cost_floor_units\":{},\"costs_complete\":{},\"definite_budget_exceeded\":{},\"secondary_embedder\":{{\"status\":{},\"embedder_id\":{},\"evaluated_responses\":{},\"paired_common_responses\":{},\"exact_same_eval_set\":{},\"mean_tv_vs_primary_bps\":{},\"positive_above_negative_preserved\":{},\"delta_pos_neg_gap_milli\":{}}},\"verdict\":{},\"package_version\":{},\"source_revision\":null,\"source_revision_status\":\"not_recorded\",\"responses\":[{}],\"paraphrase_controls\":[{}],\"prompt_sensitivity_controls\":[{}]}}\n",
        quoted(SSR_QUALIFICATION_REPORT_SCHEMA),
        quoted(&report.experiment_id),
        quoted(&report.execution_mode),
        report.execution_enabled,
        report.ssr_is_non_gating_only,
        report.separate_from_independent_task_checkers,
        report.commercial_api_called,
        quoted(&report.paper_arxiv_id),
        quoted(&report.package_pin),
        report.license_conflict_recorded,
        report.version_mismatch_recorded,
        quoted(report.embedding_mode_test_status.name()),
        quoted(report.text_mode_test_status.name()),
        report.reference_set_count,
        report.all_pmfs_valid_10000_bps,
        report.monotonicity_pos_gt_neutral_gt_neg,
        report.all_calibration_bands_passed,
        report.all_paraphrase_invariance_passed,
        report.all_prompt_sensitivity_passed,
        report.negation_polarity_flip_passed,
        report.degenerate_uniform_passed,
        report.known_cost_floor_units,
        report.costs_complete,
        report.definite_budget_exceeded,
        quoted(sec.status.name()),
        quoted(&sec.embedder_id),
        sec.evaluated_responses,
        sec.paired_common_responses,
        sec.exact_same_eval_set,
        fmt_opt_u64(sec.mean_tv_vs_primary_bps),
        fmt_opt_bool(sec.positive_above_negative_preserved),
        fmt_opt_i64(sec.delta_pos_neg_gap_milli),
        quoted(&report.verdict),
        quoted(env!("CARGO_PKG_VERSION")),
        resps.join(",\n"),
        fmt_ctrl(&report.paraphrase_controls),
        fmt_ctrl(&report.prompt_sensitivity_controls),
    )
}

pub fn ssr_qualification_summary_markdown(report: &SsrQualificationReport) -> String {
    let mut text = format!(
        "# Data Lab Semantic Similarity Rating (SSR) qualification report (`#14`)\n\n\
         Experiment `{}` | Execution mode `{}` | Execution enabled: `{}` | Commercial API called: `{}`\n\n\
         - Paper pin: `{}` | Package pin: `{}`\n\
         - Upstream anomalies recorded: license conflict (`Apache-2.0` vs `MIT`): `{}` | `__init__.py` version mismatch (`1.0.0` vs `v1.1.0`): `{}`\n\
         - Upstream test accounting: embedding mode `{}` | text mode `{}`\n\
         - Non-gating only: `{}` | Separate from independent task checkers: `{}`\n\
         - Reference sets averaged: `{}` | Secondary local embedder: `{}` (`{}`)\n\
         - Cost floor: `{}` units (complete: `{}`, budget exceeded: `{}`)\n\
         - Verdict: `{}`\n\n\
         ## Qualification checks\n\n\
         | Valid 5-pt PMFs (10000 bps) | Monotonicity (pos > neu > neg) | Calibration bands | Paraphrase invariance | Prompt sensitivity | Negation flip | Degenerate uniform |\n\
         | --- | --- | --- | --- | --- | --- | --- |\n\
         | {} | {} | {} | {} | {} | {} | {} |\n\n\
         ## Averaged five-point probability distributions (bps)\n\n\
         | Response | Polarity | Averaged PMF [1..5] (bps) | Sum | Expected (milli) | Calibrated |\n\
         | --- | --- | --- | --- | --- | --- |\n",
        report.experiment_id,
        report.execution_mode,
        report.execution_enabled,
        report.commercial_api_called,
        report.paper_arxiv_id,
        report.package_pin,
        report.license_conflict_recorded,
        report.version_mismatch_recorded,
        report.embedding_mode_test_status.name(),
        report.text_mode_test_status.name(),
        report.ssr_is_non_gating_only,
        report.separate_from_independent_task_checkers,
        report.reference_set_count,
        report.secondary_embedder.status.name(),
        report.secondary_embedder.embedder_id,
        report.known_cost_floor_units,
        report.costs_complete,
        report.definite_budget_exceeded,
        report.verdict,
        report.all_pmfs_valid_10000_bps,
        report.monotonicity_pos_gt_neutral_gt_neg,
        report.all_calibration_bands_passed,
        report.all_paraphrase_invariance_passed,
        report.all_prompt_sensitivity_passed,
        report.negation_polarity_flip_passed,
        report.degenerate_uniform_passed,
    );
    for r in &report.responses {
        let _ = writeln!(
            text,
            "| {} | {} | {} | {} | {} | {} |",
            r.response_id,
            r.polarity.name(),
            fmt_u64_slice(&r.averaged_pmf_bps),
            r.pmf_sum_bps,
            r.expected_rating_milli,
            r.in_calibration_band,
        );
    }

    text.push_str(
        "\nSSR is strictly non-gating and kept separate from independent task checkers and `#13` folder filing. Authors' 90% correlation-attainment, KS similarity, and 57-survey human panel claims are unverified non-gating related work and are never restated as '90% accuracy'. No commercial embedding API or live consumer-survey LLM was called, unknown costs are never coerced to zero, definite budget overflow takes precedence over incomplete cost, and the empty `COMPLETE` marker denotes artifact publication only.\n",
    );
    text
}
