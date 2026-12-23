//! Pure, bounded cross-epoch self-play frontier novelty & anti-duplication auditor.
//!
//! Enforces strict open-ended cross-run RSI hygiene across unbounded epochs:
//! 1. `E_FRONTIER_EMPTY_SPEC` — empty or too-short specification text (`< 32` chars).
//! 2. `E_FRONTIER_HELDOUT_EXACT` — exact normalized spec SHA-256 collision with any held-out / lockbox / anchor task.
//! 3. `E_FRONTIER_PRIOR_EXACT` — exact normalized spec SHA-256 collision with any prior-epoch exposed task.
//! 4. `E_FRONTIER_HELDOUT_SIMILAR` — max unigram+bigram TF-IDF cosine similarity to any held-out task exceeds `max_heldout_cosine_bps`.
//! 5. `E_FRONTIER_PRIOR_SIMILAR` — max cosine similarity to any prior-epoch task exceeds `max_prior_cosine_bps`.
//! 6. `E_FRONTIER_WITHIN_DUP` — exact or near-duplicate (`> max_within_cosine_bps`) against an earlier accepted candidate in the same epoch.
//!
//! Zero external dependencies, `#![forbid(unsafe_code)]`, deterministic bounded execution.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use crate::json::quoted;
use crate::sha256::sha256_hex;

pub const MAX_FRONTIER_RECORDS: usize = 65_536;
pub const MAX_SPEC_BYTES: usize = 32_768;
pub const DEFAULT_MAX_PRIOR_COSINE_BPS: u32 = 8_500;
pub const DEFAULT_MAX_HELDOUT_COSINE_BPS: u32 = 8_000;
pub const DEFAULT_MAX_WITHIN_COSINE_BPS: u32 = 8_500;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FrontierRejectCode {
    EmptySpec,
    HeldoutExact,
    PriorExact,
    HeldoutSimilar,
    PriorSimilar,
    WithinDuplicate,
}

impl FrontierRejectCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EmptySpec => "E_FRONTIER_EMPTY_SPEC",
            Self::HeldoutExact => "E_FRONTIER_HELDOUT_EXACT",
            Self::PriorExact => "E_FRONTIER_PRIOR_EXACT",
            Self::HeldoutSimilar => "E_FRONTIER_HELDOUT_SIMILAR",
            Self::PriorSimilar => "E_FRONTIER_PRIOR_SIMILAR",
            Self::WithinDuplicate => "E_FRONTIER_WITHIN_DUP",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrontierAuditVerdict {
    Pass,
    FailClosed,
}

impl FrontierAuditVerdict {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::FailClosed => "FAIL_CLOSED",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrontierNoveltyPolicy {
    pub max_prior_cosine_bps: u32,
    pub max_heldout_cosine_bps: u32,
    pub max_within_cosine_bps: u32,
    pub min_accepted_candidates: usize,
}

impl Default for FrontierNoveltyPolicy {
    fn default() -> Self {
        Self {
            max_prior_cosine_bps: DEFAULT_MAX_PRIOR_COSINE_BPS,
            max_heldout_cosine_bps: DEFAULT_MAX_HELDOUT_COSINE_BPS,
            max_within_cosine_bps: DEFAULT_MAX_WITHIN_COSINE_BPS,
            min_accepted_candidates: 1,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrontierSpecItem {
    pub task_id: String,
    pub family: String,
    pub spec: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrontierCandidateDecision {
    pub task_id: String,
    pub family: String,
    pub normalized_sha256: String,
    pub accepted: bool,
    pub reject_code: Option<FrontierRejectCode>,
    pub max_prior_cosine_bps: u32,
    pub max_heldout_cosine_bps: u32,
    pub max_within_cosine_bps: u32,
    pub nearest_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrontierNoveltyReport {
    pub corpus_id: String,
    pub verdict: FrontierAuditVerdict,
    pub prior_count: usize,
    pub heldout_count: usize,
    pub candidate_count: usize,
    pub accepted_count: usize,
    pub rejected_count: usize,
    pub heldout_collision_count: usize,
    pub accepted_task_ids: Vec<String>,
    pub decisions: Vec<FrontierCandidateDecision>,
    pub reject_counts: BTreeMap<String, usize>,
}

/// Normalize a task spec identically across epochs: lowercase, strip hex/decimal constants,
/// strip function/task boilerplate, collapse whitespace.
#[must_use]
pub fn normalize_frontier_spec(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(MAX_SPEC_BYTES));
    let mut prev_space = true;
    let bytes = raw.as_bytes();
    let limit = bytes.len().min(MAX_SPEC_BYTES);
    let mut i = 0usize;
    while i < limit {
        let ch = bytes[i] as char;
        // Replace 0x... hex literals
        if ch == '0' && i + 2 < limit && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') {
            let mut j = i + 2;
            while j < limit && (bytes[j] as char).is_ascii_hexdigit() {
                j += 1;
            }
            if !prev_space {
                out.push(' ');
            }
            out.push_str("hexconst");
            prev_space = false;
            i = j;
            continue;
        }
        if ch.is_ascii_digit() {
            let mut j = i + 1;
            while j < limit && (bytes[j] as char).is_ascii_digit() {
                j += 1;
            }
            if !prev_space {
                out.push(' ');
            }
            out.push_str("numconst");
            prev_space = false;
            i = j;
            continue;
        }
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch.to_ascii_lowercase());
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
        i += 1;
    }
    out.trim().to_string()
}

fn is_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "the"
            | "and"
            | "for"
            | "that"
            | "this"
            | "with"
            | "from"
            | "into"
            | "given"
            | "return"
            | "each"
            | "all"
            | "any"
            | "are"
            | "not"
            | "you"
            | "your"
            | "can"
            | "will"
            | "must"
            | "only"
            | "pub"
            | "fn"
            | "let"
            | "mut"
            | "u64"
            | "i64"
            | "u8"
            | "rust"
            | "noble"
            | "numconst"
            | "hexconst"
            | "task"
            | "id"
            | "specification"
            | "function"
            | "signature"
    )
}

fn tokenize_unigrams_bigrams(normalized: &str) -> Vec<String> {
    let words: Vec<&str> = normalized
        .split_whitespace()
        .filter(|w| w.len() >= 2 && w.len() <= 32 && !is_stopword(w))
        .collect();
    let mut toks = Vec::with_capacity(words.len() * 2);
    for &w in &words {
        toks.push(w.to_string());
    }
    for pair in words.windows(2) {
        toks.push(format!("{}__{}", pair[0], pair[1]));
    }
    toks
}

fn build_l2_tfidf(
    toks: &[String],
    idf: &BTreeMap<String, f64>,
) -> BTreeMap<String, f64> {
    if toks.is_empty() {
        return BTreeMap::new();
    }
    let mut tf: BTreeMap<&str, usize> = BTreeMap::new();
    for t in toks {
        *tf.entry(t.as_str()).or_insert(0) += 1;
    }
    let denom = toks.len() as f64;
    let mut vec = BTreeMap::new();
    let mut norm_sq = 0.0f64;
    for (tk, cnt) in tf {
        if let Some(&w) = idf.get(tk) {
            let val = (cnt as f64 / denom) * w;
            norm_sq += val * val;
            vec.insert(tk.to_string(), val);
        }
    }
    if norm_sq <= 1e-18 {
        return BTreeMap::new();
    }
    let inv = 1.0 / norm_sq.sqrt();
    for v in vec.values_mut() {
        *v *= inv;
    }
    vec
}

fn sparse_cosine_bps(a: &BTreeMap<String, f64>, b: &BTreeMap<String, f64>) -> u32 {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let mut dot = 0.0f64;
    for (k, &va) in small {
        if let Some(&vb) = large.get(k) {
            dot += va * vb;
        }
    }
    let clamped = dot.clamp(0.0, 1.0);
    (clamped * 10_000.0).round() as u32
}

/// Parse JSONL or JSON array/object (`{"tasks":[...]}` / `{"records":[...]}`) of frontier spec items.
pub fn parse_frontier_spec_items(text: &str, default_family: &str) -> Result<Vec<FrontierSpecItem>, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut items = Vec::new();
    if trimmed.starts_with('[') || trimmed.starts_with('{') && !trimmed.contains('\n') {
        if let Ok(parsed) = parse_json_lines_or_array(trimmed, default_family) {
            return Ok(parsed);
        }
    }
    // Try JSON array or object with `tasks` / `records`
    if trimmed.starts_with('[') || (trimmed.starts_with('{') && (trimmed.contains("\"tasks\"") || trimmed.contains("\"records\""))) {
        if let Ok(parsed) = parse_json_lines_or_array(trimmed, default_family) {
            if !parsed.is_empty() {
                return Ok(parsed);
            }
        }
    }
    // Fall back to JSONL line-by-line
    for (idx, line) in trimmed.lines().enumerate() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if items.len() >= MAX_FRONTIER_RECORDS {
            return Err(format!(
                "frontier spec record count exceeds maximum {MAX_FRONTIER_RECORDS}"
            ));
        }
        let item = parse_single_object_line(l, idx, default_family)?;
        items.push(item);
    }
    Ok(items)
}

fn extract_json_str_field(obj_str: &str, keys: &[&str]) -> Option<String> {
    for key in keys {
        let pat = format!("\"{key}\"");
        let Some(pos) = obj_str.find(&pat) else {
            continue;
        };
        let rest = &obj_str[pos + pat.len()..];
        let Some(colon) = rest.find(':') else {
            continue;
        };
        let after = rest[colon + 1..].trim_start();
        if !after.starts_with('"') {
            continue;
        }
        let mut out = String::new();
        let mut chars = after[1..].chars();
        let mut escaped = false;
        while let Some(c) = chars.next() {
            if escaped {
                match c {
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'u' => {
                        let hex: String = chars.by_ref().take(4).collect();
                        if let Ok(code) = u32::from_str_radix(&hex, 16) {
                            if let Some(uc) = char::from_u32(code) {
                                out.push(uc);
                            }
                        }
                    }
                    other => out.push(other),
                }
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                return Some(out);
            } else {
                out.push(c);
            }
        }
    }
    None
}

fn parse_single_object_line(
    obj_str: &str,
    idx: usize,
    default_family: &str,
) -> Result<FrontierSpecItem, String> {
    let task_id = extract_json_str_field(obj_str, &["task_id", "id", "scenario_id"])
        .unwrap_or_else(|| format!("{default_family}_{idx}"));
    let family = extract_json_str_field(obj_str, &["family", "domain"])
        .unwrap_or_else(|| default_family.to_string());
    let spec = extract_json_str_field(
        obj_str,
        &["spec", "prompt", "normalized_parent", "specification"],
    )
    .unwrap_or_default();
    Ok(FrontierSpecItem {
        task_id,
        family,
        spec,
    })
}

fn parse_json_lines_or_array(
    text: &str,
    default_family: &str,
) -> Result<Vec<FrontierSpecItem>, String> {
    // Split top-level `{ ... }` objects cleanly respecting JSON string escapes
    let mut items = Vec::new();
    let bytes = text.as_bytes();
    let mut depth: i32 = 0;
    let mut in_str = false;
    let mut esc = false;
    let mut obj_start: Option<usize> = None;
    let mut target_depth = 1i32;
    if text.trim_start().starts_with('{') && (text.contains("\"tasks\"") || text.contains("\"records\"")) {
        target_depth = 2;
    }
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => {
                depth += 1;
                if depth == target_depth {
                    obj_start = Some(i);
                }
            }
            b'}' => {
                if depth == target_depth {
                    if let Some(st) = obj_start.take() {
                        if items.len() >= MAX_FRONTIER_RECORDS {
                            return Err(format!(
                                "frontier spec record count exceeds maximum {MAX_FRONTIER_RECORDS}"
                            ));
                        }
                        let slice = &text[st..=i];
                        items.push(parse_single_object_line(slice, items.len(), default_family)?);
                    }
                }
                depth -= 1;
            }
            _ => {}
        }
    }
    Ok(items)
}

#[must_use]
pub fn audit_frontier_novelty(
    corpus_id: &str,
    prior_items: &[FrontierSpecItem],
    heldout_items: &[FrontierSpecItem],
    candidate_items: &[FrontierSpecItem],
    policy: FrontierNoveltyPolicy,
) -> FrontierNoveltyReport {
    let mut all_toks: Vec<Vec<String>> =
        Vec::with_capacity(prior_items.len() + heldout_items.len() + candidate_items.len());
    let mut prior_norms = Vec::with_capacity(prior_items.len());
    let mut heldout_norms = Vec::with_capacity(heldout_items.len());
    let mut cand_norms = Vec::with_capacity(candidate_items.len());

    for it in prior_items {
        let n = normalize_frontier_spec(&it.spec);
        all_toks.push(tokenize_unigrams_bigrams(&n));
        prior_norms.push((it.task_id.clone(), sha256_hex(n.as_bytes())));
    }
    for it in heldout_items {
        let n = normalize_frontier_spec(&it.spec);
        all_toks.push(tokenize_unigrams_bigrams(&n));
        heldout_norms.push((it.task_id.clone(), sha256_hex(n.as_bytes())));
    }
    for it in candidate_items {
        let n = normalize_frontier_spec(&it.spec);
        all_toks.push(tokenize_unigrams_bigrams(&n));
        cand_norms.push((n.len(), sha256_hex(n.as_bytes())));
    }

    let n_docs = all_toks.len().max(1);
    let mut df: BTreeMap<String, usize> = BTreeMap::new();
    for toks in &all_toks {
        let uniq: BTreeSet<&str> = toks.iter().map(String::as_str).collect();
        for tk in uniq {
            *df.entry(tk.to_string()).or_insert(0) += 1;
        }
    }
    let idf: BTreeMap<String, f64> = df
        .into_iter()
        .map(|(tk, cnt)| {
            let w = ((n_docs as f64 + 1.0) / (cnt as f64 + 1.0)).ln() + 1.0;
            (tk, w)
        })
        .collect();

    let prior_vecs: Vec<BTreeMap<String, f64>> = all_toks[..prior_items.len()]
        .iter()
        .map(|t| build_l2_tfidf(t, &idf))
        .collect();
    let heldout_start = prior_items.len();
    let heldout_end = heldout_start + heldout_items.len();
    let heldout_vecs: Vec<BTreeMap<String, f64>> = all_toks[heldout_start..heldout_end]
        .iter()
        .map(|t| build_l2_tfidf(t, &idf))
        .collect();
    let cand_vecs: Vec<BTreeMap<String, f64>> = all_toks[heldout_end..]
        .iter()
        .map(|t| build_l2_tfidf(t, &idf))
        .collect();

    let prior_hash_map: BTreeMap<&str, &str> = prior_norms
        .iter()
        .map(|(id, h)| (h.as_str(), id.as_str()))
        .collect();
    let heldout_hash_map: BTreeMap<&str, &str> = heldout_norms
        .iter()
        .map(|(id, h)| (h.as_str(), id.as_str()))
        .collect();

    let mut accepted_hashes: BTreeMap<String, String> = BTreeMap::new();
    let mut accepted_vecs: Vec<(String, BTreeMap<String, f64>)> = Vec::new();
    let mut accepted_task_ids = Vec::new();
    let mut decisions = Vec::with_capacity(candidate_items.len());
    let mut reject_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut heldout_collision_count = 0usize;

    for (idx, cand) in candidate_items.iter().enumerate() {
        let (norm_len, ref norm_sha) = cand_norms[idx];
        let cvec = &cand_vecs[idx];

        let mut max_prior_bps = 0u32;
        let mut nearest_prior: Option<String> = None;
        for (pidx, pvec) in prior_vecs.iter().enumerate() {
            let bps = sparse_cosine_bps(cvec, pvec);
            if bps > max_prior_bps {
                max_prior_bps = bps;
                nearest_prior = Some(prior_items[pidx].task_id.clone());
            }
        }

        let mut max_heldout_bps = 0u32;
        let mut nearest_heldout: Option<String> = None;
        for (hidx, hvec) in heldout_vecs.iter().enumerate() {
            let bps = sparse_cosine_bps(cvec, hvec);
            if bps > max_heldout_bps {
                max_heldout_bps = bps;
                nearest_heldout = Some(heldout_items[hidx].task_id.clone());
            }
        }

        let mut max_within_bps = 0u32;
        let mut nearest_within: Option<String> = None;
        for (aid, avec) in &accepted_vecs {
            let bps = sparse_cosine_bps(cvec, avec);
            if bps > max_within_bps {
                max_within_bps = bps;
                nearest_within = Some(aid.clone());
            }
        }

        let (reject_code, nearest_id) = if norm_len < 32 {
            (Some(FrontierRejectCode::EmptySpec), None)
        } else if let Some(&hid) = heldout_hash_map.get(norm_sha.as_str()) {
            heldout_collision_count += 1;
            (Some(FrontierRejectCode::HeldoutExact), Some(hid.to_string()))
        } else if max_heldout_bps > policy.max_heldout_cosine_bps {
            heldout_collision_count += 1;
            (Some(FrontierRejectCode::HeldoutSimilar), nearest_heldout)
        } else if let Some(&pid) = prior_hash_map.get(norm_sha.as_str()) {
            (Some(FrontierRejectCode::PriorExact), Some(pid.to_string()))
        } else if max_prior_bps > policy.max_prior_cosine_bps {
            (Some(FrontierRejectCode::PriorSimilar), nearest_prior)
        } else if let Some(aid) = accepted_hashes.get(norm_sha) {
            (Some(FrontierRejectCode::WithinDuplicate), Some(aid.clone()))
        } else if max_within_bps > policy.max_within_cosine_bps {
            (Some(FrontierRejectCode::WithinDuplicate), nearest_within)
        } else {
            (None, None)
        };

        let accepted = reject_code.is_none();
        if accepted {
            accepted_hashes.insert(norm_sha.clone(), cand.task_id.clone());
            accepted_vecs.push((cand.task_id.clone(), cvec.clone()));
            accepted_task_ids.push(cand.task_id.clone());
        } else if let Some(rc) = reject_code {
            *reject_counts.entry(rc.as_str().to_string()).or_insert(0) += 1;
        }

        decisions.push(FrontierCandidateDecision {
            task_id: cand.task_id.clone(),
            family: cand.family.clone(),
            normalized_sha256: norm_sha.clone(),
            accepted,
            reject_code,
            max_prior_cosine_bps: max_prior_bps,
            max_heldout_cosine_bps: max_heldout_bps,
            max_within_cosine_bps: max_within_bps,
            nearest_id,
        });
    }

    let accepted_count = accepted_task_ids.len();
    let rejected_count = candidate_items.len().saturating_sub(accepted_count);
    let verdict = if accepted_count >= policy.min_accepted_candidates {
        FrontierAuditVerdict::Pass
    } else {
        FrontierAuditVerdict::FailClosed
    };

    FrontierNoveltyReport {
        corpus_id: corpus_id.to_string(),
        verdict,
        prior_count: prior_items.len(),
        heldout_count: heldout_items.len(),
        candidate_count: candidate_items.len(),
        accepted_count,
        rejected_count,
        heldout_collision_count,
        accepted_task_ids,
        decisions,
        reject_counts,
    }
}

#[must_use]
pub fn frontier_novelty_results_json(report: &FrontierNoveltyReport) -> String {
    let mut s = String::from("{\n");
    s.push_str(&format!(
        "  \"schema_version\": \"data-lab.frontier-novelty-audit.v1\",\n\
         \"corpus_id\": {},\n\
         \"verdict\": {},\n\
         \"prior_count\": {},\n\
         \"heldout_count\": {},\n\
         \"candidate_count\": {},\n\
         \"accepted_count\": {},\n\
         \"rejected_count\": {},\n\
         \"heldout_collision_count\": {},\n",
        quoted(&report.corpus_id),
        quoted(report.verdict.as_str()),
        report.prior_count,
        report.heldout_count,
        report.candidate_count,
        report.accepted_count,
        report.rejected_count,
        report.heldout_collision_count,
    ));
    s.push_str("  \"accepted_task_ids\": [");
    for (idx, id) in report.accepted_task_ids.iter().enumerate() {
        if idx > 0 {
            s.push_str(", ");
        }
        s.push_str(&quoted(id));
    }
    s.push_str("],\n  \"reject_counts\": {");
    for (idx, (k, v)) in report.reject_counts.iter().enumerate() {
        if idx > 0 {
            s.push_str(", ");
        }
        s.push_str(&format!("{}: {v}", quoted(k)));
    }
    s.push_str("},\n  \"decisions\": [\n");
    for (idx, d) in report.decisions.iter().enumerate() {
        if idx > 0 {
            s.push_str(",\n");
        }
        let rc_json = d
            .reject_code
            .map(|c| quoted(c.as_str()))
            .unwrap_or_else(|| "null".into());
        let near_json = d
            .nearest_id
            .as_deref()
            .map(quoted)
            .unwrap_or_else(|| "null".into());
        s.push_str(&format!(
            "    {{\"task_id\": {}, \"family\": {}, \"normalized_sha256\": {}, \"accepted\": {}, \"reject_code\": {}, \"max_prior_cosine_bps\": {}, \"max_heldout_cosine_bps\": {}, \"max_within_cosine_bps\": {}, \"nearest_id\": {}}}",
            quoted(&d.task_id),
            quoted(&d.family),
            quoted(&d.normalized_sha256),
            d.accepted,
            rc_json,
            d.max_prior_cosine_bps,
            d.max_heldout_cosine_bps,
            d.max_within_cosine_bps,
            near_json,
        ));
    }
    s.push_str("\n  ]\n}\n");
    s
}

#[must_use]
pub fn frontier_novelty_summary_markdown(report: &FrontierNoveltyReport) -> String {
    format!(
        "# Frontier Novelty Audit (`{}`)\n\n\
         - Verdict: **{}**\n\
         - Prior exposed specs: `{}`\n\
         - Held-out/lockbox specs: `{}`\n\
         - Candidates audited: `{}` (accepted `{}`, rejected `{}`, held-out collisions `{}`)\n",
        report.corpus_id,
        report.verdict.as_str(),
        report.prior_count,
        report.heldout_count,
        report.candidate_count,
        report.accepted_count,
        report.rejected_count,
        report.heldout_collision_count,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_exact_prior_near_duplicate_heldout_and_within_batch_dups() {
        let prior = vec![FrontierSpecItem {
            task_id: "ep1_crc".into(),
            family: "ring".into(),
            spec: "Implement a circular ring buffer rolling checksum kernel over sixty four bytes skipping sentinel marker and accumulating weighted residue 0x42".into(),
        }];
        let heldout = vec![FrontierSpecItem {
            task_id: "lockbox_merkle".into(),
            family: "merkle".into(),
            spec: "Implement a three level binary merkle tree leaf fold over eight eight byte leaves using salted pair mixing".into(),
        }];
        let candidates = vec![
            // Exact prior duplicate (only numeric constant differs!)
            FrontierSpecItem {
                task_id: "cand_prior_exact".into(),
                family: "ring".into(),
                spec: "Implement a circular ring buffer rolling checksum kernel over sixty four bytes skipping sentinel marker and accumulating weighted residue 0x99".into(),
            },
            // Near-duplicate of heldout lockbox
            FrontierSpecItem {
                task_id: "cand_heldout_sim".into(),
                family: "merkle".into(),
                spec: "Implement a three level binary merkle tree leaf fold over eight eight byte leaves using salted pair mixing and final mask".into(),
            },
            // Brand new genuinely novel candidate
            FrontierSpecItem {
                task_id: "cand_novel_1".into(),
                family: "bloom".into(),
                spec: "Implement a deterministic fixed capacity bitset bloom filter probe inserting sixteen bit keys via double murmur shift lanes and counting false hits".into(),
            },
            // Within-batch duplicate of cand_novel_1
            FrontierSpecItem {
                task_id: "cand_novel_1_dup".into(),
                family: "bloom".into(),
                spec: "Implement a deterministic fixed capacity bitset bloom filter probe inserting sixteen bit keys via double murmur shift lanes and counting false hits 42".into(),
            },
        ];

        let rep = audit_frontier_novelty(
            "ep3-frontier",
            &prior,
            &heldout,
            &candidates,
            FrontierNoveltyPolicy::default(),
        );
        assert_eq!(rep.verdict, FrontierAuditVerdict::Pass);
        assert_eq!(rep.accepted_task_ids, vec!["cand_novel_1".to_string()]);
        assert_eq!(rep.heldout_collision_count, 1);
        assert_eq!(
            rep.decisions[0].reject_code,
            Some(FrontierRejectCode::PriorExact)
        );
        assert_eq!(
            rep.decisions[1].reject_code,
            Some(FrontierRejectCode::HeldoutSimilar)
        );
        assert!(rep.decisions[2].accepted);
        assert_eq!(
            rep.decisions[3].reject_code,
            Some(FrontierRejectCode::WithinDuplicate)
        );
    }

    #[test]
    fn parses_jsonl_and_json_tasks_wrapper() {
        let wrapped = r#"{"tasks":[{"task_id":"t1","family":"f1","spec":"Implement a vectorized delta encoder over sixteen lanes returning saturating parity"},{"task_id":"t2","family":"f2","prompt":"Implement a sliding histogram median estimator over thirty two byte windows"}]}"#;
        let items = parse_frontier_spec_items(wrapped, "default").expect("parse");
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].task_id, "t1");
        assert_eq!(items[1].task_id, "t2");
    }
}
