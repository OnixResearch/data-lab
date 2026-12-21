//! Pure, bounded static pre-GPU SFT hygiene linter for verified Noble Rust-subset corpora.
//!
//! Catches training-corpus poisoning defects in `<10ms` BEFORE spending GPU minutes on LoRA
//! consolidation:
//! 1. `E_SFT_EMPTY_COMPLETION` — empty or whitespace-only completion.
//! 2. `E_SFT_MISSING_FN` — missing `pub fn ` / `fn ` declaration.
//! 3. `E_SFT_FORBIDDEN_LOOP` — `while ` or bare `loop {` (unconditionally rejected by `noble-rust-to-nssa`).
//! 4. `E_SFT_DEAD_SHADOWED_FOR_INIT` — `let mut <v> ...;` immediately followed by `for <v> in <rhs>`
//!    where `<v>` is not referenced in `<rhs>` (primes models toward `while` loops).
//! 5. `E_SFT_HALLUCINATED_METHOD` — non-existent Rust std methods (`.wrapping_and(`, `.wrapping_or(`, `.wrapping_xor(`).
//! 6. `E_SFT_DEGENERATE_CONSTANT_RETURN` — trivial constant-only function body with no ops.
//! 7. `E_SFT_ZERO_REPAIR_DIFF` — optional `rejected` / `turn0_rejected` field identical to verified target.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::json::quoted;

pub const MAX_LINT_RECORDS: usize = 65_536;
const MAX_SFT_JSON_STRING_BYTES: usize = 131_072;
const MAX_SFT_JSON_DEPTH: usize = 32;
const MAX_SFT_JSON_NODES: usize = 512_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SftLintViolationCode {
    EmptyCompletion,
    MissingFunctionDecl,
    ForbiddenUnboundedLoop,
    DeadShadowedForInit,
    HallucinatedWrappingBitop,
    DegenerateConstantBody,
    ZeroRepairDiff,
}

impl SftLintViolationCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EmptyCompletion => "E_SFT_EMPTY_COMPLETION",
            Self::MissingFunctionDecl => "E_SFT_MISSING_FN",
            Self::ForbiddenUnboundedLoop => "E_SFT_FORBIDDEN_LOOP",
            Self::DeadShadowedForInit => "E_SFT_DEAD_SHADOWED_FOR_INIT",
            Self::HallucinatedWrappingBitop => "E_SFT_HALLUCINATED_METHOD",
            Self::DegenerateConstantBody => "E_SFT_DEGENERATE_CONSTANT_RETURN",
            Self::ZeroRepairDiff => "E_SFT_ZERO_REPAIR_DIFF",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SftHygieneVerdict {
    Pass,
    FailClosed,
}

impl SftHygieneVerdict {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::FailClosed => "FAIL_CLOSED",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SftRecordInput {
    pub record_id: String,
    pub completion: String,
    pub rejected: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SftLintFinding {
    pub record_id: String,
    pub code: SftLintViolationCode,
    pub line: usize,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NobleSftHygieneReport {
    pub corpus_id: String,
    pub total_records: usize,
    pub clean_records: usize,
    pub failed_records: usize,
    pub repair_pair_count: usize,
    pub verdict: SftHygieneVerdict,
    pub counts_by_code: BTreeMap<String, usize>,
    pub findings: Vec<SftLintFinding>,
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn contains_word(haystack: &str, word: &str) -> bool {
    if word.is_empty() {
        return false;
    }
    let h = haystack.as_bytes();
    let w = word.as_bytes();
    if w.len() > h.len() {
        return false;
    }
    let mut i = 0usize;
    while i + w.len() <= h.len() {
        if &h[i..i + w.len()] == w {
            let left_ok = i == 0 || !is_ident_char(h[i - 1]);
            let right_ok = i + w.len() == h.len() || !is_ident_char(h[i + w.len()]);
            if left_ok && right_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn strip_code_fences(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(start) = trimmed.find("```") {
        let after = &trimmed[start + 3..];
        let body_start = after.find('\n').map_or(0, |pos| pos + 1);
        let rest = &after[body_start..];
        if let Some(end) = rest.find("```") {
            return rest[..end].trim().to_string();
        }
        return rest.trim().to_string();
    }
    trimmed.to_string()
}

fn strip_line_comment(line: &str) -> &str {
    match line.find("//") {
        Some(pos) => &line[..pos],
        None => line,
    }
}

fn parse_let_mut_var(code: &str) -> Option<&str> {
    let rest = code.trim().strip_prefix("let mut ")?.trim_start();
    let end = rest
        .bytes()
        .position(|b| !is_ident_char(b))
        .unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    let ident = &rest[..end];
    if code.trim().ends_with(';') {
        Some(ident)
    } else {
        None
    }
}

fn parse_for_loop_var_and_rhs(code: &str) -> Option<(&str, &str)> {
    let rest = code.trim().strip_prefix("for ")?.trim_start();
    let end = rest
        .bytes()
        .position(|b| !is_ident_char(b))
        .unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    let var = &rest[..end];
    let after = rest[end..].trim_start();
    let rhs = after.strip_prefix("in ")?.trim();
    Some((var, rhs))
}

fn is_degenerate_constant_body(code: &str) -> bool {
    let Some(open) = code.find('{') else {
        return false;
    };
    let Some(close) = code.rfind('}') else {
        return false;
    };
    if close <= open {
        return false;
    }
    let body_lines: Vec<&str> = code[open + 1..close]
        .lines()
        .map(|l| strip_line_comment(l).trim())
        .filter(|l| !l.is_empty())
        .collect();
    if body_lines.len() != 1 {
        return false;
    }
    let stmt = body_lines[0]
        .strip_prefix("return ")
        .unwrap_or(body_lines[0])
        .trim_end_matches(';')
        .trim();
    if stmt.is_empty() {
        return false;
    }
    let lit = stmt
        .strip_prefix('-')
        .unwrap_or(stmt)
        .trim_end_matches("i64")
        .trim_end_matches("u64")
        .trim_end_matches("i32")
        .trim_end_matches("u32");
    !lit.is_empty() && lit.bytes().all(|b| b.is_ascii_digit() || b == b'_')
}

/// Lint a single verified Noble Rust completion (pure, deterministic).
#[must_use]
pub fn lint_noble_sft_record(record: &SftRecordInput) -> Vec<SftLintFinding> {
    let mut findings = Vec::new();
    let code = strip_code_fences(&record.completion);
    if code.is_empty() {
        findings.push(SftLintFinding {
            record_id: record.record_id.clone(),
            code: SftLintViolationCode::EmptyCompletion,
            line: 0,
            detail: "completion is empty after fence extraction".to_string(),
        });
        return findings;
    }

    if !code.contains("pub fn ") && !code.contains("fn ") {
        findings.push(SftLintFinding {
            record_id: record.record_id.clone(),
            code: SftLintViolationCode::MissingFunctionDecl,
            line: 0,
            detail: "missing `pub fn` or `fn` declaration".to_string(),
        });
    }

    let lines: Vec<&str> = code.lines().collect();
    for (idx, raw_line) in lines.iter().enumerate() {
        let cleaned = strip_line_comment(raw_line).trim();
        if cleaned.is_empty() {
            continue;
        }
        let line_no = idx + 1;
        if contains_word(cleaned, "while")
            || (contains_word(cleaned, "loop") && cleaned.contains('{'))
        {
            findings.push(SftLintFinding {
                record_id: record.record_id.clone(),
                code: SftLintViolationCode::ForbiddenUnboundedLoop,
                line: line_no,
                detail: format!("forbidden unbounded loop construct: `{cleaned}`"),
            });
        }
        for bad_method in [".wrapping_and(", ".wrapping_or(", ".wrapping_xor("] {
            if cleaned.contains(bad_method) {
                findings.push(SftLintFinding {
                    record_id: record.record_id.clone(),
                    code: SftLintViolationCode::HallucinatedWrappingBitop,
                    line: line_no,
                    detail: format!("hallucinated non-existent Rust method `{bad_method}`"),
                });
            }
        }
        if let Some(var) = parse_let_mut_var(cleaned) {
            let mut next_idx = idx + 1;
            while next_idx < lines.len() {
                let next_clean = strip_line_comment(lines[next_idx]).trim();
                if next_clean.is_empty() {
                    next_idx += 1;
                    continue;
                }
                if let Some((for_var, for_rhs)) = parse_for_loop_var_and_rhs(next_clean) {
                    if for_var == var && !contains_word(for_rhs, var) {
                        // Scan past the `for` block's matching closing brace; only flag if `var`
                        // is NOT referenced anywhere after the `for` block (exact parity with
                        // `strip_dead_shadowed_for_inits` in rsi-lab).
                        let mut depth: i32 = 0;
                        let mut saw_open = false;
                        let mut after_for = next_idx + 1;
                        let mut scan = next_idx;
                        while scan < lines.len() {
                            let sc = strip_line_comment(lines[scan]);
                            for ch in sc.bytes() {
                                if ch == b'{' {
                                    depth += 1;
                                    saw_open = true;
                                } else if ch == b'}' {
                                    depth -= 1;
                                }
                            }
                            if saw_open && depth <= 0 {
                                after_for = scan + 1;
                                break;
                            }
                            scan += 1;
                        }
                        let used_after = lines[after_for..]
                            .iter()
                            .any(|tail| contains_word(strip_line_comment(tail), var));
                        if !used_after {
                            findings.push(SftLintFinding {
                                record_id: record.record_id.clone(),
                                code: SftLintViolationCode::DeadShadowedForInit,
                                line: line_no,
                                detail: format!(
                                    "dead `let mut {var}` immediately shadowed by `for {var} in ...` on line {}",
                                    next_idx + 1
                                ),
                            });
                        }
                    }
                }
                break;
            }
        }
    }

    if is_degenerate_constant_body(&code) {
        findings.push(SftLintFinding {
            record_id: record.record_id.clone(),
            code: SftLintViolationCode::DegenerateConstantBody,
            line: 0,
            detail: "function body returns a bare constant literal with no computation".to_string(),
        });
    }

    if let Some(rejected) = &record.rejected {
        let rej_code = strip_code_fences(rejected);
        if !rej_code.is_empty() && rej_code == code {
            findings.push(SftLintFinding {
                record_id: record.record_id.clone(),
                code: SftLintViolationCode::ZeroRepairDiff,
                line: 0,
                detail: "verified completion is identical to rejected Turn-0 draft".to_string(),
            });
        }
    }

    findings
}

/// Lint a slice of SFT records into an aggregate hygiene report.
pub fn lint_noble_sft_corpus(
    corpus_id: &str,
    records: &[SftRecordInput],
) -> Result<NobleSftHygieneReport, String> {
    if records.len() > MAX_LINT_RECORDS {
        return Err(format!(
            "record count {} exceeds MAX_LINT_RECORDS ({MAX_LINT_RECORDS})",
            records.len()
        ));
    }
    let mut findings = Vec::new();
    let mut counts_by_code: BTreeMap<String, usize> = BTreeMap::new();
    let mut failed_records = 0usize;
    let mut repair_pair_count = 0usize;

    for record in records {
        if record.rejected.as_deref().is_some_and(|s| !s.trim().is_empty()) {
            repair_pair_count += 1;
        }
        let rec_findings = lint_noble_sft_record(record);
        if !rec_findings.is_empty() {
            failed_records += 1;
            for f in rec_findings {
                *counts_by_code
                    .entry(f.code.as_str().to_string())
                    .or_insert(0) += 1;
                findings.push(f);
            }
        }
    }

    let clean_records = records.len().saturating_sub(failed_records);
    let verdict = if findings.is_empty() {
        SftHygieneVerdict::Pass
    } else {
        SftHygieneVerdict::FailClosed
    };

    Ok(NobleSftHygieneReport {
        corpus_id: corpus_id.to_string(),
        total_records: records.len(),
        clean_records,
        failed_records,
        repair_pair_count,
        verdict,
        counts_by_code,
        findings,
    })
}

#[derive(Clone, Debug)]
enum RelaxedJson {
    Null,
    Bool,
    Number,
    Str(String),
    Arr(Vec<RelaxedJson>),
    Obj(BTreeMap<String, RelaxedJson>),
}

impl RelaxedJson {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_arr(&self) -> Option<&[RelaxedJson]> {
        match self {
            Self::Arr(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    fn as_obj(&self) -> Option<&BTreeMap<String, RelaxedJson>> {
        match self {
            Self::Obj(map) => Some(map),
            _ => None,
        }
    }
}

struct RelaxedParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    nodes: usize,
}

impl<'a> RelaxedParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
            nodes: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn bump_node(&mut self) -> Result<(), String> {
        self.nodes += 1;
        if self.nodes > MAX_SFT_JSON_NODES {
            return Err(format!("JSON exceeds MAX_SFT_JSON_NODES ({MAX_SFT_JSON_NODES})"));
        }
        Ok(())
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at byte {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while let Some(b) = self.peek() {
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                let esc = self.peek().ok_or_else(|| "unterminated escape in JSON string".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex = self
                            .bytes
                            .get(self.pos..self.pos + 4)
                            .ok_or_else(|| "truncated \\uXXXX escape".to_string())?;
                        let hex_str = std::str::from_utf8(hex).map_err(|e| e.to_string())?;
                        let cp = u32::from_str_radix(hex_str, 16)
                            .map_err(|_| format!("invalid \\u{hex_str} escape"))?;
                        self.pos += 4;
                        if let Some(ch) = char::from_u32(cp) {
                            out.push(ch);
                        } else {
                            out.push('\u{FFFD}');
                        }
                    }
                    other => return Err(format!("invalid JSON escape \\{}", other as char)),
                }
            } else if b < 0x80 {
                out.push(b as char);
            } else {
                let start = self.pos - 1;
                let rest = std::str::from_utf8(&self.bytes[start..])
                    .map_err(|e| format!("invalid UTF-8 in JSON string: {e}"))?;
                let ch = rest.chars().next().ok_or_else(|| "truncated UTF-8 char".to_string())?;
                self.pos = start + ch.len_utf8();
                out.push(ch);
            }
            if out.len() > MAX_SFT_JSON_STRING_BYTES {
                return Err(format!(
                    "JSON string exceeds MAX_SFT_JSON_STRING_BYTES ({MAX_SFT_JSON_STRING_BYTES})"
                ));
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_number(&mut self) -> Result<RelaxedJson, String> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if matches!(b, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(format!("expected number at byte {start}"));
        }
        Ok(RelaxedJson::Number)
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("unexpected token at byte {}", self.pos))
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<RelaxedJson, String> {
        if depth > MAX_SFT_JSON_DEPTH {
            return Err(format!("JSON nesting exceeds MAX_SFT_JSON_DEPTH ({MAX_SFT_JSON_DEPTH})"));
        }
        self.bump_node()?;
        self.skip_ws();
        let b = self.peek().ok_or_else(|| "unexpected end of JSON".to_string())?;
        match b {
            b'"' => self.parse_string().map(RelaxedJson::Str),
            b'{' => {
                self.pos += 1;
                self.skip_ws();
                let mut map = BTreeMap::new();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(RelaxedJson::Obj(map));
                }
                loop {
                    self.skip_ws();
                    let key = self.parse_string()?;
                    self.skip_ws();
                    if self.peek() != Some(b':') {
                        return Err(format!("expected ':' at byte {}", self.pos));
                    }
                    self.pos += 1;
                    let val = self.parse_value(depth + 1)?;
                    map.insert(key, val);
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(RelaxedJson::Obj(map));
                        }
                        _ => return Err(format!("expected ',' or '}}' at byte {}", self.pos)),
                    }
                }
            }
            b'[' => {
                self.pos += 1;
                self.skip_ws();
                let mut arr = Vec::new();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(RelaxedJson::Arr(arr));
                }
                loop {
                    let val = self.parse_value(depth + 1)?;
                    arr.push(val);
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(RelaxedJson::Arr(arr));
                        }
                        _ => return Err(format!("expected ',' or ']' at byte {}", self.pos)),
                    }
                }
            }
            b't' => {
                self.expect_lit(b"true")?;
                Ok(RelaxedJson::Bool)
            }
            b'f' => {
                self.expect_lit(b"false")?;
                Ok(RelaxedJson::Bool)
            }
            b'n' => {
                self.expect_lit(b"null")?;
                Ok(RelaxedJson::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(format!("unexpected byte {:?} at offset {}", b as char, self.pos)),
        }
    }
}

fn parse_relaxed_json(input: &str) -> Result<RelaxedJson, String> {
    let mut parser = RelaxedParser::new(input);
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!("trailing JSON bytes at offset {}", parser.pos));
    }
    Ok(val)
}

fn extract_completion_from_obj(obj: &BTreeMap<String, RelaxedJson>) -> Option<String> {
    for key in ["completion", "response", "assistant", "code", "target"] {
        if let Some(s) = obj.get(key).and_then(RelaxedJson::as_str) {
            return Some(s.to_string());
        }
    }
    if let Some(msgs) = obj.get("messages").and_then(RelaxedJson::as_arr) {
        for msg in msgs.iter().rev() {
            if let Some(mobj) = msg.as_obj() {
                if mobj.get("role").and_then(RelaxedJson::as_str) == Some("assistant") {
                    if let Some(content) = mobj.get("content").and_then(RelaxedJson::as_str) {
                        return Some(content.to_string());
                    }
                }
            }
        }
    }
    None
}

fn extract_record_from_value(val: &RelaxedJson, index: usize) -> Result<SftRecordInput, String> {
    let obj = val
        .as_obj()
        .ok_or_else(|| format!("record #{index} must be a JSON object"))?;
    let record_id = obj
        .get("task_id")
        .or_else(|| obj.get("id"))
        .or_else(|| obj.get("record_id"))
        .and_then(RelaxedJson::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| format!("row_{index:04}"));
    let completion = extract_completion_from_obj(obj).unwrap_or_default();
    let rejected = obj
        .get("rejected")
        .or_else(|| obj.get("turn0_rejected"))
        .and_then(RelaxedJson::as_str)
        .map(str::to_string);
    Ok(SftRecordInput {
        record_id,
        completion,
        rejected,
    })
}

/// Parse a JSONL or JSON-array SFT corpus into bounded [`SftRecordInput`] records.
pub fn parse_sft_corpus_jsonl_or_json(raw: &str) -> Result<Vec<SftRecordInput>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if trimmed.starts_with('[') {
        let val = parse_relaxed_json(trimmed)?;
        let arr = val
            .as_arr()
            .ok_or_else(|| "expected JSON array of SFT records".to_string())?;
        if arr.len() > MAX_LINT_RECORDS {
            return Err(format!(
                "record count {} exceeds MAX_LINT_RECORDS ({MAX_LINT_RECORDS})",
                arr.len()
            ));
        }
        let mut out = Vec::with_capacity(arr.len());
        for (idx, item) in arr.iter().enumerate() {
            out.push(extract_record_from_value(item, idx)?);
        }
        return Ok(out);
    }

    let mut out = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if out.len() >= MAX_LINT_RECORDS {
            return Err(format!(
                "JSONL corpus exceeds MAX_LINT_RECORDS ({MAX_LINT_RECORDS})"
            ));
        }
        let val = parse_relaxed_json(l).map_err(|e| format!("line {}: {e}", idx + 1))?;
        out.push(extract_record_from_value(&val, idx)?);
    }
    Ok(out)
}

#[must_use]
pub fn sft_hygiene_results_json(report: &NobleSftHygieneReport) -> String {
    let counts_entries: Vec<String> = report
        .counts_by_code
        .iter()
        .map(|(k, v)| format!("{}: {}", quoted(k), v))
        .collect();
    let finding_entries: Vec<String> = report
        .findings
        .iter()
        .map(|f| {
            format!(
                "{{\"record_id\": {}, \"code\": {}, \"line\": {}, \"detail\": {}}}",
                quoted(&f.record_id),
                quoted(f.code.as_str()),
                f.line,
                quoted(&f.detail)
            )
        })
        .collect();
    format!(
        "{{\n  \"schema\": \"data-lab.lint-noble-sft.v1\",\n  \"corpus_id\": {},\n  \"verdict\": {},\n  \"total_records\": {},\n  \"clean_records\": {},\n  \"failed_records\": {},\n  \"repair_pair_count\": {},\n  \"counts_by_code\": {{{}}},\n  \"findings\": [{}]\n}}\n",
        quoted(&report.corpus_id),
        quoted(report.verdict.as_str()),
        report.total_records,
        report.clean_records,
        report.failed_records,
        report.repair_pair_count,
        counts_entries.join(", "),
        finding_entries.join(", ")
    )
}

#[must_use]
pub fn sft_hygiene_summary_markdown(report: &NobleSftHygieneReport) -> String {
    let mut md = format!(
        "# Noble SFT Hygiene Lint: `{}`\n\n- Verdict: **{}**\n- Total records: {}\n- Clean records: {}\n- Failed records: {}\n- Repair pairs: {}\n",
        report.corpus_id,
        report.verdict.as_str(),
        report.total_records,
        report.clean_records,
        report.failed_records,
        report.repair_pair_count
    );
    if !report.counts_by_code.is_empty() {
        md.push_str("\n## Violations by Code\n");
        for (code, count) in &report.counts_by_code {
            md.push_str(&format!("- `{code}`: {count}\n"));
        }
    }
    md
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_noble_kernel_passes_hygiene_lint() {
        let rec = SftRecordInput {
            record_id: "ok-1".to_string(),
            completion: "```rust\n/// @post ret >= 0\npub fn sum_n(n: u64) -> i64 {\n    let mut acc: u64 = 0u64;\n    for i in 0u64..n {\n        acc = acc.wrapping_add(i);\n    }\n    return acc as i64;\n}\n```".to_string(),
            rejected: Some("pub fn sum_n(n: u64) -> i64 { return 0i64; }".to_string()),
        };
        let report = lint_noble_sft_corpus("clean-test", &[rec]).expect("lint");
        assert_eq!(report.verdict, SftHygieneVerdict::Pass);
        assert_eq!(report.clean_records, 1);
        assert_eq!(report.repair_pair_count, 1);
    }

    #[test]
    fn catches_dead_shadowed_for_init_while_preserving_self_referencing_bound() {
        let poisoned = SftRecordInput {
            record_id: "dead-init".to_string(),
            completion: "pub fn f(n: u64) -> i64 {\n    let mut j: u64 = 0u64;\n    for j in 0u64..n {\n        let _x = j;\n    }\n    return n as i64;\n}".to_string(),
            rejected: None,
        };
        let safe_self_ref = SftRecordInput {
            record_id: "self-ref".to_string(),
            completion: "pub fn g(n: u64) -> i64 {\n    let mut j: u64 = n;\n    for j in 0u64..j {\n        let _x = j;\n    }\n    return n as i64;\n}".to_string(),
            rejected: None,
        };
        let safe_post_loop = SftRecordInput {
            record_id: "post-loop".to_string(),
            completion: "pub fn h(n: u64) -> i64 {\n    let mut j: u64 = 7u64;\n    for j in 0u64..n {\n        let _x = j;\n    }\n    return j as i64;\n}".to_string(),
            rejected: None,
        };
        let r1 = lint_noble_sft_record(&poisoned);
        assert_eq!(r1.len(), 1);
        assert_eq!(r1[0].code, SftLintViolationCode::DeadShadowedForInit);
        assert!(lint_noble_sft_record(&safe_self_ref).is_empty());
        assert!(lint_noble_sft_record(&safe_post_loop).is_empty());
    }

    #[test]
    fn catches_while_hallucinated_wrapping_bitop_constant_body_and_zero_diff() {
        let recs = vec![
            SftRecordInput {
                record_id: "while-loop".to_string(),
                completion: "pub fn w(a: u64) -> i64 {\n    while a > 0u64 {}\n    return a as i64;\n}".to_string(),
                rejected: None,
            },
            SftRecordInput {
                record_id: "bad-method".to_string(),
                completion: "pub fn m(a: u64, b: u64) -> i64 {\n    return a.wrapping_and(b) as i64;\n}".to_string(),
                rejected: None,
            },
            SftRecordInput {
                record_id: "const-ret".to_string(),
                completion: "pub fn c(a: u64) -> i64 {\n    return 0i64;\n}".to_string(),
                rejected: Some("pub fn c(a: u64) -> i64 {\n    return 0i64;\n}".to_string()),
            },
        ];
        let report = lint_noble_sft_corpus("poison-suite", &recs).expect("lint");
        assert_eq!(report.verdict, SftHygieneVerdict::FailClosed);
        assert_eq!(report.failed_records, 3);
        assert_eq!(report.counts_by_code.get("E_SFT_FORBIDDEN_LOOP"), Some(&1));
        assert_eq!(report.counts_by_code.get("E_SFT_HALLUCINATED_METHOD"), Some(&1));
        assert_eq!(report.counts_by_code.get("E_SFT_DEGENERATE_CONSTANT_RETURN"), Some(&1));
        assert_eq!(report.counts_by_code.get("E_SFT_ZERO_REPAIR_DIFF"), Some(&1));
    }

    #[test]
    fn parses_chat_messages_jsonl_with_float_scores() {
        let jsonl = "{\"task_id\":\"t1\",\"score\":1.5,\"messages\":[{\"role\":\"user\",\"content\":\"write fn\"},{\"role\":\"assistant\",\"content\":\"pub fn f(x: u64) -> i64 { return x as i64; }\"}]}\n";
        let records = parse_sft_corpus_jsonl_or_json(jsonl).expect("parse jsonl");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].record_id, "t1");
        let report = lint_noble_sft_corpus("chat-jsonl", &records).expect("lint");
        assert_eq!(report.verdict, SftHygieneVerdict::Pass);
    }
}
