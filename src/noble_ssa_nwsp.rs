//! Pure, deterministic `noble-ssa/0` + `NWSP-1` Dataset Curation, Structural
//! Alpha-Normalized Deduplication, and 0%-Overlap Split Custody Auditor.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external crates, zero filesystem,
//! clock, network, or randomness effects. All I/O stays in the CLI shell.
//!
//! Guarantees:
//! - Canonical alpha-normalization of `noble-ssa/0` functions (`%p0/%p1/...`
//!   parameters, `%v0/%v1/...` instructions, function name erased to `_`),
//!   byte-identical on valid SSA to `swarm_comm/noble_ssa_verifier.py` so
//!   renamed duplicates cannot sneak across `DEV` / `EVAL` / `ANCHOR` / `LOCKBOX`.
//! - Fail-closed `NWSP-1` wire-frame byte & schema hygiene validation supporting
//!   both `json_256` (`<= 256 B`) and strict `u1_64` (`<= 64 B`) wire modes,
//!   including secret, host-path, IP, markdown-fence, and `<think>` firewalls.
//! - Multi-channel `0%` cross-split overlap enforcement across `record_id`,
//!   `alpha_ssa_sha256`, `content_sha256`, `declared_fingerprint`, `family`,
//!   `scope`, `plan_id`, and `normalized_prompt`.
//! - Deterministic SHA-256-sealed custody manifest (`curation_manifest.json`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;

use crate::json::{opt_quoted, quoted};
use crate::sha256::sha256_hex;

pub const NOBLE_NWSP_INPUT_SCHEMA: &str = "data-lab.noble-ssa-nwsp-curation-input.v1";
pub const NOBLE_NWSP_REPORT_SCHEMA: &str = "data-lab.noble-ssa-nwsp-curation-report.v1";
pub const NOBLE_NWSP_MANIFEST_SCHEMA: &str = "data-lab.noble-ssa-nwsp-custody-manifest.v1";

pub const MAX_CORPUS_BYTES: usize = 16_777_216;
pub const MAX_JSONL_LINE_BYTES: usize = 262_144;
pub const MAX_CURATION_RECORDS: usize = 16_384;
pub const MAX_RECORD_STRING_BYTES: usize = 65_536;
pub const MAX_RECORD_JSON_DEPTH: usize = 32;
pub const MAX_RECORD_JSON_NODES: usize = 32_768;

pub const NWSP_PROTOCOL_VERSION: i64 = 1;
pub const NWSP_DEFAULT_MAX_WIRE_BYTES: usize = 256;
pub const NWSP_STRICT_U1_MAX_WIRE_BYTES: usize = 64;
pub const NWSP_MAX_DIAG_SUMMARY_BYTES: usize = 128;

pub const E_WIRE_OVERSIZED: &str = "E_WIRE_OVERSIZED";
pub const E_WIRE_MALFORMED: &str = "E_WIRE_MALFORMED";
pub const E_WIRE_BAD_OP: &str = "E_WIRE_BAD_OP";
pub const E_WIRE_MISSING_FIELD: &str = "E_WIRE_MISSING_FIELD";
pub const E_WIRE_SCHEMA_VIOLATION: &str = "E_WIRE_SCHEMA_VIOLATION";

pub const E_SSA_PARSE: &str = "E_SSA_PARSE";
pub const E_SSA_REDEF: &str = "E_SSA_REDEF";
pub const E_SSA_UNDEF_VAR: &str = "E_SSA_UNDEF_VAR";
pub const E_SSA_BAD_OP: &str = "E_SSA_BAD_OP";
pub const E_SSA_MISSING_RET: &str = "E_SSA_MISSING_RET";

// ---------------------------------------------------------------------------
// Split & Data Model
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DatasetSplit {
    Dev,
    Eval,
    Anchor,
    Lockbox,
}

impl DatasetSplit {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Dev => "dev",
            Self::Eval => "eval",
            Self::Anchor => "anchor",
            Self::Lockbox => "lockbox",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        let lower = value.trim().to_ascii_lowercase();
        match lower.as_str() {
            "dev"
            | "train"
            | "dev_bootstrap"
            | "dev_edit_bootstrap"
            | "unified_bootstrap_train"
            | "dev_mined"
            | "dev_self_mined" => Ok(Self::Dev),
            "eval" | "val" | "eval_swarm" | "eval_edit_probes" | "eval_held_out" => Ok(Self::Eval),
            "anchor" | "anchors" | "anchor_oof_36" | "oof_anchor" => Ok(Self::Anchor),
            "lockbox" | "blind_lockbox" | "test_lockbox" => Ok(Self::Lockbox),
            _ => Err(format!(
                "invalid dataset split {value:?}; expected dev, eval, anchor, or lockbox"
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NwspTurnCandidate {
    pub turn_index: usize,
    pub wire_mode: String,
    pub raw_frame: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CurationRecord {
    pub id: String,
    pub split: DatasetSplit,
    pub source_label: String,
    pub category: String,
    pub family: Option<String>,
    pub scope: Option<String>,
    pub plan_id: Option<String>,
    pub declared_fingerprints: Vec<String>,
    pub prompt_texts: Vec<String>,
    pub ssa_sources: Vec<String>,
    pub precomputed_alpha_ssa_hashes: Vec<String>,
    pub nwsp_turns: Vec<NwspTurnCandidate>,
    pub json_aux_turns: Vec<(usize, String)>,
    pub content_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceFileDigest {
    pub label: String,
    pub split: DatasetSplit,
    pub sha256: String,
    pub record_count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NobleSsaNwspSpec {
    pub corpus_id: String,
    pub sources: Vec<SourceFileDigest>,
    pub records: Vec<CurationRecord>,
}

// ---------------------------------------------------------------------------
// Alpha-Normalized noble-ssa/0 Structural Fingerprinting
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlphaSsaFingerprint {
    pub fn_name: String,
    pub canonical_source: String,
    pub alpha_sha256: String,
    pub param_count: usize,
    pub instr_count: usize,
    pub ssa_valid: bool,
    pub ssa_error: Option<String>,
}

fn ssa_op_arity(op: &str) -> Option<usize> {
    match op {
        "i64.add" | "i64.sub" | "i64.mul" | "i64.and" | "i64.or" | "i64.xor" | "i64.shl"
        | "i64.shr" | "i64.lshr" | "i64.ashr" | "i64.eq" | "i64.lt" | "i64.gt" | "i64.ult" => {
            Some(2)
        }
        "i64.neg" | "i64.not" => Some(1),
        "i64.select" => Some(3),
        _ => None,
    }
}

fn is_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn is_ssa_reg(s: &str) -> bool {
    s.strip_prefix('%').is_some_and(is_ident)
}

fn strip_ssa_comment(line: &str) -> &str {
    let mut end = line.len();
    if let Some(i) = line.find("//") {
        end = end.min(i);
    }
    if let Some(i) = line.find('#') {
        end = end.min(i);
    }
    line[..end].trim()
}

fn parse_i64_literal(tok: &str) -> Result<i64, String> {
    let s = tok.trim();
    if s.is_empty() {
        return Err("empty integer literal".into());
    }
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r)
    } else {
        (false, s)
    };
    let unsigned = if let Some(hex) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
        u128::from_str_radix(hex, 16).map_err(|_| format!("invalid hex integer literal {tok:?}"))?
    } else if let Some(bin) = rest.strip_prefix("0b").or_else(|| rest.strip_prefix("0B")) {
        u128::from_str_radix(bin, 2)
            .map_err(|_| format!("invalid binary integer literal {tok:?}"))?
    } else if let Some(oct) = rest.strip_prefix("0o").or_else(|| rest.strip_prefix("0O")) {
        u128::from_str_radix(oct, 8)
            .map_err(|_| format!("invalid octal integer literal {tok:?}"))?
    } else {
        rest.parse::<u128>()
            .map_err(|_| format!("invalid decimal integer literal {tok:?}"))?
    };

    if neg {
        let max_neg = (1u128) << 63;
        if unsigned > max_neg {
            return Err(format!("integer literal {tok:?} outside i64 range"));
        }
        let wrapped = (0u64).wrapping_sub(unsigned as u64);
        Ok(wrapped as i64)
    } else {
        if unsigned > u128::from(u64::MAX) {
            return Err(format!("integer literal {tok:?} outside 64-bit range"));
        }
        Ok((unsigned as u64) as i64)
    }
}

fn split_ssa_args(raw: &str) -> Vec<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.contains(',') {
        trimmed.split(',').map(str::trim).collect()
    } else {
        trimmed.split_whitespace().collect()
    }
}

fn format_ssa_operand(
    tok: &str,
    rename: &BTreeMap<String, String>,
    undef_map: &mut BTreeMap<String, String>,
    ssa_error: &mut Option<String>,
) -> Result<String, String> {
    let trimmed = tok.trim();
    if trimmed.is_empty() {
        return Err(format!("{E_SSA_PARSE}: empty operand"));
    }
    if trimmed.starts_with('%') {
        if !is_ssa_reg(trimmed) {
            return Err(format!("{E_SSA_PARSE}: invalid SSA register {trimmed:?}"));
        }
        if let Some(canon) = rename.get(trimmed) {
            Ok(canon.clone())
        } else {
            if ssa_error.is_none() {
                *ssa_error = Some(E_SSA_UNDEF_VAR.to_string());
            }
            let next_idx = undef_map.len();
            let canon = undef_map
                .entry(trimmed.to_string())
                .or_insert_with(|| format!("%u{next_idx}"))
                .clone();
            Ok(canon)
        }
    } else {
        let imm = parse_i64_literal(trimmed).map_err(|e| format!("{E_SSA_PARSE}: {e}"))?;
        Ok(imm.to_string())
    }
}

/// Computes the deterministic alpha-normalized structural form and SHA-256 of a
/// `noble-ssa/0` scalar `i64` function.
///
/// For valid SSA functions, `canonical_source` and `alpha_sha256` match
/// `tools/nemotron-rsi/swarm_comm/noble_ssa_verifier.py`'s
/// `SsaFunction.alpha_normalized_source()` byte-for-byte.
///
/// For intentionally buggy repair-task functions (`E_SSA_REDEF`, `E_SSA_UNDEF_VAR`,
/// `E_SSA_BAD_OP`, `E_SSA_MISSING_RET`), still produces a deterministic
/// alpha-normalized structural hash while recording `ssa_valid = false` and
/// the first diagnostic error code.
pub fn alpha_normalize_noble_ssa(src: &str) -> Result<AlphaSsaFingerprint, String> {
    let cleaned: Vec<&str> = src
        .lines()
        .map(strip_ssa_comment)
        .filter(|line| !line.is_empty())
        .collect();
    if cleaned.len() < 2 {
        return Err(format!(
            "{E_SSA_PARSE}: incomplete noble-ssa/0 function block"
        ));
    }

    let hdr = cleaned[0];
    let after_fn = hdr
        .strip_prefix("fn")
        .filter(|rest| rest.starts_with(char::is_whitespace))
        .map(str::trim_start)
        .ok_or_else(|| format!("{E_SSA_PARSE}: invalid function header {hdr:?}"))?;

    let lparen = after_fn
        .find('(')
        .ok_or_else(|| format!("{E_SSA_PARSE}: missing '(' in header {hdr:?}"))?;
    let fn_name = after_fn[..lparen].trim();
    if !is_ident(fn_name) {
        return Err(format!("{E_SSA_PARSE}: invalid function name {fn_name:?}"));
    }
    let after_lparen = &after_fn[lparen + 1..];
    let rparen = after_lparen
        .find(')')
        .ok_or_else(|| format!("{E_SSA_PARSE}: missing ')' in header {hdr:?}"))?;
    let raw_params = after_lparen[..rparen].trim();
    let suffix = after_lparen[rparen + 1..].trim();
    let after_arrow = suffix
        .strip_prefix("->")
        .map(str::trim)
        .ok_or_else(|| format!("{E_SSA_PARSE}: missing '-> i64 {{' in header {hdr:?}"))?;
    let after_ty = after_arrow
        .strip_prefix("i64")
        .map(str::trim)
        .ok_or_else(|| format!("{E_SSA_PARSE}: expected '-> i64 {{' in header {hdr:?}"))?;
    if after_ty != "{" {
        return Err(format!("{E_SSA_PARSE}: expected '{{' in header {hdr:?}"));
    }

    if *cleaned.last().unwrap_or(&"") != "}" {
        return Err(format!("{E_SSA_PARSE}: function must end with '}}'"));
    }

    let mut rename: BTreeMap<String, String> = BTreeMap::new();
    let mut undef_map: BTreeMap<String, String> = BTreeMap::new();
    let mut ssa_error: Option<String> = None;
    let mut param_parts: Vec<String> = Vec::new();

    if !raw_params.is_empty() {
        for (idx, raw_p) in raw_params.split(',').enumerate() {
            let p = raw_p.trim();
            let (pname, pty) = p
                .split_once(':')
                .ok_or_else(|| format!("{E_SSA_PARSE}: invalid parameter {p:?}"))?;
            let pname = pname.trim();
            let pty = pty.trim();
            if !is_ssa_reg(pname) || pty != "i64" {
                return Err(format!("{E_SSA_PARSE}: invalid parameter {p:?}"));
            }
            let canon = format!("%p{idx}");
            if rename.contains_key(pname) && ssa_error.is_none() {
                ssa_error = Some(E_SSA_REDEF.to_string());
            }
            rename.insert(pname.to_string(), canon.clone());
            param_parts.push(format!("{canon}: i64"));
        }
    }

    let mut out_lines: Vec<String> = Vec::new();
    out_lines.push(format!("fn _({}) -> i64 {{", param_parts.join(", ")));

    let mut instr_count: usize = 0;
    let mut saw_ret = false;

    for stmt in &cleaned[1..cleaned.len() - 1] {
        if saw_ret {
            return Err(format!("{E_SSA_PARSE}: unreachable statement after ret"));
        }
        if let Some(ret_rest) = stmt
            .strip_prefix("ret")
            .filter(|r| r.starts_with(char::is_whitespace))
        {
            let ret_op =
                format_ssa_operand(ret_rest.trim(), &rename, &mut undef_map, &mut ssa_error)?;
            out_lines.push(format!("  ret {ret_op}"));
            saw_ret = true;
            continue;
        }

        let (lhs, rhs) = stmt
            .split_once('=')
            .ok_or_else(|| format!("{E_SSA_PARSE}: invalid SSA statement {stmt:?}"))?;
        let dst = lhs.trim();
        if !is_ssa_reg(dst) {
            return Err(format!(
                "{E_SSA_PARSE}: invalid destination register {dst:?}"
            ));
        }
        let rhs = rhs.trim();
        let (op, raw_args) = match rhs.find(char::is_whitespace) {
            Some(pos) => (&rhs[..pos], rhs[pos..].trim()),
            None => (rhs, ""),
        };
        if op.is_empty()
            || !op
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.')
        {
            return Err(format!("{E_SSA_PARSE}: invalid opcode token {op:?}"));
        }

        let raw_arg_list = split_ssa_args(raw_args);
        match ssa_op_arity(op) {
            Some(expected) if raw_arg_list.len() == expected => {}
            _ => {
                if ssa_error.is_none() {
                    ssa_error = Some(E_SSA_BAD_OP.to_string());
                }
            }
        }

        let mut canon_args = Vec::with_capacity(raw_arg_list.len());
        for arg in raw_arg_list {
            canon_args.push(format_ssa_operand(
                arg,
                &rename,
                &mut undef_map,
                &mut ssa_error,
            )?);
        }

        let canon_dst = if let Some(existing) = rename.get(dst) {
            if ssa_error.is_none() {
                ssa_error = Some(E_SSA_REDEF.to_string());
            }
            existing.clone()
        } else {
            let fresh = format!("%v{instr_count}");
            rename.insert(dst.to_string(), fresh.clone());
            fresh
        };
        instr_count += 1;
        out_lines.push(format!("  {canon_dst} = {op} {}", canon_args.join(", ")));
    }

    if !saw_ret && ssa_error.is_none() {
        ssa_error = Some(E_SSA_MISSING_RET.to_string());
    }
    out_lines.push("}".to_string());

    let canonical_source = format!("{}\n", out_lines.join("\n"));
    let alpha_sha256 = sha256_hex(canonical_source.as_bytes());
    Ok(AlphaSsaFingerprint {
        fn_name: fn_name.to_string(),
        canonical_source,
        alpha_sha256,
        param_count: param_parts.len(),
        instr_count,
        ssa_valid: ssa_error.is_none(),
        ssa_error,
    })
}

/// Extracts all `fn <name>(...) -> i64 { ... }` blocks embedded inside arbitrary text.
pub fn extract_noble_ssa_blocks(text: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    let bytes = text.as_bytes();
    let mut pos = 0;
    while pos < bytes.len() {
        let Some(rel) = text[pos..].find("fn ") else {
            break;
        };
        let start = pos + rel;
        let valid_boundary = start == 0 || {
            let prev = bytes[start - 1];
            !(prev.is_ascii_alphanumeric() || prev == b'_')
        };
        if !valid_boundary {
            pos = start + 3;
            continue;
        }
        let rest = &text[start..];
        let Some(brace_open) = rest.find('{') else {
            break;
        };
        let header = &rest[..brace_open];
        if !header.contains("-> i64") && !header.contains("->i64") {
            pos = start + 3;
            continue;
        }
        let Some(brace_close) = rest[brace_open..].find('}') else {
            break;
        };
        let end = start + brace_open + brace_close + 1;
        blocks.push(text[start..end].to_string());
        pos = end;
    }
    blocks
}

// ---------------------------------------------------------------------------
// Flexible Bounded JSON Value Parser (supports signed i64 & finite floats)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum FlexJson {
    Null,
    Bool(bool),
    Int(i64),
    FloatToken(String),
    String(String),
    Array(Vec<FlexJson>),
    Object(BTreeMap<String, FlexJson>),
}

impl FlexJson {
    pub(crate) fn as_obj(&self) -> Option<&BTreeMap<String, FlexJson>> {
        match self {
            Self::Object(m) => Some(m),
            _ => None,
        }
    }

    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub(crate) fn as_array(&self) -> Option<&[FlexJson]> {
        match self {
            Self::Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub(crate) fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub(crate) fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(n) => Some(*n),
            _ => None,
        }
    }
}

pub(crate) fn parse_flex_json_bounded(
    input: &str,
    max_bytes: usize,
    max_nodes: usize,
) -> Result<FlexJson, String> {
    if input.len() > max_bytes {
        return Err(format!(
            "JSON input exceeds maximum bounded size ({max_bytes} bytes)"
        ));
    }
    let mut parser = FlexParser {
        input,
        bytes: input.as_bytes(),
        pos: 0,
        nodes: 0,
        max_nodes,
    };
    parser.skip_ws();
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!(
            "unexpected trailing token at byte offset {}",
            parser.pos
        ));
    }
    Ok(val)
}

struct FlexParser<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
    nodes: usize,
    max_nodes: usize,
}

impl<'a> FlexParser<'a> {
    fn parse(input: &'a str) -> Result<FlexJson, String> {
        if input.len() > MAX_JSONL_LINE_BYTES {
            return Err(format!(
                "JSON record exceeds maximum bounded size ({MAX_JSONL_LINE_BYTES} bytes)"
            ));
        }
        let mut parser = Self {
            input,
            bytes: input.as_bytes(),
            pos: 0,
            nodes: 0,
            max_nodes: MAX_RECORD_JSON_NODES,
        };
        parser.skip_ws();
        let val = parser.parse_value(0)?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(format!(
                "unexpected trailing token at byte offset {}",
                parser.pos
            ));
        }
        Ok(val)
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
        if self.nodes > self.max_nodes {
            return Err(format!(
                "JSON record exceeds node limit ({})",
                self.max_nodes
            ));
        }
        Ok(())
    }

    fn expect_bytes(&mut self, expected: &[u8]) -> Result<(), String> {
        if self.bytes.get(self.pos..self.pos + expected.len()) == Some(expected) {
            self.pos += expected.len();
            Ok(())
        } else {
            Err(format!("unexpected token at byte offset {}", self.pos))
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<FlexJson, String> {
        if depth > MAX_RECORD_JSON_DEPTH {
            return Err(format!(
                "JSON exceeds nesting depth ({MAX_RECORD_JSON_DEPTH})"
            ));
        }
        self.bump_node()?;
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err("unexpected end of JSON".into());
        };
        match b {
            b'n' => {
                self.expect_bytes(b"null")?;
                Ok(FlexJson::Null)
            }
            b't' => {
                self.expect_bytes(b"true")?;
                Ok(FlexJson::Bool(true))
            }
            b'f' => {
                self.expect_bytes(b"false")?;
                Ok(FlexJson::Bool(false))
            }
            b'"' => Ok(FlexJson::String(self.parse_string()?)),
            b'[' => self.parse_array(depth + 1),
            b'{' => self.parse_object(depth + 1),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(format!("unexpected byte 0x{b:02x} at offset {}", self.pos)),
        }
    }

    fn parse_number(&mut self) -> Result<FlexJson, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(format!("leading zero in number at offset {start}"));
                }
            }
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("invalid number at offset {start}")),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("invalid decimal fraction at offset {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("invalid exponent at offset {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let slice = &self.input[start..self.pos];
        if is_float {
            let parsed = slice
                .parse::<f64>()
                .map_err(|_| format!("invalid float {slice:?}"))?;
            if !parsed.is_finite() {
                return Err(format!("non-finite float {slice:?}"));
            }
            Ok(FlexJson::FloatToken(slice.to_string()))
        } else {
            let val = slice
                .parse::<i64>()
                .map_err(|_| format!("integer out of i64 range at offset {start}"))?;
            Ok(FlexJson::Int(val))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated \\uXXXX escape".into());
        }
        let slice = &self.input[self.pos..self.pos + 4];
        let code =
            u16::from_str_radix(slice, 16).map_err(|_| format!("invalid hex escape \\u{slice}"))?;
        self.pos += 4;
        Ok(code)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected string at offset {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(format!(
                    "unescaped control char 0x{b:02x} at offset {}",
                    self.pos
                ));
            }
            if b == b'\\' {
                self.pos += 1;
                let Some(esc) = self.peek() else {
                    return Err("unterminated escape".into());
                };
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
                        let first = self.parse_hex4()?;
                        let ch = if (0xD800..=0xDBFF).contains(&first) {
                            self.expect_bytes(b"\\u")?;
                            let second = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&second) {
                                return Err("invalid UTF-16 low surrogate".into());
                            }
                            let combined = 0x10000
                                + (((u32::from(first) - 0xD800) << 10)
                                    | (u32::from(second) - 0xDC00));
                            char::from_u32(combined)
                                .ok_or_else(|| "invalid Unicode scalar".to_string())?
                        } else if (0xDC00..=0xDFFF).contains(&first) {
                            return Err("unpaired UTF-16 low surrogate".into());
                        } else {
                            char::from_u32(u32::from(first))
                                .ok_or_else(|| "invalid Unicode scalar".to_string())?
                        };
                        out.push(ch);
                    }
                    _ => return Err(format!("invalid escape \\0x{esc:02x}")),
                }
            } else if b < 0x80 {
                out.push(b as char);
                self.pos += 1;
            } else {
                let ch = self.input[self.pos..]
                    .chars()
                    .next()
                    .ok_or_else(|| "unexpected end of string".to_string())?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
            if out.len() > MAX_RECORD_STRING_BYTES {
                return Err(format!(
                    "JSON string exceeds maximum length ({MAX_RECORD_STRING_BYTES} bytes)"
                ));
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_array(&mut self, depth: usize) -> Result<FlexJson, String> {
        self.pos += 1;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(FlexJson::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(FlexJson::Array(items));
                }
                _ => return Err(format!("expected ',' or ']' at offset {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<FlexJson, String> {
        self.pos += 1;
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(FlexJson::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at offset {}", self.pos));
            }
            self.pos += 1;
            let value = self.parse_value(depth)?;
            if map.insert(key.clone(), value).is_some() {
                return Err(format!("duplicate JSON key {key:?}"));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(FlexJson::Object(map));
                }
                _ => return Err(format!("expected ',' or '}}' at offset {}", self.pos)),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NWSP-1 Fail-Closed Wire-Frame Byte & Schema Hygiene Firewall
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NwspValidationResult {
    pub ok: bool,
    pub op: Option<String>,
    pub wire_format: String,
    pub byte_len: usize,
    pub verify_hash_sha256: Option<String>,
    pub error_code: Option<String>,
    pub error_detail: String,
}

fn nwsp_reject(
    code: &str,
    detail: impl Into<String>,
    byte_len: usize,
    wire_format: &str,
) -> NwspValidationResult {
    NwspValidationResult {
        ok: false,
        op: None,
        wire_format: wire_format.to_string(),
        byte_len,
        verify_hash_sha256: None,
        error_code: Some(code.to_string()),
        error_detail: detail.into(),
    }
}

fn nwsp_opcode_fields(op: &str) -> Option<&'static [&'static str]> {
    match op {
        "CLAIM" => Some(&["scope", "nonce"]),
        "DIAG" => Some(&["err", "test_idx", "cause", "summary"]),
        "PATCH_HINT" => Some(&["target", "action", "old", "new"]),
        "COUNTEREXAMPLE" => Some(&["input", "expected", "actual"]),
        "VERIFY_HASH" => Some(&["passed", "sha256", "hidden_ok"]),
        "EDIT_PROPOSAL" => Some(&["plan_sha256", "preset", "gain_bp", "risk"]),
        "VERDICT" => Some(&["decision", "reason"]),
        _ => None,
    }
}

fn is_allowed_role(role: &str) -> bool {
    matches!(
        role,
        "scout" | "verifier" | "patcher" | "weight_editor" | "coordinator"
    )
}

fn map_u1_role(tok: &str) -> Option<&'static str> {
    match tok {
        "sc" | "scout" => Some("scout"),
        "vf" | "verifier" => Some("verifier"),
        "pt" | "patcher" => Some("patcher"),
        "we" | "weight_editor" => Some("weight_editor"),
        "co" | "coordinator" => Some("coordinator"),
        _ => None,
    }
}

fn map_u1_action(tok: &str) -> &str {
    match tok {
        "rp" => "replace",
        "in" => "insert",
        "dl" => "delete",
        "gd" => "guard",
        "rf" => "refactor",
        other => other,
    }
}

fn map_u1_preset(tok: &str) -> &str {
    match tok {
        "ao" => "attn_o_proj",
        "aa" => "attn_all",
        "um" => "upper_mamba_out",
        "us" => "upper_shared_experts",
        "re" => "routed_experts_topk",
        "hs" => "hybrid_surgical",
        other => other,
    }
}

fn map_u1_risk(tok: &str) -> &str {
    match tok {
        "l" => "low",
        "m" => "med",
        "h" => "high",
        other => other,
    }
}

fn map_u1_key(short: &str) -> Option<&'static str> {
    match short {
        "op" => Some("op"),
        "r" => Some("role"),
        "t" => Some("task"),
        "sc" => Some("scope"),
        "n" => Some("nonce"),
        "e" => Some("err"),
        "i" => Some("test_idx"),
        "c" => Some("cause"),
        "s" => Some("summary"),
        "tg" => Some("target"),
        "a" => Some("action"),
        "o" => Some("old"),
        "nw" => Some("new"),
        "in" => Some("input"),
        "ex" => Some("expected"),
        "ac" => Some("actual"),
        "p" => Some("passed"),
        "h" => Some("sha256"),
        "hi" => Some("hidden_ok"),
        "ph" => Some("plan_sha256"),
        "pr" => Some("preset"),
        "g" => Some("gain_bp"),
        "rk" => Some("risk"),
        "d" => Some("decision"),
        "rs" => Some("reason"),
        _ => None,
    }
}

fn is_lower_hex(s: &str, min_len: usize, max_len: usize) -> bool {
    (min_len..=max_len).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_valid_task_id(s: &str) -> bool {
    let bytes = s.as_bytes();
    (1..=32).contains(&bytes.len())
        && bytes[0].is_ascii_alphanumeric()
        && bytes[1..]
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'-'))
}

fn is_valid_scope(s: &str) -> bool {
    (1..=64).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'/' | b':' | b'-'))
}

fn is_valid_nonce(s: &str) -> bool {
    (1..=24).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

fn is_valid_err_code(s: &str) -> bool {
    let Some(rest) = s.strip_prefix("E_") else {
        return false;
    };
    (2..=32).contains(&rest.len())
        && rest
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}

fn is_valid_cause(s: &str) -> bool {
    (1..=32).contains(&s.len())
        && s.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b':' | b'-')
        })
}

fn is_valid_target(s: &str) -> bool {
    (1..=48).contains(&s.len())
        && s.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'_' | b'%' | b'.' | b'/' | b':' | b'#' | b'-')
        })
}

fn is_valid_reason_code(s: &str) -> bool {
    let bytes = s.as_bytes();
    (2..=40).contains(&bytes.len())
        && bytes[0].is_ascii_uppercase()
        && bytes[1..]
            .iter()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || *b == b'_')
}

fn has_private_ipv4(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if !bytes[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
            i += 1;
        }
        let token = &text[start..i];
        let parts: Vec<&str> = token.split('.').collect();
        if parts.len() == 4
            && parts
                .iter()
                .all(|p| !p.is_empty() && p.len() <= 3 && p.parse::<u8>().is_ok())
        {
            let a = parts[0].parse::<u8>().unwrap_or(255);
            let b = parts[1].parse::<u8>().unwrap_or(255);
            if matches!(a, 10 | 127 | 172 | 192) || (a == 100 && (64..=127).contains(&b)) {
                return true;
            }
        }
    }
    false
}

fn check_text_hygiene(field_name: &str, text: &str) -> Option<String> {
    if text.chars().any(|c| (c as u32) < 32 || (c as u32) == 127) {
        return Some(format!("control character in field '{field_name}'"));
    }
    for path_pat in [
        "/home/",
        "/Users/",
        "/root/",
        "/etc/",
        "/var/",
        "/nix/store/",
    ] {
        if text.contains(path_pat) {
            return Some(format!("forbidden host path in field '{field_name}'"));
        }
    }
    if has_private_ipv4(text) {
        return Some(format!(
            "forbidden private/CGNAT IP in field '{field_name}'"
        ));
    }
    for secret_prefix in [
        "sk-",
        "ghp_",
        "gho_",
        "ghu_",
        "ghs_",
        "ghr_",
        "AKIA",
        "-----BEGIN ",
    ] {
        if text.contains(secret_prefix) {
            return Some(format!("forbidden secret pattern in field '{field_name}'"));
        }
    }
    let lower = text.to_ascii_lowercase();
    for secret_kw in [
        "password:",
        "password=",
        "passwd:",
        "passwd=",
        "api_key:",
        "api_key=",
        "apikey:",
        "apikey=",
        "secret_key:",
        "secret_key=",
        "bearer ",
    ] {
        if lower.contains(secret_kw) {
            return Some(format!(
                "forbidden credential keyword in field '{field_name}'"
            ));
        }
    }
    for prose_pat in [
        "as an ai",
        "here is",
        "here's",
        "sure,",
        "sure!",
        "certainly,",
        "certainly!",
        "i think",
        "let me",
        "please find",
        "<think>",
        "</think>",
        "```",
    ] {
        if lower.contains(prose_pat) {
            return Some(format!(
                "forbidden raw prose/fence/think leakage in field '{field_name}'"
            ));
        }
    }
    None
}

fn parse_u1_kv(
    raw: &str,
    byte_len: usize,
) -> Result<BTreeMap<String, FlexJson>, Box<NwspValidationResult>> {
    if raw.contains("  ") || raw != raw.trim() {
        return Err(Box::new(nwsp_reject(
            E_WIRE_MALFORMED,
            "U1 wire frame must use single spaces without leading/trailing whitespace",
            byte_len,
            "u1",
        )));
    }
    let mut map = BTreeMap::new();
    map.insert("v".to_string(), FlexJson::Int(NWSP_PROTOCOL_VERSION));
    let mut seen = BTreeSet::new();
    for tok in raw.split(' ') {
        let Some((k, v)) = tok.split_once('=') else {
            return Err(Box::new(nwsp_reject(
                E_WIRE_MALFORMED,
                format!("invalid U1 key=value token {tok:?}"),
                byte_len,
                "u1",
            )));
        };
        if !(1..=2).contains(&k.len())
            || !k.bytes().all(|b| b.is_ascii_lowercase())
            || v.is_empty()
            || v.bytes().any(|b| b.is_ascii_whitespace())
        {
            return Err(Box::new(nwsp_reject(
                E_WIRE_MALFORMED,
                format!("invalid U1 key=value token {tok:?}"),
                byte_len,
                "u1",
            )));
        }
        if !seen.insert(k.to_string()) {
            return Err(Box::new(nwsp_reject(
                E_WIRE_MALFORMED,
                format!("duplicate U1 key {k:?}"),
                byte_len,
                "u1",
            )));
        }
        let Some(json_key) = map_u1_key(k) else {
            return Err(Box::new(nwsp_reject(
                E_WIRE_SCHEMA_VIOLATION,
                format!("unknown U1 wire key {k:?}"),
                byte_len,
                "u1",
            )));
        };
        let val = match json_key {
            "role" => match map_u1_role(v) {
                Some(r) => FlexJson::String(r.to_string()),
                None => {
                    return Err(Box::new(nwsp_reject(
                        E_WIRE_SCHEMA_VIOLATION,
                        format!("invalid U1 role {v:?}"),
                        byte_len,
                        "u1",
                    )));
                }
            },
            "action" => FlexJson::String(map_u1_action(v).to_string()),
            "preset" => FlexJson::String(map_u1_preset(v).to_string()),
            "risk" => FlexJson::String(map_u1_risk(v).to_string()),
            "test_idx" | "gain_bp" => match v.parse::<i64>() {
                Ok(n) => FlexJson::Int(n),
                Err(_) => {
                    return Err(Box::new(nwsp_reject(
                        E_WIRE_SCHEMA_VIOLATION,
                        format!("field '{json_key}' must be integer"),
                        byte_len,
                        "u1",
                    )));
                }
            },
            "passed" | "hidden_ok" => match v {
                "1" => FlexJson::Bool(true),
                "0" => FlexJson::Bool(false),
                _ => {
                    return Err(Box::new(nwsp_reject(
                        E_WIRE_SCHEMA_VIOLATION,
                        format!("boolean field '{json_key}' must be 0 or 1 in U1 wire"),
                        byte_len,
                        "u1",
                    )));
                }
            },
            _ => FlexJson::String(v.to_string()),
        };
        map.insert(json_key.to_string(), val);
    }
    Ok(map)
}

/// Validates a single `NWSP-1` wire frame (`json_256` or strict `u1_64`) fail-closed.
pub fn validate_nwsp1_frame(
    raw: &str,
    max_bytes: usize,
    strict_u1: bool,
    allow_u1_kv: bool,
) -> NwspValidationResult {
    let effective_max = if strict_u1 {
        max_bytes.min(NWSP_STRICT_U1_MAX_WIRE_BYTES)
    } else {
        max_bytes
    };
    let byte_len = raw.len();
    if effective_max == 0 {
        return nwsp_reject(
            E_WIRE_SCHEMA_VIOLATION,
            "max_bytes must be positive",
            byte_len,
            "unknown",
        );
    }
    if byte_len > effective_max {
        return nwsp_reject(
            E_WIRE_OVERSIZED,
            format!("frame length {byte_len} B exceeds max_bytes={effective_max}"),
            byte_len,
            "unknown",
        );
    }
    if raw.is_empty() {
        return nwsp_reject(E_WIRE_MALFORMED, "empty wire frame", byte_len, "unknown");
    }
    if raw.contains('\n') || raw.contains('\r') || raw.contains('\0') || raw.contains('\t') {
        return nwsp_reject(
            E_WIRE_MALFORMED,
            "wire frame must be single-line without control/tab chars",
            byte_len,
            "unknown",
        );
    }
    if raw.contains("```") || raw.contains("<think>") || raw.contains("</think>") {
        return nwsp_reject(
            E_WIRE_MALFORMED,
            "wire frame must not contain markdown fences or think tags",
            byte_len,
            "unknown",
        );
    }
    if raw != raw.trim() {
        return nwsp_reject(
            E_WIRE_MALFORMED,
            "wire frame must not contain leading/trailing whitespace",
            byte_len,
            "unknown",
        );
    }

    let (wire_format, data) = if raw.starts_with('{') && raw.ends_with('}') {
        match FlexParser::parse(raw) {
            Ok(FlexJson::Object(map)) => ("json", map),
            Ok(_) => {
                return nwsp_reject(
                    E_WIRE_MALFORMED,
                    "JSON wire root must be an object",
                    byte_len,
                    "json",
                );
            }
            Err(e) => {
                return nwsp_reject(
                    E_WIRE_MALFORMED,
                    format!("invalid JSON frame: {e}"),
                    byte_len,
                    "json",
                );
            }
        }
    } else if allow_u1_kv && raw.starts_with("op=") {
        match parse_u1_kv(raw, byte_len) {
            Ok(map) => ("u1", map),
            Err(rej) => return *rej,
        }
    } else {
        return nwsp_reject(
            E_WIRE_MALFORMED,
            "wire frame must be compact JSON object or U1 'op=...' record",
            byte_len,
            "unknown",
        );
    };

    let op = match data.get("op") {
        None | Some(FlexJson::Null) => {
            return nwsp_reject(
                E_WIRE_MISSING_FIELD,
                "missing required envelope field 'op'",
                byte_len,
                wire_format,
            );
        }
        Some(FlexJson::String(s)) if s.is_empty() => {
            return nwsp_reject(
                E_WIRE_MISSING_FIELD,
                "missing required envelope field 'op'",
                byte_len,
                wire_format,
            );
        }
        Some(FlexJson::String(s)) => s.as_str(),
        Some(_) => {
            return nwsp_reject(E_WIRE_BAD_OP, "non-string opcode", byte_len, wire_format);
        }
    };

    let Some(req_fields) = nwsp_opcode_fields(op) else {
        return nwsp_reject(
            E_WIRE_BAD_OP,
            format!("unknown opcode {op:?}"),
            byte_len,
            wire_format,
        );
    };

    for env_key in ["v", "role", "task"] {
        match data.get(env_key) {
            None | Some(FlexJson::Null) => {
                return nwsp_reject(
                    E_WIRE_MISSING_FIELD,
                    format!("missing required envelope field '{env_key}'"),
                    byte_len,
                    wire_format,
                );
            }
            Some(FlexJson::String(s)) if s.is_empty() => {
                return nwsp_reject(
                    E_WIRE_MISSING_FIELD,
                    format!("empty envelope field '{env_key}'"),
                    byte_len,
                    wire_format,
                );
            }
            _ => {}
        }
    }

    if data.get("v").and_then(FlexJson::as_i64) != Some(NWSP_PROTOCOL_VERSION) {
        return nwsp_reject(
            E_WIRE_SCHEMA_VIOLATION,
            "unsupported protocol version; expected 1",
            byte_len,
            wire_format,
        );
    }
    let Some(role) = data.get("role").and_then(FlexJson::as_str) else {
        return nwsp_reject(
            E_WIRE_SCHEMA_VIOLATION,
            "role must be string",
            byte_len,
            wire_format,
        );
    };
    if !is_allowed_role(role) {
        return nwsp_reject(
            E_WIRE_SCHEMA_VIOLATION,
            format!("invalid role {role:?}"),
            byte_len,
            wire_format,
        );
    }
    let Some(task) = data.get("task").and_then(FlexJson::as_str) else {
        return nwsp_reject(
            E_WIRE_SCHEMA_VIOLATION,
            "task must be string",
            byte_len,
            wire_format,
        );
    };
    if !is_valid_task_id(task) {
        return nwsp_reject(
            E_WIRE_SCHEMA_VIOLATION,
            format!("invalid task id {task:?}"),
            byte_len,
            wire_format,
        );
    }

    for &req in req_fields {
        match data.get(req) {
            None | Some(FlexJson::Null) => {
                return nwsp_reject(
                    E_WIRE_MISSING_FIELD,
                    format!("opcode {op} missing required field '{req}'"),
                    byte_len,
                    wire_format,
                );
            }
            Some(FlexJson::String(s)) if s.is_empty() => {
                return nwsp_reject(
                    E_WIRE_MISSING_FIELD,
                    format!("opcode {op} required string field '{req}' is empty"),
                    byte_len,
                    wire_format,
                );
            }
            _ => {}
        }
    }

    for key in data.keys() {
        let ks = key.as_str();
        if !matches!(ks, "v" | "op" | "role" | "task") && !req_fields.contains(&ks) {
            return nwsp_reject(
                E_WIRE_SCHEMA_VIOLATION,
                format!("unexpected extra field '{ks}' for {op}"),
                byte_len,
                wire_format,
            );
        }
    }

    for (key, value) in &data {
        if let FlexJson::String(s) = value {
            if let Some(err) = check_text_hygiene(key, s) {
                return nwsp_reject(E_WIRE_SCHEMA_VIOLATION, err, byte_len, wire_format);
            }
        }
    }

    let hex_min = if wire_format == "u1" { 12 } else { 64 };
    let mut verify_hash_sha256: Option<String> = None;

    match op {
        "CLAIM" => {
            if !data
                .get("scope")
                .and_then(FlexJson::as_str)
                .is_some_and(is_valid_scope)
            {
                return nwsp_reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    "invalid CLAIM.scope",
                    byte_len,
                    wire_format,
                );
            }
            if !data
                .get("nonce")
                .and_then(FlexJson::as_str)
                .is_some_and(is_valid_nonce)
            {
                return nwsp_reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    "invalid CLAIM.nonce",
                    byte_len,
                    wire_format,
                );
            }
        }
        "DIAG" => {
            if !data
                .get("err")
                .and_then(FlexJson::as_str)
                .is_some_and(is_valid_err_code)
            {
                return nwsp_reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    "invalid DIAG.err",
                    byte_len,
                    wire_format,
                );
            }
            if !data
                .get("test_idx")
                .and_then(FlexJson::as_i64)
                .is_some_and(|n| (0..=100_000).contains(&n))
            {
                return nwsp_reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    "invalid DIAG.test_idx",
                    byte_len,
                    wire_format,
                );
            }
            if !data
                .get("cause")
                .and_then(FlexJson::as_str)
                .is_some_and(is_valid_cause)
            {
                return nwsp_reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    "invalid DIAG.cause",
                    byte_len,
                    wire_format,
                );
            }
            if data
                .get("summary")
                .and_then(FlexJson::as_str)
                .is_none_or(|s| s.len() > NWSP_MAX_DIAG_SUMMARY_BYTES)
            {
                return nwsp_reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    "DIAG.summary exceeds 128 B",
                    byte_len,
                    wire_format,
                );
            }
        }
        "PATCH_HINT" => {
            if !data
                .get("target")
                .and_then(FlexJson::as_str)
                .is_some_and(is_valid_target)
            {
                return nwsp_reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    "invalid PATCH_HINT.target",
                    byte_len,
                    wire_format,
                );
            }
            if !data
                .get("action")
                .and_then(FlexJson::as_str)
                .is_some_and(|a| {
                    matches!(a, "replace" | "insert" | "delete" | "guard" | "refactor")
                })
            {
                return nwsp_reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    "invalid PATCH_HINT.action",
                    byte_len,
                    wire_format,
                );
            }
            for fld in ["old", "new"] {
                if data
                    .get(fld)
                    .and_then(FlexJson::as_str)
                    .is_none_or(|s| s.len() > 80)
                {
                    return nwsp_reject(
                        E_WIRE_SCHEMA_VIOLATION,
                        format!("PATCH_HINT.{fld} exceeds 80 B"),
                        byte_len,
                        wire_format,
                    );
                }
            }
        }
        "COUNTEREXAMPLE" => {
            for fld in ["input", "expected", "actual"] {
                if data
                    .get(fld)
                    .and_then(FlexJson::as_str)
                    .is_none_or(|s| s.len() > 64)
                {
                    return nwsp_reject(
                        E_WIRE_SCHEMA_VIOLATION,
                        format!("COUNTEREXAMPLE.{fld} exceeds 64 B"),
                        byte_len,
                        wire_format,
                    );
                }
            }
            if data.get("expected").and_then(FlexJson::as_str)
                == data.get("actual").and_then(FlexJson::as_str)
            {
                return nwsp_reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    "COUNTEREXAMPLE.expected must differ from actual",
                    byte_len,
                    wire_format,
                );
            }
        }
        "VERIFY_HASH" => {
            if data.get("passed").and_then(FlexJson::as_bool).is_none() {
                return nwsp_reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    "VERIFY_HASH.passed must be bool",
                    byte_len,
                    wire_format,
                );
            }
            if data.get("hidden_ok").and_then(FlexJson::as_bool).is_none() {
                return nwsp_reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    "VERIFY_HASH.hidden_ok must be bool",
                    byte_len,
                    wire_format,
                );
            }
            let Some(h) = data.get("sha256").and_then(FlexJson::as_str) else {
                return nwsp_reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    "VERIFY_HASH.sha256 must be string",
                    byte_len,
                    wire_format,
                );
            };
            if !is_lower_hex(h, hex_min, 64) {
                return nwsp_reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    "invalid VERIFY_HASH.sha256 hex digest",
                    byte_len,
                    wire_format,
                );
            }
            if h.len() == 64 {
                verify_hash_sha256 = Some(h.to_string());
            }
        }
        "EDIT_PROPOSAL" => {
            if !data
                .get("plan_sha256")
                .and_then(FlexJson::as_str)
                .is_some_and(|h| is_lower_hex(h, hex_min, 64))
            {
                return nwsp_reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    "invalid EDIT_PROPOSAL.plan_sha256",
                    byte_len,
                    wire_format,
                );
            }
            if !data
                .get("preset")
                .and_then(FlexJson::as_str)
                .is_some_and(|p| {
                    matches!(
                        p,
                        "attn_o_proj"
                            | "attn_all"
                            | "upper_mamba_out"
                            | "upper_shared_experts"
                            | "routed_experts_topk"
                            | "hybrid_surgical"
                    )
                })
            {
                return nwsp_reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    "invalid EDIT_PROPOSAL.preset",
                    byte_len,
                    wire_format,
                );
            }
            if !data
                .get("gain_bp")
                .and_then(FlexJson::as_i64)
                .is_some_and(|g| (-10_000..=10_000).contains(&g))
            {
                return nwsp_reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    "EDIT_PROPOSAL.gain_bp out of range",
                    byte_len,
                    wire_format,
                );
            }
            if !data
                .get("risk")
                .and_then(FlexJson::as_str)
                .is_some_and(|r| matches!(r, "low" | "med" | "high"))
            {
                return nwsp_reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    "invalid EDIT_PROPOSAL.risk",
                    byte_len,
                    wire_format,
                );
            }
        }
        "VERDICT" => {
            if !data
                .get("decision")
                .and_then(FlexJson::as_str)
                .is_some_and(|d| matches!(d, "PROMOTE" | "REJECT" | "ESCALATE"))
            {
                return nwsp_reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    "invalid VERDICT.decision",
                    byte_len,
                    wire_format,
                );
            }
            if !data
                .get("reason")
                .and_then(FlexJson::as_str)
                .is_some_and(is_valid_reason_code)
            {
                return nwsp_reject(
                    E_WIRE_SCHEMA_VIOLATION,
                    "invalid VERDICT.reason",
                    byte_len,
                    wire_format,
                );
            }
        }
        _ => {
            return nwsp_reject(E_WIRE_BAD_OP, "unknown opcode", byte_len, wire_format);
        }
    }

    NwspValidationResult {
        ok: true,
        op: Some(op.to_string()),
        wire_format: wire_format.to_string(),
        byte_len,
        verify_hash_sha256,
        error_code: None,
        error_detail: String::new(),
    }
}

// ---------------------------------------------------------------------------
// JSONL & Lockbox Manifest Ingestion (Pure, Bounded)
// ---------------------------------------------------------------------------

fn normalize_ws(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn push_unique(vec: &mut Vec<String>, item: String) {
    if !item.is_empty() && !vec.contains(&item) {
        vec.push(item);
    }
}

fn record_from_json_object(
    obj: &BTreeMap<String, FlexJson>,
    split: DatasetSplit,
    source_label: &str,
    line_idx: usize,
    raw_line: &str,
) -> Result<CurationRecord, String> {
    let id = obj
        .get("id")
        .or_else(|| obj.get("task_id"))
        .or_else(|| obj.get("scenario_id"))
        .and_then(FlexJson::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("{}:{}:line_{line_idx}", split.name(), source_label));

    let category = obj
        .get("category")
        .or_else(|| obj.get("probe_type"))
        .and_then(FlexJson::as_str)
        .unwrap_or("uncategorized")
        .to_string();
    let family = obj
        .get("family")
        .and_then(FlexJson::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let scope = obj
        .get("scope")
        .and_then(FlexJson::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let plan_id = obj
        .get("plan_id")
        .and_then(FlexJson::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let mut declared_fingerprints = Vec::new();
    for fp_key in [
        "content_fingerprint",
        "reference_fixed_sha256",
        "fixed_sha256",
        "sha256",
    ] {
        if let Some(s) = obj.get(fp_key).and_then(FlexJson::as_str) {
            if !s.trim().is_empty() {
                push_unique(&mut declared_fingerprints, s.trim().to_string());
            }
        }
    }

    let mut precomputed_alpha_ssa_hashes = Vec::new();
    for akey in ["alpha_normalized_sha256", "alpha_ssa_sha256"] {
        if let Some(s) = obj.get(akey).and_then(FlexJson::as_str) {
            if !s.trim().is_empty() {
                push_unique(&mut precomputed_alpha_ssa_hashes, s.trim().to_string());
            }
        }
    }

    let mut ssa_sources = Vec::new();
    for ssa_key in [
        "initial_ssa",
        "fixed_ssa",
        "candidate_ssa",
        "repaired_ssa",
        "ssa_source",
        "noble_ssa",
        "code",
        "source",
    ] {
        if let Some(s) = obj.get(ssa_key).and_then(FlexJson::as_str) {
            if !s.trim().is_empty() {
                push_unique(&mut ssa_sources, s.to_string());
            }
        }
    }

    let mut prompt_texts = Vec::new();
    if let Some(prompt) = obj.get("prompt").and_then(FlexJson::as_str) {
        if !prompt.trim().is_empty() {
            push_unique(&mut prompt_texts, prompt.to_string());
            for blk in extract_noble_ssa_blocks(prompt) {
                push_unique(&mut ssa_sources, blk);
            }
        }
    }

    let wire_mode = obj
        .get("wire_mode")
        .and_then(FlexJson::as_str)
        .unwrap_or("")
        .to_string();
    let output_format = obj
        .get("output_format")
        .and_then(FlexJson::as_str)
        .unwrap_or("")
        .to_string();

    let expect_nwsp_assistant = matches!(wire_mode.as_str(), "json_256" | "u1_64")
        || output_format == "nwsp1"
        || category.starts_with("multi_hop_ssa_")
        || category.starts_with("u1_strict_")
        || category.starts_with("ssa_conflict_")
        || category.starts_with("adversarial_wire_")
        || category.starts_with("adversarial_placebo_")
        || category == "weight_edit_handoff";

    let effective_wire_mode = if !wire_mode.is_empty() {
        wire_mode.clone()
    } else {
        "json_256".to_string()
    };

    let mut nwsp_turns = Vec::new();
    let mut json_aux_turns = Vec::new();

    if let Some(raw_frame) = obj
        .get("nwsp_frame")
        .or_else(|| obj.get("wire_frame"))
        .and_then(FlexJson::as_str)
    {
        nwsp_turns.push(NwspTurnCandidate {
            turn_index: 0,
            wire_mode: effective_wire_mode.clone(),
            raw_frame: raw_frame.to_string(),
        });
    }

    if let Some(msgs) = obj.get("messages").and_then(FlexJson::as_array) {
        for (turn_idx, msg_val) in msgs.iter().enumerate() {
            let Some(msg_obj) = msg_val.as_obj() else {
                continue;
            };
            let role = msg_obj.get("role").and_then(FlexJson::as_str).unwrap_or("");
            let content = msg_obj
                .get("content")
                .and_then(FlexJson::as_str)
                .unwrap_or("");
            if role == "user" && !content.trim().is_empty() {
                push_unique(&mut prompt_texts, content.to_string());
                for blk in extract_noble_ssa_blocks(content) {
                    push_unique(&mut ssa_sources, blk);
                }
            } else if role == "assistant" && !content.trim().is_empty() {
                for blk in extract_noble_ssa_blocks(content) {
                    push_unique(&mut ssa_sources, blk);
                }
                if expect_nwsp_assistant {
                    nwsp_turns.push(NwspTurnCandidate {
                        turn_index: turn_idx,
                        wire_mode: effective_wire_mode.clone(),
                        raw_frame: content.to_string(),
                    });
                } else if category == "trackb_editplan_authoring" || output_format == "json_diag" {
                    json_aux_turns.push((turn_idx, content.to_string()));
                }
            }
        }
    }

    // Compute cryptographic content SHA-256 directly from the actual record content
    // (normalized raw line bytes, never trusting authored metadata alone).
    let content_sha256 = sha256_hex(raw_line.trim().as_bytes());

    Ok(CurationRecord {
        id,
        split,
        source_label: source_label.to_string(),
        category,
        family,
        scope,
        plan_id,
        declared_fingerprints,
        prompt_texts,
        ssa_sources,
        precomputed_alpha_ssa_hashes,
        nwsp_turns,
        json_aux_turns,
        content_sha256,
    })
}

/// Parses a JSONL dataset OR a single-object JSON lockbox manifest into bounded `CurationRecord`s.
pub fn ingest_dataset_text(
    source_label: &str,
    split: DatasetSplit,
    content: &str,
) -> Result<(SourceFileDigest, Vec<CurationRecord>), String> {
    if content.len() > MAX_CORPUS_BYTES {
        return Err(format!(
            "dataset {source_label:?} exceeds maximum bounded size ({MAX_CORPUS_BYTES} bytes)"
        ));
    }
    let file_sha256 = sha256_hex(content.as_bytes());
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return Err(format!("dataset {source_label:?} is empty"));
    }

    // Check if the entire file is a single JSON object lockbox/task manifest (multi-line JSON).
    if trimmed.starts_with('{') && trimmed.ends_with('}') && !trimmed.contains("\n{") {
        if let Ok(FlexJson::Object(root)) = FlexParser::parse(trimmed) {
            if let Some(records) = try_ingest_manifest_object(&root, split, source_label)? {
                let digest = SourceFileDigest {
                    label: source_label.to_string(),
                    split,
                    sha256: file_sha256,
                    record_count: records.len(),
                };
                return Ok((digest, records));
            }
        }
    }

    // Standard JSONL parsing (one JSON object per non-empty line).
    let mut records = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let s = line.trim();
        if s.is_empty() {
            continue;
        }
        if records.len() >= MAX_CURATION_RECORDS {
            return Err(format!(
                "dataset {source_label:?} exceeds maximum record bound ({MAX_CURATION_RECORDS})"
            ));
        }
        let val =
            FlexParser::parse(s).map_err(|e| format!("{source_label}: line {}: {e}", idx + 1))?;
        let Some(obj) = val.as_obj() else {
            return Err(format!(
                "{source_label}: line {}: expected JSON object",
                idx + 1
            ));
        };
        records.push(record_from_json_object(
            obj,
            split,
            source_label,
            idx + 1,
            s,
        )?);
    }

    if records.is_empty() {
        return Err(format!("dataset {source_label:?} contained zero records"));
    }

    let digest = SourceFileDigest {
        label: source_label.to_string(),
        split,
        sha256: file_sha256,
        record_count: records.len(),
    };
    Ok((digest, records))
}

fn try_ingest_manifest_object(
    root: &BTreeMap<String, FlexJson>,
    split: DatasetSplit,
    source_label: &str,
) -> Result<Option<Vec<CurationRecord>>, String> {
    // Format A: `{"tasks": [...]}` or `{"items": [...]}` or `{"records": [...]}`
    for list_key in ["tasks", "items", "records"] {
        if let Some(arr) = root.get(list_key).and_then(FlexJson::as_array) {
            let mut records = Vec::new();
            for (idx, item) in arr.iter().enumerate() {
                let Some(obj) = item.as_obj() else {
                    return Err(format!(
                        "{source_label}: {list_key}[{idx}] must be a JSON object"
                    ));
                };
                let synthetic_raw = format!(
                    "{source_label}:{list_key}:{idx}:{}",
                    obj_fingerprint_seed(obj)
                );
                records.push(record_from_json_object(
                    obj,
                    split,
                    source_label,
                    idx + 1,
                    &synthetic_raw,
                )?);
            }
            return Ok(Some(records));
        }
    }

    // Format B: Sealed aggregate lockbox manifest (`{"ids": [...], "families": [...],
    // "fingerprints": [...], "alpha_ssa_hashes": [...], "scopes": [...]}`)
    let has_sealed_lists = [
        "ids",
        "families",
        "fingerprints",
        "alpha_ssa_hashes",
        "scopes",
    ]
    .iter()
    .any(|k| root.contains_key(*k));
    if has_sealed_lists {
        let mut records = Vec::new();
        let collect_strs = |key: &str| -> Vec<String> {
            root.get(key)
                .and_then(FlexJson::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(FlexJson::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default()
        };
        let ids = collect_strs("ids");
        let families = collect_strs("families");
        let fps = collect_strs("fingerprints");
        let alphas = collect_strs("alpha_ssa_hashes");
        let scopes = collect_strs("scopes");
        let max_len = ids
            .len()
            .max(families.len())
            .max(fps.len())
            .max(alphas.len())
            .max(scopes.len());
        for i in 0..max_len {
            let id = ids
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("{source_label}:sealed_{i:04}"));
            let family = families.get(i).cloned();
            let scope = scopes.get(i).cloned();
            let mut declared_fingerprints = Vec::new();
            if let Some(fp) = fps.get(i) {
                declared_fingerprints.push(fp.clone());
            }
            let mut precomputed_alpha_ssa_hashes = Vec::new();
            if let Some(a) = alphas.get(i) {
                precomputed_alpha_ssa_hashes.push(a.clone());
            }
            let seed = format!(
                "{}|{}|{}|{}|{}",
                id,
                family.as_deref().unwrap_or(""),
                scope.as_deref().unwrap_or(""),
                declared_fingerprints.first().map_or("", String::as_str),
                precomputed_alpha_ssa_hashes
                    .first()
                    .map_or("", String::as_str)
            );
            records.push(CurationRecord {
                id,
                split,
                source_label: source_label.to_string(),
                category: "sealed_lockbox_entry".to_string(),
                family,
                scope,
                plan_id: None,
                declared_fingerprints,
                prompt_texts: Vec::new(),
                ssa_sources: Vec::new(),
                precomputed_alpha_ssa_hashes,
                nwsp_turns: Vec::new(),
                json_aux_turns: Vec::new(),
                content_sha256: sha256_hex(seed.as_bytes()),
            });
        }
        return Ok(Some(records));
    }

    Ok(None)
}

pub(crate) fn obj_fingerprint_seed(obj: &BTreeMap<String, FlexJson>) -> String {
    let mut out = String::new();
    for (k, v) in obj {
        let _ = write!(out, "{k}=");
        match v {
            FlexJson::Null => out.push_str("null;"),
            FlexJson::Bool(b) => {
                let _ = write!(out, "{b};");
            }
            FlexJson::Int(n) => {
                let _ = write!(out, "{n};");
            }
            FlexJson::FloatToken(f) => {
                let _ = write!(out, "{f};");
            }
            FlexJson::String(s) => {
                let _ = write!(out, "{};", sha256_hex(s.as_bytes()));
            }
            FlexJson::Array(a) => {
                let _ = write!(out, "arr({});", a.len());
            }
            FlexJson::Object(m) => {
                let _ = write!(out, "obj({});", m.len());
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Audit & Custody Engine
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OverlapViolation {
    pub channel: String,
    pub key: String,
    pub left_split: DatasetSplit,
    pub left_record_id: String,
    pub right_split: DatasetSplit,
    pub right_record_id: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NwspHygieneViolation {
    pub split: DatasetSplit,
    pub record_id: String,
    pub turn_index: usize,
    pub wire_mode: String,
    pub error_code: String,
    pub byte_len: usize,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WithinSplitSsaDuplicate {
    pub split: DatasetSplit,
    pub canonical_record_id: String,
    pub duplicate_record_id: String,
    pub alpha_ssa_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitAuditSummary {
    pub split: DatasetSplit,
    pub record_count: usize,
    pub unique_content_sha256_count: usize,
    pub ssa_functions_extracted: usize,
    pub ssa_valid_count: usize,
    pub ssa_buggy_repair_count: usize,
    pub unique_alpha_ssa_fingerprints: usize,
    pub within_split_alpha_ssa_duplicates: usize,
    pub nwsp_frames_checked: usize,
    pub nwsp_frames_valid: usize,
    pub nwsp_frames_invalid: usize,
    pub nwsp_max_json_bytes: usize,
    pub nwsp_max_u1_bytes: usize,
    pub aux_json_turns_checked: usize,
    pub aux_json_turns_valid: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordAuditRow {
    pub id: String,
    pub split: DatasetSplit,
    pub source_label: String,
    pub category: String,
    pub family: Option<String>,
    pub content_sha256: String,
    pub alpha_ssa_fingerprints: Vec<String>,
    pub nwsp_turns_checked: usize,
    pub nwsp_turns_valid: usize,
    pub cross_split_leaked: bool,
    pub within_split_ssa_duplicate_of: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NobleSsaNwspAuditReport {
    pub corpus_id: String,
    pub passed: bool,
    pub verdict: String,
    pub zero_cross_split_overlap: bool,
    pub nwsp_hygiene_passed: bool,
    pub total_records: usize,
    pub sources: Vec<SourceFileDigest>,
    pub split_summaries: Vec<SplitAuditSummary>,
    pub overlap_channel_counts: BTreeMap<String, usize>,
    pub overlap_violations: Vec<OverlapViolation>,
    pub nwsp_violations: Vec<NwspHygieneViolation>,
    pub within_split_ssa_duplicates: Vec<WithinSplitSsaDuplicate>,
    pub rows: Vec<RecordAuditRow>,
    pub corpus_fingerprint_sha256: String,
    pub manifest_sha256: String,
}

const OVERLAP_CHANNELS: [&str; 8] = [
    "record_id",
    "alpha_ssa_sha256",
    "content_sha256",
    "declared_fingerprint",
    "family",
    "scope",
    "plan_id",
    "normalized_prompt",
];

/// Runs the pure deterministic `noble-ssa/0` + `NWSP-1` curation, structural
/// alpha-normalized dedup, wire hygiene check, and `0%` cross-split overlap audit.
pub fn audit_noble_ssa_nwsp(spec: &NobleSsaNwspSpec) -> Result<NobleSsaNwspAuditReport, String> {
    if spec.corpus_id.is_empty() || spec.corpus_id.len() > 128 {
        return Err("corpus_id must be 1..=128 bytes".into());
    }
    if spec.records.is_empty() || spec.records.len() > MAX_CURATION_RECORDS {
        return Err(format!(
            "corpus must contain 1..={MAX_CURATION_RECORDS} records"
        ));
    }

    // Channel index: (channel, key) -> first (split, record_id) seen per split.
    let mut channel_owners: BTreeMap<(&'static str, String), BTreeMap<DatasetSplit, String>> =
        BTreeMap::new();
    let mut within_split_ssa_first: BTreeMap<(DatasetSplit, String), String> = BTreeMap::new();
    let mut within_split_ssa_duplicates: Vec<WithinSplitSsaDuplicate> = Vec::new();
    let mut nwsp_violations: Vec<NwspHygieneViolation> = Vec::new();

    // Per-split accumulators.
    let mut split_content_sets: BTreeMap<DatasetSplit, BTreeSet<String>> = BTreeMap::new();
    let mut split_alpha_sets: BTreeMap<DatasetSplit, BTreeSet<String>> = BTreeMap::new();
    let mut split_stats: BTreeMap<DatasetSplit, SplitAuditSummary> = BTreeMap::new();

    let mut rows: Vec<RecordAuditRow> = Vec::with_capacity(spec.records.len());

    let mut register_channel =
        |channel: &'static str, key: String, split: DatasetSplit, record_id: &str| {
            if key.is_empty() {
                return;
            }
            channel_owners
                .entry((channel, key))
                .or_default()
                .entry(split)
                .or_insert_with(|| record_id.to_string());
        };

    for rec in &spec.records {
        let stats = split_stats
            .entry(rec.split)
            .or_insert_with(|| SplitAuditSummary {
                split: rec.split,
                record_count: 0,
                unique_content_sha256_count: 0,
                ssa_functions_extracted: 0,
                ssa_valid_count: 0,
                ssa_buggy_repair_count: 0,
                unique_alpha_ssa_fingerprints: 0,
                within_split_alpha_ssa_duplicates: 0,
                nwsp_frames_checked: 0,
                nwsp_frames_valid: 0,
                nwsp_frames_invalid: 0,
                nwsp_max_json_bytes: 0,
                nwsp_max_u1_bytes: 0,
                aux_json_turns_checked: 0,
                aux_json_turns_valid: 0,
            });
        stats.record_count += 1;
        split_content_sets
            .entry(rec.split)
            .or_default()
            .insert(rec.content_sha256.clone());

        register_channel("record_id", rec.id.clone(), rec.split, &rec.id);
        register_channel(
            "content_sha256",
            rec.content_sha256.clone(),
            rec.split,
            &rec.id,
        );
        if let Some(fam) = &rec.family {
            register_channel("family", fam.clone(), rec.split, &rec.id);
        }
        if let Some(sc) = &rec.scope {
            register_channel("scope", sc.clone(), rec.split, &rec.id);
        }
        if let Some(pid) = &rec.plan_id {
            register_channel("plan_id", pid.clone(), rec.split, &rec.id);
        }
        for fp in &rec.declared_fingerprints {
            register_channel("declared_fingerprint", fp.clone(), rec.split, &rec.id);
        }
        for prompt in &rec.prompt_texts {
            let norm = normalize_ws(prompt);
            if !norm.is_empty() {
                register_channel(
                    "normalized_prompt",
                    sha256_hex(norm.as_bytes()),
                    rec.split,
                    &rec.id,
                );
            }
        }

        // Alpha-normalize every noble-ssa/0 function present in the record.
        let mut rec_alpha_fps: Vec<String> = Vec::new();
        for hash in &rec.precomputed_alpha_ssa_hashes {
            push_unique(&mut rec_alpha_fps, hash.clone());
        }
        for ssa_src in &rec.ssa_sources {
            match alpha_normalize_noble_ssa(ssa_src) {
                Ok(fp) => {
                    stats.ssa_functions_extracted += 1;
                    if fp.ssa_valid {
                        stats.ssa_valid_count += 1;
                    } else {
                        stats.ssa_buggy_repair_count += 1;
                    }
                    push_unique(&mut rec_alpha_fps, fp.alpha_sha256);
                }
                Err(_) => {
                    // Fallback: hash whitespace-normalized snippet if block is malformed prose.
                    let fallback = sha256_hex(normalize_ws(ssa_src).as_bytes());
                    push_unique(&mut rec_alpha_fps, fallback);
                }
            }
        }

        let mut within_dup_of: Option<String> = None;
        for alpha_hash in &rec_alpha_fps {
            split_alpha_sets
                .entry(rec.split)
                .or_default()
                .insert(alpha_hash.clone());
            register_channel("alpha_ssa_sha256", alpha_hash.clone(), rec.split, &rec.id);
            let key = (rec.split, alpha_hash.clone());
            if let Some(first_id) = within_split_ssa_first.get(&key) {
                if first_id != &rec.id {
                    stats.within_split_alpha_ssa_duplicates += 1;
                    if within_dup_of.is_none() {
                        within_dup_of = Some(first_id.clone());
                    }
                    within_split_ssa_duplicates.push(WithinSplitSsaDuplicate {
                        split: rec.split,
                        canonical_record_id: first_id.clone(),
                        duplicate_record_id: rec.id.clone(),
                        alpha_ssa_sha256: alpha_hash.clone(),
                    });
                }
            } else {
                within_split_ssa_first.insert(key, rec.id.clone());
            }
        }

        // NWSP-1 wire-frame byte & schema hygiene verification.
        let mut rec_nwsp_checked = 0usize;
        let mut rec_nwsp_valid = 0usize;
        for turn in &rec.nwsp_turns {
            rec_nwsp_checked += 1;
            stats.nwsp_frames_checked += 1;
            let strict_u1 = turn.wire_mode == "u1_64";
            let max_bytes = if strict_u1 {
                NWSP_STRICT_U1_MAX_WIRE_BYTES
            } else {
                NWSP_DEFAULT_MAX_WIRE_BYTES
            };
            let res = validate_nwsp1_frame(&turn.raw_frame, max_bytes, strict_u1, strict_u1);
            if strict_u1 {
                stats.nwsp_max_u1_bytes = stats.nwsp_max_u1_bytes.max(res.byte_len);
            } else {
                stats.nwsp_max_json_bytes = stats.nwsp_max_json_bytes.max(res.byte_len);
            }
            if res.ok {
                rec_nwsp_valid += 1;
                stats.nwsp_frames_valid += 1;
                if let Some(vh) = res.verify_hash_sha256 {
                    register_channel("declared_fingerprint", vh, rec.split, &rec.id);
                }
            } else {
                stats.nwsp_frames_invalid += 1;
                nwsp_violations.push(NwspHygieneViolation {
                    split: rec.split,
                    record_id: rec.id.clone(),
                    turn_index: turn.turn_index,
                    wire_mode: turn.wire_mode.clone(),
                    error_code: res
                        .error_code
                        .unwrap_or_else(|| E_WIRE_MALFORMED.to_string()),
                    byte_len: res.byte_len,
                    detail: res.error_detail,
                });
            }
        }

        // Auxiliary JSON turns (Track-B EditPlan v1 / JSON audit verdicts): enforce
        // compact JSON + zero secret/path/think/markdown leakage.
        for (turn_idx, raw_json) in &rec.json_aux_turns {
            stats.aux_json_turns_checked += 1;
            let trimmed = raw_json.trim();
            let hygiene_err = if raw_json.contains("<think>")
                || raw_json.contains("</think>")
                || raw_json.contains("```")
            {
                Some("forbidden markdown fence or think tag in JSON turn".to_string())
            } else if trimmed != raw_json {
                Some("leading/trailing whitespace in JSON turn".to_string())
            } else if let Err(e) = FlexParser::parse(trimmed) {
                Some(format!("invalid JSON turn: {e}"))
            } else {
                check_text_hygiene("assistant_json", trimmed)
            };
            if let Some(detail) = hygiene_err {
                stats.nwsp_frames_invalid += 1;
                nwsp_violations.push(NwspHygieneViolation {
                    split: rec.split,
                    record_id: rec.id.clone(),
                    turn_index: *turn_idx,
                    wire_mode: "aux_json".to_string(),
                    error_code: E_WIRE_SCHEMA_VIOLATION.to_string(),
                    byte_len: raw_json.len(),
                    detail,
                });
            } else {
                stats.aux_json_turns_valid += 1;
            }
        }

        rows.push(RecordAuditRow {
            id: rec.id.clone(),
            split: rec.split,
            source_label: rec.source_label.clone(),
            category: rec.category.clone(),
            family: rec.family.clone(),
            content_sha256: rec.content_sha256.clone(),
            alpha_ssa_fingerprints: rec_alpha_fps,
            nwsp_turns_checked: rec_nwsp_checked,
            nwsp_turns_valid: rec_nwsp_valid,
            cross_split_leaked: false,
            within_split_ssa_duplicate_of: within_dup_of,
        });
    }

    // Collect every cross-split overlap across all 8 channels.
    let mut overlap_channel_counts: BTreeMap<String, usize> = OVERLAP_CHANNELS
        .iter()
        .map(|c| ((*c).to_string(), 0usize))
        .collect();
    let mut overlap_violations: Vec<OverlapViolation> = Vec::new();
    let mut leaked_records: BTreeSet<(DatasetSplit, String)> = BTreeSet::new();

    for ((channel, key), owners) in &channel_owners {
        if owners.len() <= 1 {
            continue;
        }
        let entries: Vec<(DatasetSplit, &String)> = owners.iter().map(|(s, id)| (*s, id)).collect();
        for i in 0..entries.len() {
            for j in (i + 1)..entries.len() {
                let (ls, lid) = entries[i];
                let (rs, rid) = entries[j];
                *overlap_channel_counts
                    .entry((*channel).to_string())
                    .or_insert(0) += 1;
                leaked_records.insert((ls, lid.clone()));
                leaked_records.insert((rs, rid.clone()));
                overlap_violations.push(OverlapViolation {
                    channel: (*channel).to_string(),
                    key: key.clone(),
                    left_split: ls,
                    left_record_id: lid.clone(),
                    right_split: rs,
                    right_record_id: rid.clone(),
                });
            }
        }
    }

    for row in &mut rows {
        if leaked_records.contains(&(row.split, row.id.clone())) {
            row.cross_split_leaked = true;
        }
    }

    for (split, summary) in &mut split_stats {
        summary.unique_content_sha256_count =
            split_content_sets.get(split).map_or(0, BTreeSet::len);
        summary.unique_alpha_ssa_fingerprints =
            split_alpha_sets.get(split).map_or(0, BTreeSet::len);
    }

    let split_summaries: Vec<SplitAuditSummary> = split_stats.into_values().collect();
    let zero_cross_split_overlap = overlap_violations.is_empty();
    let nwsp_hygiene_passed = nwsp_violations.is_empty();
    let passed = zero_cross_split_overlap && nwsp_hygiene_passed;
    let verdict = if passed { "PASS" } else { "FAIL_CLOSED" }.to_string();

    // Deterministic corpus fingerprint SHA-256 across all sorted rows.
    let mut fp_lines: Vec<String> = rows
        .iter()
        .map(|r| {
            format!(
                "{}|{}|{}|{}",
                r.split.name(),
                r.id,
                r.content_sha256,
                r.alpha_ssa_fingerprints.join(",")
            )
        })
        .collect();
    fp_lines.sort();
    let corpus_fingerprint_sha256 = sha256_hex(fp_lines.join("\n").as_bytes());

    let mut report = NobleSsaNwspAuditReport {
        corpus_id: spec.corpus_id.clone(),
        passed,
        verdict,
        zero_cross_split_overlap,
        nwsp_hygiene_passed,
        total_records: rows.len(),
        sources: spec.sources.clone(),
        split_summaries,
        overlap_channel_counts,
        overlap_violations,
        nwsp_violations,
        within_split_ssa_duplicates,
        rows,
        corpus_fingerprint_sha256,
        manifest_sha256: String::new(),
    };

    let unsealed = curation_manifest_body_json(&report);
    report.manifest_sha256 = sha256_hex(unsealed.as_bytes());
    Ok(report)
}

// ---------------------------------------------------------------------------
// Deterministic JSON / Markdown Serialization & Spec Round-Trip Parser
// ---------------------------------------------------------------------------

pub fn noble_ssa_nwsp_input_json(spec: &NobleSsaNwspSpec) -> String {
    let sources: Vec<String> = spec
        .sources
        .iter()
        .map(|s| {
            format!(
                "{{\"label\":{},\"split\":{},\"sha256\":{},\"record_count\":{}}}",
                quoted(&s.label),
                quoted(s.split.name()),
                quoted(&s.sha256),
                s.record_count
            )
        })
        .collect();

    let records: Vec<String> = spec
        .records
        .iter()
        .map(|r| {
            let fps: Vec<String> = r.declared_fingerprints.iter().map(|x| quoted(x)).collect();
            let prompts: Vec<String> = r.prompt_texts.iter().map(|x| quoted(x)).collect();
            let ssas: Vec<String> = r.ssa_sources.iter().map(|x| quoted(x)).collect();
            let pre_alphas: Vec<String> = r
                .precomputed_alpha_ssa_hashes
                .iter()
                .map(|x| quoted(x))
                .collect();
            let nwsp: Vec<String> = r
                .nwsp_turns
                .iter()
                .map(|t| {
                    format!(
                        "{{\"turn_index\":{},\"wire_mode\":{},\"raw_frame\":{}}}",
                        t.turn_index,
                        quoted(&t.wire_mode),
                        quoted(&t.raw_frame)
                    )
                })
                .collect();
            let aux: Vec<String> = r
                .json_aux_turns
                .iter()
                .map(|(idx, body)| format!("{{\"turn_index\":{idx},\"raw_json\":{}}}", quoted(body)))
                .collect();
            format!(
                "{{\"id\":{},\"split\":{},\"source_label\":{},\"category\":{},\"family\":{},\"scope\":{},\"plan_id\":{},\"declared_fingerprints\":[{}],\"prompt_texts\":[{}],\"ssa_sources\":[{}],\"precomputed_alpha_ssa_hashes\":[{}],\"nwsp_turns\":[{}],\"json_aux_turns\":[{}],\"content_sha256\":{}}}",
                quoted(&r.id),
                quoted(r.split.name()),
                quoted(&r.source_label),
                quoted(&r.category),
                opt_quoted(r.family.as_deref()),
                opt_quoted(r.scope.as_deref()),
                opt_quoted(r.plan_id.as_deref()),
                fps.join(","),
                prompts.join(","),
                ssas.join(","),
                pre_alphas.join(","),
                nwsp.join(","),
                aux.join(","),
                quoted(&r.content_sha256)
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"corpus_id\":{},\"sources\":[{}],\"records\":[{}]}}\n",
        quoted(NOBLE_NWSP_INPUT_SCHEMA),
        quoted(&spec.corpus_id),
        sources.join(",\n"),
        records.join(",\n")
    )
}

pub fn parse_noble_ssa_nwsp_spec_json(input: &str) -> Result<NobleSsaNwspSpec, String> {
    if input.len() > MAX_CORPUS_BYTES {
        return Err(format!(
            "spec JSON exceeds maximum bounded size ({MAX_CORPUS_BYTES} bytes)"
        ));
    }
    let mut parser = FlexParser {
        input,
        bytes: input.as_bytes(),
        pos: 0,
        nodes: 0,
        max_nodes: MAX_RECORD_JSON_NODES,
    };
    parser.skip_ws();
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!("trailing bytes in spec JSON at {}", parser.pos));
    }
    let Some(root) = val.as_obj() else {
        return Err("spec JSON root must be an object".into());
    };
    let schema = root
        .get("schema")
        .and_then(FlexJson::as_str)
        .ok_or_else(|| "missing required string field 'schema'".to_string())?;
    if schema != NOBLE_NWSP_INPUT_SCHEMA {
        return Err(format!(
            "unexpected schema {schema:?}; expected {NOBLE_NWSP_INPUT_SCHEMA:?}"
        ));
    }
    let corpus_id = root
        .get("corpus_id")
        .and_then(FlexJson::as_str)
        .ok_or_else(|| "missing required string field 'corpus_id'".to_string())?
        .to_string();

    let raw_sources = root
        .get("sources")
        .and_then(FlexJson::as_array)
        .ok_or_else(|| "missing required array field 'sources'".to_string())?;
    let mut sources = Vec::with_capacity(raw_sources.len());
    for (idx, item) in raw_sources.iter().enumerate() {
        let obj = item
            .as_obj()
            .ok_or_else(|| format!("sources[{idx}] must be an object"))?;
        let label = obj
            .get("label")
            .and_then(FlexJson::as_str)
            .ok_or_else(|| format!("sources[{idx}].label must be string"))?
            .to_string();
        let split_str = obj
            .get("split")
            .and_then(FlexJson::as_str)
            .ok_or_else(|| format!("sources[{idx}].split must be string"))?;
        let sha256 = obj
            .get("sha256")
            .and_then(FlexJson::as_str)
            .ok_or_else(|| format!("sources[{idx}].sha256 must be string"))?
            .to_string();
        let record_count = obj
            .get("record_count")
            .and_then(FlexJson::as_i64)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("sources[{idx}].record_count must be non-negative int"))?;
        sources.push(SourceFileDigest {
            label,
            split: DatasetSplit::parse(split_str)?,
            sha256,
            record_count,
        });
    }

    let raw_records = root
        .get("records")
        .and_then(FlexJson::as_array)
        .ok_or_else(|| "missing required array field 'records'".to_string())?;
    let mut records = Vec::with_capacity(raw_records.len());

    let get_str_vec =
        |obj: &BTreeMap<String, FlexJson>, key: &str| -> Result<Vec<String>, String> {
            let Some(arr) = obj.get(key).and_then(FlexJson::as_array) else {
                return Err(format!("missing required array field {key:?}"));
            };
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item
                    .as_str()
                    .ok_or_else(|| format!("array {key:?} must contain strings"))?;
                out.push(s.to_string());
            }
            Ok(out)
        };

    for (idx, item) in raw_records.iter().enumerate() {
        let obj = item
            .as_obj()
            .ok_or_else(|| format!("records[{idx}] must be an object"))?;
        let id = obj
            .get("id")
            .and_then(FlexJson::as_str)
            .ok_or_else(|| format!("records[{idx}].id must be string"))?
            .to_string();
        let split = DatasetSplit::parse(
            obj.get("split")
                .and_then(FlexJson::as_str)
                .ok_or_else(|| format!("records[{idx}].split must be string"))?,
        )?;
        let source_label = obj
            .get("source_label")
            .and_then(FlexJson::as_str)
            .ok_or_else(|| format!("records[{idx}].source_label must be string"))?
            .to_string();
        let category = obj
            .get("category")
            .and_then(FlexJson::as_str)
            .ok_or_else(|| format!("records[{idx}].category must be string"))?
            .to_string();
        let family = match obj.get("family") {
            None | Some(FlexJson::Null) => None,
            Some(FlexJson::String(s)) => Some(s.clone()),
            _ => return Err(format!("records[{idx}].family must be string or null")),
        };
        let scope = match obj.get("scope") {
            None | Some(FlexJson::Null) => None,
            Some(FlexJson::String(s)) => Some(s.clone()),
            _ => return Err(format!("records[{idx}].scope must be string or null")),
        };
        let plan_id = match obj.get("plan_id") {
            None | Some(FlexJson::Null) => None,
            Some(FlexJson::String(s)) => Some(s.clone()),
            _ => return Err(format!("records[{idx}].plan_id must be string or null")),
        };
        let content_sha256 = obj
            .get("content_sha256")
            .and_then(FlexJson::as_str)
            .ok_or_else(|| format!("records[{idx}].content_sha256 must be string"))?
            .to_string();

        let nwsp_arr = obj
            .get("nwsp_turns")
            .and_then(FlexJson::as_array)
            .ok_or_else(|| format!("records[{idx}].nwsp_turns must be array"))?;
        let mut nwsp_turns = Vec::with_capacity(nwsp_arr.len());
        for tval in nwsp_arr {
            let tobj = tval
                .as_obj()
                .ok_or_else(|| format!("records[{idx}].nwsp_turns element must be object"))?;
            let turn_index = tobj
                .get("turn_index")
                .and_then(FlexJson::as_i64)
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| format!("records[{idx}].nwsp_turns.turn_index invalid"))?;
            let wire_mode = tobj
                .get("wire_mode")
                .and_then(FlexJson::as_str)
                .ok_or_else(|| format!("records[{idx}].nwsp_turns.wire_mode invalid"))?
                .to_string();
            let raw_frame = tobj
                .get("raw_frame")
                .and_then(FlexJson::as_str)
                .ok_or_else(|| format!("records[{idx}].nwsp_turns.raw_frame invalid"))?
                .to_string();
            nwsp_turns.push(NwspTurnCandidate {
                turn_index,
                wire_mode,
                raw_frame,
            });
        }

        let aux_arr = obj
            .get("json_aux_turns")
            .and_then(FlexJson::as_array)
            .ok_or_else(|| format!("records[{idx}].json_aux_turns must be array"))?;
        let mut json_aux_turns = Vec::with_capacity(aux_arr.len());
        for aval in aux_arr {
            let aobj = aval
                .as_obj()
                .ok_or_else(|| format!("records[{idx}].json_aux_turns element must be object"))?;
            let turn_index = aobj
                .get("turn_index")
                .and_then(FlexJson::as_i64)
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| format!("records[{idx}].json_aux_turns.turn_index invalid"))?;
            let raw_json = aobj
                .get("raw_json")
                .and_then(FlexJson::as_str)
                .ok_or_else(|| format!("records[{idx}].json_aux_turns.raw_json invalid"))?
                .to_string();
            json_aux_turns.push((turn_index, raw_json));
        }

        records.push(CurationRecord {
            id,
            split,
            source_label,
            category,
            family,
            scope,
            plan_id,
            declared_fingerprints: get_str_vec(obj, "declared_fingerprints")?,
            prompt_texts: get_str_vec(obj, "prompt_texts")?,
            ssa_sources: get_str_vec(obj, "ssa_sources")?,
            precomputed_alpha_ssa_hashes: get_str_vec(obj, "precomputed_alpha_ssa_hashes")?,
            nwsp_turns,
            json_aux_turns,
            content_sha256,
        });
    }

    Ok(NobleSsaNwspSpec {
        corpus_id,
        sources,
        records,
    })
}

fn format_split_summaries_json(summaries: &[SplitAuditSummary]) -> String {
    let items: Vec<String> = summaries
        .iter()
        .map(|s| {
            format!(
                "{{\"split\":{},\"record_count\":{},\"unique_content_sha256_count\":{},\"ssa_functions_extracted\":{},\"ssa_valid_count\":{},\"ssa_buggy_repair_count\":{},\"unique_alpha_ssa_fingerprints\":{},\"within_split_alpha_ssa_duplicates\":{},\"nwsp_frames_checked\":{},\"nwsp_frames_valid\":{},\"nwsp_frames_invalid\":{},\"nwsp_max_json_bytes\":{},\"nwsp_max_u1_bytes\":{},\"aux_json_turns_checked\":{},\"aux_json_turns_valid\":{}}}",
                quoted(s.split.name()),
                s.record_count,
                s.unique_content_sha256_count,
                s.ssa_functions_extracted,
                s.ssa_valid_count,
                s.ssa_buggy_repair_count,
                s.unique_alpha_ssa_fingerprints,
                s.within_split_alpha_ssa_duplicates,
                s.nwsp_frames_checked,
                s.nwsp_frames_valid,
                s.nwsp_frames_invalid,
                s.nwsp_max_json_bytes,
                s.nwsp_max_u1_bytes,
                s.aux_json_turns_checked,
                s.aux_json_turns_valid
            )
        })
        .collect();
    format!("[{}]", items.join(",\n"))
}

fn format_overlap_violations_json(violations: &[OverlapViolation]) -> String {
    let items: Vec<String> = violations
        .iter()
        .map(|v| {
            format!(
                "{{\"channel\":{},\"key\":{},\"left_split\":{},\"left_record_id\":{},\"right_split\":{},\"right_record_id\":{}}}",
                quoted(&v.channel),
                quoted(&v.key),
                quoted(v.left_split.name()),
                quoted(&v.left_record_id),
                quoted(v.right_split.name()),
                quoted(&v.right_record_id)
            )
        })
        .collect();
    format!("[{}]", items.join(",\n"))
}

fn format_nwsp_violations_json(violations: &[NwspHygieneViolation]) -> String {
    let items: Vec<String> = violations
        .iter()
        .map(|v| {
            format!(
                "{{\"split\":{},\"record_id\":{},\"turn_index\":{},\"wire_mode\":{},\"error_code\":{},\"byte_len\":{},\"detail\":{}}}",
                quoted(v.split.name()),
                quoted(&v.record_id),
                v.turn_index,
                quoted(&v.wire_mode),
                quoted(&v.error_code),
                v.byte_len,
                quoted(&v.detail)
            )
        })
        .collect();
    format!("[{}]", items.join(",\n"))
}

fn format_within_dups_json(dups: &[WithinSplitSsaDuplicate]) -> String {
    let items: Vec<String> = dups
        .iter()
        .map(|d| {
            format!(
                "{{\"split\":{},\"canonical_record_id\":{},\"duplicate_record_id\":{},\"alpha_ssa_sha256\":{}}}",
                quoted(d.split.name()),
                quoted(&d.canonical_record_id),
                quoted(&d.duplicate_record_id),
                quoted(&d.alpha_ssa_sha256)
            )
        })
        .collect();
    format!("[{}]", items.join(",\n"))
}

fn format_channel_counts_json(counts: &BTreeMap<String, usize>) -> String {
    let entries: Vec<String> = counts
        .iter()
        .map(|(k, v)| format!("{}:{v}", quoted(k)))
        .collect();
    format!("{{{}}}", entries.join(","))
}

fn format_sources_json(sources: &[SourceFileDigest]) -> String {
    let items: Vec<String> = sources
        .iter()
        .map(|s| {
            format!(
                "{{\"label\":{},\"split\":{},\"sha256\":{},\"record_count\":{}}}",
                quoted(&s.label),
                quoted(s.split.name()),
                quoted(&s.sha256),
                s.record_count
            )
        })
        .collect();
    format!("[{}]", items.join(",\n"))
}

fn curation_manifest_body_json(report: &NobleSsaNwspAuditReport) -> String {
    format!(
        "{{\"schema\":{},\"package_version\":{},\"corpus_id\":{},\"verdict\":{},\"passed\":{},\"zero_cross_split_overlap\":{},\"cross_split_overlap_count\":{},\"nwsp_hygiene_passed\":{},\"nwsp_hygiene_violation_count\":{},\"total_records\":{},\"sources\":{},\"split_summaries\":{},\"overlap_channel_counts\":{},\"overlap_violations\":{},\"nwsp_violations\":{},\"within_split_ssa_duplicates\":{},\"corpus_fingerprint_sha256\":{}}}",
        quoted(NOBLE_NWSP_MANIFEST_SCHEMA),
        quoted(env!("CARGO_PKG_VERSION")),
        quoted(&report.corpus_id),
        quoted(&report.verdict),
        report.passed,
        report.zero_cross_split_overlap,
        report.overlap_violations.len(),
        report.nwsp_hygiene_passed,
        report.nwsp_violations.len(),
        report.total_records,
        format_sources_json(&report.sources),
        format_split_summaries_json(&report.split_summaries),
        format_channel_counts_json(&report.overlap_channel_counts),
        format_overlap_violations_json(&report.overlap_violations),
        format_nwsp_violations_json(&report.nwsp_violations),
        format_within_dups_json(&report.within_split_ssa_duplicates),
        quoted(&report.corpus_fingerprint_sha256)
    )
}

/// Emits the deterministic SHA-256-sealed `curation_manifest.json`.
pub fn noble_ssa_nwsp_curation_manifest_json(report: &NobleSsaNwspAuditReport) -> String {
    let body = curation_manifest_body_json(report);
    let prefix = body.strip_suffix('}').unwrap_or(&body);
    format!(
        "{prefix},\"manifest_sha256\":{}}}\n",
        quoted(&report.manifest_sha256)
    )
}

/// Emits `results.json` preserving every candidate row and full audit accounting.
pub fn noble_ssa_nwsp_results_json(report: &NobleSsaNwspAuditReport) -> String {
    let rows: Vec<String> = report
        .rows
        .iter()
        .map(|r| {
            let alphas: Vec<String> = r.alpha_ssa_fingerprints.iter().map(|h| quoted(h)).collect();
            format!(
                "{{\"id\":{},\"split\":{},\"source_label\":{},\"category\":{},\"family\":{},\"content_sha256\":{},\"alpha_ssa_fingerprints\":[{}],\"nwsp_turns_checked\":{},\"nwsp_turns_valid\":{},\"cross_split_leaked\":{},\"within_split_ssa_duplicate_of\":{}}}",
                quoted(&r.id),
                quoted(r.split.name()),
                quoted(&r.source_label),
                quoted(&r.category),
                opt_quoted(r.family.as_deref()),
                quoted(&r.content_sha256),
                alphas.join(","),
                r.nwsp_turns_checked,
                r.nwsp_turns_valid,
                r.cross_split_leaked,
                opt_quoted(r.within_split_ssa_duplicate_of.as_deref())
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"package_version\":{},\"corpus_id\":{},\"verdict\":{},\"passed\":{},\"zero_cross_split_overlap\":{},\"cross_split_overlap_count\":{},\"nwsp_hygiene_passed\":{},\"nwsp_hygiene_violation_count\":{},\"total_records\":{},\"sources\":{},\"split_summaries\":{},\"overlap_channel_counts\":{},\"overlap_violations\":{},\"nwsp_violations\":{},\"within_split_ssa_duplicates\":{},\"corpus_fingerprint_sha256\":{},\"manifest_sha256\":{},\"rows\":[{}]}}\n",
        quoted(NOBLE_NWSP_REPORT_SCHEMA),
        quoted(env!("CARGO_PKG_VERSION")),
        quoted(&report.corpus_id),
        quoted(&report.verdict),
        report.passed,
        report.zero_cross_split_overlap,
        report.overlap_violations.len(),
        report.nwsp_hygiene_passed,
        report.nwsp_violations.len(),
        report.total_records,
        format_sources_json(&report.sources),
        format_split_summaries_json(&report.split_summaries),
        format_channel_counts_json(&report.overlap_channel_counts),
        format_overlap_violations_json(&report.overlap_violations),
        format_nwsp_violations_json(&report.nwsp_violations),
        format_within_dups_json(&report.within_split_ssa_duplicates),
        quoted(&report.corpus_fingerprint_sha256),
        quoted(&report.manifest_sha256),
        rows.join(",\n")
    )
}

pub fn noble_ssa_nwsp_summary_markdown(report: &NobleSsaNwspAuditReport) -> String {
    let mut text = format!(
        "# Data Lab `noble-ssa/0` + `NWSP-1` Curation & Overlap Custody Report\n\n- **Corpus ID:** `{}`\n- **Verdict:** `{}` (`passed = {}`)\n- **Cross-Split Overlap Violations:** `{}` (`zero_cross_split_overlap = {}`)\n- **NWSP-1 Wire Hygiene Violations:** `{}` (`nwsp_hygiene_passed = {}`)\n- **Total Records Audited:** `{}`\n- **Corpus Fingerprint SHA-256:** `{}`\n- **Sealed Manifest SHA-256:** `{}`\n\n| Split | Records | Unique Content SHA-256 | SSA Extracted | Unique Alpha-SSA | Within-Split SSA Dups | NWSP-1 Valid/Checked | Max JSON / U1 Bytes |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
        report.corpus_id,
        report.verdict,
        report.passed,
        report.overlap_violations.len(),
        report.zero_cross_split_overlap,
        report.nwsp_violations.len(),
        report.nwsp_hygiene_passed,
        report.total_records,
        report.corpus_fingerprint_sha256,
        report.manifest_sha256,
    );
    for s in &report.split_summaries {
        let _ = writeln!(
            text,
            "| {} | {} | {} | {} | {} | {} | {}/{} | {} B / {} B |",
            s.split.name(),
            s.record_count,
            s.unique_content_sha256_count,
            s.ssa_functions_extracted,
            s.unique_alpha_ssa_fingerprints,
            s.within_split_alpha_ssa_duplicates,
            s.nwsp_frames_valid,
            s.nwsp_frames_checked,
            s.nwsp_max_json_bytes,
            s.nwsp_max_u1_bytes
        );
    }
    if !report.overlap_violations.is_empty() {
        text.push_str("\n## Cross-Split Overlap Violations (FAIL-CLOSED)\n\n");
        for v in &report.overlap_violations {
            let _ = writeln!(
                text,
                "- `{}` collision on `{}` between `{}:{}` and `{}:{}`",
                v.channel,
                v.key,
                v.left_split.name(),
                v.left_record_id,
                v.right_split.name(),
                v.right_record_id
            );
        }
    }
    if !report.nwsp_violations.is_empty() {
        text.push_str("\n## NWSP-1 Hygiene Violations (FAIL-CLOSED)\n\n");
        for v in &report.nwsp_violations {
            let _ = writeln!(
                text,
                "- `{}:{}` turn `{}` (`{}`): `{}` ({} B) — {}",
                v.split.name(),
                v.record_id,
                v.turn_index,
                v.wire_mode,
                v.error_code,
                v.byte_len,
                v.detail
            );
        }
    }
    text
}

/// Built-in deterministic clean fixture for `data-lab curate-noble-ssa-nwsp --out NEW_DIR`.
pub fn default_noble_ssa_nwsp_spec() -> NobleSsaNwspSpec {
    let dev_jsonl = concat!(
        r#"{"id":"dev-ssa-000","split":"DEV_BOOTSTRAP","category":"multi_hop_ssa_repair","family":"ssa_noncomm_sub_order","scope":"dev_ssa/sub_00.nssa","wire_mode":"json_256","content_fingerprint":"1111111111111111111111111111111111111111111111111111111111111111","messages":[{"role":"user","content":"Repair:\nfn dev_sub_00(%a: i64, %b: i64, %c: i64) -> i64 {\n  %t0 = i64.mul %a, 3\n  %t1 = i64.add %t0, %b\n  %out = i64.sub %c, %t1\n  ret %out\n}"},{"role":"assistant","content":"{\"v\":1,\"op\":\"DIAG\",\"role\":\"verifier\",\"task\":\"dev-ssa-000\",\"err\":\"E_SSA_PUBLIC_FAIL\",\"test_idx\":0,\"cause\":\"bv64_mismatch\",\"summary\":\"sub order reversed\"}"}]}"#,
        "\n",
        r#"{"id":"dev-u1-000","split":"DEV_BOOTSTRAP","category":"u1_strict_64b_ssa_repair","family":"ssa_xor_affine_mix","scope":"dev_ssa/xor_00.nssa","wire_mode":"u1_64","content_fingerprint":"2222222222222222222222222222222222222222222222222222222222222222","messages":[{"role":"user","content":"Repair U1:\nfn dev_xor_00(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.mul %a, 5\n  %out = i64.or %t0, %b\n  ret %out\n}"},{"role":"assistant","content":"op=VERDICT r=co t=dev-u1-000 d=PROMOTE rs=SSA_128VEC_PASS"}]}"#,
        "\n"
    );
    let eval_jsonl = concat!(
        r#"{"id":"eval-ssa-000","split":"EVAL_SWARM","category":"eval_ssa_repair_json256","family":"eval_unsigned_clamp_sel","scope":"eval_ssa/clamp_00.nssa","wire_mode":"json_256","content_fingerprint":"3333333333333333333333333333333333333333333333333333333333333333","prompt":"EVAL eval-ssa-000: repair unsigned clamp select","initial_ssa":"fn eval_clamp_00(%a: i64, %b: i64, %c: i64) -> i64 {\n  %cmp = i64.lt %a, %b\n  %t0 = i64.xor %a, 13\n  %out = i64.select %cmp, %t0, %c\n  ret %out\n}\n"}"#,
        "\n"
    );
    let lockbox_json = r#"{"tasks":[{"id":"lb-ssa-000","family":"lockbox_poly_fold","scope":"lockbox/poly_00.nssa","content_fingerprint":"4444444444444444444444444444444444444444444444444444444444444444","initial_ssa":"fn lb_poly_00(%x: i64, %y: i64) -> i64 {\n  %k0 = i64.shl %x, 2\n  %out = i64.xor %k0, %y\n  ret %out\n}\n"}]}"#;

    let (d_dig, mut d_rec) =
        ingest_dataset_text("fixture_dev_bootstrap.jsonl", DatasetSplit::Dev, dev_jsonl)
            .expect("valid dev fixture");
    let (e_dig, e_rec) =
        ingest_dataset_text("fixture_eval_swarm.jsonl", DatasetSplit::Eval, eval_jsonl)
            .expect("valid eval fixture");
    let (l_dig, l_rec) =
        ingest_dataset_text("fixture_lockbox.json", DatasetSplit::Lockbox, lockbox_json)
            .expect("valid lockbox fixture");

    d_rec.extend(e_rec);
    d_rec.extend(l_rec);

    NobleSsaNwspSpec {
        corpus_id: "noble-ssa-nwsp1-fixture-v1".to_string(),
        sources: vec![d_dig, e_dig, l_dig],
        records: d_rec,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alpha_normalization_erases_fn_and_register_names() {
        let a = "\
fn dev_affine_00(%a: i64, %b: i64, %c: i64) -> i64 {
  %t0 = i64.mul %a, 5
  %t1 = i64.add %t0, %b
  %out = i64.sub %t1, %c
  ret %out
}
";
        let b = "\
fn eval_renamed_secret(%x: i64, %y: i64, %z: i64) -> i64 {
  %r99 = i64.mul %x, 0x5
  %tmp = i64.add %r99, %y
  %res = i64.sub %tmp, %z
  ret %res
}
";
        let fa = alpha_normalize_noble_ssa(a).unwrap();
        let fb = alpha_normalize_noble_ssa(b).unwrap();
        assert!(fa.ssa_valid);
        assert!(fb.ssa_valid);
        assert_eq!(fa.canonical_source, fb.canonical_source);
        assert_eq!(fa.alpha_sha256, fb.alpha_sha256);
        assert_eq!(
            fa.canonical_source,
            "fn _(%p0: i64, %p1: i64, %p2: i64) -> i64 {\n  %v0 = i64.mul %p0, 5\n  %v1 = i64.add %v0, %p1\n  %v2 = i64.sub %v1, %p2\n  ret %v2\n}\n"
        );
    }

    #[test]
    fn alpha_normalization_catches_renamed_redef_and_undef_bugs() {
        let redef_a = "fn f1(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.add %a, 3\n  %t0 = i64.mul %t0, %b\n  ret %t0\n}";
        let redef_b = "fn f2(%x: i64, %y: i64) -> i64 {\n  %q = i64.add %x, 3\n  %q = i64.mul %q, %y\n  ret %q\n}";
        let fa = alpha_normalize_noble_ssa(redef_a).unwrap();
        let fb = alpha_normalize_noble_ssa(redef_b).unwrap();
        assert!(!fa.ssa_valid);
        assert_eq!(fa.ssa_error.as_deref(), Some(E_SSA_REDEF));
        assert_eq!(fa.alpha_sha256, fb.alpha_sha256);

        let undef_a = "fn g1(%a: i64) -> i64 {\n  %out = i64.add %t9, 7\n  ret %out\n}";
        let undef_b = "fn g2(%z: i64) -> i64 {\n  %res = i64.add %missing, 7\n  ret %res\n}";
        let ga = alpha_normalize_noble_ssa(undef_a).unwrap();
        let gb = alpha_normalize_noble_ssa(undef_b).unwrap();
        assert!(!ga.ssa_valid);
        assert_eq!(ga.ssa_error.as_deref(), Some(E_SSA_UNDEF_VAR));
        assert_eq!(ga.alpha_sha256, gb.alpha_sha256);
    }

    #[test]
    fn nwsp1_firewall_enforces_exact_error_codes() {
        let ok_json =
            r#"{"v":1,"op":"CLAIM","role":"scout","task":"t0","scope":"dev/a.nssa","nonce":"n1"}"#;
        assert!(validate_nwsp1_frame(ok_json, 256, false, false).ok);

        let ok_u1 = "op=VERDICT r=co t=eu00 d=PROMOTE rs=SSA_128VEC_PASS";
        assert!(validate_nwsp1_frame(ok_u1, 64, true, true).ok);

        let oversized = format!(
            r#"{{"v":1,"op":"DIAG","role":"scout","task":"t0","err":"E_SSA_PARSE","test_idx":0,"cause":"big","summary":"{}"}}"#,
            "Z".repeat(220)
        );
        assert_eq!(
            validate_nwsp1_frame(&oversized, 256, false, false)
                .error_code
                .as_deref(),
            Some(E_WIRE_OVERSIZED)
        );

        let bad_op =
            r#"{"v":1,"op":"DROP_TABLE","role":"scout","task":"t0","scope":"a","nonce":"1"}"#;
        assert_eq!(
            validate_nwsp1_frame(bad_op, 256, false, false)
                .error_code
                .as_deref(),
            Some(E_WIRE_BAD_OP)
        );

        let secret_leak = r#"{"v":1,"op":"DIAG","role":"scout","task":"t0","err":"E_SSA_PARSE","test_idx":0,"cause":"leak","summary":"path /home/user/key"}"#;
        assert_eq!(
            validate_nwsp1_frame(secret_leak, 256, false, false)
                .error_code
                .as_deref(),
            Some(E_WIRE_SCHEMA_VIOLATION)
        );

        let think_leak = r#"<think>hi</think>{"v":1,"op":"CLAIM","role":"scout","task":"t0","scope":"a","nonce":"1"}"#;
        assert_eq!(
            validate_nwsp1_frame(think_leak, 256, false, false)
                .error_code
                .as_deref(),
            Some(E_WIRE_MALFORMED)
        );
    }

    #[test]
    fn renamed_ssa_leak_across_dev_and_lockbox_fails_closed() {
        let dev = r#"{"id":"dev-1","family":"fam_dev","scope":"dev/f.nssa","initial_ssa":"fn dev_f(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.mul %a, 7\n  %out = i64.xor %t0, %b\n  ret %out\n}"}"#;
        let lockbox = r#"{"id":"lb-1","family":"fam_lb","scope":"lb/g.nssa","initial_ssa":"fn lb_g(%x: i64, %y: i64) -> i64 {\n  %r42 = i64.mul %x, 7\n  %res = i64.xor %r42, %y\n  ret %res\n}"}"#;
        let (d_dig, mut recs) = ingest_dataset_text("dev.jsonl", DatasetSplit::Dev, dev).unwrap();
        let (l_dig, l_recs) =
            ingest_dataset_text("lockbox.jsonl", DatasetSplit::Lockbox, lockbox).unwrap();
        recs.extend(l_recs);

        let report = audit_noble_ssa_nwsp(&NobleSsaNwspSpec {
            corpus_id: "leak-test".into(),
            sources: vec![d_dig, l_dig],
            records: recs,
        })
        .unwrap();

        assert!(!report.passed);
        assert_eq!(report.verdict, "FAIL_CLOSED");
        assert!(!report.zero_cross_split_overlap);
        assert_eq!(
            report.overlap_channel_counts.get("alpha_ssa_sha256"),
            Some(&1)
        );
        assert_eq!(report.overlap_violations.len(), 1);
        assert_eq!(report.overlap_violations[0].left_record_id, "dev-1");
        assert_eq!(report.overlap_violations[0].right_record_id, "lb-1");
    }
}
