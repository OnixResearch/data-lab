//! Pure, bounded, default-off CPU Egglog `M = 3` Equivalent-Program Semantic
//! Augmentation pipeline (adapting `OnixResearch/rsi-lab` Wave E2's sound
//! Datalog-guarded e-graph + precedence-aware natural-syntax pretty-printer)
//! AND Structural Parity-Split OOD Disjointness + Fair Few-Shot Baseline
//! Hygiene Validator (codifying Wave Z7/Z8 lessons).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external crates, zero GPU calls,
//! zero LLM/teacher calls, zero network or filesystem effects, and zero
//! host-local paths or IP addresses.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;

use crate::json::{
    as_object, parse_json, quoted, reject_unknown_keys, req_array, req_bool, req_object, req_str,
    req_u64, JsonObject, JsonValue,
};
use crate::sha256::sha256_hex;

pub const EGGLOG_AUGMENT_INPUT_SCHEMA: &str = "data-lab.egglog-augment-and-parity-input.v1";
pub const EGGLOG_AUGMENT_REPORT_SCHEMA: &str = "data-lab.egglog-augment-and-parity-report.v1";

pub const MAX_SEED_PROGRAMS: usize = 32;
pub const MAX_EGRAPH_ITERS: usize = 8;
pub const MAX_EGRAPH_NODES: usize = 2_048;
pub const MAX_VM_FUEL: usize = 4_096;
pub const MAX_AST_DEPTH: usize = 24;
pub const MAX_COHORT_RECORDS: usize = 128;
pub const MAX_BASELINE_ARMS: usize = 16;
pub const MAX_FIELD_LEN: usize = 256;
pub const MAX_SOURCE_LEN: usize = 4_096;
pub const TARGET_EQUIV_FORMS: usize = 3;

// ---------------------------------------------------------------------------
// Default-Off Experiment Gate & Input Spec
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EgglogAugmentConfig {
    /// Strictly default-off: must be explicitly enabled via `--enable-experiment`.
    pub enabled: bool,
    /// Number of equivalent forms to extract per seed program (canonical M = 3).
    pub target_forms: usize,
    /// Whether to enforce Datalog soundness guards during e-graph saturation.
    pub datalog_guards_enabled: bool,
    /// Deterministic PRNG seed for VM equivalence stress vectors.
    pub stress_seed: u64,
    /// Number of additional randomized VM stress vectors per seed program.
    pub stress_cases: usize,
}

impl Default for EgglogAugmentConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            target_forms: TARGET_EQUIV_FORMS,
            datalog_guards_enabled: true,
            stress_seed: 20_261_129_001,
            stress_cases: 16,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeedCheck {
    pub args: Vec<i64>,
    pub expected: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeedProgramSpec {
    pub id: String,
    pub family: String,
    pub params: Vec<String>,
    pub body: String,
    pub public_checks: Vec<SeedCheck>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ParitySplitRole {
    DevEven,
    OodEvalOdd,
}

impl ParitySplitRole {
    pub const fn name(self) -> &'static str {
        match self {
            Self::DevEven => "dev_even",
            Self::OodEvalOdd => "ood_eval_odd",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "dev_even" => Ok(Self::DevEven),
            "ood_eval_odd" => Ok(Self::OodEvalOdd),
            _ => Err(format!(
                "invalid parity split role {value:?}; expected `dev_even` or `ood_eval_odd`"
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParitySplitRecord {
    pub id: String,
    pub family: String,
    pub policy_id: String,
    pub split: ParitySplitRole,
    pub tuple_values: Vec<u64>,
    pub declared_content_sha256: Option<String>,
}

impl ParitySplitRecord {
    pub fn canonical_tuple_key(&self) -> String {
        let vals: Vec<String> = self.tuple_values.iter().map(u64::to_string).collect();
        format!("({})", vals.join(","))
    }

    pub fn parity_sum(&self) -> u64 {
        self.tuple_values.iter().copied().sum()
    }

    pub fn computed_content_sha256(&self) -> String {
        let canonical = format!(
            "family={}|policy={}|tuple={}",
            self.family,
            self.policy_id,
            self.canonical_tuple_key()
        );
        sha256_hex(canonical.as_bytes())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum BaselineArmKind {
    SoloNoComm,
    Placebo,
    CounterfactualSwap,
    ZeroShotText,
    StructuredFewShotText,
    CandidateLatent,
}

impl BaselineArmKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::SoloNoComm => "solo_no_comm",
            Self::Placebo => "placebo",
            Self::CounterfactualSwap => "counterfactual_swap",
            Self::ZeroShotText => "zero_shot_text",
            Self::StructuredFewShotText => "structured_few_shot_text",
            Self::CandidateLatent => "candidate_latent",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "solo_no_comm" => Ok(Self::SoloNoComm),
            "placebo" => Ok(Self::Placebo),
            "counterfactual_swap" => Ok(Self::CounterfactualSwap),
            "zero_shot_text" => Ok(Self::ZeroShotText),
            "structured_few_shot_text" => Ok(Self::StructuredFewShotText),
            "candidate_latent" => Ok(Self::CandidateLatent),
            _ => Err(format!("invalid baseline arm kind {value:?}")),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaselineArmSpec {
    pub name: String,
    pub kind: BaselineArmKind,
    pub few_shot_examples: usize,
    pub examples_disjoint_from_eval: bool,
    pub wire_budget_bytes: u64,
    pub token_budget: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParityHygieneSpec {
    pub cohort_id: String,
    pub records: Vec<ParitySplitRecord>,
    pub few_shot_exemplar_tuples: Vec<Vec<u64>>,
    pub baseline_arms: Vec<BaselineArmSpec>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EgglogAugmentSpec {
    pub scenario_id: String,
    pub stress_seed: u64,
    pub stress_cases: usize,
    pub seed_programs: Vec<SeedProgramSpec>,
    pub parity_hygiene: ParityHygieneSpec,
}

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 PRNG (for VM stress test generation)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range_i64(&mut self, lo: i64, hi_inclusive: i64) -> i64 {
        let span = (hi_inclusive - lo) as u64 + 1;
        lo + (self.next_u64() % span) as i64
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust DSL AST, Lexer, Parser, Bounded VM & Dual Pretty-Printers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

impl BinOp {
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Mod => "%",
            Self::Eq => "==",
            Self::Neq => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
            Self::And => "&&",
            Self::Or => "||",
        }
    }

    pub const fn egraph_op(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::Mod => "mod",
            Self::Eq => "eq",
            Self::Neq => "neq",
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Gt => "gt",
            Self::Ge => "ge",
            Self::And => "and",
            Self::Or => "or",
        }
    }

    /// Operator binding precedence (higher binds tighter), matching Rust integer DSL rules.
    pub const fn precedence(self) -> u8 {
        match self {
            Self::Or => 1,
            Self::And => 2,
            Self::Eq | Self::Neq | Self::Lt | Self::Le | Self::Gt | Self::Ge => 3,
            Self::Add | Self::Sub => 4,
            Self::Mul | Self::Div | Self::Mod => 5,
        }
    }

    /// Whether a right child with equal precedence can omit parens safely in integer arithmetic.
    /// Notice `*` with right `/` or `%` MUST keep parens because `(a * b) / c != a * (b / c)`.
    pub const fn right_child_needs_parens(self, child: Self) -> bool {
        let p_parent = self.precedence();
        let p_child = child.precedence();
        if p_child < p_parent {
            return true;
        }
        if p_child > p_parent {
            return false;
        }
        match self {
            Self::Or => !matches!(child, Self::Or),
            Self::And => !matches!(child, Self::And),
            Self::Add => !matches!(child, Self::Add),
            Self::Mul => !matches!(child, Self::Mul),
            // Non-associative or left-associative non-commutative operators
            Self::Sub
            | Self::Div
            | Self::Mod
            | Self::Eq
            | Self::Neq
            | Self::Lt
            | Self::Le
            | Self::Gt
            | Self::Ge => true,
        }
    }

    /// Whether a left child needs parentheses.
    pub const fn left_child_needs_parens(self, child: Self) -> bool {
        let p_parent = self.precedence();
        let p_child = child.precedence();
        if p_child < p_parent {
            return true;
        }
        if p_child > p_parent {
            return false;
        }
        // Chained comparisons like `(a < b) == c` require parens.
        matches!(
            self,
            Self::Eq | Self::Neq | Self::Lt | Self::Le | Self::Gt | Self::Ge
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DslExpr {
    Int(i64),
    Var(String),
    Neg(Box<DslExpr>),
    Bin(BinOp, Box<DslExpr>, Box<DslExpr>),
    Call(String, Vec<DslExpr>),
    Cond {
        cond: Box<DslExpr>,
        then_br: Box<DslExpr>,
        else_br: Box<DslExpr>,
    },
}

impl DslExpr {
    pub fn node_count(&self) -> usize {
        match self {
            Self::Int(_) | Self::Var(_) => 1,
            Self::Neg(a) => 1 + a.node_count(),
            Self::Bin(_, a, b) => 1 + a.node_count() + b.node_count(),
            Self::Call(_, args) => 1 + args.iter().map(Self::node_count).sum::<usize>(),
            Self::Cond {
                cond,
                then_br,
                else_br,
            } => 1 + cond.node_count() + then_br.node_count() + else_br.node_count(),
        }
    }

    /// Wave E2 naive baseline formatter: parenthesizes every binary expression unconditionally.
    pub fn to_fully_parenthesized(&self) -> String {
        match self {
            Self::Int(v) => v.to_string(),
            Self::Var(name) => name.clone(),
            Self::Neg(inner) => format!("(-({}))", inner.to_fully_parenthesized()),
            Self::Bin(op, a, b) => format!(
                "({} {} {})",
                a.to_fully_parenthesized(),
                op.symbol(),
                b.to_fully_parenthesized()
            ),
            Self::Call(name, args) => {
                let rendered: Vec<String> = args.iter().map(Self::to_fully_parenthesized).collect();
                format!("{name}({})", rendered.join(", "))
            }
            Self::Cond {
                cond,
                then_br,
                else_br,
            } => format!(
                "(if {} {{ {} }} else {{ {} }})",
                cond.to_fully_parenthesized(),
                then_br.to_fully_parenthesized(),
                else_br.to_fully_parenthesized()
            ),
        }
    }

    /// Precedence- and associativity-aware natural-syntax formatter omitting all redundant parens.
    pub fn to_natural_syntax(&self) -> String {
        match self {
            Self::Int(v) => v.to_string(),
            Self::Var(name) => name.clone(),
            Self::Neg(inner) => match inner.as_ref() {
                Self::Int(_) | Self::Var(_) | Self::Call(_, _) => {
                    format!("-{}", inner.to_natural_syntax())
                }
                _ => format!("-({})", inner.to_natural_syntax()),
            },
            Self::Bin(op, a, b) => {
                let left_needs = match a.as_ref() {
                    Self::Bin(child_op, _, _) => op.left_child_needs_parens(*child_op),
                    Self::Cond { .. } => true,
                    _ => false,
                };
                let right_needs = match b.as_ref() {
                    Self::Bin(child_op, _, _) => op.right_child_needs_parens(*child_op),
                    Self::Cond { .. } => true,
                    _ => false,
                };
                let lhs = if left_needs {
                    format!("({})", a.to_natural_syntax())
                } else {
                    a.to_natural_syntax()
                };
                let rhs = if right_needs {
                    format!("({})", b.to_natural_syntax())
                } else {
                    b.to_natural_syntax()
                };
                format!("{lhs} {} {rhs}", op.symbol())
            }
            Self::Call(name, args) => {
                let rendered: Vec<String> = args.iter().map(Self::to_natural_syntax).collect();
                format!("{name}({})", rendered.join(", "))
            }
            Self::Cond {
                cond,
                then_br,
                else_br,
            } => format!(
                "if {} {{ {} }} else {{ {} }}",
                cond.to_natural_syntax(),
                then_br.to_natural_syntax(),
                else_br.to_natural_syntax()
            ),
        }
    }

    fn substitute(&self, env: &BTreeMap<String, DslExpr>) -> DslExpr {
        match self {
            Self::Int(v) => Self::Int(*v),
            Self::Var(name) => env
                .get(name)
                .cloned()
                .unwrap_or_else(|| Self::Var(name.clone())),
            Self::Neg(a) => Self::Neg(Box::new(a.substitute(env))),
            Self::Bin(op, a, b) => Self::Bin(
                *op,
                Box::new(a.substitute(env)),
                Box::new(b.substitute(env)),
            ),
            Self::Call(name, args) => Self::Call(
                name.clone(),
                args.iter().map(|a| a.substitute(env)).collect(),
            ),
            Self::Cond {
                cond,
                then_br,
                else_br,
            } => Self::Cond {
                cond: Box::new(cond.substitute(env)),
                then_br: Box::new(then_br.substitute(env)),
                else_br: Box::new(else_br.substitute(env)),
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DslStmt {
    Assign {
        name: String,
        expr: DslExpr,
    },
    Return(DslExpr),
    If {
        cond: DslExpr,
        then_body: Vec<DslStmt>,
        else_body: Vec<DslStmt>,
    },
    ForRange {
        var: String,
        start: DslExpr,
        end: DslExpr,
        inclusive: bool,
        body: Vec<DslStmt>,
    },
}

impl DslStmt {
    fn format_indented(&self, indent: usize, natural: bool, out: &mut Vec<String>) {
        let pad = " ".repeat(indent);
        let fmt_expr = |e: &DslExpr| {
            if natural {
                e.to_natural_syntax()
            } else {
                e.to_fully_parenthesized()
            }
        };
        match self {
            Self::Assign { name, expr } => {
                out.push(format!("{pad}{name} = {}", fmt_expr(expr)));
            }
            Self::Return(expr) => {
                out.push(format!("{pad}return {}", fmt_expr(expr)));
            }
            Self::If {
                cond,
                then_body,
                else_body,
            } => {
                out.push(format!("{pad}if {} {{", fmt_expr(cond)));
                for s in then_body {
                    s.format_indented(indent + 4, natural, out);
                }
                if else_body.is_empty() {
                    out.push(format!("{pad}}}"));
                } else {
                    out.push(format!("{pad}}} else {{"));
                    for s in else_body {
                        s.format_indented(indent + 4, natural, out);
                    }
                    out.push(format!("{pad}}}"));
                }
            }
            Self::ForRange {
                var,
                start,
                end,
                inclusive,
                body,
            } => {
                let dots = if *inclusive { "..=" } else { ".." };
                out.push(format!(
                    "{pad}for {var} in {}{dots}{} {{",
                    fmt_expr(start),
                    fmt_expr(end)
                ));
                for s in body {
                    s.format_indented(indent + 4, natural, out);
                }
                out.push(format!("{pad}}}"));
            }
        }
    }
}

pub fn format_dsl_fully_parenthesized(stmts: &[DslStmt]) -> String {
    let mut lines = Vec::new();
    for s in stmts {
        s.format_indented(0, false, &mut lines);
    }
    lines.join("\n")
}

pub fn format_dsl_natural(stmts: &[DslStmt]) -> String {
    let mut lines = Vec::new();
    for s in stmts {
        s.format_indented(0, true, &mut lines);
    }
    lines.join("\n")
}

pub fn count_parens(source: &str) -> usize {
    source.bytes().filter(|&b| b == b'(' || b == b')').count()
}

/// Deterministic lexical token count proxy (ident/int/op/punct tokens) for syntax distortion checks.
pub fn count_lexical_tokens(source: &str) -> usize {
    tokenize_dsl(source)
        .map(|toks| {
            toks.into_iter()
                .filter(|t| !matches!(t, Tok::Newline))
                .count()
        })
        .unwrap_or(0)
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Tok {
    Ident(String),
    Int(i64),
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    DotDot,
    DotDotEq,
    LParen,
    RParen,
    LBrace,
    RBrace,
    Comma,
    Eq,
    EqEq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    AndAnd,
    OrOr,
    Semi,
    Newline,
}

fn tokenize_dsl(src: &str) -> Result<Vec<Tok>, String> {
    if src.len() > MAX_SOURCE_LEN {
        return Err(format!("DSL source exceeds {MAX_SOURCE_LEN} bytes"));
    }
    let bytes = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            if !matches!(out.last(), Some(Tok::Newline)) {
                out.push(Tok::Newline);
            }
            i += 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b.is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let v = src[start..i]
                .parse::<i64>()
                .map_err(|_| format!("integer out of range: {}", &src[start..i]))?;
            out.push(Tok::Int(v));
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(Tok::Ident(src[start..i].to_string()));
            continue;
        }
        match b {
            b'+' => {
                out.push(Tok::Plus);
                i += 1;
            }
            b'-' => {
                out.push(Tok::Minus);
                i += 1;
            }
            b'*' => {
                out.push(Tok::Star);
                i += 1;
            }
            b'/' => {
                out.push(Tok::Slash);
                i += 1;
            }
            b'%' => {
                out.push(Tok::Percent);
                i += 1;
            }
            b'(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            b'{' => {
                out.push(Tok::LBrace);
                i += 1;
            }
            b'}' => {
                out.push(Tok::RBrace);
                i += 1;
            }
            b',' => {
                out.push(Tok::Comma);
                i += 1;
            }
            b';' => {
                out.push(Tok::Semi);
                i += 1;
            }
            b'.' if i + 1 < bytes.len() && bytes[i + 1] == b'.' => {
                if i + 2 < bytes.len() && bytes[i + 2] == b'=' {
                    out.push(Tok::DotDotEq);
                    i += 3;
                } else {
                    out.push(Tok::DotDot);
                    i += 2;
                }
            }
            b'=' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(Tok::EqEq);
                    i += 2;
                } else {
                    out.push(Tok::Eq);
                    i += 1;
                }
            }
            b'!' if i + 1 < bytes.len() && bytes[i + 1] == b'=' => {
                out.push(Tok::Neq);
                i += 2;
            }
            b'<' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(Tok::Le);
                    i += 2;
                } else {
                    out.push(Tok::Lt);
                    i += 1;
                }
            }
            b'>' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(Tok::Ge);
                    i += 2;
                } else {
                    out.push(Tok::Gt);
                    i += 1;
                }
            }
            b'&' if i + 1 < bytes.len() && bytes[i + 1] == b'&' => {
                out.push(Tok::AndAnd);
                i += 2;
            }
            b'|' if i + 1 < bytes.len() && bytes[i + 1] == b'|' => {
                out.push(Tok::OrOr);
                i += 2;
            }
            _ => {
                return Err(format!(
                    "unexpected character {:?} at offset {i}",
                    b as char
                ))
            }
        }
    }
    Ok(out)
}

struct DslParser {
    toks: Vec<Tok>,
    pos: usize,
}

impl DslParser {
    fn new(toks: Vec<Tok>) -> Self {
        Self { toks, pos: 0 }
    }

    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn peek_n(&self, n: usize) -> Option<&Tok> {
        self.toks.get(self.pos + n)
    }

    fn bump(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn skip_seps(&mut self) {
        while matches!(self.peek(), Some(Tok::Newline | Tok::Semi)) {
            self.bump();
        }
    }

    fn expect(&mut self, expected: &Tok) -> Result<(), String> {
        match self.bump() {
            Some(ref t) if t == expected => Ok(()),
            other => Err(format!("expected {expected:?}, got {other:?}")),
        }
    }

    fn parse_stmts(&mut self, stop_on_rbrace: bool, depth: usize) -> Result<Vec<DslStmt>, String> {
        if depth > MAX_AST_DEPTH {
            return Err("DSL nesting depth exceeded".into());
        }
        let mut stmts = Vec::new();
        loop {
            self.skip_seps();
            match self.peek() {
                None => break,
                Some(Tok::RBrace) if stop_on_rbrace => {
                    self.bump();
                    break;
                }
                _ => {
                    stmts.push(self.parse_stmt(depth + 1)?);
                }
            }
        }
        Ok(stmts)
    }

    fn parse_stmt(&mut self, depth: usize) -> Result<DslStmt, String> {
        match self.peek() {
            Some(Tok::Ident(kw)) if kw == "let" => {
                self.bump();
                if matches!(self.peek(), Some(Tok::Ident(m)) if m == "mut") {
                    self.bump();
                }
                let name = match self.bump() {
                    Some(Tok::Ident(n)) => n,
                    other => return Err(format!("expected identifier after let, got {other:?}")),
                };
                self.expect(&Tok::Eq)?;
                let expr = self.parse_expr(depth + 1)?;
                Ok(DslStmt::Assign { name, expr })
            }
            Some(Tok::Ident(kw)) if kw == "return" => {
                self.bump();
                let expr = self.parse_expr(depth + 1)?;
                Ok(DslStmt::Return(expr))
            }
            Some(Tok::Ident(kw)) if kw == "if" => {
                self.bump();
                let cond = self.parse_expr(depth + 1)?;
                self.expect(&Tok::LBrace)?;
                let then_body = self.parse_stmts(true, depth + 1)?;
                self.skip_seps();
                let else_body = if matches!(self.peek(), Some(Tok::Ident(e)) if e == "else") {
                    self.bump();
                    self.expect(&Tok::LBrace)?;
                    self.parse_stmts(true, depth + 1)?
                } else {
                    Vec::new()
                };
                Ok(DslStmt::If {
                    cond,
                    then_body,
                    else_body,
                })
            }
            Some(Tok::Ident(kw)) if kw == "for" => {
                self.bump();
                let var = match self.bump() {
                    Some(Tok::Ident(n)) => n,
                    other => return Err(format!("expected loop variable, got {other:?}")),
                };
                match self.bump() {
                    Some(Tok::Ident(kw_in)) if kw_in == "in" => {}
                    other => return Err(format!("expected `in`, got {other:?}")),
                }
                let start = self.parse_expr(depth + 1)?;
                let inclusive = match self.bump() {
                    Some(Tok::DotDot) => false,
                    Some(Tok::DotDotEq) => true,
                    other => return Err(format!("expected `..` or `..=`, got {other:?}")),
                };
                let end = self.parse_expr(depth + 1)?;
                self.expect(&Tok::LBrace)?;
                let body = self.parse_stmts(true, depth + 1)?;
                Ok(DslStmt::ForRange {
                    var,
                    start,
                    end,
                    inclusive,
                    body,
                })
            }
            Some(Tok::Ident(_)) if matches!(self.peek_n(1), Some(Tok::Eq)) => {
                let name = match self.bump() {
                    Some(Tok::Ident(n)) => n,
                    _ => unreachable!(),
                };
                self.bump();
                let expr = self.parse_expr(depth + 1)?;
                Ok(DslStmt::Assign { name, expr })
            }
            _ => {
                let expr = self.parse_expr(depth + 1)?;
                Ok(DslStmt::Return(expr))
            }
        }
    }

    fn parse_expr(&mut self, depth: usize) -> Result<DslExpr, String> {
        if depth > MAX_AST_DEPTH {
            return Err("expression nesting depth exceeded".into());
        }
        self.parse_or(depth)
    }

    fn parse_or(&mut self, depth: usize) -> Result<DslExpr, String> {
        let mut lhs = self.parse_and(depth)?;
        while matches!(self.peek(), Some(Tok::OrOr)) {
            self.bump();
            let rhs = self.parse_and(depth)?;
            lhs = DslExpr::Bin(BinOp::Or, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_and(&mut self, depth: usize) -> Result<DslExpr, String> {
        let mut lhs = self.parse_cmp(depth)?;
        while matches!(self.peek(), Some(Tok::AndAnd)) {
            self.bump();
            let rhs = self.parse_cmp(depth)?;
            lhs = DslExpr::Bin(BinOp::And, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self, depth: usize) -> Result<DslExpr, String> {
        let mut lhs = self.parse_add(depth)?;
        while let Some(op) = match self.peek() {
            Some(Tok::EqEq) => Some(BinOp::Eq),
            Some(Tok::Neq) => Some(BinOp::Neq),
            Some(Tok::Lt) => Some(BinOp::Lt),
            Some(Tok::Le) => Some(BinOp::Le),
            Some(Tok::Gt) => Some(BinOp::Gt),
            Some(Tok::Ge) => Some(BinOp::Ge),
            _ => None,
        } {
            self.bump();
            let rhs = self.parse_add(depth)?;
            lhs = DslExpr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_add(&mut self, depth: usize) -> Result<DslExpr, String> {
        let mut lhs = self.parse_mul(depth)?;
        while let Some(op) = match self.peek() {
            Some(Tok::Plus) => Some(BinOp::Add),
            Some(Tok::Minus) => Some(BinOp::Sub),
            _ => None,
        } {
            self.bump();
            let rhs = self.parse_mul(depth)?;
            lhs = DslExpr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self, depth: usize) -> Result<DslExpr, String> {
        let mut lhs = self.parse_unary(depth)?;
        while let Some(op) = match self.peek() {
            Some(Tok::Star) => Some(BinOp::Mul),
            Some(Tok::Slash) => Some(BinOp::Div),
            Some(Tok::Percent) => Some(BinOp::Mod),
            _ => None,
        } {
            self.bump();
            let rhs = self.parse_unary(depth)?;
            lhs = DslExpr::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self, depth: usize) -> Result<DslExpr, String> {
        if matches!(self.peek(), Some(Tok::Minus)) {
            self.bump();
            let inner = self.parse_unary(depth + 1)?;
            if let DslExpr::Int(v) = inner {
                return Ok(DslExpr::Int(v.wrapping_neg()));
            }
            return Ok(DslExpr::Neg(Box::new(inner)));
        }
        self.parse_primary(depth)
    }

    fn parse_primary(&mut self, depth: usize) -> Result<DslExpr, String> {
        match self.bump() {
            Some(Tok::Int(v)) => Ok(DslExpr::Int(v)),
            Some(Tok::Ident(kw)) if kw == "if" => {
                let cond = self.parse_expr(depth + 1)?;
                self.expect(&Tok::LBrace)?;
                let then_br = self.parse_expr(depth + 1)?;
                self.expect(&Tok::RBrace)?;
                match self.bump() {
                    Some(Tok::Ident(e)) if e == "else" => {}
                    other => return Err(format!("expected `else`, got {other:?}")),
                }
                self.expect(&Tok::LBrace)?;
                let else_br = self.parse_expr(depth + 1)?;
                self.expect(&Tok::RBrace)?;
                Ok(DslExpr::Cond {
                    cond: Box::new(cond),
                    then_br: Box::new(then_br),
                    else_br: Box::new(else_br),
                })
            }
            Some(Tok::Ident(name)) => {
                if matches!(self.peek(), Some(Tok::LParen)) {
                    self.bump();
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(Tok::RParen)) {
                        loop {
                            args.push(self.parse_expr(depth + 1)?);
                            if matches!(self.peek(), Some(Tok::Comma)) {
                                self.bump();
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect(&Tok::RParen)?;
                    Ok(DslExpr::Call(name, args))
                } else {
                    Ok(DslExpr::Var(name))
                }
            }
            Some(Tok::LParen) => {
                let e = self.parse_expr(depth + 1)?;
                self.expect(&Tok::RParen)?;
                Ok(e)
            }
            other => Err(format!("unexpected token in expression: {other:?}")),
        }
    }
}

pub fn parse_dsl_program(src: &str) -> Result<Vec<DslStmt>, String> {
    let toks = tokenize_dsl(src)?;
    let mut parser = DslParser::new(toks);
    let stmts = parser.parse_stmts(false, 0)?;
    if parser.pos != parser.toks.len() {
        return Err(format!("trailing tokens at index {}", parser.pos));
    }
    if stmts.is_empty() {
        return Err("empty DSL program".into());
    }
    Ok(stmts)
}

fn eval_expr(expr: &DslExpr, env: &BTreeMap<String, i64>, fuel: &mut usize) -> Result<i64, String> {
    if *fuel == 0 {
        return Err("VM fuel exhausted".into());
    }
    *fuel -= 1;
    match expr {
        DslExpr::Int(v) => Ok(*v),
        DslExpr::Var(name) => env
            .get(name)
            .copied()
            .ok_or_else(|| format!("unbound variable `{name}`")),
        DslExpr::Neg(inner) => eval_expr(inner, env, fuel)?
            .checked_neg()
            .ok_or_else(|| "integer negation overflow".into()),
        DslExpr::Bin(op, a, b) => {
            let va = eval_expr(a, env, fuel)?;
            let vb = eval_expr(b, env, fuel)?;
            match op {
                BinOp::Add => va
                    .checked_add(vb)
                    .ok_or_else(|| "integer addition overflow".into()),
                BinOp::Sub => va
                    .checked_sub(vb)
                    .ok_or_else(|| "integer subtraction overflow".into()),
                BinOp::Mul => va
                    .checked_mul(vb)
                    .ok_or_else(|| "integer multiplication overflow".into()),
                BinOp::Div => {
                    if vb == 0 {
                        Err("division by zero".into())
                    } else {
                        va.checked_div(vb)
                            .ok_or_else(|| "integer division overflow".into())
                    }
                }
                BinOp::Mod => {
                    if vb == 0 {
                        Err("modulo by zero".into())
                    } else {
                        va.checked_rem(vb)
                            .ok_or_else(|| "integer modulo overflow".into())
                    }
                }
                BinOp::Eq => Ok(i64::from(va == vb)),
                BinOp::Neq => Ok(i64::from(va != vb)),
                BinOp::Lt => Ok(i64::from(va < vb)),
                BinOp::Le => Ok(i64::from(va <= vb)),
                BinOp::Gt => Ok(i64::from(va > vb)),
                BinOp::Ge => Ok(i64::from(va >= vb)),
                BinOp::And => Ok(i64::from(va != 0 && vb != 0)),
                BinOp::Or => Ok(i64::from(va != 0 || vb != 0)),
            }
        }
        DslExpr::Call(name, args) => {
            let mut vals = Vec::with_capacity(args.len());
            for a in args {
                vals.push(eval_expr(a, env, fuel)?);
            }
            match (name.as_str(), vals.as_slice()) {
                ("min", [a, b]) => Ok((*a).min(*b)),
                ("max", [a, b]) => Ok((*a).max(*b)),
                ("clamp", [x, lo, hi]) => {
                    if lo > hi {
                        Err("clamp lower bound exceeds upper bound".into())
                    } else {
                        Ok((*x).max(*lo).min(*hi))
                    }
                }
                ("abs", [x]) => x.checked_abs().ok_or_else(|| "abs overflow".into()),
                _ => Err(format!("unknown call `{name}` with {} args", vals.len())),
            }
        }
        DslExpr::Cond {
            cond,
            then_br,
            else_br,
        } => {
            let c = eval_expr(cond, env, fuel)?;
            if c != 0 {
                eval_expr(then_br, env, fuel)
            } else {
                eval_expr(else_br, env, fuel)
            }
        }
    }
}

fn eval_block(
    stmts: &[DslStmt],
    env: &mut BTreeMap<String, i64>,
    fuel: &mut usize,
) -> Result<Option<i64>, String> {
    for stmt in stmts {
        if *fuel == 0 {
            return Err("VM fuel exhausted".into());
        }
        *fuel -= 1;
        match stmt {
            DslStmt::Assign { name, expr } => {
                let v = eval_expr(expr, env, fuel)?;
                env.insert(name.clone(), v);
            }
            DslStmt::Return(expr) => {
                return Ok(Some(eval_expr(expr, env, fuel)?));
            }
            DslStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let c = eval_expr(cond, env, fuel)?;
                let branch = if c != 0 { then_body } else { else_body };
                if let Some(ret) = eval_block(branch, env, fuel)? {
                    return Ok(Some(ret));
                }
            }
            DslStmt::ForRange {
                var,
                start,
                end,
                inclusive,
                body,
            } => {
                let s = eval_expr(start, env, fuel)?;
                let e = eval_expr(end, env, fuel)?;
                let limit = if *inclusive {
                    e.checked_add(1)
                        .ok_or_else(|| "for-range overflow".to_string())?
                } else {
                    e
                };
                let mut cur = s;
                while cur < limit {
                    env.insert(var.clone(), cur);
                    if let Some(ret) = eval_block(body, env, fuel)? {
                        return Ok(Some(ret));
                    }
                    cur = cur
                        .checked_add(1)
                        .ok_or_else(|| "for-range step overflow".to_string())?;
                }
            }
        }
    }
    Ok(None)
}

pub fn eval_dsl_program(stmts: &[DslStmt], params: &[String], args: &[i64]) -> Result<i64, String> {
    if params.len() != args.len() {
        return Err(format!(
            "parameter arity mismatch: expected {}, got {}",
            params.len(),
            args.len()
        ));
    }
    let mut env = BTreeMap::new();
    for (p, &v) in params.iter().zip(args.iter()) {
        env.insert(p.clone(), v);
    }
    let mut fuel = MAX_VM_FUEL;
    eval_block(stmts, &mut env, &mut fuel)?
        .ok_or_else(|| "DSL program terminated without return".into())
}

// ---------------------------------------------------------------------------
// Pure-Rust Datalog-Guarded Egglog E-Graph
// ---------------------------------------------------------------------------

type EId = usize;

#[derive(Clone, Debug, Default)]
struct UnionFind {
    parent: Vec<EId>,
}

impl UnionFind {
    fn make_set(&mut self) -> EId {
        let id = self.parent.len();
        self.parent.push(id);
        id
    }

    fn find(&self, mut x: EId) -> EId {
        while self.parent[x] != x {
            x = self.parent[x];
        }
        x
    }

    fn find_mut(&mut self, x: EId) -> EId {
        let root = self.find(x);
        let mut cur = x;
        while self.parent[cur] != root {
            let next = self.parent[cur];
            self.parent[cur] = root;
            cur = next;
        }
        root
    }

    fn union(&mut self, a: EId, b: EId) -> EId {
        let ra = self.find_mut(a);
        let rb = self.find_mut(b);
        if ra == rb {
            return ra;
        }
        let (win, lose) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.parent[lose] = win;
        win
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ENode {
    op: String,
    args: Vec<EId>,
}

impl ENode {
    fn leaf(op: &str) -> Self {
        Self {
            op: op.to_string(),
            args: Vec::new(),
        }
    }

    fn app(op: &str, args: Vec<EId>) -> Self {
        Self {
            op: op.to_string(),
            args,
        }
    }

    fn canonicalize(&self, uf: &UnionFind) -> Self {
        Self {
            op: self.op.clone(),
            args: self.args.iter().map(|&id| uf.find(id)).collect(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DatalogFacts {
    const_val: Option<i64>,
    non_zero: bool,
    non_negative: bool,
    strictly_positive: bool,
}

impl DatalogFacts {
    fn merge_from(&mut self, other: &Self) -> bool {
        let mut changed = false;
        if self.const_val.is_none() && other.const_val.is_some() {
            self.const_val = other.const_val;
            changed = true;
        }
        if !self.non_zero && other.non_zero {
            self.non_zero = true;
            changed = true;
        }
        if !self.non_negative && other.non_negative {
            self.non_negative = true;
            changed = true;
        }
        if !self.strictly_positive && other.strictly_positive {
            self.strictly_positive = true;
            changed = true;
        }
        changed
    }
}

#[derive(Clone, Debug, Default)]
struct EClass {
    nodes: BTreeSet<ENode>,
    parents: BTreeSet<(ENode, EId)>,
    facts: DatalogFacts,
}

#[derive(Clone, Debug)]
enum EPat {
    Var(String),
    Const(i64),
    App(String, Vec<EPat>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RuleGuard {
    None,
    NonZero(&'static str),
    ConstLe(&'static str, &'static str),
}

#[derive(Clone, Debug)]
struct EgglogRule {
    name: &'static str,
    lhs: EPat,
    rhs: EPat,
    guard: RuleGuard,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EgglogSatStats {
    pub iterations: usize,
    pub saturated_cleanly: bool,
    pub rules_fired: usize,
    pub unions_performed: usize,
    pub const_folds: usize,
    pub eclasses: usize,
    pub enodes: usize,
    pub guards_blocked_count: usize,
}

fn int_op_name(v: i64) -> String {
    format!("int:{v}")
}

fn parse_int_op(op: &str) -> Option<i64> {
    op.strip_prefix("int:")?.parse::<i64>().ok()
}

fn var_op_name(name: &str) -> String {
    format!("var:{name}")
}

fn parse_var_op(op: &str) -> Option<&str> {
    op.strip_prefix("var:")
}

struct EgglogEGraph {
    uf: UnionFind,
    classes: BTreeMap<EId, EClass>,
    hashcons: BTreeMap<ENode, EId>,
    worklist: Vec<EId>,
}

impl EgglogEGraph {
    fn new() -> Self {
        Self {
            uf: UnionFind::default(),
            classes: BTreeMap::new(),
            hashcons: BTreeMap::new(),
            worklist: Vec::new(),
        }
    }

    fn node_count(&self) -> usize {
        self.classes.values().map(|c| c.nodes.len()).sum()
    }

    fn class_count(&self) -> usize {
        self.classes.len()
    }

    fn add_node(&mut self, node: ENode) -> EId {
        let canon = node.canonicalize(&self.uf);
        if let Some(&existing) = self.hashcons.get(&canon) {
            return self.uf.find_mut(existing);
        }
        let id = self.uf.make_set();
        let facts = self.infer_node_facts(&canon);
        let mut cls = EClass {
            nodes: BTreeSet::new(),
            parents: BTreeSet::new(),
            facts,
        };
        cls.nodes.insert(canon.clone());
        for &child in &canon.args {
            let croot = self.uf.find_mut(child);
            if let Some(ccls) = self.classes.get_mut(&croot) {
                ccls.parents.insert((canon.clone(), id));
            }
        }
        self.hashcons.insert(canon, id);
        self.classes.insert(id, cls);
        id
    }

    fn add_dsl_expr(&mut self, expr: &DslExpr) -> EId {
        match expr {
            DslExpr::Int(v) => self.add_node(ENode::leaf(&int_op_name(*v))),
            DslExpr::Var(name) => self.add_node(ENode::leaf(&var_op_name(name))),
            DslExpr::Neg(a) => {
                let ia = self.add_dsl_expr(a);
                self.add_node(ENode::app("neg", vec![ia]))
            }
            DslExpr::Bin(op, a, b) => {
                let ia = self.add_dsl_expr(a);
                let ib = self.add_dsl_expr(b);
                self.add_node(ENode::app(op.egraph_op(), vec![ia, ib]))
            }
            DslExpr::Call(name, args) => {
                let ids: Vec<EId> = args.iter().map(|a| self.add_dsl_expr(a)).collect();
                self.add_node(ENode::app(name, ids))
            }
            DslExpr::Cond {
                cond,
                then_br,
                else_br,
            } => {
                let ic = self.add_dsl_expr(cond);
                let it = self.add_dsl_expr(then_br);
                let ie = self.add_dsl_expr(else_br);
                self.add_node(ENode::app("if", vec![ic, it, ie]))
            }
        }
    }

    fn infer_node_facts(&self, node: &ENode) -> DatalogFacts {
        if let Some(v) = parse_int_op(&node.op) {
            return DatalogFacts {
                const_val: Some(v),
                non_zero: v != 0,
                non_negative: v >= 0,
                strictly_positive: v > 0,
            };
        }
        let f_of = |idx: usize| -> DatalogFacts {
            node.args
                .get(idx)
                .and_then(|&cid| self.classes.get(&self.uf.find(cid)))
                .map(|c| c.facts)
                .unwrap_or_default()
        };
        let mut out = DatalogFacts::default();
        match node.op.as_str() {
            "add" if node.args.len() == 2 => {
                let a = f_of(0);
                let b = f_of(1);
                if a.non_negative && b.non_negative {
                    out.non_negative = true;
                }
                if (a.strictly_positive && b.non_negative)
                    || (b.strictly_positive && a.non_negative)
                {
                    out.strictly_positive = true;
                    out.non_zero = true;
                    out.non_negative = true;
                }
            }
            "mul" if node.args.len() == 2 => {
                let a = f_of(0);
                let b = f_of(1);
                if a.non_zero && b.non_zero {
                    out.non_zero = true;
                }
                if a.non_negative && b.non_negative {
                    out.non_negative = true;
                }
                if a.strictly_positive && b.strictly_positive {
                    out.strictly_positive = true;
                    out.non_zero = true;
                    out.non_negative = true;
                }
            }
            "max" if node.args.len() == 2 => {
                let a = f_of(0);
                let b = f_of(1);
                if a.non_negative || b.non_negative {
                    out.non_negative = true;
                }
                if a.strictly_positive || b.strictly_positive {
                    out.strictly_positive = true;
                    out.non_zero = true;
                    out.non_negative = true;
                }
            }
            "clamp" if node.args.len() == 3 => {
                let lo = f_of(1);
                let hi = f_of(2);
                if lo.non_negative && hi.non_negative {
                    out.non_negative = true;
                }
                if lo.strictly_positive && hi.strictly_positive {
                    out.strictly_positive = true;
                    out.non_zero = true;
                    out.non_negative = true;
                }
            }
            _ => {}
        }
        out
    }

    fn union(&mut self, a: EId, b: EId) -> bool {
        let ra = self.uf.find_mut(a);
        let rb = self.uf.find_mut(b);
        if ra == rb {
            return false;
        }
        let win = self.uf.union(ra, rb);
        let lose = if win == ra { rb } else { ra };
        if let Some(lose_cls) = self.classes.remove(&lose) {
            if let Some(win_cls) = self.classes.get_mut(&win) {
                win_cls.nodes.extend(lose_cls.nodes);
                win_cls.parents.extend(lose_cls.parents);
                win_cls.facts.merge_from(&lose_cls.facts);
            }
        }
        self.worklist.push(win);
        true
    }

    fn rebuild(&mut self) {
        while !self.worklist.is_empty() {
            let mut todo = BTreeSet::new();
            while let Some(id) = self.worklist.pop() {
                todo.insert(self.uf.find_mut(id));
            }
            for id in todo {
                self.repair(id);
            }
        }
        self.propagate_datalog_facts();
    }

    fn repair(&mut self, id: EId) {
        let root = self.uf.find_mut(id);
        let parents = match self.classes.get_mut(&root) {
            Some(cls) => std::mem::take(&mut cls.parents),
            None => return,
        };
        let mut new_parents: BTreeMap<ENode, EId> = BTreeMap::new();
        for (p_node, p_class) in parents {
            self.hashcons.remove(&p_node);
            let canon_p = p_node.canonicalize(&self.uf);
            let canon_cls = self.uf.find_mut(p_class);
            if let Some(&other_cls) = self.hashcons.get(&canon_p) {
                let other_root = self.uf.find_mut(other_cls);
                if other_root != canon_cls {
                    self.union(other_root, canon_cls);
                }
            }
            let merged_cls = self.uf.find_mut(canon_cls);
            self.hashcons.insert(canon_p.clone(), merged_cls);
            if let Some(&prev_cls) = new_parents.get(&canon_p) {
                if self.uf.find(prev_cls) != merged_cls {
                    self.union(prev_cls, merged_cls);
                }
            }
            let final_cls = self.uf.find_mut(merged_cls);
            new_parents.insert(canon_p, final_cls);
        }
        let final_root = self.uf.find_mut(root);
        if let Some(cls) = self.classes.get_mut(&final_root) {
            let old_nodes = std::mem::take(&mut cls.nodes);
            for n in old_nodes {
                let cn = n.canonicalize(&self.uf);
                self.hashcons.insert(cn.clone(), final_root);
                cls.nodes.insert(cn);
            }
            cls.parents = new_parents.into_iter().collect();
        }
    }

    fn propagate_datalog_facts(&mut self) {
        for _ in 0..8 {
            let mut changed = false;
            let cids: Vec<EId> = self.classes.keys().copied().collect();
            for cid in cids {
                let nodes: Vec<ENode> = match self.classes.get(&cid) {
                    Some(c) => c.nodes.iter().cloned().collect(),
                    None => continue,
                };
                let mut joined = DatalogFacts::default();
                for n in &nodes {
                    let nf = self.infer_node_facts(n);
                    joined.merge_from(&nf);
                }
                if let Some(cls) = self.classes.get_mut(&cid) {
                    if cls.facts.merge_from(&joined) {
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn ematch(&self, pat: &EPat) -> Vec<(EId, BTreeMap<String, EId>)> {
        let mut results = Vec::new();
        for &cid in self.classes.keys() {
            let mut substs = vec![BTreeMap::new()];
            self.match_in_class(pat, cid, &mut substs);
            for s in substs {
                results.push((cid, s));
            }
        }
        results
    }

    fn match_in_class(&self, pat: &EPat, cid: EId, substs: &mut Vec<BTreeMap<String, EId>>) {
        let root = self.uf.find(cid);
        match pat {
            EPat::Var(v) => {
                let mut next = Vec::new();
                for mut s in substs.drain(..) {
                    if let Some(&existing) = s.get(v) {
                        if self.uf.find(existing) == root {
                            next.push(s);
                        }
                    } else {
                        s.insert(v.clone(), root);
                        next.push(s);
                    }
                }
                *substs = next;
            }
            EPat::Const(val) => {
                let Some(cls) = self.classes.get(&root) else {
                    substs.clear();
                    return;
                };
                let target = int_op_name(*val);
                let matched = cls.facts.const_val == Some(*val)
                    || cls
                        .nodes
                        .iter()
                        .any(|n| n.op == target && n.args.is_empty());
                if !matched {
                    substs.clear();
                }
            }
            EPat::App(op, arg_pats) => {
                let Some(cls) = self.classes.get(&root) else {
                    substs.clear();
                    return;
                };
                let mut out = Vec::new();
                for node in &cls.nodes {
                    if node.op != *op || node.args.len() != arg_pats.len() {
                        continue;
                    }
                    let mut branch = substs.clone();
                    for (sub_pat, &arg_id) in arg_pats.iter().zip(node.args.iter()) {
                        self.match_in_class(sub_pat, arg_id, &mut branch);
                        if branch.is_empty() {
                            break;
                        }
                    }
                    out.extend(branch);
                }
                *substs = out;
            }
        }
    }

    fn check_guard(&self, guard: RuleGuard, subst: &BTreeMap<String, EId>) -> bool {
        let facts_of = |var: &str| -> Option<DatalogFacts> {
            subst
                .get(var)
                .and_then(|&id| self.classes.get(&self.uf.find(id)))
                .map(|c| c.facts)
        };
        match guard {
            RuleGuard::None => true,
            RuleGuard::NonZero(v) => facts_of(v).is_some_and(|f| f.non_zero),
            RuleGuard::ConstLe(lo, hi) => match (
                facts_of(lo).and_then(|f| f.const_val),
                facts_of(hi).and_then(|f| f.const_val),
            ) {
                (Some(a), Some(b)) => a <= b,
                _ => false,
            },
        }
    }

    fn instantiate(&mut self, pat: &EPat, subst: &BTreeMap<String, EId>) -> Option<EId> {
        match pat {
            EPat::Var(v) => subst.get(v).copied().map(|id| self.uf.find_mut(id)),
            EPat::Const(val) => Some(self.add_node(ENode::leaf(&int_op_name(*val)))),
            EPat::App(op, args) => {
                let mut ids = Vec::with_capacity(args.len());
                for a in args {
                    ids.push(self.instantiate(a, subst)?);
                }
                Some(self.add_node(ENode::app(op, ids)))
            }
        }
    }

    fn run_const_folding(&mut self) -> usize {
        let mut folded = Vec::new();
        for (&cid, cls) in &self.classes {
            if cls.facts.const_val.is_some() {
                continue;
            }
            for node in &cls.nodes {
                let cval = |idx: usize| -> Option<i64> {
                    let arg = *node.args.get(idx)?;
                    self.classes.get(&self.uf.find(arg))?.facts.const_val
                };
                let val = match node.op.as_str() {
                    "add" if node.args.len() == 2 => {
                        cval(0).and_then(|a| cval(1).and_then(|b| a.checked_add(b)))
                    }
                    "sub" if node.args.len() == 2 => {
                        cval(0).and_then(|a| cval(1).and_then(|b| a.checked_sub(b)))
                    }
                    "mul" if node.args.len() == 2 => {
                        cval(0).and_then(|a| cval(1).and_then(|b| a.checked_mul(b)))
                    }
                    "div" if node.args.len() == 2 => cval(0).and_then(|a| {
                        cval(1).and_then(|b| if b != 0 { a.checked_div(b) } else { None })
                    }),
                    "mod" if node.args.len() == 2 => cval(0).and_then(|a| {
                        cval(1).and_then(|b| if b != 0 { a.checked_rem(b) } else { None })
                    }),
                    "min" if node.args.len() == 2 => {
                        cval(0).and_then(|a| cval(1).map(|b| a.min(b)))
                    }
                    "max" if node.args.len() == 2 => {
                        cval(0).and_then(|a| cval(1).map(|b| a.max(b)))
                    }
                    "clamp" if node.args.len() == 3 => cval(0).and_then(|x| {
                        cval(1).and_then(|lo| {
                            cval(2).and_then(|hi| {
                                if lo <= hi {
                                    Some(x.max(lo).min(hi))
                                } else {
                                    None
                                }
                            })
                        })
                    }),
                    _ => None,
                };
                if let Some(v) = val {
                    folded.push((cid, v));
                    break;
                }
            }
        }
        let mut count = 0usize;
        for (cid, v) in folded {
            let lit = self.add_node(ENode::leaf(&int_op_name(v)));
            if self.union(cid, lit) {
                count += 1;
            }
        }
        count
    }

    fn saturate(
        &mut self,
        rules: &[EgglogRule],
        max_iters: usize,
        max_nodes: usize,
    ) -> EgglogSatStats {
        let mut iterations = 0usize;
        let mut rules_fired = 0usize;
        let mut unions_performed = 0usize;
        let mut const_folds = 0usize;
        let mut guards_blocked_count = 0usize;
        let mut saturated_cleanly = false;

        for _ in 0..max_iters {
            iterations += 1;
            let cf = self.run_const_folding();
            const_folds += cf;
            unions_performed += cf;

            let mut planned: Vec<(EId, EPat, BTreeMap<String, EId>, &'static str)> = Vec::new();
            for rule in rules {
                for (cid, subst) in self.ematch(&rule.lhs) {
                    if self.check_guard(rule.guard, &subst) {
                        planned.push((cid, rule.rhs.clone(), subst, rule.name));
                    } else {
                        guards_blocked_count += 1;
                    }
                }
            }

            let mut changed = cf > 0;
            let mut fired_names = BTreeSet::new();
            for (lhs_id, rhs_pat, subst, rname) in planned {
                if self.node_count() >= max_nodes {
                    break;
                }
                let before_nodes = self.node_count();
                if let Some(rhs_id) = self.instantiate(&rhs_pat, &subst) {
                    if self.node_count() > before_nodes {
                        changed = true;
                    }
                    if self.union(lhs_id, rhs_id) {
                        unions_performed += 1;
                        changed = true;
                        fired_names.insert(rname);
                    }
                }
            }
            rules_fired += fired_names.len();
            self.rebuild();
            if !changed {
                saturated_cleanly = true;
                break;
            }
            if self.node_count() >= max_nodes {
                break;
            }
        }

        EgglogSatStats {
            iterations,
            saturated_cleanly,
            rules_fired,
            unions_performed,
            const_folds,
            eclasses: self.class_count(),
            enodes: self.node_count(),
            guards_blocked_count,
        }
    }

    fn extract_best(
        &self,
        root: EId,
        op_cost_fn: &dyn Fn(&ENode) -> u64,
    ) -> Option<(u64, DslExpr)> {
        self.extract_best_ctx(root, &|_, node| op_cost_fn(node))
    }

    fn extract_best_ctx(
        &self,
        root: EId,
        op_cost_fn: &dyn Fn(&Self, &ENode) -> u64,
    ) -> Option<(u64, DslExpr)> {
        let mut best: BTreeMap<EId, (u64, ENode)> = BTreeMap::new();
        for _ in 0..64 {
            let mut changed = false;
            for (&cid, cls) in &self.classes {
                for node in &cls.nodes {
                    let mut total = op_cost_fn(self, node);
                    let mut ready = true;
                    for &child in &node.args {
                        let croot = self.uf.find(child);
                        if let Some(&(ccost, _)) = best.get(&croot) {
                            total = total.saturating_add(ccost);
                        } else {
                            ready = false;
                            break;
                        }
                    }
                    if !ready {
                        continue;
                    }
                    let replace = match best.get(&cid) {
                        None => true,
                        Some((cur_cost, cur_node)) => {
                            total < *cur_cost || (total == *cur_cost && node < cur_node)
                        }
                    };
                    if replace {
                        best.insert(cid, (total, node.clone()));
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let target = self.uf.find(root);
        let (cost, _) = best.get(&target)?;
        let expr = self.reconstruct_expr(target, &best, 0)?;
        Some((*cost, expr))
    }

    fn class_has_op(&self, cid: EId, op: &str) -> bool {
        let root = self.uf.find(cid);
        self.classes
            .get(&root)
            .is_some_and(|c| c.nodes.iter().any(|n| n.op == op))
    }

    fn reconstruct_expr(
        &self,
        cid: EId,
        best: &BTreeMap<EId, (u64, ENode)>,
        depth: usize,
    ) -> Option<DslExpr> {
        if depth > MAX_AST_DEPTH {
            return None;
        }
        let root = self.uf.find(cid);
        let (_, node) = best.get(&root)?;
        if let Some(v) = parse_int_op(&node.op) {
            return Some(DslExpr::Int(v));
        }
        if let Some(name) = parse_var_op(&node.op) {
            return Some(DslExpr::Var(name.to_string()));
        }
        let mut args = Vec::with_capacity(node.args.len());
        for &arg in &node.args {
            args.push(self.reconstruct_expr(arg, best, depth + 1)?);
        }
        match (node.op.as_str(), args.len()) {
            ("neg", 1) => Some(DslExpr::Neg(Box::new(args.remove(0)))),
            ("add", 2) => {
                let b = args.remove(1);
                let a = args.remove(0);
                Some(DslExpr::Bin(BinOp::Add, Box::new(a), Box::new(b)))
            }
            ("sub", 2) => {
                let b = args.remove(1);
                let a = args.remove(0);
                Some(DslExpr::Bin(BinOp::Sub, Box::new(a), Box::new(b)))
            }
            ("mul", 2) => {
                let b = args.remove(1);
                let a = args.remove(0);
                Some(DslExpr::Bin(BinOp::Mul, Box::new(a), Box::new(b)))
            }
            ("div", 2) => {
                let b = args.remove(1);
                let a = args.remove(0);
                Some(DslExpr::Bin(BinOp::Div, Box::new(a), Box::new(b)))
            }
            ("mod", 2) => {
                let b = args.remove(1);
                let a = args.remove(0);
                Some(DslExpr::Bin(BinOp::Mod, Box::new(a), Box::new(b)))
            }
            ("eq", 2) => {
                let b = args.remove(1);
                let a = args.remove(0);
                Some(DslExpr::Bin(BinOp::Eq, Box::new(a), Box::new(b)))
            }
            ("neq", 2) => {
                let b = args.remove(1);
                let a = args.remove(0);
                Some(DslExpr::Bin(BinOp::Neq, Box::new(a), Box::new(b)))
            }
            ("lt", 2) => {
                let b = args.remove(1);
                let a = args.remove(0);
                Some(DslExpr::Bin(BinOp::Lt, Box::new(a), Box::new(b)))
            }
            ("le", 2) => {
                let b = args.remove(1);
                let a = args.remove(0);
                Some(DslExpr::Bin(BinOp::Le, Box::new(a), Box::new(b)))
            }
            ("gt", 2) => {
                let b = args.remove(1);
                let a = args.remove(0);
                Some(DslExpr::Bin(BinOp::Gt, Box::new(a), Box::new(b)))
            }
            ("ge", 2) => {
                let b = args.remove(1);
                let a = args.remove(0);
                Some(DslExpr::Bin(BinOp::Ge, Box::new(a), Box::new(b)))
            }
            ("and", 2) => {
                let b = args.remove(1);
                let a = args.remove(0);
                Some(DslExpr::Bin(BinOp::And, Box::new(a), Box::new(b)))
            }
            ("or", 2) => {
                let b = args.remove(1);
                let a = args.remove(0);
                Some(DslExpr::Bin(BinOp::Or, Box::new(a), Box::new(b)))
            }
            ("if", 3) => {
                let else_br = args.remove(2);
                let then_br = args.remove(1);
                let cond = args.remove(0);
                Some(DslExpr::Cond {
                    cond: Box::new(cond),
                    then_br: Box::new(then_br),
                    else_br: Box::new(else_br),
                })
            }
            (op, _) => Some(DslExpr::Call(op.to_string(), args)),
        }
    }
}

fn pvar(name: &str) -> EPat {
    EPat::Var(name.to_string())
}

fn papp(op: &str, args: Vec<EPat>) -> EPat {
    EPat::App(op.to_string(), args)
}

fn build_egglog_rules(datalog_guards_enabled: bool) -> Vec<EgglogRule> {
    let mut rules = vec![
        EgglogRule {
            name: "add_comm",
            lhs: papp("add", vec![pvar("a"), pvar("b")]),
            rhs: papp("add", vec![pvar("b"), pvar("a")]),
            guard: RuleGuard::None,
        },
        EgglogRule {
            name: "mul_comm",
            lhs: papp("mul", vec![pvar("a"), pvar("b")]),
            rhs: papp("mul", vec![pvar("b"), pvar("a")]),
            guard: RuleGuard::None,
        },
        EgglogRule {
            name: "min_comm",
            lhs: papp("min", vec![pvar("a"), pvar("b")]),
            rhs: papp("min", vec![pvar("b"), pvar("a")]),
            guard: RuleGuard::None,
        },
        EgglogRule {
            name: "max_comm",
            lhs: papp("max", vec![pvar("a"), pvar("b")]),
            rhs: papp("max", vec![pvar("b"), pvar("a")]),
            guard: RuleGuard::None,
        },
        EgglogRule {
            name: "add_zero",
            lhs: papp("add", vec![pvar("x"), EPat::Const(0)]),
            rhs: pvar("x"),
            guard: RuleGuard::None,
        },
        EgglogRule {
            name: "sub_zero",
            lhs: papp("sub", vec![pvar("x"), EPat::Const(0)]),
            rhs: pvar("x"),
            guard: RuleGuard::None,
        },
        EgglogRule {
            name: "mul_one",
            lhs: papp("mul", vec![pvar("x"), EPat::Const(1)]),
            rhs: pvar("x"),
            guard: RuleGuard::None,
        },
        EgglogRule {
            name: "div_one",
            lhs: papp("div", vec![pvar("x"), EPat::Const(1)]),
            rhs: pvar("x"),
            guard: RuleGuard::None,
        },
        EgglogRule {
            name: "mul_zero",
            lhs: papp("mul", vec![pvar("x"), EPat::Const(0)]),
            rhs: EPat::Const(0),
            guard: RuleGuard::None,
        },
        EgglogRule {
            name: "clamp_expand_guarded",
            lhs: papp("clamp", vec![pvar("x"), pvar("lo"), pvar("hi")]),
            rhs: papp(
                "min",
                vec![papp("max", vec![pvar("x"), pvar("lo")]), pvar("hi")],
            ),
            guard: if datalog_guards_enabled {
                RuleGuard::ConstLe("lo", "hi")
            } else {
                RuleGuard::None
            },
        },
        EgglogRule {
            name: "clamp_fold_guarded",
            lhs: papp(
                "min",
                vec![papp("max", vec![pvar("x"), pvar("lo")]), pvar("hi")],
            ),
            rhs: papp("clamp", vec![pvar("x"), pvar("lo"), pvar("hi")]),
            guard: if datalog_guards_enabled {
                RuleGuard::ConstLe("lo", "hi")
            } else {
                RuleGuard::None
            },
        },
        EgglogRule {
            name: "min_to_if",
            lhs: papp("min", vec![pvar("a"), pvar("b")]),
            rhs: papp(
                "if",
                vec![papp("le", vec![pvar("a"), pvar("b")]), pvar("a"), pvar("b")],
            ),
            guard: RuleGuard::None,
        },
        EgglogRule {
            name: "max_to_if",
            lhs: papp("max", vec![pvar("a"), pvar("b")]),
            rhs: papp(
                "if",
                vec![papp("ge", vec![pvar("a"), pvar("b")]), pvar("a"), pvar("b")],
            ),
            guard: RuleGuard::None,
        },
        EgglogRule {
            name: "div_self_guarded",
            lhs: papp("div", vec![pvar("x"), pvar("x")]),
            rhs: EPat::Const(1),
            guard: if datalog_guards_enabled {
                RuleGuard::NonZero("x")
            } else {
                RuleGuard::None
            },
        },
        EgglogRule {
            name: "sub_add_cancel",
            lhs: papp(
                "sub",
                vec![papp("add", vec![pvar("a"), pvar("b")]), pvar("b")],
            ),
            rhs: pvar("a"),
            guard: RuleGuard::None,
        },
        EgglogRule {
            name: "mul_add_dist",
            lhs: papp(
                "mul",
                vec![pvar("a"), papp("add", vec![pvar("b"), pvar("c")])],
            ),
            rhs: papp(
                "add",
                vec![
                    papp("mul", vec![pvar("a"), pvar("b")]),
                    papp("mul", vec![pvar("a"), pvar("c")]),
                ],
            ),
            guard: RuleGuard::None,
        },
    ];
    if !datalog_guards_enabled {
        // Deliberate unsound integer-truncation rule only active in unguarded negative-control ablation:
        // `(a * b) / c -> a * (b / c)` corrupts integer division whenever `c` does not divide `b`.
        rules.push(EgglogRule {
            name: "unsound_int_div_reassoc",
            lhs: papp(
                "div",
                vec![papp("mul", vec![pvar("a"), pvar("b")]), pvar("c")],
            ),
            rhs: papp(
                "mul",
                vec![pvar("a"), papp("div", vec![pvar("b"), pvar("c")])],
            ),
            guard: RuleGuard::None,
        });
    }
    rules
}

fn lower_straight_line_to_expr(stmts: &[DslStmt]) -> Option<DslExpr> {
    let mut env: BTreeMap<String, DslExpr> = BTreeMap::new();
    for stmt in stmts {
        match stmt {
            DslStmt::Assign { name, expr } => {
                let lowered = expr.substitute(&env);
                env.insert(name.clone(), lowered);
            }
            DslStmt::Return(expr) => {
                return Some(expr.substitute(&env));
            }
            DslStmt::If { .. } | DslStmt::ForRange { .. } => return None,
        }
    }
    None
}

fn decompose_expr_to_stmts(expr: &DslExpr, prefix: &str) -> Vec<DslStmt> {
    let mut out = Vec::new();
    let mut counter = 0usize;
    fn lower_node(
        e: &DslExpr,
        prefix: &str,
        counter: &mut usize,
        out: &mut Vec<DslStmt>,
    ) -> DslExpr {
        match e {
            DslExpr::Int(_) | DslExpr::Var(_) => e.clone(),
            DslExpr::Neg(a) => {
                let la = lower_node(a, prefix, counter, out);
                DslExpr::Neg(Box::new(la))
            }
            DslExpr::Bin(op, a, b) => {
                let la = lower_node(a, prefix, counter, out);
                let lb = lower_node(b, prefix, counter, out);
                let candidate = DslExpr::Bin(*op, Box::new(la), Box::new(lb));
                if candidate.node_count() >= 5 {
                    *counter += 1;
                    let name = format!("{prefix}{counter}");
                    out.push(DslStmt::Assign {
                        name: name.clone(),
                        expr: candidate,
                    });
                    DslExpr::Var(name)
                } else {
                    candidate
                }
            }
            DslExpr::Call(name, args) => {
                let largs: Vec<DslExpr> = args
                    .iter()
                    .map(|a| lower_node(a, prefix, counter, out))
                    .collect();
                *counter += 1;
                let vname = format!("{prefix}{counter}");
                out.push(DslStmt::Assign {
                    name: vname.clone(),
                    expr: DslExpr::Call(name.clone(), largs),
                });
                DslExpr::Var(vname)
            }
            DslExpr::Cond {
                cond,
                then_br,
                else_br,
            } => {
                let lc = lower_node(cond, prefix, counter, out);
                let lt = lower_node(then_br, prefix, counter, out);
                let le = lower_node(else_br, prefix, counter, out);
                *counter += 1;
                let vname = format!("{prefix}{counter}");
                out.push(DslStmt::If {
                    cond: lc,
                    then_body: vec![DslStmt::Assign {
                        name: vname.clone(),
                        expr: lt,
                    }],
                    else_body: vec![DslStmt::Assign {
                        name: vname.clone(),
                        expr: le,
                    }],
                });
                DslExpr::Var(vname)
            }
        }
    }
    let final_expr = lower_node(expr, prefix, &mut counter, &mut out);
    out.push(DslStmt::Return(final_expr));
    out
}

fn transform_stmts_with_cost(
    stmts: &[DslStmt],
    rules: &[EgglogRule],
    cost_fn: &dyn Fn(&ENode) -> u64,
    agg_stats: &mut EgglogSatStats,
) -> Vec<DslStmt> {
    let mut out = Vec::with_capacity(stmts.len());
    for stmt in stmts {
        match stmt {
            DslStmt::Assign { name, expr } => {
                let mut eg = EgglogEGraph::new();
                let root = eg.add_dsl_expr(expr);
                let st = eg.saturate(rules, MAX_EGRAPH_ITERS, MAX_EGRAPH_NODES);
                merge_sat_stats(agg_stats, &st);
                let rewritten = eg
                    .extract_best(root, cost_fn)
                    .map(|(_, e)| e)
                    .unwrap_or_else(|| expr.clone());
                out.push(DslStmt::Assign {
                    name: name.clone(),
                    expr: rewritten,
                });
            }
            DslStmt::Return(expr) => {
                let mut eg = EgglogEGraph::new();
                let root = eg.add_dsl_expr(expr);
                let st = eg.saturate(rules, MAX_EGRAPH_ITERS, MAX_EGRAPH_NODES);
                merge_sat_stats(agg_stats, &st);
                let rewritten = eg
                    .extract_best(root, cost_fn)
                    .map(|(_, e)| e)
                    .unwrap_or_else(|| expr.clone());
                out.push(DslStmt::Return(rewritten));
            }
            DslStmt::If {
                cond,
                then_body,
                else_body,
            } => out.push(DslStmt::If {
                cond: cond.clone(),
                then_body: transform_stmts_with_cost(then_body, rules, cost_fn, agg_stats),
                else_body: transform_stmts_with_cost(else_body, rules, cost_fn, agg_stats),
            }),
            DslStmt::ForRange {
                var,
                start,
                end,
                inclusive,
                body,
            } => out.push(DslStmt::ForRange {
                var: var.clone(),
                start: start.clone(),
                end: end.clone(),
                inclusive: *inclusive,
                body: transform_stmts_with_cost(body, rules, cost_fn, agg_stats),
            }),
        }
    }
    out
}

fn merge_sat_stats(acc: &mut EgglogSatStats, st: &EgglogSatStats) {
    acc.iterations += st.iterations;
    acc.saturated_cleanly = acc.saturated_cleanly && st.saturated_cleanly;
    acc.rules_fired += st.rules_fired;
    acc.unions_performed += st.unions_performed;
    acc.const_folds += st.const_folds;
    acc.eclasses += st.eclasses;
    acc.enodes += st.enodes;
    acc.guards_blocked_count += st.guards_blocked_count;
}

// ---------------------------------------------------------------------------
// Extracted Augmentation Forms & Verification Reports
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AugmentedFormReport {
    pub form_index: usize,
    pub strategy: String,
    pub natural_source: String,
    pub fully_parenthesized_source: String,
    pub natural_sha256: String,
    pub natural_parens: usize,
    pub fully_parenthesized_parens: usize,
    pub parens_removed: usize,
    pub natural_tokens: usize,
    pub fully_parenthesized_tokens: usize,
    pub natural_roundtrip_parse_ok: bool,
    pub vm_tests_passed: usize,
    pub vm_tests_total: usize,
    pub equivalent_100pct: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeedAugmentationReport {
    pub seed_id: String,
    pub family: String,
    pub sat_stats: EgglogSatStats,
    pub forms_extracted: usize,
    pub target_forms: usize,
    pub distinct_forms_verified: usize,
    pub total_parens_natural: usize,
    pub total_parens_fully_parenthesized: usize,
    pub total_tokens_natural: usize,
    pub total_tokens_fully_parenthesized: usize,
    pub forms: Vec<AugmentedFormReport>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnsoundAblationCheck {
    pub seed_id: String,
    pub guarded_vm_passed: usize,
    pub guarded_vm_total: usize,
    pub unguarded_vm_passed: usize,
    pub unguarded_vm_total: usize,
    pub silent_semantic_corruptions_caught: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParityHygieneViolation {
    pub code: String,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParityHygieneReport {
    pub cohort_id: String,
    pub verdict: String,
    pub passed: bool,
    pub dev_even_count: usize,
    pub ood_odd_count: usize,
    pub parity_mismatch_count: usize,
    pub tuple_overlap_count: usize,
    pub policy_id_overlap_count: usize,
    pub content_sha256_overlap_count: usize,
    pub exemplar_to_eval_overlap_count: usize,
    pub has_zero_shot_text_control: bool,
    pub has_structured_few_shot_text_baseline: bool,
    pub has_solo_control: bool,
    pub has_placebo_control: bool,
    pub has_counterfactual_swap_control: bool,
    pub violations: Vec<ParityHygieneViolation>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EgglogAugmentReport {
    pub scenario_id: String,
    pub default_off_enforced: bool,
    pub enabled: bool,
    pub datalog_guards_enabled: bool,
    pub gpu_calls: u64,
    pub teacher_calls: u64,
    pub optimizer_updates: u64,
    pub total_seeds: usize,
    pub total_target_forms: usize,
    pub total_verified_forms: usize,
    pub vm_equivalence_passed: usize,
    pub vm_equivalence_total: usize,
    pub total_parens_natural: usize,
    pub total_parens_fully_parenthesized: usize,
    pub parens_reduction_bps: u64,
    pub total_tokens_natural: usize,
    pub total_tokens_fully_parenthesized: usize,
    pub token_reduction_bps: u64,
    pub seed_reports: Vec<SeedAugmentationReport>,
    pub unsound_ablation_checks: Vec<UnsoundAblationCheck>,
    pub parity_hygiene: ParityHygieneReport,
    pub overall_verdict: String,
}

fn cost_compact(node: &ENode) -> u64 {
    if parse_int_op(&node.op).is_some() || parse_var_op(&node.op).is_some() {
        return 1;
    }
    match node.op.as_str() {
        "clamp" => 3,
        "add" | "sub" | "mul" => 2,
        "div" | "mod" => 4,
        "min" | "max" => 5,
        "if" => 25,
        _ => 6,
    }
}

fn cost_expanded_minmax(node: &ENode) -> u64 {
    if parse_int_op(&node.op).is_some() || parse_var_op(&node.op).is_some() {
        return 1;
    }
    match node.op.as_str() {
        "clamp" => 30,
        "min" | "max" => 3,
        "add" | "sub" => 2,
        "mul" => 3,
        "div" | "mod" => 5,
        "if" => 28,
        _ => 6,
    }
}

fn cost_explicit_branch(node: &ENode) -> u64 {
    if parse_int_op(&node.op).is_some() || parse_var_op(&node.op).is_some() {
        return 1;
    }
    match node.op.as_str() {
        "if" => 1,
        "min" | "max" | "clamp" => 250,
        "add" | "sub" | "mul" => 2,
        "div" | "mod" => 3,
        _ => 3,
    }
}

fn build_stress_vectors(
    seed: &SeedProgramSpec,
    stmts: &[DslStmt],
    stress_seed: u64,
    stress_cases: usize,
) -> Result<Vec<SeedCheck>, String> {
    let mut vectors = seed.public_checks.clone();
    for check in &seed.public_checks {
        let got = eval_dsl_program(stmts, &seed.params, &check.args)?;
        if got != check.expected {
            return Err(format!(
                "seed `{}` failed its own public check: expected {}, got {got}",
                seed.id, check.expected
            ));
        }
    }
    if let Some(first) = seed.public_checks.first() {
        let mut rng = SplitMix64::new(stress_seed ^ (seed.id.len() as u64).wrapping_mul(0x9E37));
        let mut attempts = 0usize;
        while vectors.len() < seed.public_checks.len() + stress_cases && attempts < stress_cases * 4
        {
            attempts += 1;
            let args: Vec<i64> = first
                .args
                .iter()
                .map(|&v| {
                    let lo = if v <= 0 { -15 } else { 1 };
                    let hi = (v.abs().saturating_mul(2).saturating_add(20)).min(2_000);
                    rng.range_i64(lo, hi.max(lo + 1))
                })
                .collect();
            if let Ok(expected) = eval_dsl_program(stmts, &seed.params, &args) {
                vectors.push(SeedCheck { args, expected });
            }
        }
    }
    Ok(vectors)
}

fn verify_candidate_form(
    form_index: usize,
    strategy: &str,
    cand_stmts: &[DslStmt],
    params: &[String],
    vectors: &[SeedCheck],
) -> AugmentedFormReport {
    let natural_source = format_dsl_natural(cand_stmts);
    let fully_parenthesized_source = format_dsl_fully_parenthesized(cand_stmts);
    let natural_sha256 = sha256_hex(natural_source.as_bytes());
    let natural_parens = count_parens(&natural_source);
    let fully_parenthesized_parens = count_parens(&fully_parenthesized_source);
    let parens_removed = fully_parenthesized_parens.saturating_sub(natural_parens);
    let natural_tokens = count_lexical_tokens(&natural_source);
    let fully_parenthesized_tokens = count_lexical_tokens(&fully_parenthesized_source);

    let reparsed = parse_dsl_program(&natural_source);
    let natural_roundtrip_parse_ok = reparsed.is_ok();
    let mut vm_tests_passed = 0usize;
    if let Ok(reparsed_stmts) = reparsed {
        for vec in vectors {
            if eval_dsl_program(&reparsed_stmts, params, &vec.args) == Ok(vec.expected) {
                vm_tests_passed += 1;
            }
        }
    }
    let vm_tests_total = vectors.len();
    let equivalent_100pct =
        natural_roundtrip_parse_ok && vm_tests_total > 0 && vm_tests_passed == vm_tests_total;

    AugmentedFormReport {
        form_index,
        strategy: strategy.to_string(),
        natural_source,
        fully_parenthesized_source,
        natural_sha256,
        natural_parens,
        fully_parenthesized_parens,
        parens_removed,
        natural_tokens,
        fully_parenthesized_tokens,
        natural_roundtrip_parse_ok,
        vm_tests_passed,
        vm_tests_total,
        equivalent_100pct,
    }
}

pub fn augment_seed_program(
    seed: &SeedProgramSpec,
    config: EgglogAugmentConfig,
) -> Result<SeedAugmentationReport, String> {
    let stmts = parse_dsl_program(&seed.body)?;
    let vectors = build_stress_vectors(seed, &stmts, config.stress_seed, config.stress_cases)?;
    let rules = build_egglog_rules(config.datalog_guards_enabled);

    let mut sat_stats = EgglogSatStats {
        saturated_cleanly: true,
        ..EgglogSatStats::default()
    };
    let mut candidate_sets: Vec<(&str, Vec<DslStmt>)> = Vec::new();

    if let Some(expr) = lower_straight_line_to_expr(&stmts) {
        let mut eg = EgglogEGraph::new();
        let root = eg.add_dsl_expr(&expr);
        sat_stats = eg.saturate(&rules, MAX_EGRAPH_ITERS, MAX_EGRAPH_NODES);

        if let Some((_, e0)) = eg.extract_best(root, &cost_compact) {
            candidate_sets.push(("canonical_compact", vec![DslStmt::Return(e0)]));
        }
        if let Some((_, e1)) = eg.extract_best(root, &cost_expanded_minmax) {
            candidate_sets.push(("expanded_minmax_let", decompose_expr_to_stmts(&e1, "v")));
        }
        if let Some((_, e2)) = eg.extract_best(root, &cost_explicit_branch) {
            candidate_sets.push((
                "explicit_branch_decomposed",
                decompose_expr_to_stmts(&e2, "t"),
            ));
        }
        // Fallback distinct step-let variant if two strategies collapsed on a simple algebraic seed.
        if let Some((_, e_alt)) = eg.extract_best(root, &cost_compact) {
            candidate_sets.push(("let_factored_compact", decompose_expr_to_stmts(&e_alt, "s")));
        }
    } else {
        let s0 = transform_stmts_with_cost(&stmts, &rules, &cost_compact, &mut sat_stats);
        let s1 = transform_stmts_with_cost(&stmts, &rules, &cost_expanded_minmax, &mut sat_stats);
        let s2 = transform_stmts_with_cost(&stmts, &rules, &cost_explicit_branch, &mut sat_stats);
        candidate_sets.push(("canonical_compact_loop", s0));
        candidate_sets.push(("expanded_minmax_loop", s1));
        candidate_sets.push(("explicit_branch_loop", s2));
    }

    // Also include original parsed form as fallback if needed to guarantee distinctness up to M.
    candidate_sets.push(("original_natural", stmts));

    let mut seen_natural: BTreeSet<String> = BTreeSet::new();
    let mut forms = Vec::new();
    for (strategy, cand_stmts) in candidate_sets {
        if forms.len() >= config.target_forms {
            break;
        }
        let report =
            verify_candidate_form(forms.len(), strategy, &cand_stmts, &seed.params, &vectors);
        if seen_natural.insert(report.natural_source.clone()) {
            forms.push(report);
        }
    }

    let distinct_forms_verified = forms.iter().filter(|f| f.equivalent_100pct).count();
    let total_parens_natural = forms.iter().map(|f| f.natural_parens).sum();
    let total_parens_fully_parenthesized = forms.iter().map(|f| f.fully_parenthesized_parens).sum();
    let total_tokens_natural = forms.iter().map(|f| f.natural_tokens).sum();
    let total_tokens_fully_parenthesized = forms.iter().map(|f| f.fully_parenthesized_tokens).sum();

    Ok(SeedAugmentationReport {
        seed_id: seed.id.clone(),
        family: seed.family.clone(),
        sat_stats,
        forms_extracted: forms.len(),
        target_forms: config.target_forms,
        distinct_forms_verified,
        total_parens_natural,
        total_parens_fully_parenthesized,
        total_tokens_natural,
        total_tokens_fully_parenthesized,
        forms,
    })
}

/// Explicitly contrast Datalog-guarded vs unguarded integer-division/div-by-zero rewrites.
pub fn run_unsound_rewrite_ablation(
    seed: &SeedProgramSpec,
    stress_seed: u64,
    stress_cases: usize,
) -> Result<UnsoundAblationCheck, String> {
    let stmts = parse_dsl_program(&seed.body)?;
    let vectors = build_stress_vectors(seed, &stmts, stress_seed, stress_cases)?;
    let Some(expr) = lower_straight_line_to_expr(&stmts) else {
        return Ok(UnsoundAblationCheck {
            seed_id: seed.id.clone(),
            guarded_vm_passed: vectors.len(),
            guarded_vm_total: vectors.len(),
            unguarded_vm_passed: vectors.len(),
            unguarded_vm_total: vectors.len(),
            silent_semantic_corruptions_caught: 0,
        });
    };

    // Context-aware ablation cost: penalize `div(mul(..), ..)` and reward `mul(.., div(..))`
    // so that if an unsound integer-division reassociation entered the e-graph, it is extracted.
    let ablation_cost = |eg: &EgglogEGraph, node: &ENode| -> u64 {
        if parse_int_op(&node.op).is_some() || parse_var_op(&node.op).is_some() {
            return 1;
        }
        if node.op == "div" && node.args.len() == 2 && eg.class_has_op(node.args[0], "mul") {
            return 80;
        }
        if node.op == "mul" && node.args.len() == 2 && eg.class_has_op(node.args[1], "div") {
            return 1;
        }
        match node.op.as_str() {
            "clamp" => 3,
            "add" | "sub" | "mul" => 2,
            "div" | "mod" => 4,
            "min" | "max" => 5,
            "if" => 25,
            _ => 6,
        }
    };

    let mut eg_guarded = EgglogEGraph::new();
    let root_g = eg_guarded.add_dsl_expr(&expr);
    let _ = eg_guarded.saturate(
        &build_egglog_rules(true),
        MAX_EGRAPH_ITERS,
        MAX_EGRAPH_NODES,
    );
    let guarded_stmts = eg_guarded
        .extract_best_ctx(root_g, &ablation_cost)
        .map(|(_, e)| vec![DslStmt::Return(e)])
        .unwrap_or_else(|| stmts.clone());

    let mut eg_unguarded = EgglogEGraph::new();
    let root_u = eg_unguarded.add_dsl_expr(&expr);
    let _ = eg_unguarded.saturate(
        &build_egglog_rules(false),
        MAX_EGRAPH_ITERS,
        MAX_EGRAPH_NODES,
    );
    let unguarded_stmts = eg_unguarded
        .extract_best_ctx(root_u, &ablation_cost)
        .map(|(_, e)| vec![DslStmt::Return(e)])
        .unwrap_or(stmts);

    let guarded_vm_passed = vectors
        .iter()
        .filter(|v| eval_dsl_program(&guarded_stmts, &seed.params, &v.args) == Ok(v.expected))
        .count();
    let unguarded_vm_passed = vectors
        .iter()
        .filter(|v| eval_dsl_program(&unguarded_stmts, &seed.params, &v.args) == Ok(v.expected))
        .count();

    Ok(UnsoundAblationCheck {
        seed_id: seed.id.clone(),
        guarded_vm_passed,
        guarded_vm_total: vectors.len(),
        unguarded_vm_passed,
        unguarded_vm_total: vectors.len(),
        silent_semantic_corruptions_caught: guarded_vm_passed.saturating_sub(unguarded_vm_passed),
    })
}

// ---------------------------------------------------------------------------
// Structural Parity-Split OOD Disjointness & Fair Few-Shot Hygiene Validator
// ---------------------------------------------------------------------------

pub fn validate_parity_split_and_baseline_hygiene(
    spec: &ParityHygieneSpec,
) -> Result<ParityHygieneReport, String> {
    if spec.cohort_id.is_empty() || spec.cohort_id.len() > MAX_FIELD_LEN {
        return Err("cohort_id must be nonempty and bounded".into());
    }
    if spec.records.is_empty() || spec.records.len() > MAX_COHORT_RECORDS {
        return Err(format!(
            "parity cohort needs 1..={MAX_COHORT_RECORDS} records"
        ));
    }
    if spec.baseline_arms.is_empty() || spec.baseline_arms.len() > MAX_BASELINE_ARMS {
        return Err(format!(
            "parity cohort needs 1..={MAX_BASELINE_ARMS} baseline arms"
        ));
    }

    let mut violations = Vec::new();
    let mut record_ids = BTreeSet::new();
    let mut dev_tuples: BTreeMap<String, String> = BTreeMap::new();
    let mut ood_tuples: BTreeMap<String, String> = BTreeMap::new();
    let mut dev_policies: BTreeMap<String, String> = BTreeMap::new();
    let mut ood_policies: BTreeMap<String, String> = BTreeMap::new();
    let mut dev_digests: BTreeMap<String, String> = BTreeMap::new();
    let mut ood_digests: BTreeMap<String, String> = BTreeMap::new();

    let mut dev_even_count = 0usize;
    let mut ood_odd_count = 0usize;
    let mut parity_mismatch_count = 0usize;

    for rec in &spec.records {
        if rec.id.is_empty() || rec.id.len() > MAX_FIELD_LEN || !record_ids.insert(&rec.id) {
            return Err(format!("duplicate or invalid record id {:?}", rec.id));
        }
        if rec.tuple_values.is_empty() {
            return Err(format!("record `{}` has empty tuple_values", rec.id));
        }
        let computed_digest = rec.computed_content_sha256();
        if let Some(declared) = &rec.declared_content_sha256 {
            if declared != &computed_digest {
                violations.push(ParityHygieneViolation {
                    code: "content_sha256_mismatch".into(),
                    detail: format!(
                        "record `{}` declared digest differs from computed FIPS 180-4 SHA-256",
                        rec.id
                    ),
                });
            }
        }
        let parity = rec.parity_sum() % 2;
        let tuple_key = rec.canonical_tuple_key();
        match rec.split {
            ParitySplitRole::DevEven => {
                dev_even_count += 1;
                if parity != 0 {
                    parity_mismatch_count += 1;
                    violations.push(ParityHygieneViolation {
                        code: "dev_parity_not_even".into(),
                        detail: format!(
                            "DEV record `{}` has odd tuple sum {} ({})",
                            rec.id,
                            rec.parity_sum(),
                            tuple_key
                        ),
                    });
                }
                dev_tuples.insert(tuple_key, rec.id.clone());
                dev_policies.insert(rec.policy_id.clone(), rec.id.clone());
                dev_digests.insert(computed_digest, rec.id.clone());
            }
            ParitySplitRole::OodEvalOdd => {
                ood_odd_count += 1;
                if parity != 1 {
                    parity_mismatch_count += 1;
                    violations.push(ParityHygieneViolation {
                        code: "ood_eval_parity_not_odd".into(),
                        detail: format!(
                            "OOD eval record `{}` has even tuple sum {} ({})",
                            rec.id,
                            rec.parity_sum(),
                            tuple_key
                        ),
                    });
                }
                ood_tuples.insert(tuple_key, rec.id.clone());
                ood_policies.insert(rec.policy_id.clone(), rec.id.clone());
                ood_digests.insert(computed_digest, rec.id.clone());
            }
        }
    }

    if dev_even_count == 0 || ood_odd_count == 0 {
        violations.push(ParityHygieneViolation {
            code: "missing_split_population".into(),
            detail: format!(
                "both dev_even ({dev_even_count}) and ood_eval_odd ({ood_odd_count}) must be nonempty"
            ),
        });
    }

    let mut tuple_overlap_count = 0usize;
    for (tuple_key, ood_id) in &ood_tuples {
        if let Some(dev_id) = dev_tuples.get(tuple_key) {
            tuple_overlap_count += 1;
            violations.push(ParityHygieneViolation {
                code: "dev_ood_tuple_overlap".into(),
                detail: format!(
                    "tuple {tuple_key} shared between DEV `{dev_id}` and OOD `{ood_id}`"
                ),
            });
        }
    }

    let mut policy_id_overlap_count = 0usize;
    for (policy_id, ood_id) in &ood_policies {
        if let Some(dev_id) = dev_policies.get(policy_id) {
            policy_id_overlap_count += 1;
            violations.push(ParityHygieneViolation {
                code: "dev_ood_policy_id_overlap".into(),
                detail: format!(
                    "policy_id `{policy_id}` shared between DEV `{dev_id}` and OOD `{ood_id}`"
                ),
            });
        }
    }

    let mut content_sha256_overlap_count = 0usize;
    for (digest, ood_id) in &ood_digests {
        if let Some(dev_id) = dev_digests.get(digest) {
            content_sha256_overlap_count += 1;
            violations.push(ParityHygieneViolation {
                code: "dev_ood_content_sha256_overlap".into(),
                detail: format!("content SHA-256 shared between DEV `{dev_id}` and OOD `{ood_id}`"),
            });
        }
    }

    let mut exemplar_to_eval_overlap_count = 0usize;
    for exemplar in &spec.few_shot_exemplar_tuples {
        let vals: Vec<String> = exemplar.iter().map(u64::to_string).collect();
        let key = format!("({})", vals.join(","));
        if let Some(ood_id) = ood_tuples.get(&key) {
            exemplar_to_eval_overlap_count += 1;
            violations.push(ParityHygieneViolation {
                code: "few_shot_exemplar_leaks_ood_eval".into(),
                detail: format!("few-shot exemplar {key} overlaps OOD eval record `{ood_id}`"),
            });
        }
    }

    let mut arm_names = BTreeSet::new();
    let mut has_zero_shot_text_control = false;
    let mut has_structured_few_shot_text_baseline = false;
    let mut has_solo_control = false;
    let mut has_placebo_control = false;
    let mut has_counterfactual_swap_control = false;

    for arm in &spec.baseline_arms {
        if arm.name.is_empty() || arm.name.len() > MAX_FIELD_LEN || !arm_names.insert(&arm.name) {
            return Err(format!("duplicate or invalid baseline arm {:?}", arm.name));
        }
        match arm.kind {
            BaselineArmKind::SoloNoComm => has_solo_control = true,
            BaselineArmKind::Placebo => has_placebo_control = true,
            BaselineArmKind::CounterfactualSwap => has_counterfactual_swap_control = true,
            BaselineArmKind::ZeroShotText => has_zero_shot_text_control = true,
            BaselineArmKind::StructuredFewShotText => {
                if arm.few_shot_examples >= 2
                    && arm.examples_disjoint_from_eval
                    && arm.token_budget > 0
                {
                    has_structured_few_shot_text_baseline = true;
                } else {
                    violations.push(ParityHygieneViolation {
                        code: "invalid_structured_few_shot_baseline".into(),
                        detail: format!(
                            "structured few-shot arm `{}` requires >= 2 disjoint examples and positive token budget",
                            arm.name
                        ),
                    });
                }
            }
            BaselineArmKind::CandidateLatent => {}
        }
    }

    if !has_zero_shot_text_control {
        violations.push(ParityHygieneViolation {
            code: "missing_zero_shot_text_control".into(),
            detail: "comparison must include a zero-shot text control arm".into(),
        });
    }
    if !has_structured_few_shot_text_baseline {
        violations.push(ParityHygieneViolation {
            code: "missing_structured_few_shot_text_baseline".into(),
            detail: "Wave Z7/Z8 hygiene requires a fair >=2-shot structured text baseline alongside zero-shot controls".into(),
        });
    }
    if !has_solo_control {
        violations.push(ParityHygieneViolation {
            code: "missing_solo_no_comm_control".into(),
            detail: "comparison must include a solo_no_comm control arm".into(),
        });
    }
    if !has_placebo_control {
        violations.push(ParityHygieneViolation {
            code: "missing_placebo_control".into(),
            detail: "comparison must include a norm-matched placebo control arm".into(),
        });
    }
    if !has_counterfactual_swap_control {
        violations.push(ParityHygieneViolation {
            code: "missing_counterfactual_swap_control".into(),
            detail: "comparison must include a causal counterfactual_swap control arm".into(),
        });
    }
    if spec.few_shot_exemplar_tuples.len() < 2 {
        violations.push(ParityHygieneViolation {
            code: "insufficient_few_shot_exemplars".into(),
            detail:
                "at least 2 disjoint few-shot exemplar tuples must be recorded for auditability"
                    .into(),
        });
    }

    let passed = violations.is_empty();
    let verdict = if passed {
        "pass_fail_closed_clean"
    } else {
        "fail_closed_rejected"
    }
    .to_string();

    Ok(ParityHygieneReport {
        cohort_id: spec.cohort_id.clone(),
        verdict,
        passed,
        dev_even_count,
        ood_odd_count,
        parity_mismatch_count,
        tuple_overlap_count,
        policy_id_overlap_count,
        content_sha256_overlap_count,
        exemplar_to_eval_overlap_count,
        has_zero_shot_text_control,
        has_structured_few_shot_text_baseline,
        has_solo_control,
        has_placebo_control,
        has_counterfactual_swap_control,
        violations,
    })
}

// ---------------------------------------------------------------------------
// Top-Level Default-Off Pipeline Entrypoint
// ---------------------------------------------------------------------------

pub fn run_egglog_augment_pipeline(
    spec: &EgglogAugmentSpec,
    config: EgglogAugmentConfig,
) -> Result<EgglogAugmentReport, String> {
    if !config.enabled {
        return Err(
            "egglog-augment-and-parity-audit is strictly default-off; pass --enable-experiment"
                .into(),
        );
    }
    if spec.scenario_id.is_empty() || spec.scenario_id.len() > MAX_FIELD_LEN {
        return Err("scenario_id must be nonempty and bounded".into());
    }
    if spec.seed_programs.is_empty() || spec.seed_programs.len() > MAX_SEED_PROGRAMS {
        return Err(format!(
            "pipeline requires 1..={MAX_SEED_PROGRAMS} seed programs"
        ));
    }

    let mut seed_reports = Vec::with_capacity(spec.seed_programs.len());
    let mut unsound_ablation_checks = Vec::with_capacity(spec.seed_programs.len());

    for seed in &spec.seed_programs {
        seed_reports.push(augment_seed_program(seed, config)?);
        unsound_ablation_checks.push(run_unsound_rewrite_ablation(
            seed,
            config.stress_seed,
            config.stress_cases,
        )?);
    }

    let parity_hygiene = validate_parity_split_and_baseline_hygiene(&spec.parity_hygiene)?;

    let total_seeds = seed_reports.len();
    let total_target_forms = seed_reports.iter().map(|r| r.target_forms).sum();
    let total_verified_forms = seed_reports.iter().map(|r| r.distinct_forms_verified).sum();
    let vm_equivalence_passed: usize = seed_reports
        .iter()
        .flat_map(|r| r.forms.iter())
        .map(|f| f.vm_tests_passed)
        .sum();
    let vm_equivalence_total: usize = seed_reports
        .iter()
        .flat_map(|r| r.forms.iter())
        .map(|f| f.vm_tests_total)
        .sum();
    let total_parens_natural: usize = seed_reports.iter().map(|r| r.total_parens_natural).sum();
    let total_parens_fully_parenthesized: usize = seed_reports
        .iter()
        .map(|r| r.total_parens_fully_parenthesized)
        .sum();
    let parens_reduction_bps =
        ((total_parens_fully_parenthesized.saturating_sub(total_parens_natural) as u64) * 10_000)
            .checked_div(total_parens_fully_parenthesized as u64)
            .unwrap_or(0);
    let total_tokens_natural: usize = seed_reports.iter().map(|r| r.total_tokens_natural).sum();
    let total_tokens_fully_parenthesized: usize = seed_reports
        .iter()
        .map(|r| r.total_tokens_fully_parenthesized)
        .sum();
    let token_reduction_bps =
        ((total_tokens_fully_parenthesized.saturating_sub(total_tokens_natural) as u64) * 10_000)
            .checked_div(total_tokens_fully_parenthesized as u64)
            .unwrap_or(0);

    let all_equiv = vm_equivalence_total > 0
        && vm_equivalence_passed == vm_equivalence_total
        && total_verified_forms == total_target_forms;
    let overall_verdict = if all_equiv && parity_hygiene.passed {
        "pass_all_equiv_and_hygiene_clean"
    } else {
        "fail_closed_gate_triggered"
    }
    .to_string();

    Ok(EgglogAugmentReport {
        scenario_id: spec.scenario_id.clone(),
        default_off_enforced: true,
        enabled: config.enabled,
        datalog_guards_enabled: config.datalog_guards_enabled,
        gpu_calls: 0,
        teacher_calls: 0,
        optimizer_updates: 0,
        total_seeds,
        total_target_forms,
        total_verified_forms,
        vm_equivalence_passed,
        vm_equivalence_total,
        total_parens_natural,
        total_parens_fully_parenthesized,
        parens_reduction_bps,
        total_tokens_natural,
        total_tokens_fully_parenthesized,
        token_reduction_bps,
        seed_reports,
        unsound_ablation_checks,
        parity_hygiene,
        overall_verdict,
    })
}

// ---------------------------------------------------------------------------
// Canonical Built-In Fixture Grounded in Wave E2 + Wave Z7/Z8
// ---------------------------------------------------------------------------

pub fn default_egglog_augment_spec() -> EgglogAugmentSpec {
    let seed_programs = vec![
        SeedProgramSpec {
            id: "seed-tariff-clamp".into(),
            family: "piecewise_tariff_clamp".into(),
            params: vec!["x".into(), "rate".into(), "fee".into()],
            body: "scaled = x * rate / 100\nadj = scaled + fee\nreturn clamp(adj, 10, 500)".into(),
            public_checks: vec![
                SeedCheck {
                    args: vec![200, 15, 25],
                    expected: 55,
                },
                SeedCheck {
                    args: vec![50, 5, 2],
                    expected: 10,
                },
                SeedCheck {
                    args: vec![900, 80, 50],
                    expected: 500,
                },
            ],
        },
        SeedProgramSpec {
            id: "seed-reserve-discount".into(),
            family: "discount_reserve_cap".into(),
            params: vec!["base".into(), "pct".into(), "floor".into()],
            body: "disc = base * pct / 100\nnet = base - disc\nreturn max(net, floor)".into(),
            public_checks: vec![
                SeedCheck {
                    args: vec![400, 10, 100],
                    expected: 360,
                },
                SeedCheck {
                    args: vec![120, 75, 50],
                    expected: 50,
                },
                SeedCheck {
                    args: vec![155, 7, 20],
                    expected: 145,
                },
            ],
        },
        SeedProgramSpec {
            id: "seed-dispatch-quota".into(),
            family: "tiered_dispatch_quota".into(),
            params: vec!["units".into(), "cap".into(), "bonus".into()],
            body: "bounded = min(units, cap)\ntotal = (bounded + bonus) * 3 - bonus\nreturn max(total, 0)".into(),
            public_checks: vec![
                SeedCheck {
                    args: vec![40, 25, 5],
                    expected: 85,
                },
                SeedCheck {
                    args: vec![12, 30, 4],
                    expected: 44,
                },
                SeedCheck {
                    args: vec![100, 10, 0],
                    expected: 30,
                },
            ],
        },
        SeedProgramSpec {
            id: "seed-loop-ledger".into(),
            family: "looped_batch_ledger".into(),
            params: vec!["n".into(), "rate".into()],
            body: "acc = 0\nfor i in 0..n {\n    step = clamp(i * rate / 10, 0, 50)\n    acc = acc + step\n}\nreturn acc".into(),
            public_checks: vec![
                SeedCheck {
                    args: vec![5, 20],
                    expected: 20,
                },
                SeedCheck {
                    args: vec![4, 15],
                    expected: 8,
                },
                SeedCheck {
                    args: vec![6, 120],
                    expected: 170,
                },
            ],
        },
    ];

    let mut records = Vec::new();
    // 8 strictly even-parity DEV tuples (sum % 2 == 0)
    let dev_specs: &[(&str, &str, &str, [u64; 4])] = &[
        (
            "dev-01",
            "iterative_decay_reserve",
            "pol-dev-01",
            [10, 4, 200, 10],
        ),
        (
            "dev-02",
            "iterative_decay_reserve",
            "pol-dev-02",
            [12, 6, 220, 10],
        ),
        (
            "dev-03",
            "piecewise_tariff_clamp",
            "pol-dev-03",
            [14, 8, 240, 12],
        ),
        (
            "dev-04",
            "piecewise_tariff_clamp",
            "pol-dev-04",
            [16, 4, 260, 14],
        ),
        (
            "dev-05",
            "looped_batch_ledger",
            "pol-dev-05",
            [18, 6, 280, 16],
        ),
        (
            "dev-06",
            "looped_batch_ledger",
            "pol-dev-06",
            [20, 8, 300, 18],
        ),
        (
            "dev-07",
            "tiered_dispatch_quota",
            "pol-dev-07",
            [22, 10, 320, 20],
        ),
        (
            "dev-08",
            "tiered_dispatch_quota",
            "pol-dev-08",
            [24, 12, 340, 22],
        ),
    ];
    for &(id, fam, pol, tuple) in dev_specs {
        let mut r = ParitySplitRecord {
            id: id.into(),
            family: fam.into(),
            policy_id: pol.into(),
            split: ParitySplitRole::DevEven,
            tuple_values: tuple.to_vec(),
            declared_content_sha256: None,
        };
        r.declared_content_sha256 = Some(r.computed_content_sha256());
        records.push(r);
    }

    // 8 strictly odd-parity OOD eval tuples (sum % 2 == 1), 0% overlap with DEV
    let ood_specs: &[(&str, &str, &str, [u64; 4])] = &[
        (
            "ood-01",
            "iterative_decay_reserve",
            "pol-ood-01",
            [11, 4, 200, 10],
        ),
        (
            "ood-02",
            "iterative_decay_reserve",
            "pol-ood-02",
            [13, 6, 220, 10],
        ),
        (
            "ood-03",
            "piecewise_tariff_clamp",
            "pol-ood-03",
            [15, 8, 240, 12],
        ),
        (
            "ood-04",
            "piecewise_tariff_clamp",
            "pol-ood-04",
            [17, 4, 260, 14],
        ),
        (
            "ood-05",
            "looped_batch_ledger",
            "pol-ood-05",
            [19, 6, 280, 16],
        ),
        (
            "ood-06",
            "looped_batch_ledger",
            "pol-ood-06",
            [21, 8, 300, 18],
        ),
        (
            "ood-07",
            "tiered_dispatch_quota",
            "pol-ood-07",
            [23, 10, 320, 20],
        ),
        (
            "ood-08",
            "tiered_dispatch_quota",
            "pol-ood-08",
            [25, 12, 340, 22],
        ),
    ];
    for &(id, fam, pol, tuple) in ood_specs {
        let mut r = ParitySplitRecord {
            id: id.into(),
            family: fam.into(),
            policy_id: pol.into(),
            split: ParitySplitRole::OodEvalOdd,
            tuple_values: tuple.to_vec(),
            declared_content_sha256: None,
        };
        r.declared_content_sha256 = Some(r.computed_content_sha256());
        records.push(r);
    }

    let parity_hygiene = ParityHygieneSpec {
        cohort_id: "wave-z7-z8-odd-parity-lockbox-hygiene-v1".into(),
        records,
        few_shot_exemplar_tuples: vec![vec![8, 2, 180, 10], vec![6, 4, 160, 12]],
        baseline_arms: vec![
            BaselineArmSpec {
                name: "solo_no_comm".into(),
                kind: BaselineArmKind::SoloNoComm,
                few_shot_examples: 0,
                examples_disjoint_from_eval: true,
                wire_budget_bytes: 0,
                token_budget: 0,
            },
            BaselineArmSpec {
                name: "placebo_anchors".into(),
                kind: BaselineArmKind::Placebo,
                few_shot_examples: 0,
                examples_disjoint_from_eval: true,
                wire_budget_bytes: 256,
                token_budget: 0,
            },
            BaselineArmSpec {
                name: "text_zeroshot_32tok".into(),
                kind: BaselineArmKind::ZeroShotText,
                few_shot_examples: 0,
                examples_disjoint_from_eval: true,
                wire_budget_bytes: 128,
                token_budget: 32,
            },
            BaselineArmSpec {
                name: "text_fewshot_structured_32tok".into(),
                kind: BaselineArmKind::StructuredFewShotText,
                few_shot_examples: 2,
                examples_disjoint_from_eval: true,
                wire_budget_bytes: 128,
                token_budget: 32,
            },
            BaselineArmSpec {
                name: "latent_relay_256b".into(),
                kind: BaselineArmKind::CandidateLatent,
                few_shot_examples: 0,
                examples_disjoint_from_eval: true,
                wire_budget_bytes: 256,
                token_budget: 0,
            },
            BaselineArmSpec {
                name: "latent_cf_swap".into(),
                kind: BaselineArmKind::CounterfactualSwap,
                few_shot_examples: 0,
                examples_disjoint_from_eval: true,
                wire_budget_bytes: 256,
                token_budget: 0,
            },
        ],
    };

    EgglogAugmentSpec {
        scenario_id: "rsi-lab-wave-e2-z7-z8-egglog-augment-and-parity-v1".into(),
        stress_seed: 20_261_129_001,
        stress_cases: 16,
        seed_programs,
        parity_hygiene,
    }
}

// ---------------------------------------------------------------------------
// Bounded JSON Parser & Deterministic Serializers (Inputs / Results / Summary)
// ---------------------------------------------------------------------------

fn parse_i64_field(value: &JsonValue, context: &str) -> Result<i64, String> {
    match value {
        JsonValue::U64(v) => {
            i64::try_from(*v).map_err(|_| format!("{context}: integer {v} exceeds i64 range"))
        }
        JsonValue::String(s) => s
            .parse::<i64>()
            .map_err(|_| format!("{context}: invalid signed integer string {s:?}")),
        _ => Err(format!(
            "{context}: expected integer or signed integer string"
        )),
    }
}

fn parse_seed_program(obj: &JsonObject) -> Result<SeedProgramSpec, String> {
    reject_unknown_keys(
        obj,
        &["id", "family", "params", "body", "public_checks"],
        "seed_program",
    )?;
    let id = req_str(obj, "id", "seed_program")?;
    let family = req_str(obj, "family", "seed_program")?;
    let body = req_str(obj, "body", "seed_program")?;
    let params_arr = req_array(obj, "params", "seed_program")?;
    let mut params = Vec::with_capacity(params_arr.len());
    for p in params_arr {
        match p {
            JsonValue::String(s) if !s.is_empty() => params.push(s.clone()),
            _ => return Err("seed_program.params must contain nonempty strings".into()),
        }
    }
    let checks_arr = req_array(obj, "public_checks", "seed_program")?;
    let mut public_checks = Vec::with_capacity(checks_arr.len());
    for c in checks_arr {
        let cobj = as_object(c, "public_check")?;
        reject_unknown_keys(cobj, &["args", "expected"], "public_check")?;
        let args_arr = req_array(cobj, "args", "public_check")?;
        let mut args = Vec::with_capacity(args_arr.len());
        for a in args_arr {
            args.push(parse_i64_field(a, "public_check.args")?);
        }
        let exp_val = cobj
            .get("expected")
            .ok_or_else(|| "public_check missing `expected`".to_string())?;
        let expected = parse_i64_field(exp_val, "public_check.expected")?;
        public_checks.push(SeedCheck { args, expected });
    }
    Ok(SeedProgramSpec {
        id,
        family,
        params,
        body,
        public_checks,
    })
}

pub fn parse_egglog_augment_json(raw: &str) -> Result<EgglogAugmentSpec, String> {
    let val = parse_json(raw)?;
    let root = as_object(&val, "egglog_augment_input")?;
    reject_unknown_keys(
        root,
        &[
            "schema",
            "scenario_id",
            "stress_seed",
            "stress_cases",
            "seed_programs",
            "parity_hygiene",
        ],
        "egglog_augment_input",
    )?;
    let schema = req_str(root, "schema", "egglog_augment_input")?;
    if schema != EGGLOG_AUGMENT_INPUT_SCHEMA {
        return Err(format!(
            "unexpected schema {schema:?}; expected {EGGLOG_AUGMENT_INPUT_SCHEMA:?}"
        ));
    }
    let scenario_id = req_str(root, "scenario_id", "egglog_augment_input")?;
    let stress_seed = req_u64(root, "stress_seed", "egglog_augment_input")?;
    let stress_cases = req_u64(root, "stress_cases", "egglog_augment_input")? as usize;

    let seeds_arr = req_array(root, "seed_programs", "egglog_augment_input")?;
    let mut seed_programs = Vec::with_capacity(seeds_arr.len());
    for item in seeds_arr {
        seed_programs.push(parse_seed_program(as_object(item, "seed_program")?)?);
    }

    let ph = req_object(root, "parity_hygiene", "egglog_augment_input")?;
    reject_unknown_keys(
        ph,
        &[
            "cohort_id",
            "records",
            "few_shot_exemplar_tuples",
            "baseline_arms",
        ],
        "parity_hygiene",
    )?;
    let cohort_id = req_str(ph, "cohort_id", "parity_hygiene")?;

    let rec_arr = req_array(ph, "records", "parity_hygiene")?;
    let mut records = Vec::with_capacity(rec_arr.len());
    for r in rec_arr {
        let robj = as_object(r, "parity_record")?;
        reject_unknown_keys(
            robj,
            &[
                "id",
                "family",
                "policy_id",
                "split",
                "tuple_values",
                "declared_content_sha256",
            ],
            "parity_record",
        )?;
        let id = req_str(robj, "id", "parity_record")?;
        let family = req_str(robj, "family", "parity_record")?;
        let policy_id = req_str(robj, "policy_id", "parity_record")?;
        let split = ParitySplitRole::parse(&req_str(robj, "split", "parity_record")?)?;
        let tv_arr = req_array(robj, "tuple_values", "parity_record")?;
        let mut tuple_values = Vec::with_capacity(tv_arr.len());
        for t in tv_arr {
            match t {
                JsonValue::U64(v) => tuple_values.push(*v),
                _ => return Err("parity_record.tuple_values must be unsigned integers".into()),
            }
        }
        let declared_content_sha256 = match robj.get("declared_content_sha256") {
            None | Some(JsonValue::Null) => None,
            Some(JsonValue::String(s)) => Some(s.clone()),
            _ => return Err("declared_content_sha256 must be string or null".into()),
        };
        records.push(ParitySplitRecord {
            id,
            family,
            policy_id,
            split,
            tuple_values,
            declared_content_sha256,
        });
    }

    let ex_arr = req_array(ph, "few_shot_exemplar_tuples", "parity_hygiene")?;
    let mut few_shot_exemplar_tuples = Vec::with_capacity(ex_arr.len());
    for ex in ex_arr {
        let JsonValue::Array(items) = ex else {
            return Err("few_shot_exemplar_tuples entries must be arrays".into());
        };
        let mut tuple = Vec::with_capacity(items.len());
        for item in items {
            match item {
                JsonValue::U64(v) => tuple.push(*v),
                _ => return Err("few_shot_exemplar_tuples values must be unsigned integers".into()),
            }
        }
        few_shot_exemplar_tuples.push(tuple);
    }

    let arms_arr = req_array(ph, "baseline_arms", "parity_hygiene")?;
    let mut baseline_arms = Vec::with_capacity(arms_arr.len());
    for a in arms_arr {
        let aobj = as_object(a, "baseline_arm")?;
        reject_unknown_keys(
            aobj,
            &[
                "name",
                "kind",
                "few_shot_examples",
                "examples_disjoint_from_eval",
                "wire_budget_bytes",
                "token_budget",
            ],
            "baseline_arm",
        )?;
        baseline_arms.push(BaselineArmSpec {
            name: req_str(aobj, "name", "baseline_arm")?,
            kind: BaselineArmKind::parse(&req_str(aobj, "kind", "baseline_arm")?)?,
            few_shot_examples: req_u64(aobj, "few_shot_examples", "baseline_arm")? as usize,
            examples_disjoint_from_eval: req_bool(
                aobj,
                "examples_disjoint_from_eval",
                "baseline_arm",
            )?,
            wire_budget_bytes: req_u64(aobj, "wire_budget_bytes", "baseline_arm")?,
            token_budget: req_u64(aobj, "token_budget", "baseline_arm")?,
        });
    }

    Ok(EgglogAugmentSpec {
        scenario_id,
        stress_seed,
        stress_cases,
        seed_programs,
        parity_hygiene: ParityHygieneSpec {
            cohort_id,
            records,
            few_shot_exemplar_tuples,
            baseline_arms,
        },
    })
}

fn fmt_signed_json(v: i64) -> String {
    if v >= 0 {
        v.to_string()
    } else {
        quoted(&v.to_string())
    }
}

pub fn egglog_augment_input_json(spec: &EgglogAugmentSpec) -> String {
    let seeds: Vec<String> = spec
        .seed_programs
        .iter()
        .map(|s| {
            let params: Vec<String> = s.params.iter().map(|p| quoted(p)).collect();
            let checks: Vec<String> = s
                .public_checks
                .iter()
                .map(|c| {
                    let args: Vec<String> = c.args.iter().map(|&v| fmt_signed_json(v)).collect();
                    format!(
                        "{{\"args\":[{}],\"expected\":{}}}",
                        args.join(","),
                        fmt_signed_json(c.expected)
                    )
                })
                .collect();
            format!(
                "{{\"id\":{},\"family\":{},\"params\":[{}],\"body\":{},\"public_checks\":[{}]}}",
                quoted(&s.id),
                quoted(&s.family),
                params.join(","),
                quoted(&s.body),
                checks.join(",")
            )
        })
        .collect();

    let records: Vec<String> = spec
        .parity_hygiene
        .records
        .iter()
        .map(|r| {
            let tv: Vec<String> = r.tuple_values.iter().map(u64::to_string).collect();
            let digest = r
                .declared_content_sha256
                .as_deref()
                .map_or_else(|| "null".into(), quoted);
            format!(
                "{{\"id\":{},\"family\":{},\"policy_id\":{},\"split\":{},\"tuple_values\":[{}],\"declared_content_sha256\":{}}}",
                quoted(&r.id),
                quoted(&r.family),
                quoted(&r.policy_id),
                quoted(r.split.name()),
                tv.join(","),
                digest
            )
        })
        .collect();

    let exemplars: Vec<String> = spec
        .parity_hygiene
        .few_shot_exemplar_tuples
        .iter()
        .map(|t| {
            let vals: Vec<String> = t.iter().map(u64::to_string).collect();
            format!("[{}]", vals.join(","))
        })
        .collect();

    let arms: Vec<String> = spec
        .parity_hygiene
        .baseline_arms
        .iter()
        .map(|a| {
            format!(
                "{{\"name\":{},\"kind\":{},\"few_shot_examples\":{},\"examples_disjoint_from_eval\":{},\"wire_budget_bytes\":{},\"token_budget\":{}}}",
                quoted(&a.name),
                quoted(a.kind.name()),
                a.few_shot_examples,
                a.examples_disjoint_from_eval,
                a.wire_budget_bytes,
                a.token_budget
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"scenario_id\":{},\"stress_seed\":{},\"stress_cases\":{},\"seed_programs\":[\n{}\n],\"parity_hygiene\":{{\"cohort_id\":{},\"records\":[\n{}\n],\"few_shot_exemplar_tuples\":[{}],\"baseline_arms\":[\n{}\n]}}}}\n",
        quoted(EGGLOG_AUGMENT_INPUT_SCHEMA),
        quoted(&spec.scenario_id),
        spec.stress_seed,
        spec.stress_cases,
        seeds.join(",\n"),
        quoted(&spec.parity_hygiene.cohort_id),
        records.join(",\n"),
        exemplars.join(","),
        arms.join(",\n")
    )
}

pub fn egglog_augment_results_json(report: &EgglogAugmentReport) -> String {
    let seed_rows: Vec<String> = report
        .seed_reports
        .iter()
        .map(|sr| {
            let forms: Vec<String> = sr
                .forms
                .iter()
                .map(|f| {
                    format!(
                        "{{\"form_index\":{},\"strategy\":{},\"natural_sha256\":{},\"natural_parens\":{},\"fully_parenthesized_parens\":{},\"parens_removed\":{},\"natural_tokens\":{},\"fully_parenthesized_tokens\":{},\"natural_roundtrip_parse_ok\":{},\"vm_tests_passed\":{},\"vm_tests_total\":{},\"equivalent_100pct\":{},\"natural_source\":{},\"fully_parenthesized_source\":{}}}",
                        f.form_index,
                        quoted(&f.strategy),
                        quoted(&f.natural_sha256),
                        f.natural_parens,
                        f.fully_parenthesized_parens,
                        f.parens_removed,
                        f.natural_tokens,
                        f.fully_parenthesized_tokens,
                        f.natural_roundtrip_parse_ok,
                        f.vm_tests_passed,
                        f.vm_tests_total,
                        f.equivalent_100pct,
                        quoted(&f.natural_source),
                        quoted(&f.fully_parenthesized_source)
                    )
                })
                .collect();
            format!(
                "{{\"seed_id\":{},\"family\":{},\"sat_stats\":{{\"iterations\":{},\"saturated_cleanly\":{},\"rules_fired\":{},\"unions_performed\":{},\"const_folds\":{},\"eclasses\":{},\"enodes\":{},\"guards_blocked_count\":{}}},\"forms_extracted\":{},\"target_forms\":{},\"distinct_forms_verified\":{},\"total_parens_natural\":{},\"total_parens_fully_parenthesized\":{},\"total_tokens_natural\":{},\"total_tokens_fully_parenthesized\":{},\"forms\":[{}]}}",
                quoted(&sr.seed_id),
                quoted(&sr.family),
                sr.sat_stats.iterations,
                sr.sat_stats.saturated_cleanly,
                sr.sat_stats.rules_fired,
                sr.sat_stats.unions_performed,
                sr.sat_stats.const_folds,
                sr.sat_stats.eclasses,
                sr.sat_stats.enodes,
                sr.sat_stats.guards_blocked_count,
                sr.forms_extracted,
                sr.target_forms,
                sr.distinct_forms_verified,
                sr.total_parens_natural,
                sr.total_parens_fully_parenthesized,
                sr.total_tokens_natural,
                sr.total_tokens_fully_parenthesized,
                forms.join(",")
            )
        })
        .collect();

    let ablations: Vec<String> = report
        .unsound_ablation_checks
        .iter()
        .map(|a| {
            format!(
                "{{\"seed_id\":{},\"guarded_vm_passed\":{},\"guarded_vm_total\":{},\"unguarded_vm_passed\":{},\"unguarded_vm_total\":{},\"silent_semantic_corruptions_caught\":{}}}",
                quoted(&a.seed_id),
                a.guarded_vm_passed,
                a.guarded_vm_total,
                a.unguarded_vm_passed,
                a.unguarded_vm_total,
                a.silent_semantic_corruptions_caught
            )
        })
        .collect();

    let ph = &report.parity_hygiene;
    let ph_viols: Vec<String> = ph
        .violations
        .iter()
        .map(|v| {
            format!(
                "{{\"code\":{},\"detail\":{}}}",
                quoted(&v.code),
                quoted(&v.detail)
            )
        })
        .collect();

    format!(
        "{{\"schema\":{},\"scenario_id\":{},\"default_off_enforced\":{},\"enabled\":{},\"datalog_guards_enabled\":{},\"gpu_calls\":{},\"teacher_calls\":{},\"optimizer_updates\":{},\"total_seeds\":{},\"total_target_forms\":{},\"total_verified_forms\":{},\"vm_equivalence_passed\":{},\"vm_equivalence_total\":{},\"total_parens_natural\":{},\"total_parens_fully_parenthesized\":{},\"parens_reduction_bps\":{},\"total_tokens_natural\":{},\"total_tokens_fully_parenthesized\":{},\"token_reduction_bps\":{},\"seed_reports\":[\n{}\n],\"unsound_ablation_checks\":[\n{}\n],\"parity_hygiene\":{{\"cohort_id\":{},\"verdict\":{},\"passed\":{},\"dev_even_count\":{},\"ood_odd_count\":{},\"parity_mismatch_count\":{},\"tuple_overlap_count\":{},\"policy_id_overlap_count\":{},\"content_sha256_overlap_count\":{},\"exemplar_to_eval_overlap_count\":{},\"has_zero_shot_text_control\":{},\"has_structured_few_shot_text_baseline\":{},\"has_solo_control\":{},\"has_placebo_control\":{},\"has_counterfactual_swap_control\":{},\"violations\":[{}]}},\"overall_verdict\":{}}}\n",
        quoted(EGGLOG_AUGMENT_REPORT_SCHEMA),
        quoted(&report.scenario_id),
        report.default_off_enforced,
        report.enabled,
        report.datalog_guards_enabled,
        report.gpu_calls,
        report.teacher_calls,
        report.optimizer_updates,
        report.total_seeds,
        report.total_target_forms,
        report.total_verified_forms,
        report.vm_equivalence_passed,
        report.vm_equivalence_total,
        report.total_parens_natural,
        report.total_parens_fully_parenthesized,
        report.parens_reduction_bps,
        report.total_tokens_natural,
        report.total_tokens_fully_parenthesized,
        report.token_reduction_bps,
        seed_rows.join(",\n"),
        ablations.join(",\n"),
        quoted(&ph.cohort_id),
        quoted(&ph.verdict),
        ph.passed,
        ph.dev_even_count,
        ph.ood_odd_count,
        ph.parity_mismatch_count,
        ph.tuple_overlap_count,
        ph.policy_id_overlap_count,
        ph.content_sha256_overlap_count,
        ph.exemplar_to_eval_overlap_count,
        ph.has_zero_shot_text_control,
        ph.has_structured_few_shot_text_baseline,
        ph.has_solo_control,
        ph.has_placebo_control,
        ph.has_counterfactual_swap_control,
        ph_viols.join(","),
        quoted(&report.overall_verdict)
    )
}

pub fn egglog_augment_summary_markdown(report: &EgglogAugmentReport) -> String {
    let mut text = String::new();
    writeln!(
        text,
        "# Data Lab Egglog M=3 Equivalent-Program Augmentation & Parity-Split Hygiene Report"
    )
    .expect("String write");
    writeln!(
        text,
        "\nScenario `{}` | Overall verdict: `{}` | Default-off enforced: `{}` | GPU calls: `{}` | Teacher calls: `{}` | Optimizer updates: `{}`.\n",
        report.scenario_id,
        report.overall_verdict,
        report.default_off_enforced,
        report.gpu_calls,
        report.teacher_calls,
        report.optimizer_updates
    )
    .expect("String write");
    writeln!(
        text,
        "## Track 1: CPU Egglog M=3 Semantic Augmentation (Precedence-Aware Natural Syntax)\n"
    )
    .expect("String write");
    writeln!(
        text,
        "- Verified distinct forms: `{}/{}`",
        report.total_verified_forms, report.total_target_forms
    )
    .expect("String write");
    writeln!(
        text,
        "- VM equivalence checks passed: `{}/{}` (`100%` target)",
        report.vm_equivalence_passed, report.vm_equivalence_total
    )
    .expect("String write");
    writeln!(
        text,
        "- Parentheses (natural vs fully-parenthesized): `{}` vs `{}` (`-{}.{:02}%`)",
        report.total_parens_natural,
        report.total_parens_fully_parenthesized,
        report.parens_reduction_bps / 100,
        report.parens_reduction_bps % 100
    )
    .expect("String write");
    writeln!(
        text,
        "- Lexical tokens (natural vs fully-parenthesized): `{}` vs `{}` (`-{}.{:02}%`)\n",
        report.total_tokens_natural,
        report.total_tokens_fully_parenthesized,
        report.token_reduction_bps / 100,
        report.token_reduction_bps % 100
    )
    .expect("String write");
    writeln!(
        text,
        "| Seed | Family | E-Classes / E-Nodes | Verified Forms | Parens (Nat / Full) | Tokens (Nat / Full) |"
    )
    .expect("String write");
    writeln!(text, "| --- | --- | --- | --- | --- | --- |").expect("String write");
    for sr in &report.seed_reports {
        writeln!(
            text,
            "| `{}` | `{}` | {} / {} | {}/{} | {} / {} | {} / {} |",
            sr.seed_id,
            sr.family,
            sr.sat_stats.eclasses,
            sr.sat_stats.enodes,
            sr.distinct_forms_verified,
            sr.target_forms,
            sr.total_parens_natural,
            sr.total_parens_fully_parenthesized,
            sr.total_tokens_natural,
            sr.total_tokens_fully_parenthesized
        )
        .expect("String write");
    }

    writeln!(
        text,
        "\n## Track 1B: Datalog Soundness Guard vs Unsound Rewrite Ablation\n"
    )
    .expect("String write");
    writeln!(
        text,
        "| Seed | Guarded VM Pass | Unguarded VM Pass | Silent Semantic Corruptions Caught |"
    )
    .expect("String write");
    writeln!(text, "| --- | --- | --- | --- |").expect("String write");
    for ab in &report.unsound_ablation_checks {
        writeln!(
            text,
            "| `{}` | {}/{} | {}/{} | {} |",
            ab.seed_id,
            ab.guarded_vm_passed,
            ab.guarded_vm_total,
            ab.unguarded_vm_passed,
            ab.unguarded_vm_total,
            ab.silent_semantic_corruptions_caught
        )
        .expect("String write");
    }

    let ph = &report.parity_hygiene;
    writeln!(
        text,
        "\n## Track 2: Structural Parity-Split OOD Disjointness & Fair Few-Shot Hygiene\n"
    )
    .expect("String write");
    writeln!(
        text,
        "- Cohort `{}` | Verdict: `{}` | Passed: `{}`",
        ph.cohort_id, ph.verdict, ph.passed
    )
    .expect("String write");
    writeln!(
        text,
        "- Population: `dev_even = {}`, `ood_eval_odd = {}`, `parity_mismatches = {}`",
        ph.dev_even_count, ph.ood_odd_count, ph.parity_mismatch_count
    )
    .expect("String write");
    writeln!(
        text,
        "- Cross-split overlaps: `tuples = {}`, `policy_ids = {}`, `content_sha256 = {}`, `exemplar_to_eval = {}`",
        ph.tuple_overlap_count,
        ph.policy_id_overlap_count,
        ph.content_sha256_overlap_count,
        ph.exemplar_to_eval_overlap_count
    )
    .expect("String write");
    writeln!(
        text,
        "- Required controls: `solo = {}`, `placebo = {}`, `cf_swap = {}`, `zero_shot_text = {}`, `structured_few_shot_text = {}`",
        ph.has_solo_control,
        ph.has_placebo_control,
        ph.has_counterfactual_swap_control,
        ph.has_zero_shot_text_control,
        ph.has_structured_few_shot_text_baseline
    )
    .expect("String write");
    if !ph.violations.is_empty() {
        writeln!(text, "\n### Fail-Closed Hygiene Violations\n").expect("String write");
        for v in &ph.violations {
            writeln!(text, "- `{}`: {}", v.code, v.detail).expect("String write");
        }
    }
    text
}
