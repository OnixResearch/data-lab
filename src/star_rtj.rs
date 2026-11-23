//! Pure, bounded STAR RT-J related-work contract and default-off RelBench
//! relational in-context vs flattened-table comparison under matched example
//! budgets (`#11`).
//!
//! Execution is strictly default-off (`execution_enabled = false` in the built-
//! in fixture; no adapter, model download, or dataset import executes here).
//! Enforces pre-score pinning (model, code, tokenizer/text-encoder, dataset
//! snapshot, context limit, retrieval/context policy), records THE JOIN /
//! RelBench lineage distinguishing `independently_verified` from
//! `llm_generated_unverified` labels, verifies identical labeled example sets
//! (`example_set_sha256`) and split isolation across a frozen example-budget
//! grid, reports every task including failures, abstentions, and unsupported
//! schemas, and rejects any attempt to import upstream "ten times fewer
//! examples" or RelBench leaderboard claims as acceptance targets.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;

use crate::json::{
    as_object, fmt_opt_i64, fmt_opt_u64, opt_str, opt_u64, parse_json, quoted, reject_unknown_keys,
    req_array, req_bool, req_object, req_str, req_u64, JsonObject, JsonValue,
};
use crate::rsi_splits::is_sha256_hex;

pub const STAR_RTJ_INPUT_SCHEMA: &str = "data-lab.star-rtj-comparison-input.v1";
pub const STAR_RTJ_REPORT_SCHEMA: &str = "data-lab.star-rtj-comparison.v1";

pub const MAX_TASKS: usize = 64;
pub const MAX_BUDGET_POINTS: usize = 16;
pub const MAX_ARMS: usize = 8;
pub const MAX_DEMO_ENTITIES: usize = 256;
pub const MAX_FIELD_BYTES: usize = 256;

fn bounded(value: &str) -> bool {
    !value.is_empty() && value.len() <= MAX_FIELD_BYTES
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RelationalLabelProvenance {
    IndependentlyVerified,
    LlmGeneratedUnverified,
}

impl RelationalLabelProvenance {
    pub fn name(self) -> &'static str {
        match self {
            Self::IndependentlyVerified => "independently_verified",
            Self::LlmGeneratedUnverified => "llm_generated_unverified",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "independently_verified" => Ok(Self::IndependentlyVerified),
            "llm_generated_unverified" => Ok(Self::LlmGeneratedUnverified),
            _ => Err(format!(
                "invalid label_provenance {value:?}; expected independently_verified or llm_generated_unverified"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RelationalArmKind {
    RelationalInContextRtJ,
    RelationalInContextRtPluRel,
    FlattenedTableBaseline,
}

impl RelationalArmKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::RelationalInContextRtJ => "relational_in_context_rt_j",
            Self::RelationalInContextRtPluRel => "relational_in_context_rt_plurel",
            Self::FlattenedTableBaseline => "flattened_table_baseline",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "relational_in_context_rt_j" => Ok(Self::RelationalInContextRtJ),
            "relational_in_context_rt_plurel" => Ok(Self::RelationalInContextRtPluRel),
            "flattened_table_baseline" => Ok(Self::FlattenedTableBaseline),
            _ => Err(format!("invalid relational arm kind {value:?}")),
        }
    }

    pub fn is_relational_model(self) -> bool {
        matches!(
            self,
            Self::RelationalInContextRtJ | Self::RelationalInContextRtPluRel
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RelationalTaskOutcome {
    Evaluated,
    Failure,
    Abstention,
    UnsupportedSchema,
}

impl RelationalTaskOutcome {
    pub fn name(self) -> &'static str {
        match self {
            Self::Evaluated => "evaluated",
            Self::Failure => "failure",
            Self::Abstention => "abstention",
            Self::UnsupportedSchema => "unsupported_schema",
        }
    }

    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "evaluated" => Ok(Self::Evaluated),
            "failure" => Ok(Self::Failure),
            "abstention" => Ok(Self::Abstention),
            "unsupported_schema" => Ok(Self::UnsupportedSchema),
            _ => Err(format!("invalid relational task outcome {value:?}")),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreScorePins {
    pub pinned_before_scoring: bool,
    pub model_id: String,
    pub model_revision: String,
    pub code_repo: String,
    pub code_revision: String,
    pub tokenizer_or_text_encoder_id: String,
    pub tokenizer_revision: String,
    pub dataset_name: String,
    pub dataset_snapshot_revision: String,
    pub dataset_manifest_sha256: String,
    pub context_limit_tokens: u64,
    pub retrieval_context_policy_id: String,
    pub paper_reference: String,
    pub project_url: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelationalTaskDef {
    pub task_id: String,
    pub database_name: String,
    pub task_type: String,
    pub split_definition: String,
    pub row_count: u64,
    pub label_provenance: RelationalLabelProvenance,
    pub held_out_target_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelationalLineageManifest {
    pub pretraining_corpus_name: String,
    pub pretraining_source_revision: String,
    pub pretraining_database_count: u64,
    pub pretraining_llm_generated_task_count: u64,
    pub pretraining_labels_independently_verified: bool,
    pub eval_suite_name: String,
    pub eval_source_revision: String,
    pub eval_table_count: u64,
    pub eval_total_row_count: u64,
    pub tasks: Vec<RelationalTaskDef>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskBudgetObservation {
    pub task_id: String,
    pub outcome: RelationalTaskOutcome,
    /// Normalized error in basis points (`0..=10_000`, lower is better) when `Evaluated`.
    pub error_bps: Option<u64>,
    pub detail: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BudgetPointRun {
    pub example_budget: u64,
    pub example_set_sha256: String,
    pub demo_entity_sha256s: Vec<String>,
    pub task_observations: Vec<TaskBudgetObservation>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelationalArmSpec {
    pub arm_id: String,
    pub kind: RelationalArmKind,
    pub loader_qualified: bool,
    pub budget_runs: Vec<BudgetPointRun>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StarRtjComparisonSpec {
    pub experiment_id: String,
    pub execution_mode: String,
    pub execution_enabled: bool,
    pub upstream_claims_used_as_targets: bool,
    pub pins: PreScorePins,
    pub lineage: RelationalLineageManifest,
    pub example_budget_grid: Vec<u64>,
    pub arms: Vec<RelationalArmSpec>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArmBudgetSummary {
    pub arm_id: String,
    pub kind: RelationalArmKind,
    pub example_budget: u64,
    pub total_tasks: usize,
    pub evaluated: usize,
    pub failures: usize,
    pub abstentions: usize,
    pub unsupported_schema: usize,
    pub coverage_bps: u64,
    pub coverage_delta_vs_flattened_bps: i64,
    pub paired_common_evaluated_tasks: usize,
    pub paired_common_delta_error_bps: Option<i64>,
    pub unqualified_error_comparison_allowed: bool,
    pub mean_evaluated_error_bps: Option<u64>,
    pub delta_error_vs_flattened_bps: Option<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StarRtjComparisonReport {
    pub experiment_id: String,
    pub execution_mode: String,
    pub execution_enabled: bool,
    pub live_adapter_executed: bool,
    pub upstream_claims_used_as_targets: bool,
    pub pinned_before_scoring: bool,
    pub example_set_parity_verified: bool,
    pub split_isolation_verified: bool,
    pub total_tasks: usize,
    pub independently_verified_tasks: usize,
    pub llm_generated_unverified_tasks: usize,
    pub pretraining_llm_generated_tasks_called_out: bool,
    pub example_budget_grid: Vec<u64>,
    pub summaries: Vec<ArmBudgetSummary>,
    pub verdict: String,
}

pub fn validate_star_rtj_spec(spec: &StarRtjComparisonSpec) -> Result<(), String> {
    if !bounded(&spec.experiment_id)
        || !matches!(
            spec.execution_mode.as_str(),
            "default_off_contract_fixture" | "external_owner_receipt"
        )
    {
        return Err(
            "invalid experiment_id or execution_mode (expected default_off_contract_fixture or external_owner_receipt)"
                .into(),
        );
    }
    if spec.execution_mode == "default_off_contract_fixture" && spec.execution_enabled {
        return Err(
            "default_off_contract_fixture must keep execution_enabled=false (default-off guard)"
                .into(),
        );
    }
    if spec.upstream_claims_used_as_targets {
        return Err(
            "upstream_claims_used_as_targets must be false; authors' 'ten times fewer examples' and RelBench leaderboard claims are non-gating related work"
                .into(),
        );
    }
    let p = &spec.pins;
    if !p.pinned_before_scoring {
        return Err("pins.pinned_before_scoring must be true before inspecting scores".into());
    }
    if !bounded(&p.model_id)
        || !bounded(&p.model_revision)
        || !bounded(&p.code_repo)
        || !bounded(&p.code_revision)
        || !bounded(&p.tokenizer_or_text_encoder_id)
        || !bounded(&p.tokenizer_revision)
        || !bounded(&p.dataset_name)
        || !bounded(&p.dataset_snapshot_revision)
        || !is_sha256_hex(&p.dataset_manifest_sha256)
        || p.context_limit_tokens == 0
        || !bounded(&p.retrieval_context_policy_id)
        || !bounded(&p.paper_reference)
        || !bounded(&p.project_url)
    {
        return Err("all pre-score pins must be bounded, nonempty, and SHA-256 valid".into());
    }

    let l = &spec.lineage;
    if !bounded(&l.pretraining_corpus_name)
        || !bounded(&l.pretraining_source_revision)
        || !bounded(&l.eval_suite_name)
        || !bounded(&l.eval_source_revision)
        || l.eval_table_count == 0
        || l.eval_total_row_count == 0
    {
        return Err("lineage manifest fields must be bounded and positive".into());
    }
    if l.pretraining_labels_independently_verified && l.pretraining_llm_generated_task_count > 0 {
        return Err(
            "THE JOIN LLM-generated pretraining tasks must NOT be marked independently verified"
                .into(),
        );
    }
    if l.tasks.is_empty() || l.tasks.len() > MAX_TASKS {
        return Err(format!("lineage.tasks must contain 1..={MAX_TASKS} tasks"));
    }

    let mut task_ids = Vec::new();
    let mut task_set = BTreeSet::new();
    let mut held_out_hashes = BTreeSet::new();
    for t in &l.tasks {
        if !bounded(&t.task_id)
            || !task_set.insert(t.task_id.as_str())
            || !bounded(&t.database_name)
            || !bounded(&t.task_type)
            || !bounded(&t.split_definition)
            || t.row_count == 0
            || !is_sha256_hex(&t.held_out_target_sha256)
        {
            return Err(format!("invalid relational task {:?}", t.task_id));
        }
        held_out_hashes.insert(t.held_out_target_sha256.as_str());
        task_ids.push(t.task_id.clone());
    }

    if spec.example_budget_grid.is_empty() || spec.example_budget_grid.len() > MAX_BUDGET_POINTS {
        return Err(format!(
            "example_budget_grid must contain 1..={MAX_BUDGET_POINTS} points"
        ));
    }
    for w in spec.example_budget_grid.windows(2) {
        if w[0] == 0 || w[1] <= w[0] {
            return Err("example_budget_grid must be strictly increasing positive integers".into());
        }
    }
    if spec.example_budget_grid[0] == 0 {
        return Err("example_budget_grid values must be positive".into());
    }

    if spec.arms.len() < 2 || spec.arms.len() > MAX_ARMS {
        return Err(format!("arms must contain 2..={MAX_ARMS} arms"));
    }
    let mut arm_ids = BTreeSet::new();
    let mut has_relational = false;
    let mut has_flattened = false;
    let mut expected_set_hash_by_budget: BTreeMap<u64, String> = BTreeMap::new();

    for arm in &spec.arms {
        if !bounded(&arm.arm_id) || !arm_ids.insert(arm.arm_id.as_str()) {
            return Err(format!("invalid or duplicate arm_id {:?}", arm.arm_id));
        }
        if arm.kind.is_relational_model() {
            has_relational = true;
        }
        if arm.kind == RelationalArmKind::FlattenedTableBaseline {
            has_flattened = true;
        }
        let budgets: Vec<u64> = arm.budget_runs.iter().map(|b| b.example_budget).collect();
        if budgets != spec.example_budget_grid {
            return Err(format!(
                "arm {:?} budget_runs must match exact example_budget_grid",
                arm.arm_id
            ));
        }
        for run in &arm.budget_runs {
            if !is_sha256_hex(&run.example_set_sha256) {
                return Err(format!(
                    "arm {:?} budget {} has invalid example_set_sha256",
                    arm.arm_id, run.example_budget
                ));
            }
            match expected_set_hash_by_budget.get(&run.example_budget) {
                None => {
                    expected_set_hash_by_budget
                        .insert(run.example_budget, run.example_set_sha256.clone());
                }
                Some(prev) if prev != &run.example_set_sha256 => {
                    return Err(format!(
                        "matched example-set parity violated at budget {}: arm {:?} saw {} != {}",
                        run.example_budget, arm.arm_id, run.example_set_sha256, prev
                    ));
                }
                Some(_) => {}
            }
            if run.demo_entity_sha256s.len() > MAX_DEMO_ENTITIES {
                return Err(format!(
                    "arm {:?} budget {} demo_entity_sha256s exceeds MAX_DEMO_ENTITIES ({MAX_DEMO_ENTITIES})",
                    arm.arm_id, run.example_budget
                ));
            }
            for dh in &run.demo_entity_sha256s {
                if !is_sha256_hex(dh) {
                    return Err(format!(
                        "arm {:?} budget {} has invalid demo_entity_sha256",
                        arm.arm_id, run.example_budget
                    ));
                }
                if held_out_hashes.contains(dh.as_str()) {
                    return Err(format!(
                        "split isolation violation: arm {:?} budget {} demo set contains held-out target hash {dh}",
                        arm.arm_id, run.example_budget
                    ));
                }
            }
            let obs_ids: Vec<String> = run
                .task_observations
                .iter()
                .map(|o| o.task_id.clone())
                .collect();
            if obs_ids != task_ids {
                return Err(format!(
                    "arm {:?} budget {} must report every task in exact lineage order",
                    arm.arm_id, run.example_budget
                ));
            }
            for obs in &run.task_observations {
                if let Some(detail) = &obs.detail {
                    if !bounded(detail) {
                        return Err(format!(
                            "arm {:?} task {:?} detail must be bounded and nonempty",
                            arm.arm_id, obs.task_id
                        ));
                    }
                }
                if obs.outcome == RelationalTaskOutcome::Evaluated && !arm.loader_qualified {
                    return Err(format!(
                        "arm {:?} has loader_qualified=false and cannot emit Evaluated outcome on task {:?}",
                        arm.arm_id, obs.task_id
                    ));
                }
                match (obs.outcome, obs.error_bps) {
                    (RelationalTaskOutcome::Evaluated, Some(e)) if e <= 10_000 => {}
                    (RelationalTaskOutcome::Evaluated, _) => {
                        return Err(format!(
                            "arm {:?} task {:?} evaluated outcome requires error_bps in 0..=10000",
                            arm.arm_id, obs.task_id
                        ));
                    }
                    (_, Some(_)) => {
                        return Err(format!(
                            "arm {:?} task {:?} non-evaluated outcome {:?} must have error_bps=null",
                            arm.arm_id,
                            obs.task_id,
                            obs.outcome.name()
                        ));
                    }
                    (_, None) => {}
                }
            }
        }
    }

    if !has_relational || !has_flattened {
        return Err(
            "comparison requires at least one relational in-context arm (RT-J/RT-PluRel) and one flattened_table_baseline"
                .into(),
        );
    }
    Ok(())
}

pub fn compare_relational_incontext(
    spec: &StarRtjComparisonSpec,
) -> Result<StarRtjComparisonReport, String> {
    validate_star_rtj_spec(spec)?;

    let flattened_arm = spec
        .arms
        .iter()
        .find(|a| a.kind == RelationalArmKind::FlattenedTableBaseline)
        .expect("validated flattened baseline");

    let total_tasks = spec.lineage.tasks.len();
    let mut flat_eval_by_budget: BTreeMap<u64, BTreeMap<String, u64>> = BTreeMap::new();
    let mut flat_cov_by_budget: BTreeMap<u64, u64> = BTreeMap::new();
    for run in &flattened_arm.budget_runs {
        let mut eval_map = BTreeMap::new();
        for obs in &run.task_observations {
            if let Some(err) = obs.error_bps {
                eval_map.insert(obs.task_id.clone(), err);
            }
        }
        let cov = ((eval_map.len() as u64) * 10_000) / (total_tasks as u64);
        flat_cov_by_budget.insert(run.example_budget, cov);
        flat_eval_by_budget.insert(run.example_budget, eval_map);
    }

    let mut summaries = Vec::new();
    for arm in &spec.arms {
        for run in &arm.budget_runs {
            let mut evaluated = 0usize;
            let mut failures = 0usize;
            let mut abstentions = 0usize;
            let mut unsupported = 0usize;
            let mut err_sum = 0u64;
            let mut arm_eval_map = BTreeMap::new();
            for obs in &run.task_observations {
                match obs.outcome {
                    RelationalTaskOutcome::Evaluated => {
                        let e = obs.error_bps.expect("validated error_bps");
                        evaluated += 1;
                        err_sum += e;
                        arm_eval_map.insert(obs.task_id.clone(), e);
                    }
                    RelationalTaskOutcome::Failure => failures += 1,
                    RelationalTaskOutcome::Abstention => abstentions += 1,
                    RelationalTaskOutcome::UnsupportedSchema => unsupported += 1,
                }
            }
            let coverage_bps = ((evaluated as u64) * 10_000) / (total_tasks as u64);
            let flat_cov = flat_cov_by_budget[&run.example_budget];
            let coverage_delta_vs_flattened_bps = (coverage_bps as i64) - (flat_cov as i64);

            let flat_eval_map = &flat_eval_by_budget[&run.example_budget];
            let arm_keys: BTreeSet<&str> = arm_eval_map.keys().map(String::as_str).collect();
            let flat_keys: BTreeSet<&str> = flat_eval_map.keys().map(String::as_str).collect();
            let exact_same_eval_set = arm_keys == flat_keys && !arm_keys.is_empty();

            let mut common_count = 0usize;
            let mut arm_common_sum = 0u64;
            let mut flat_common_sum = 0u64;
            for (tid, arm_err) in &arm_eval_map {
                if let Some(flat_err) = flat_eval_map.get(tid) {
                    common_count += 1;
                    arm_common_sum += *arm_err;
                    flat_common_sum += *flat_err;
                }
            }
            let paired_common_delta_error_bps = if common_count == 0 {
                None
            } else {
                let arm_common_mean = arm_common_sum / (common_count as u64);
                let flat_common_mean = flat_common_sum / (common_count as u64);
                Some((arm_common_mean as i64) - (flat_common_mean as i64))
            };

            let mean_err = if evaluated == 0 {
                None
            } else {
                Some(err_sum / evaluated as u64)
            };
            // Gate headline error delta to None whenever evaluated task subsets differ!
            let delta = if exact_same_eval_set {
                paired_common_delta_error_bps
            } else {
                None
            };
            summaries.push(ArmBudgetSummary {
                arm_id: arm.arm_id.clone(),
                kind: arm.kind,
                example_budget: run.example_budget,
                total_tasks,
                evaluated,
                failures,
                abstentions,
                unsupported_schema: unsupported,
                coverage_bps,
                coverage_delta_vs_flattened_bps,
                paired_common_evaluated_tasks: common_count,
                paired_common_delta_error_bps,
                unqualified_error_comparison_allowed: exact_same_eval_set,
                mean_evaluated_error_bps: mean_err,
                delta_error_vs_flattened_bps: delta,
            });
        }
    }

    let indep_tasks = spec
        .lineage
        .tasks
        .iter()
        .filter(|t| t.label_provenance == RelationalLabelProvenance::IndependentlyVerified)
        .count();
    let llm_tasks = total_tasks - indep_tasks;

    let verdict = if !spec.execution_enabled {
        "default_off_contract_verified_no_live_adapter_executed".into()
    } else {
        "external_receipt_audited_complete_population".into()
    };

    Ok(StarRtjComparisonReport {
        experiment_id: spec.experiment_id.clone(),
        execution_mode: spec.execution_mode.clone(),
        execution_enabled: spec.execution_enabled,
        live_adapter_executed: false,
        upstream_claims_used_as_targets: spec.upstream_claims_used_as_targets,
        pinned_before_scoring: spec.pins.pinned_before_scoring,
        example_set_parity_verified: true,
        split_isolation_verified: true,
        total_tasks,
        independently_verified_tasks: indep_tasks,
        llm_generated_unverified_tasks: llm_tasks,
        pretraining_llm_generated_tasks_called_out: !spec
            .lineage
            .pretraining_labels_independently_verified,
        example_budget_grid: spec.example_budget_grid.clone(),
        summaries,
        verdict,
    })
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

pub fn parse_star_rtj_json(input: &str) -> Result<StarRtjComparisonSpec, String> {
    let root = parse_json(input)?;
    let obj = as_object(&root, "star_rtj")?;
    reject_unknown_keys(
        obj,
        &[
            "schema",
            "experiment_id",
            "execution_mode",
            "execution_enabled",
            "upstream_claims_used_as_targets",
            "pins",
            "lineage",
            "example_budget_grid",
            "arms",
        ],
        "star_rtj",
    )?;
    let schema = req_str(obj, "schema", "star_rtj")?;
    if schema != STAR_RTJ_INPUT_SCHEMA {
        return Err(format!(
            "unsupported schema {schema:?}; expected {STAR_RTJ_INPUT_SCHEMA:?}"
        ));
    }

    let p = req_object(obj, "pins", "star_rtj")?;
    reject_unknown_keys(
        p,
        &[
            "pinned_before_scoring",
            "model_id",
            "model_revision",
            "code_repo",
            "code_revision",
            "tokenizer_or_text_encoder_id",
            "tokenizer_revision",
            "dataset_name",
            "dataset_snapshot_revision",
            "dataset_manifest_sha256",
            "context_limit_tokens",
            "retrieval_context_policy_id",
            "paper_reference",
            "project_url",
        ],
        "pins",
    )?;
    let pins = PreScorePins {
        pinned_before_scoring: req_bool(p, "pinned_before_scoring", "pins")?,
        model_id: req_str(p, "model_id", "pins")?,
        model_revision: req_str(p, "model_revision", "pins")?,
        code_repo: req_str(p, "code_repo", "pins")?,
        code_revision: req_str(p, "code_revision", "pins")?,
        tokenizer_or_text_encoder_id: req_str(p, "tokenizer_or_text_encoder_id", "pins")?,
        tokenizer_revision: req_str(p, "tokenizer_revision", "pins")?,
        dataset_name: req_str(p, "dataset_name", "pins")?,
        dataset_snapshot_revision: req_str(p, "dataset_snapshot_revision", "pins")?,
        dataset_manifest_sha256: req_str(p, "dataset_manifest_sha256", "pins")?,
        context_limit_tokens: req_u64(p, "context_limit_tokens", "pins")?,
        retrieval_context_policy_id: req_str(p, "retrieval_context_policy_id", "pins")?,
        paper_reference: req_str(p, "paper_reference", "pins")?,
        project_url: req_str(p, "project_url", "pins")?,
    };

    let l = req_object(obj, "lineage", "star_rtj")?;
    reject_unknown_keys(
        l,
        &[
            "pretraining_corpus_name",
            "pretraining_source_revision",
            "pretraining_database_count",
            "pretraining_llm_generated_task_count",
            "pretraining_labels_independently_verified",
            "eval_suite_name",
            "eval_source_revision",
            "eval_table_count",
            "eval_total_row_count",
            "tasks",
        ],
        "lineage",
    )?;
    let mut tasks = Vec::new();
    for (i, tv) in req_array(l, "tasks", "lineage")?.iter().enumerate() {
        let tl = format!("lineage.tasks[{i}]");
        let t = as_object(tv, &tl)?;
        reject_unknown_keys(
            t,
            &[
                "task_id",
                "database_name",
                "task_type",
                "split_definition",
                "row_count",
                "label_provenance",
                "held_out_target_sha256",
            ],
            &tl,
        )?;
        tasks.push(RelationalTaskDef {
            task_id: req_str(t, "task_id", &tl)?,
            database_name: req_str(t, "database_name", &tl)?,
            task_type: req_str(t, "task_type", &tl)?,
            split_definition: req_str(t, "split_definition", &tl)?,
            row_count: req_u64(t, "row_count", &tl)?,
            label_provenance: RelationalLabelProvenance::parse(&req_str(
                t,
                "label_provenance",
                &tl,
            )?)?,
            held_out_target_sha256: req_str(t, "held_out_target_sha256", &tl)?,
        });
    }
    let lineage = RelationalLineageManifest {
        pretraining_corpus_name: req_str(l, "pretraining_corpus_name", "lineage")?,
        pretraining_source_revision: req_str(l, "pretraining_source_revision", "lineage")?,
        pretraining_database_count: req_u64(l, "pretraining_database_count", "lineage")?,
        pretraining_llm_generated_task_count: req_u64(
            l,
            "pretraining_llm_generated_task_count",
            "lineage",
        )?,
        pretraining_labels_independently_verified: req_bool(
            l,
            "pretraining_labels_independently_verified",
            "lineage",
        )?,
        eval_suite_name: req_str(l, "eval_suite_name", "lineage")?,
        eval_source_revision: req_str(l, "eval_source_revision", "lineage")?,
        eval_table_count: req_u64(l, "eval_table_count", "lineage")?,
        eval_total_row_count: req_u64(l, "eval_total_row_count", "lineage")?,
        tasks,
    };

    let mut example_budget_grid = Vec::new();
    for (i, v) in req_array(obj, "example_budget_grid", "star_rtj")?
        .iter()
        .enumerate()
    {
        match v {
            JsonValue::U64(n) => example_budget_grid.push(*n),
            _ => return Err(format!("example_budget_grid[{i}] must be u64")),
        }
    }

    let mut arms = Vec::new();
    for (i, av) in req_array(obj, "arms", "star_rtj")?.iter().enumerate() {
        let al = format!("arms[{i}]");
        let a = as_object(av, &al)?;
        reject_unknown_keys(
            a,
            &["arm_id", "kind", "loader_qualified", "budget_runs"],
            &al,
        )?;
        let mut budget_runs = Vec::new();
        for (j, bv) in req_array(a, "budget_runs", &al)?.iter().enumerate() {
            let bl = format!("{al}.budget_runs[{j}]");
            let b = as_object(bv, &bl)?;
            reject_unknown_keys(
                b,
                &[
                    "example_budget",
                    "example_set_sha256",
                    "demo_entity_sha256s",
                    "task_observations",
                ],
                &bl,
            )?;
            let mut task_observations = Vec::new();
            for (k, ov) in req_array(b, "task_observations", &bl)?.iter().enumerate() {
                let ol = format!("{bl}.task_observations[{k}]");
                let o = as_object(ov, &ol)?;
                reject_unknown_keys(o, &["task_id", "outcome", "error_bps", "detail"], &ol)?;
                task_observations.push(TaskBudgetObservation {
                    task_id: req_str(o, "task_id", &ol)?,
                    outcome: RelationalTaskOutcome::parse(&req_str(o, "outcome", &ol)?)?,
                    error_bps: opt_u64(o, "error_bps", &ol)?,
                    detail: opt_str(o, "detail", &ol)?,
                });
            }
            budget_runs.push(BudgetPointRun {
                example_budget: req_u64(b, "example_budget", &bl)?,
                example_set_sha256: req_str(b, "example_set_sha256", &bl)?,
                demo_entity_sha256s: parse_str_array(b, "demo_entity_sha256s", &bl)?,
                task_observations,
            });
        }
        arms.push(RelationalArmSpec {
            arm_id: req_str(a, "arm_id", &al)?,
            kind: RelationalArmKind::parse(&req_str(a, "kind", &al)?)?,
            loader_qualified: req_bool(a, "loader_qualified", &al)?,
            budget_runs,
        });
    }

    let spec = StarRtjComparisonSpec {
        experiment_id: req_str(obj, "experiment_id", "star_rtj")?,
        execution_mode: req_str(obj, "execution_mode", "star_rtj")?,
        execution_enabled: req_bool(obj, "execution_enabled", "star_rtj")?,
        upstream_claims_used_as_targets: req_bool(
            obj,
            "upstream_claims_used_as_targets",
            "star_rtj",
        )?,
        pins,
        lineage,
        example_budget_grid,
        arms,
    };
    validate_star_rtj_spec(&spec)?;
    Ok(spec)
}

fn str_arr_json(items: &[String]) -> String {
    format!(
        "[{}]",
        items
            .iter()
            .map(|s| quoted(s))
            .collect::<Vec<_>>()
            .join(",")
    )
}

fn u64_arr_json(items: &[u64]) -> String {
    format!(
        "[{}]",
        items
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",")
    )
}

pub fn star_rtj_input_json(spec: &StarRtjComparisonSpec) -> String {
    let p = &spec.pins;
    let l = &spec.lineage;
    let tasks: Vec<String> = l
        .tasks
        .iter()
        .map(|t| {
            format!(
                "{{\"task_id\":{},\"database_name\":{},\"task_type\":{},\"split_definition\":{},\"row_count\":{},\"label_provenance\":{},\"held_out_target_sha256\":{}}}",
                quoted(&t.task_id),
                quoted(&t.database_name),
                quoted(&t.task_type),
                quoted(&t.split_definition),
                t.row_count,
                quoted(t.label_provenance.name()),
                quoted(&t.held_out_target_sha256)
            )
        })
        .collect();
    let arms: Vec<String> = spec
        .arms
        .iter()
        .map(|a| {
            let runs: Vec<String> = a
                .budget_runs
                .iter()
                .map(|r| {
                    let obs: Vec<String> = r
                        .task_observations
                        .iter()
                        .map(|o| {
                            format!(
                                "{{\"task_id\":{},\"outcome\":{},\"error_bps\":{},\"detail\":{}}}",
                                quoted(&o.task_id),
                                quoted(o.outcome.name()),
                                fmt_opt_u64(o.error_bps),
                                o.detail.as_deref().map_or_else(|| "null".into(), quoted)
                            )
                        })
                        .collect();
                    format!(
                        "{{\"example_budget\":{},\"example_set_sha256\":{},\"demo_entity_sha256s\":{},\"task_observations\":[{}]}}",
                        r.example_budget,
                        quoted(&r.example_set_sha256),
                        str_arr_json(&r.demo_entity_sha256s),
                        obs.join(",")
                    )
                })
                .collect();
            format!(
                "{{\"arm_id\":{},\"kind\":{},\"loader_qualified\":{},\"budget_runs\":[{}]}}",
                quoted(&a.arm_id),
                quoted(a.kind.name()),
                a.loader_qualified,
                runs.join(",")
            )
        })
        .collect();
    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"execution_mode\":{},\"execution_enabled\":{},\"upstream_claims_used_as_targets\":{},\"pins\":{{\"pinned_before_scoring\":{},\"model_id\":{},\"model_revision\":{},\"code_repo\":{},\"code_revision\":{},\"tokenizer_or_text_encoder_id\":{},\"tokenizer_revision\":{},\"dataset_name\":{},\"dataset_snapshot_revision\":{},\"dataset_manifest_sha256\":{},\"context_limit_tokens\":{},\"retrieval_context_policy_id\":{},\"paper_reference\":{},\"project_url\":{}}},\"lineage\":{{\"pretraining_corpus_name\":{},\"pretraining_source_revision\":{},\"pretraining_database_count\":{},\"pretraining_llm_generated_task_count\":{},\"pretraining_labels_independently_verified\":{},\"eval_suite_name\":{},\"eval_source_revision\":{},\"eval_table_count\":{},\"eval_total_row_count\":{},\"tasks\":[{}]}},\"example_budget_grid\":{},\"arms\":[{}]}}\n",
        quoted(STAR_RTJ_INPUT_SCHEMA),
        quoted(&spec.experiment_id),
        quoted(&spec.execution_mode),
        spec.execution_enabled,
        spec.upstream_claims_used_as_targets,
        p.pinned_before_scoring,
        quoted(&p.model_id),
        quoted(&p.model_revision),
        quoted(&p.code_repo),
        quoted(&p.code_revision),
        quoted(&p.tokenizer_or_text_encoder_id),
        quoted(&p.tokenizer_revision),
        quoted(&p.dataset_name),
        quoted(&p.dataset_snapshot_revision),
        quoted(&p.dataset_manifest_sha256),
        p.context_limit_tokens,
        quoted(&p.retrieval_context_policy_id),
        quoted(&p.paper_reference),
        quoted(&p.project_url),
        quoted(&l.pretraining_corpus_name),
        quoted(&l.pretraining_source_revision),
        l.pretraining_database_count,
        l.pretraining_llm_generated_task_count,
        l.pretraining_labels_independently_verified,
        quoted(&l.eval_suite_name),
        quoted(&l.eval_source_revision),
        l.eval_table_count,
        l.eval_total_row_count,
        tasks.join(",\n"),
        u64_arr_json(&spec.example_budget_grid),
        arms.join(",\n")
    )
}

pub fn star_rtj_results_json(report: &StarRtjComparisonReport) -> String {
    let summaries: Vec<String> = report
        .summaries
        .iter()
        .map(|s| {
            format!(
                "{{\"arm_id\":{},\"kind\":{},\"example_budget\":{},\"total_tasks\":{},\"evaluated\":{},\"failures\":{},\"abstentions\":{},\"unsupported_schema\":{},\"coverage_bps\":{},\"coverage_delta_vs_flattened_bps\":{},\"paired_common_evaluated_tasks\":{},\"paired_common_delta_error_bps\":{},\"unqualified_error_comparison_allowed\":{},\"mean_evaluated_error_bps\":{},\"delta_error_vs_flattened_bps\":{}}}",
                quoted(&s.arm_id),
                quoted(s.kind.name()),
                s.example_budget,
                s.total_tasks,
                s.evaluated,
                s.failures,
                s.abstentions,
                s.unsupported_schema,
                s.coverage_bps,
                fmt_opt_i64(Some(s.coverage_delta_vs_flattened_bps)),
                s.paired_common_evaluated_tasks,
                fmt_opt_i64(s.paired_common_delta_error_bps),
                s.unqualified_error_comparison_allowed,
                fmt_opt_u64(s.mean_evaluated_error_bps),
                fmt_opt_i64(s.delta_error_vs_flattened_bps)
            )
        })
        .collect();
    format!(
        "{{\"schema\":{},\"experiment_id\":{},\"execution_mode\":{},\"package_version\":{},\"execution_enabled\":{},\"live_adapter_executed\":{},\"upstream_claims_used_as_targets\":{},\"pinned_before_scoring\":{},\"example_set_parity_verified\":{},\"split_isolation_verified\":{},\"total_tasks\":{},\"independently_verified_tasks\":{},\"llm_generated_unverified_tasks\":{},\"pretraining_llm_generated_tasks_called_out\":{},\"example_budget_grid\":{},\"summaries\":[{}],\"verdict\":{}}}\n",
        quoted(STAR_RTJ_REPORT_SCHEMA),
        quoted(&report.experiment_id),
        quoted(&report.execution_mode),
        quoted(env!("CARGO_PKG_VERSION")),
        report.execution_enabled,
        report.live_adapter_executed,
        report.upstream_claims_used_as_targets,
        report.pinned_before_scoring,
        report.example_set_parity_verified,
        report.split_isolation_verified,
        report.total_tasks,
        report.independently_verified_tasks,
        report.llm_generated_unverified_tasks,
        report.pretraining_llm_generated_tasks_called_out,
        u64_arr_json(&report.example_budget_grid),
        summaries.join(",\n"),
        quoted(&report.verdict)
    )
}

pub fn star_rtj_summary_markdown(report: &StarRtjComparisonReport) -> String {
    let mut text = format!(
        "# Data Lab STAR RT-J relational in-context comparison (`#11`)\n\nExperiment `{}` (`execution_mode`: `{}`, `execution_enabled`: `{}`). Verdict: `{}`.\n\n- Pre-score pins verified: `{}`\n- Example-set parity verified (`example_set_sha256` matched at every budget): `{}`\n- Split isolation verified: `{}`\n- Frozen tasks: {} ({} `independently_verified`, {} `llm_generated_unverified`); THE JOIN LLM-generated pretraining tasks explicitly called out as generated rather than independently verified.\n- Upstream claims (`~10x fewer examples`, RelBench leaderboard) used as targets: `{}` (non-gating related work only).\n\n## Complete-population task results across example-budget grid\n\n| Arm | Kind | Budget | Evaluated/Total | Coverage / Delta (bps) | Fail/Abstain/Unsup | Mean Error (bps) | Unqualified Delta (bps) | Paired Common (n / delta bps) |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n",
        report.experiment_id,
        report.execution_mode,
        report.execution_enabled,
        report.verdict,
        report.pinned_before_scoring,
        report.example_set_parity_verified,
        report.split_isolation_verified,
        report.total_tasks,
        report.independently_verified_tasks,
        report.llm_generated_unverified_tasks,
        report.upstream_claims_used_as_targets
    );
    for s in &report.summaries {
        let err = s
            .mean_evaluated_error_bps
            .map_or_else(|| "null".into(), |v| v.to_string());
        let delta = s
            .delta_error_vs_flattened_bps
            .map_or_else(|| "null (unequal-set)".into(), |v| v.to_string());
        let paired_delta = s
            .paired_common_delta_error_bps
            .map_or_else(|| "null".into(), |v| v.to_string());
        writeln!(
            text,
            "| {} | {} | {} | {}/{} | {} ({}) | {}/{}/{} | {} | {} | {} / {} |",
            s.arm_id,
            s.kind.name(),
            s.example_budget,
            s.evaluated,
            s.total_tasks,
            s.coverage_bps,
            s.coverage_delta_vs_flattened_bps,
            s.failures,
            s.abstentions,
            s.unsupported_schema,
            err,
            delta,
            s.paired_common_evaluated_tasks,
            paired_delta
        )
        .expect("String write");
    }
    if report.execution_enabled {
        text.push_str("\nBoundary note: external owner receipt audited offline (`execution_enabled: true`, `live_adapter_executed: false`). No RelBench dataset import, HuggingFace weight download, or relational foundation-model adapter runs inside Data Lab. RSI Lab retains learner training; Inference Lab retains serving measurements.\n");
    } else {
        text.push_str("\nBoundary note: execution is strictly default-off (`execution_enabled: false`, `live_adapter_executed: false`). No RelBench dataset import, HuggingFace weight download, or relational foundation-model adapter runs in Data Lab. RSI Lab retains learner training; Inference Lab retains serving measurements.\n");
    }
    text
}
