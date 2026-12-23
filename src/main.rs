//! Imperative shell for arguments, serialization and bounded artifact publication.

use std::env;
use std::fmt::Write as FmtWrite;
use std::fs::{self, OpenOptions};
use std::io::Write as IoWrite;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use data_lab::cohorts::{
    compare_target_cohorts, parse_target_cohort_spec_json, target_cohort_results_json,
    target_cohort_spec_json, target_cohort_summary_markdown,
};
use data_lab::cost_accounting::{
    account_experience_costs, cost_accounting_input_json, cost_accounting_results_json,
    cost_accounting_summary_markdown, parse_cost_accounting_json,
};
use data_lab::drifting_distillation::{
    drifting_distillation_input_json, drifting_distillation_results_json,
    drifting_distillation_summary_markdown, evaluate_drifting_distillation,
    parse_drifting_distillation_json,
};
use data_lab::egglog_augment::{
    default_egglog_augment_spec, egglog_augment_input_json, egglog_augment_results_json,
    egglog_augment_summary_markdown, parse_egglog_augment_json, run_egglog_augment_pipeline,
    EgglogAugmentConfig,
};
use data_lab::equivalence::{
    equivalence_qualification_input_json, equivalence_qualification_results_json,
    equivalence_qualification_summary_markdown, parse_equivalence_qualification_json,
    qualify_equivalence_keys,
};
use data_lab::frontier_novelty::{
    audit_frontier_novelty, frontier_novelty_results_json, frontier_novelty_summary_markdown,
    parse_frontier_spec_items, FrontierAuditVerdict, FrontierNoveltyPolicy,
};
use data_lab::hris_ontology::{
    compare_hris_ontology, hris_ontology_input_json, hris_ontology_results_json,
    hris_ontology_summary_markdown, parse_hris_ontology_json,
};
use data_lab::jev_decisions::{
    import_jev_decisions, jev_decisions_input_json, jev_decisions_results_json,
    jev_decisions_summary_markdown, parse_jev_decisions_json,
};
use data_lab::json::{fmt_opt_u64, quoted, MAX_JSON_BYTES};
use data_lab::learner_cohorts::{
    compare_learner_cohorts, learner_cohort_comparison_input_json,
    learner_cohort_comparison_results_json, learner_cohort_comparison_summary_markdown,
    parse_learner_cohort_comparison_json,
};
use data_lab::marin_mochi::{
    import_marin_mochi, marin_mochi_input_json, marin_mochi_results_json,
    marin_mochi_summary_markdown, parse_marin_mochi_json,
};
use data_lab::multigen_lineage::{
    audit_multigen_lineage, default_multigen_lineage_spec, ingest_lineage_dataset_text,
    multigen_lineage_input_json, multigen_lineage_manifest_json, multigen_lineage_results_json,
    multigen_lineage_summary_markdown, parse_multigen_lineage_spec_json, AuditVerdict,
    ControlArmId, LineageAuditPolicy, LineageSplitKind, MultigenLineageSpec,
};
use data_lab::noble_sft_hygiene::{
    SftHygieneVerdict, lint_noble_sft_corpus, parse_sft_corpus_jsonl_or_json,
    sft_hygiene_results_json, sft_hygiene_summary_markdown,
};
use data_lab::noble_ssa_nwsp::{
    audit_noble_ssa_nwsp, default_noble_ssa_nwsp_spec, ingest_dataset_text,
    noble_ssa_nwsp_curation_manifest_json, noble_ssa_nwsp_input_json, noble_ssa_nwsp_results_json,
    noble_ssa_nwsp_summary_markdown, parse_noble_ssa_nwsp_spec_json, DatasetSplit,
    NobleSsaNwspSpec, MAX_CORPUS_BYTES,
};
use data_lab::ontoaxiom::{
    compare_ontoaxiom, ontoaxiom_input_json, ontoaxiom_results_json, ontoaxiom_summary_markdown,
    parse_ontoaxiom_json,
};
use data_lab::replay::{
    compare_replay_policies, parse_replay_policy_spec_json, replay_policy_results_json,
    replay_policy_spec_json, replay_policy_summary_markdown,
};
use data_lab::repo_survey::{
    compare_repo_survey, parse_repo_survey_json, repo_survey_input_json, repo_survey_results_json,
    repo_survey_summary_markdown,
};
use data_lab::rollout_calibrated_chaining::{
    evaluate_rollout_chaining, parse_rollout_chaining_json, rollout_chaining_input_json,
    rollout_chaining_results_json, rollout_chaining_summary_markdown,
};
use data_lab::rsi_import::{
    import_rsi_cohort, parse_rsi_cohort_import_json, rsi_cohort_import_input_json,
    rsi_cohort_import_results_json, rsi_cohort_import_summary_markdown,
};
use data_lab::rsi_splits::{
    audit_rsi_splits, parse_rsi_split_manifest_json, rsi_split_audit_results_json,
    rsi_split_audit_summary_markdown, rsi_split_manifest_json,
};
use data_lab::selfplay_pretraining::{
    evaluate_selfplay_pretraining, parse_selfplay_pretraining_json,
    selfplay_pretraining_input_json, selfplay_pretraining_results_json,
    selfplay_pretraining_summary_markdown,
};
use data_lab::ssr_qualification::{
    parse_ssr_qualification_json, qualify_ssr, ssr_qualification_input_json,
    ssr_qualification_results_json, ssr_qualification_summary_markdown,
};
use data_lab::star_rtj::{
    compare_relational_incontext, parse_star_rtj_json, star_rtj_input_json, star_rtj_results_json,
    star_rtj_summary_markdown,
};
use data_lab::tagging_passes::{
    compare_tagging_passes, parse_tagging_passes_json, tagging_passes_input_json,
    tagging_passes_results_json, tagging_passes_summary_markdown,
};
use data_lab::theta_delta_lineage::{
    audit_theta_delta_lineage, default_theta_delta_lineage_spec, parse_theta_delta_spec_json,
    theta_delta_input_json, theta_delta_manifest_json, theta_delta_results_json,
    theta_delta_summary_markdown, ThetaDeltaAuditPolicy, ThetaDeltaVerdict,
};
use data_lab::{compare, fixture, ArmResult, Record, Scenario};

const HELP: &str = "Data Lab: bounded corpus-curation and research cohort experiments\n\nUsage:\n  data-lab benchmark --out NEW_DIRECTORY\n  data-lab audit-rsi-splits [--manifest FILE] --out NEW_DIRECTORY\n  data-lab compare-target-cohorts [--input FILE] --out NEW_DIRECTORY\n  data-lab compare-replay-policies [--input FILE] --out NEW_DIRECTORY\n  data-lab import-rsi-cohort [--input FILE] --out NEW_DIRECTORY\n  data-lab compare-learner-cohorts [--input FILE] --out NEW_DIRECTORY\n  data-lab account-experience-costs [--input FILE] --out NEW_DIRECTORY\n  data-lab qualify-equivalence-keys [--input FILE] --out NEW_DIRECTORY\n  data-lab compare-hris-ontology [--input FILE] --out NEW_DIRECTORY\n  data-lab compare-repo-survey [--input FILE] --out NEW_DIRECTORY\n  data-lab evaluate-drifting-distillation [--input FILE] --out NEW_DIRECTORY\n  data-lab evaluate-selfplay-pretraining [--input FILE] --out NEW_DIRECTORY\n  data-lab compare-relational-incontext [--input FILE] --out NEW_DIRECTORY\n  data-lab import-jev-decisions [--input FILE] --out NEW_DIRECTORY\n  data-lab import-marin-mochi [--input FILE] --out NEW_DIRECTORY\n  data-lab compare-tagging-passes [--input FILE] --out NEW_DIRECTORY\n  data-lab qualify-ssr [--input FILE] --out NEW_DIRECTORY\n  data-lab compare-rollout-chaining [--input FILE] --out NEW_DIRECTORY\n  data-lab compare-ontoaxiom [--input FILE] --out NEW_DIRECTORY\n  data-lab egglog-augment-and-parity-audit --enable-experiment [--input FILE] --out NEW_DIRECTORY\n  data-lab curate-noble-ssa-nwsp [--input FILE | [--dev FILE]... [--eval FILE]... [--anchor FILE]... [--lockbox FILE]...] [--corpus-id ID] --out NEW_DIRECTORY\n  data-lab audit-multigen-lineage [--input FILE | [--gen G1=FILE|CONTROL=FILE]... [--control CONTROL=FILE]... [--dev-guard FILE]... [--eval-confirm FILE]... [--lockbox FILE]...] [--corpus-id ID] [--max-family-share-bps BPS] [--require-teacher-calls] [--strict-family-balance] [--strict-within-gen-dups] [--forbid-heldout-family-overlap] [--allow-cross-gen-overlap] --out NEW_DIRECTORY\n  data-lab audit-theta-delta-lineage [--input FILE] [--min-refined-delta-bps BPS] [--min-midpoint-delta-bps BPS] [--require-unprojected-zero-solo-loss] --out NEW_DIRECTORY\n  data-lab lint-noble-sft --input FILE [--corpus-id ID] --out NEW_DIRECTORY\n  data-lab audit-frontier-novelty --candidate FILE [--prior-frontier FILE]... [--heldout FILE]... [--max-prior-cosine-bps BPS] [--max-heldout-cosine-bps BPS] [--max-within-cosine-bps BPS] [--min-accepted N] [--corpus-id ID] --out NEW_DIRECTORY\n  data-lab --help\n\nThe output directory must not exist; its parent must exist.\nWrites inputs.json, results.json, summary.md, then an empty COMPLETE marker.\nAuthored units are experiment accounting units; no learner, database, LLM, or GPU execution runs in Data Lab.\n";

#[derive(Debug, PartialEq, Eq)]
enum Command {
    Help,
    Benchmark(PathBuf),
    AuditRsiSplits {
        manifest: Option<PathBuf>,
        out: PathBuf,
    },
    CompareTargetCohorts {
        input: Option<PathBuf>,
        out: PathBuf,
    },
    CompareReplayPolicies {
        input: Option<PathBuf>,
        out: PathBuf,
    },
    ImportRsiCohort {
        input: Option<PathBuf>,
        out: PathBuf,
    },
    CompareLearnerCohorts {
        input: Option<PathBuf>,
        out: PathBuf,
    },
    AccountExperienceCosts {
        input: Option<PathBuf>,
        out: PathBuf,
    },
    QualifyEquivalenceKeys {
        input: Option<PathBuf>,
        out: PathBuf,
    },
    CompareHrisOntology {
        input: Option<PathBuf>,
        out: PathBuf,
    },
    CompareRepoSurvey {
        input: Option<PathBuf>,
        out: PathBuf,
    },
    EvaluateDriftingDistillation {
        input: Option<PathBuf>,
        out: PathBuf,
    },
    EvaluateSelfPlayPretraining {
        input: Option<PathBuf>,
        out: PathBuf,
    },
    CompareRelationalInContext {
        input: Option<PathBuf>,
        out: PathBuf,
    },
    ImportJevDecisions {
        input: Option<PathBuf>,
        out: PathBuf,
    },
    ImportMarinMochi {
        input: Option<PathBuf>,
        out: PathBuf,
    },
    CompareTaggingPasses {
        input: Option<PathBuf>,
        out: PathBuf,
    },
    QualifySsr {
        input: Option<PathBuf>,
        out: PathBuf,
    },
    CompareRolloutChaining {
        input: Option<PathBuf>,
        out: PathBuf,
    },
    CompareOntoaxiom {
        input: Option<PathBuf>,
        out: PathBuf,
    },
    EgglogAugmentAndParityAudit {
        enable_experiment: bool,
        input: Option<PathBuf>,
        out: PathBuf,
    },
    CurateNobleSsaNwsp {
        input: Option<PathBuf>,
        split_files: Vec<(DatasetSplit, PathBuf)>,
        corpus_id: Option<String>,
        out: PathBuf,
    },
    AuditMultigenLineage {
        input: Option<PathBuf>,
        split_files: Vec<(LineageSplitKind, PathBuf)>,
        corpus_id: Option<String>,
        policy_override: Option<LineageAuditPolicy>,
        out: PathBuf,
    },
    AuditThetaDeltaLineage {
        input: Option<PathBuf>,
        min_refined_delta_bps: Option<u32>,
        min_midpoint_delta_bps: Option<u32>,
        require_unprojected_zero_solo_loss: bool,
        out: PathBuf,
    },
    LintNobleSft {
        input: PathBuf,
        corpus_id: Option<String>,
        out: PathBuf,
    },
    AuditFrontierNovelty {
        candidate: PathBuf,
        prior_files: Vec<PathBuf>,
        heldout_files: Vec<PathBuf>,
        policy: FrontierNoveltyPolicy,
        corpus_id: Option<String>,
        out: PathBuf,
    },
}

fn valid_path_arg(value: &str) -> bool {
    !value.is_empty() && !value.starts_with('-')
}

fn parse_optional_input_and_out(
    rest: &[String],
    input_flag: &str,
    usage: &str,
) -> Result<(Option<PathBuf>, PathBuf), String> {
    let mut input: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut i = 0;
    while i < rest.len() {
        let flag = rest[i].as_str();
        let Some(val) = rest.get(i + 1) else {
            return Err(format!("missing value for {flag}; expected `{usage}`"));
        };
        if !valid_path_arg(val) {
            return Err(format!(
                "invalid path argument for {flag}; expected `{usage}`"
            ));
        }
        if flag == "--out" {
            if out.is_some() {
                return Err(format!("duplicate --out flag; expected `{usage}`"));
            }
            out = Some(PathBuf::from(val));
        } else if flag == input_flag {
            if input.is_some() {
                return Err(format!("duplicate {input_flag} flag; expected `{usage}`"));
            }
            input = Some(PathBuf::from(val));
        } else {
            return Err(format!("unexpected flag {flag}; expected `{usage}`"));
        }
        i += 2;
    }
    let Some(out_path) = out else {
        return Err(format!("missing required --out; expected `{usage}`"));
    };
    Ok((input, out_path))
}

fn parse_standard_input_command(command: &str, rest: &[String]) -> Result<Option<Command>, String> {
    if command == "audit-rsi-splits" {
        let (manifest, out) = parse_optional_input_and_out(
            rest,
            "--manifest",
            "audit-rsi-splits [--manifest FILE] --out NEW_DIRECTORY",
        )?;
        return Ok(Some(Command::AuditRsiSplits { manifest, out }));
    }
    let build: fn(Option<PathBuf>, PathBuf) -> Command = match command {
        "compare-target-cohorts" => |input, out| Command::CompareTargetCohorts { input, out },
        "compare-replay-policies" => |input, out| Command::CompareReplayPolicies { input, out },
        "import-rsi-cohort" => |input, out| Command::ImportRsiCohort { input, out },
        "compare-learner-cohorts" => |input, out| Command::CompareLearnerCohorts { input, out },
        "account-experience-costs" => |input, out| Command::AccountExperienceCosts { input, out },
        "qualify-equivalence-keys" => |input, out| Command::QualifyEquivalenceKeys { input, out },
        "compare-hris-ontology" => |input, out| Command::CompareHrisOntology { input, out },
        "compare-repo-survey" => |input, out| Command::CompareRepoSurvey { input, out },
        "evaluate-drifting-distillation" => {
            |input, out| Command::EvaluateDriftingDistillation { input, out }
        }
        "evaluate-selfplay-pretraining" => {
            |input, out| Command::EvaluateSelfPlayPretraining { input, out }
        }
        "compare-relational-incontext" => {
            |input, out| Command::CompareRelationalInContext { input, out }
        }
        "import-jev-decisions" => |input, out| Command::ImportJevDecisions { input, out },
        "import-marin-mochi" => |input, out| Command::ImportMarinMochi { input, out },
        "compare-tagging-passes" => |input, out| Command::CompareTaggingPasses { input, out },
        "qualify-ssr" => |input, out| Command::QualifySsr { input, out },
        "compare-rollout-chaining" => |input, out| Command::CompareRolloutChaining { input, out },
        "compare-ontoaxiom" => |input, out| Command::CompareOntoaxiom { input, out },
        _ => return Ok(None),
    };
    let usage = format!("{command} [--input FILE] --out NEW_DIRECTORY");
    let (input, out) = parse_optional_input_and_out(rest, "--input", &usage)?;
    Ok(Some(build(input, out)))
}

fn parse(args: &[String]) -> Result<Command, String> {
    if let [command, rest @ ..] = args {
        if let Some(cmd) = parse_standard_input_command(command, rest)? {
            return Ok(cmd);
        }
    }
    match args {
        [arg] if arg == "--help" || arg == "-h" => Ok(Command::Help),
        [command, flag, path]
            if command == "benchmark" && flag == "--out" && valid_path_arg(path) =>
        {
            Ok(Command::Benchmark(PathBuf::from(path)))
        }
        [command, rest @ ..] if command == "egglog-augment-and-parity-audit" => {
            let usage =
                "egglog-augment-and-parity-audit --enable-experiment [--input FILE] --out NEW_DIRECTORY";
            let mut enable_experiment = false;
            let mut input: Option<PathBuf> = None;
            let mut out: Option<PathBuf> = None;
            let mut i = 0;
            while i < rest.len() {
                let flag = rest[i].as_str();
                if flag == "--enable-experiment" {
                    if enable_experiment {
                        return Err(format!("duplicate --enable-experiment; expected `{usage}`"));
                    }
                    enable_experiment = true;
                    i += 1;
                    continue;
                }
                let Some(val) = rest.get(i + 1) else {
                    return Err(format!("missing value for {flag}; expected `{usage}`"));
                };
                if !valid_path_arg(val) {
                    return Err(format!(
                        "invalid path argument for {flag}; expected `{usage}`"
                    ));
                }
                if flag == "--out" {
                    if out.is_some() {
                        return Err(format!("duplicate --out flag; expected `{usage}`"));
                    }
                    out = Some(PathBuf::from(val));
                } else if flag == "--input" {
                    if input.is_some() {
                        return Err(format!("duplicate --input flag; expected `{usage}`"));
                    }
                    input = Some(PathBuf::from(val));
                } else {
                    return Err(format!("unexpected flag {flag}; expected `{usage}`"));
                }
                i += 2;
            }
            if !enable_experiment {
                return Err(format!(
                    "egglog-augment-and-parity-audit is strictly default-off; pass --enable-experiment (`{usage}`)"
                ));
            }
            let Some(out_path) = out else {
                return Err(format!("missing required --out; expected `{usage}`"));
            };
            Ok(Command::EgglogAugmentAndParityAudit {
                enable_experiment,
                input,
                out: out_path,
            })
        }
        [command, rest @ ..] if command == "curate-noble-ssa-nwsp" => {
            let usage = "curate-noble-ssa-nwsp [--input FILE | [--dev FILE]... [--eval FILE]... [--anchor FILE]... [--lockbox FILE]...] [--corpus-id ID] --out NEW_DIRECTORY";
            let mut input: Option<PathBuf> = None;
            let mut split_files: Vec<(DatasetSplit, PathBuf)> = Vec::new();
            let mut corpus_id: Option<String> = None;
            let mut out: Option<PathBuf> = None;
            let mut i = 0;
            while i < rest.len() {
                let flag = rest[i].as_str();
                let Some(val) = rest.get(i + 1) else {
                    return Err(format!("missing value for {flag}; expected `{usage}`"));
                };
                if !valid_path_arg(val) {
                    return Err(format!(
                        "invalid argument for {flag}; expected `{usage}`"
                    ));
                }
                match flag {
                    "--out" => {
                        if out.is_some() {
                            return Err(format!("duplicate --out flag; expected `{usage}`"));
                        }
                        out = Some(PathBuf::from(val));
                    }
                    "--input" => {
                        if input.is_some() {
                            return Err(format!("duplicate --input flag; expected `{usage}`"));
                        }
                        input = Some(PathBuf::from(val));
                    }
                    "--corpus-id" => {
                        if corpus_id.is_some() {
                            return Err(format!("duplicate --corpus-id flag; expected `{usage}`"));
                        }
                        corpus_id = Some(val.clone());
                    }
                    "--dev" => split_files.push((DatasetSplit::Dev, PathBuf::from(val))),
                    "--eval" => split_files.push((DatasetSplit::Eval, PathBuf::from(val))),
                    "--anchor" => split_files.push((DatasetSplit::Anchor, PathBuf::from(val))),
                    "--lockbox" => split_files.push((DatasetSplit::Lockbox, PathBuf::from(val))),
                    _ => return Err(format!("unexpected flag {flag}; expected `{usage}`")),
                }
                i += 2;
            }
            if input.is_some() && !split_files.is_empty() {
                return Err(format!(
                    "--input cannot be combined with --dev/--eval/--anchor/--lockbox; expected `{usage}`"
                ));
            }
            let Some(out_path) = out else {
                return Err(format!("missing required --out; expected `{usage}`"));
            };
            Ok(Command::CurateNobleSsaNwsp {
                input,
                split_files,
                corpus_id,
                out: out_path,
            })
        }
        [command, rest @ ..] if command == "audit-multigen-lineage" => {
            let usage = "audit-multigen-lineage [--input FILE | [--gen G1=FILE|CONTROL=FILE]... [--control CONTROL=FILE]... [--dev-guard FILE]... [--eval-confirm FILE]... [--lockbox FILE]... [--prior-exposed FILE]...] [--corpus-id ID] [--max-family-share-bps BPS] [--require-teacher-calls] [--strict-family-balance] [--strict-within-gen-dups] [--forbid-heldout-family-overlap] [--allow-cross-gen-overlap] --out NEW_DIRECTORY";
            let mut input: Option<PathBuf> = None;
            let mut split_files: Vec<(LineageSplitKind, PathBuf)> = Vec::new();
            let mut corpus_id: Option<String> = None;
            let mut out: Option<PathBuf> = None;
            let mut policy = LineageAuditPolicy::default_strict();
            let mut policy_modified = false;
            let mut i = 0;
            while i < rest.len() {
                let flag = rest[i].as_str();
                match flag {
                    "--require-teacher-calls" => {
                        policy.require_explicit_teacher_calls = true;
                        policy_modified = true;
                        i += 1;
                        continue;
                    }
                    "--strict-family-balance" => {
                        policy.fail_on_family_imbalance = true;
                        policy_modified = true;
                        i += 1;
                        continue;
                    }
                    "--strict-within-gen-dups" => {
                        policy.fail_on_within_generation_duplicates = true;
                        policy_modified = true;
                        i += 1;
                        continue;
                    }
                    "--forbid-heldout-family-overlap" => {
                        policy.forbid_held_out_family_overlap = true;
                        policy_modified = true;
                        i += 1;
                        continue;
                    }
                    "--allow-cross-gen-overlap" => {
                        policy.fail_on_cross_generation_overlap = false;
                        policy_modified = true;
                        i += 1;
                        continue;
                    }
                    _ => {}
                }
                let Some(val) = rest.get(i + 1) else {
                    return Err(format!("missing value for {flag}; expected `{usage}`"));
                };
                if !valid_path_arg(val) {
                    return Err(format!(
                        "invalid argument for {flag}; expected `{usage}`"
                    ));
                }
                match flag {
                    "--out" => {
                        if out.is_some() {
                            return Err(format!("duplicate --out flag; expected `{usage}`"));
                        }
                        out = Some(PathBuf::from(val));
                    }
                    "--input" => {
                        if input.is_some() {
                            return Err(format!("duplicate --input flag; expected `{usage}`"));
                        }
                        input = Some(PathBuf::from(val));
                    }
                    "--corpus-id" => {
                        if corpus_id.is_some() {
                            return Err(format!("duplicate --corpus-id flag; expected `{usage}`"));
                        }
                        corpus_id = Some(val.clone());
                    }
                    "--max-family-share-bps" => {
                        let bps = val.parse::<u32>().map_err(|_| {
                            format!("invalid --max-family-share-bps {val:?}; expected 1..=10000")
                        })?;
                        policy.max_family_share_bps = bps;
                        policy_modified = true;
                    }
                    "--gen" => {
                        let Some((arm_str, path_str)) = val.split_once('=') else {
                            return Err(format!(
                                "invalid --gen argument {val:?}; expected `G<N>=FILE` or `<CONTROL>=FILE` (e.g. `--gen G1=g1.jsonl`, `--gen frozen_G0=fg0.jsonl`)"
                            ));
                        };
                        if !valid_path_arg(path_str) {
                            return Err(format!(
                                "invalid path in --gen {val:?}; expected `G<N>=FILE` or `<CONTROL>=FILE`"
                            ));
                        }
                        let split = LineageSplitKind::parse_training_arm(arm_str)?;
                        split_files.push((split, PathBuf::from(path_str)));
                    }
                    "--control" => {
                        let Some((ctrl_str, path_str)) = val.split_once('=') else {
                            return Err(format!(
                                "invalid --control argument {val:?}; expected `<CONTROL>=FILE` (e.g. `--control frozen_G0=fg0.jsonl`)"
                            ));
                        };
                        if !valid_path_arg(path_str) {
                            return Err(format!(
                                "invalid path in --control {val:?}; expected `<CONTROL>=FILE`"
                            ));
                        }
                        let ctrl_id = ControlArmId::parse(ctrl_str)?;
                        split_files.push((
                            LineageSplitKind::ControlArm(ctrl_id),
                            PathBuf::from(path_str),
                        ));
                    }
                    "--dev-guard" => {
                        split_files.push((LineageSplitKind::DevGuard, PathBuf::from(val)));
                    }
                    "--eval-confirm" => {
                        split_files.push((LineageSplitKind::EvalConfirm, PathBuf::from(val)));
                    }
                    "--lockbox" => {
                        split_files.push((LineageSplitKind::Lockbox, PathBuf::from(val)));
                    }
                    "--prior-exposed" => {
                        split_files.push((LineageSplitKind::PriorExposed, PathBuf::from(val)));
                    }
                    _ => return Err(format!("unexpected flag {flag}; expected `{usage}`")),
                }
                i += 2;
            }
            if input.is_some() && !split_files.is_empty() {
                return Err(format!(
                    "--input cannot be combined with --gen/--control/--dev-guard/--eval-confirm/--lockbox/--prior-exposed; expected `{usage}`"
                ));
            }
            let validated_policy = policy.validate()?;
            let Some(out_path) = out else {
                return Err(format!("missing required --out; expected `{usage}`"));
            };
            Ok(Command::AuditMultigenLineage {
                input,
                split_files,
                corpus_id,
                policy_override: if policy_modified {
                    Some(validated_policy)
                } else {
                    None
                },
                out: out_path,
            })
        }
        [command, rest @ ..] if command == "audit-theta-delta-lineage" => {
            let usage = "audit-theta-delta-lineage [--input FILE] [--min-refined-delta-bps BPS] [--min-midpoint-delta-bps BPS] [--require-unprojected-zero-solo-loss] --out NEW_DIRECTORY";
            let mut input: Option<PathBuf> = None;
            let mut min_refined_delta_bps: Option<u32> = None;
            let mut min_midpoint_delta_bps: Option<u32> = None;
            let mut require_unprojected_zero_solo_loss = false;
            let mut out: Option<PathBuf> = None;
            let mut i = 0;
            while i < rest.len() {
                let flag = rest[i].as_str();
                if flag == "--require-unprojected-zero-solo-loss" {
                    require_unprojected_zero_solo_loss = true;
                    i += 1;
                    continue;
                }
                let Some(val) = rest.get(i + 1) else {
                    return Err(format!("missing value for {flag}; expected `{usage}`"));
                };
                if !valid_path_arg(val) {
                    return Err(format!(
                        "invalid argument for {flag}; expected `{usage}`"
                    ));
                }
                match flag {
                    "--out" => {
                        if out.is_some() {
                            return Err(format!("duplicate --out flag; expected `{usage}`"));
                        }
                        out = Some(PathBuf::from(val));
                    }
                    "--input" => {
                        if input.is_some() {
                            return Err(format!("duplicate --input flag; expected `{usage}`"));
                        }
                        input = Some(PathBuf::from(val));
                    }
                    "--min-refined-delta-bps" => {
                        let bps = val.parse::<u32>().map_err(|_| {
                            format!("invalid --min-refined-delta-bps {val:?}; expected 0..=10000")
                        })?;
                        if bps > 10_000 {
                            return Err(format!(
                                "invalid --min-refined-delta-bps {bps}; expected 0..=10000"
                            ));
                        }
                        min_refined_delta_bps = Some(bps);
                    }
                    "--min-midpoint-delta-bps" => {
                        let bps = val.parse::<u32>().map_err(|_| {
                            format!("invalid --min-midpoint-delta-bps {val:?}; expected 0..=10000")
                        })?;
                        if bps > 10_000 {
                            return Err(format!(
                                "invalid --min-midpoint-delta-bps {bps}; expected 0..=10000"
                            ));
                        }
                        min_midpoint_delta_bps = Some(bps);
                    }
                    _ => return Err(format!("unexpected flag {flag}; expected `{usage}`")),
                }
                i += 2;
            }
            let Some(out_path) = out else {
                return Err(format!("missing required --out; expected `{usage}`"));
            };
            Ok(Command::AuditThetaDeltaLineage {
                input,
                min_refined_delta_bps,
                min_midpoint_delta_bps,
                require_unprojected_zero_solo_loss,
                out: out_path,
            })
        }
        [command, rest @ ..] if command == "lint-noble-sft" => {
            let usage = "lint-noble-sft --input FILE [--corpus-id ID] --out NEW_DIRECTORY";
            let mut input: Option<PathBuf> = None;
            let mut corpus_id: Option<String> = None;
            let mut out: Option<PathBuf> = None;
            let mut i = 0;
            while i < rest.len() {
                let flag = rest[i].as_str();
                let Some(val) = rest.get(i + 1) else {
                    return Err(format!("missing value for {flag}; expected `{usage}`"));
                };
                if !valid_path_arg(val) {
                    return Err(format!(
                        "invalid argument for {flag}; expected `{usage}`"
                    ));
                }
                match flag {
                    "--input" => {
                        if input.is_some() {
                            return Err(format!("duplicate --input flag; expected `{usage}`"));
                        }
                        input = Some(PathBuf::from(val));
                    }
                    "--corpus-id" => {
                        if corpus_id.is_some() {
                            return Err(format!("duplicate --corpus-id flag; expected `{usage}`"));
                        }
                        corpus_id = Some(val.clone());
                    }
                    "--out" => {
                        if out.is_some() {
                            return Err(format!("duplicate --out flag; expected `{usage}`"));
                        }
                        out = Some(PathBuf::from(val));
                    }
                    _ => return Err(format!("unexpected flag {flag}; expected `{usage}`")),
                }
                i += 2;
            }
            let Some(input_path) = input else {
                return Err(format!("missing required --input; expected `{usage}`"));
            };
            let Some(out_path) = out else {
                return Err(format!("missing required --out; expected `{usage}`"));
            };
            Ok(Command::LintNobleSft {
                input: input_path,
                corpus_id,
                out: out_path,
            })
        }
        [cmd, rest @ ..] if cmd == "audit-frontier-novelty" => {
            let usage = "data-lab audit-frontier-novelty --candidate FILE [--prior-frontier FILE]... [--heldout FILE]... [--max-prior-cosine-bps BPS] [--max-heldout-cosine-bps BPS] [--max-within-cosine-bps BPS] [--min-accepted N] [--corpus-id ID] --out NEW_DIRECTORY";
            let mut candidate: Option<PathBuf> = None;
            let mut prior_files: Vec<PathBuf> = Vec::new();
            let mut heldout_files: Vec<PathBuf> = Vec::new();
            let mut policy = FrontierNoveltyPolicy::default();
            let mut corpus_id: Option<String> = None;
            let mut out: Option<PathBuf> = None;
            let mut i = 0usize;
            while i < rest.len() {
                let flag = rest[i].as_str();
                let Some(val) = rest.get(i + 1) else {
                    return Err(format!("missing value for {flag}; expected `{usage}`"));
                };
                match flag {
                    "--candidate" => {
                        if candidate.is_some() {
                            return Err(format!("duplicate --candidate flag; expected `{usage}`"));
                        }
                        if !valid_path_arg(val) {
                            return Err(format!("invalid path for --candidate; expected `{usage}`"));
                        }
                        candidate = Some(PathBuf::from(val));
                    }
                    "--prior-frontier" => {
                        if !valid_path_arg(val) {
                            return Err(format!("invalid path for --prior-frontier; expected `{usage}`"));
                        }
                        prior_files.push(PathBuf::from(val));
                    }
                    "--heldout" => {
                        if !valid_path_arg(val) {
                            return Err(format!("invalid path for --heldout; expected `{usage}`"));
                        }
                        heldout_files.push(PathBuf::from(val));
                    }
                    "--max-prior-cosine-bps" => {
                        policy.max_prior_cosine_bps = val
                            .parse()
                            .map_err(|_| format!("invalid --max-prior-cosine-bps `{val}`"))?;
                    }
                    "--max-heldout-cosine-bps" => {
                        policy.max_heldout_cosine_bps = val
                            .parse()
                            .map_err(|_| format!("invalid --max-heldout-cosine-bps `{val}`"))?;
                    }
                    "--max-within-cosine-bps" => {
                        policy.max_within_cosine_bps = val
                            .parse()
                            .map_err(|_| format!("invalid --max-within-cosine-bps `{val}`"))?;
                    }
                    "--min-accepted" => {
                        policy.min_accepted_candidates = val
                            .parse()
                            .map_err(|_| format!("invalid --min-accepted `{val}`"))?;
                    }
                    "--corpus-id" => {
                        if corpus_id.is_some() {
                            return Err(format!("duplicate --corpus-id flag; expected `{usage}`"));
                        }
                        corpus_id = Some(val.clone());
                    }
                    "--out" => {
                        if out.is_some() {
                            return Err(format!("duplicate --out flag; expected `{usage}`"));
                        }
                        if !valid_path_arg(val) {
                            return Err(format!("invalid path for --out; expected `{usage}`"));
                        }
                        out = Some(PathBuf::from(val));
                    }
                    _ => return Err(format!("unexpected flag {flag}; expected `{usage}`")),
                }
                i += 2;
            }
            let Some(candidate_path) = candidate else {
                return Err(format!("missing required --candidate; expected `{usage}`"));
            };
            let Some(out_path) = out else {
                return Err(format!("missing required --out; expected `{usage}`"));
            };
            Ok(Command::AuditFrontierNovelty {
                candidate: candidate_path,
                prior_files,
                heldout_files,
                policy,
                corpus_id,
                out: out_path,
            })
        }
        _ => Err(
            "expected a valid data-lab subcommand (`benchmark`, `audit-rsi-splits`, `compare-target-cohorts`, `compare-replay-policies`, `import-rsi-cohort`, `compare-learner-cohorts`, `account-experience-costs`, `qualify-equivalence-keys`, `compare-hris-ontology`, `compare-repo-survey`, `evaluate-drifting-distillation`, `evaluate-selfplay-pretraining`, `compare-relational-incontext`, `import-jev-decisions`, `import-marin-mochi`, `compare-tagging-passes`, `qualify-ssr`, `compare-rollout-chaining`, `compare-ontoaxiom`, `egglog-augment-and-parity-audit`, `curate-noble-ssa-nwsp`, `audit-multigen-lineage`, `audit-theta-delta-lineage`, `lint-noble-sft`) or `--help`"
                .into(),
        ),
    }
}

fn main() -> ExitCode {
    let args: Vec<_> = env::args().skip(1).collect();
    let command = match parse(&args) {
        Ok(command) => command,
        Err(error) => {
            eprintln!("{error}\n\n{HELP}");
            return ExitCode::from(2);
        }
    };
    let outcome = match command {
        Command::Help => {
            print!("{HELP}");
            return ExitCode::SUCCESS;
        }
        Command::Benchmark(path) => benchmark(&path),
        Command::AuditRsiSplits { manifest, out } => {
            run_audit_rsi_splits(manifest.as_deref(), &out)
        }
        Command::CompareTargetCohorts { input, out } => {
            run_compare_target_cohorts(input.as_deref(), &out)
        }
        Command::CompareReplayPolicies { input, out } => {
            run_compare_replay_policies(input.as_deref(), &out)
        }
        Command::ImportRsiCohort { input, out } => run_import_rsi_cohort(input.as_deref(), &out),
        Command::CompareLearnerCohorts { input, out } => {
            run_compare_learner_cohorts(input.as_deref(), &out)
        }
        Command::AccountExperienceCosts { input, out } => {
            run_account_experience_costs(input.as_deref(), &out)
        }
        Command::QualifyEquivalenceKeys { input, out } => {
            run_qualify_equivalence_keys(input.as_deref(), &out)
        }
        Command::CompareHrisOntology { input, out } => {
            run_compare_hris_ontology(input.as_deref(), &out)
        }
        Command::CompareRepoSurvey { input, out } => {
            run_compare_repo_survey(input.as_deref(), &out)
        }
        Command::EvaluateDriftingDistillation { input, out } => {
            run_evaluate_drifting_distillation(input.as_deref(), &out)
        }
        Command::EvaluateSelfPlayPretraining { input, out } => {
            run_evaluate_selfplay_pretraining(input.as_deref(), &out)
        }
        Command::CompareRelationalInContext { input, out } => {
            run_compare_relational_incontext(input.as_deref(), &out)
        }
        Command::ImportJevDecisions { input, out } => {
            run_import_jev_decisions(input.as_deref(), &out)
        }
        Command::ImportMarinMochi { input, out } => run_import_marin_mochi(input.as_deref(), &out),
        Command::CompareTaggingPasses { input, out } => {
            run_compare_tagging_passes(input.as_deref(), &out)
        }
        Command::QualifySsr { input, out } => run_qualify_ssr(input.as_deref(), &out),
        Command::CompareRolloutChaining { input, out } => {
            run_compare_rollout_chaining(input.as_deref(), &out)
        }
        Command::CompareOntoaxiom { input, out } => run_compare_ontoaxiom(input.as_deref(), &out),
        Command::EgglogAugmentAndParityAudit {
            enable_experiment,
            input,
            out,
        } => run_egglog_augment_and_parity_audit(enable_experiment, input.as_deref(), &out),
        Command::CurateNobleSsaNwsp {
            input,
            split_files,
            corpus_id,
            out,
        } => run_curate_noble_ssa_nwsp(input.as_deref(), &split_files, corpus_id.as_deref(), &out),
        Command::AuditMultigenLineage {
            input,
            split_files,
            corpus_id,
            policy_override,
            out,
        } => run_audit_multigen_lineage(
            input.as_deref(),
            &split_files,
            corpus_id.as_deref(),
            policy_override,
            &out,
        ),
        Command::AuditThetaDeltaLineage {
            input,
            min_refined_delta_bps,
            min_midpoint_delta_bps,
            require_unprojected_zero_solo_loss,
            out,
        } => run_audit_theta_delta_lineage(
            input.as_deref(),
            min_refined_delta_bps,
            min_midpoint_delta_bps,
            require_unprojected_zero_solo_loss,
            &out,
        ),
        Command::LintNobleSft {
            input,
            corpus_id,
            out,
        } => run_lint_noble_sft(&input, corpus_id.as_deref(), &out),
        Command::AuditFrontierNovelty {
            candidate,
            prior_files,
            heldout_files,
            policy,
            corpus_id,
            out,
        } => run_audit_frontier_novelty(
            &candidate,
            &prior_files,
            &heldout_files,
            policy,
            corpus_id.as_deref(),
            &out,
        ),
    };
    match outcome {
        Ok(summary) => {
            print!("{summary}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("data-lab: {error}");
            ExitCode::FAILURE
        }
    }
}

fn read_bounded_utf8(path: &Path) -> Result<String, String> {
    let meta = fs::metadata(path)
        .map_err(|e| format!("cannot inspect input file {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!(
            "input path {} is not a regular file",
            path.display()
        ));
    }
    if meta.len() > MAX_JSON_BYTES as u64 {
        return Err(format!(
            "input file {} exceeds maximum bounded size of {MAX_JSON_BYTES} bytes",
            path.display()
        ));
    }
    fs::read_to_string(path).map_err(|e| format!("cannot read input file {}: {e}", path.display()))
}

fn publish_named_artifacts(
    path: &Path,
    files: &[(&str, &str)],
    emit_complete: bool,
) -> Result<(), String> {
    fs::create_dir(path)
        .map_err(|e| format!("cannot create new output directory {}: {e}", path.display()))?;
    for &(name, content) in files {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path.join(name))
            .map_err(|e| format!("incomplete output at {}: {e}", path.display()))?;
        file.write_all(content.as_bytes())
            .map_err(|e| format!("incomplete output at {}: {e}", path.display()))?;
    }
    if emit_complete {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path.join("COMPLETE"))
            .map_err(|e| format!("incomplete output at {}: {e}", path.display()))?;
    }
    Ok(())
}

fn publish_artifacts(
    path: &Path,
    inputs: &str,
    results: &str,
    summary: &str,
) -> Result<(), String> {
    publish_named_artifacts(
        path,
        &[
            ("inputs.json", inputs),
            ("results.json", results),
            ("summary.md", summary),
        ],
        true,
    )
}

fn benchmark(path: &Path) -> Result<String, String> {
    let scenario = fixture::curation();
    let arms = compare(&scenario)?;
    let inputs = input_json(&scenario);
    let results = results_json(&scenario, &arms);
    let summary = summary_markdown(&scenario, &arms);
    publish_artifacts(path, &inputs, &results, &summary)?;
    Ok(summary)
}

fn run_audit_rsi_splits(manifest_path: Option<&Path>, out: &Path) -> Result<String, String> {
    let manifest = match manifest_path {
        Some(path) => parse_rsi_split_manifest_json(&read_bounded_utf8(path)?)?,
        None => fixture::rsi_splits_beyond_rules_r1(),
    };
    let result = audit_rsi_splits(&manifest)?;
    let inputs = rsi_split_manifest_json(&manifest);
    let results = rsi_split_audit_results_json(&result);
    let summary = rsi_split_audit_summary_markdown(&result);
    publish_artifacts(out, &inputs, &results, &summary)?;
    Ok(summary)
}

fn run_compare_target_cohorts(input_path: Option<&Path>, out: &Path) -> Result<String, String> {
    let spec = match input_path {
        Some(path) => parse_target_cohort_spec_json(&read_bounded_utf8(path)?)?,
        None => fixture::target_cohort_comparison_beyond_rules_r1(),
    };
    let result = compare_target_cohorts(&spec)?;
    let inputs = target_cohort_spec_json(&spec);
    let results = target_cohort_results_json(&result);
    let summary = target_cohort_summary_markdown(&result);
    publish_artifacts(out, &inputs, &results, &summary)?;
    Ok(summary)
}

fn run_compare_replay_policies(input_path: Option<&Path>, out: &Path) -> Result<String, String> {
    let spec = match input_path {
        Some(path) => parse_replay_policy_spec_json(&read_bounded_utf8(path)?)?,
        None => fixture::replay_under_corrections_v1(),
    };
    let result = compare_replay_policies(&spec)?;
    let inputs = replay_policy_spec_json(&spec);
    let results = replay_policy_results_json(&result);
    let summary = replay_policy_summary_markdown(&result);
    publish_artifacts(out, &inputs, &results, &summary)?;
    Ok(summary)
}

fn run_import_rsi_cohort(input_path: Option<&Path>, out: &Path) -> Result<String, String> {
    let spec = match input_path {
        Some(path) => parse_rsi_cohort_import_json(&read_bounded_utf8(path)?)?,
        None => fixture::rsi_cohort_import_v1(),
    };
    let result = import_rsi_cohort(&spec)?;
    let inputs = rsi_cohort_import_input_json(&spec);
    let results = rsi_cohort_import_results_json(&result);
    let summary = rsi_cohort_import_summary_markdown(&result);
    publish_artifacts(out, &inputs, &results, &summary)?;
    Ok(summary)
}

fn run_compare_learner_cohorts(input_path: Option<&Path>, out: &Path) -> Result<String, String> {
    let spec = match input_path {
        Some(path) => parse_learner_cohort_comparison_json(&read_bounded_utf8(path)?)?,
        None => fixture::learner_cohort_comparison_v1(),
    };
    let result = compare_learner_cohorts(&spec)?;
    let inputs = learner_cohort_comparison_input_json(&spec);
    let results = learner_cohort_comparison_results_json(&result);
    let summary = learner_cohort_comparison_summary_markdown(&result);
    publish_artifacts(out, &inputs, &results, &summary)?;
    Ok(summary)
}

fn run_account_experience_costs(input_path: Option<&Path>, out: &Path) -> Result<String, String> {
    let spec = match input_path {
        Some(path) => parse_cost_accounting_json(&read_bounded_utf8(path)?)?,
        None => fixture::experience_cost_accounting_v1(),
    };
    let result = account_experience_costs(&spec)?;
    let inputs = cost_accounting_input_json(&spec);
    let results = cost_accounting_results_json(&result);
    let summary = cost_accounting_summary_markdown(&result);
    publish_artifacts(out, &inputs, &results, &summary)?;
    Ok(summary)
}

fn run_qualify_equivalence_keys(input_path: Option<&Path>, out: &Path) -> Result<String, String> {
    let spec = match input_path {
        Some(path) => parse_equivalence_qualification_json(&read_bounded_utf8(path)?)?,
        None => fixture::equivalence_qualification_v1(),
    };
    let result = qualify_equivalence_keys(&spec)?;
    let inputs = equivalence_qualification_input_json(&spec);
    let results = equivalence_qualification_results_json(&result);
    let summary = equivalence_qualification_summary_markdown(&result);
    publish_artifacts(out, &inputs, &results, &summary)?;
    Ok(summary)
}

fn run_compare_hris_ontology(input_path: Option<&Path>, out: &Path) -> Result<String, String> {
    let spec = match input_path {
        Some(path) => parse_hris_ontology_json(&read_bounded_utf8(path)?)?,
        None => fixture::hris_ontology_comparison_v1(),
    };
    let result = compare_hris_ontology(&spec)?;
    let inputs = hris_ontology_input_json(&spec);
    let results = hris_ontology_results_json(&result);
    let summary = hris_ontology_summary_markdown(&result);
    publish_artifacts(out, &inputs, &results, &summary)?;
    Ok(summary)
}

fn run_compare_repo_survey(input_path: Option<&Path>, out: &Path) -> Result<String, String> {
    let spec = match input_path {
        Some(path) => parse_repo_survey_json(&read_bounded_utf8(path)?)?,
        None => fixture::repo_history_survey_v1(),
    };
    let result = compare_repo_survey(&spec)?;
    let inputs = repo_survey_input_json(&spec);
    let results = repo_survey_results_json(&result);
    let summary = repo_survey_summary_markdown(&result);
    publish_artifacts(out, &inputs, &results, &summary)?;
    Ok(summary)
}

fn run_evaluate_drifting_distillation(
    input_path: Option<&Path>,
    out: &Path,
) -> Result<String, String> {
    let spec = match input_path {
        Some(path) => parse_drifting_distillation_json(&read_bounded_utf8(path)?)?,
        None => fixture::drifting_distillation_v1(),
    };
    let result = evaluate_drifting_distillation(&spec)?;
    let inputs = drifting_distillation_input_json(&spec);
    let results = drifting_distillation_results_json(&result);
    let summary = drifting_distillation_summary_markdown(&result);
    publish_artifacts(out, &inputs, &results, &summary)?;
    Ok(summary)
}

fn run_evaluate_selfplay_pretraining(
    input_path: Option<&Path>,
    out: &Path,
) -> Result<String, String> {
    let spec = match input_path {
        Some(path) => parse_selfplay_pretraining_json(&read_bounded_utf8(path)?)?,
        None => fixture::selfplay_pretraining_v1(),
    };
    let result = evaluate_selfplay_pretraining(&spec)?;
    let inputs = selfplay_pretraining_input_json(&spec);
    let results = selfplay_pretraining_results_json(&result);
    let summary = selfplay_pretraining_summary_markdown(&result);
    publish_artifacts(out, &inputs, &results, &summary)?;
    Ok(summary)
}

fn run_compare_relational_incontext(
    input_path: Option<&Path>,
    out: &Path,
) -> Result<String, String> {
    let spec = match input_path {
        Some(path) => parse_star_rtj_json(&read_bounded_utf8(path)?)?,
        None => fixture::star_rtj_comparison_v1(),
    };
    let result = compare_relational_incontext(&spec)?;
    let inputs = star_rtj_input_json(&spec);
    let results = star_rtj_results_json(&result);
    let summary = star_rtj_summary_markdown(&result);
    publish_artifacts(out, &inputs, &results, &summary)?;
    Ok(summary)
}

fn run_import_jev_decisions(input_path: Option<&Path>, out: &Path) -> Result<String, String> {
    let spec = match input_path {
        Some(path) => parse_jev_decisions_json(&read_bounded_utf8(path)?)?,
        None => fixture::jev_decisions_import_v1(),
    };
    let result = import_jev_decisions(&spec)?;
    let inputs = jev_decisions_input_json(&spec);
    let results = jev_decisions_results_json(&result);
    let summary = jev_decisions_summary_markdown(&result);
    publish_artifacts(out, &inputs, &results, &summary)?;
    Ok(summary)
}

fn run_import_marin_mochi(input_path: Option<&Path>, out: &Path) -> Result<String, String> {
    let spec = match input_path {
        Some(path) => parse_marin_mochi_json(&read_bounded_utf8(path)?)?,
        None => fixture::marin_mochi_import_v1(),
    };
    let result = import_marin_mochi(&spec)?;
    let inputs = marin_mochi_input_json(&spec);
    let results = marin_mochi_results_json(&result);
    let summary = marin_mochi_summary_markdown(&result);
    publish_artifacts(out, &inputs, &results, &summary)?;
    Ok(summary)
}

fn run_compare_tagging_passes(input_path: Option<&Path>, out: &Path) -> Result<String, String> {
    let spec = match input_path {
        Some(path) => parse_tagging_passes_json(&read_bounded_utf8(path)?)?,
        None => fixture::tagging_passes_comparison_v1(),
    };
    let result = compare_tagging_passes(&spec)?;
    let inputs = tagging_passes_input_json(&spec);
    let results = tagging_passes_results_json(&result);
    let summary = tagging_passes_summary_markdown(&result);
    publish_artifacts(out, &inputs, &results, &summary)?;
    Ok(summary)
}

fn run_qualify_ssr(input_path: Option<&Path>, out: &Path) -> Result<String, String> {
    let spec = match input_path {
        Some(path) => parse_ssr_qualification_json(&read_bounded_utf8(path)?)?,
        None => fixture::ssr_qualification_v1(),
    };
    let result = qualify_ssr(&spec)?;
    let inputs = ssr_qualification_input_json(&spec);
    let results = ssr_qualification_results_json(&result);
    let summary = ssr_qualification_summary_markdown(&result);
    publish_artifacts(out, &inputs, &results, &summary)?;
    Ok(summary)
}

fn run_compare_rollout_chaining(input_path: Option<&Path>, out: &Path) -> Result<String, String> {
    let spec = match input_path {
        Some(path) => parse_rollout_chaining_json(&read_bounded_utf8(path)?)?,
        None => fixture::rollout_calibrated_chaining_v1(),
    };
    let result = evaluate_rollout_chaining(&spec)?;
    let inputs = rollout_chaining_input_json(&spec);
    let results = rollout_chaining_results_json(&result);
    let summary = rollout_chaining_summary_markdown(&result);
    publish_artifacts(out, &inputs, &results, &summary)?;
    Ok(summary)
}

fn run_compare_ontoaxiom(input_path: Option<&Path>, out: &Path) -> Result<String, String> {
    let spec = match input_path {
        Some(path) => parse_ontoaxiom_json(&read_bounded_utf8(path)?)?,
        None => fixture::ontoaxiom_comparison_v1(),
    };
    let result = compare_ontoaxiom(&spec)?;
    let inputs = ontoaxiom_input_json(&spec);
    let results = ontoaxiom_results_json(&result);
    let summary = ontoaxiom_summary_markdown(&result);
    publish_artifacts(out, &inputs, &results, &summary)?;
    Ok(summary)
}

fn run_egglog_augment_and_parity_audit(
    enable_experiment: bool,
    input_path: Option<&Path>,
    out: &Path,
) -> Result<String, String> {
    let spec = match input_path {
        Some(path) => parse_egglog_augment_json(&read_bounded_utf8(path)?)?,
        None => default_egglog_augment_spec(),
    };
    let config = EgglogAugmentConfig {
        enabled: enable_experiment,
        stress_seed: spec.stress_seed,
        stress_cases: spec.stress_cases,
        ..EgglogAugmentConfig::default()
    };
    let report = run_egglog_augment_pipeline(&spec, config)?;
    let inputs = egglog_augment_input_json(&spec);
    let results = egglog_augment_results_json(&report);
    let summary = egglog_augment_summary_markdown(&report);
    publish_artifacts(out, &inputs, &results, &summary)?;
    Ok(summary)
}

fn read_bounded_corpus_utf8(path: &Path) -> Result<String, String> {
    let meta = fs::metadata(path)
        .map_err(|e| format!("cannot inspect corpus file {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!(
            "corpus path {} is not a regular file",
            path.display()
        ));
    }
    if meta.len() > MAX_CORPUS_BYTES as u64 {
        return Err(format!(
            "corpus file {} exceeds maximum bounded size of {MAX_CORPUS_BYTES} bytes",
            path.display()
        ));
    }
    fs::read_to_string(path).map_err(|e| format!("cannot read corpus file {}: {e}", path.display()))
}

fn sanitize_source_label(path: &Path) -> String {
    path.file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("dataset.jsonl")
        .to_string()
}

fn publish_curation_artifacts(
    path: &Path,
    inputs: &str,
    results: &str,
    manifest: &str,
    summary: &str,
    emit_complete: bool,
) -> Result<(), String> {
    publish_named_artifacts(
        path,
        &[
            ("inputs.json", inputs),
            ("results.json", results),
            ("curation_manifest.json", manifest),
            ("summary.md", summary),
        ],
        emit_complete,
    )
}

fn run_curate_noble_ssa_nwsp(
    input_path: Option<&Path>,
    split_files: &[(DatasetSplit, PathBuf)],
    corpus_id: Option<&str>,
    out: &Path,
) -> Result<String, String> {
    let spec = if let Some(path) = input_path {
        let mut parsed = parse_noble_ssa_nwsp_spec_json(&read_bounded_corpus_utf8(path)?)?;
        if let Some(cid) = corpus_id {
            parsed.corpus_id = cid.to_string();
        }
        parsed
    } else if !split_files.is_empty() {
        let mut sources = Vec::with_capacity(split_files.len());
        let mut records = Vec::new();
        for (split, file_path) in split_files {
            let label = sanitize_source_label(file_path);
            let raw = read_bounded_corpus_utf8(file_path)?;
            let (digest, mut recs) = ingest_dataset_text(&label, *split, &raw)?;
            sources.push(digest);
            records.append(&mut recs);
        }
        NobleSsaNwspSpec {
            corpus_id: corpus_id.unwrap_or("noble-ssa-nwsp1-curated").to_string(),
            sources,
            records,
        }
    } else {
        let mut spec = default_noble_ssa_nwsp_spec();
        if let Some(cid) = corpus_id {
            spec.corpus_id = cid.to_string();
        }
        spec
    };

    let report = audit_noble_ssa_nwsp(&spec)?;
    let inputs = noble_ssa_nwsp_input_json(&spec);
    let results = noble_ssa_nwsp_results_json(&report);
    let manifest = noble_ssa_nwsp_curation_manifest_json(&report);
    let summary = noble_ssa_nwsp_summary_markdown(&report);
    publish_curation_artifacts(out, &inputs, &results, &manifest, &summary, report.passed)?;

    if !report.passed {
        let mut details = Vec::new();
        for v in report.overlap_violations.iter().take(10) {
            details.push(format!(
                "OVERLAP[{}] key={} ({}:{} <-> {}:{})",
                v.channel,
                v.key,
                v.left_split.name(),
                v.left_record_id,
                v.right_split.name(),
                v.right_record_id
            ));
        }
        for v in report.nwsp_violations.iter().take(10) {
            details.push(format!(
                "NWSP[{}] {}:{} turn={} ({} B) {}",
                v.error_code,
                v.split.name(),
                v.record_id,
                v.turn_index,
                v.byte_len,
                v.detail
            ));
        }
        return Err(format!(
            "FAIL_CLOSED: {} cross-split overlap violation(s), {} NWSP-1 hygiene violation(s): {}",
            report.overlap_violations.len(),
            report.nwsp_violations.len(),
            details.join("; ")
        ));
    }

    Ok(summary)
}

fn publish_lineage_artifacts(
    path: &Path,
    inputs: &str,
    results: &str,
    manifest: &str,
    summary: &str,
    emit_complete: bool,
) -> Result<(), String> {
    publish_named_artifacts(
        path,
        &[
            ("inputs.json", inputs),
            ("results.json", results),
            ("lineage_manifest.json", manifest),
            ("summary.md", summary),
        ],
        emit_complete,
    )
}

fn run_audit_multigen_lineage(
    input_path: Option<&Path>,
    split_files: &[(LineageSplitKind, PathBuf)],
    corpus_id: Option<&str>,
    policy_override: Option<LineageAuditPolicy>,
    out: &Path,
) -> Result<String, String> {
    let mut spec = if let Some(path) = input_path {
        parse_multigen_lineage_spec_json(&read_bounded_corpus_utf8(path)?)?
    } else if !split_files.is_empty() {
        let mut sources = Vec::with_capacity(split_files.len());
        let mut records = Vec::new();
        for (split, file_path) in split_files {
            let label = sanitize_source_label(file_path);
            let raw = read_bounded_corpus_utf8(file_path)?;
            let (digest, mut recs) = ingest_lineage_dataset_text(&label, split.clone(), &raw)?;
            sources.push(digest);
            records.append(&mut recs);
        }
        MultigenLineageSpec {
            corpus_id: "multigen-self-rsi-curated".to_string(),
            policy: LineageAuditPolicy::default_strict(),
            sources,
            records,
        }
    } else {
        default_multigen_lineage_spec()?
    };

    if let Some(cid) = corpus_id {
        spec.corpus_id = cid.to_string();
    }
    if let Some(pol) = policy_override {
        spec.policy = pol;
    }

    let report = audit_multigen_lineage(&spec)?;
    let inputs = multigen_lineage_input_json(&spec);
    let results = multigen_lineage_results_json(&report);
    let manifest = multigen_lineage_manifest_json(&report);
    let summary = multigen_lineage_summary_markdown(&report);
    publish_lineage_artifacts(out, &inputs, &results, &manifest, &summary, report.passed)?;

    match report.verdict {
        AuditVerdict::Pass | AuditVerdict::PassWithWarnings => Ok(summary),
        AuditVerdict::FailClosed => {
            let codes: Vec<&str> = report.violation_codes.iter().map(|c| c.as_str()).collect();
            let mut details = Vec::new();
            for v in report.held_out_leaks.iter().take(6) {
                details.push(format!(
                    "HELDOUT_LEAK[{}] key={} ({}:{} <-> {}:{})",
                    v.channel.as_str(),
                    v.key,
                    v.left_split.label(),
                    v.left_record_id,
                    v.right_split.label(),
                    v.right_record_id
                ));
            }
            for v in report.cross_held_out_overlaps.iter().take(4) {
                details.push(format!(
                    "CROSS_HELDOUT[{}] key={} ({}:{} <-> {}:{})",
                    v.channel.as_str(),
                    v.key,
                    v.left_split.label(),
                    v.left_record_id,
                    v.right_split.label(),
                    v.right_record_id
                ));
            }
            for v in report.cross_generation_overlaps.iter().take(6) {
                details.push(format!(
                    "CROSS_GEN[{}] key={} ({}:{} <-> {}:{})",
                    v.channel.as_str(),
                    v.key,
                    v.earlier_generation.label(),
                    v.earlier_record_id,
                    v.later_generation.label(),
                    v.later_record_id
                ));
            }
            for v in report.teacher_contaminations.iter().take(6) {
                details.push(format!(
                    "TEACHER[{}] {}:{} observed={}",
                    v.kind.as_str(),
                    v.split.label(),
                    v.record_id,
                    v.observed_value
                ));
            }
            for f in report.family_imbalance_flags.iter().take(4) {
                details.push(format!(
                    "IMBALANCE[{}] {}={}/{} ({} bps > {} bps)",
                    f.generation.label(),
                    f.dominant_family,
                    f.dominant_count,
                    f.total_records,
                    f.dominant_share_bps,
                    f.max_family_share_bps
                ));
            }
            for d in report.within_generation_ssa_duplicates.iter().take(4) {
                details.push(format!(
                    "WITHIN_GEN_DUP[{}] {} -> {} (alpha={})",
                    d.generation.label(),
                    d.duplicate_record_id,
                    d.canonical_record_id,
                    d.alpha_ssa_sha256
                ));
            }
            for v in report.prior_exposed_leaks.iter().take(6) {
                details.push(format!(
                    "PRIOR_EXPOSED[{}] key={} ({}:{} <-> {}:{})",
                    v.channel.as_str(),
                    v.key,
                    v.left_split.label(),
                    v.left_record_id,
                    v.right_split.label(),
                    v.right_record_id
                ));
            }
            for d in report.within_control_arm_ssa_duplicates.iter().take(4) {
                details.push(format!(
                    "WITHIN_CONTROL_DUP[{}] {} -> {} (alpha={})",
                    d.control_arm.label(),
                    d.duplicate_record_id,
                    d.canonical_record_id,
                    d.alpha_ssa_sha256
                ));
            }
            Err(format!(
                "FAIL_CLOSED[{}]: held_out_leaks={}, cross_held_out={}, prior_exposed={}, cross_gen={}, teacher_contam={}, family_imbalance={}, within_gen_dups={}, within_control_dups={}: {}",
                codes.join(","),
                report.held_out_leaks.len(),
                report.cross_held_out_overlaps.len(),
                report.prior_exposed_leaks.len(),
                report.cross_generation_overlaps.len(),
                report.teacher_contaminations.len(),
                report.family_imbalance_flags.len(),
                report.within_generation_ssa_duplicates.len(),
                report.within_control_arm_ssa_duplicates.len(),
                details.join("; ")
            ))
        }
    }
}

fn publish_theta_delta_artifacts(
    path: &Path,
    inputs: &str,
    results: &str,
    manifest: &str,
    summary: &str,
    emit_complete: bool,
) -> Result<(), String> {
    publish_named_artifacts(
        path,
        &[
            ("inputs.json", inputs),
            ("results.json", results),
            ("theta_delta_lineage_manifest.json", manifest),
            ("summary.md", summary),
        ],
        emit_complete,
    )
}

fn run_audit_theta_delta_lineage(
    input_path: Option<&Path>,
    min_refined_delta_bps: Option<u32>,
    min_midpoint_delta_bps: Option<u32>,
    require_unprojected_zero_solo_loss: bool,
    out: &Path,
) -> Result<String, String> {
    let spec = if let Some(path) = input_path {
        parse_theta_delta_spec_json(&read_bounded_corpus_utf8(path)?)?
    } else {
        default_theta_delta_lineage_spec()
    };

    let mut policy = ThetaDeltaAuditPolicy::default_strict();
    if let Some(bps) = min_refined_delta_bps {
        policy.min_refined_delta_cos = f64::from(bps) / 10_000.0;
    }
    if let Some(bps) = min_midpoint_delta_bps {
        policy.min_midpoint_delta_cos = f64::from(bps) / 10_000.0;
    }
    policy.require_zero_solo_loss_on_unprojected = require_unprojected_zero_solo_loss;

    let report = audit_theta_delta_lineage(&spec, policy)?;
    let inputs = theta_delta_input_json(&spec);
    let results = theta_delta_results_json(&report);
    let manifest = theta_delta_manifest_json(&report);
    let summary = theta_delta_summary_markdown(&report);
    publish_theta_delta_artifacts(out, &inputs, &results, &manifest, &summary, report.passed)?;

    match report.verdict {
        ThetaDeltaVerdict::Pass => Ok(summary),
        ThetaDeltaVerdict::FailClosed => {
            let codes: Vec<&str> = report.violation_codes.iter().map(|c| c.as_str()).collect();
            let details: Vec<String> = report
                .violations
                .iter()
                .take(8)
                .map(|v| format!("{}[{}]: {}", v.code.as_str(), v.arm_name, v.detail))
                .collect();
            Err(format!(
                "FAIL_CLOSED[{}]: violations={}: {}",
                codes.join(","),
                report.violations.len(),
                details.join("; ")
            ))
        }
    }
}

fn run_lint_noble_sft(
    input_path: &Path,
    corpus_id_override: Option<&str>,
    out: &Path,
) -> Result<String, String> {
    let raw = read_bounded_corpus_utf8(input_path)?;
    let records = parse_sft_corpus_jsonl_or_json(&raw)?;
    let corpus_id = corpus_id_override
        .map(str::to_string)
        .unwrap_or_else(|| {
            input_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("noble_sft_corpus")
                .to_string()
        });
    let report = lint_noble_sft_corpus(&corpus_id, &records)?;
    let inputs = format!(
        "{{\"schema\":\"data-lab.lint-noble-sft.inputs.v1\",\"corpus_id\":{},\"record_count\":{}}}\n",
        quoted(&corpus_id),
        records.len()
    );
    let results = sft_hygiene_results_json(&report);
    let summary = sft_hygiene_summary_markdown(&report);
    let passed = report.verdict == SftHygieneVerdict::Pass;
    publish_named_artifacts(
        out,
        &[
            ("inputs.json", &inputs),
            ("results.json", &results),
            ("summary.md", &summary),
        ],
        passed,
    )?;

    match report.verdict {
        SftHygieneVerdict::Pass => Ok(summary),
        SftHygieneVerdict::FailClosed => {
            let codes: Vec<&str> = report.counts_by_code.keys().map(String::as_str).collect();
            let details: Vec<String> = report
                .findings
                .iter()
                .take(8)
                .map(|f| format!("{}[{}:L{}]: {}", f.code.as_str(), f.record_id, f.line, f.detail))
                .collect();
            Err(format!(
                "FAIL_CLOSED[{}]: failed_records={}/{}: {}",
                codes.join(","),
                report.failed_records,
                report.total_records,
                details.join("; ")
            ))
        }
    }
}

fn run_audit_frontier_novelty(
    candidate_path: &Path,
    prior_files: &[PathBuf],
    heldout_files: &[PathBuf],
    policy: FrontierNoveltyPolicy,
    corpus_id_override: Option<&str>,
    out: &Path,
) -> Result<String, String> {
    let cand_raw = read_bounded_corpus_utf8(candidate_path)?;
    let candidates = parse_frontier_spec_items(&cand_raw, "candidate")?;
    let mut prior_items = Vec::new();
    for p in prior_files {
        let raw = read_bounded_corpus_utf8(p)?;
        prior_items.extend(parse_frontier_spec_items(&raw, "prior")?);
    }
    let mut heldout_items = Vec::new();
    for h in heldout_files {
        let raw = read_bounded_corpus_utf8(h)?;
        heldout_items.extend(parse_frontier_spec_items(&raw, "heldout")?);
    }
    let corpus_id = corpus_id_override
        .map(str::to_string)
        .unwrap_or_else(|| {
            candidate_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("frontier_novelty")
                .to_string()
        });
    let report = audit_frontier_novelty(
        &corpus_id,
        &prior_items,
        &heldout_items,
        &candidates,
        policy,
    );
    let inputs = format!(
        "{{\"schema\":\"data-lab.audit-frontier-novelty.inputs.v1\",\"corpus_id\":{},\"prior_count\":{},\"heldout_count\":{},\"candidate_count\":{},\"max_prior_cosine_bps\":{},\"max_heldout_cosine_bps\":{},\"max_within_cosine_bps\":{},\"min_accepted\":{}}}\n",
        quoted(&corpus_id),
        prior_items.len(),
        heldout_items.len(),
        candidates.len(),
        policy.max_prior_cosine_bps,
        policy.max_heldout_cosine_bps,
        policy.max_within_cosine_bps,
        policy.min_accepted_candidates,
    );
    let results = frontier_novelty_results_json(&report);
    let summary = frontier_novelty_summary_markdown(&report);
    let passed = report.verdict == FrontierAuditVerdict::Pass;
    publish_named_artifacts(
        out,
        &[
            ("inputs.json", &inputs),
            ("results.json", &results),
            ("summary.md", &summary),
        ],
        passed,
    )?;
    match report.verdict {
        FrontierAuditVerdict::Pass => Ok(summary),
        FrontierAuditVerdict::FailClosed => Err(format!(
            "frontier novelty FAIL_CLOSED: accepted={} < min_accepted={} (rejected={}, heldout_collisions={})",
            report.accepted_count,
            policy.min_accepted_candidates,
            report.rejected_count,
            report.heldout_collision_count,
        )),
    }
}

fn optional_number(value: Option<u64>) -> String {
    fmt_opt_u64(value)
}

fn record_json(record: &Record) -> String {
    format!("{{\"id\":{},\"domain\":{},\"family\":{},\"content_key\":{},\"split\":{},\"label_cost_units\":{}}}",
        quoted(&record.id), quoted(&record.domain), quoted(&record.family), quoted(&record.content_key),
        quoted(record.split.name()), optional_number(record.label_cost_units))
}

fn input_json(scenario: &Scenario) -> String {
    let records: Vec<_> = scenario.records.iter().map(record_json).collect();
    format!("{{\"schema\":\"data-lab.inputs.v1\",\"scenario_id\":{},\"budget_units\":{},\"cost_basis\":\"authored labeling units; no currency or wall time\",\"records\":[{}]}}\n",
        quoted(&scenario.id), scenario.budget_units, records.join(",\n"))
}

fn results_json(scenario: &Scenario, arms: &[ArmResult]) -> String {
    let reports: Vec<_> = arms.iter().map(|arm| {
        let p = &arm.population;
        let domains: Vec<_> = arm.domains.iter().map(|d| format!(
            "{{\"domain\":{},\"eligible_records\":{},\"selected_records\":{},\"charged_units\":{}}}",
            quoted(&d.domain), d.eligible_records, d.selected_records, d.charged_units)).collect();
        let rows: Vec<_> = arm.rows.iter().map(|row| format!(
            "{{\"record\":{},\"component_id\":{},\"disposition\":{},\"duplicate_of\":{},\"selection_order\":{},\"charged_units\":{}}}",
            record_json(&row.record), quoted(&row.component_id), quoted(row.disposition.name()),
            row.duplicate_of.as_deref().map_or_else(|| "null".into(), quoted),
            row.selection_order.map_or_else(|| "null".into(), |rank| rank.to_string()), row.charged_units)).collect();
        format!("{{\"policy\":{},\"population\":{{\"total\":{},\"selected\":{},\"budget_excluded\":{},\"held_out\":{},\"split_quarantined\":{},\"duplicate\":{},\"unknown_cost\":{}}},\"eligible_records\":{},\"selected_domains\":{},\"eligible_domains\":{},\"charged_units\":{},\"remaining_units\":{},\"domains\":[{}],\"rows\":[{}]}}",
            quoted(arm.policy.name()), p.total, p.selected, p.budget_excluded, p.held_out, p.split_quarantined,
            p.duplicate, p.unknown_cost, arm.eligible_records, arm.selected_domains, arm.domains.len(),
            arm.charged_units, arm.remaining_units, domains.join(",\n"), rows.join(",\n"))
    }).collect();
    format!("{{\"schema\":\"data-lab.report.v1\",\"scenario_id\":{},\"budget_units\":{},\"package_version\":{},\"source_revision\":null,\"source_revision_status\":\"not_recorded\",\"measurement_scope\":\"authored curation mechanics and labeling-unit accounting; no learner, transfer or physical-cost measurement\",\"arms\":[{}]}}\n",
        quoted(&scenario.id), scenario.budget_units, quoted(env!("CARGO_PKG_VERSION")), reports.join(",\n"))
}

fn summary_markdown(scenario: &Scenario, arms: &[ArmResult]) -> String {
    let mut text = format!("# Data Lab authored curation report\n\nScenario `{}`; common labeling-unit budget {}. Costs and identities are authored development inputs.\n\n| Policy | Selected/eligible | Selected/all rows | Domain coverage | Charged/budget units | Budget excluded |\n| --- | --- | --- | --- | --- | --- |\n", scenario.id, scenario.budget_units);
    for arm in arms {
        writeln!(
            text,
            "| {} | {}/{} | {}/{} | {}/{} | {}/{} | {} |",
            arm.policy.name(),
            arm.population.selected,
            arm.eligible_records,
            arm.population.selected,
            arm.population.total,
            arm.selected_domains,
            arm.domains.len(),
            arm.charged_units,
            scenario.budget_units,
            arm.population.budget_excluded
        )
        .expect("String write");
    }
    text.push_str("\n## Complete exclusion accounting\n\n| Policy | Held out | Cross-split lineage | Duplicate | Unknown cost |\n| --- | --- | --- | --- | --- |\n");
    for arm in arms {
        let p = &arm.population;
        writeln!(
            text,
            "| {} | {} | {} | {} | {} |",
            arm.policy.name(),
            p.held_out,
            p.split_quarantined,
            p.duplicate,
            p.unknown_cost
        )
        .expect("String write");
    }
    text.push_str("\nPrimary reasons are mutually exclusive, in order: held-out split, transitive cross-split lineage, unknown cost, duplicate, then selection/budget. Optional cost fields remain present for every row, so the unknown-cost reason is not a count of every unknown field. Duplicate representatives are the first eligible known-cost training record in authored order; an unknown-cost copy cannot block a later known-cost copy.\n\nDomain coverage uses domains with eligible canonical training records as its denominator. The balanced arm prefers an affordable record in the least-selected domain, with authored order for ties. It does not optimize semantic diversity or guarantee learning gains. Both arms may skip unaffordable records. Explicit zero cost is allowed; absent cost is unknown and excluded. Only selected labeling units debit the budget; acquisition, generation, checking, compute, and opportunity costs are not measured.\n\nFamily/content equivalence is supplied administrative metadata. Its transitive closure is used only to exclude contaminated components. No held-out labels or outcomes are supplied or scored. The selector is trusted code in one process; this is not an access-control boundary or a proof of semantic deduplication.\n\nNo learner, model, external corpus, owner integration, or physical cost instrument executed. Coverage differences do not demonstrate transferable improvement. Raw rows retain every input record and its primary disposition. Suite/package labels are not content hashes, and source revision is explicitly unrecorded. The empty `COMPLETE` marker means the artifact set was published, not that a training or evaluation run succeeded.\n");
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use data_lab::multigen_lineage::GenerationId;

    #[test]
    fn serialization_preserves_control_characters_and_unknown_values() {
        assert_eq!(quoted("\"\\\n\u{0000}é"), "\"\\\"\\\\\\n\\u0000é\"");
        assert_eq!(optional_number(None), "null");
        assert_eq!(optional_number(Some(0)), "0");
    }

    #[test]
    fn malformed_arguments_are_rejected() {
        for args in [
            vec![],
            vec!["benchmark", "--out", ""],
            vec!["benchmark", "--out", "--bad"],
            vec!["benchmark", "--out", "x", "extra"],
            vec!["audit-rsi-splits"],
            vec!["audit-rsi-splits", "--manifest", "m.json"],
            vec!["audit-rsi-splits", "--out", "a", "--out", "b"],
            vec!["audit-rsi-splits", "--unknown", "x", "--out", "a"],
            vec!["compare-target-cohorts"],
            vec!["compare-target-cohorts", "--input", "-bad", "--out", "a"],
            vec![
                "compare-target-cohorts",
                "--input",
                "a",
                "--input",
                "b",
                "--out",
                "c",
            ],
            vec!["compare-replay-policies"],
            vec!["compare-replay-policies", "--input", "-bad", "--out", "a"],
            vec![
                "compare-replay-policies",
                "--input",
                "a",
                "--input",
                "b",
                "--out",
                "c",
            ],
            vec!["import-rsi-cohort"],
            vec!["compare-learner-cohorts", "--input", "-bad", "--out", "a"],
            vec!["account-experience-costs", "--out", "a", "--out", "b"],
            vec!["qualify-equivalence-keys", "--unknown", "x", "--out", "a"],
            vec!["compare-hris-ontology"],
            vec!["compare-repo-survey", "--input", "-bad", "--out", "a"],
            vec!["evaluate-drifting-distillation", "--out", "a", "--out", "b"],
            vec![
                "evaluate-selfplay-pretraining",
                "--unknown",
                "x",
                "--out",
                "a",
            ],
            vec!["compare-relational-incontext", "--input", "x"],
            vec!["import-jev-decisions"],
            vec!["import-marin-mochi", "--input", "-bad", "--out", "a"],
            vec!["compare-tagging-passes", "--out", "a", "--out", "b"],
            vec!["qualify-ssr", "--unknown", "x", "--out", "a"],
            vec!["compare-rollout-chaining", "--input", "-bad", "--out", "a"],
            vec!["audit-multigen-lineage"],
            vec![
                "audit-multigen-lineage",
                "--gen",
                "G0=g0.jsonl",
                "--out",
                "a",
            ],
            vec!["audit-multigen-lineage", "--gen", "badformat", "--out", "a"],
            vec![
                "audit-multigen-lineage",
                "--gen",
                "frozen_=fg0.jsonl",
                "--out",
                "a",
            ],
            vec![
                "audit-multigen-lineage",
                "--gen",
                "dev_guard=g.jsonl",
                "--out",
                "a",
            ],
            vec![
                "audit-multigen-lineage",
                "--control",
                "G1=g1.jsonl",
                "--out",
                "a",
            ],
            vec![
                "audit-multigen-lineage",
                "--control",
                "badformat",
                "--out",
                "a",
            ],
            vec![
                "audit-multigen-lineage",
                "--input",
                "a.json",
                "--gen",
                "G1=g1.jsonl",
                "--out",
                "out",
            ],
            vec![
                "audit-multigen-lineage",
                "--input",
                "a.json",
                "--control",
                "frozen_G0=fg0.jsonl",
                "--out",
                "out",
            ],
            vec![
                "audit-multigen-lineage",
                "--max-family-share-bps",
                "0",
                "--out",
                "out",
            ],
        ] {
            assert!(
                parse(&args.into_iter().map(String::from).collect::<Vec<_>>()).is_err(),
                "expected error for malformed args"
            );
        }
    }

    #[test]
    fn valid_subcommands_parse_cleanly() {
        assert_eq!(
            parse(&["audit-rsi-splits".into(), "--out".into(), "out-dir".into()]).unwrap(),
            Command::AuditRsiSplits {
                manifest: None,
                out: PathBuf::from("out-dir")
            }
        );
        assert_eq!(
            parse(&[
                "audit-rsi-splits".into(),
                "--manifest".into(),
                "in.json".into(),
                "--out".into(),
                "out-dir".into()
            ])
            .unwrap(),
            Command::AuditRsiSplits {
                manifest: Some(PathBuf::from("in.json")),
                out: PathBuf::from("out-dir")
            }
        );
        assert_eq!(
            parse(&[
                "compare-target-cohorts".into(),
                "--out".into(),
                "out-dir".into(),
                "--input".into(),
                "spec.json".into()
            ])
            .unwrap(),
            Command::CompareTargetCohorts {
                input: Some(PathBuf::from("spec.json")),
                out: PathBuf::from("out-dir")
            }
        );
        assert_eq!(
            parse(&[
                "compare-replay-policies".into(),
                "--out".into(),
                "out-dir".into(),
                "--input".into(),
                "replay.json".into()
            ])
            .unwrap(),
            Command::CompareReplayPolicies {
                input: Some(PathBuf::from("replay.json")),
                out: PathBuf::from("out-dir")
            }
        );
        assert_eq!(
            parse(&[
                "import-rsi-cohort".into(),
                "--input".into(),
                "imp.json".into(),
                "--out".into(),
                "out-dir".into()
            ])
            .unwrap(),
            Command::ImportRsiCohort {
                input: Some(PathBuf::from("imp.json")),
                out: PathBuf::from("out-dir")
            }
        );
        assert_eq!(
            parse(&[
                "compare-learner-cohorts".into(),
                "--out".into(),
                "out-dir".into()
            ])
            .unwrap(),
            Command::CompareLearnerCohorts {
                input: None,
                out: PathBuf::from("out-dir")
            }
        );
        assert_eq!(
            parse(&[
                "account-experience-costs".into(),
                "--out".into(),
                "out-dir".into()
            ])
            .unwrap(),
            Command::AccountExperienceCosts {
                input: None,
                out: PathBuf::from("out-dir")
            }
        );
        assert_eq!(
            parse(&[
                "qualify-equivalence-keys".into(),
                "--out".into(),
                "out-dir".into()
            ])
            .unwrap(),
            Command::QualifyEquivalenceKeys {
                input: None,
                out: PathBuf::from("out-dir")
            }
        );
        assert_eq!(
            parse(&[
                "compare-hris-ontology".into(),
                "--out".into(),
                "out-dir".into()
            ])
            .unwrap(),
            Command::CompareHrisOntology {
                input: None,
                out: PathBuf::from("out-dir")
            }
        );
        assert_eq!(
            parse(&[
                "compare-repo-survey".into(),
                "--input".into(),
                "s.json".into(),
                "--out".into(),
                "out-dir".into()
            ])
            .unwrap(),
            Command::CompareRepoSurvey {
                input: Some(PathBuf::from("s.json")),
                out: PathBuf::from("out-dir")
            }
        );
        assert_eq!(
            parse(&[
                "evaluate-drifting-distillation".into(),
                "--out".into(),
                "out-dir".into()
            ])
            .unwrap(),
            Command::EvaluateDriftingDistillation {
                input: None,
                out: PathBuf::from("out-dir")
            }
        );
        assert_eq!(
            parse(&[
                "evaluate-selfplay-pretraining".into(),
                "--out".into(),
                "out-dir".into()
            ])
            .unwrap(),
            Command::EvaluateSelfPlayPretraining {
                input: None,
                out: PathBuf::from("out-dir")
            }
        );
        assert_eq!(
            parse(&[
                "compare-relational-incontext".into(),
                "--out".into(),
                "out-dir".into()
            ])
            .unwrap(),
            Command::CompareRelationalInContext {
                input: None,
                out: PathBuf::from("out-dir")
            }
        );
        assert_eq!(
            parse(&[
                "import-jev-decisions".into(),
                "--out".into(),
                "out-dir".into()
            ])
            .unwrap(),
            Command::ImportJevDecisions {
                input: None,
                out: PathBuf::from("out-dir")
            }
        );
        assert_eq!(
            parse(&[
                "import-marin-mochi".into(),
                "--input".into(),
                "m.json".into(),
                "--out".into(),
                "out-dir".into()
            ])
            .unwrap(),
            Command::ImportMarinMochi {
                input: Some(PathBuf::from("m.json")),
                out: PathBuf::from("out-dir")
            }
        );
        assert_eq!(
            parse(&[
                "compare-tagging-passes".into(),
                "--out".into(),
                "out-dir".into()
            ])
            .unwrap(),
            Command::CompareTaggingPasses {
                input: None,
                out: PathBuf::from("out-dir")
            }
        );
        assert_eq!(
            parse(&["qualify-ssr".into(), "--out".into(), "out-dir".into()]).unwrap(),
            Command::QualifySsr {
                input: None,
                out: PathBuf::from("out-dir")
            }
        );
        assert_eq!(
            parse(&[
                "compare-rollout-chaining".into(),
                "--input".into(),
                "rc.json".into(),
                "--out".into(),
                "out-dir".into()
            ])
            .unwrap(),
            Command::CompareRolloutChaining {
                input: Some(PathBuf::from("rc.json")),
                out: PathBuf::from("out-dir")
            }
        );
        assert_eq!(
            parse(&[
                "compare-ontoaxiom".into(),
                "--input".into(),
                "oa.json".into(),
                "--out".into(),
                "out-dir".into()
            ])
            .unwrap(),
            Command::CompareOntoaxiom {
                input: Some(PathBuf::from("oa.json")),
                out: PathBuf::from("out-dir")
            }
        );
        assert_eq!(
            parse(&[
                "audit-multigen-lineage".into(),
                "--gen".into(),
                "G1=g1.jsonl".into(),
                "--gen".into(),
                "G2=g2.jsonl".into(),
                "--gen".into(),
                "frozen_G0=fg0.jsonl".into(),
                "--control".into(),
                "placebo_wrong_route=pl.jsonl".into(),
                "--dev-guard".into(),
                "guard.jsonl".into(),
                "--eval-confirm".into(),
                "confirm.jsonl".into(),
                "--lockbox".into(),
                "lb.json".into(),
                "--prior-exposed".into(),
                "prior_v1.jsonl".into(),
                "--strict-family-balance".into(),
                "--out".into(),
                "out-dir".into(),
            ])
            .unwrap(),
            Command::AuditMultigenLineage {
                input: None,
                split_files: vec![
                    (
                        LineageSplitKind::MinedGeneration(GenerationId::new(1).unwrap()),
                        PathBuf::from("g1.jsonl")
                    ),
                    (
                        LineageSplitKind::MinedGeneration(GenerationId::new(2).unwrap()),
                        PathBuf::from("g2.jsonl")
                    ),
                    (
                        LineageSplitKind::ControlArm(ControlArmId::parse("frozen_G0").unwrap()),
                        PathBuf::from("fg0.jsonl")
                    ),
                    (
                        LineageSplitKind::ControlArm(
                            ControlArmId::parse("placebo_wrong_route").unwrap()
                        ),
                        PathBuf::from("pl.jsonl")
                    ),
                    (LineageSplitKind::DevGuard, PathBuf::from("guard.jsonl")),
                    (
                        LineageSplitKind::EvalConfirm,
                        PathBuf::from("confirm.jsonl")
                    ),
                    (LineageSplitKind::Lockbox, PathBuf::from("lb.json")),
                    (
                        LineageSplitKind::PriorExposed,
                        PathBuf::from("prior_v1.jsonl")
                    ),
                ],
                corpus_id: None,
                policy_override: Some(LineageAuditPolicy {
                    fail_on_family_imbalance: true,
                    ..LineageAuditPolicy::default_strict()
                }),
                out: PathBuf::from("out-dir"),
            }
        );
    }
}
