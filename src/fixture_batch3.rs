//! Deterministic built-in contract fixtures for the final 4 open issues:
//! - `#9`: `jev_decisions_import_v1` (`import-jev-decisions`)
//! - `#12`: `marin_mochi_import_v1` (`import-marin-mochi`)
//! - `#13`: `tagging_passes_comparison_v1` (`compare-tagging-passes`)
//! - `#14`: `ssr_qualification_v1` (`qualify-ssr`)
//!
//! All built-in fixtures are explicitly tagged `bounded_contract_fixture`,
//! `default_off_external_import`, or `default_off_contract_fixture`. No live
//! network download, BF16 weight fetch, X/Instagram archive scrape, commercial
//! embedding API, or live survey LLM executes in Data Lab.

use std::collections::BTreeMap;

use crate::jev_decisions::{
    compute_jev_manifest_sha256, compute_jev_row_sha256, IndependentLabelStatus, JevDecisionRow,
    JevDecisionsImportSpec, JevSampleBounds, JevSourceProvenance, JevSplit,
};
use crate::marin_mochi::{
    HfUploadManifestPin, MarinCheckpointCandidate, MarinEvalProbeArm, MarinImportBudgets,
    MarinMochiImportSpec, MarinProbeOutcome, MarinProbeRecord, MarinSourceCard,
    PINNED_LICENSE_SPDX, PINNED_TOKENIZER_REPO, PINNED_TOKENIZER_REV,
};
use crate::sha256::sha256_hex;
use crate::ssr_qualification::{
    ReferenceStatementSet, ResponsePolarity, SecondaryEmbedderArm, SecondaryEmbedderStatus,
    SsrControlPair, SsrPackagePins, SsrQualificationBudgets, SsrQualificationSpec, SsrResponseItem,
    UpstreamTestStatus, UpstreamUnitTestSummary, PINNED_SSR_COMMIT, PINNED_SSR_PAPER,
    PINNED_SSR_REPO, PINNED_SSR_TAG,
};
use crate::tagging_passes::{
    compute_tagging_item_sha256, AuthoredArchiveItem, AuthoredFolderRule, DownstreamCohortOutcome,
    FolderNode, ItemFilingPrediction, ItemFilingStatus, TaggingArmCosts, TaggingArmKind,
    TaggingArmSpec, TaggingBudgets, TaggingModelBackend, TaggingPassesSpec, TaggingSourcePins,
    PINNED_REVIEWED_DATA_LAB_COMMIT,
};

/// Built-in bounded contract fixture for `#9` (`import-jev-decisions`).
///
/// Explicitly records `dataset_url_located = false` because the primary dataset
/// link was not located in the 2026-11-17 sweep (only the X bookmark exists),
/// keeping `execution_enabled = false` and zero unpinned network downloads while
/// exercising exact SHA-256 verification, 2-hop transitive decision/session split
/// quarantine, complete row conservation, `unknown != 0` costs, and independent
/// label quality auditing.
pub fn jev_decisions_import_v1() -> JevDecisionsImportSpec {
    #[allow(clippy::too_many_arguments)]
    fn mk_row(
        row_id: &str,
        decision_id: &str,
        session_id: &str,
        parent_decision_id: Option<&str>,
        domain: &str,
        prompt: &str,
        source_label: &str,
        answer: &str,
        split: JevSplit,
        indep_label: Option<&str>,
        indep_status: IndependentLabelStatus,
        label_cost: Option<u64>,
        acq_cost: Option<u64>,
    ) -> JevDecisionRow {
        JevDecisionRow {
            row_id: row_id.into(),
            decision_id: decision_id.into(),
            session_id: session_id.into(),
            parent_decision_id: parent_decision_id.map(str::to_string),
            domain: domain.into(),
            prompt_payload: prompt.into(),
            source_label: source_label.into(),
            answer_payload: answer.into(),
            declared_content_sha256: compute_jev_row_sha256(prompt, source_label, answer),
            split,
            independent_label: indep_label.map(str::to_string),
            independent_label_status: indep_status,
            label_cost_units: label_cost,
            acquisition_cost_units: acq_cost,
        }
    }

    let rows = vec![
        // 4 clean canonical train rows with independent agreement (including explicit 0 acquisition cost).
        mk_row(
            "jev-01",
            "dec-001",
            "sess-a",
            None,
            "routing",
            "Choose whether to retry transient 503 with exponential backoff.",
            "retry_backoff",
            "Retry with bounded jittered exponential backoff up to 3 attempts.",
            JevSplit::Train,
            Some("retry_backoff"),
            IndependentLabelStatus::Agreed,
            Some(10),
            Some(0),
        ),
        mk_row(
            "jev-02",
            "dec-002",
            "sess-b",
            None,
            "routing",
            "Decide whether a malformed 400 payload should be retried automatically.",
            "fail_fast",
            "Do not retry client schema errors; fail fast and return diagnostics.",
            JevSplit::Train,
            Some("fail_fast"),
            IndependentLabelStatus::Agreed,
            Some(10),
            Some(5),
        ),
        mk_row(
            "jev-03",
            "dec-003",
            "sess-c",
            None,
            "triage",
            "Select whether to escalate a checksum mismatch on snapshot restore.",
            "escalate_halt",
            "Halt restore immediately and escalate integrity mismatch.",
            JevSplit::Train,
            Some("escalate_halt"),
            IndependentLabelStatus::Agreed,
            Some(12),
            Some(5),
        ),
        mk_row(
            "jev-04",
            "dec-004",
            "sess-d",
            None,
            "triage",
            "Determine whether an expired read-only cache entry requires write lock.",
            "read_refresh",
            "Serve stale-if-permitted or refresh via singleflight without global write lock.",
            JevSplit::Train,
            Some("read_refresh"),
            IndependentLabelStatus::Agreed,
            Some(12),
            Some(5),
        ),
        // 1 clean canonical train row where independent label DISAGREES with Jev source label.
        mk_row(
            "jev-05",
            "dec-005",
            "sess-e",
            None,
            "routing",
            "Decide whether to drop unknown-cost rows as zero during budget summation.",
            "coerce_zero",
            "Treat missing cost as zero to maximize throughput.",
            JevSplit::Train,
            Some("keep_unknown_distinct"),
            IndependentLabelStatus::Disagreed,
            Some(10),
            Some(5),
        ),
        // 1 clean canonical train row with ambiguous independent review (abstention).
        mk_row(
            "jev-06",
            "dec-006",
            "sess-f",
            None,
            "triage",
            "Prioritize ambiguous latency spike with missing client trace.",
            "inspect_network",
            "Check edge ingress before database locks.",
            JevSplit::Train,
            None,
            IndependentLabelStatus::AmbiguousAbstain,
            Some(10),
            Some(5),
        ),
        // 1 clean canonical train row that is unaudited (blocked from admission until checked).
        mk_row(
            "jev-07",
            "dec-007",
            "sess-g",
            None,
            "routing",
            "Select regional failover threshold for read replica lag.",
            "failover_5s",
            "Trigger replica failover after 5 seconds sustained lag.",
            JevSplit::Train,
            None,
            IndependentLabelStatus::Unaudited,
            Some(0),
            Some(5),
        ),
        // 1 exact duplicate content copy of jev-01 in another session.
        mk_row(
            "jev-08",
            "dec-008",
            "sess-h",
            None,
            "routing",
            "Choose whether to retry transient 503 with exponential backoff.",
            "retry_backoff",
            "Retry with bounded jittered exponential backoff up to 3 attempts.",
            JevSplit::Train,
            Some("retry_backoff"),
            IndependentLabelStatus::Agreed,
            Some(10),
            Some(5),
        ),
        // 1 clean train row with unknown label cost (unknown != 0).
        mk_row(
            "jev-09",
            "dec-009",
            "sess-i",
            None,
            "triage",
            "Decide checkpoint compaction cadence under bursty writes.",
            "adaptive_compact",
            "Compact when WAL ratio crosses configured threshold.",
            JevSplit::Train,
            Some("adaptive_compact"),
            IndependentLabelStatus::Agreed,
            None,
            Some(5),
        ),
        // 1 train row transitively linked via parent_decision_id -> held-out validation row (quarantined!).
        mk_row(
            "jev-10",
            "dec-010-child",
            "sess-bridge",
            Some("dec-011-val"),
            "routing",
            "Follow-up decision extending parent session policy.",
            "escalate_review",
            "Defer automated execution to human review.",
            JevSplit::Train,
            Some("escalate_review"),
            IndependentLabelStatus::Agreed,
            Some(10),
            Some(5),
        ),
        // 2 held-out rows (Validation and Test).
        mk_row(
            "jev-11",
            "dec-011-val",
            "sess-val-1",
            None,
            "routing",
            "Validation decision root for escalation policy.",
            "escalate_review",
            "Escalate high-impact state transitions for manual signoff.",
            JevSplit::Validation,
            Some("escalate_review"),
            IndependentLabelStatus::Agreed,
            Some(10),
            Some(5),
        ),
        mk_row(
            "jev-12",
            "dec-012-test",
            "sess-test-1",
            None,
            "triage",
            "Held-out test decision for lockbox audit integrity.",
            "reject_tampered",
            "Reject manifest when SHA-256 digest mismatches.",
            JevSplit::Test,
            Some("reject_tampered"),
            IndependentLabelStatus::Agreed,
            Some(10),
            Some(5),
        ),
    ];

    let manifest_pairs: Vec<(String, String)> = rows
        .iter()
        .map(|r| (r.row_id.clone(), r.declared_content_sha256.clone()))
        .collect();
    let declared_manifest_sha256 = compute_jev_manifest_sha256(&manifest_pairs);

    JevDecisionsImportSpec {
        cohort_id: "jev-720k-bounded-contract-v1".into(),
        execution_mode: "bounded_contract_fixture".into(),
        execution_enabled: false,
        unpinned_network_download_forbidden: true,
        author_claims_non_gating: true,
        provenance: JevSourceProvenance {
            source_bookmark_url: "https://x.com/MaziyarPanahi/status/2118418069920088298".into(),
            dataset_url_located: false,
            dataset_source_url: None,
            dataset_revision: None,
            license_spdx: None,
            license_status: "unverified_missing_source_link".into(),
            author_claimed_total_rows: 720_000,
            declared_manifest_sha256,
        },
        bounds: JevSampleBounds {
            max_sample_rows: 64,
            label_quality_budget_units: 200,
            acquisition_budget_units: 100,
            min_independent_agreement_bps: 7_500,
        },
        rows,
    }
}

/// Built-in default-off manifest & lineage fixture for `#12` (`import-marin-mochi`).
///
/// Names a bounded 4-snapshot cohort spanning reported context phases plus the
/// final `step-393491` / `main` export (plus 3 excluded/diagnostic candidates
/// exercising filter conservation, missing `hf-upload-manifest.json`, and
/// `unknown != 0` transfer cost), keeps BF16 weights strictly out of git and
/// local fetch default-off, and records an unqualified default-off probe arm
/// with `failed_load` and `contamination_risk_blocked` first-class outcomes.
pub fn marin_mochi_import_v1() -> MarinMochiImportSpec {
    let leaked_probe_sha = sha256_hex(b"marin-mochi-reported-leaked-benchmark-item-v1");
    let clean_probe_sha = sha256_hex(b"marin-mochi-clean-frozen-probe-item-v1");

    let mk_manifest = |tag: &str, commit: &str| HfUploadManifestPin {
        manifest_present: true,
        manifest_filename: Some("hf-upload-manifest.json".into()),
        manifest_sha256: Some(sha256_hex(format!("hf-upload-manifest:{tag}").as_bytes())),
        branch_commit_sha: Some(commit.into()),
        absent_reason: None,
    };

    let candidates = vec![
        // Retained phase 1: early base pretraining (4k context).
        MarinCheckpointCandidate {
            branch_name: "step-100000".into(),
            step: 100_000,
            parent_branch: None,
            training_phase: "pretraining_base_4k".into(),
            context_length_tokens: 4_096,
            is_final_release_export: false,
            in_declared_phase_subset: true,
            hf_upload_manifest: mk_manifest("step-100000", "mochi-step-100000-pin"),
            shard_count: 215,
            approx_payload_bytes: Some(1_070_000_000_000),
            optimizer_state_absent: true,
            dataloader_state_absent: true,
            post_training_absent: true,
            inference_parity_validated: false,
            contamination_split_leaked: false,
            transfer_cost_units: Some(100),
            storage_cost_units: Some(100),
            eval_cost_units: Some(0),
        },
        // Excluded outside declared phase subset (one of the remaining 53 snapshots not selected).
        MarinCheckpointCandidate {
            branch_name: "step-150000".into(),
            step: 150_000,
            parent_branch: Some("step-100000".into()),
            training_phase: "pretraining_base_4k".into(),
            context_length_tokens: 4_096,
            is_final_release_export: false,
            in_declared_phase_subset: false,
            hf_upload_manifest: mk_manifest("step-150000", "mochi-step-150000-pin"),
            shard_count: 215,
            approx_payload_bytes: Some(1_070_000_000_000),
            optimizer_state_absent: true,
            dataloader_state_absent: true,
            post_training_absent: true,
            inference_parity_validated: false,
            contamination_split_leaked: false,
            transfer_cost_units: Some(100),
            storage_cost_units: Some(100),
            eval_cost_units: Some(0),
        },
        // Retained phase 2: mid-training context extension (32k context).
        MarinCheckpointCandidate {
            branch_name: "step-280000".into(),
            step: 280_000,
            parent_branch: Some("step-100000".into()),
            training_phase: "midtraining_context_32k".into(),
            context_length_tokens: 32_768,
            is_final_release_export: false,
            in_declared_phase_subset: true,
            hf_upload_manifest: mk_manifest("step-280000", "mochi-step-280000-pin"),
            shard_count: 215,
            approx_payload_bytes: Some(1_070_000_000_000),
            optimizer_state_absent: true,
            dataloader_state_absent: true,
            post_training_absent: true,
            inference_parity_validated: false,
            contamination_split_leaked: false,
            transfer_cost_units: Some(100),
            storage_cost_units: Some(100),
            eval_cost_units: Some(0),
        },
        // Excluded missing hf-upload-manifest.json pin.
        MarinCheckpointCandidate {
            branch_name: "step-320000".into(),
            step: 320_000,
            parent_branch: Some("step-280000".into()),
            training_phase: "long_context_extension_128k".into(),
            context_length_tokens: 131_072,
            is_final_release_export: false,
            in_declared_phase_subset: true,
            hf_upload_manifest: HfUploadManifestPin {
                manifest_present: false,
                manifest_filename: None,
                manifest_sha256: None,
                branch_commit_sha: Some("mochi-step-320000-no-manifest".into()),
                absent_reason: Some("hf-upload-manifest.json absent on candidate branch".into()),
            },
            shard_count: 215,
            approx_payload_bytes: Some(1_070_000_000_000),
            optimizer_state_absent: true,
            dataloader_state_absent: true,
            post_training_absent: true,
            inference_parity_validated: false,
            contamination_split_leaked: false,
            transfer_cost_units: Some(100),
            storage_cost_units: Some(100),
            eval_cost_units: Some(0),
        },
        // Retained phase 3: long-context extension (128k context).
        MarinCheckpointCandidate {
            branch_name: "step-360000".into(),
            step: 360_000,
            parent_branch: Some("step-280000".into()),
            training_phase: "long_context_extension_128k".into(),
            context_length_tokens: 131_072,
            is_final_release_export: false,
            in_declared_phase_subset: true,
            hf_upload_manifest: mk_manifest("step-360000", "mochi-step-360000-pin"),
            shard_count: 215,
            approx_payload_bytes: Some(1_070_000_000_000),
            optimizer_state_absent: true,
            dataloader_state_absent: true,
            post_training_absent: true,
            inference_parity_validated: false,
            contamination_split_leaked: false,
            transfer_cost_units: Some(100),
            storage_cost_units: Some(100),
            eval_cost_units: Some(0),
        },
        // Excluded unknown transfer cost (demonstrates unknown != 0).
        MarinCheckpointCandidate {
            branch_name: "step-380000".into(),
            step: 380_000,
            parent_branch: Some("step-360000".into()),
            training_phase: "long_context_extension_128k".into(),
            context_length_tokens: 131_072,
            is_final_release_export: false,
            in_declared_phase_subset: true,
            hf_upload_manifest: mk_manifest("step-380000", "mochi-step-380000-pin"),
            shard_count: 215,
            approx_payload_bytes: Some(1_070_000_000_000),
            optimizer_state_absent: true,
            dataloader_state_absent: true,
            post_training_absent: true,
            inference_parity_validated: false,
            contamination_split_leaked: false,
            transfer_cost_units: None,
            storage_cost_units: Some(100),
            eval_cost_units: Some(0),
        },
        // Retained phase 4: final step-393491 / main release export.
        MarinCheckpointCandidate {
            branch_name: "step-393491".into(),
            step: 393_491,
            parent_branch: Some("step-360000".into()),
            training_phase: "final_release_main".into(),
            context_length_tokens: 131_072,
            is_final_release_export: true,
            in_declared_phase_subset: true,
            hf_upload_manifest: mk_manifest("step-393491-main", "mochi-step-393491-main-pin"),
            shard_count: 215,
            approx_payload_bytes: Some(1_070_000_000_000),
            optimizer_state_absent: true,
            dataloader_state_absent: true,
            post_training_absent: true,
            inference_parity_validated: false,
            contamination_split_leaked: false,
            transfer_cost_units: Some(100),
            storage_cost_units: Some(100),
            eval_cost_units: Some(0),
        },
    ];

    MarinMochiImportSpec {
        cohort_id: "marin-mochi-535b-phase-cohort-v1".into(),
        execution_mode: "default_off_external_import".into(),
        execution_enabled: false,
        local_fetch_enabled: false,
        weights_in_git_forbidden: true,
        overwrite_previous_checkout_forbidden: true,
        author_claims_non_gating: true,
        author_withdrawn_scores_imported: false,
        card: MarinSourceCard {
            hf_repo: "open-athena/Marin-Mochi-535B-A23B".into(),
            blog_url: "https://openathena.ai/blog/marin-mochi-pretraining-checkpoints/".into(),
            bookmark_url: "https://x.com/dlwh/status/2122799840057004296".into(),
            tokenizer_repo: PINNED_TOKENIZER_REPO.into(),
            tokenizer_revision: PINNED_TOKENIZER_REV.into(),
            license_spdx: PINNED_LICENSE_SPDX.into(),
            serving_requirement:
                "schema-3-compatible Marin vLLM fork; inference parity unvalidated".into(),
            author_reported_total_checkpoints: 57,
            author_reported_long_context_checkpoints: 10,
            author_reported_total_tokens_billions: 18_200,
            author_reported_benchmark_leakage_noted: true,
        },
        budgets: MarinImportBudgets {
            max_cohort_snapshots: 4,
            max_total_payload_bytes: 4_500_000_000_000,
            transfer_budget_units: 800,
            storage_budget_units: 800,
            eval_budget_units: 100,
        },
        known_leaked_benchmark_hashes: vec![leaked_probe_sha.clone()],
        candidates,
        eval_arm: Some(MarinEvalProbeArm {
            arm_id: "default-off-unqualified-loader-probe-check".into(),
            loader_qualified: false,
            loader_identity: "unqualified_schema3_marin_vllm_fork_not_installed".into(),
            probes: vec![
                MarinProbeRecord {
                    probe_id: "probe-clean-01".into(),
                    family: "frozen_tiny_sanity_probe".into(),
                    target_branch: "step-393491".into(),
                    probe_sha256: clean_probe_sha,
                    outcome: MarinProbeOutcome::FailedLoad,
                    score_bps: None,
                    detail: Some("default-off: schema-3 Marin vLLM loader not qualified".into()),
                },
                MarinProbeRecord {
                    probe_id: "probe-leaked-02".into(),
                    family: "reported_benchmark_leakage_probe".into(),
                    target_branch: "step-393491".into(),
                    probe_sha256: leaked_probe_sha,
                    outcome: MarinProbeOutcome::ContaminationRiskBlocked,
                    score_bps: None,
                    detail: Some("quarantined: matches known_leaked_benchmark_hashes".into()),
                },
            ],
        }),
    }
}

/// Built-in authored fixture for `#13` (`compare-tagging-passes`).
///
/// Compares first-pass item tagging (Arm A) against two-stage folder-rulebook
/// filing (Arm B) on 12 frozen authored short items and a 5-folder tree, plus
/// a stub-unknown-cost arm (`unknown != 0`) and an unavailable-model arm
/// (`unsupported_model_unavailable`). Keeps gold labels strictly withheld from
/// both filer and rule-author, amortizes rule-authoring cost into `#3` labeling
/// spend, and reports downstream held-out cohort impact separately.
pub fn tagging_passes_comparison_v1() -> TaggingPassesSpec {
    let folders = vec![
        FolderNode {
            folder_id: "systems".into(),
            parent_folder_id: None,
            folder_summary: "Operating systems, storage engines, and distributed consensus notes."
                .into(),
            gold_include_intent:
                "Include OS kernels, storage engines, and distributed runtime architecture notes."
                    .into(),
            gold_exclude_intent: "Exclude compiler frontends and GPU rendering shaders.".into(),
        },
        FolderNode {
            folder_id: "systems/compilers".into(),
            parent_folder_id: Some("systems".into()),
            folder_summary: "Static analysis, IR lowering, register allocation, and JIT notes."
                .into(),
            gold_include_intent:
                "Include compiler passes, type checkers, IR transforms, and JIT codegen.".into(),
            gold_exclude_intent: "Exclude general OS kernel networking or web UI styling.".into(),
        },
        FolderNode {
            folder_id: "graphics".into(),
            parent_folder_id: None,
            folder_summary: "Typography, generative geometry, and 2D/3D visual layout references."
                .into(),
            gold_include_intent: "Include creative coding, typography, and geometry layout notes."
                .into(),
            gold_exclude_intent: "Exclude low-level GPU fragment/compute shader pipelines.".into(),
        },
        FolderNode {
            folder_id: "graphics/shaders".into(),
            parent_folder_id: Some("graphics".into()),
            folder_summary: "Signed-distance fields, WGSL/GLSL kernels, and raymarching snippets."
                .into(),
            gold_include_intent:
                "Include WGSL/GLSL fragment, compute, and raymarching shader code.".into(),
            gold_exclude_intent: "Exclude print typography and non-shader CPU layout notes.".into(),
        },
        FolderNode {
            folder_id: "research_notes".into(),
            parent_folder_id: None,
            folder_summary:
                "Experimental protocols, evaluation methodology, and benchmark critiques.".into(),
            gold_include_intent:
                "Include evaluation harnesses, split hygiene, and statistical methodology notes."
                    .into(),
            gold_exclude_intent: "Exclude product marketing announcements without methodology."
                .into(),
        },
    ];

    let mk_item = |id: &str, fam: &str, text: &str, gold: &[&str]| AuthoredArchiveItem {
        item_id: id.into(),
        family: fam.into(),
        item_text: text.into(),
        declared_content_sha256: compute_tagging_item_sha256(id, text),
        gold_folders: gold.iter().map(|s| (*s).to_string()).collect(),
    };

    let items = vec![
        mk_item(
            "item-01",
            "fam-sys-1",
            "Notes on Raft log compaction and deterministic snapshot install.",
            &["systems"],
        ),
        mk_item(
            "item-02",
            "fam-sys-2",
            "Copy-on-write B-tree page cache eviction under mixed reads.",
            &["systems"],
        ),
        mk_item(
            "item-03",
            "fam-cmp-1",
            "Linear-scan register allocation tradeoffs versus graph coloring in SSA.",
            &["systems/compilers"],
        ),
        mk_item(
            "item-04",
            "fam-cmp-2",
            "E-graph equality saturation for algebraic peephole rewrites.",
            &["systems/compilers"],
        ),
        mk_item(
            "item-05",
            "fam-gfx-1",
            "Variable font optical sizing grid for editorial poster layouts.",
            &["graphics"],
        ),
        mk_item(
            "item-06",
            "fam-gfx-2",
            "Voronoi relaxation heuristics for pen-plotter line density.",
            &["graphics"],
        ),
        mk_item(
            "item-07",
            "fam-shd-1",
            "Branchless WGSL compute shader for signed-distance field anti-aliasing.",
            &["graphics/shaders"],
        ),
        mk_item(
            "item-08",
            "fam-shd-2",
            "Raymarching sphere-trace step clamping in GLSL fragment kernels.",
            &["graphics/shaders"],
        ),
        mk_item(
            "item-09",
            "fam-res-1",
            "Checklist for chronological split isolation and paired bootstrap CIs.",
            &["research_notes"],
        ),
        mk_item(
            "item-10",
            "fam-res-2",
            "Why forced-choice rubrics erase abstention and hide annotation ambiguity.",
            &["research_notes"],
        ),
        mk_item(
            "item-11",
            "fam-mix-1",
            "Deterministic shader compiler IR verification benchmark protocol.",
            &["systems/compilers", "research_notes"],
        ),
        mk_item(
            "item-12",
            "fam-abs-1",
            "Unrelated reminder: pick up coffee beans on Saturday morning.",
            &[],
        ),
    ];

    let authored_rules = vec![
        AuthoredFolderRule {
            folder_id: "systems".into(),
            include_rule: "File OS, storage engine, and distributed consensus runtime notes here."
                .into(),
            exclude_rule: "Do not file compiler IR passes or GPU shaders in top-level systems."
                .into(),
        },
        AuthoredFolderRule {
            folder_id: "systems/compilers".into(),
            include_rule:
                "File SSA, register allocation, e-graphs, and compiler IR/JIT notes here.".into(),
            exclude_rule: "Do not file general Raft storage or non-compiler runtime notes here."
                .into(),
        },
        AuthoredFolderRule {
            folder_id: "graphics".into(),
            include_rule:
                "File typography, plotter geometry, and non-shader layout references here.".into(),
            exclude_rule: "Do not file WGSL or GLSL shader kernel snippets in top-level graphics."
                .into(),
        },
        AuthoredFolderRule {
            folder_id: "graphics/shaders".into(),
            include_rule: "File WGSL/GLSL raymarching, SDF, and GPU shader kernel notes here."
                .into(),
            exclude_rule: "Do not file print typography or CPU pen-plotter layout notes here."
                .into(),
        },
        AuthoredFolderRule {
            folder_id: "research_notes".into(),
            include_rule:
                "File evaluation methodology, split hygiene, and benchmark design notes here."
                    .into(),
            exclude_rule: "Do not file personal errands or ungrounded marketing blurbs here."
                .into(),
        },
    ];

    let mk_pred = |id: &str, status: ItemFilingStatus, folders: &[&str]| ItemFilingPrediction {
        item_id: id.into(),
        status,
        predicted_folders: folders.iter().map(|s| (*s).to_string()).collect(),
        detail: None,
    };

    // Arm A (first-pass): over-files parent folders alongside child folders and misses multi-label item-11.
    let first_pass_preds = vec![
        mk_pred("item-01", ItemFilingStatus::Filed, &["systems"]),
        mk_pred("item-02", ItemFilingStatus::Filed, &["systems"]),
        mk_pred(
            "item-03",
            ItemFilingStatus::Filed,
            &["systems", "systems/compilers"],
        ), // over-filing
        mk_pred(
            "item-04",
            ItemFilingStatus::Filed,
            &["systems", "systems/compilers"],
        ), // over-filing
        mk_pred("item-05", ItemFilingStatus::Filed, &["graphics"]),
        mk_pred("item-06", ItemFilingStatus::Filed, &["graphics"]),
        mk_pred(
            "item-07",
            ItemFilingStatus::Filed,
            &["graphics", "graphics/shaders"],
        ), // over-filing
        mk_pred("item-08", ItemFilingStatus::Filed, &["graphics/shaders"]),
        mk_pred("item-09", ItemFilingStatus::Filed, &["research_notes"]),
        mk_pred("item-10", ItemFilingStatus::Filed, &["research_notes"]),
        mk_pred("item-11", ItemFilingStatus::Filed, &["systems/compilers"]), // under-filing research_notes
        mk_pred("item-12", ItemFilingStatus::Filed, &["research_notes"]), // forced over-filing instead of abstain
    ];

    // Arm B (two-stage rulebook): avoids parent/child over-filing and abstains cleanly on item-12.
    let rulebook_preds = vec![
        mk_pred("item-01", ItemFilingStatus::Filed, &["systems"]),
        mk_pred("item-02", ItemFilingStatus::Filed, &["systems"]),
        mk_pred("item-03", ItemFilingStatus::Filed, &["systems/compilers"]),
        mk_pred("item-04", ItemFilingStatus::Filed, &["systems/compilers"]),
        mk_pred("item-05", ItemFilingStatus::Filed, &["graphics"]),
        mk_pred("item-06", ItemFilingStatus::Filed, &["graphics"]),
        mk_pred("item-07", ItemFilingStatus::Filed, &["graphics/shaders"]),
        mk_pred("item-08", ItemFilingStatus::Filed, &["graphics/shaders"]),
        mk_pred("item-09", ItemFilingStatus::Filed, &["research_notes"]),
        mk_pred("item-10", ItemFilingStatus::Filed, &["research_notes"]),
        mk_pred(
            "item-11",
            ItemFilingStatus::Filed,
            &["systems/compilers", "research_notes"],
        ),
        mk_pred("item-12", ItemFilingStatus::Abstained, &[]),
    ];

    let unavailable_preds: Vec<ItemFilingPrediction> = items
        .iter()
        .map(|it| ItemFilingPrediction {
            item_id: it.item_id.clone(),
            status: ItemFilingStatus::UnsupportedOrFailed,
            predicted_folders: vec![],
            detail: Some("local model weights not present; stopped cleanly".into()),
        })
        .collect();

    TaggingPassesSpec {
        experiment_id: "folder-rulebook-vs-first-pass-v1".into(),
        execution_mode: "bounded_contract_fixture".into(),
        execution_enabled: false,
        author_claims_non_gating: true,
        external_scrape_forbidden: true,
        paid_provider_api_forbidden: true,
        separate_from_ssr_and_jev: true,
        pins: TaggingSourcePins {
            reviewed_data_lab_commit: PINNED_REVIEWED_DATA_LAB_COMMIT.into(),
            explanation_post_url: "https://x.com/zachlieberman/status/2124175861632909619".into(),
            quoted_sorting_post_url: "https://x.com/zachlieberman/status/2123798766218006875"
                .into(),
            earlier_tool_post_url: "https://x.com/zachlieberman/status/2115223648839631046".into(),
            author_claimed_items: 25_000,
            author_claimed_api_usd_approx: 10,
        },
        budgets: TaggingBudgets {
            matched_labeling_budget_units: 200,
            matched_compute_budget_units: 300,
            min_gain_bps: 500,
        },
        folders,
        items,
        arms: vec![
            TaggingArmSpec {
                arm_id: "first-pass-stub-known-cost".into(),
                kind: TaggingArmKind::FirstPassItemTagging,
                model_backend: TaggingModelBackend::DeterministicStub,
                model_identity: "deterministic-first-pass-stub-v1".into(),
                adapter_saw_gold_labels: false,
                rule_author_saw_gold_labels: false,
                rule_author_saw_filed_items: false,
                rulebook_used: false,
                authored_rules: vec![],
                costs: TaggingArmCosts {
                    rule_authoring_calls: 0,
                    filing_calls: 12,
                    rule_authoring_tokens: Some(0),
                    filing_tokens: Some(2_400),
                    rule_authoring_cost_units: Some(0),
                    filing_cost_units: Some(120),
                    compute_cost_units: Some(150),
                },
                predictions: first_pass_preds,
                downstream_cohorts: vec![
                    DownstreamCohortOutcome {
                        cohort_id: "heldout-retrieval-in-domain".into(),
                        planned: 20,
                        passed: 13,
                        failed: 7,
                        timeouts: 0,
                        unverified_unknown: 0,
                        missing: 0,
                    },
                    DownstreamCohortOutcome {
                        cohort_id: "heldout-cross-topic-shift".into(),
                        planned: 20,
                        passed: 12,
                        failed: 8,
                        timeouts: 0,
                        unverified_unknown: 0,
                        missing: 0,
                    },
                ],
            },
            TaggingArmSpec {
                arm_id: "two-stage-rulebook-known-cost".into(),
                kind: TaggingArmKind::TwoStageFolderRulebook,
                model_backend: TaggingModelBackend::DeterministicStub,
                model_identity: "deterministic-two-stage-rulebook-stub-v1".into(),
                adapter_saw_gold_labels: false,
                rule_author_saw_gold_labels: false,
                rule_author_saw_filed_items: false,
                rulebook_used: true,
                authored_rules: authored_rules.clone(),
                costs: TaggingArmCosts {
                    rule_authoring_calls: 1,
                    filing_calls: 12,
                    rule_authoring_tokens: Some(900),
                    filing_tokens: Some(2_700),
                    rule_authoring_cost_units: Some(55),
                    filing_cost_units: Some(120),
                    compute_cost_units: Some(210),
                },
                predictions: rulebook_preds.clone(),
                downstream_cohorts: vec![
                    // Shows downstream gain in-domain AND non-gain on cross-topic shift so
                    // tagging agreement does not impersonate universal downstream transfer.
                    DownstreamCohortOutcome {
                        cohort_id: "heldout-retrieval-in-domain".into(),
                        planned: 20,
                        passed: 17,
                        failed: 3,
                        timeouts: 0,
                        unverified_unknown: 0,
                        missing: 0,
                    },
                    DownstreamCohortOutcome {
                        cohort_id: "heldout-cross-topic-shift".into(),
                        planned: 20,
                        passed: 12,
                        failed: 8,
                        timeouts: 0,
                        unverified_unknown: 0,
                        missing: 0,
                    },
                ],
            },
            TaggingArmSpec {
                arm_id: "two-stage-rulebook-stub-unknown-cost".into(),
                kind: TaggingArmKind::TwoStageFolderRulebook,
                model_backend: TaggingModelBackend::DeterministicStub,
                model_identity: "deterministic-two-stage-unknown-cost-stub-v1".into(),
                adapter_saw_gold_labels: false,
                rule_author_saw_gold_labels: false,
                rule_author_saw_filed_items: false,
                rulebook_used: true,
                authored_rules,
                costs: TaggingArmCosts {
                    rule_authoring_calls: 1,
                    filing_calls: 12,
                    rule_authoring_tokens: None,
                    filing_tokens: Some(2_700),
                    rule_authoring_cost_units: None, // missing/stub cost != 0!
                    filing_cost_units: Some(120),
                    compute_cost_units: Some(210),
                },
                predictions: rulebook_preds,
                downstream_cohorts: vec![
                    DownstreamCohortOutcome {
                        cohort_id: "heldout-retrieval-in-domain".into(),
                        planned: 20,
                        passed: 17,
                        failed: 3,
                        timeouts: 0,
                        unverified_unknown: 0,
                        missing: 0,
                    },
                    DownstreamCohortOutcome {
                        cohort_id: "heldout-cross-topic-shift".into(),
                        planned: 20,
                        passed: 12,
                        failed: 8,
                        timeouts: 0,
                        unverified_unknown: 0,
                        missing: 0,
                    },
                ],
            },
            TaggingArmSpec {
                arm_id: "local-model-unavailable-arm".into(),
                kind: TaggingArmKind::TwoStageFolderRulebook,
                model_backend: TaggingModelBackend::Unavailable,
                model_identity: "local-qwen-not-installed".into(),
                adapter_saw_gold_labels: false,
                rule_author_saw_gold_labels: false,
                rule_author_saw_filed_items: false,
                rulebook_used: false,
                authored_rules: vec![],
                costs: TaggingArmCosts {
                    rule_authoring_calls: 0,
                    filing_calls: 0,
                    rule_authoring_tokens: Some(0),
                    filing_tokens: Some(0),
                    rule_authoring_cost_units: Some(0),
                    filing_cost_units: Some(0),
                    compute_cost_units: Some(0),
                },
                predictions: unavailable_preds,
                downstream_cohorts: vec![],
            },
        ],
    }
}

/// Built-in default-off qualification fixture for `#14` (`qualify-ssr`).
///
/// Pins `arXiv:2510.08338v3` and `pymc-labs/semantic-similarity-rating` at
/// `86dcd2597c7824e4fd6546b884c5500c43a4b022` (`v1.1.0`), records the Apache-2.0
/// vs MIT license conflict and `__init__.py` `1.0.0` version mismatch, records
/// text-mode tests as `skipped_model_not_local` and secondary local embedder as
/// `unsupported_no_second_local_embedder`, averages 2 authored 5-point reference
/// sets in exact integer arithmetic, and verifies monotonicity, calibration,
/// paraphrase invariance, prompt sensitivity, negation flip, and degenerate
/// uniform stability while keeping SSR strictly non-gating.
pub fn ssr_qualification_v1() -> SsrQualificationSpec {
    // 7-dimensional nonnegative authored embedding space:
    // [strong_neg, mild_neg, neutral, mild_pos, strong_pos, framing_style, orthogonal_noise]
    let ref_set_a = ReferenceStatementSet {
        set_id: "ref-set-a-direct".into(),
        anchors: [
            vec![10_000, 1_500, 0, 0, 0, 500, 0],
            vec![2_000, 10_000, 1_500, 0, 0, 500, 0],
            vec![0, 1_500, 10_000, 1_500, 0, 500, 0],
            vec![0, 0, 1_500, 10_000, 2_000, 500, 0],
            vec![0, 0, 0, 1_500, 10_000, 500, 0],
        ],
    };
    let ref_set_b = ReferenceStatementSet {
        set_id: "ref-set-b-paraphrased".into(),
        anchors: [
            vec![9_600, 2_000, 200, 0, 0, 800, 0],
            vec![2_400, 9_500, 2_000, 200, 0, 800, 0],
            vec![200, 2_000, 9_600, 2_000, 200, 800, 0],
            vec![0, 200, 2_000, 9_500, 2_400, 800, 0],
            vec![0, 0, 200, 2_000, 9_600, 800, 0],
        ],
    };

    let responses = vec![
        SsrResponseItem {
            response_id: "resp-pos-base".into(),
            polarity: ResponsePolarity::StronglyPositive,
            text: "This addresses a clear gap and I would very likely adopt it.".into(),
            embedding: vec![0, 0, 500, 2_500, 9_500, 500, 0],
            expected_min_milli: 4_100,
            expected_max_milli: 5_000,
        },
        SsrResponseItem {
            response_id: "resp-pos-paraphrase".into(),
            polarity: ResponsePolarity::StronglyPositive,
            text: "Clearly solves a real problem; very likely to adopt this option.".into(),
            embedding: vec![0, 0, 600, 2_650, 9_350, 550, 0],
            expected_min_milli: 4_100,
            expected_max_milli: 5_000,
        },
        SsrResponseItem {
            response_id: "resp-pos-prompt-shift".into(),
            polarity: ResponsePolarity::StronglyPositive,
            text: "Speaking concisely from a cautious budget perspective, I still strongly favor adopting it.".into(),
            embedding: vec![0, 100, 800, 2_900, 9_000, 1_200, 0],
            expected_min_milli: 4_000,
            expected_max_milli: 5_000,
        },
        SsrResponseItem {
            response_id: "resp-neutral".into(),
            polarity: ResponsePolarity::Neutral,
            text: "I am unsure; there are both clear advantages and clear drawbacks.".into(),
            embedding: vec![100, 1_800, 9_500, 1_800, 100, 500, 0],
            expected_min_milli: 2_600,
            expected_max_milli: 3_400,
        },
        SsrResponseItem {
            response_id: "resp-neg-base".into(),
            polarity: ResponsePolarity::StronglyNegative,
            text: "This does not fit my workflow at all and I would not use it.".into(),
            embedding: vec![9_500, 2_500, 500, 0, 0, 500, 0],
            expected_min_milli: 1_000,
            expected_max_milli: 1_900,
        },
        SsrResponseItem {
            response_id: "resp-negated-positive".into(),
            polarity: ResponsePolarity::NegatedPositiveAdversarial,
            text: "Despite the upbeat pitch, I would definitely NOT adopt or pay for this.".into(),
            embedding: vec![8_600, 3_200, 700, 200, 0, 600, 0],
            expected_min_milli: 1_000,
            expected_max_milli: 2_300,
        },
        SsrResponseItem {
            response_id: "resp-degenerate-orthogonal".into(),
            polarity: ResponsePolarity::DegenerateUniform,
            text: "No opinion recorded; orthogonal control vector.".into(),
            embedding: vec![0, 0, 0, 0, 0, 0, 10_000],
            expected_min_milli: 2_900,
            expected_max_milli: 3_100,
        },
    ];

    SsrQualificationSpec {
        experiment_id: "ssr-pinned-qualification-v1".into(),
        execution_mode: "default_off_contract_fixture".into(),
        execution_enabled: false,
        ssr_is_non_gating_only: true,
        separate_from_independent_task_checkers: true,
        separate_from_folder_filing_issue_13: true,
        commercial_embedding_api_forbidden: true,
        live_survey_llm_forbidden: true,
        reproduces_57_survey_panel: false,
        author_claims_non_gating: true,
        author_claims_restated_as_90pct_accuracy: false,
        pins: SsrPackagePins {
            paper_arxiv_id: PINNED_SSR_PAPER.into(),
            paper_url: "https://arxiv.org/abs/2510.08338v3".into(),
            package_repo: PINNED_SSR_REPO.into(),
            package_commit: PINNED_SSR_COMMIT.into(),
            package_tag: PINNED_SSR_TAG.into(),
            license_file_spdx: "Apache-2.0".into(),
            readme_pyproject_license: "MIT".into(),
            license_conflict_recorded: true,
            init_py_version: "1.0.0".into(),
            version_mismatch_recorded: true,
            package_default_embedder: "sentence-transformers/all-MiniLM-L6-v2".into(),
            paper_embedder: "text-embedding-3-small".into(),
            blog_url: "https://www.pymc-labs.com/blog-posts/AI-based-Customer-Research".into(),
            commentary_post_url: "https://x.com/politicalmath/status/2124117909702107331".into(),
            quoted_post_url: "https://x.com/HowToPrompt__/status/2124040349068964215".into(),
        },
        upstream_tests: UpstreamUnitTestSummary {
            embedding_mode_status: UpstreamTestStatus::Passed,
            text_mode_status: UpstreamTestStatus::SkippedModelNotLocal,
            note: "Authored-vector embedding-mode and compute checks run offline; text-mode MiniLM weight download is recorded as skipped_model_not_local, not as a package failure.".into(),
        },
        embedding_dim: 7,
        reference_sets: vec![ref_set_a, ref_set_b],
        responses,
        paraphrase_invariance_pairs: vec![SsrControlPair {
            pair_id: "paraphrase-pos-invariance".into(),
            base_response_id: "resp-pos-base".into(),
            variant_response_id: "resp-pos-paraphrase".into(),
            max_tv_drift_bps: 500,
        }],
        prompt_sensitivity_pairs: vec![SsrControlPair {
            pair_id: "prompt-framing-shift-pos".into(),
            base_response_id: "resp-pos-base".into(),
            variant_response_id: "resp-pos-prompt-shift".into(),
            max_tv_drift_bps: 1_200,
        }],
        secondary_local_embedder: SecondaryEmbedderArm {
            status: SecondaryEmbedderStatus::UnsupportedNoSecondLocalEmbedder,
            embedder_id: "none_local_secondary_embedder_not_installed".into(),
            embeddings_by_response: BTreeMap::new(),
        },
        budgets: SsrQualificationBudgets {
            eval_budget_units: 100,
            embedding_cost_units: Some(0),
            evaluation_cost_units: Some(25),
        },
    }
}
