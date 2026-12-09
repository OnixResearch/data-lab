use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use data_lab::multigen_lineage::{ControlArmId, ControlArmKind};
use data_lab::theta_delta_lineage::{
    audit_theta_delta_lineage, default_theta_delta_lineage_spec, parse_theta_delta_spec_json,
    theta_delta_input_json, ThetaDeltaArmKind, ThetaDeltaAuditPolicy, ThetaDeltaVerdict,
    ThetaDeltaViolationCode,
};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "data-lab-theta-delta-{name}-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp test root");
    dir
}

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_data-lab")
}

#[test]
fn cli_audit_theta_delta_lineage_default_fixture_passes_and_emits_complete() {
    let root = temp_dir("default-pass");
    let out = root.join("run-out");
    let output = Command::new(bin_path())
        .args(["audit-theta-delta-lineage", "--out"])
        .arg(&out)
        .output()
        .expect("run data-lab audit-theta-delta-lineage");
    assert!(
        output.status.success(),
        "audit-theta-delta-lineage failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(out.join("inputs.json").is_file());
    assert!(out.join("results.json").is_file());
    assert!(out.join("theta_delta_lineage_manifest.json").is_file());
    assert!(out.join("summary.md").is_file());
    assert!(out.join("COMPLETE").is_file());

    // Roundtrip emitted inputs.json through the CLI and verify identical manifest_sha256.
    let out2 = root.join("run-out-2");
    let output2 = Command::new(bin_path())
        .args(["audit-theta-delta-lineage", "--input"])
        .arg(out.join("inputs.json"))
        .arg("--out")
        .arg(&out2)
        .output()
        .expect("run roundtrip audit-theta-delta-lineage");
    assert!(output2.status.success());
    let m1 = fs::read_to_string(out.join("theta_delta_lineage_manifest.json")).unwrap();
    let m2 = fs::read_to_string(out2.join("theta_delta_lineage_manifest.json")).unwrap();
    assert_eq!(m1, m2);
}

#[test]
fn cli_audit_theta_delta_lineage_fails_closed_without_complete_on_placebo_or_solo_loss() {
    let root = temp_dir("fail-closed");
    let mut bad = default_theta_delta_lineage_spec();
    bad.custody.val_overlap_count = 1;
    if let Some(arm) = bad
        .arms
        .iter_mut()
        .find(|a| a.arm_kind == ThetaDeltaArmKind::ThetaDeltaRefinedProjected)
    {
        arm.retention.paired_solo_episode_loss = 1;
        arm.retention.solo_episodes_preserved = 8;
    }
    let bad_path = root.join("bad_spec.json");
    fs::write(&bad_path, theta_delta_input_json(&bad)).expect("write bad spec");

    let out = root.join("fail-out");
    let output = Command::new(bin_path())
        .args(["audit-theta-delta-lineage", "--input"])
        .arg(&bad_path)
        .arg("--out")
        .arg(&out)
        .output()
        .expect("run failing audit-theta-delta-lineage");
    assert!(
        !output.status.success(),
        "expected fail-closed exit status on heldout overlap + solo loss"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("E_THETA_DELTA_HELDOUT_OVERLAP"), "{stderr}");
    assert!(stderr.contains("E_THETA_DELTA_SOLO_LOSS"), "{stderr}");
    assert!(out.join("theta_delta_lineage_manifest.json").is_file());
    assert!(
        !out.join("COMPLETE").exists(),
        "COMPLETE marker must NOT be written on FAIL_CLOSED"
    );
}

#[test]
fn cli_audit_multigen_lineage_accepts_theta_delta_and_placebo_latent_control_arms() {
    let root = temp_dir("multigen-theta-controls");
    let g1 = root.join("g1.jsonl");
    let g2 = root.join("g2.jsonl");
    let refined = root.join("theta_delta_refined.jsonl");
    let midpoint = root.join("theta_delta_latent_midpoint.jsonl");
    let placebo = root.join("placebo_shuffled_latent.jsonl");
    let eval_confirm = root.join("eval_confirm.jsonl");

    fs::write(
        &g1,
        concat!(
            r#"{"id":"g1-0","family":"fam_a","scope":"dev/g1_0.nssa","teacher_calls":0,"prompt":"Repair g1_0","initial_ssa":"fn g1_0(%a: i64) -> i64 {\n  %v = i64.add %a, 1\n  ret %v\n}"}"#,
            "\n",
            r#"{"id":"g1-1","family":"fam_b","scope":"dev/g1_1.nssa","teacher_calls":0,"prompt":"Repair g1_1","initial_ssa":"fn g1_1(%a: i64) -> i64 {\n  %v = i64.add %a, 2\n  ret %v\n}"}"#,
            "\n"
        ),
    )
    .unwrap();
    fs::write(
        &g2,
        concat!(
            r#"{"id":"g2-0","family":"fam_a","scope":"dev/g2_0.nssa","teacher_calls":0,"prompt":"Repair g2_0","initial_ssa":"fn g2_0(%a: i64) -> i64 {\n  %v = i64.xor %a, 3\n  ret %v\n}"}"#,
            "\n",
            r#"{"id":"g2-1","family":"fam_b","scope":"dev/g2_1.nssa","teacher_calls":0,"prompt":"Repair g2_1","initial_ssa":"fn g2_1(%a: i64) -> i64 {\n  %v = i64.xor %a, 4\n  ret %v\n}"}"#,
            "\n"
        ),
    )
    .unwrap();
    // Theta delta & placebo arms evaluated on the same DEV tasks as G2 (allowed without cross-gen overlap!)
    let shared_dev = r#"{"id":"g2-0","family":"fam_a","scope":"dev/g2_0.nssa","teacher_calls":0,"prompt":"Repair g2_0","initial_ssa":"fn ctrl_0(%x: i64) -> i64 {\n  %r = i64.xor %x, 3\n  ret %r\n}"}"#;
    fs::write(&refined, shared_dev).unwrap();
    fs::write(&midpoint, shared_dev).unwrap();
    fs::write(&placebo, shared_dev).unwrap();
    fs::write(
        &eval_confirm,
        r#"{"id":"evc-0","family":"fam_c","scope":"eval/0.nssa","initial_ssa":"fn evc_0(%a: i64) -> i64 {\n  %v = i64.mul %a, 17\n  ret %v\n}"}"#,
    )
    .unwrap();

    assert_eq!(
        ControlArmId::parse("theta_delta_refined").unwrap().kind(),
        ControlArmKind::ThetaDelta
    );
    assert_eq!(
        ControlArmId::parse("theta_delta_latent_midpoint")
            .unwrap()
            .kind(),
        ControlArmKind::ThetaDelta
    );
    assert_eq!(
        ControlArmId::parse("placebo_shuffled_latent")
            .unwrap()
            .kind(),
        ControlArmKind::Placebo
    );

    let out = root.join("multigen-out");
    let output = Command::new(bin_path())
        .args([
            "audit-multigen-lineage",
            "--corpus-id",
            "theta-delta-multigen-v1",
            "--require-teacher-calls",
            "--gen",
            &format!("G1={}", g1.display()),
            "--gen",
            &format!("G2={}", g2.display()),
            "--control",
            &format!("theta_delta_refined={}", refined.display()),
            "--control",
            &format!("theta_delta_latent_midpoint={}", midpoint.display()),
            "--control",
            &format!("placebo_shuffled_latent={}", placebo.display()),
            "--eval-confirm",
            &eval_confirm.display().to_string(),
            "--out",
        ])
        .arg(&out)
        .output()
        .expect("run audit-multigen-lineage with theta delta controls");
    assert!(
        output.status.success(),
        "audit-multigen-lineage with theta delta controls failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(out.join("COMPLETE").is_file());
    let manifest = fs::read_to_string(out.join("lineage_manifest.json")).unwrap();
    assert!(manifest.contains("\"control_arm\":\"theta_delta_refined\""));
    assert!(manifest.contains("\"control_kind\":\"theta_delta\""));
    assert!(manifest.contains("\"control_arm\":\"theta_delta_latent_midpoint\""));
    assert!(manifest.contains("\"control_arm\":\"placebo_shuffled_latent\""));
}

#[test]
fn strict_unprojected_solo_loss_flag_catches_unprojected_regression() {
    let mut spec = default_theta_delta_lineage_spec();
    if let Some(arm) = spec
        .arms
        .iter_mut()
        .find(|a| a.arm_kind == ThetaDeltaArmKind::ThetaDeltaRefined)
    {
        arm.retention.paired_solo_episode_loss = 1;
        arm.retention.solo_episodes_preserved = 8;
    }
    let parsed = parse_theta_delta_spec_json(&theta_delta_input_json(&spec)).unwrap();
    // Default policy checks retention-projected arm (0 loss -> PASS).
    let pass_rep =
        audit_theta_delta_lineage(&parsed, ThetaDeltaAuditPolicy::default_strict()).unwrap();
    assert_eq!(pass_rep.verdict, ThetaDeltaVerdict::Pass);

    // Enabling require_zero_solo_loss_on_unprojected catches the raw unprojected solo regression!
    let mut strict = ThetaDeltaAuditPolicy::default_strict();
    strict.require_zero_solo_loss_on_unprojected = true;
    let fail_rep = audit_theta_delta_lineage(&parsed, strict).unwrap();
    assert_eq!(fail_rep.verdict, ThetaDeltaVerdict::FailClosed);
    assert!(fail_rep
        .violation_codes
        .contains(&ThetaDeltaViolationCode::PairedSoloEpisodeLoss));
}
