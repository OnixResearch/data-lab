use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use data_lab::multigen_lineage::{
    audit_multigen_lineage, ingest_lineage_dataset_text, AuditVerdict, GenerationId,
    LineageAuditPolicy, LineageSplitKind, MultigenLineageSpec, ViolationCode,
    E_LINEAGE_ALPHA_SSA_DUPLICATE, E_LINEAGE_CROSS_GEN_OVERLAP, E_LINEAGE_CROSS_HELDOUT_OVERLAP,
    E_LINEAGE_FAMILY_IMBALANCE, E_LINEAGE_HELDOUT_LEAKAGE, E_LINEAGE_TEACHER_CONTAMINATION,
};
use data_lab::noble_ssa_nwsp::alpha_normalize_noble_ssa;

static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "data-lab-multigen-lineage-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn cli_multigen_fixture_is_byte_identical_roundtrips_and_leaks_no_host_paths() {
    let temp = Temp::new();
    let first = temp.0.join("run-1");
    let second = temp.0.join("run-2");
    for out in [&first, &second] {
        let res = Command::new(env!("CARGO_BIN_EXE_data-lab"))
            .args(["audit-multigen-lineage", "--out"])
            .arg(out)
            .output()
            .unwrap();
        assert!(
            res.status.success(),
            "audit-multigen-lineage failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
    }

    for name in [
        "inputs.json",
        "results.json",
        "lineage_manifest.json",
        "summary.md",
        "COMPLETE",
    ] {
        let b1 = fs::read(first.join(name)).unwrap();
        let b2 = fs::read(second.join(name)).unwrap();
        assert_eq!(b1, b2, "artifact {name} drifted across runs");
        let text = String::from_utf8_lossy(&b1);
        for forbidden in ["/home/", "/Users/", "/root/", "/nix/store/", "192.168."] {
            assert!(!text.contains(forbidden), "{name} leaked {forbidden}");
        }
    }
    assert_eq!(fs::metadata(first.join("COMPLETE")).unwrap().len(), 0);

    let manifest_txt = fs::read_to_string(first.join("lineage_manifest.json")).unwrap();
    assert!(manifest_txt.contains("\"verdict\":\"PASS\""));
    assert!(manifest_txt.contains("\"held_out_leak_count\":0"));
    assert!(manifest_txt.contains("\"cross_generation_overlap_count\":0"));
    assert!(manifest_txt.contains("\"teacher_contamination_count\":0"));
    assert!(manifest_txt.contains("\"family_imbalance_flag_count\":0"));
    assert!(manifest_txt.contains("\"manifest_sha256\":\""));

    // Round-trip emitted inputs.json through --input.
    let rt_dir = temp.0.join("roundtrip");
    let rt = Command::new(env!("CARGO_BIN_EXE_data-lab"))
        .args(["audit-multigen-lineage", "--input"])
        .arg(first.join("inputs.json"))
        .arg("--out")
        .arg(&rt_dir)
        .output()
        .unwrap();
    assert!(
        rt.status.success(),
        "roundtrip failed: {}",
        String::from_utf8_lossy(&rt.stderr)
    );
    for name in [
        "inputs.json",
        "results.json",
        "lineage_manifest.json",
        "summary.md",
        "COMPLETE",
    ] {
        assert_eq!(
            fs::read(first.join(name)).unwrap(),
            fs::read(rt_dir.join(name)).unwrap(),
            "roundtrip {name} differed"
        );
    }
}

#[test]
fn cli_tracks_within_gen_upweight_dups_and_enforces_strict_modes_and_fail_closed_gates() {
    let temp = Temp::new();
    let g1_path = temp.0.join("g1.jsonl");
    let g2_path = temp.0.join("g2.jsonl");
    let guard_path = temp.0.join("dev_guard.jsonl");
    let confirm_path = temp.0.join("eval_confirm.jsonl");
    let lockbox_path = temp.0.join("lockbox.json");

    // G1 has 4 records across 2 families (50% each = balanced!) where 2 records in fam_a
    // are alpha-equivalent renamed copies (simulating upweighting / duplicate mining).
    let g1_jsonl = concat!(
        r#"{"id":"g1-a-c0","family":"p3_alpha","scope":"g1/a0.nssa","teacher_calls":0,"messages":[{"role":"system","content":"Example fn sys(%a: i64) -> i64 {\n  %v = i64.add %a, 1\n  ret %v\n}"},{"role":"user","content":"fn g1_a(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.mul %a, 3\n  %out = i64.add %t0, %b\n  ret %out\n}"}]}"#,
        "\n",
        r#"{"id":"g1-a-c1","family":"p3_alpha","scope":"g1/a1.nssa","teacher_calls":0,"messages":[{"role":"system","content":"Example fn sys(%a: i64) -> i64 {\n  %v = i64.add %a, 1\n  ret %v\n}"},{"role":"user","content":"fn g1_a_copy(%x: i64, %y: i64) -> i64 {\n  %r0 = i64.mul %x, 3\n  %res = i64.add %r0, %y\n  ret %res\n}"}]}"#,
        "\n",
        r#"{"id":"g1-b-0","family":"p3_beta","scope":"g1/b0.nssa","teacher_calls":0,"initial_ssa":"fn g1_b0(%a: i64) -> i64 {\n  %v = i64.xor %a, 9\n  ret %v\n}"}"#,
        "\n",
        r#"{"id":"g1-b-1","family":"p3_beta","scope":"g1/b1.nssa","teacher_calls":0,"initial_ssa":"fn g1_b1(%a: i64) -> i64 {\n  %v = i64.xor %a, 11\n  ret %v\n}"}"#,
        "\n"
    );
    let g2_jsonl = concat!(
        r#"{"id":"g2-a-0","family":"p3_alpha","scope":"g2/a0.nssa","teacher_calls":0,"initial_ssa":"fn g2_a0(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.mul %a, 17\n  %out = i64.sub %t0, %b\n  ret %out\n}"}"#,
        "\n",
        r#"{"id":"g2-b-0","family":"p3_beta","scope":"g2/b0.nssa","teacher_calls":0,"initial_ssa":"fn g2_b0(%a: i64) -> i64 {\n  %v = i64.shl %a, 2\n  ret %v\n}"}"#,
        "\n"
    );
    let guard_jsonl = r#"{"id":"grd-0","family":"p3_alpha","scope":"guard/0.nssa","initial_ssa":"fn grd_0(%a: i64) -> i64 {\n  %v = i64.lshr %a, 3\n  ret %v\n}"}"#;
    let confirm_jsonl = r#"{"id":"evc-0","family":"p3_beta","scope":"confirm/0.nssa","initial_ssa":"fn evc_0(%a: i64) -> i64 {\n  %v = i64.ashr %a, 4\n  ret %v\n}"}"#;
    let lockbox_json = r#"{"tasks":[{"id":"lb-0","family":"envlab_disjoint","scope":"lockbox/0.nssa","initial_ssa":"fn lb_0(%a: i64) -> i64 {\n  %v = i64.not %a\n  ret %v\n}","expected":{}}]}"#;

    fs::write(&g1_path, g1_jsonl).unwrap();
    fs::write(&g2_path, g2_jsonl).unwrap();
    fs::write(&guard_path, guard_jsonl).unwrap();
    fs::write(&confirm_path, confirm_jsonl).unwrap();
    fs::write(&lockbox_path, lockbox_json).unwrap();

    // 1. Default policy: unique recovery share in G1 is p3_beta=2/3 (66.67% > 50%!)
    //    because g1-a-c0 and g1-a-c1 collapse to 1 unique alpha-SSA!
    //    So PASS_WITH_WARNINGS flags unique_recoveries imbalance AND records 1 within-gen dup!
    let warn_out = temp.0.join("warn-out");
    let warn_res = Command::new(env!("CARGO_BIN_EXE_data-lab"))
        .args(["audit-multigen-lineage", "--gen"])
        .arg(format!("G1={}", g1_path.display()))
        .arg("--gen")
        .arg(format!("G2={}", g2_path.display()))
        .arg("--dev-guard")
        .arg(&guard_path)
        .arg("--eval-confirm")
        .arg(&confirm_path)
        .arg("--lockbox")
        .arg(&lockbox_path)
        .args(["--corpus-id", "multigen-warn-test", "--out"])
        .arg(&warn_out)
        .output()
        .unwrap();
    assert!(
        warn_res.status.success(),
        "default policy should pass with warnings: {}",
        String::from_utf8_lossy(&warn_res.stderr)
    );
    assert!(warn_out.join("COMPLETE").exists());
    let warn_manifest = fs::read_to_string(warn_out.join("lineage_manifest.json")).unwrap();
    assert!(warn_manifest.contains("\"verdict\":\"PASS_WITH_WARNINGS\""));
    assert!(warn_manifest.contains("\"within_generation_alpha_ssa_duplicate_count\":1"));
    assert!(warn_manifest.contains("\"duplicate_record_id\":\"g1-a-c1\""));
    assert!(warn_manifest.contains("\"basis\":\"unique_recoveries\""));

    // 2. Strict within-gen dups + strict family balance FAILS CLOSED with exact error codes!
    let strict_out = temp.0.join("strict-out");
    let strict_res = Command::new(env!("CARGO_BIN_EXE_data-lab"))
        .args(["audit-multigen-lineage", "--gen"])
        .arg(format!("G1={}", g1_path.display()))
        .arg("--gen")
        .arg(format!("G2={}", g2_path.display()))
        .arg("--dev-guard")
        .arg(&guard_path)
        .arg("--eval-confirm")
        .arg(&confirm_path)
        .arg("--lockbox")
        .arg(&lockbox_path)
        .args([
            "--strict-family-balance",
            "--strict-within-gen-dups",
            "--out",
        ])
        .arg(&strict_out)
        .output()
        .unwrap();
    assert!(!strict_res.status.success());
    assert!(!strict_out.join("COMPLETE").exists());
    let strict_stderr = String::from_utf8_lossy(&strict_res.stderr);
    assert!(
        strict_stderr.contains(E_LINEAGE_FAMILY_IMBALANCE),
        "stderr={strict_stderr}"
    );
    assert!(
        strict_stderr.contains(E_LINEAGE_ALPHA_SSA_DUPLICATE),
        "stderr={strict_stderr}"
    );
}

#[test]
fn cli_fails_closed_on_sealed_lockbox_leak_cross_gen_overlap_and_teacher_contamination() {
    let temp = Temp::new();
    let g1_ssa = "fn g1_secret(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.mul %a, 23\n  %out = i64.xor %t0, %b\n  ret %out\n}\n";
    let g1_alpha = alpha_normalize_noble_ssa(g1_ssa).unwrap().alpha_sha256;

    let g1_path = temp.0.join("g1.jsonl");
    let g2_path = temp.0.join("g2.jsonl");
    let sealed_lb_path = temp.0.join("sealed_lockbox.json");

    fs::write(
        &g1_path,
        format!(
            r#"{{"id":"g1-0","family":"p3_a","teacher_calls":0,"initial_ssa":{:?}}}"#,
            g1_ssa
        ),
    )
    .unwrap();
    // G2 has BOTH a teacher_calls=2 violation AND a renamed SSA overlap with G1!
    fs::write(
        &g2_path,
        r#"{"id":"g2-poison","family":"p3_b","teacher_calls":2,"initial_ssa":"fn g2_renamed(%x: i64, %y: i64) -> i64 {\n  %k0 = i64.mul %x, 23\n  %res = i64.xor %k0, %y\n  ret %res\n}\n"}"#,
    )
    .unwrap();
    // Sealed hash-only lockbox also shares g1_alpha!
    fs::write(
        &sealed_lb_path,
        format!(
            r#"{{"ids":["lb-sealed-00"],"families":["envlab_sealed"],"alpha_ssa_hashes":[{:?}]}}"#,
            g1_alpha
        ),
    )
    .unwrap();

    let out = temp.0.join("triple-fail");
    let res = Command::new(env!("CARGO_BIN_EXE_data-lab"))
        .args(["audit-multigen-lineage", "--gen"])
        .arg(format!("G1={}", g1_path.display()))
        .arg("--gen")
        .arg(format!("G2={}", g2_path.display()))
        .arg("--lockbox")
        .arg(&sealed_lb_path)
        .args(["--out"])
        .arg(&out)
        .output()
        .unwrap();

    assert!(!res.status.success());
    assert!(!out.join("COMPLETE").exists());
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(
        stderr.contains(E_LINEAGE_HELDOUT_LEAKAGE),
        "stderr={stderr}"
    );
    assert!(
        stderr.contains(E_LINEAGE_TEACHER_CONTAMINATION),
        "stderr={stderr}"
    );
    assert!(
        stderr.contains(E_LINEAGE_CROSS_GEN_OVERLAP),
        "stderr={stderr}"
    );

    let manifest = fs::read_to_string(out.join("lineage_manifest.json")).unwrap();
    assert!(manifest.contains("\"verdict\":\"FAIL_CLOSED\""));
    assert!(manifest.contains(&g1_alpha));
    assert!(manifest.contains("\"lb-sealed-00\""));
    assert!(manifest.contains("\"g2-poison\""));
}

#[test]
fn cross_held_out_overlap_and_require_teacher_calls_fail_closed() {
    let g1_missing_tc = r#"{"id":"g1-notc","family":"p3_a","initial_ssa":"fn f(%a: i64) -> i64 {\n  %v = i64.add %a, 7\n  ret %v\n}"}"#;
    let guard = r#"{"id":"grd-1","family":"p3_a","initial_ssa":"fn g(%a: i64) -> i64 {\n  %v = i64.sub %a, 9\n  ret %v\n}"}"#;
    let confirm = r#"{"id":"evc-1","family":"p3_a","initial_ssa":"fn h(%x: i64) -> i64 {\n  %r = i64.sub %x, 9\n  ret %r\n}"}"#;

    let s1 = LineageSplitKind::MinedGeneration(GenerationId::new(1).unwrap());
    let (d1, mut recs) = ingest_lineage_dataset_text("g1.jsonl", s1, g1_missing_tc).unwrap();
    let (dg, rg) =
        ingest_lineage_dataset_text("guard.jsonl", LineageSplitKind::DevGuard, guard).unwrap();
    let (dc, rc) =
        ingest_lineage_dataset_text("confirm.jsonl", LineageSplitKind::EvalConfirm, confirm)
            .unwrap();
    recs.extend(rg);
    recs.extend(rc);

    let mut policy = LineageAuditPolicy::default_strict();
    policy.require_explicit_teacher_calls = true;

    let report = audit_multigen_lineage(&MultigenLineageSpec {
        corpus_id: "cross-heldout-and-missing-tc".into(),
        policy,
        sources: vec![d1, dg, dc],
        records: recs,
    })
    .unwrap();

    assert!(!report.passed);
    assert_eq!(report.verdict, AuditVerdict::FailClosed);
    assert!(!report.zero_cross_held_out_overlap);
    assert!(!report.zero_teacher_contamination);
    assert!(report
        .violation_codes
        .contains(&ViolationCode::CrossHeldOutOverlap));
    assert!(report
        .violation_codes
        .contains(&ViolationCode::TeacherContamination));
    assert_eq!(
        ViolationCode::CrossHeldOutOverlap.as_str(),
        E_LINEAGE_CROSS_HELDOUT_OVERLAP
    );
}

#[test]
fn cli_rejects_bad_multigen_flags_without_creating_output() {
    let temp = Temp::new();
    let out = temp.0.join("bad-out");
    let res = Command::new(env!("CARGO_BIN_EXE_data-lab"))
        .args([
            "audit-multigen-lineage",
            "--gen",
            "G0=invalid.jsonl",
            "--out",
        ])
        .arg(&out)
        .output()
        .unwrap();
    assert_eq!(res.status.code(), Some(2));
    assert!(!out.exists());
}

#[test]
fn cli_control_arm_frozen_g0_and_placebo_overlap_g2_cleanly_while_g1_g2_overlap_still_fails() {
    let temp = Temp::new();
    let g1_path = temp.0.join("g1.jsonl");
    let g2_path = temp.0.join("g2.jsonl");
    let g2_overlapped_path = temp.0.join("g2_overlap_g1.jsonl");
    let frozen_g0_path = temp.0.join("frozen_g0.jsonl");
    let placebo_path = temp.0.join("placebo_shuffled.jsonl");
    let guard_path = temp.0.join("dev_guard.jsonl");
    let confirm_path = temp.0.join("eval_confirm.jsonl");
    let lockbox_path = temp.0.join("lockbox.json");

    let g1_jsonl = concat!(
        r#"{"id":"g1-0","family":"fam_a","scope":"dev/g1_0.nssa","teacher_calls":0,"prompt":"Repair g1_0","initial_ssa":"fn g1_0(%a: i64) -> i64 {\n  %v = i64.add %a, 3\n  ret %v\n}"}"#,
        "\n",
        r#"{"id":"g1-1","family":"fam_b","scope":"dev/g1_1.nssa","teacher_calls":0,"prompt":"Repair g1_1","initial_ssa":"fn g1_1(%a: i64) -> i64 {\n  %v = i64.add %a, 4\n  ret %v\n}"}"#,
        "\n"
    );
    let g2_jsonl = concat!(
        r#"{"id":"g2-0","family":"fam_a","scope":"dev/g2_0.nssa","teacher_calls":0,"prompt":"Repair g2_0","initial_ssa":"fn g2_0(%a: i64) -> i64 {\n  %v = i64.xor %a, 7\n  ret %v\n}"}"#,
        "\n",
        r#"{"id":"g2-1","family":"fam_b","scope":"dev/g2_1.nssa","teacher_calls":0,"prompt":"Repair g2_1","initial_ssa":"fn g2_1(%a: i64) -> i64 {\n  %v = i64.xor %a, 8\n  ret %v\n}"}"#,
        "\n"
    );
    let g2_overlapped_jsonl = format!(
        "{g2_jsonl}{{\"id\":\"g2-dup-g1\",\"family\":\"fam_a\",\"scope\":\"dev/g2_dup.nssa\",\"teacher_calls\":0,\"initial_ssa\":\"fn g2_copy(%z: i64) -> i64 {{\\n  %w = i64.add %z, 3\\n  ret %w\\n}}\"}}\n"
    );
    // frozen_G0 and placebo_shuffled run matched-budget search on the exact same DEV prompt/SSA as G2.
    let frozen_g0_jsonl = r#"{"id":"g2-0","family":"fam_a","scope":"dev/g2_0.nssa","teacher_calls":0,"prompt":"Repair g2_0","initial_ssa":"fn fg0_0(%x: i64) -> i64 {\n  %r = i64.xor %x, 7\n  ret %r\n}"}"#;
    let placebo_jsonl = r#"{"id":"g2-1","family":"fam_b","scope":"dev/g2_1.nssa","teacher_calls":0,"prompt":"Repair g2_1","initial_ssa":"fn pl_1(%y: i64) -> i64 {\n  %t = i64.xor %y, 8\n  ret %t\n}"}"#;
    let guard_jsonl = r#"{"id":"grd-0","family":"fam_a","scope":"guard/0.nssa","initial_ssa":"fn grd_0(%a: i64) -> i64 {\n  %v = i64.lshr %a, 2\n  ret %v\n}"}"#;
    let confirm_jsonl = r#"{"id":"evc-0","family":"fam_b","scope":"eval/0.nssa","initial_ssa":"fn evc_0(%a: i64) -> i64 {\n  %v = i64.ashr %a, 5\n  ret %v\n}"}"#;
    let lockbox_json = r#"{"tasks":[{"id":"lb-0","family":"envlab_disjoint","scope":"lockbox/0.nssa","initial_ssa":"fn lb_0(%a: i64) -> i64 {\n  %v = i64.not %a\n  ret %v\n}","expected":{}}]}"#;

    fs::write(&g1_path, g1_jsonl).unwrap();
    fs::write(&g2_path, g2_jsonl).unwrap();
    fs::write(&g2_overlapped_path, g2_overlapped_jsonl).unwrap();
    fs::write(&frozen_g0_path, frozen_g0_jsonl).unwrap();
    fs::write(&placebo_path, placebo_jsonl).unwrap();
    fs::write(&guard_path, guard_jsonl).unwrap();
    fs::write(&confirm_path, confirm_jsonl).unwrap();
    fs::write(&lockbox_path, lockbox_json).unwrap();

    // 1. Clean pass with --gen G1=... --gen G2=... --gen frozen_G0=... --control placebo_shuffled=...
    let clean_out = temp.0.join("clean-control");
    let clean_res = Command::new(env!("CARGO_BIN_EXE_data-lab"))
        .args(["audit-multigen-lineage", "--gen"])
        .arg(format!("G1={}", g1_path.display()))
        .arg("--gen")
        .arg(format!("G2={}", g2_path.display()))
        .arg("--gen")
        .arg(format!("frozen_G0={}", frozen_g0_path.display()))
        .arg("--control")
        .arg(format!("placebo_shuffled={}", placebo_path.display()))
        .arg("--dev-guard")
        .arg(&guard_path)
        .arg("--eval-confirm")
        .arg(&confirm_path)
        .arg("--lockbox")
        .arg(&lockbox_path)
        .args([
            "--require-teacher-calls",
            "--corpus-id",
            "nemotron-routed-skill-rsi-v2-stage-b",
            "--out",
        ])
        .arg(&clean_out)
        .output()
        .unwrap();
    assert!(
        clean_res.status.success(),
        "expected clean control-arm audit to pass: {}",
        String::from_utf8_lossy(&clean_res.stderr)
    );
    assert!(clean_out.join("COMPLETE").exists());

    let results_txt = fs::read_to_string(clean_out.join("results.json")).unwrap();
    let manifest_txt = fs::read_to_string(clean_out.join("lineage_manifest.json")).unwrap();
    let summary_txt = fs::read_to_string(clean_out.join("summary.md")).unwrap();

    assert!(results_txt.contains("\"verdict\":\"PASS\""));
    assert!(results_txt.contains("\"control_arm_count\":2"));
    assert!(results_txt.contains("\"control_arm\":\"frozen_G0\""));
    assert!(results_txt.contains("\"control_kind\":\"frozen\""));
    assert!(results_txt.contains("\"control_arm\":\"placebo_shuffled\""));
    assert!(results_txt.contains("\"control_kind\":\"placebo\""));
    assert!(results_txt.contains("\"zero_cross_generation_overlap\":true"));
    assert!(results_txt.contains("\"cross_generation_overlap_count\":0"));
    assert!(manifest_txt.contains("\"control_arm_count\":2"));
    assert!(summary_txt.contains("## Control Arms"));
    assert!(summary_txt.contains("| frozen_G0 | frozen |"));
    assert!(summary_txt.contains("| placebo_shuffled | placebo |"));

    // Roundtrip emitted inputs.json with control arms cleanly!
    let rt_out = temp.0.join("clean-control-rt");
    let rt_res = Command::new(env!("CARGO_BIN_EXE_data-lab"))
        .args(["audit-multigen-lineage", "--input"])
        .arg(clean_out.join("inputs.json"))
        .arg("--out")
        .arg(&rt_out)
        .output()
        .unwrap();
    assert!(
        rt_res.status.success(),
        "control-arm roundtrip failed: {}",
        String::from_utf8_lossy(&rt_res.stderr)
    );
    for name in [
        "inputs.json",
        "results.json",
        "lineage_manifest.json",
        "summary.md",
        "COMPLETE",
    ] {
        assert_eq!(
            fs::read(clean_out.join(name)).unwrap(),
            fs::read(rt_out.join(name)).unwrap(),
            "control-arm roundtrip {name} differed"
        );
    }

    // 2. G1 vs G2 overlap STILL fails closed with E_LINEAGE_CROSS_GEN_OVERLAP even with frozen_G0!
    let fail_out = temp.0.join("g1-g2-overlap-fail");
    let fail_res = Command::new(env!("CARGO_BIN_EXE_data-lab"))
        .args(["audit-multigen-lineage", "--gen"])
        .arg(format!("G1={}", g1_path.display()))
        .arg("--gen")
        .arg(format!("G2={}", g2_overlapped_path.display()))
        .arg("--gen")
        .arg(format!("frozen_G0={}", frozen_g0_path.display()))
        .arg("--dev-guard")
        .arg(&guard_path)
        .arg("--eval-confirm")
        .arg(&confirm_path)
        .arg("--lockbox")
        .arg(&lockbox_path)
        .args(["--require-teacher-calls", "--out"])
        .arg(&fail_out)
        .output()
        .unwrap();
    assert!(!fail_res.status.success());
    assert!(!fail_out.join("COMPLETE").exists());
    let fail_stderr = String::from_utf8_lossy(&fail_res.stderr);
    assert!(
        fail_stderr.contains(E_LINEAGE_CROSS_GEN_OVERLAP),
        "stderr={fail_stderr}"
    );

    // 3. Explicit --allow-cross-gen-overlap permits the G1/G2 overlap with PASS_WITH_WARNINGS.
    let allow_out = temp.0.join("g1-g2-overlap-allow");
    let allow_res = Command::new(env!("CARGO_BIN_EXE_data-lab"))
        .args(["audit-multigen-lineage", "--gen"])
        .arg(format!("G1={}", g1_path.display()))
        .arg("--gen")
        .arg(format!("G2={}", g2_overlapped_path.display()))
        .arg("--gen")
        .arg(format!("frozen_G0={}", frozen_g0_path.display()))
        .arg("--dev-guard")
        .arg(&guard_path)
        .arg("--eval-confirm")
        .arg(&confirm_path)
        .arg("--lockbox")
        .arg(&lockbox_path)
        .args([
            "--require-teacher-calls",
            "--allow-cross-gen-overlap",
            "--out",
        ])
        .arg(&allow_out)
        .output()
        .unwrap();
    assert!(
        allow_res.status.success(),
        "expected --allow-cross-gen-overlap to pass with warnings: {}",
        String::from_utf8_lossy(&allow_res.stderr)
    );
    let allow_manifest = fs::read_to_string(allow_out.join("lineage_manifest.json")).unwrap();
    assert!(allow_manifest.contains("\"verdict\":\"PASS_WITH_WARNINGS\""));
}

#[test]
fn cli_control_arm_fails_closed_on_heldout_leak_teacher_contam_and_strict_within_arm_dup() {
    let temp = Temp::new();
    let g1_path = temp.0.join("g1.jsonl");
    let frozen_g0_path = temp.0.join("frozen_g0_bad.jsonl");
    let confirm_path = temp.0.join("eval_confirm.jsonl");

    fs::write(
        &g1_path,
        r#"{"id":"g1-0","family":"fam_a","scope":"dev/g1_0.nssa","teacher_calls":0,"initial_ssa":"fn g1_0(%a: i64) -> i64 {\n  %v = i64.add %a, 1\n  ret %v\n}"}"#,
    )
    .unwrap();
    fs::write(
        &frozen_g0_path,
        concat!(
            r#"{"id":"fg0-0","family":"fam_a","scope":"ctrl/0.nssa","teacher_calls":1,"initial_ssa":"fn fg0_leak(%a: i64) -> i64 {\n  %v = i64.mul %a, 31\n  ret %v\n}"}"#,
            "\n",
            r#"{"id":"fg0-1","family":"fam_b","scope":"ctrl/1.nssa","initial_ssa":"fn fg0_dup(%x: i64) -> i64 {\n  %r = i64.mul %x, 31\n  ret %r\n}"}"#,
            "\n"
        ),
    )
    .unwrap();
    fs::write(
        &confirm_path,
        r#"{"id":"evc-0","family":"fam_a","scope":"eval/0.nssa","initial_ssa":"fn evc_leak(%z: i64) -> i64 {\n  %w = i64.mul %z, 31\n  ret %w\n}"}"#,
    )
    .unwrap();

    let out = temp.0.join("control-triple-fail");
    let res = Command::new(env!("CARGO_BIN_EXE_data-lab"))
        .args(["audit-multigen-lineage", "--gen"])
        .arg(format!("G1={}", g1_path.display()))
        .arg("--gen")
        .arg(format!("frozen_G0={}", frozen_g0_path.display()))
        .arg("--eval-confirm")
        .arg(&confirm_path)
        .args([
            "--require-teacher-calls",
            "--strict-within-gen-dups",
            "--out",
        ])
        .arg(&out)
        .output()
        .unwrap();

    assert!(!res.status.success());
    assert!(!out.join("COMPLETE").exists());
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(
        stderr.contains(E_LINEAGE_HELDOUT_LEAKAGE),
        "stderr={stderr}"
    );
    assert!(
        stderr.contains(E_LINEAGE_TEACHER_CONTAMINATION),
        "stderr={stderr}"
    );
    assert!(
        stderr.contains(E_LINEAGE_ALPHA_SSA_DUPLICATE),
        "stderr={stderr}"
    );

    let manifest = fs::read_to_string(out.join("lineage_manifest.json")).unwrap();
    assert!(manifest.contains("\"verdict\":\"FAIL_CLOSED\""));
    assert!(manifest.contains("\"within_control_arm_alpha_ssa_duplicate_count\":1"));
    assert!(manifest.contains("\"frozen_G0\""));
}
