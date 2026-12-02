use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use data_lab::noble_ssa_nwsp::{
    alpha_normalize_noble_ssa, audit_noble_ssa_nwsp, ingest_dataset_text,
    noble_ssa_nwsp_curation_manifest_json, DatasetSplit, NobleSsaNwspSpec, E_WIRE_BAD_OP,
    E_WIRE_OVERSIZED, E_WIRE_SCHEMA_VIOLATION,
};

static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "data-lab-noble-nwsp-test-{}-{}",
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
fn cli_fixture_is_byte_identical_roundtrips_and_leaks_no_host_paths() {
    let temp = Temp::new();
    let first = temp.0.join("run-1");
    let second = temp.0.join("run-2");
    for out in [&first, &second] {
        let res = Command::new(env!("CARGO_BIN_EXE_data-lab"))
            .args(["curate-noble-ssa-nwsp", "--out"])
            .arg(out)
            .output()
            .unwrap();
        assert!(
            res.status.success(),
            "curate-noble-ssa-nwsp failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
    }
    for name in [
        "inputs.json",
        "results.json",
        "curation_manifest.json",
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

    let manifest_txt = fs::read_to_string(first.join("curation_manifest.json")).unwrap();
    assert!(manifest_txt.contains("\"verdict\":\"PASS\""));
    assert!(manifest_txt.contains("\"cross_split_overlap_count\":0"));
    assert!(manifest_txt.contains("\"nwsp_hygiene_violation_count\":0"));
    assert!(manifest_txt.contains("\"manifest_sha256\":\""));

    // Round-trip emitted inputs.json through --input.
    let rt_dir = temp.0.join("roundtrip");
    let rt = Command::new(env!("CARGO_BIN_EXE_data-lab"))
        .args(["curate-noble-ssa-nwsp", "--input"])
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
        "curation_manifest.json",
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
fn cli_ingests_disjoint_jsonl_and_lockbox_and_fails_closed_on_renamed_ssa_leak() {
    let temp = Temp::new();
    let dev_path = temp.0.join("dev.jsonl");
    let eval_path = temp.0.join("eval.jsonl");
    let anchor_path = temp.0.join("anchors.jsonl");
    let lockbox_clean_path = temp.0.join("lockbox_clean.json");
    let lockbox_leaked_path = temp.0.join("lockbox_leaked.json");

    let dev_jsonl = concat!(
        r#"{"id":"dev-001","split":"DEV_BOOTSTRAP","category":"multi_hop_ssa_repair","family":"dev_fam_affine","scope":"dev/affine_00.nssa","wire_mode":"json_256","content_fingerprint":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","messages":[{"role":"user","content":"Repair:\nfn dev_affine(%a: i64, %b: i64, %c: i64) -> i64 {\n  %t0 = i64.mul %a, 5\n  %t1 = i64.add %t0, %b\n  %out = i64.sub %t1, %c\n  ret %out\n}"},{"role":"assistant","content":"{\"v\":1,\"op\":\"CLAIM\",\"role\":\"scout\",\"task\":\"dev-001\",\"scope\":\"dev/affine_00.nssa\",\"nonce\":\"n1\"}"}]}"#,
        "\n",
        r#"{"id":"dev-002","split":"DEV_BOOTSTRAP","category":"multi_hop_ssa_repair","family":"dev_fam_affine","scope":"dev/affine_01.nssa","wire_mode":"json_256","content_fingerprint":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","messages":[{"role":"user","content":"Repair copy:\nfn dev_affine_dup(%x: i64, %y: i64, %z: i64) -> i64 {\n  %r0 = i64.mul %x, 5\n  %r1 = i64.add %r0, %y\n  %res = i64.sub %r1, %z\n  ret %res\n}"},{"role":"assistant","content":"{\"v\":1,\"op\":\"VERDICT\",\"role\":\"coordinator\",\"task\":\"dev-002\",\"decision\":\"PROMOTE\",\"reason\":\"SSA_128VEC_PASS\"}"}]}"#,
        "\n"
    );
    let eval_jsonl = r#"{"id":"eval-001","split":"EVAL_SWARM","category":"eval_ssa_repair_json256","family":"eval_fam_shift","scope":"eval/shift_00.nssa","wire_mode":"json_256","content_fingerprint":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc","prompt":"Repair shift mask","initial_ssa":"fn eval_shift(%a: i64, %b: i64) -> i64 {\n  %s = i64.ashr %a, 3\n  %out = i64.xor %s, %b\n  ret %out\n}\n"}"#;
    let anchor_jsonl = r#"{"id":"oof-001","split":"ANCHOR_OOF_36","category":"oof_math","family":"oof_neutral_math","scope":"oof/001.txt","prompt":"Compute 17 * 23.","content_fingerprint":"dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"}"#;
    let lockbox_clean = r#"{"tasks":[{"id":"lb-001","family":"lockbox_fam_select","scope":"lockbox/sel_00.nssa","content_fingerprint":"eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee","initial_ssa":"fn lb_sel(%a: i64, %b: i64) -> i64 {\n  %cmp = i64.ult %a, %b\n  %out = i64.select %cmp, %a, %b\n  ret %out\n}\n"}]}"#;

    // Synthesize a sneaky renamed copy of dev-001 inside lockbox (different id, family, scope,
    // fingerprint, function name, AND every SSA register renamed!).
    let lockbox_leaked = r#"{"tasks":[{"id":"lb-sneaky-999","family":"lockbox_fam_disguised","scope":"lockbox/disguised.nssa","content_fingerprint":"ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff","initial_ssa":"fn disguised_fn(%p: i64, %q: i64, %r: i64) -> i64 {\n  %k0 = i64.mul %p, 5\n  %k1 = i64.add %k0, %q\n  %ans = i64.sub %k1, %r\n  ret %ans\n}\n"}]}"#;

    fs::write(&dev_path, dev_jsonl).unwrap();
    fs::write(&eval_path, eval_jsonl).unwrap();
    fs::write(&anchor_path, anchor_jsonl).unwrap();
    fs::write(&lockbox_clean_path, lockbox_clean).unwrap();
    fs::write(&lockbox_leaked_path, lockbox_leaked).unwrap();

    // 1. Clean disjoint corpus PASSES, tracks within-split SSA duplicate (dev-001 <-> dev-002),
    //    and writes COMPLETE.
    let clean_out = temp.0.join("clean-out");
    let clean_res = Command::new(env!("CARGO_BIN_EXE_data-lab"))
        .args(["curate-noble-ssa-nwsp", "--dev"])
        .arg(&dev_path)
        .arg("--eval")
        .arg(&eval_path)
        .arg("--anchor")
        .arg(&anchor_path)
        .arg("--lockbox")
        .arg(&lockbox_clean_path)
        .args(["--corpus-id", "nemotron-clean-test", "--out"])
        .arg(&clean_out)
        .output()
        .unwrap();
    assert!(
        clean_res.status.success(),
        "clean corpus failed: {}",
        String::from_utf8_lossy(&clean_res.stderr)
    );
    assert!(clean_out.join("COMPLETE").exists());
    let clean_manifest = fs::read_to_string(clean_out.join("curation_manifest.json")).unwrap();
    assert!(clean_manifest.contains("\"verdict\":\"PASS\""));
    assert!(clean_manifest.contains("\"within_split_alpha_ssa_duplicates\":1"));
    assert!(clean_manifest.contains("\"duplicate_record_id\":\"dev-002\""));

    // 2. Sneaky alpha-renamed lockbox leak FAILS CLOSED with exact IDs & fingerprint, NO COMPLETE.
    let leak_out = temp.0.join("leak-out");
    let leak_res = Command::new(env!("CARGO_BIN_EXE_data-lab"))
        .args(["curate-noble-ssa-nwsp", "--dev"])
        .arg(&dev_path)
        .arg("--eval")
        .arg(&eval_path)
        .arg("--lockbox")
        .arg(&lockbox_leaked_path)
        .args(["--corpus-id", "nemotron-leak-test", "--out"])
        .arg(&leak_out)
        .output()
        .unwrap();
    assert!(
        !leak_res.status.success(),
        "renamed SSA lockbox leak should have failed closed!"
    );
    assert!(
        !leak_out.join("COMPLETE").exists(),
        "FAIL_CLOSED run must NOT emit COMPLETE marker"
    );
    let stderr = String::from_utf8_lossy(&leak_res.stderr);
    assert!(stderr.contains("FAIL_CLOSED"), "stderr={stderr}");
    assert!(stderr.contains("alpha_ssa_sha256"), "stderr={stderr}");
    assert!(stderr.contains("dev-001"), "stderr={stderr}");
    assert!(stderr.contains("lb-sneaky-999"), "stderr={stderr}");

    let leak_manifest = fs::read_to_string(leak_out.join("curation_manifest.json")).unwrap();
    assert!(leak_manifest.contains("\"verdict\":\"FAIL_CLOSED\""));
    assert!(leak_manifest.contains("\"passed\":false"));
    assert!(leak_manifest.contains("\"zero_cross_split_overlap\":false"));
    assert!(leak_manifest.contains("\"lb-sneaky-999\""));
}

#[test]
fn sealed_hash_only_lockbox_manifest_catches_dev_alpha_hash_leak() {
    let dev_fn = "fn dev_only(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.mul %a, 11\n  %out = i64.xor %t0, %b\n  ret %out\n}\n";
    let fp = alpha_normalize_noble_ssa(dev_fn).unwrap();

    let dev_jsonl = r#"{"id":"dev-h1","family":"fam_dev","scope":"dev/h1.nssa","initial_ssa":"fn dev_only(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.mul %a, 11\n  %out = i64.xor %t0, %b\n  ret %out\n}\n"}"#;
    let sealed_lockbox = format!(
        r#"{{"ids":["lb-sealed-01"],"families":["fam_lb_sealed"],"alpha_ssa_hashes":[{:?}]}}"#,
        fp.alpha_sha256
    );

    let (d_dig, mut recs) = ingest_dataset_text("dev.jsonl", DatasetSplit::Dev, dev_jsonl).unwrap();
    let (l_dig, l_recs) = ingest_dataset_text(
        "sealed_lockbox.json",
        DatasetSplit::Lockbox,
        &sealed_lockbox,
    )
    .unwrap();
    recs.extend(l_recs);

    let report = audit_noble_ssa_nwsp(&NobleSsaNwspSpec {
        corpus_id: "sealed-lockbox-leak".into(),
        sources: vec![d_dig, l_dig],
        records: recs,
    })
    .unwrap();

    assert!(!report.passed);
    assert_eq!(report.verdict, "FAIL_CLOSED");
    assert_eq!(
        report.overlap_channel_counts.get("alpha_ssa_sha256"),
        Some(&1)
    );
    let manifest_json = noble_ssa_nwsp_curation_manifest_json(&report);
    assert!(manifest_json.contains(&fp.alpha_sha256));
    assert!(manifest_json.contains("\"lb-sealed-01\""));
}

#[test]
fn nwsp1_hygiene_violations_fail_closed_with_exact_error_codes() {
    let poisoned_dev = concat!(
        r#"{"id":"dev-bad-u1","split":"DEV_BOOTSTRAP","category":"u1_strict_64b_ssa_repair","family":"fam_u1","scope":"dev/u1.nssa","wire_mode":"u1_64","messages":[{"role":"user","content":"Emit U1"},{"role":"assistant","content":"op=DIAG r=vf t=dev-bad-u1 e=E_SSA_PUBLIC_FAIL i=0 c=long_cause_slug s=way_too_long_for_64_byte_u1_cap"}]}"#,
        "\n",
        r#"{"id":"dev-bad-op","split":"DEV_BOOTSTRAP","category":"multi_hop_ssa_repair","family":"fam_op","scope":"dev/op.nssa","wire_mode":"json_256","messages":[{"role":"user","content":"Emit CLAIM"},{"role":"assistant","content":"{\"v\":1,\"op\":\"EXEC_SHELL\",\"role\":\"scout\",\"task\":\"t1\",\"scope\":\"a\",\"nonce\":\"1\"}"}]}"#,
        "\n",
        r#"{"id":"dev-bad-secret","split":"DEV_BOOTSTRAP","category":"multi_hop_ssa_repair","family":"fam_sec","scope":"dev/sec.nssa","wire_mode":"json_256","messages":[{"role":"user","content":"Emit DIAG"},{"role":"assistant","content":"{\"v\":1,\"op\":\"DIAG\",\"role\":\"verifier\",\"task\":\"t2\",\"err\":\"E_SSA_PARSE\",\"test_idx\":0,\"cause\":\"leak\",\"summary\":\"key=sk-1234567890abcdef\"}"}]}"#,
        "\n"
    );

    let (d_dig, recs) =
        ingest_dataset_text("poisoned_dev.jsonl", DatasetSplit::Dev, poisoned_dev).unwrap();
    let report = audit_noble_ssa_nwsp(&NobleSsaNwspSpec {
        corpus_id: "nwsp-hygiene-test".into(),
        sources: vec![d_dig],
        records: recs,
    })
    .unwrap();

    assert!(!report.passed);
    assert!(report.zero_cross_split_overlap);
    assert!(!report.nwsp_hygiene_passed);
    assert_eq!(report.nwsp_violations.len(), 3);
    let codes: Vec<&str> = report
        .nwsp_violations
        .iter()
        .map(|v| v.error_code.as_str())
        .collect();
    assert!(codes.contains(&E_WIRE_OVERSIZED));
    assert!(codes.contains(&E_WIRE_BAD_OP));
    assert!(codes.contains(&E_WIRE_SCHEMA_VIOLATION));
}

#[test]
fn cli_rejects_conflicting_flags_without_creating_output() {
    let temp = Temp::new();
    let out = temp.0.join("bad-out");
    let res = Command::new(env!("CARGO_BIN_EXE_data-lab"))
        .args([
            "curate-noble-ssa-nwsp",
            "--input",
            "a.json",
            "--dev",
            "b.jsonl",
            "--out",
        ])
        .arg(&out)
        .output()
        .unwrap();
    assert_eq!(res.status.code(), Some(2));
    assert!(!out.exists());
}
