use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "data-lab-test-{}-{}",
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
fn artifact_bytes_repeat_and_existing_runs_are_preserved() {
    let temp = Temp::new();
    let first = temp.0.join("first");
    let second = temp.0.join("second");
    for path in [&first, &second] {
        let result = Command::new(env!("CARGO_BIN_EXE_data-lab"))
            .args(["benchmark", "--out"])
            .arg(path)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
    for name in ["inputs.json", "results.json", "summary.md", "COMPLETE"] {
        assert_eq!(
            fs::read(first.join(name)).unwrap(),
            fs::read(second.join(name)).unwrap()
        );
    }
    let before = fs::read(first.join("results.json")).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_data-lab"))
        .args(["benchmark", "--out"])
        .arg(&first)
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert_eq!(before, fs::read(first.join("results.json")).unwrap());
    assert_eq!(fs::metadata(first.join("COMPLETE")).unwrap().len(), 0);
}

#[test]
fn malformed_arguments_and_missing_parent_create_no_output() {
    let temp = Temp::new();
    let path = temp.0.join("invalid");
    let result = Command::new(env!("CARGO_BIN_EXE_data-lab"))
        .args(["benchmark", "--out"])
        .arg(&path)
        .arg("extra")
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(2));
    assert!(!path.exists());
    let missing = temp.0.join("missing");
    let result = Command::new(env!("CARGO_BIN_EXE_data-lab"))
        .args(["benchmark", "--out"])
        .arg(missing.join("run"))
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(!missing.exists());
}

#[test]
fn benchmark_preserves_exact_bootstrap_artifact_bytes() {
    let temp = Temp::new();
    let out = temp.0.join("bench");
    let result = Command::new(env!("CARGO_BIN_EXE_data-lab"))
        .args(["benchmark", "--out"])
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let bootstrap_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("evidence/bootstrap");
    for name in ["inputs.json", "results.json", "summary.md", "COMPLETE"] {
        assert_eq!(
            fs::read(out.join(name)).unwrap(),
            fs::read(bootstrap_dir.join(name)).unwrap(),
            "benchmark artifact {name} drifted from pinned bootstrap evidence"
        );
    }
}

#[test]
fn rsi_split_audit_and_target_cohort_cli_repeat_and_accept_external_json() {
    let temp = Temp::new();
    for (subcmd, input_flag) in [
        ("audit-rsi-splits", "--manifest"),
        ("compare-target-cohorts", "--input"),
        ("compare-replay-policies", "--input"),
        ("import-rsi-cohort", "--input"),
        ("compare-learner-cohorts", "--input"),
        ("account-experience-costs", "--input"),
        ("qualify-equivalence-keys", "--input"),
        ("compare-hris-ontology", "--input"),
        ("compare-repo-survey", "--input"),
        ("evaluate-drifting-distillation", "--input"),
        ("evaluate-selfplay-pretraining", "--input"),
        ("compare-relational-incontext", "--input"),
        ("import-jev-decisions", "--input"),
        ("import-marin-mochi", "--input"),
        ("compare-tagging-passes", "--input"),
        ("qualify-ssr", "--input"),
        ("compare-rollout-chaining", "--input"),
        ("compare-ontoaxiom", "--input"),
    ] {
        let first = temp.0.join(format!("{subcmd}-1"));
        let second = temp.0.join(format!("{subcmd}-2"));
        for path in [&first, &second] {
            let result = Command::new(env!("CARGO_BIN_EXE_data-lab"))
                .args([subcmd, "--out"])
                .arg(path)
                .output()
                .unwrap();
            assert!(
                result.status.success(),
                "{subcmd} failed: {}",
                String::from_utf8_lossy(&result.stderr)
            );
        }
        for name in ["inputs.json", "results.json", "summary.md", "COMPLETE"] {
            assert_eq!(
                fs::read(first.join(name)).unwrap(),
                fs::read(second.join(name)).unwrap(),
                "{subcmd} artifact {name} was not byte-identical across runs"
            );
        }
        assert_eq!(fs::metadata(first.join("COMPLETE")).unwrap().len(), 0);

        // Round-trip emitted inputs.json through the external file flag.
        let from_file = temp.0.join(format!("{subcmd}-from-file"));
        let result = Command::new(env!("CARGO_BIN_EXE_data-lab"))
            .args([subcmd, input_flag])
            .arg(first.join("inputs.json"))
            .arg("--out")
            .arg(&from_file)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{subcmd} {input_flag} failed: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        for name in ["inputs.json", "results.json", "summary.md", "COMPLETE"] {
            assert_eq!(
                fs::read(first.join(name)).unwrap(),
                fs::read(from_file.join(name)).unwrap(),
                "{subcmd} round-trip artifact {name} differed"
            );
        }

        // Existing output directory is preserved and not overwritten.
        let before = fs::read(first.join("results.json")).unwrap();
        let overwrite = Command::new(env!("CARGO_BIN_EXE_data-lab"))
            .args([subcmd, "--out"])
            .arg(&first)
            .output()
            .unwrap();
        assert!(!overwrite.status.success());
        assert_eq!(before, fs::read(first.join("results.json")).unwrap());

        // Malformed external JSON fails cleanly without creating output directory.
        let bad_json = temp.0.join(format!("{subcmd}-bad.json"));
        fs::write(&bad_json, "{\"schema\":\"wrong\"}").unwrap();
        let bad_out = temp.0.join(format!("{subcmd}-bad-out"));
        let failed = Command::new(env!("CARGO_BIN_EXE_data-lab"))
            .args([subcmd, input_flag])
            .arg(&bad_json)
            .arg("--out")
            .arg(&bad_out)
            .output()
            .unwrap();
        assert!(!failed.status.success());
        assert!(!bad_out.exists());
    }
}

#[test]
fn egglog_augment_cli_is_default_off_repeatable_and_roundtrips_external_input() {
    let temp = Temp::new();

    // Must fail closed without --enable-experiment and create no output directory.
    let disabled_out = temp.0.join("disabled");
    let disabled = Command::new(env!("CARGO_BIN_EXE_data-lab"))
        .args(["egglog-augment-and-parity-audit", "--out"])
        .arg(&disabled_out)
        .output()
        .unwrap();
    assert_eq!(disabled.status.code(), Some(2));
    assert!(!disabled_out.exists());

    // Two enabled runs must be byte-identical.
    let first = temp.0.join("egglog-1");
    let second = temp.0.join("egglog-2");
    for path in [&first, &second] {
        let result = Command::new(env!("CARGO_BIN_EXE_data-lab"))
            .args([
                "egglog-augment-and-parity-audit",
                "--enable-experiment",
                "--out",
            ])
            .arg(path)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "egglog-augment-and-parity-audit failed: {}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
    for name in ["inputs.json", "results.json", "summary.md", "COMPLETE"] {
        let bytes1 = fs::read(first.join(name)).unwrap();
        let bytes2 = fs::read(second.join(name)).unwrap();
        assert_eq!(
            bytes1, bytes2,
            "egglog artifact {name} was not byte-identical"
        );
        let text = String::from_utf8_lossy(&bytes1);
        for forbidden in ["/home/", "/Users/", "/root/", "/nix/store/", "192.168."] {
            assert!(!text.contains(forbidden), "{name} leaked {forbidden}");
        }
    }
    assert_eq!(fs::metadata(first.join("COMPLETE")).unwrap().len(), 0);

    // Round-trip via --input.
    let from_file = temp.0.join("egglog-from-file");
    let rt = Command::new(env!("CARGO_BIN_EXE_data-lab"))
        .args([
            "egglog-augment-and-parity-audit",
            "--enable-experiment",
            "--input",
        ])
        .arg(first.join("inputs.json"))
        .arg("--out")
        .arg(&from_file)
        .output()
        .unwrap();
    assert!(
        rt.status.success(),
        "round-trip failed: {}",
        String::from_utf8_lossy(&rt.stderr)
    );
    for name in ["inputs.json", "results.json", "summary.md", "COMPLETE"] {
        assert_eq!(
            fs::read(first.join(name)).unwrap(),
            fs::read(from_file.join(name)).unwrap()
        );
    }
}
