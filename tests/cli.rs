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
