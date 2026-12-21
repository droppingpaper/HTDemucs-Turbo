use std::process::Command;
#[test]
fn usage() {
    let result = Command::new(env!("CARGO_BIN_EXE_htdemucs-turbo"))
        .arg("--help")
        .output()
        .unwrap();
    assert!(result.status.success());
    assert!(String::from_utf8_lossy(&result.stdout).contains("OUTPUT_DIR"));
}
#[test]
fn reject_missing_input() {
    let out = Command::new(env!("CARGO_BIN_EXE_htdemucs-turbo"))
        .args(["out", "missing.wav"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("missing input"));
}
