#[test]
fn executable_workflows() {
    let result = std::process::Command::new("python3")
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/workflows.py"))
        .arg(env!("CARGO_BIN_EXE_hearth"))
        .env("RAYON_NUM_THREADS", "2")
        .status()
        .unwrap();
    assert!(result.success());
}
