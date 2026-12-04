//! Run independent Wolfram comparisons for simulation fixtures.
use crate::subprocess::WolframCommandExt;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeMap, env, path::PathBuf, process::Command};
#[derive(Debug, Deserialize)]
struct AccuracyReport {
    schema_version: u32,
    passed: bool,
    crates: BTreeMap<String, CrateReport>,
}

#[derive(Debug, Deserialize)]
struct CrateReport {
    passed: bool,
    check_count: usize,
    checks: BTreeMap<String, AccuracyCheck>,
}

#[derive(Debug, Deserialize)]
struct AccuracyCheck {
    passed: bool,
    absolute_error: f64,
    relative_error: f64,
    tolerance: f64,
}

fn script_path() -> PathBuf {
    crate::corpus_dir().join("wolfram/sim_crates_accuracy.wls")
}

fn wolfram_kernel_path() -> Option<PathBuf> {
    env::var_os("WOLFRAM_KERNEL")
        .or_else(|| env::var_os("WolframKernel"))
        .map(PathBuf::from)
        .or_else(|| {
            #[cfg(target_os = "macos")]
            {
                let standard = PathBuf::from(
                    "/Applications/Wolfram Engine.app/Contents/Resources/\
                     Wolfram Player.app/Contents/MacOS/WolframKernel",
                );
                standard.is_file().then_some(standard)
            }
            #[cfg(not(target_os = "macos"))]
            {
                None
            }
        })
}

fn run_wolfram(input: &Value) -> AccuracyReport {
    let input_file = tempfile::NamedTempFile::new().expect("create Wolfram input file");
    std::fs::write(
        input_file.path(),
        serde_json::to_vec_pretty(input).expect("serialize Wolfram input"),
    )
    .expect("write Wolfram input");

    let kernel = wolfram_kernel_path();
    let executable = kernel.clone().unwrap_or_else(|| {
        PathBuf::from(env::var_os("WOLFRAMSCRIPT").unwrap_or_else(|| "wolframscript".into()))
    });
    let mut command = Command::new(&executable);
    command.arg(if kernel.is_some() { "-script" } else { "-file" });
    command
        .arg(script_path())
        .env("SONIUM_SIM_ACCURACY_INPUT", input_file.path());
    let output = command.wolfram_output().unwrap_or_else(|error| {
        panic!(
            "failed to launch {executable:?}; install Wolfram Engine or set \
             WOLFRAM_KERNEL/WolframKernel/WOLFRAMSCRIPT: {error}"
        )
    });
    assert!(
        output.status.success(),
        "Wolfram simulation accuracy script failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let json = stdout
        .lines()
        .rev()
        .find(|line| line.trim_start().starts_with('{'))
        .unwrap_or(&stdout);
    serde_json::from_str(json).unwrap_or_else(|error| {
        panic!(
            "Wolfram simulation accuracy output was not JSON: {error}\nstdout:\n{stdout}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stderr)
        )
    })
}

pub fn compare(cases: Value, expected_crates: &[&str]) {
    let input = json!({"schema_version": 1, "cases": cases});
    let report = run_wolfram(&input);

    assert_eq!(report.schema_version, 1);
    assert_eq!(report.crates.len(), expected_crates.len());
    for expected in expected_crates {
        let crate_report = report
            .crates
            .get(*expected)
            .unwrap_or_else(|| panic!("Wolfram report omitted {expected}"));
        assert_eq!(crate_report.check_count, crate_report.checks.len());
        assert!(
            crate_report.check_count > 0,
            "{expected} has no accuracy checks"
        );
        let failed = crate_report
            .checks
            .iter()
            .filter_map(|(name, check)| {
                (!check.passed).then_some(format!(
                    "{name}: abs={:.3e}, rel={:.3e}, tol={:.3e}",
                    check.absolute_error, check.relative_error, check.tolerance
                ))
            })
            .collect::<Vec<_>>();
        assert!(crate_report.passed, "{expected} failed: {failed:?}");
    }
    assert!(report.passed, "one or more sonium-sim-* crates failed");
}
