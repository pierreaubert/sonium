//! Sonium counterparts of published Wolfram structural NDEigensystem examples.

use serde::Deserialize;
use sonium_qa_support::subprocess::WolframCommandExt;
use std::{env, path::PathBuf, process::Command};

#[derive(Deserialize)]
pub struct WolframStructuralReference {
    pub schema_version: u32,
    pub structural: Vec<f64>,
    pub beam_frequencies_hz: Vec<f64>,
}

pub fn wolfram_reference() -> Option<WolframStructuralReference> {
    let Some(executable) = env::var_os("WOLFRAMSCRIPT") else {
        return Some(
            serde_json::from_str(include_str!(
                "../wolfram/goldens/structural_eigenproblems.json"
            ))
            .expect("parse checked-in Wolfram structural reference"),
        );
    };
    let script =
        PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../sonium-qa")).join("wolfram/structural_eigenproblems.wls");
    let mut command = Command::new(&executable);
    command.arg("-file").arg(script);
    #[cfg(target_os = "macos")]
    if env::var_os("WolframKernel").is_none() {
        let kernel = PathBuf::from(
            "/Applications/Wolfram Engine.app/Contents/Resources/Wolfram Player.app/Contents/MacOS/WolframKernel",
        );
        if kernel.is_file() {
            command.env("WolframKernel", kernel);
        }
    }
    let output = match command.wolfram_output() {
        Ok(output) => output,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            eprintln!("Wolfram Engine not available; skipping live structural comparisons");
            return None;
        }
        Err(error) => panic!("failed to launch {executable:?}: {error}"),
    };
    assert!(
        output.status.success(),
        "Wolfram structural examples failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let json = stdout
        .lines()
        .rev()
        .find(|line| line.trim_start().starts_with('{'))
        .unwrap_or(&stdout);
    Some(serde_json::from_str(json).unwrap_or_else(|error| {
        panic!("Wolfram structural output was not JSON: {error}\nstdout:\n{stdout}")
    }))
}

pub fn assert_spectrum_close(name: &str, sonium: &[f64], wolfram: &[f64], tolerance: f64) {
    assert_eq!(sonium.len(), wolfram.len());
    for (mode, (&actual, &reference)) in sonium.iter().zip(wolfram).enumerate() {
        let relative_error = (actual - reference).abs() / reference.abs().max(1.0);
        assert!(
            relative_error < tolerance,
            "{name} mode {}: Sonium={actual:.9}, Wolfram={reference:.9}, error={:.3}%",
            mode + 1,
            100.0 * relative_error
        );
    }
}

