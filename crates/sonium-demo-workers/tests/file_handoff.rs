//! Exercise the same saved-project boundary as the frontend.
use sonium_speaker_contract::lab::{App, ResultData};
use std::process::Command;
use std::time::Instant;

#[test]
fn saved_fan_project_round_trips_through_the_worker() {
    let worker = env!("CARGO_BIN_EXE_sonium-demo-workers");
    let catalog = Command::new(worker)
        .args(["--catalog", "pcfan"])
        .output()
        .unwrap();
    assert!(catalog.status.success());
    let app: App = serde_json::from_slice(&catalog.stdout).unwrap();
    let project = app.project(0);
    let folder = tempfile::tempdir().unwrap();
    let input = folder.path().join("project.json");
    let output = folder.path().join("result.json");
    std::fs::write(&input, serde_json::to_vec(&project).unwrap()).unwrap();
    let start = Instant::now();
    let run = Command::new(worker)
        .arg(&input)
        .arg(&output)
        .env_remove("SONIUM_JOB_PARENT")
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let bytes = std::fs::read(output).unwrap();
    let result: ResultData = serde_json::from_slice(&bytes).unwrap();
    result.validate().unwrap();
    let wall = start.elapsed().as_secs_f64();
    assert_eq!(result.project, project);
    let stdout = std::str::from_utf8(&run.stdout).unwrap();
    let completed: serde_json::Value =
        serde_json::from_str(stdout.lines().last().unwrap()).unwrap();
    let times = &completed["timings_s"];
    assert_eq!(times["study"].as_f64().unwrap(), result.elapsed_s);
    let mut measured = 0.0;
    for phase in [
        "project_read_decode",
        "project_validation",
        "study",
        "result_validation",
        "serialize_and_publish",
    ] {
        let seconds = times[phase].as_f64().unwrap();
        assert!(seconds >= 0.0);
        measured += seconds;
    }
    assert!(wall >= measured);
    println!("worker phases in seconds {times}");
    assert!(!result.provenance.trim().is_empty());
    assert!(
        result
            .curves
            .iter()
            .all(|curve| !curve.x_label.is_empty() && !curve.y_label.is_empty())
    );
    let config: sonium_sim_pcfan::PcFanConfig =
        serde_json::from_value(result.diagnostics["config"].clone()).unwrap();
    let design = serde_json::from_value(result.diagnostics["design"].clone()).unwrap();
    assert_eq!(config.operating_point.rpm, project.number("rpm").unwrap());
    let direct_start = Instant::now();
    let direct = sonium_sim_pcfan::try_evaluate_pc_fan(&config, &design).unwrap();
    let direct_seconds = direct_start.elapsed().as_secs_f64();
    let pressure = result
        .metrics
        .iter()
        .find(|metric| metric.label == "Pressure rise")
        .unwrap();
    assert_eq!(pressure.unit, "Pa");
    assert_eq!(pressure.value, direct.flow.pressure_rise_pa);
    let spectrum = result
        .curves
        .iter()
        .find(|curve| curve.title == "Acoustic harmonics")
        .unwrap();
    assert_eq!(spectrum.x.len(), direct.acoustics.harmonics.len());
    for (i, harmonic) in direct.acoustics.harmonics.iter().enumerate() {
        assert_eq!(spectrum.x[i], harmonic.frequency_hz);
        assert_eq!(
            spectrum.series[0].values[i],
            harmonic.sound_pressure_level_db
        );
    }
    println!("one direct native fan operating point {direct_seconds:.6}s");
    println!(
        "launch through consumer validation {wall:.6}s, adapter {:.6}s, output {} bytes",
        result.elapsed_s,
        bytes.len()
    );
}
