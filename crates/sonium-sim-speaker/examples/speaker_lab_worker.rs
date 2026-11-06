//! Original Speaker Lab isolated CLI, using the shared native solver adapter.

// Rust guideline compliant 2026-02-21

use sonium_sim_speaker::{simulation::SimulationControl, speaker_lab};
use sonium_speaker_contract::speaker_lab::Project;
use std::{
    error::Error,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

fn main() -> Result<(), Box<dyn Error>> {
    if std::env::var_os("SONIUM_JOB_PARENT").is_some() {
        std::thread::spawn(|| {
            let mut input = std::io::stdin().lock();
            let _ = std::io::copy(&mut input, &mut std::io::sink());
            std::process::exit(130);
        });
    }
    let args: Vec<_> = std::env::args().collect();
    let input = args
        .get(1)
        .ok_or("usage: speaker_lab_worker INPUT.json OUTPUT.json")?;
    let destination = args.get(2).ok_or("missing output path")?;
    let project: Project = serde_json::from_slice(&std::fs::read(input)?)?;
    speaker_lab::validate_project(&project)?;
    if args.iter().any(|a| a == "--validate") {
        return Ok(());
    }
    if args.iter().any(|a| a == "--mesh") {
        std::fs::write(
            destination,
            serde_json::to_vec(&speaker_lab::preview(&project)?)?,
        )?;
        return Ok(());
    }
    let control = SimulationControl::new(2 * project.frequency_points);
    let progress_control = control.clone();
    let finished = Arc::new(AtomicBool::new(false));
    let progress_finished = Arc::clone(&finished);
    let n = project.frequency_points;
    let progress = std::thread::spawn(move || {
        while !progress_finished.load(Ordering::Acquire) {
            let p = progress_control.progress();
            let design = (p.completed / n).min(1);
            println!(
                "{}",
                serde_json::json!({"design":design,"completed":p.completed-design*n,"total":n,"frequency_hz":p.frequency_hz})
            );
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
    });
    let outcome = speaker_lab::execute(&project, Some(&control));
    finished.store(true, Ordering::Release);
    progress.join().map_err(|_| "progress reporter failed")?;
    let dataset = outcome?;
    if let Some(parent) = std::path::Path::new(destination).parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(destination, serde_json::to_vec(&dataset)?)?;
    Ok(())
}
