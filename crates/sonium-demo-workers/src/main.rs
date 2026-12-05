//! Native simulation adapters for the standalone GPUI demo applications.

// Rust guideline compliant 2026-02-21
mod adapters;
mod catalog;
use sonium_speaker_contract::lab as data;
use std::error::Error;
use std::time::Instant;

/// Complete the output in the destination directory before replacing the published file.
fn publish(
    path: &std::path::Path,
    write: impl FnOnce(&mut std::io::BufWriter<&mut std::fs::File>) -> std::io::Result<()>,
) -> std::io::Result<()> {
    use std::io::Write;
    let folder = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(std::path::Path::new("."));
    let mut pending = tempfile::NamedTempFile::new_in(folder)?;
    {
        let mut writer = std::io::BufWriter::new(pending.as_file_mut());
        write(&mut writer)?;
        writer.flush()?;
    }
    pending.persist(path)?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).is_some_and(|s| s == "--catalog") {
        println!(
            "{}",
            serde_json::to_string(&catalog::app(args.get(2).ok_or("Missing simulator")?)?)?
        );
        return Ok(());
    }
    let input = args
        .get(1)
        .ok_or("usage: sonium-demo-workers INPUT.json OUTPUT.json [--validate]")?;
    let output = args.get(2).ok_or("Missing output path")?;
    let read = Instant::now();
    let project: data::Project = serde_json::from_slice(&std::fs::read(input)?)?;
    let read_s = read.elapsed().as_secs_f64();
    let validation = Instant::now();
    catalog::app(&project.simulator)?.validate(&project)?;
    adapters::validate(&project)?;
    let project_validation_s = validation.elapsed().as_secs_f64();
    if args.iter().any(|s| s == "--validate") {
        return Ok(());
    }
    if std::env::var_os("SONIUM_JOB_PARENT").is_some() {
        std::thread::spawn(|| {
            let _ = std::io::copy(&mut std::io::stdin().lock(), &mut std::io::sink());
            std::process::exit(130);
        });
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(project.cpu_threads)
        .build_global()?;
    println!(
        "{}",
        serde_json::json!({"progress":0.01,"label":"Native solver started"})
    );
    let start = Instant::now();
    let mut result = adapters::run(&project)?;
    result.elapsed_s = start.elapsed().as_secs_f64();
    let validation = Instant::now();
    result.validate()?;
    if result.project != project {
        return Err("worker result does not match the submitted project".into());
    }
    let result_validation_s = validation.elapsed().as_secs_f64();
    let publication = Instant::now();
    publish(std::path::Path::new(output), |writer| {
        serde_json::to_writer(writer, &result).map_err(std::io::Error::other)
    })?;
    println!(
        "{}",
        serde_json::json!({
            "progress": 1.0,
            "label": "Validated scientific result",
            "timings_s": {
                "project_read_decode": read_s,
                "project_validation": project_validation_s,
                "study": result.elapsed_s,
                "result_validation": result_validation_s,
                "serialize_and_publish": publication.elapsed().as_secs_f64(),
            }
        })
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cancelled_publish_preserves_decodable_previous_result() {
        use std::io::Write;
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("result.json");
        let previous = br#"{"study":"previous"}"#;
        std::fs::write(&path, previous).unwrap();
        let cancelled = publish(&path, |writer| {
            writer.write_all(br#"{"study":"partial"#)?;
            writer.flush()?;
            let observed: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&path)?).unwrap();
            assert_eq!(observed["study"], "previous");
            Err(std::io::Error::new(
                std::io::ErrorKind::Interrupted,
                "cancelled",
            ))
        });
        assert!(cancelled.is_err());
        assert_eq!(std::fs::read(&path).unwrap(), previous);
        publish(&path, |writer| writer.write_all(b"{}")).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"{}");
    }
    #[test]
    fn every_catalog_study_produces_valid_native_outputs() {
        for simulator in ["room", "pcfan", "propeller", "driver", "structural", "flow"] {
            let app = catalog::app(simulator).unwrap();
            for i in 0..app.studies.len() {
                let project = app.project(i);
                app.validate(&project).unwrap();
                adapters::validate(&project).unwrap();
                let result = adapters::run(&project).unwrap();
                result.validate().unwrap();
                assert_eq!(result.project, project);
                assert!(!result.curves.is_empty());
                if simulator == "structural" && project.study == "bracket" {
                    assert!(
                        result
                            .metrics
                            .iter()
                            .find(|m| m.label == "Energy balance error")
                            .unwrap()
                            .value
                            < 1e-8
                    );
                }
            }
        }
    }
    #[test]
    fn rejects_cross_simulator_gpu_and_corrupt_scientific_results() {
        let driver = catalog::app("driver").unwrap();
        let mut project = driver.project(0);
        assert!(catalog::app("room").unwrap().validate(&project).is_err());
        project.backend = "cuda".into();
        assert!(driver.validate(&project).is_err());
        project.backend = "cpu".into();
        project.parameters.insert("mass".into(), "NaN".into());
        assert!(driver.validate(&project).is_err());
        let mut data = adapters::run(&driver.project(0)).unwrap();
        data.surfaces[0].mesh.triangles[0][0] = u32::MAX;
        assert!(data.validate().is_err());
        let mut data = adapters::run(&driver.project(0)).unwrap();
        data.surfaces[0].scalar_frames[0].pop();
        assert!(data.validate().is_err());
        let mut data = adapters::run(&driver.project(0)).unwrap();
        data.curves[0].series[0].values[0] = f64::INFINITY;
        assert!(data.validate().is_err());
    }
}
