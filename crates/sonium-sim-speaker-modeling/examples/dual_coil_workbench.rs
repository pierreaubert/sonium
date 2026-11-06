//! Write an assumed three-variant two-coil project for the unified native app.

// Rust guideline compliant 2026-10-09
use sonium_speaker_contract::document::ProjectDocument;
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let catalog = sonium_speaker_contract::driver_lab::workbench_catalog();
    let index = catalog
        .studies
        .iter()
        .position(|s| s.id == "dual_coil")
        .ok_or("Workbench catalog has no two-coil assembly")?;
    let mut combined: Option<ProjectDocument> = None;
    for (id, label, connection, polarity, temperature) in [
        (
            "dual-coil-series",
            "Assumed additive series coils",
            "series",
            "forward",
            "20",
        ),
        (
            "dual-coil-cancelled",
            "Assumed reversed series wiring",
            "series",
            "reversed",
            "20",
        ),
        (
            "dual-coil-hot-parallel",
            "Assumed unequal-temperature parallel coils",
            "parallel",
            "forward",
            "160",
        ),
    ] {
        let mut project = catalog.project(index);
        project.name = label.into();
        for (key, value) in [
            ("connection", connection),
            ("polarity", polarity),
            ("coil2_temperature", temperature),
        ] {
            project.parameters.insert(key.into(), value.into());
        }
        let mut document = ProjectDocument::decode(&serde_json::to_string_pretty(&project)?)?;
        document.studies[0].study.id = id.into();
        document.validate()?;
        if let Some(combined) = &mut combined {
            combined.studies.extend(document.studies);
            combined.imports.extend(document.imports);
        } else {
            document.name = "Assumed two-coil assembly / wiring and temperature".into();
            combined = Some(document);
        }
    }
    let combined = combined.ok_or("No assembly variants were generated")?;
    combined.validate()?;
    let mut output = std::io::stdout().lock();
    serde_json::to_writer_pretty(&mut output, &combined)?;
    writeln!(output)?;
    Ok(())
}
