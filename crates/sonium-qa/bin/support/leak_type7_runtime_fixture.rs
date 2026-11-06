//! Actual original LAW58 first-contact point inputs and source force observations.

// Rust guideline compliant 2026-10-09
use flate2::read::GzDecoder;
use serde::Deserialize;
use std::{fs::File, path::Path};

pub(crate) fn default_path() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/goldens/miniqa-refined/LOIS/LEAK_MAT/fabric58_type7_runtime.json.gz"
    ))
}

#[derive(Deserialize)]
struct Fixture {
    commit: String,
    full_case_qualified: bool,
    physical_work_certified: bool,
    rows: Vec<Vec<f64>>,
}

/// Reads complete source point records without prescribing a native trajectory.
///
/// # Errors
/// Rejects invalid provenance, missing epochs, malformed records and nonfinite inputs.
pub(crate) fn read(path: &Path) -> Result<Vec<Vec<f64>>, String> {
    let rows = if path.extension().is_some_and(|x| x == "gz") {
        let data: Fixture =
            serde_json::from_reader(GzDecoder::new(File::open(path).map_err(|e| e.to_string())?))
                .map_err(|e| e.to_string())?;
        if data.commit != "33e685176cccf0c539a3ce07aa2096985a284e2a"
            || data.full_case_qualified
            || data.physical_work_certified
        {
            return Err("unrelated TYPE7 source fixture".into());
        }
        data.rows
    } else {
        std::fs::read_to_string(path)
            .map_err(|e| e.to_string())?
            .lines()
            .map(|line| {
                line.split_whitespace()
                    .map(str::parse::<f64>)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| e.to_string())
            })
            .collect::<Result<Vec<_>, _>>()?
    };
    if rows.len() != 1640
        || rows
            .iter()
            .any(|r| r.len() != 66 || r.iter().any(|v| !v.is_finite()))
    {
        return Err("incomplete actual TYPE7 contact records".into());
    }
    for (cycle, count) in [(100., 56), (101., 776), (102., 808)] {
        if rows.iter().filter(|r| r[0] == cycle).count() != count {
            return Err("original TYPE7 first-contact epochs changed".into());
        }
    }
    Ok(rows)
}
