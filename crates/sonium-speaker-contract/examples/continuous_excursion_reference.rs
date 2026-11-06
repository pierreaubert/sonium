//! Publish portable continuous-excursion evidence from complete original coupled fields.

// Rust guideline compliant 2026-10-09

use serde_json::Value;
use sha2::{Digest, Sha256};
use sonium_speaker_contract::{
    field_peak::Policy,
    field_peak_archive::{Archive, Case, MAX_BYTES, Origin},
};
use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
};
fn hash(raw: &str) -> String {
    format!("{:x}", Sha256::digest(raw.as_bytes()))
}
fn original(root: &Path, name: &str) -> Result<String, Box<dyn Error>> {
    let relative = Path::new(name);
    if relative.file_name() != Some(std::ffi::OsStr::new(name))
        || relative.components().count() != 1
    {
        return Err("original member must be a basename".into());
    }
    let path = root.join(relative);
    let meta = fs::symlink_metadata(&path)?;
    if !meta.file_type().is_file() || meta.len() > MAX_BYTES as u64 {
        return Err("original member must be a bounded regular file".into());
    }
    let raw = fs::read_to_string(path)?;
    if raw.len() > MAX_BYTES {
        return Err("original member grew beyond the byte budget".into());
    }
    Ok(raw)
}
fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let input = PathBuf::from(args.next().ok_or("coupled original directory required")?);
    let output = PathBuf::from(args.next().ok_or("new evidence directory required")?);
    if args.next().is_some() {
        return Err("two paths required".into());
    }
    fs::create_dir(&output)?;
    let coordinates = vec![
        [0., 0., 0.],
        [1., 0., 0.],
        [0., 1., 0.],
        [0.5, 0., 0.],
        [0.5, 0.5, 0.],
        [0., 0.5, 0.],
    ];
    let scale = 0.001 / 2_f64.sqrt();
    let values = vec![
        [0.875 * scale, 0.],
        [0.375 * scale, 0.],
        [0.375 * scale, 0.],
        [0.875 * scale, 0.],
        [0.875 * scale, 0.],
        [0.875 * scale, 0.],
    ];
    let analytical=Origin::Analytical {description:"Normalized test triangle. Quadratic interior maximum is approximately 1 mm at barycentric (1/2,1/4,1/4); nodal samples reach only 0.875 mm. No loudspeaker solve or measurement.".into(),degree:2,coordinates,cells:vec![vec![0,1,2,3,4,5]],axial_rms_m:values};
    let mut cases = vec![
        Case {
            label: "Analytical overshoot: samples miss the limit violation".into(),
            origin: analytical.clone(),
            policy: Policy::default(),
            limit_m: 0.00095,
        },
        Case {
            label: "Analytical overshoot: zero-work budget stays unresolved".into(),
            origin: analytical,
            policy: Policy {
                max_subdivisions: 0,
                ..Default::default()
            },
            limit_m: 0.00095,
        },
    ];
    let study: Value = serde_json::from_str(&original(&input, "study.json")?)?;
    for p in study
        .get("points")
        .and_then(Value::as_array)
        .ok_or("missing original points")?
    {
        let name = p
            .get("file")
            .and_then(Value::as_str)
            .ok_or("missing original equation member")?;
        let source = p
            .get("source")
            .and_then(Value::as_str)
            .ok_or("missing original source member")?;
        let source_json = original(&input, source)?;
        let equations_json = original(&input, name)?;
        cases.push(Case {
            label: name.into(),
            policy: Policy::default(),
            limit_m: 0.002,
            origin: Origin::Coupled {
                source_sha256: hash(&source_json),
                source_json,
                equations_sha256: hash(&equations_json),
                equations_json,
            },
        });
    }
    let archive = Archive {
        schema_version: 1,
        cases,
    };
    let raw = serde_json::to_string(&archive)?;
    let report = Archive::decode(&raw)?.report()?;
    fs::write(
        output.join("report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    // Publish original evidence last, after complete admission and recomputation.
    fs::write(output.join("field-peak-evidence.json"), raw.as_bytes())?;
    println!(
        "Recomputed {} retained fields; archive {} bytes",
        report.len(),
        raw.len()
    );
    Ok(())
}
