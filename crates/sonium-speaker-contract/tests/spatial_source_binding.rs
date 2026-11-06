//! Changed scientific bytes are refused even after an owned test copy is rehashed.

// Rust guideline compliant 2026-10-09

use sha2::{Digest, Sha256};
use sonium_speaker_contract::{
    spatial_reference::Report,
    spatial_source,
    studio_whole::{File, Run},
};
use std::{collections::BTreeMap, path::Path};

fn fixture(policy: &str) -> (Report, Vec<File>, BTreeMap<String, Vec<u8>>) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../reference/speaker/validation/canonical-quadratic-source-qa-v1/runtime");
    let outcomes: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("outcomes.json")).unwrap()).unwrap();
    let case = outcomes
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["policy"] == policy)
        .unwrap();
    let job = root.join("jobs").join(case["job"]["id"].as_str().unwrap());
    let run: Run =
        serde_json::from_slice(&std::fs::read(job.join("result.json")).unwrap()).unwrap();
    let object = std::fs::read(job.join("objects").join(&run.object_sha256)).unwrap();
    run.copy_file(std::io::Cursor::new(&object), None, std::io::sink())
        .unwrap();
    let files = run
        .files
        .iter()
        .map(|f| {
            (
                f.name.clone(),
                object[f.offset as usize..(f.offset + f.bytes) as usize].to_vec(),
            )
        })
        .collect();
    let native: serde_json::Value = serde_json::from_str(&run.report_json).unwrap();
    (
        serde_json::from_value(native["spatial_reference"].clone()).unwrap(),
        run.files,
        files,
    )
}
fn verify(report: &Report, files: &[File], data: &BTreeMap<String, Vec<u8>>) -> Result<(), String> {
    spatial_source::verify(report, files, |name, limit| {
        let raw = data.get(name).ok_or("missing test original")?;
        if raw.len() > limit {
            return Err("test byte budget".into());
        }
        Ok(raw.clone())
    })
}
fn replace(files: &mut [File], data: &mut BTreeMap<String, Vec<u8>>, name: &str, raw: Vec<u8>) {
    let file = files.iter_mut().find(|f| f.name == name).unwrap();
    file.bytes = raw.len() as u64;
    file.sha256 = format!("{:x}", Sha256::digest(&raw));
    data.insert(name.into(), raw);
}

#[test]
fn real_consistent_p1_and_p2_states_recheck_all_original_equations_bounds_and_fields() {
    for policy in ["consistent_p1", "consistent_p2"] {
        let (report, files, data) = fixture(policy);
        verify(&report, &files, &data).unwrap();
        assert_eq!(report.schema_version, 4);
        assert_eq!(report.points.len(), 6);
    }
}

#[test]
fn plausible_saved_bounds_and_rehashed_source_ownership_cannot_replace_original_fields() {
    let (mut report, mut files, mut data) = fixture("consistent_p2");
    report.points[0]
        .continuous_peak
        .as_mut()
        .unwrap()
        .upper_peak_m += 1e-5;
    assert!(
        verify(&report, &files, &data)
            .unwrap_err()
            .contains("recomputation")
    );
    let (mut report, _, _) = fixture("consistent_p2");
    let source = report.source.as_mut().unwrap();
    let name = source.source_file.clone();
    let mut raw: serde_json::Value = serde_json::from_slice(&data[&name]).unwrap();
    let ids = raw["interpolation_cells"][0].as_array_mut().unwrap();
    ids.swap(3, 4);
    replace(
        &mut files,
        &mut data,
        &name,
        serde_json::to_vec(&raw).unwrap(),
    );
    source.source_sha256 = files
        .iter()
        .find(|f| f.name == name)
        .unwrap()
        .sha256
        .clone();
    assert!(verify(&report, &files, &data).is_err());
}

#[test]
fn rehashed_circuit_matrix_tampering_fails_original_equation_residual_check() {
    let (report, mut files, mut data) = fixture("consistent_p2");
    let name = report.points[0].equations_file.clone();
    let mut raw: serde_json::Value = serde_json::from_slice(&data[&name]).unwrap();
    let row = raw["matrix"]["rows"].as_u64().unwrap() as usize - 1;
    let start = raw["matrix"]["row_ptrs"][row].as_u64().unwrap() as usize;
    let end = raw["matrix"]["row_ptrs"][row + 1].as_u64().unwrap() as usize;
    let index = (start..end)
        .find(|&i| raw["matrix"]["col_indices"][i] == row)
        .unwrap();
    let old = raw["matrix"]["values"][index][0].as_f64().unwrap();
    raw["matrix"]["values"][index][0] = (old + 1.).into();
    replace(
        &mut files,
        &mut data,
        &name,
        serde_json::to_vec(&raw).unwrap(),
    );
    let error = verify(&report, &files, &data).unwrap_err();
    assert!(error.contains("residual"), "{error}");
}

#[test]
fn rehashed_valid_vtu_with_changed_displacement_is_not_an_original_solved_field() {
    use sonium_speaker_contract::studio_field::{Frame, FrameRef, Mode};
    let (report, mut files, mut data) = fixture("consistent_p2");
    let point = &report.points[0];
    let name = format!("{}-solid_0000.vtu", point.motion.stem());
    let frame = Frame::decode(
        FrameRef {
            name: name.clone(),
            frequency_hz: Some(point.frequency_hz),
        },
        &data[&name],
        &data[&format!("{name}.json")],
    )
    .unwrap();
    let field = frame
        .fields
        .iter()
        .position(|f| f.name == "displacement")
        .unwrap();
    let components = (0..3)
        .map(|c| frame.values(field, Mode::Real, Some(c), 0.).unwrap())
        .collect::<Vec<_>>();
    let mut values = (0..frame.positions.len())
        .flat_map(|i| [components[0][i], components[1][i], components[2][i]])
        .collect::<Vec<_>>();
    values[2] += 1e-6;
    let mut xml = String::from_utf8(data[&name].clone()).unwrap();
    let field = xml.find("Name=\"displacement_real\"").unwrap();
    let start = xml[..field].rfind("<DataArray").unwrap();
    let end = field + xml[field..].find("</DataArray>").unwrap() + "</DataArray>".len();
    let replacement = format!(
        "<DataArray type=\"Float64\" Name=\"displacement_real\" NumberOfComponents=\"3\" format=\"ascii\">{}</DataArray>",
        values
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(" ")
    );
    xml.replace_range(start..end, &replacement);
    replace(&mut files, &mut data, &name, xml.into_bytes());
    let error = verify(&report, &files, &data).unwrap_err();
    assert!(error.contains("solved interpolation DOF"), "{error}");
}
