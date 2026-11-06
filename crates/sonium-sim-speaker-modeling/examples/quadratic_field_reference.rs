//! Export complete retained coupled P1/P2 fields without rerunning or changing a solve.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64 as C;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sonium_fem::mesh::{ElementType, Mesh, Point};
use sonium_sim_speaker_modeling::{
    conventions::StudyMetadata,
    field_export::{SpeakerFieldBundle, SpeakerFieldExporter, SpeakerPvdCollection},
};
use sonium_speaker_contract::studio_field::{CoordinateSystem, Frame, FrameRef};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fs,
    path::{Path, PathBuf},
};
fn original(root: &Path, name: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    if Path::new(name).file_name() != Some(std::ffi::OsStr::new(name))
        || Path::new(name).components().count() != 1
    {
        return Err("original name must be a basename".into());
    }
    let path = root.join(name);
    let metadata = fs::symlink_metadata(&path)?;
    if !metadata.is_file() || metadata.len() > 64 * 1024 * 1024 {
        return Err("original must be a bounded regular file".into());
    }
    Ok(fs::read(path)?)
}
fn sha(raw: &[u8]) -> String {
    format!("{:x}", Sha256::digest(raw))
}
fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let input = PathBuf::from(args.next().ok_or("original coupled directory required")?);
    let output = PathBuf::from(args.next().ok_or("new output directory required")?);
    if args.next().is_some() {
        return Err("two paths required".into());
    }
    fs::create_dir(&output)?;
    let study: Value = serde_json::from_slice(&original(&input, "study.json")?)?;
    let mut collections = BTreeMap::<String, SpeakerPvdCollection>::new();
    let mut records = Vec::new();
    for point in study["points"]
        .as_array()
        .ok_or("original points missing")?
    {
        let source_name = point["source"]
            .as_str()
            .ok_or("original source name missing")?;
        let state_name = point["file"]
            .as_str()
            .ok_or("original state name missing")?;
        let raw_source = original(&input, source_name)?;
        let raw_state = original(&input, state_name)?;
        let source: Value = serde_json::from_slice(&raw_source)?;
        let state: Value = serde_json::from_slice(&raw_state)?;
        let coordinates: Vec<[f64; 3]> = serde_json::from_value(source["dof_coordinates"].clone())?;
        let cells: Vec<Vec<usize>> = serde_json::from_value(source["interpolation_cells"].clone())?;
        let nodes: Vec<[f64; 3]> = serde_json::from_value(source["mesh"]["nodes"].clone())?;
        let mut mesh = Mesh::new(2);
        for p in nodes {
            mesh.add_node(Point::new_3d(p[0], p[1], p[2]));
        }
        let mut markers = BTreeSet::new();
        for element in source["mesh"]["elements"]
            .as_array()
            .ok_or("original elements missing")?
        {
            let ids: Vec<usize> = serde_json::from_value(element["nodes"].clone())?;
            let marker = i32::try_from(element["marker"].as_i64().ok_or("marker missing")?)?;
            markers.insert(marker);
            mesh.add_element_with_marker(ElementType::Triangle, ids, marker);
        }
        for marker in markers {
            mesh.register_physical_group(
                2,
                marker,
                format!("original moving assembly region {marker}"),
            )?;
        }
        let x: Vec<[f64; 2]> = serde_json::from_value(state["x"].clone())?;
        let nf = point["fluid_dofs"].as_u64().ok_or("fluid count missing")? as usize;
        let ns = point["solid_dofs"].as_u64().ok_or("solid count missing")? as usize;
        if ns != 2 * coordinates.len() || x.len() != nf + ns + 1 {
            return Err("original field dimensions differ".into());
        }
        let pair = |p: [f64; 2]| C::new(p[0], p[1]);
        let mut fields = SpeakerFieldBundle::new();
        fields.add_point_complex_vector(
            "displacement",
            x[nf..nf + ns]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| [pair(p[0]), C::default(), pair(p[1])])
                .collect(),
        )?;
        let velocity: Vec<[[f64; 2]; 2]> =
            serde_json::from_value(state["velocity_rz_m_per_s"].clone())?;
        fields.add_point_complex_vector(
            "velocity",
            velocity
                .into_iter()
                .map(|v| [pair(v[0]), C::default(), pair(v[1])])
                .collect(),
        )?;
        let degree = source["degree"].as_u64().ok_or("degree missing")?;
        let frequency = point["frequency_hz"].as_f64().ok_or("frequency missing")?;
        let motion = point["motion"].as_str().ok_or("motion missing")?;
        let stem = format!(
            "{}-{motion}-solid",
            source_name
                .strip_suffix("-source.json")
                .ok_or("source stem differs")?
        );
        if !collections.contains_key(&stem) {
            collections.insert(
                stem.clone(),
                SpeakerPvdCollection::new(output.join(format!("{stem}.pvd")))?,
            );
        }
        let mut metadata = StudyMetadata::new(
            "Retained original axisymmetric matched-continuum field; unqualified",
        );
        metadata.frequency_hz = Some(frequency);
        metadata.drive_voltage_rms_v = Some(1.);
        metadata.reference_case = Some(format!(
            "Original {state_name}; degree {degree}; consistent marked-coil force density; source SHA256 {}; equations SHA256 {}; no solve or accuracy promotion",
            sha(&raw_source),
            sha(&raw_state)
        ));
        let mut exporter = SpeakerFieldExporter::new(&mesh, metadata, &fields)
            .with_f64_fields()
            .with_coordinate_system(CoordinateSystem::AxisymmetricRz);
        if degree == 2 {
            exporter = exporter.with_quadratic_interpolation(&coordinates, &cells);
        } else if degree != 1 {
            return Err("unsupported original degree".into());
        }
        let saved = collections
            .get_mut(&stem)
            .ok_or("collection missing")?
            .push(&exporter)?;
        let raw_vtu = fs::read(&saved.vtu_path)?;
        let raw_metadata = fs::read(&saved.metadata_path)?;
        let frame = Frame::decode(
            FrameRef {
                name: saved
                    .vtu_path
                    .file_name()
                    .ok_or("VTU basename missing")?
                    .to_string_lossy()
                    .into_owned(),
                frequency_hz: Some(frequency),
            },
            &raw_vtu,
            &raw_metadata,
        )?;
        if frame.positions != coordinates
            || frame.cells
                != cells
                    .iter()
                    .map(|c| c.iter().map(|&n| n as u32).collect())
                    .collect::<Vec<Vec<u32>>>()
        {
            return Err("original coordinates/ownership changed in export".into());
        }
        records.push(json!({"source":source_name,"source_sha256":sha(&raw_source),"equations":state_name,"equations_sha256":sha(&raw_state),"degree":degree,"frequency_hz":frequency,"motion":motion,"vtu":saved.vtu_path.file_name().unwrap().to_string_lossy(),"vtu_sha256":sha(&raw_vtu),"metadata_sha256":sha(&raw_metadata),"geometry_nodes":mesh.num_nodes(),"interpolation_nodes":coordinates.len(),"cells":cells.len()}));
    }
    for collection in collections.into_values() {
        collection.finish()?;
    }
    fs::write(
        output.join("fields.json"),
        serde_json::to_vec_pretty(
            &json!({"schema_version":1,"scope":"Original P1/P2 fields; no solve, PDE qualification, canonical P2 worker or native walkthrough claim","records":records,"paper_examples_verified":[]}),
        )?,
    )?;
    Ok(())
}
