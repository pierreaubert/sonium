//! Original whole-speaker VTU fields, phase projection and source-cell inspection.
//!
//! This module decodes bounded original bytes. It never reads paths, runs a
//! solver, reconstructs missing precision or treats PML values as physical data.

// Rust guideline compliant 2026-10-09

use crate::studio_whole::Run;
use quick_xml::{Reader, events::Event};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use vtkio::model::{Attribute, CellType, DataSet, IOBuffer, Piece, VertexNumbers};

/// Coordinate and vector component order declared by the original exporter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoordinateSystem {
    /// Coordinates and vectors both use Cartesian `(x,y,z)` components.
    CartesianXyz,
    /// Mesh coordinates use `(r,z,0)`; vectors use cylindrical `(r,theta,z)`.
    AxisymmetricRz,
}

/// Matches the original Studio's bounded scene resource policy.
pub const MAX_VTU_BYTES: usize = 64 * 1024 * 1024;
/// Bounds retained decoded fields independently of their compressed source size.
pub const MAX_SERIES_BYTES: usize = 128 * 1024 * 1024;
/// Geometry and scalar limits prevent silent display decimation.
const MAX_NODES: usize = 1_000_000;
const MAX_CELLS: usize = 1_000_000;

/// Native series identity and its unmodified PVD frame order.
#[derive(Debug, Clone)]
pub struct Entry {
    pub name: String,
    pub label: String,
    pub frames: Vec<FrameRef>,
}

/// Original archive member; this is never an ambient filesystem reference.
#[derive(Debug, Clone)]
pub struct FrameRef {
    pub name: String,
    pub frequency_hz: Option<f64>,
}

fn member(name: &str) -> bool {
    !name.is_empty()
        && name.len() < 256
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
        && name != "."
        && name != ".."
}

/// Catalog original collections and standalone fields without opening external paths.
///
/// # Errors
/// Rejects invalid PVD structure, unsafe/missing members and repeated frame identities.
pub fn catalog(
    run: &Run,
    mut read: impl FnMut(&str, usize) -> Result<Vec<u8>, String>,
) -> Result<Vec<Entry>, String> {
    let names = run
        .files
        .iter()
        .map(|f| f.name.as_str())
        .collect::<BTreeSet<_>>();
    let mut used = BTreeSet::new();
    let mut result = Vec::new();
    for name in &names {
        if !name.ends_with(".pvd") {
            continue;
        }
        let bytes = read(name, 1024 * 1024)?;
        let mut reader = Reader::from_reader(bytes.as_slice());
        let mut frames = Vec::new();
        let mut depth = 0;
        let mut saw_root = false;
        let mut saw_collection = false;
        loop {
            match reader.read_event().map_err(|e| e.to_string())? {
                Event::Start(e) => {
                    match (depth, e.name().as_ref()) {
                        (0, b"VTKFile") if !saw_root => {
                            saw_root = true;
                            let mut valid_type = false;
                            for a in e.attributes() {
                                let a = a.map_err(|e| e.to_string())?;
                                if a.key.as_ref() == b"type" {
                                    valid_type = a.value.as_ref() == b"Collection";
                                }
                            }
                            if !valid_type {
                                return Err("PVD collection type missing".into());
                            }
                        }
                        (1, b"Collection") if !saw_collection => saw_collection = true,
                        _ => return Err("Unsupported original PVD structure".into()),
                    }
                    depth += 1;
                }
                Event::End(_) => {
                    depth -= 1;
                }
                Event::Empty(e) if e.name().as_ref() == b"DataSet" && depth == 2 => {
                    let attrs = e
                        .attributes()
                        .map(|a| {
                            a.map_err(|e| e.to_string()).and_then(|a| {
                                Ok((
                                    String::from_utf8(a.key.as_ref().to_vec())
                                        .map_err(|e| e.to_string())?,
                                    a.decode_and_unescape_value(reader.decoder())
                                        .map_err(|e| e.to_string())?
                                        .into_owned(),
                                ))
                            })
                        })
                        .collect::<Result<BTreeMap<_, _>, String>>()?;
                    let file = attrs.get("file").ok_or("PVD frame member missing")?;
                    let frequency = attrs
                        .get("timestep")
                        .ok_or("PVD frequency missing")?
                        .parse::<f64>()
                        .map_err(|e| e.to_string())?;
                    if !member(file)
                        || !file.ends_with(".vtu")
                        || !names.contains(file.as_str())
                        || !names.contains(format!("{file}.json").as_str())
                        || !frequency.is_finite()
                        || frequency <= 0.
                        || frames.len() >= 1024
                        || frames.last().is_some_and(|f: &FrameRef| {
                            f.frequency_hz.is_some_and(|v| v >= frequency)
                        })
                        || !used.insert(file.clone())
                    {
                        return Err("Invalid, repeated or unbound original PVD frame".into());
                    }
                    frames.push(FrameRef {
                        name: file.clone(),
                        frequency_hz: Some(frequency),
                    });
                }
                Event::DocType(_) => return Err("PVD document types are unsupported".into()),
                Event::Empty(_) => return Err("Unsupported original PVD element".into()),
                Event::Text(e) if e.as_ref().iter().any(|b| !b.is_ascii_whitespace()) => {
                    return Err("Unexpected original PVD text".into());
                }
                Event::Eof => break,
                _ => {}
            }
        }
        if frames.is_empty() || depth != 0 || !saw_collection {
            return Err("Original PVD has no supported frequency frames".into());
        }
        result.push(Entry {
            name: (*name).into(),
            label: series_label(name).into(),
            frames,
        });
    }
    for name in names {
        if name.ends_with(".vtu") && !used.contains(name) {
            if !member(name) || !run.files.iter().any(|f| f.name == format!("{name}.json")) {
                return Err("Original VTU sidecar missing".into());
            }
            result.push(Entry {
                name: name.into(),
                label: series_label(name).into(),
                frames: vec![FrameRef {
                    name: name.into(),
                    frequency_hz: None,
                }],
            });
        }
    }
    result.sort_by_key(|e| match e.name.as_str() {
        "distributed-coupled-fields.pvd" => 0,
        "resolved-enclosure-fields.pvd" => 1,
        "nonlinear-magnetic-bias.vtu" => 2,
        "eddy-current-fields.pvd" => 3,
        "periodic-motor-sector.vtu" => 4,
        _ => 5,
    });
    Ok(result)
}

fn series_label(name: &str) -> &str {
    match name {
        "spatial-p1-solid.pvd" => "Spatial P1 reference · original solid motion",
        "spatial-p1-acoustic.pvd" => "Spatial P1 reference · original resolved pressure",
        "spatial-p2-solid.pvd" => "Spatial P2 reference · original solid motion",
        "spatial-p2-acoustic.pvd" => "Spatial P2 reference · original resolved pressure",
        "spatial-face-mean-solid.pvd" => "Two face means reference · original solid motion",
        "spatial-face-mean-acoustic.pvd" => "Two face means reference · original resolved pressure",
        "distributed-coupled-fields.pvd" => "Final distributed motor / structure / acoustic fields",
        "resolved-enclosure-fields.pvd" => "Resolved cavity / port / exterior fields",
        "nonlinear-magnetic-bias.vtu" => "Nonlinear magnetic bias",
        "eddy-current-fields.pvd" => "Eddy-current fields",
        "periodic-motor-sector.vtu" => "Periodic 3D motor sector",
        "compact-baseline-fields.pvd" => "Pre-feedback compact baseline (historical state)",
        _ => name,
    }
}

/// Association retained from the original sidecar and VTU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Association {
    Point,
    Cell,
}

/// Original field declaration, including native projection provenance.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Field {
    pub name: String,
    pub association: Association,
    pub value_kind: String,
    pub projection: Option<String>,
}
impl Field {
    pub fn complex(&self) -> bool {
        self.value_kind.starts_with("complex_")
    }
    pub fn vector(&self) -> bool {
        self.value_kind.ends_with("vector")
    }
    /// Only linear harmonic quantities admit physical phase playback.
    pub fn harmonic(&self) -> bool {
        self.complex() && self.name != "von_mises_stress"
    }
    pub fn unit(&self) -> &'static str {
        match self.name.as_str() {
            "acoustic_pressure" => "Pa",
            "sound_pressure_level_db" => "dB re 20 µPa",
            "displacement" => "m",
            "velocity" | "particle_velocity" => "m/s",
            "magnetic_flux_density" | "magnetic_flux_density_magnitude_t" => "T",
            "magnetic_potential" => "T·m",
            "magnetic_field_strength" => "A/m",
            "conductivity_s_per_m" => "S/m",
            "reluctivity_m_per_h" => "m/H",
            "source_current_density" | "eddy_current_density" => "A/m²",
            "lorentz_force_density" => "N/m³",
            "acoustic_intensity" => "W/m²",
            "eddy_loss_density" => "W/m³",
            "electric_field" => "V/m",
            "electric_scalar_potential" => "V",
            "relative_permeability" | "region_marker" | "material_id" => "1",
            name if name.starts_with("stress_") || name == "von_mises_stress" => "Pa",
            _ => "unit not mapped",
        }
    }
}

#[derive(Debug, Clone)]
struct Array {
    components: usize,
    values: Vec<f64>,
    storage: &'static str,
}

/// Scalar display operation over the saved values; no response is recomputed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Magnitude,
    Real,
    Imaginary,
    Phase,
}
impl Mode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Magnitude => "Magnitude / original scalar",
            Self::Real => "Saved real part",
            Self::Imaginary => "Saved imaginary part",
            Self::Phase => "Instantaneous phase (peak)",
        }
    }
    pub fn next(self) -> Self {
        match self {
            Self::Magnitude => Self::Real,
            Self::Real => Self::Imaginary,
            Self::Imaginary => Self::Phase,
            Self::Phase => Self::Magnitude,
        }
    }
}

/// Validate complete affine P2 topology with original geometry and shared edge IDs.
///
/// Coordinates retain the original geometry-node prefix. Interpolation cells
/// use vertices followed by edges (01,12,20), with one globally owned DOF per
/// edge. The shared field kernel checks finite data, straight midpoint geometry,
/// nondegeneracy, complete node use and bounded storage before ownership checks.
///
/// # Errors
/// Rejects unsupported geometry, orphan nodes, invalid dimensions or IDs,
/// duplicate edge ownership and edge IDs that alias geometry nodes.
pub fn validate_quadratic(
    coordinates: &[[f64; 3]],
    cells: &[Vec<usize>],
    geometry_nodes: usize,
) -> Result<(), String> {
    if geometry_nodes == 0
        || geometry_nodes > coordinates.len()
        || cells
            .iter()
            .any(|c| c.len() != 6 || c[..3].iter().any(|&id| id >= geometry_nodes))
    {
        return Err("Original P2 geometry prefix differs from cell corners".into());
    }
    crate::field_peak::bound(
        2,
        cells,
        coordinates,
        &vec![[0.; 2]; coordinates.len()],
        crate::field_peak::Policy {
            max_subdivisions: 0,
            ..Default::default()
        },
    )
    .map_err(|e| e.to_string())?;
    let mut edges = BTreeMap::new();
    let mut owners = BTreeMap::new();
    for c in cells {
        for (mid, (a, b)) in [(0, 1), (1, 2), (2, 0)].into_iter().enumerate() {
            let edge = (c[a].min(c[b]), c[a].max(c[b]));
            let id = c[3 + mid];
            if id < geometry_nodes
                || edges.insert(edge, id).is_some_and(|old| old != id)
                || owners.insert(id, edge).is_some_and(|old| old != edge)
            {
                return Err("Original quadratic edge DOF ownership is inconsistent".into());
            }
        }
    }
    Ok(())
}

/// Original mesh and decoded numeric arrays; all scalar values retain stored precision.
#[derive(Debug, Clone)]
pub struct Frame {
    pub reference: FrameRef,
    pub metadata: serde_json::Value,
    pub fields: Vec<Field>,
    pub positions: Vec<[f64; 3]>,
    pub cells: Vec<Vec<u32>>,
    pub regions: Vec<i32>,
    pub region_names: BTreeMap<i32, String>,
    pub axisymmetric: bool,
    arrays: BTreeMap<(Association, String), Array>,
}

fn floats(buffer: IOBuffer) -> Result<(Vec<f64>, &'static str), String> {
    let (v, storage) = match buffer {
        IOBuffer::F32(v) => (v.into_iter().map(f64::from).collect(), "Float32"),
        IOBuffer::F64(v) => (v, "Float64"),
        _ => return Err("Original field requires floating-point storage".into()),
    };
    if v.iter()
        .any(|x| !x.is_finite() || x.abs() > f32::MAX as f64 / 10_000.)
    {
        return Err("Field contains nonfinite or unrenderable values".into());
    }
    Ok((v, storage))
}

impl Frame {
    /// Decode one inline native VTU and its convention-bearing original sidecar.
    ///
    /// # Errors
    /// Rejects external/compressed pieces, unsupported topology, mismatched field
    /// lengths, conflicting duplicates, invalid geometry and metadata/frequency drift.
    pub fn decode(reference: FrameRef, bytes: &[u8], sidecar: &[u8]) -> Result<Self, String> {
        if bytes.len() > MAX_VTU_BYTES || sidecar.len() > 1024 * 1024 {
            return Err(
                "Original field exceeds display byte budget; exports remain available".into(),
            );
        }
        let metadata: serde_json::Value =
            serde_json::from_slice(sidecar).map_err(|e| e.to_string())?;
        let c = &metadata["metadata"]["conventions"];
        if c["units"] != "Si"
            || c["harmonic_time"] != "ExpPositiveIomegaT"
            || c["phasor_amplitude"] != "Rms"
        {
            return Err("Original field phase/amplitude conventions unsupported".into());
        }
        let frequency = metadata["metadata"]["frequency_hz"].as_f64();
        if frequency.is_some_and(|v| !v.is_finite() || v <= 0.)
            || reference.frequency_hz.is_some_and(|f| Some(f) != frequency)
        {
            return Err("PVD and original field frequency differ".into());
        }
        let mut reader = Reader::from_reader(bytes);
        let mut pieces = 0;
        loop {
            match reader.read_event().map_err(|e| e.to_string())? {
                Event::Start(e) | Event::Empty(e) => {
                    if e.name().as_ref() == b"VTKFile" {
                        for a in e.attributes() {
                            let a = a.map_err(|e| e.to_string())?;
                            if a.key.as_ref() == b"compressor" {
                                return Err("Compressed native field preview is unsupported".into());
                            }
                        }
                    }
                    if e.name().as_ref() == b"Piece" {
                        pieces += 1;
                        for a in e.attributes() {
                            let a = a.map_err(|e| e.to_string())?;
                            let key = a.key.as_ref();
                            let value = a
                                .decode_and_unescape_value(reader.decoder())
                                .map_err(|e| e.to_string())?;
                            if key == b"Source" {
                                return Err("External field pieces are unsupported".into());
                            }
                            if key == b"NumberOfPoints" || key == b"NumberOfCells" {
                                let n = value.parse::<usize>().map_err(|e| e.to_string())?;
                                if n == 0 || n > MAX_NODES {
                                    return Err(
                                        "Original field topology exceeds display budget".into()
                                    );
                                }
                            }
                        }
                    }
                }
                Event::DocType(_) => return Err("VTU document types are unsupported".into()),
                Event::Eof => break,
                _ => {}
            }
        }
        if pieces != 1 {
            return Err("Exactly one inline native field piece is required".into());
        }
        let vtk = vtkio::Vtk::parse_xml(std::io::Cursor::new(bytes)).map_err(|e| e.to_string())?;
        let DataSet::UnstructuredGrid { mut pieces, .. } = vtk.data else {
            return Err("Native field is not an unstructured grid".into());
        };
        let Some(Piece::Inline(piece)) = pieces.pop() else {
            return Err("Native field piece is not inline".into());
        };
        let (coordinates, _) = floats(piece.points)?;
        if coordinates.len() % 3 != 0 || coordinates.is_empty() || coordinates.len() / 3 > MAX_NODES
        {
            return Err("Invalid original field positions".into());
        }
        let positions = coordinates
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| [p[0], p[1], p[2]])
            .collect::<Vec<_>>();
        let VertexNumbers::XML {
            connectivity,
            offsets,
        } = piece.cells.cell_verts
        else {
            return Err("Native XML connectivity missing".into());
        };
        if offsets.len() != piece.cells.types.len() || offsets.len() > MAX_CELLS {
            return Err("Original field cell offsets differ".into());
        }
        let mut start = 0;
        let mut cells = Vec::new();
        for (end, kind) in offsets.into_iter().zip(piece.cells.types) {
            let end = usize::try_from(end).map_err(|e| e.to_string())?;
            let count=match kind {CellType::Triangle=>3,CellType::QuadraticTriangle=>6,CellType::Tetra=>4,_=>return Err("Original topology is not a supported triangle/tetrahedron; exports remain available".into())};
            if end < start || end > connectivity.len() || end - start != count {
                return Err("Invalid original connectivity span".into());
            }
            let ids = connectivity[start..end]
                .iter()
                .map(|&n| {
                    if n >= positions.len() as u64 {
                        return Err("Original cell index out of bounds".into());
                    }
                    u32::try_from(n).map_err(|e| e.to_string())
                })
                .collect::<Result<Vec<_>, String>>()?;
            if ids.iter().collect::<BTreeSet<_>>().len() != count {
                return Err("Original field contains repeated cell vertices".into());
            }
            cells.push(ids);
            start = end;
        }
        if start != connectivity.len() {
            return Err("Unused native connectivity values".into());
        }
        for cell in &cells {
            let a = positions[cell[0] as usize];
            let b = positions[cell[1] as usize];
            let c = positions[cell[2] as usize];
            let u = std::array::from_fn::<_, 3, _>(|i| b[i] - a[i]);
            let v = std::array::from_fn::<_, 3, _>(|i| c[i] - a[i]);
            let cross = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            let measure = if cell.len() != 4 {
                cross.iter().map(|v| v * v).sum::<f64>()
            } else {
                let d = positions[cell[3] as usize];
                cross
                    .iter()
                    .enumerate()
                    .map(|(i, v)| v * (d[i] - a[i]))
                    .sum::<f64>()
                    .abs()
            };
            if !measure.is_finite() || measure <= 0. {
                return Err("Degenerate original field cell".into());
            }
        }
        let mut arrays = BTreeMap::new();
        for (association, attributes, tuples) in [
            (Association::Point, piece.data.point, positions.len()),
            (Association::Cell, piece.data.cell, cells.len()),
        ] {
            for attribute in attributes {
                let Attribute::DataArray(array) = attribute else {
                    return Err("Legacy field arrays are unsupported".into());
                };
                let components = array.num_comp();
                let (values, storage) = floats(array.data)?;
                if ![1, 3].contains(&components) || values.len() != tuples * components {
                    return Err("Original field association/component count differs".into());
                }
                let key = (association, array.name);
                let next = Array {
                    components,
                    values,
                    storage,
                };
                if let Some(previous) = arrays.get(&key) {
                    let previous: &Array = previous;
                    if previous.components != next.components
                        || previous.values != next.values
                        || previous.storage != next.storage
                    {
                        return Err("Conflicting duplicate native field array".into());
                    }
                } else {
                    arrays.insert(key, next);
                }
            }
        }
        let markers = arrays
            .get(&(Association::Cell, "region_marker".into()))
            .ok_or("Original region markers missing")?;
        if markers.components != 1 || markers.values.len() != cells.len() {
            return Err("Original region markers are not one scalar per cell".into());
        }
        let regions = markers
            .values
            .iter()
            .map(|&v| {
                if v.fract() != 0. || v < i32::MIN as f64 || v > i32::MAX as f64 {
                    return Err("Invalid original region marker".into());
                }
                Ok(v as i32)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut fields = Vec::<Field>::new();
        for value in metadata["fields"]
            .as_array()
            .ok_or("Original field declarations missing")?
        {
            let field: Field = serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
            if ![
                "real_scalar",
                "real_vector",
                "complex_scalar",
                "complex_vector",
            ]
            .contains(&field.value_kind.as_str())
            {
                return Err("Unknown original field value kind".into());
            }
            for suffix in if field.complex() {
                &["_real", "_imag", "_magnitude"][..]
            } else {
                &[""][..]
            } {
                let a = arrays
                    .get(&(field.association, format!("{}{suffix}", field.name)))
                    .ok_or("Declared original field array missing")?;
                let n = if field.vector() && *suffix != "_magnitude" {
                    3
                } else {
                    1
                };
                if a.components != n {
                    return Err("Declared original field components differ".into());
                }
            }
            if !fields.contains(&field) {
                fields.push(field);
            }
        }
        if fields.is_empty() {
            return Err("Original field declarations are empty".into());
        }
        let mut region_names = BTreeMap::new();
        for group in metadata["physical_groups"]
            .as_array()
            .ok_or("Original physical groups missing")?
        {
            if group["dimension"].as_u64().is_some_and(|v| v >= 2) {
                let id = i32::try_from(group["tag"].as_i64().ok_or("Physical group tag missing")?)
                    .map_err(|e| e.to_string())?;
                region_names.insert(
                    id,
                    group["name"]
                        .as_str()
                        .ok_or("Physical group name missing")?
                        .into(),
                );
            }
        }
        if regions.iter().any(|r| !region_names.contains_key(r)) {
            return Err("Original cell region lacks a physical-group name".into());
        }
        let coordinate_system = metadata
            .get("coordinate_system")
            .filter(|value| !value.is_null())
            .map(|value| {
                serde_json::from_value::<CoordinateSystem>(value.clone()).map_err(|e| e.to_string())
            })
            .transpose()?;
        // Early spatial-reference solids stored (r,z,0) vectors under an
        // (r,theta,z) declaration. Keep their scalar pressure collections usable,
        // but never animate or label those known incorrect vector originals.
        if reference.name.starts_with("spatial-")
            && fields
                .iter()
                .any(|field| field.name == "displacement" && field.vector())
            && coordinate_system != Some(CoordinateSystem::AxisymmetricRz)
        {
            return Err("Legacy spatial solid vectors have incorrect component order (r,z,0). Rerun the spatial companion with the corrected exporter; original equations and pressure exports remain available.".into());
        }
        let axisymmetric = match coordinate_system {
            Some(CoordinateSystem::AxisymmetricRz) => true,
            Some(CoordinateSystem::CartesianXyz) => false,
            None => {
                metadata["metadata"]["sector_angle_degrees"].is_null()
                    && ["study_name", "reference_case"].iter().any(|key| {
                        metadata["metadata"][key]
                            .as_str()
                            .is_some_and(|v| v.to_ascii_lowercase().contains("axisymmetric"))
                    })
            }
        };
        if axisymmetric
            && (!metadata["metadata"]["sector_angle_degrees"].is_null()
                || !cells.iter().all(|c| matches!(c.len(), 3 | 6))
                || !positions.iter().all(|p| p[0] >= 0. && p[2] == 0.))
        {
            return Err("Declared axisymmetric original is not a planar triangle mesh".into());
        }
        let quadratic = cells.iter().any(|c| c.len() == 6);
        if quadratic || !metadata["interpolation"].is_null() {
            let info = &metadata["interpolation"];
            let geometry = info["geometry_nodes"]
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or("Original P2 geometry-node count missing")?;
            if !quadratic
                || !axisymmetric
                || geometry == 0
                || geometry > positions.len()
                || info.as_object().is_none_or(|m| m.len() != 5)
                || info["degree"] != 2
                || info["basis"] != "lagrange_triangle_01_12_20"
                || info["interpolation_nodes"] != positions.len()
                || info["cells"] != cells.len()
                || cells
                    .iter()
                    .any(|c| c.len() != 6 || c[..3].iter().any(|&i| i as usize >= geometry))
            {
                return Err(
                    "Original quadratic interpolation declaration differs from VTU topology".into(),
                );
            }
            let topology = cells
                .iter()
                .map(|c| c.iter().map(|&n| n as usize).collect())
                .collect::<Vec<Vec<usize>>>();
            validate_quadratic(&positions, &topology, geometry)?;
        }
        Ok(Self {
            reference: FrameRef {
                name: reference.name,
                frequency_hz: frequency,
            },
            metadata,
            fields,
            positions,
            cells,
            regions,
            region_names,
            axisymmetric,
            arrays,
        })
    }

    pub fn retained_bytes(&self) -> usize {
        self.positions.len() * 24
            + self.cells.iter().map(|c| c.len() * 4 + 24).sum::<usize>()
            + self
                .arrays
                .values()
                .map(|a| a.values.len() * 8)
                .sum::<usize>()
    }
    pub fn storage(&self, field: usize) -> &'static str {
        let f = &self.fields[field];
        let suffix = if f.complex() { "_real" } else { "" };
        self.arrays[&(f.association, format!("{}{suffix}", f.name))].storage
    }
    pub fn display_position(&self, node: usize) -> [f64; 3] {
        let p = self.positions[node];
        if self.axisymmetric {
            [p[0], 0., p[1]]
        } else {
            p
        }
    }

    /// Project original complex values using RMS exp(+iωt), retaining stored arrays.
    ///
    /// `component=None` selects vector norm or the stored magnitude. Phase uses
    /// sqrt(2) Re(P exp(i phase)). Nonlinear von-Mises diagnostics are not animated.
    ///
    /// # Errors
    /// Rejects unknown fields, invalid components/phases and unsupported projections.
    pub fn values(
        &self,
        field: usize,
        mode: Mode,
        component: Option<usize>,
        phase: f64,
    ) -> Result<Vec<f64>, String> {
        let f = self.fields.get(field).ok_or("Field index unavailable")?;
        if !phase.is_finite()
            || component.is_some_and(|c| c >= 3)
            || (!f.vector() && component.is_some())
        {
            return Err("Invalid native field component or phase".into());
        }
        if !f.complex() && mode != Mode::Magnitude || mode == Mode::Phase && !f.harmonic() {
            return Err("Original field does not support this harmonic projection".into());
        }
        let array = |suffix: &str| &self.arrays[&(f.association, format!("{}{suffix}", f.name))];
        if f.complex() && mode == Mode::Magnitude && component.is_none() {
            return Ok(array("_magnitude").values.clone());
        }
        let real = array(if f.complex() { "_real" } else { "" });
        let imaginary = f.complex().then(|| array("_imag"));
        let phase = phase.to_radians();
        let mut result = Vec::with_capacity(real.values.len() / real.components);
        for tuple in 0..real.values.len() / real.components {
            let mut v = [0.; 3];
            for (c, target) in v.iter_mut().enumerate().take(real.components) {
                let a = real.values[tuple * real.components + c];
                let b = imaginary.map_or(0., |a| a.values[tuple * real.components + c]);
                *target = match mode {
                    Mode::Magnitude => {
                        if f.complex() {
                            a.hypot(b)
                        } else {
                            a
                        }
                    }
                    Mode::Real => a,
                    Mode::Imaginary => b,
                    Mode::Phase => std::f64::consts::SQRT_2 * (a * phase.cos() - b * phase.sin()),
                };
            }
            result.push(if real.components == 1 {
                v[0]
            } else if let Some(c) = component {
                v[c]
            } else {
                v.iter().map(|v| v * v).sum::<f64>().sqrt()
            });
        }
        Ok(result)
    }

    /// Evaluate original triangular point fields before nonlinear display projection.
    ///
    /// P2 uses all six Lagrange coefficients, including signed vertex weights.
    /// Complex components are interpolated before magnitude, norm or phase;
    /// interpolating saved nodal magnitudes would be a different field.
    /// Cell-associated fields remain constant over their original owner.
    ///
    /// # Errors
    /// Rejects unavailable fields/cells, invalid barycentric coordinates, invalid
    /// phase/component controls and unsupported original tetrahedral point sampling.
    pub fn triangle_value(
        &self,
        field: usize,
        mode: Mode,
        component: Option<usize>,
        phase: f64,
        cell: usize,
        barycentric: [f64; 3],
    ) -> Result<f64, String> {
        let f = self.fields.get(field).ok_or("Field index unavailable")?;
        let ids = self.cells.get(cell).ok_or("Original cell unavailable")?;
        if !matches!(ids.len(), 3 | 6)
            || !phase.is_finite()
            || barycentric
                .iter()
                .any(|x| !x.is_finite() || *x < 0. || *x > 1.)
            || (barycentric.iter().sum::<f64>() - 1.).abs() > 16. * f64::EPSILON
            || component.is_some_and(|c| c >= 3)
            || (!f.vector() && component.is_some())
            || (!f.complex() && mode != Mode::Magnitude)
            || (mode == Mode::Phase && !f.harmonic())
        {
            return Err("Invalid original triangular field sample".into());
        }
        let b = barycentric;
        let weights = if ids.len() == 3 {
            [b[0], b[1], b[2], 0., 0., 0.]
        } else {
            [
                b[0] * (2. * b[0] - 1.),
                b[1] * (2. * b[1] - 1.),
                b[2] * (2. * b[2] - 1.),
                4. * b[0] * b[1],
                4. * b[1] * b[2],
                4. * b[2] * b[0],
            ]
        };
        let real = &self.arrays[&(
            f.association,
            format!("{}{}", f.name, if f.complex() { "_real" } else { "" }),
        )];
        let imag = f
            .complex()
            .then(|| &self.arrays[&(f.association, format!("{}_imag", f.name))]);
        let reduce = |array: &Array, c: usize| {
            if f.association == Association::Cell {
                array.values[cell * array.components + c]
            } else {
                ids.iter()
                    .zip(weights)
                    .map(|(&id, w)| w * array.values[id as usize * array.components + c])
                    .sum::<f64>()
            }
        };
        let angle = phase.to_radians();
        let mut vector = [0.; 3];
        for (c, target) in vector.iter_mut().enumerate().take(real.components) {
            let a = reduce(real, c);
            let b = imag.map_or(0., |v| reduce(v, c));
            *target = match mode {
                Mode::Magnitude => {
                    if f.complex() {
                        a.hypot(b)
                    } else {
                        a
                    }
                }
                Mode::Real => a,
                Mode::Imaginary => b,
                Mode::Phase => std::f64::consts::SQRT_2 * (a * angle.cos() - b * angle.sin()),
            };
        }
        let result = if real.components == 1 {
            vector[0]
        } else if let Some(c) = component {
            vector[c]
        } else {
            vector[0].hypot(vector[1]).hypot(vector[2])
        };
        if result.is_finite() {
            Ok(result)
        } else {
            Err("Original triangular field sample overflow".into())
        }
    }

    // Bernstein convex-hull color envelope, evaluated from original components.
    // This ordinary-f64 display range is not the certified operating bound API.
    fn quadratic_range(
        &self,
        field: usize,
        mode: Mode,
        component: Option<usize>,
        cell: usize,
    ) -> Result<[f64; 2], String> {
        let f = &self.fields[field];
        if f.association == Association::Cell {
            let v = self.values(
                field,
                if mode == Mode::Phase {
                    Mode::Magnitude
                } else {
                    mode
                },
                component,
                0.,
            )?[cell];
            return Ok([v, v]);
        }
        let ids = &self.cells[cell];
        let real = &self.arrays[&(
            f.association,
            format!("{}{}", f.name, if f.complex() { "_real" } else { "" }),
        )];
        let imag = f
            .complex()
            .then(|| &self.arrays[&(f.association, format!("{}_imag", f.name))]);
        if component.is_some_and(|c| c >= real.components) {
            return Err("Invalid field component".into());
        }
        let control = |array: &Array, i: usize, c: usize| {
            let at = |j: usize| array.values[ids[j] as usize * array.components + c];
            if i < 3 {
                at(i)
            } else {
                let (a, b) = [(0, 1), (1, 2), (2, 0)][i - 3];
                2. * at(i) - 0.5 * (at(a) + at(b))
            }
        };
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        for i in 0..6 {
            let channels = component.map_or(0..real.components, |c| c..c + 1);
            let nonlinear = (mode == Mode::Magnitude && f.complex()) || mode == Mode::Phase;
            let vector = component.is_none() && real.components > 1;
            let mut norm = 0_f64;
            for c in channels {
                let a = control(real, i, c);
                let b = imag.map_or(0., |array| control(array, i, c));
                if nonlinear {
                    norm = norm.hypot(a).hypot(b);
                } else {
                    let v = if mode == Mode::Imaginary { b } else { a };
                    if vector {
                        norm = norm.hypot(v);
                    } else {
                        low = low.min(v);
                        high = high.max(v);
                    }
                }
            }
            if nonlinear || vector {
                low = 0.;
                high = high.max(norm);
            }
        }
        if low.is_finite() && high.is_finite() {
            Ok([low, high])
        } else {
            Err("Quadratic color range overflow".into())
        }
    }

    /// Exclude inactive-domain placeholders and optional mathematical PML cells.
    pub fn visible_cells(
        &self,
        field: usize,
        include_pml: bool,
        region: Option<i32>,
    ) -> Vec<usize> {
        let f = &self.fields[field];
        let combined = self.reference.name.starts_with("distributed-coupled-")
            || self.reference.name.starts_with("compact-baseline-");
        self.regions
            .iter()
            .enumerate()
            .filter_map(|(i, &r)| {
                if region.is_some_and(|v| v != r)
                    || (!include_pml && self.region_names[&r].to_ascii_lowercase().contains("pml"))
                {
                    return None;
                }
                if combined {
                    let acoustic =
                        f.name.starts_with("acoustic_") || f.name == "sound_pressure_level_db";
                    let moving = f.name == "displacement"
                        || f.name == "velocity"
                        || f.name.starts_with("stress_")
                        || f.name == "von_mises_stress";
                    let magnetic = f.name.starts_with("magnetic_")
                        || [
                            "relative_permeability",
                            "conductivity_s_per_m",
                            "source_current_density",
                            "lorentz_force_density",
                        ]
                        .contains(&f.name.as_str());
                    if acoustic && r != 30
                        || moving && !(20..=24).contains(&r)
                        || magnetic && !(10..=15).contains(&r)
                    {
                        return None;
                    }
                }
                Some(i)
            })
            .collect()
    }
}

/// One prepared collection with bounded retained decoded data.
#[derive(Debug)]
pub struct Series {
    pub entry: Entry,
    pub frames: Vec<Frame>,
}
impl Series {
    /// Decode every original frame before computing shared color bounds.
    ///
    /// # Errors
    /// Rejects changed declarations/coordinates conventions or aggregate display overflow.
    pub fn load(
        entry: Entry,
        mut read: impl FnMut(&str, usize) -> Result<Vec<u8>, String>,
    ) -> Result<Self, String> {
        let mut frames = Vec::<Frame>::new();
        let mut bytes = 0;
        for reference in &entry.frames {
            let frame = Frame::decode(
                reference.clone(),
                &read(&reference.name, MAX_VTU_BYTES)?,
                &read(&format!("{}.json", reference.name), 1024 * 1024)?,
            )?;
            bytes += frame.retained_bytes();
            if bytes > MAX_SERIES_BYTES {
                return Err("Decoded collection exceeds the 128 MiB display budget; original export remains available".into());
            }
            if frames.first().is_some_and(|first| {
                first.fields != frame.fields
                    || first.axisymmetric != frame.axisymmetric
                    || first.region_names != frame.region_names
            }) {
                return Err(
                    "Original collection changes field/region declarations across frames".into(),
                );
            }
            frames.push(frame);
        }
        Ok(Self { entry, frames })
    }

    /// Fixed bounds over all original frequencies and phases, before region selection.
    ///
    /// # Errors
    /// Rejects empty physical fields or unsupported scalar projections.
    pub fn range(
        &self,
        field: usize,
        mode: Mode,
        component: Option<usize>,
        include_pml: bool,
    ) -> Result<[f64; 2], String> {
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        for frame in &self.frames {
            if frame.cells.iter().any(|c| c.len() == 6) {
                // Validate controls once, then bound original components rather
                // than interpolating nodal magnitudes or clipping interior peaks.
                frame.values(field, mode, component, 0.)?;
                for cell in frame.visible_cells(field, include_pml, None) {
                    let [a, b] = frame.quadratic_range(field, mode, component, cell)?;
                    low = low.min(a);
                    high = high.max(b);
                }
                continue;
            }
            let values = if mode == Mode::Phase {
                let spec = frame.fields.get(field).ok_or("Field index unavailable")?;
                if !spec.harmonic() {
                    return Err("Original field does not support phase playback".into());
                }
                // Bound phase from the retained real/imaginary samples, rather
                // than a separately rounded exported magnitude array.
                let real = &frame.arrays[&(spec.association, format!("{}_real", spec.name))];
                let imaginary = &frame.arrays[&(spec.association, format!("{}_imag", spec.name))];
                if component.is_some_and(|c| c >= real.components) {
                    return Err("Invalid phase component".into());
                }
                (0..real.values.len() / real.components)
                    .map(|i| {
                        let indices = component.map_or(0..real.components, |c| c..c + 1);
                        indices
                            .map(|c| {
                                real.values[i * real.components + c]
                                    .hypot(imaginary.values[i * real.components + c])
                                    .powi(2)
                            })
                            .sum::<f64>()
                            .sqrt()
                    })
                    .collect()
            } else {
                frame.values(field, mode, component, 0.)?
            };
            let cells = frame.visible_cells(field, include_pml, None);
            let indices = if frame.fields[field].association == Association::Cell {
                cells.into_iter().collect::<BTreeSet<_>>()
            } else {
                cells
                    .iter()
                    .flat_map(|&c| frame.cells[c].iter().map(|&n| n as usize))
                    .collect()
            };
            for i in indices {
                let value = values[i];
                low = low.min(value);
                high = high.max(value);
            }
        }
        if !low.is_finite() || !high.is_finite() {
            return Err("No original values in the selected physical domain".into());
        }
        if mode == Mode::Phase {
            let peak = std::f64::consts::SQRT_2 * low.abs().max(high.abs());
            Ok([
                if component.is_some() || !self.frames[0].fields[field].vector() {
                    -peak
                } else {
                    0.
                },
                peak,
            ])
        } else {
            Ok([low, high])
        }
    }
}
