//! Frozen Studio Product BEM adapter using the original native public APIs.

// Rust guideline compliant 2026-10-09

use crate::model::LoudspeakerModel;
use crate::simulation::{
    SimulationControl, SolverConfig, run_field_map, run_simulation_with_control,
};
use sha2::{Digest, Sha256};
use sonium_speaker_contract::studio_bem::{Encoding, FieldMap, Request, Run};
use std::path::{Path, PathBuf};

fn read(path: &Path, limit: usize) -> Result<String, String> {
    use std::io::Read;
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let metadata = file.metadata().map_err(|e| e.to_string())?;
    if !metadata.is_file() || metadata.len() > limit as u64 {
        return Err("Studio input must be a bounded regular UTF-8 file".into());
    }
    let mut source = String::new();
    file.take(limit as u64 + 1)
        .read_to_string(&mut source)
        .map_err(|e| e.to_string())?;
    if source.len() > limit {
        return Err("Studio input exceeds byte limit".into());
    }
    Ok(source)
}

/// Freeze assets relative to the original config, preserving symlink resolution.
///
/// # Errors
/// Rejects unsupported intent, missing assets, invalid models and oversized sources.
pub fn freeze(path: &Path) -> Result<Request, String> {
    let config_path = path.canonicalize().map_err(|e| e.to_string())?;
    let source = read(
        &config_path,
        sonium_speaker_contract::studio_config::MAX_CONFIG_BYTES,
    )?;
    let config = sonium_speaker_contract::studio_config::Config::parse(&source)?;
    let settings: sonium_speaker_contract::studio_bem::Settings =
        serde_json::from_value(config.effective["product_bem"].clone())
            .map_err(|e| e.to_string())?;
    let expanded = if settings.model_path == "~" || settings.model_path.starts_with("~/") {
        let home = std::env::var_os("HOME").ok_or("Cannot expand Studio model home directory")?;
        PathBuf::from(home).join(settings.model_path.strip_prefix("~/").unwrap_or(""))
    } else if settings.model_path.starts_with('~') {
        return Err(
            "Named-user home expansion is unsupported; supply the explicit original model path"
                .into(),
        );
    } else {
        PathBuf::from(&settings.model_path)
    };
    let model_path = config_path
        .parent()
        .ok_or("Original config directory missing")?
        .join(expanded)
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let model_source = read(
        &model_path,
        sonium_speaker_contract::studio_bem::MAX_MODEL_BYTES,
    )?;
    let path_text = |p: &Path| {
        p.to_str()
            .map(str::to_owned)
            .ok_or("Studio source path must be UTF-8")
    };
    let request = Request {
        schema_version: 1,
        source_json: source,
        config_source_path: path_text(&config_path)?,
        model_source_path: path_text(&model_path)?,
        model_encoding: if model_path
            .extension()
            .and_then(|v| v.to_str())
            .is_some_and(|s| s.eq_ignore_ascii_case("mlg"))
        {
            Encoding::Mlg
        } else {
            Encoding::Json
        },
        model_sha256: format!("{:x}", Sha256::digest(model_source.as_bytes())),
        model_source,
    };
    prepare(&request)?;
    Ok(request)
}

/// Resolve the original model and exact exposed solver overrides without solving.
///
/// # Errors
/// Returns frozen-source, original parsing or physical validation errors.
pub fn prepare(request: &Request) -> Result<(LoudspeakerModel, SolverConfig, [f64; 3]), String> {
    let settings = request.settings()?;
    let mut model: LoudspeakerModel = match request.model_encoding {
        Encoding::Mlg => {
            crate::mlg_loader::load_model(&request.model_source, &request.model_source_path)
                .map_err(|e| e.to_string())?
        }
        Encoding::Json => serde_json::from_str(&request.model_source).map_err(|e| e.to_string())?,
    };
    model.simulation.freq_start = settings.frequency_start_hz;
    model.simulation.freq_end = settings.frequency_end_hz;
    model.simulation.freq_points = settings.frequency_points;
    model.simulation.max_mesh_frequency = Some(settings.frequency_end_hz);
    model.validate()?;
    let solver = SolverConfig {
        tolerance: settings.solver.tolerance,
        max_iterations: settings.solver.max_iterations,
        hmatrix_threshold: settings.solver.hmatrix_threshold,
        parallel_frequency_sweep: settings.solver.parallel_frequency_sweep,
        max_frequency_lanes: settings.solver.max_frequency_lanes,
        ..Default::default()
    };
    let center = model.baffle_center();
    let axis = model.acoustic_axis();
    let point = std::array::from_fn(|i| center[i] + axis[i] * settings.evaluation_distance_m);
    Ok((model, solver, point))
}

/// Prepare the original model surface with distinct native region identities.
///
/// # Errors
/// Rejects invalid frozen inputs or geometry exceeding the native preview budget.
pub fn preview(
    request: &Request,
    study_id: &str,
) -> Result<sonium_speaker_contract::geometry_preview::GeometryPreview, String> {
    use crate::mesh_gen::{MeshRegion, generate_loudspeaker_mesh};
    use sonium_speaker_contract::{
        geometry_preview::{GeometryPreview, PreviewPart},
        radiation_result::RadiationGeometry,
    };
    let (model, _, _) = prepare(request)?;
    let mesh = generate_loudspeaker_mesh(&model);
    if mesh.triangles.len() > 20_000 {
        return Err("Studio mesh exceeds native preview triangle budget".into());
    }
    let mut regions = Vec::new();
    let mut parts = Vec::new();
    let mut part_index = Vec::new();
    let mut source_index = Vec::new();
    for region in mesh.region {
        let index = if let Some(i) = regions.iter().position(|r| *r == region) {
            i
        } else {
            let (id, label, kind) = match region {
                MeshRegion::CabinetWall => ("cabinet".into(), "Cabinet walls".into(), "cabinet"),
                MeshRegion::WooferAperture => ("driver-0".into(), "Woofer".into(), "driver"),
                MeshRegion::TweeterAperture => ("driver-1".into(), "Tweeter".into(), "driver"),
                MeshRegion::DriverAperture(i) => {
                    (format!("driver-{i}"), format!("Driver {i}"), "driver")
                }
                MeshRegion::PortAperture => ("port".into(), "Port aperture".into(), "port"),
                MeshRegion::Waveguide => ("waveguide".into(), "Waveguide".into(), "waveguide"),
            };
            regions.push(region);
            parts.push(PreviewPart {
                id: format!("studio/{id}"),
                label,
                kind: kind.into(),
            });
            regions.len() - 1
        };
        part_index.push(index);
        source_index.push(match region {
            MeshRegion::WooferAperture
            | MeshRegion::TweeterAperture
            | MeshRegion::DriverAperture(_)
            | MeshRegion::PortAperture => Some(index),
            _ => None,
        });
    }
    let preview=GeometryPreview{interior_fluid:false,schema_version:1,input_hash:"0".repeat(64),model:"Original frozen Studio Product BEM surface".into(),requested_study_id:study_id.into(),prepared_study_id:study_id.into(),geometry:RadiationGeometry{nodes_m:mesh.nodes,triangles:mesh.triangles,source_index},part_index,parts,product_from_mesh_offset_m:None,mesh_frequency_hz:Some(request.settings()?.frequency_end_hz),assumptions:vec!["Exact original model surface; named regions retain additional drivers, waveguide and port. Preview is not a mesh-convergence or measurement qualification.".into()]};
    preview.inspect()?;
    Ok(preview)
}

/// Execute original Studio observables with explicit phase units and map exclusions.
///
/// # Errors
/// Returns original numerical gates, cancellation or observable validation errors.
pub fn execute(
    request: &Request,
    document_sha256: &str,
    study_id: &str,
    control: Option<&SimulationControl>,
) -> Result<Run, String> {
    let (model, solver, point) = prepare(request)?;
    let check = || control.map_or(Ok(()), |c| c.check().map_err(|e| e.to_string()));
    check()?;
    let result = run_simulation_with_control(&model, &[point], &solver, control)
        .map_err(|e| e.to_string())?;
    check()?;
    let (spinorama, spinorama_unavailable) = match crate::cea2034_output::compute_spinorama_metrics(
        &result,
    ) {
        Ok(s) => (
            Some(
                serde_json::json!({"on_axis":s.on_axis,"listening_window":s.listening_window,"early_reflections":s.early_reflections,"sound_power":s.sound_power,"predicted_in_room":s.pir,"preference_score":s.preference_score}),
            ),
            None,
        ),
        Err(e) => (None, Some(e)),
    };
    let settings = request.settings()?;
    let field_map = if let Some(frequency) = settings.field_map_frequency_hz {
        if let Some(c) = control {
            c.reserve_frequency_evaluations(1);
            c.start_frequency(frequency);
        }
        // Preserve the original separate prescribed-BC/default-solver map. Its
        // public API has no cooperative cancellation inside this one solve.
        let map = run_field_map(
            &model,
            frequency,
            settings.field_map_extent_m,
            settings.field_map_resolution_m,
        )
        .map_err(|e| e.to_string())?;
        check()?;
        if map.spl.iter().any(|x| x.is_infinite()) {
            return Err("Studio field map contains infinite SPL".into());
        }
        if let Some(c) = control {
            c.complete_frequency(frequency);
        }
        Some(FieldMap{frequency_hz:map.freq,shape:[map.grid_dims.1,map.grid_dims.0],points_m:map.points,spl_db:map.spl.into_iter().map(|x|(!x.is_nan()).then_some(x)).collect(),scope:"Original Studio separate field map: native default solver and prescribed boundary velocities; not the loaded sweep state. Cancellation checked before/after; supervisor may terminate the worker.".into()})
    } else {
        None
    };
    let n = result.frequencies.len();
    let output=Run{schema_version:1,canonical_document_sha256:document_sha256.into(),study_id:study_id.into(),request_sha256:request.sha256()?,resolved_model_json:serde_json::to_string_pretty(&model).map_err(|e|e.to_string())?,frequencies_hz:result.frequencies.clone(),evaluation_points_m:vec![point],response_spl_db:(0..n).map(|i|result.spl[[i,0]]).collect(),phase_radians:(0..n).map(|i|result.phase[[i,0]]).collect(),complex_pressure_peak_pa:(0..n).map(|i|{let p=result.complex_pressure[[i,0]];[p.re,p.im]}).collect(),driver_impedance_ohm:result.driver_electrical_impedances_ohm.iter().map(|row|row.iter().map(|z|z.map(|z|[z.re,z.im])).collect()).collect(),driver_velocity_peak_m_per_s:result.driver_velocities_bem.iter().map(|row|row.iter().map(|z|[z.re,z.im]).collect()).collect(),spinorama,spinorama_unavailable,field_map,native_provenance:serde_json::to_value(result.provenance).map_err(|e|e.to_string())?,scope:"Original local Studio Product BEM; peak exp(-iωt) pressure. Phase is radians (legacy Studio incorrectly labelled these values degrees). One receiver cannot qualify CTA-2034 or measured L150 parity; all driver outputs preserve native source order.".into()};
    output.validate(request)?;
    Ok(output)
}
