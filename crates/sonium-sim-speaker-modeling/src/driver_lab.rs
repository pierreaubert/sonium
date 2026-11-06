//! Native Driver Lab models shared by the original app and Workbench.
//!
//! Preserves the original rigid-piston/enclosure, nonlinear transient and
//! steady-state thermal algorithms and their explicit preset provenance.

// Rust guideline compliant 2026-02-21

use sonium_speaker_contract::lab::{
    Curve, Frame, Mesh, Metric, Project, ResultData, Series, Surface,
};
use std::error::Error;

pub(crate) fn result(p: &Project, provenance: &str) -> ResultData {
    ResultData {
        schema_version: 1,
        physics_revision: 1,
        project: p.clone(),
        actual_backend: "cpu".into(),
        precision: "f64".into(),
        provenance: provenance.into(),
        elapsed_s: 0.0,
        frames: vec![Frame {
            label: "Static result".into(),
            value: 0.0,
            unit: "".into(),
        }],
        surfaces: Vec::new(),
        curves: Vec::new(),
        metrics: Vec::new(),
        diagnostics: serde_json::json!({}),
    }
}
pub(crate) fn curve(
    title: &str,
    xlabel: &str,
    ylabel: &str,
    x: Vec<f64>,
    series: Vec<(&str, Vec<f64>)>,
    log: bool,
) -> Curve {
    Curve {
        title: title.into(),
        x_label: xlabel.into(),
        y_label: ylabel.into(),
        x,
        log_x: log,
        series: series
            .into_iter()
            .map(|(name, values)| Series {
                name: name.into(),
                values,
            })
            .collect(),
    }
}
pub(crate) fn metric(label: &str, value: f64, unit: &str) -> Metric {
    Metric {
        label: label.into(),
        value,
        unit: unit.into(),
    }
}

/// Original native Driver Lab display tessellation, shared by geometry and results.
const PISTON_SEGMENTS: usize = 64;

/// Builds the original rigid-piston display mesh without solving a response.
///
/// # Errors
/// Rejects invalid original Driver Lab settings or missing radius parameters.
pub fn rigid_piston_mesh(p: &Project) -> Result<Mesh, String> {
    sonium_speaker_contract::driver_lab::validate(p)?;
    let radius = p.number("radius")?;
    let mut positions = vec![[0., 0., 0.]];
    positions.extend((0..PISTON_SEGMENTS).map(|i| {
        let t = std::f64::consts::TAU * i as f64 / PISTON_SEGMENTS as f64;
        [radius * t.cos(), radius * t.sin(), 0.]
    }));
    let triangles = (0..PISTON_SEGMENTS)
        .map(|i| [0, (i + 1) as u32, ((i + 1) % PISTON_SEGMENTS + 1) as u32])
        .collect();
    Ok(Mesh {
        positions,
        triangles,
    })
}

#[cfg(test)]
mod mesh_tests {
    use super::*;

    #[test]
    fn rigid_display_surface_approximates_the_declared_disk_with_outward_winding() {
        let mut project = sonium_speaker_contract::driver_lab::catalog().project(0);
        for radius in [0.01, 0.065, 0.15] {
            project
                .parameters
                .insert("radius".into(), radius.to_string());
            let mesh = rigid_piston_mesh(&project).unwrap();
            let mut area = 0.;
            let mut moment = [0.; 2];
            for triangle in &mesh.triangles {
                let [a, b, c] = triangle.map(|i| mesh.positions[i as usize]);
                assert_eq!([a[2], b[2], c[2]], [0.; 3]);
                let signed_area =
                    0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
                assert!(signed_area > 0.);
                area += signed_area;
                for axis in 0..2 {
                    moment[axis] += signed_area * (a[axis] + b[axis] + c[axis]) / 3.;
                }
            }
            let disk_area = std::f64::consts::PI * radius * radius;
            assert!(area <= disk_area && (disk_area - area) / disk_area < 0.002);
            assert!(moment.iter().all(|v| v.abs() < disk_area * radius * 1e-14));
            assert!(
                mesh.positions
                    .iter()
                    .all(|p| p[0].hypot(p[1]) <= radius * (1. + 1e-14))
            );
        }
        for radius in ["0", "NaN", "0.151"] {
            project.parameters.insert("radius".into(), radius.into());
            assert!(rigid_piston_mesh(&project).is_err());
        }
    }
}

/// Runs the original Driver Lab model with its original result envelope.
///
/// # Errors
/// Rejects invalid original settings, failed native solves and invalid results.
pub fn execute(p: &Project) -> Result<ResultData, String> {
    sonium_speaker_contract::driver_lab::validate(p)?;
    // A private pool honors the imported CPU budget without changing process globals.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(p.cpu_threads)
        .build()
        .map_err(|e| e.to_string())?;
    pool.install(|| execute_inner(p).map_err(|e| e.to_string()))
}

fn execute_inner(p: &Project) -> Result<ResultData, Box<dyn Error>> {
    sonium_speaker_contract::driver_lab::validate(p)?;
    if p.study == "dual_coil" {
        return crate::dual_coil_lab::execute(p);
    }
    use crate::{EnclosureSpec, PortSpec, ResponseRow, SpeakerDriverStudy};
    let mut study = SpeakerDriverStudy::detailed_frequency_domain_driver();
    let radius = p.number("radius")?;
    study.geometry.diaphragm_radius_m = radius;
    study.geometry.voice_coil_radius_m = study.geometry.voice_coil_radius_m.min(radius * 0.6);
    study.voice_coil.resistance_ohm = p.number("re")?;
    study.voice_coil.inductance_h = p.number("le")?;
    study.voice_coil.bl_tm = p.number("bl")?;
    study.moving_system.moving_mass_kg = p.number("mass")?;
    study.moving_system.stiffness_n_per_m = 1.0 / p.number("cms")?;
    study.moving_system.mechanical_resistance_kg_per_s = p.number("rms")?;
    study.drive_voltage_rms_v = p.number("voltage")?;
    let n = if p.study == "nonlinear" {
        32
    } else {
        p.number("points")? as usize
    };
    let lo = if p.study == "nonlinear" {
        20.0
    } else {
        p.number("min_hz")?
    };
    let hi = if p.study == "nonlinear" {
        3000.0
    } else {
        p.number("max_hz")?
    };
    study.frequency_hz = (0..n)
        .map(|i| lo * (hi / lo).powf(i as f64 / (n - 1) as f64))
        .collect();
    let volume = p.number("volume_l")? * 0.001;
    study.enclosure = match p.text("enclosure")? {
        "sealed" => EnclosureSpec::Sealed {
            volume_m3: volume,
            leakage_resistance_pa_s_per_m3: 0.0,
            absorption_resistance_pa_s_per_m3: 0.0,
        },
        "vented" => EnclosureSpec::Vented {
            volume_m3: volume,
            port: PortSpec {
                radius_m: 0.015,
                length_m: 0.12,
                end_correction_m: 0.0219,
                resistance_pa_s_per_m3: 1000.0,
            },
            leakage_resistance_pa_s_per_m3: 0.0,
            absorption_resistance_pa_s_per_m3: 0.0,
        },
        _ => EnclosureSpec::FreeAir,
    };
    let responses = study.try_small_signal_response_sweep(study.drive_voltage_rms_v)?;
    let rows: Vec<_> = responses
        .iter()
        .map(|r| ResponseRow::from_response(r, &study))
        .collect();
    let mut data = result(
        p,
        "Native CPU/f64 RMS electromechanical model, exp(+iωt). Analytical infinite-baffle rigid-piston front radiation and lumped rear enclosure. Vented preset uses radius 15 mm, length 120 mm, total end correction 21.9 mm, resistance 1000 Pa s/m³. Geometry shows a rigid piston, not distributed structural FEM. Excursion is small-signal; no large-signal safety claim.",
    );
    data.frames = rows
        .iter()
        .map(|r| Frame {
            label: format!("{:.1} Hz", r.frequency_hz),
            value: r.frequency_hz,
            unit: "Hz".into(),
        })
        .collect();
    let segments = PISTON_SEGMENTS;
    let display_mesh = rigid_piston_mesh(p)?;
    data.surfaces.push(Surface {
        name: "Rigid diaphragm".into(),
        mesh: display_mesh,
        association: "node".into(),
        field_name: "RMS excursion".into(),
        field_unit: "m".into(),
        scalar_frames: rows
            .iter()
            .map(|r| vec![r.displacement_abs_m; segments + 1])
            .collect(),
        displacement: Vec::new(),
        view: "surface".into(),
        description:
            "Uniform rigid-piston excursion magnitude from the native electromechanical response."
                .into(),
    });
    if p.study == "thermal" {
        let data = thermal(p, &study, data)?;
        data.validate()?;
        return Ok(data);
    }
    if p.study == "nonlinear" {
        let data = nonlinear(p, &study, data)?;
        data.validate()?;
        return Ok(data);
    }
    let frequencies = study.frequency_hz.clone();
    data.curves.push(curve(
        "Electrical impedance",
        "Frequency (Hz)",
        "Impedance (ohm)",
        frequencies.clone(),
        vec![
            (
                "Magnitude",
                rows.iter()
                    .map(|r| r.impedance_real_ohm.hypot(r.impedance_imag_ohm))
                    .collect(),
            ),
            ("Real", rows.iter().map(|r| r.impedance_real_ohm).collect()),
        ],
        true,
    ));
    data.curves.push(curve(
        "Diaphragm excursion",
        "Frequency (Hz)",
        "RMS excursion (mm)",
        frequencies.clone(),
        vec![(
            "Excursion",
            rows.iter().map(|r| r.displacement_abs_m * 1000.0).collect(),
        )],
        true,
    ));
    data.curves.push(curve(
        "Power balance",
        "Frequency (Hz)",
        "Mean power (W)",
        frequencies,
        vec![
            ("Input", rows.iter().map(|r| r.input_power_w).collect()),
            ("Coil loss", rows.iter().map(|r| r.coil_loss_w).collect()),
            (
                "Radiation",
                rows.iter().map(|r| r.radiated_power_w).collect(),
            ),
            (
                "Rear loss",
                rows.iter().map(|r| r.enclosure_loss_power_w).collect(),
            ),
        ],
        true,
    ));
    data.metrics = vec![
        metric(
            "Peak RMS excursion",
            rows.iter()
                .map(|r| r.displacement_abs_m)
                .fold(0.0, f64::max)
                * 1000.0,
            "mm",
        ),
        metric(
            "Power balance residual",
            rows.iter()
                .map(|r| r.power_balance_error_w.abs())
                .fold(0.0, f64::max),
            "W",
        ),
    ];
    data.diagnostics = serde_json::json!({"study":study,"responses":rows});
    data.validate()?;
    Ok(data)
}

fn thermal(
    p: &Project,
    study: &crate::SpeakerDriverStudy,
    mut data: ResultData,
) -> Result<ResultData, Box<dyn Error>> {
    use crate::ThermalCompressionSpec;
    let spec = ThermalCompressionSpec {
        thermal_resistance_k_per_w: p.number("thermal_resistance")?,
        ..Default::default()
    };
    let voltage = p.number("voltage")?;
    let hot = study
        .frequency_hz
        .iter()
        .map(|&f| study.try_thermal_compressed_response_at(f, voltage, spec))
        .collect::<Result<Vec<_>, _>>()?;
    data.provenance="Native CPU/f64 steady-state electrothermal driver model. Copper resistance is iterated with the passive front/rear load and power ledger. Single-node coil thermal resistance; this study does not predict cooldown, distributed temperature or material damage. The rigid-piston view shows solved hot RMS excursion, not a temperature field.".into();
    data.surfaces[0].scalar_frames = hot
        .iter()
        .map(|r| vec![r.response.diaphragm_displacement.norm(); PISTON_SEGMENTS + 1])
        .collect();
    data.curves = vec![
        curve(
            "Coil temperature",
            "Frequency (Hz)",
            "Steady-state coil temperature (K)",
            study.frequency_hz.clone(),
            vec![("Coil", hot.iter().map(|r| r.coil_temperature_k).collect())],
            true,
        ),
        curve(
            "Thermal compression",
            "Frequency (Hz)",
            "Velocity compression (dB)",
            study.frequency_hz.clone(),
            vec![(
                "Compression",
                hot.iter().map(|r| r.compression_db).collect(),
            )],
            true,
        ),
    ];
    data.metrics = vec![
        metric(
            "Maximum coil temperature",
            hot.iter().map(|r| r.coil_temperature_k).fold(0.0, f64::max),
            "K",
        ),
        metric(
            "Maximum compression",
            hot.iter().map(|r| r.compression_db).fold(0.0, f64::max),
            "dB",
        ),
    ];
    data.diagnostics = serde_json::json!({"thermal_spec":spec,"frequency_diagnostics":hot.iter().map(|r|serde_json::json!({"input_power_w":r.diagnostics.input_power_w,"power_balance_residual_w":r.diagnostics.power_balance_residual_w,"iteration_count":r.diagnostics.thermal_iteration_count,"residual_ohm":r.diagnostics.thermal_residual_ohm,"time_constant_s":r.diagnostics.thermal_time_constant_s,"hot_resistance_ohm":r.hot_resistance_ohm})).collect::<Vec<_>>()});
    Ok(data)
}
fn nonlinear(
    p: &Project,
    study: &crate::SpeakerDriverStudy,
    mut data: ResultData,
) -> Result<ResultData, Box<dyn Error>> {
    use crate::LargeSignalSpec;
    let spec = LargeSignalSpec {
        frequency_hz: p.number("tone")?,
        voltage_rms_v: p.number("voltage")?,
        duration_s: 20.0 / p.number("tone")?,
        samples_per_period: 200,
        bl_drop_fraction: p.number("bl_drop")?,
        suspension_cubic_n_per_m3: p.number("cubic")?,
        ..Default::default()
    };
    let native = study.try_large_signal_response(spec)?;
    data.provenance = format!(
        "Native CPU/f64 lumped nonlinear driver circuit: {:?}. 20 periods, 200 samples/period; specified BL drop and cubic suspension. Rear enclosure uses the native admitted circuit path. THD is derived from native displacement analysis. No resolved nonlinear port CFD or timestep-convergence claim. Rigid-piston view shows peak excursion.",
        native.provenance
    );
    data.frames = vec![Frame {
        label: "Transient peak".into(),
        value: spec.frequency_hz,
        unit: "Hz".into(),
    }];
    data.surfaces[0].field_name = "Peak excursion".into();
    data.surfaces[0].scalar_frames = vec![vec![native.peak_displacement_m; PISTON_SEGMENTS + 1]];
    data.curves = vec![
        curve(
            "Displacement waveform",
            "Time (s)",
            "Displacement (mm)",
            native.time_s.clone(),
            vec![(
                "Displacement",
                native.displacement_m.iter().map(|v| v * 1000.0).collect(),
            )],
            false,
        ),
        curve(
            "Current waveform",
            "Time (s)",
            "Current (A)",
            native.time_s.clone(),
            vec![("Current", native.current_a.clone())],
            false,
        ),
    ];
    data.metrics = vec![
        metric("Peak excursion", native.peak_displacement_m * 1000.0, "mm"),
        metric("Displacement THD", native.displacement_thd * 100.0, "%"),
        metric("Peak current", native.peak_current_a, "A"),
    ];
    data.diagnostics = serde_json::to_value(&native)?;
    Ok(data)
}
