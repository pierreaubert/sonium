//! Workbench adapter for the reduced two-coil assembly and its wiring comparison.

// Rust guideline compliant 2026-10-09
use crate::driver_lab::{curve, metric, result, rigid_piston_mesh};
use crate::dual_coil::{Coil, Connection, DualCoilAssembly, Polarity, Response};
use crate::{AcousticMedium, MovingSystemSpec, baffled_piston_mechanical_radiation_impedance};
use num_complex::Complex64;
use sonium_speaker_contract::lab::{Frame, Project, ResultData, Surface};

fn polarity(text: &str) -> Polarity {
    if text == "forward" {
        Polarity::Forward
    } else {
        Polarity::Reversed
    }
}

pub(crate) fn execute(p: &Project) -> Result<ResultData, Box<dyn std::error::Error>> {
    sonium_speaker_contract::driver_lab::validate(p)?;
    let coil = |index: usize| -> Result<Coil, String> {
        Ok(Coil {
            resistance_20c_ohm: p.number(&format!("coil{index}_re"))?,
            resistance_temperature_coefficient_per_k: p.number(&format!("coil{index}_alpha"))?,
            temperature_c: p.number(&format!("coil{index}_temperature"))?,
            inductance_h: p.number(&format!("coil{index}_le"))?,
            active_wire_length_m: p.number(&format!("coil{index}_length"))?,
            gap_flux_density_t: p.number(&format!("coil{index}_gap"))?,
            winding: polarity(p.text(&format!("coil{index}_winding"))?),
        })
    };
    let assembly = DualCoilAssembly {
        coils: [coil(1)?, coil(2)?],
        mutual_inductance_h: p.number("mutual")?,
        moving_system: MovingSystemSpec {
            moving_mass_kg: p.number("mass")?,
            stiffness_n_per_m: 1.0 / p.number("cms")?,
            mechanical_resistance_kg_per_s: p.number("rms")?,
            xmax_m: None,
        },
    };
    assembly.validate()?;
    let selected_polarity = polarity(p.text("polarity")?);
    let opposite = match selected_polarity {
        Polarity::Forward => Polarity::Reversed,
        Polarity::Reversed => Polarity::Forward,
    };
    let connection = |polarity| {
        if p.parameters["connection"] == "series" {
            Connection::Series(polarity)
        } else {
            Connection::Parallel(polarity)
        }
    };
    let voltage = Complex64::new(p.number("voltage")?, 0.0);
    let count = p.number("points")? as usize;
    let lo = p.number("min_hz")?;
    let hi = p.number("max_hz")?;
    let frequencies: Vec<_> = (0..count)
        .map(|i| lo * (hi / lo).powf(i as f64 / (count - 1) as f64))
        .collect();
    let mut selected = Vec::with_capacity(count);
    let mut reference = Vec::with_capacity(count);
    let mut samples = Vec::with_capacity(count);
    for &f in &frequencies {
        let load = baffled_piston_mechanical_radiation_impedance(
            p.number("radius")?,
            f,
            AcousticMedium::standard_air(),
        )?;
        let state = assembly.solve(f, voltage, load, connection(selected_polarity))?;
        let comparison = assembly.solve(f, voltage, load, connection(opposite))?;
        samples.push(serde_json::json!({"external_mechanical_impedance": load,
            "selected": state, "opposite_wiring": comparison}));
        selected.push(state);
        reference.push(comparison);
    }
    let mut data = result(
        p,
        "ASSUMED two-coil reduced rigid assembly; CPU/f64 RMS exp(+iωt). Gap and winding signs, terminal wiring and signed mutual inductance are independent inputs. Temperatures are prescribed, not predicted cooling. Analytical infinite-baffle piston load, no rear enclosure. Opposite-wiring comparison changes only coil 2 terminal polarity at the SAME terminal voltage; input power can change. No dual-gap FEM, dual-spider geometry, eddy-current matrix, breakup, nonlinear distortion, excursion safety or identified L150 agreement.",
    );
    data.frames = frequencies
        .iter()
        .map(|&f| Frame {
            label: format!("{f:.1} Hz"),
            value: f,
            unit: "Hz".into(),
        })
        .collect();
    let mesh = rigid_piston_mesh(p)?;
    let vertices = mesh.positions.len();
    data.surfaces.push(Surface {
        name: "Shared rigid diaphragm".into(), mesh, association: "node".into(),
        field_name: "Selected wiring RMS excursion".into(), field_unit: "m".into(),
        scalar_frames: selected.iter().map(|s| vec![s.displacement_m.norm(); vertices]).collect(),
        displacement: Vec::new(), view: "surface".into(),
        description: "Uniform shared excursion from the selected two-coil network; no distributed deformation.".into(),
    });
    let values = |f: fn(&Response) -> f64| selected.iter().map(f).collect::<Vec<_>>();
    let plot = |title, ylabel, series| {
        curve(
            title,
            "Frequency (Hz)",
            ylabel,
            frequencies.clone(),
            series,
            true,
        )
    };
    data.curves = vec![
        plot(
            "Wiring comparison / shared motion",
            "RMS velocity (m/s)",
            vec![
                ("Selected wiring", values(|s| s.velocity_m_per_s.norm())),
                (
                    "Opposite coil 2 wiring",
                    reference
                        .iter()
                        .map(|s| s.velocity_m_per_s.norm())
                        .collect(),
                ),
            ],
        ),
        plot(
            "Per-coil current / selected wiring",
            "RMS current (A)",
            vec![
                ("Coil 1", values(|s| s.coil_current_a[0].norm())),
                ("Coil 2", values(|s| s.coil_current_a[1].norm())),
                ("Terminal", values(|s| s.terminal_current_a.norm())),
            ],
        ),
        plot(
            "Heating persists / wiring comparison",
            "Joule power (W)",
            vec![
                ("Selected coil 1", values(|s| s.coil_joule_power_w[0])),
                ("Selected coil 2", values(|s| s.coil_joule_power_w[1])),
                (
                    "Opposite coil 1",
                    reference.iter().map(|s| s.coil_joule_power_w[0]).collect(),
                ),
                (
                    "Opposite coil 2",
                    reference.iter().map(|s| s.coil_joule_power_w[1]).collect(),
                ),
            ],
        ),
        plot(
            "Signed coil forces / selected wiring",
            "Force real and imaginary (N RMS)",
            vec![
                ("Coil 1 real", values(|s| s.coil_force_n[0].re)),
                ("Coil 2 real", values(|s| s.coil_force_n[1].re)),
                ("Coil 1 imaginary", values(|s| s.coil_force_n[0].im)),
                ("Coil 2 imaginary", values(|s| s.coil_force_n[1].im)),
            ],
        ),
        plot(
            "Input and delivered power / selected wiring",
            "Mean power (W)",
            vec![
                ("Input", values(|s| s.input_real_power_w)),
                ("Coil 1 heat", values(|s| s.coil_joule_power_w[0])),
                ("Coil 2 heat", values(|s| s.coil_joule_power_w[1])),
                ("Mechanical loss", values(|s| s.mechanical_dissipation_w)),
                ("Piston radiation", values(|s| s.external_load_power_w)),
            ],
        ),
        plot(
            "Input power / same-voltage wiring comparison",
            "Mean input power (W)",
            vec![
                ("Selected wiring", values(|s| s.input_real_power_w)),
                (
                    "Opposite coil 2 wiring",
                    reference.iter().map(|s| s.input_real_power_w).collect(),
                ),
            ],
        ),
        plot(
            "Terminal impedance / selected wiring",
            "Impedance (ohm)",
            vec![
                (
                    "Magnitude",
                    values(|s| (s.terminal_voltage_v / s.terminal_current_a).norm()),
                ),
                (
                    "Real",
                    values(|s| (s.terminal_voltage_v / s.terminal_current_a).re),
                ),
                (
                    "Imaginary",
                    values(|s| (s.terminal_voltage_v / s.terminal_current_a).im),
                ),
            ],
        ),
    ];
    for (index, coil) in assembly.coils.iter().enumerate() {
        data.metrics.extend([
            metric(
                &format!("Coil {} prescribed temperature", index + 1),
                coil.temperature_c,
                "C",
            ),
            metric(
                &format!("Coil {} signed BL", index + 1),
                coil.force_factor_tm()?,
                "T m",
            ),
            metric(
                &format!("Coil {} resistance at temperature", index + 1),
                coil.resistance_ohm()?,
                "ohm",
            ),
        ]);
    }
    data.metrics.push(metric(
        "Maximum absolute power residual / both wirings",
        selected
            .iter()
            .chain(&reference)
            .map(|s| s.power_balance_residual_w.abs())
            .fold(0.0, f64::max),
        "W",
    ));
    data.diagnostics = serde_json::json!({"schema": 1, "assembly": assembly,
        "connection": connection(selected_polarity), "opposite_connection": connection(opposite),
        "parameter_origin": "assumed", "temperature_mode": "prescribed", "samples": samples});
    data.validate()?;
    Ok(data)
}
