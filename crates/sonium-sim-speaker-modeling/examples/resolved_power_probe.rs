//! Diagnose resolved acoustic power under independent physical/PML refinement.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use serde_json::json;
use sonium_fem::physics::acoustics::pressure::resolved::{
    axisymmetric_interface_reaction_power, axisymmetric_kirchhoff_far_field,
};
use sonium_sim_speaker_modeling::resolved_acoustics::{ACOUSTIC_PML, PHYSICAL_EXTERIOR};
use sonium_sim_speaker_modeling::resolved_radiation::ExteriorRadiationTrace;
use sonium_sim_speaker_modeling::{ResolvedAcousticConfig, ResolvedAcousticModel};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The first five cases isolate the original low-frequency failure. The
    // final case independently refines both the physical mesh and PML extent.
    let cases = [
        ("legacy-default", 2, 2, 0.06, 0.16),
        ("physical-only", 10, 2, 0.06, 0.16),
        ("pml-only", 2, 12, 0.20, 0.16),
        ("joint-medium", 6, 8, 0.20, 0.16),
        ("existing-quick", 10, 12, 0.20, 0.16),
        ("joint-refined", 14, 18, 0.30, 0.16),
        ("physical-refined", 20, 24, 0.30, 0.16),
        ("joint-fine", 28, 32, 0.40, 0.16),
        ("distant-pml", 20, 32, 0.60, 0.60),
        ("distant-pml-refined", 28, 40, 0.90, 0.90),
    ];
    let mut records = Vec::new();
    for (name, cells, pml_cells, thickness, start) in cases {
        let mut config = ResolvedAcousticConfig {
            cells_per_physical_interval: cells,
            pml_cells,
            radial_pml_thickness_m: thickness,
            upper_pml_thickness_m: thickness,
            lower_pml_thickness_m: thickness,
            radial_pml_start_m: start,
            upper_pml_start_m: start,
            lower_pml_start_m: -start,
            ..Default::default()
        };
        config.configure_pml_for_sweep(100., 0.01)?;
        let model = ResolvedAcousticModel::build(config)?;
        for frequency in [100., 250.] {
            eprintln!("{name}: {frequency} Hz, {} nodes", model.mesh.num_nodes());
            let solution = model.solve_frequency(frequency, Complex64::new(0.01, 0.))?;
            let impedance = model.piston_load_impedance(&solution);
            // Manufactured outgoing monopole, p=A exp(-ikr)/r. Only nodes
            // adjacent to the closed exterior interface enter its reaction.
            // The source singularity is outside those elements. Its exact
            // outgoing RMS power is 4pi |A|^2/(rho c), independent of radius.
            let amplitude = 1e-4;
            let k = std::f64::consts::TAU * frequency / model.config.fluid.speed_of_sound;
            let monopole = model
                .mesh
                .nodes
                .iter()
                .map(|node| {
                    let r = node.x.hypot(node.y).max(1e-9);
                    Complex64::from_polar(amplitude / r, -k * r)
                })
                .collect::<Vec<_>>();
            let exact_monopole_power = 4. * std::f64::consts::PI * amplitude * amplitude
                / (model.config.fluid.density * model.config.fluid.speed_of_sound);
            let monopole_reaction = axisymmetric_interface_reaction_power(
                &model.mesh,
                PHYSICAL_EXTERIOR,
                ACOUSTIC_PML,
                &monopole,
                std::f64::consts::TAU * frequency,
                model.config.fluid.density,
                model.config.fluid.speed_of_sound,
            )?;
            let monopole_far_field = axisymmetric_kirchhoff_far_field(
                &model.mesh,
                PHYSICAL_EXTERIOR,
                ACOUSTIC_PML,
                &monopole,
                k,
                [0., 0., 10.],
            )?;
            let exact_monopole_pressure = Complex64::from_polar(amplitude / 10., -k * 10.);
            let corrected_monopole = ExteriorRadiationTrace::build_variational(
                &model.mesh,
                &monopole,
                k,
                PHYSICAL_EXTERIOR,
                ACOUSTIC_PML,
            )?;
            let corrected_monopole_pressure =
                corrected_monopole.pressure_at(k, [0., 0., 10.], 48)?;
            let trace = ExteriorRadiationTrace::build_variational(
                &model.mesh,
                &solution.pressure_rms_pa,
                k,
                PHYSICAL_EXTERIOR,
                ACOUSTIC_PML,
            )?;
            let corrected_pressure = trace.pressure_at(k, [0., 0., 1.], 48)?;
            let corrected_power = trace.far_field_sphere_power_w(
                k,
                model.config.fluid.density,
                model.config.fluid.speed_of_sound,
                10.,
                64,
                48,
            )?;
            // Axisymmetric midpoint integration in mu=cos(theta): dOmega=2pi dmu.
            // This uses outgoing Kirchhoff pressure, independently of the weak
            // reaction-power calculation. Two angular grids expose quadrature
            // sensitivity. A 10 m receiver is well beyond this compact source.
            let mut outgoing = Vec::new();
            for angles in [32, 64] {
                let radius = 10.;
                let mut pressure_squared = 0.;
                for index in 0..angles {
                    let mu = -1. + 2. * (index as f64 + 0.5) / angles as f64;
                    let pressure = axisymmetric_kirchhoff_far_field(
                        &model.mesh,
                        PHYSICAL_EXTERIOR,
                        ACOUSTIC_PML,
                        &solution.pressure_rms_pa,
                        std::f64::consts::TAU * frequency / model.config.fluid.speed_of_sound,
                        [radius * (1. - mu * mu).sqrt(), 0., radius * mu],
                    )?;
                    pressure_squared += pressure.norm_sqr();
                }
                outgoing.push(json!({
                    "angles": angles,
                    "radius_m": radius,
                    "power_w": 4. * std::f64::consts::PI * radius * radius
                        * pressure_squared / angles as f64
                        / (model.config.fluid.density * model.config.fluid.speed_of_sound),
                }));
            }
            records.push(json!({
                "case": name, "frequency_hz": frequency,
                "physical_cells_per_interval": cells, "pml_cells": pml_cells,
                "pml_thickness_m": thickness, "pml_sigma_max": model.config.pml_sigma_max,
                "pml_start_m": start,
                "nodes": model.mesh.num_nodes(), "drive_velocity_rms_m_per_s": 0.01,
                "driver_input_power_w": solution.driver_input_power_w,
                "port_loss_w": solution.port_thermal_loss_w,
                "cavity_loss_w": solution.cavity_wall_loss_w,
                "reaction_radiated_power_w": solution.radiated_power_w,
                "power_residual_w": solution.power_balance_residual_w,
                "linear_relative_residual": solution.solve_diagnostics.relative_residual,
                "load_impedance_n_s_per_m": [impedance.re, impedance.im],
                "far_field_pressure_rms_pa": [solution.far_field_pressure_rms_pa.re, solution.far_field_pressure_rms_pa.im],
                "outgoing_sphere_quadratures": outgoing,
                "corrected_trace": {
                    "outgoing_sphere_power_w": corrected_power,
                    "normal_flux_w": trace.normal_work_w(std::f64::consts::TAU*frequency, model.config.fluid.density)?,
                    "far_field_pressure_rms_pa": [corrected_pressure.re, corrected_pressure.im],
                },
                "monopole_reference": {
                    "exact_power_w": exact_monopole_power,
                    "reaction_power_w": monopole_reaction,
                    "far_field_relative_error": (monopole_far_field-exact_monopole_pressure).norm()/exact_monopole_pressure.norm(),
                    "corrected_far_field_relative_error": (corrected_monopole_pressure-exact_monopole_pressure).norm()/exact_monopole_pressure.norm(),
                    "corrected_normal_work_w": corrected_monopole.normal_work_w(std::f64::consts::TAU*frequency, model.config.fluid.density)?,
                },
            }));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "schema_version": 1,
        "reconstruction": "closed surface, geometric normals, variational physical-side flux",
            "scope": "Synthetic resolved template; RMS exp(+i omega t). Diagnostic refinement, not L150 qualification.",
            "records": records,
        }))?
    );
    Ok(())
}
