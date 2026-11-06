//! Shared-domain two-coil magnetic extraction and reduced-assembly handoff checks.

// Rust guideline compliant 2026-10-09
use num_complex::Complex64;
use sonium_sim_speaker_modeling::MovingSystemSpec;
use sonium_sim_speaker_modeling::dual_coil::{Connection, Polarity};
use sonium_sim_speaker_modeling::dual_gap_motor::{
    ElectricalState, Geometry, MotorError, Resolution, extract, extract_assembly,
};

fn resolution() -> Resolution {
    Resolution {
        maximum_cell_size_m: 0.008,
        subdivisions_per_strip: 2,
        maximum_nodes: 30_000,
        quadrature_order: 4,
        maximum_quadrature_states: 4_000_000,
    }
}

fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() < 1e-10 * a.abs().max(b.abs()).max(1e-12),
        "{a} != {b}"
    );
}

#[test]
fn shared_bias_gives_additive_forces_and_reciprocal_passive_matrix() {
    let geometry = Geometry::assumed_symmetric_dual_gap();
    let (field, assembly) = extract_assembly(
        &geometry,
        resolution(),
        ElectricalState {
            resistance_20c_ohm: [3.0, 3.0],
            resistance_temperature_coefficient_per_k: [0.00393; 2],
            temperature_c: [20.0, 160.0],
        },
        MovingSystemSpec {
            moving_mass_kg: 0.1,
            stiffness_n_per_m: 5000.0,
            mechanical_resistance_kg_per_s: 2.5,
            xmax_m: None,
        },
    )
    .unwrap();
    assert!(field.force_factor_tm[0] * field.force_factor_tm[1] > 0.0);
    assert!(field.force_factor_tm.iter().all(|b| b.abs() > 0.01));
    close(field.inductance_h[0][1], field.inductance_h[1][0]);
    assert!(field.inductance_h[0][0] * field.inductance_h[1][1] > field.inductance_h[0][1].powi(2));
    for (i, winding) in assembly.coils.iter().enumerate() {
        close(winding.force_factor_tm().unwrap(), field.force_factor_tm[i]);
        close(winding.inductance_h, field.inductance_h[i][i]);
        close(
            field.unit_current[i].quadratic_field_energy_j * 2.0,
            field.inductance_h[i][i],
        );
    }
    let response = assembly
        .solve(
            100.0,
            Complex64::new(2.83, 0.0),
            Complex64::new(2.0, 0.1),
            Connection::Parallel(Polarity::Forward),
        )
        .unwrap();
    assert!((response.coil_current_a[0].norm() - response.coil_current_a[1].norm()).abs() > 1e-6);
    assert!(response.power_balance_residual_w.abs() < 1e-10);
    assert_eq!(
        field.positions_rz_m.len(),
        field.bias.potential_atheta_tm.len()
    );
    assert_eq!(field.triangles.len(), field.element_markers.len());
    for state in [&field.bias, &field.unit_current[0], &field.unit_current[1]] {
        assert_eq!(
            state.residual_history.last(),
            Some(&state.true_relative_residual)
        );
        assert!(
            state
                .residual_history
                .windows(2)
                .all(|pair| pair[1] < pair[0])
        );
    }
}

#[test]
fn reversing_winding_changes_its_force_and_mutual_reference_without_changing_bias() {
    let geometry = Geometry::assumed_symmetric_dual_gap();
    let before = extract(&geometry, resolution()).unwrap();
    let mut reversed = geometry.clone();
    reversed.windings[1].orientation = Polarity::Forward;
    let after = extract(&reversed, resolution()).unwrap();
    assert_eq!(before.bias, after.bias);
    close(before.force_factor_tm[0], after.force_factor_tm[0]);
    close(before.force_factor_tm[1], -after.force_factor_tm[1]);
    close(before.inductance_h[0][0], after.inductance_h[0][0]);
    close(before.inductance_h[1][1], after.inductance_h[1][1]);
    close(before.inductance_h[0][1], -after.inductance_h[0][1]);
    close(
        before.bias_flux_linkage_wb[1],
        -after.bias_flux_linkage_wb[1],
    );
    let mut doubled = geometry;
    doubled.windings[0].turns *= 2;
    let doubled = extract(&doubled, resolution()).unwrap();
    close(doubled.force_factor_tm[0], 2.0 * before.force_factor_tm[0]);
    close(doubled.inductance_h[0][0], 4.0 * before.inductance_h[0][0]);
    close(doubled.inductance_h[0][1], 2.0 * before.inductance_h[0][1]);
}

#[test]
fn changing_one_magnet_changes_gap_polarity_instead_of_assigning_it_from_labels() {
    let geometry = Geometry::assumed_symmetric_dual_gap();
    let mut changed = geometry.clone();
    changed
        .regions
        .iter_mut()
        .find(|r| r.name == "upper magnet")
        .unwrap()
        .remanence_rz_t[1] *= -1.0;
    let field = extract(&changed, resolution()).unwrap();
    assert!(field.force_factor_tm[0] * field.force_factor_tm[1] < 0.0);
    let mut zero = geometry;
    for region in &mut zero.regions {
        region.remanence_rz_t = [0.0, 0.0];
    }
    let field = extract(&zero, resolution()).unwrap();
    assert_eq!(field.force_factor_tm, [0.0; 2]);
    assert_eq!(field.bias.quadratic_field_energy_j, 0.0);
    assert!(field.inductance_h[0][0] > 0.0);
}

#[test]
fn invalid_geometry_and_mesh_budgets_fail_before_allocation_or_extraction() {
    let geometry = Geometry::assumed_symmetric_dual_gap();
    for invalid in [
        Resolution {
            maximum_quadrature_states: 4,
            ..resolution()
        },
        Resolution {
            maximum_nodes: 16,
            ..resolution()
        },
        Resolution {
            maximum_cell_size_m: 1e-20,
            ..resolution()
        },
        Resolution {
            maximum_cell_size_m: f64::NAN,
            ..resolution()
        },
    ] {
        assert!(matches!(
            extract(&geometry, invalid),
            Err(MotorError::MeshBudget)
        ));
    }
    let mut invalid = geometry.clone();
    invalid.windings[0].bounds = invalid.windings[1].bounds;
    assert!(invalid.validate().is_err());
    invalid = geometry.clone();
    invalid.regions[1].bounds = invalid.regions[0].bounds;
    assert!(invalid.validate().is_err());
    invalid = geometry;
    invalid.windings[0].turns = 0;
    assert!(invalid.validate().is_err());
}
