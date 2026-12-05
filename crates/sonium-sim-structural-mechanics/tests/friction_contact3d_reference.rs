use sonium_sim_structural_mechanics::{
    FRICTIONAL_3D_CONTACT_SCHEMA_VERSION, Frictional3DContactStudy, run_frictional_3d_contact,
};

fn assert_close(left: f64, right: f64) {
    let tolerance = 1.0e-12 * left.abs().max(right.abs()).max(1.0);
    assert!(
        (left - right).abs() <= tolerance,
        "{left} differs from {right}"
    );
}

#[test]
fn prescribed_3d_friction_contact_is_finite_and_capped() {
    let result = run_frictional_3d_contact(&Frictional3DContactStudy::introductory())
        .expect("bounded frictional contact reference should converge");

    assert_eq!(result.schema_version, FRICTIONAL_3D_CONTACT_SCHEMA_VERSION);
    assert!(result.active_pairs > 0);
    assert!(result.max_penetration_m > 0.0);
    assert!(result.friction_active);
    assert!(result.total_normal_reaction_n.is_finite());
    assert!(result.total_tangential_reaction_n > 0.0);
    assert!(result.coulomb_utilization <= 1.0 + 1.0e-8);
    assert!(result.net_contact_force_n < 1.0e-8);
}

#[test]
fn prescribed_3d_friction_contact_round_trips() {
    let result = run_frictional_3d_contact(&Frictional3DContactStudy::introductory())
        .expect("bounded frictional contact reference should converge");
    let encoded = serde_json::to_string(&result).expect("serialize result");
    let decoded: sonium_sim_structural_mechanics::Frictional3DContactResult =
        serde_json::from_str(&encoded).expect("deserialize result");

    assert_eq!(decoded.schema_version, result.schema_version);
    assert_close(decoded.study.length_m, result.study.length_m);
    assert_close(decoded.study.width_m, result.study.width_m);
    assert_close(decoded.study.height_m, result.study.height_m);
    assert_eq!(decoded.study.nx, result.study.nx);
    assert_eq!(decoded.study.ny, result.study.ny);
    assert_eq!(decoded.study.nz, result.study.nz);
    assert_close(
        decoded.study.normal_compression_m,
        result.study.normal_compression_m,
    );
    assert_close(
        decoded.study.tangential_shear_m,
        result.study.tangential_shear_m,
    );
    assert_close(decoded.study.contact_epsilon, result.study.contact_epsilon);
    assert_close(
        decoded.study.friction_coefficient,
        result.study.friction_coefficient,
    );
    assert_close(
        decoded.study.contact_search_radius_m,
        result.study.contact_search_radius_m,
    );
    assert_close(
        decoded.study.contact_bvh_margin_m,
        result.study.contact_bvh_margin_m,
    );
    assert_eq!(decoded.nodes, result.nodes);
    assert_eq!(decoded.elements, result.elements);
    assert_eq!(decoded.active_pairs, result.active_pairs);
    assert_close(decoded.max_penetration_m, result.max_penetration_m);
    assert_close(
        decoded.total_normal_reaction_n,
        result.total_normal_reaction_n,
    );
    assert_close(
        decoded.total_tangential_reaction_n,
        result.total_tangential_reaction_n,
    );
    assert_close(decoded.coulomb_utilization, result.coulomb_utilization);
    assert_close(decoded.net_contact_force_n, result.net_contact_force_n);
    assert_eq!(decoded.friction_active, result.friction_active);
    assert_eq!(decoded.model_assumption, result.model_assumption);
    assert_eq!(decoded.execution, result.execution);
}

#[test]
fn prescribed_3d_friction_contact_rejects_invalid_coefficient() {
    let mut study = Frictional3DContactStudy::introductory();
    study.friction_coefficient = -0.1;
    assert!(run_frictional_3d_contact(&study).is_err());
}

#[test]
fn prescribed_contact_cycle_matches_independent_traction_and_work() {
    use sonium_fem::physics::solid::contact::{ContactConfig, ContactManager};
    use std::time::Instant;

    // A small uniform slave triangle moves inside a larger fixed target.
    // All slave nodes remain inside the target at every step, so the
    // projected area and continuous flat-interface forces are independent
    // of the contact search and residual assembly.
    let upper = [[0, 2, 1]];
    let lower = [[3, 4, 5]];
    let coords = vec![
        0.35, 0.25, 1.0, 0.65, 0.25, 1.0, 0.50, 0.55, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.50, 1.0,
        0.0,
    ];
    let area = 0.30 * 0.30 / 2.0;
    let penalty = 1e4;
    let friction = 0.10;
    let mut contact = ContactManager::new_two_body(
        &lower,
        &upper,
        coords,
        ContactConfig {
            epsilon: penalty,
            friction_coefficient: friction,
            search_radius: 2.0,
            bvh_margin: 0.2,
            ..Default::default()
        },
    );

    let path: [(f64, f64); 7] = [
        (0.0, 0.9),
        (0.0, 1.2),
        (0.005, 1.2),
        (0.04, 1.2),
        (0.005, 1.2),
        (0.0, 1.2),
        (0.0, 0.9),
    ];
    let started = Instant::now();
    let mut reactions = Vec::new();
    let mut tangent_rebuilds = 0;
    for (step, (shear, compression)) in path.into_iter().enumerate() {
        let mut displacement = [0.0; 18];
        for node in 0..3 {
            displacement[3 * node] = shear;
            displacement[3 * node + 2] = -compression;
        }
        contact.detect_contact(&displacement);
        let mut residual = [0.0; 18];
        contact.contact_residual(&displacement, &mut residual);
        let normal: f64 = residual[..9].as_chunks::<3>().0.iter().map(|f| -f[2]).sum();
        let tangent: f64 = residual[..9].as_chunks::<3>().0.iter().map(|f| f[0]).sum();
        let penetration = (compression - 1.0).max(0.0);
        let expected_normal = area * penalty * penetration;
        let expected_tangent = (area * penalty * shear).min(friction * expected_normal);
        assert_close(normal, expected_normal);
        assert_close(tangent, expected_tangent);
        assert_close(contact.max_penetration(&displacement), penetration);
        assert_eq!(
            contact.count_active_pairs(&displacement),
            if penetration > 0.0 { 3 } else { 0 }
        );
        for axis in 0..3 {
            let net: f64 = residual.as_chunks::<3>().0.iter().map(|f| f[axis]).sum();
            assert_close(net, 0.0);
        }
        let tangent_triplets = contact.contact_tangent(&displacement);
        tangent_rebuilds += 1;
        assert!(tangent_triplets.iter().all(|entry| entry.2.is_finite()));
        let slip_area = if step == 3 { area } else { 0.0 };
        let stick_area = if penetration > 0.0 {
            area - slip_area
        } else {
            0.0
        };
        eprintln!(
            "step={step} normal_n={normal:.6} penetration_m={penetration:.6} stick_area_m2={stick_area:.6} slip_area_m2={slip_area:.6}"
        );
        reactions.push(tangent);
    }

    // This regularized law uses total slip. The reverse path retraces its
    // force curve, so it provides no hysteretic energy-loss prediction.
    let cycle_work: f64 = path
        .windows(2)
        .zip(reactions.windows(2))
        .map(|(positions, forces)| {
            (positions[1].0 - positions[0].0) * (forces[0] + forces[1]) / 2.0
        })
        .sum();
    assert_close(cycle_work, 0.0);
    eprintln!(
        "prescribed contact CPU: cycle_work_j={cycle_work:e} tangent_rebuilds={tangent_rebuilds} elapsed_us={}",
        started.elapsed().as_micros(),
    );
}
