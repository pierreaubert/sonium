//! Metamorphic property tests for `sonium-sim-jlr`.
//!
//! Verifies D3Q19 equilibrium mass/momentum conservation and inversion
//! symmetry, viscosity-tau round-trip identity, moment basis invertibility,
//! JLR geometry rotational/scaling invariants, and periodic LBM mass
//! conservation.

// Rust guideline compliant 2026-10-09

use proptest::prelude::*;
use sonium_sim_jlr::geometry::JlrGeometry;
use sonium_sim_jlr::lbm::{
    CX, CY, CZ, Cell, Lattice, LatticeConfig, OPP, Q, equilibrium, moment_inverse, moment_matrix,
    tau_for_viscosity, viscosity_lattice,
};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn d3q19_equilibrium_conserves_mass_momentum_and_parity(
        rho in 0.5_f64..2.0,
        ux in -0.15_f64..0.15,
        uy in -0.15_f64..0.15,
        uz in -0.15_f64..0.15,
    ) {
        let u = [ux, uy, uz];
        let mut mass = 0.0;
        let mut mom = [0.0; 3];
        for i in 0..Q {
            let feq = equilibrium(i, rho, u);
            prop_assert!(feq.is_finite());
            mass += feq;
            mom[0] += CX[i] as f64 * feq;
            mom[1] += CY[i] as f64 * feq;
            mom[2] += CZ[i] as f64 * feq;

            // Parity symmetry: f_eq(i, rho, u) == f_eq(OPP[i], rho, -u).
            let feq_opp = equilibrium(OPP[i], rho, [-ux, -uy, -uz]);
            prop_assert!((feq - feq_opp).abs() < 1e-14);
        }
        prop_assert!((mass - rho).abs() < 1e-13);
        prop_assert!((mom[0] - rho * ux).abs() < 1e-13);
        prop_assert!((mom[1] - rho * uy).abs() < 1e-13);
        prop_assert!((mom[2] - rho * uz).abs() < 1e-13);
    }

    #[test]
    fn viscosity_and_tau_round_trip_exactly(
        nu in 1e-6_f64..2.0,
    ) {
        let tau = tau_for_viscosity(nu);
        prop_assert!(tau > 0.5);
        let nu_rt = viscosity_lattice(tau);
        prop_assert!((nu_rt - nu).abs() <= 1e-14 * nu.max(1.0));
    }

    #[test]
    fn jlr_geometry_rotation_and_annulus_area_scaling(
        rot_deg in -180.0_f64..180.0,
        r in 5.0_f64..80.0,
        phi in -std::f64::consts::PI..std::f64::consts::PI,
        z in 10.0_f64..1_500.0,
        scale in 0.5_f64..2.5,
    ) {
        let base = JlrGeometry::default();
        let mut rotated = base.clone();
        rotated.rotation_deg = rot_deg;

        let x = r * phi.cos();
        let y = r * phi.sin();
        let rad = rot_deg.to_radians();
        let xr = x * rad.cos() - y * rad.sin();
        let yr = x * rad.sin() + y * rad.cos();

        // Point rotated by +rot_deg in rotated geometry matches original point in unrotated geometry.
        prop_assert_eq!(base.classify(x, y, z), rotated.classify(xr, yr, z));

        // Annulus area scales as length^2.
        let mut scaled = base.clone();
        scaled.reactor_diameter_mm *= scale;
        scaled.draft_tube_diameter_mm *= scale;
        scaled.draft_tube_wall_mm *= scale;
        let ratio = scaled.annulus_area_mm2() / base.annulus_area_mm2();
        prop_assert!((ratio - scale * scale).abs() < 1e-12);
    }

    #[test]
    fn periodic_lattice_conserves_total_mass(
        tau in 0.6_f64..1.5,
        regularized in any::<bool>(),
        central_moment in any::<bool>(),
    ) {
        let mut cfg = LatticeConfig::new(4, 4, 4, tau);
        cfg.periodic = [true, true, true];
        cfg.regularized = regularized;
        cfg.central_moment = central_moment;
        let cells = vec![Cell::Fluid; 64];
        let mut lat = Lattice::new(cfg, cells);
        // Perturb one cell velocity while keeping unit density.
        lat.set_equilibrium(0, 1.05, [0.02, -0.01, 0.01]);
        let initial_mass: f64 = (0..lat.cell_count())
            .map(|i| lat.macroscopic(i).0)
            .sum();
        for _ in 0..4 {
            lat.step(1.0);
        }
        let final_mass: f64 = (0..lat.cell_count())
            .map(|i| lat.macroscopic(i).0)
            .sum();
        prop_assert!(final_mass.is_finite());
        prop_assert!((final_mass - initial_mass).abs() < 1e-11);
    }
}

#[test]
fn d3q19_moment_matrix_and_inverse_multiply_to_identity() {
    let m = moment_matrix();
    let inv = moment_inverse();
    for (r, m_row) in m.iter().enumerate() {
        for c in 0..Q {
            let sum: f64 = m_row
                .iter()
                .zip(inv.iter())
                .map(|(mk, inv_row)| mk * inv_row[c])
                .sum();
            let expected = if r == c { 1.0 } else { 0.0 };
            assert!((sum - expected).abs() < 1e-12, "M*M^-1[{r}][{c}] = {sum}");
        }
    }
}
