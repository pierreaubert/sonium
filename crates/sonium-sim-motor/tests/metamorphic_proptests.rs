//! Metamorphic property tests for `sonium-sim-motor`.
//!
//! Verifies Park-Clarke orthogonality and instantaneous power invariance,
//! interior PMSM dq-axis torque and MTPA optimality, centrifugal rotor stress
//! scaling (`sigma ~ omega^2 * r^2`), and live `MotorSimulator::mech_check`
//! speed/symmetry invariants.

// Rust guideline compliant 2026-10-09

use proptest::prelude::*;
use sonium_sim_motor::{MotorDesign, MotorSimulator, SimOptions};
use std::sync::OnceLock;

fn shared_simulator() -> &'static MotorSimulator {
    static SIM: OnceLock<MotorSimulator> = OnceLock::new();
    SIM.get_or_init(|| {
        let design = MotorDesign::geo30mm().expect("geo30mm loads");
        MotorSimulator::new(design, SimOptions::default()).expect("geo30mm meshes")
    })
}

fn clarke_park(theta: f64, abc: [f64; 3]) -> [f64; 3] {
    let s23 = (2.0_f64 / 3.0).sqrt();
    let s3_2 = 3.0_f64.sqrt() / 2.0;
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;

    let alpha = s23 * (abc[0] - 0.5 * abc[1] - 0.5 * abc[2]);
    let beta = s23 * (s3_2 * abc[1] - s3_2 * abc[2]);
    let zero = s23 * inv_s2 * (abc[0] + abc[1] + abc[2]);

    let (s, c) = theta.sin_cos();
    let d = c * alpha + s * beta;
    let q = -s * alpha + c * beta;
    [d, q, zero]
}

fn inverse_clarke_park(theta: f64, dq0: [f64; 3]) -> [f64; 3] {
    let (s, c) = theta.sin_cos();
    let alpha = c * dq0[0] - s * dq0[1];
    let beta = s * dq0[0] + c * dq0[1];
    let zero = dq0[2];

    let s23 = (2.0_f64 / 3.0).sqrt();
    let s3_2 = 3.0_f64.sqrt() / 2.0;
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;

    [
        s23 * (alpha + inv_s2 * zero),
        s23 * (-0.5 * alpha + s3_2 * beta + inv_s2 * zero),
        s23 * (-0.5 * alpha - s3_2 * beta + inv_s2 * zero),
    ]
}

fn ipmsm_torque_nm(p: f64, psi_m: f64, ld: f64, lq: f64, i_peak: f64, gamma_rad: f64) -> f64 {
    let i_d = -i_peak * gamma_rad.sin();
    let i_q = i_peak * gamma_rad.cos();
    1.5 * p * (psi_m * i_q + (ld - lq) * i_d * i_q)
}

fn centrifugal_hoop_stress_pa(rho: f64, omega: f64, nu: f64, r_inner: f64, r_outer: f64) -> f64 {
    ((3.0 + nu) / 4.0)
        * rho
        * omega
        * omega
        * (r_outer * r_outer + ((1.0 - nu) / (3.0 + nu)) * r_inner * r_inner)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn park_clarke_is_orthogonal_and_power_invariant(
        theta in -std::f64::consts::TAU..std::f64::consts::TAU,
        ia in -200.0_f64..200.0,
        ib in -200.0_f64..200.0,
        ic in -200.0_f64..200.0,
        va in -500.0_f64..500.0,
        vb in -500.0_f64..500.0,
        vc in -500.0_f64..500.0,
    ) {
        let i_abc = [ia, ib, ic];
        let v_abc = [va, vb, vc];
        let i_dq0 = clarke_park(theta, i_abc);
        let v_dq0 = clarke_park(theta, v_abc);

        // Round-trip invertibility: T^T * T = I.
        let i_rt = inverse_clarke_park(theta, i_dq0);
        for k in 0..3 {
            prop_assert!((i_rt[k] - i_abc[k]).abs() < 1e-11);
        }

        // Norm preservation.
        let norm_abc = ia * ia + ib * ib + ic * ic;
        let norm_dq0 = i_dq0[0] * i_dq0[0] + i_dq0[1] * i_dq0[1] + i_dq0[2] * i_dq0[2];
        prop_assert!((norm_abc - norm_dq0).abs() <= 1e-10 * norm_abc.max(1.0));

        // Power invariance: P_abc == P_dq0.
        let p_abc = va * ia + vb * ib + vc * ic;
        let p_dq0 = v_dq0[0] * i_dq0[0] + v_dq0[1] * i_dq0[1] + v_dq0[2] * i_dq0[2];
        let scale = p_abc.abs().max(1.0);
        prop_assert!((p_abc - p_dq0).abs() <= 1e-10 * scale);
    }

    #[test]
    fn ipmsm_mtpa_dominates_all_other_current_angles(
        p in 1_u32..16,
        psi_m in 0.005_f64..0.2,
        ld in 10.0e-6_f64..500.0e-6,
        saliency in 0.0_f64..500.0e-6,
        i_peak in 1.0_f64..300.0,
        other_gamma in -std::f64::consts::FRAC_PI_2..std::f64::consts::FRAC_PI_2,
    ) {
        let lq = ld + saliency;
        let gamma_mtpa = if saliency < 1e-12 {
            0.0
        } else {
            let sin_g = (-psi_m
                + (psi_m * psi_m + 8.0 * saliency * saliency * i_peak * i_peak).sqrt())
                / (4.0 * saliency * i_peak);
            sin_g.clamp(-1.0, 1.0).asin()
        };
        let t_mtpa = ipmsm_torque_nm(f64::from(p), psi_m, ld, lq, i_peak, gamma_mtpa);
        let t_other = ipmsm_torque_nm(f64::from(p), psi_m, ld, lq, i_peak, other_gamma);
        prop_assert!(
            t_mtpa + 1e-10 * t_mtpa.abs().max(1.0) >= t_other,
            "MTPA torque {t_mtpa} < torque({other_gamma}) = {t_other}"
        );
        // Antisymmetry: shifting gamma by pi negates torque.
        let t_flipped = ipmsm_torque_nm(
            f64::from(p),
            psi_m,
            ld,
            lq,
            i_peak,
            other_gamma + std::f64::consts::PI,
        );
        if saliency < 1e-12 {
            prop_assert!((t_flipped + t_other).abs() <= 1e-10 * t_other.abs().max(1.0));
        }
    }

    #[test]
    fn centrifugal_stress_scales_with_omega_squared_and_radius_squared(
        rho in 2_000.0_f64..9_000.0,
        omega in 100.0_f64..5_000.0,
        nu in 0.1_f64..0.45,
        r_inner in 0.002_f64..0.05,
        ratio in 1.2_f64..4.0,
        speed_scale in 0.5_f64..3.0,
        geom_scale in 0.5_f64..3.0,
    ) {
        let r_outer = r_inner * ratio;
        let s0 = centrifugal_hoop_stress_pa(rho, omega, nu, r_inner, r_outer);
        let s_speed = centrifugal_hoop_stress_pa(rho, omega * speed_scale, nu, r_inner, r_outer);
        let s_geom = centrifugal_hoop_stress_pa(
            rho,
            omega,
            nu,
            r_inner * geom_scale,
            r_outer * geom_scale,
        );

        prop_assert!((s_speed / s0 - speed_scale * speed_scale).abs() < 1e-12);
        prop_assert!((s_geom / s0 - geom_scale * geom_scale).abs() < 1e-12);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(6))]

    #[test]
    fn live_rotor_mech_check_scales_quadratically_with_rpm(
        rpm in 5_000.0_f64..25_000.0,
        scale in 1.25_f64..2.5,
    ) {
        let sim = shared_simulator();
        let m1 = sim.mech_check(rpm, 0.0).expect("baseline mech check");
        let m2 = sim.mech_check(rpm * scale, 0.0).expect("scaled mech check");
        let expected = scale * scale;
        let growth_ratio = m2.max_radial_growth_m / m1.max_radial_growth_m;
        let sf_ratio = m1.safety_factor_min / m2.safety_factor_min;

        prop_assert!((growth_ratio - expected).abs() / expected < 1e-5);
        prop_assert!((sf_ratio - expected).abs() / expected < 1e-5);
    }
}
