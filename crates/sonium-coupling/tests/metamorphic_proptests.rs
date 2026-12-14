//! Metamorphic property-based tests for `sonium-coupling`.
//!
//! Verifies linearity, measure-weighted adjoint reciprocity, phase and area
//! scaling invariance of `InterfacePowerLedger`, cyclic vertex permutation
//! invariance of `ApertureTrace`, and transpose/Hermitian adjoint reciprocity
//! of `CoupledTraceSystem`.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use proptest::prelude::*;
use sonium_bem::core::{
    conventions::ACOUSTIC_CONVENTION,
    coupling::{ConservativeTraceTransfer, CoupledTraceSystem, CouplingConvention},
};
use sonium_coupling::{ApertureFace, ApertureTrace, InterfacePowerLedger};
use sonium_solvers::dense::DenseMatrix;
use std::f64::consts::PI;

fn complex_strategy() -> impl Strategy<Value = Complex64> {
    (-10.0_f64..10.0, -10.0_f64..10.0).prop_map(|(re, im)| Complex64::new(re, im))
}

fn positive_area_strategy() -> impl Strategy<Value = f64> {
    0.01_f64..10.0
}

/// Three connected triangles sharing interior edges on 5 vertices.
fn aperture_faces() -> Vec<[usize; 3]> {
    vec![[0, 1, 2], [1, 3, 2], [2, 3, 4]]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// `ConservativeTraceTransfer` satisfies linearity, constant preservation,
    /// area-scaling invariance, and measure-weighted adjoint reciprocity.
    #[test]
    fn conservative_transfer_linearity_adjoint_and_scaling(
        areas in prop::collection::vec(positive_area_strategy(), 3),
        scale in 0.1_f64..10.0,
        x1 in prop::collection::vec(complex_strategy(), 5),
        x2 in prop::collection::vec(complex_strategy(), 5),
        y in prop::collection::vec(complex_strategy(), 3),
        alpha in complex_strategy(),
        beta in complex_strategy(),
    ) {
        let faces = aperture_faces();
        let (transfer, _) = ConservativeTraceTransfer::try_from_tri3_vertex_faces(&faces, &areas)
            .expect("valid transfer");

        // Linearity: T(alpha * x1 + beta * x2) == alpha * T(x1) + beta * T(x2)
        let x_comb: Vec<Complex64> = x1.iter().zip(&x2).map(|(&a, &b)| alpha * a + beta * b).collect();
        let tx1 = transfer.apply(&x1).expect("tx1");
        let tx2 = transfer.apply(&x2).expect("tx2");
        let txc = transfer.apply(&x_comb).expect("txc");
        for i in 0..3 {
            let expected = alpha * tx1[i] + beta * tx2[i];
            prop_assert!(
                (txc[i] - expected).norm() <= 1.0e-11 * expected.norm().max(1.0),
                "Transfer linearity failed at {i}"
            );
        }

        // Measure-weighted adjoint reciprocity: <T x1, y>_{M_t} == <x1, T^H y>_{M_s}
        let thy = transfer.apply_adjoint(&y).expect("thy");
        let lhs: Complex64 = tx1
            .iter()
            .zip(&y)
            .zip(&transfer.target_measures)
            .map(|((t, yi), m)| t.conj() * yi * m)
            .sum();
        let rhs: Complex64 = x1
            .iter()
            .zip(&thy)
            .zip(&transfer.source_measures)
            .map(|((xi, h), m)| xi.conj() * h * m)
            .sum();
        prop_assert!(
            (lhs - rhs).norm() <= 1.0e-10 * lhs.norm().max(rhs.norm()).max(1.0),
            "Measure-weighted adjoint identity failed: lhs={lhs:?}, rhs={rhs:?}"
        );

        // Constant preservation: T(alpha * 1) == alpha * 1
        let const_vec = vec![alpha; 5];
        let t_const = transfer.apply(&const_vec).expect("t_const");
        for val in t_const {
            prop_assert!((val - alpha).norm() <= 1.0e-12 * alpha.norm().max(1.0));
        }

        // Uniform area-scaling invariance: scaling all face areas by `scale`
        // preserves the forward transfer operator T and scales measures by `scale`.
        let scaled_areas: Vec<f64> = areas.iter().map(|a| a * scale).collect();
        let (scaled_transfer, _) =
            ConservativeTraceTransfer::try_from_tri3_vertex_faces(&faces, &scaled_areas)
                .expect("valid scaled transfer");
        let tx1_scaled = scaled_transfer.apply(&x1).expect("tx1_scaled");
        for i in 0..3 {
            prop_assert!(
                (tx1[i] - tx1_scaled[i]).norm() <= 1.0e-12 * tx1[i].norm().max(1.0)
            );
        }
        let total_orig: f64 = transfer.source_measures.iter().sum();
        let total_scaled: f64 = scaled_transfer.source_measures.iter().sum();
        prop_assert!((total_scaled - scale * total_orig).abs() <= 1.0e-11 * total_scaled);
    }

    /// `InterfacePowerLedger` satisfies global phase invariance, area-scaling
    /// homogeneity, bilinear amplitude scaling, and cyclic face-orientation invariance.
    #[test]
    fn power_ledger_phase_scaling_and_cyclic_binding_invariance(
        areas in prop::collection::vec(positive_area_strategy(), 3),
        p_int in prop::collection::vec(complex_strategy(), 3),
        p_ext in prop::collection::vec(complex_strategy(), 3),
        vel in prop::collection::vec(complex_strategy(), 3),
        phi in 0.0_f64..(2.0 * PI),
        area_scale in 0.1_f64..10.0,
        amp_scale in 0.1_f64..5.0,
        shift in 0usize..3,
    ) {
        let base = InterfacePowerLedger::audit(&areas, &p_int, &p_ext, &vel).expect("base audit");

        // 1. Global phase rotation exp(i * phi) applied to both p and v leaves power invariant.
        let phase = Complex64::from_polar(1.0, phi);
        let p_int_rot: Vec<Complex64> = p_int.iter().map(|&z| z * phase).collect();
        let p_ext_rot: Vec<Complex64> = p_ext.iter().map(|&z| z * phase).collect();
        let vel_rot: Vec<Complex64> = vel.iter().map(|&z| z * phase).collect();
        let rotated = InterfacePowerLedger::audit(&areas, &p_int_rot, &p_ext_rot, &vel_rot)
            .expect("rotated audit");

        let p_scale = base.interior_active_power_w.abs().max(base.exterior_active_power_w.abs()).max(1.0);
        prop_assert!((rotated.interior_active_power_w - base.interior_active_power_w).abs() <= 1.0e-11 * p_scale);
        prop_assert!((rotated.exterior_active_power_w - base.exterior_active_power_w).abs() <= 1.0e-11 * p_scale);
        prop_assert!((rotated.conservation_residual_w - base.conservation_residual_w).abs() <= 1.0e-11 * p_scale);

        // 2. Scaling areas by `area_scale` scales power and residual by `area_scale`,
        //    leaving relative_conservation_residual invariant.
        let scaled_areas: Vec<f64> = areas.iter().map(|a| a * area_scale).collect();
        let area_scaled = InterfacePowerLedger::audit(&scaled_areas, &p_int, &p_ext, &vel)
            .expect("area-scaled audit");
        prop_assert!(
            (area_scaled.interior_active_power_w - area_scale * base.interior_active_power_w).abs()
                <= 1.0e-11 * area_scale * p_scale
        );
        prop_assert!(
            (area_scaled.conservation_residual_w - area_scale * base.conservation_residual_w).abs()
                <= 1.0e-11 * area_scale * p_scale
        );
        if base.conservation_residual_w > 1.0e-12 * p_scale {
            prop_assert!(
                (area_scaled.relative_conservation_residual - base.relative_conservation_residual).abs()
                    <= 1.0e-10 * base.relative_conservation_residual.max(1.0)
            );
        }

        // 3. Scaling both pressure and velocity by `amp_scale` scales power by `amp_scale^2`.
        let p_int_s: Vec<Complex64> = p_int.iter().map(|&z| z * amp_scale).collect();
        let p_ext_s: Vec<Complex64> = p_ext.iter().map(|&z| z * amp_scale).collect();
        let vel_s: Vec<Complex64> = vel.iter().map(|&z| z * amp_scale).collect();
        let amp_scaled = InterfacePowerLedger::audit(&areas, &p_int_s, &p_ext_s, &vel_s)
            .expect("amp-scaled audit");
        let sq = amp_scale * amp_scale;
        prop_assert!(
            (amp_scaled.interior_active_power_w - sq * base.interior_active_power_w).abs()
                <= 1.0e-11 * sq * p_scale
        );

        // 4. Cyclic vertex shift in ApertureTrace preserves ordered binding and bound audit.
        let faces = aperture_faces();
        let trace_a = ApertureTrace {
            faces: faces
                .iter()
                .zip(&areas)
                .map(|(&nodes, &area_m2)| ApertureFace { nodes, area_m2 })
                .collect(),
            bem_elements: vec![10, 20, 30],
            outward_normal_velocity: true,
        };
        let trace_b = ApertureTrace {
            faces: faces
                .iter()
                .zip(&areas)
                .map(|(&nodes, &area_m2)| ApertureFace {
                    nodes: [nodes[shift % 3], nodes[(shift + 1) % 3], nodes[(shift + 2) % 3]],
                    area_m2,
                })
                .collect(),
            bem_elements: vec![10, 20, 30],
            outward_normal_velocity: true,
        };
        let bound = InterfacePowerLedger::audit_bound_faces(&trace_a, &trace_b, &p_int, &p_ext, &vel)
            .expect("cyclic shift must validate");
        prop_assert_eq!(bound.ledger, base);
        for (i, face) in bound.faces.iter().enumerate() {
            prop_assert!((face.pressure_jump_pa - (p_int[i] - p_ext[i])).norm() <= 1.0e-14);
        }
    }

    /// `CoupledTraceSystem` satisfies exact transpose and Hermitian adjoint reciprocity.
    #[test]
    fn coupled_trace_system_transpose_and_hermitian_reciprocity(
        areas in prop::collection::vec(positive_area_strategy(), 3),
        coupling_scale in complex_strategy(),
        int_entries in prop::collection::vec(complex_strategy(), 25),
        ext_entries in prop::collection::vec(complex_strategy(), 9),
        x in prop::collection::vec(complex_strategy(), 8),
        y in prop::collection::vec(complex_strategy(), 8),
    ) {
        let faces = aperture_faces();
        let (transfer, _) = ConservativeTraceTransfer::try_from_tri3_vertex_faces(&faces, &areas)
            .expect("valid transfer");

        let mut interior = DenseMatrix::from_elem(5, 5, Complex64::default());
        for r in 0..5 {
            for c in 0..5 {
                interior[[r, c]] = int_entries[r * 5 + c];
            }
        }
        let mut exterior = DenseMatrix::from_elem(3, 3, Complex64::default());
        for r in 0..3 {
            for c in 0..3 {
                exterior[[r, c]] = ext_entries[r * 3 + c];
            }
        }

        let system = CoupledTraceSystem {
            interior_operator: interior,
            exterior_operator: exterior,
            transfer,
            coupling_scale,
            convention: CouplingConvention {
                bem: ACOUSTIC_CONVENTION,
                normal_points_out_of_interior: true,
            },
        };
        system.validate().expect("valid coupled trace system");

        let ax = system.apply(&x).expect("apply");
        let aty = system.apply_transpose(&y).expect("apply_transpose");
        let ahy = system.apply_adjoint(&y).expect("apply_adjoint");

        // Transpose reciprocity: sum_i y_i (Ax)_i == sum_j (A^T y)_j x_j
        let lhs_t: Complex64 = y.iter().zip(&ax).map(|(yi, axi)| yi * axi).sum();
        let rhs_t: Complex64 = aty.iter().zip(&x).map(|(atyi, xj)| atyi * xj).sum();
        prop_assert!(
            (lhs_t - rhs_t).norm() <= 1.0e-10 * lhs_t.norm().max(rhs_t.norm()).max(1.0),
            "Transpose reciprocity failed: lhs={lhs_t:?}, rhs={rhs_t:?}"
        );

        // Hermitian reciprocity: <Ax, y> == <x, A^H y>
        let lhs_h: Complex64 = ax.iter().zip(&y).map(|(axi, yi)| axi.conj() * yi).sum();
        let rhs_h: Complex64 = x.iter().zip(&ahy).map(|(xj, ahyj)| xj.conj() * ahyj).sum();
        prop_assert!(
            (lhs_h - rhs_h).norm() <= 1.0e-10 * lhs_h.norm().max(rhs_h.norm()).max(1.0),
            "Hermitian reciprocity failed: lhs={lhs_h:?}, rhs={rhs_h:?}"
        );
    }
}
