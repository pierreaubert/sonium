//! Reciprocal continuous trace operators with shared outgoing-radiation quadrature.
//!
//! All real singular kernels share one evaluation per unordered panel pair.
//! Smooth imaginary kernels use the same positive spherical quadrature of
//! `Im G = k/(16 pi²) integral exp(ik d.(x-y)) dOmega`. Thus the imaginary
//! V/K/H block is a Gram matrix of single/double far-field moments before
//! any solve. This is kernel quadrature, not an impedance or eigenvalue repair.
//! Only consistently oriented closed affine Tri3 surfaces are supported.

// Rust guideline compliant 2026-02-21

use super::{
    GalerkinAssemblyError, affine_triangle_geometry, galerkin_pair_with_basis, get_element_coords,
    quadratic_curl_coefficients, validate_continuous_linear_layout,
    validate_continuous_quadratic_layout,
};
use crate::core::{
    integration::gauss::gauss_legendre,
    types::{BasisOrder, Element, PhysicsParams},
};
use num_complex::Complex64;
use sonium_solvers::dense::DenseMatrix;
use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

/// Explicit lower-order integration for well-separated, electrically small panels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeparatedPairQuadrature {
    /// Tensor order for admitted separated real-kernel pairs, at least two.
    pub far_order: usize,
    /// Minimum bounding-box gap divided by the larger panel diameter, at least one.
    pub minimum_separation_ratio: f64,
}

/// Requested radiation moments, near integration and optional separated-pair rule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadiationConsistentQuadrature {
    /// Order for touching/near pairs, radiation moments and receiver fields.
    pub triangle_order: usize,
    /// Gauss polar order with twice as many azimuth directions.
    pub angular_order: usize,
    /// Explicit real-kernel rule; absence retains fixed-order integration.
    pub separated_pairs: Option<SeparatedPairQuadrature>,
}

/// Explicit dense-reference limits, separate from numerical qualification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RadiationReferenceLimits {
    /// Requested trace capacity, at most 900 (below the 1000-DOF dense ceiling).
    pub max_trace_dofs: usize,
    /// Requested geometric panel capacity, at most 1800.
    pub max_panels: usize,
    /// Planned dense payload budget, at most 256 MiB; not total process RSS.
    pub max_dense_storage_bytes: usize,
}

impl Default for RadiationReferenceLimits {
    fn default() -> Self {
        Self {
            max_trace_dofs: 600,
            max_panels: 1200,
            max_dense_storage_bytes: 256 * 1024 * 1024,
        }
    }
}

impl RadiationReferenceLimits {
    /// Checks trace/panel capacity and plans conservative complex-matrix storage.
    ///
    /// Reserves sixteen dense Complex64 blocks for the kernels, mass/Schur maps,
    /// LU factors and temporary solves. Mesh/source arrays and process/runtime
    /// memory are separate; measure RSS independently. This bounded reference
    /// stays below 1000 DOFs and does not qualify accelerated/full-band solving.
    ///
    /// # Errors
    /// Rejects invalid/oversized limits, exceeded trace/panel capacity or planned
    /// dense payload above the caller's budget, before operator allocation.
    pub fn check_capacity(
        self,
        dofs: usize,
        panels: usize,
    ) -> Result<usize, GalerkinAssemblyError> {
        if !(1..=900).contains(&self.max_trace_dofs)
            || !(1..=1800).contains(&self.max_panels)
            || !(1..=256 * 1024 * 1024).contains(&self.max_dense_storage_bytes)
            || dofs == 0
            || dofs > self.max_trace_dofs
            || panels == 0
            || panels > self.max_panels
        {
            return Err(GalerkinAssemblyError::RadiationReferenceCapacity);
        }
        // Sixteen complex dense blocks cover planned trace/LU payload; this
        // is deliberately more conservative than the three core kernels alone.
        let bytes = dofs
            .saturating_mul(dofs)
            .saturating_mul(16)
            .saturating_mul(std::mem::size_of::<Complex64>());
        if bytes > self.max_dense_storage_bytes {
            return Err(GalerkinAssemblyError::RadiationReferenceCapacity);
        }
        Ok(bytes)
    }
}

/// Closed-surface operators sharing one outgoing-radiation Gram quadrature.
#[derive(Debug)]
pub struct RadiationConsistentOperators {
    /// Single-layer weak operator V.
    pub single_layer: DenseMatrix<Complex64>,
    /// Source-normal double-layer weak operator K.
    pub double_layer: DenseMatrix<Complex64>,
    /// Mixed-normal weak operator H, the negative of the usual positive W.
    pub hypersingular: DenseMatrix<Complex64>,
    /// Actual unordered real-kernel pair count at each executed triangle order.
    pub real_pair_order_counts: BTreeMap<usize, usize>,
    /// Sum of order-to-the-fourth pair work, including the trace basis factor.
    pub real_pair_work_units: usize,
}

/// Compatibility name for the original continuous linear trace operators.
pub type RadiationConsistentP1Operators = RadiationConsistentOperators;

/// Assembles reciprocal P1 kernels using positive shared radiation quadrature.
///
/// `angular_order` uses that many Gauss-Legendre polar nodes and twice as
/// many uniform azimuths. `gauss_order` controls both singular panel-pair
/// integration and smooth triangle Fourier moments. V/H reciprocity follows
/// from evaluating each unordered pair once, without averaging assembled
/// matrices. Real K and its reverse use the two normal-derivative channels
/// of that same pair evaluation, retaining principal-value charts.
/// This bounded dense reference does not remove single-layer resonances.
/// The conjugate Green-function sign conjugates all three operators.
///
/// # Errors
/// Rejects invalid physics, orders/budgets, nonconforming or open surfaces,
/// degenerate geometry and nonfinite entries.
pub fn assemble_radiation_consistent_p1(
    elements: &[Element],
    nodes: &[[f64; 3]],
    physics: &PhysicsParams,
    gauss_order: usize,
    angular_order: usize,
    global_dof_count: usize,
) -> Result<RadiationConsistentP1Operators, GalerkinAssemblyError> {
    assemble_radiation_consistent_with_quadrature(
        elements,
        nodes,
        physics,
        RadiationConsistentQuadrature {
            triangle_order: gauss_order,
            angular_order,
            separated_pairs: None,
        },
        global_dof_count,
        BasisOrder::Linear,
    )
}

/// Assembles continuous quadratic kernels with the same discrete radiation identity.
///
/// Tri3 geometry stays affine. Six local pressure/auxiliary coefficients use
/// shared vertex and edge DOFs in order 0, 1, 2, 01, 12, 20. Quadratic
/// surface curls are linear: their integrals reuse the quadratic G moments
/// through exact polynomial restriction, without another kernel sweep.
/// Pair work counts four times the P1 basis-entry work. No physical load is
/// averaged or clipped, and single-layer resonances remain a limitation.
///
/// # Errors
/// Rejects invalid physics, nonconforming/open traces, exceeded dense/work
/// budgets, degenerate geometry and nonfinite entries.
pub fn assemble_radiation_consistent_p2(
    elements: &[Element],
    nodes: &[[f64; 3]],
    physics: &PhysicsParams,
    gauss_order: usize,
    angular_order: usize,
    global_dof_count: usize,
) -> Result<RadiationConsistentOperators, GalerkinAssemblyError> {
    assemble_radiation_consistent_with_quadrature(
        elements,
        nodes,
        physics,
        RadiationConsistentQuadrature {
            triangle_order: gauss_order,
            angular_order,
            separated_pairs: None,
        },
        global_dof_count,
        BasisOrder::Quadratic,
    )
}

/// Assembles continuous traces with an explicit geometry-based pair-order policy.
///
/// Only real kernels use the separated order. A pair must have bounding-box
/// gap at least the requested ratio times its larger diameter, and
/// `abs(k) * max_diameter <= 1`. Touching pairs always retain the near order.
/// Positive radiation moments retain the requested triangle/angular orders.
/// This geometric rule is not an acoustic error estimator: callers must
/// compare against fixed-order references in their declared frequency domain.
/// Actual pair work is checked before dense operator allocation.
///
/// # Errors
/// Rejects unsupported bases, invalid orders/policy, nonconforming geometry,
/// exceeded dense/work budgets and nonfinite integrated entries.
pub fn assemble_radiation_consistent_with_quadrature(
    elements: &[Element],
    nodes: &[[f64; 3]],
    physics: &PhysicsParams,
    quadrature: RadiationConsistentQuadrature,
    global_dof_count: usize,
    basis: BasisOrder,
) -> Result<RadiationConsistentOperators, GalerkinAssemblyError> {
    assemble_radiation_consistent_with_limits(
        elements,
        nodes,
        physics,
        quadrature,
        global_dof_count,
        basis,
        RadiationReferenceLimits::default(),
    )
}

/// Assembles an explicitly bounded dense reference with caller-declared capacity.
///
/// Default entry points retain 600 trace DOFs and 1200 panels. Explicit limits
/// can request at most 900 DOFs/1800 panels with a checked dense storage ledger.
/// The pair and radiation Gram work budgets remain 200 million each. Every
/// enlarged study requires independent accuracy and runtime/memory evidence.
///
/// # Errors
/// Rejects invalid capacity/storage, unsupported basis, invalid physics/policy,
/// nonconforming geometry and exceeded unchanged quadrature-work budgets.
pub fn assemble_radiation_consistent_with_limits(
    elements: &[Element],
    nodes: &[[f64; 3]],
    physics: &PhysicsParams,
    quadrature: RadiationConsistentQuadrature,
    global_dof_count: usize,
    basis: BasisOrder,
    limits: RadiationReferenceLimits,
) -> Result<RadiationConsistentOperators, GalerkinAssemblyError> {
    limits.check_capacity(global_dof_count, elements.len())?;
    let RadiationConsistentQuadrature {
        triangle_order: gauss_order,
        angular_order,
        separated_pairs,
    } = quadrature;
    if !matches!(basis, BasisOrder::Linear | BasisOrder::Quadratic) {
        return Err(GalerkinAssemblyError::UnsupportedBasisOrder { basis });
    }
    if let Some(policy) = separated_pairs
        && (!(2..=gauss_order).contains(&policy.far_order)
            || !policy.minimum_separation_ratio.is_finite()
            || policy.minimum_separation_ratio < 1.)
    {
        return Err(GalerkinAssemblyError::InvalidSeparatedPairQuadrature);
    }
    let local_count = if basis == BasisOrder::Quadratic { 6 } else { 3 };
    let basis_work_factor = if basis == BasisOrder::Quadratic { 4 } else { 1 };
    // Count the actual unordered pair sweep, shared by all real kernels;
    // there is no separate ordered K sweep. Cap the three Gram blocks too.
    if !(2..=10).contains(&gauss_order)
        || !(2..=24).contains(&angular_order)
        || global_dof_count.pow(2) * 6 * angular_order.pow(2) > 200_000_000
    {
        return Err(GalerkinAssemblyError::RadiationAssemblyBudget);
    }
    physics.validate()?;
    let active = if basis == BasisOrder::Quadratic {
        validate_continuous_quadratic_layout(elements, nodes, global_dof_count, true)?
    } else {
        validate_continuous_linear_layout(elements, nodes, global_dof_count, true)?
    };
    let coordinates: Vec<_> = active
        .iter()
        .map(|&i| get_element_coords(&elements[i], nodes))
        .collect();
    let geometry = active
        .iter()
        .enumerate()
        .map(|(i, &e)| affine_triangle_geometry(&coordinates[i], e))
        .collect::<Result<Vec<_>, _>>()?;
    let bounds: Vec<_> = coordinates
        .iter()
        .map(|x| {
            let vertices: [[f64; 3]; 3] =
                std::array::from_fn(|i| std::array::from_fn(|a| x[[i, a]]));
            PanelBounds::new(&vertices)
        })
        .collect();
    let pair_order = |a: usize, b: usize| {
        separated_pairs.map_or(gauss_order, |policy| {
            if bounds[a].admits_far(&bounds[b], policy, physics.wave_number) {
                policy.far_order
            } else {
                gauss_order
            }
        })
    };
    let mut real_pair_order_counts = BTreeMap::new();
    let mut real_pair_work_units = 0usize;
    for a in 0..active.len() {
        for b in a..active.len() {
            let order = pair_order(a, b);
            real_pair_work_units =
                real_pair_work_units.saturating_add(order.pow(4).saturating_mul(basis_work_factor));
            if real_pair_work_units > 200_000_000 {
                return Err(GalerkinAssemblyError::RadiationAssemblyBudget);
            }
            *real_pair_order_counts.entry(order).or_insert(0) += 1;
        }
    }
    let mut v = DenseMatrix::<Complex64>::zeros(global_dof_count, global_dof_count);
    let mut h = DenseMatrix::<Complex64>::zeros(global_dof_count, global_dof_count);
    let mut k = DenseMatrix::<Complex64>::zeros(global_dof_count, global_dof_count);
    let curls: Vec<_> = geometry
        .iter()
        .map(|g| quadratic_curl_coefficients(g.curls))
        .collect();
    let k2 = physics.wave_number.powi(2);
    for (a, &first) in active.iter().enumerate() {
        for (b, &second) in active.iter().enumerate().skip(a) {
            let order = pair_order(a, b);
            let pair = if a == b {
                crate::core::integration::duffy::galerkin_reciprocal_self_triangle_with_basis(
                    &coordinates[a],
                    physics,
                    local_count,
                    order,
                )
            } else {
                galerkin_pair_with_basis(
                    &elements[first],
                    &elements[second],
                    &coordinates[a],
                    &coordinates[b],
                    physics,
                    local_count,
                    order,
                )
            };
            let constant = pair
                .basis_results
                .iter()
                .flatten()
                .map(|e| e.g_integral.re)
                .sum::<f64>();
            let normal_dot = dot(geometry[a].normal, geometry[b].normal);
            let linear_g = if basis == BasisOrder::Quadratic {
                Some(linear_moments(&pair))
            } else {
                None
            };
            for i in 0..local_count {
                for j in 0..local_count {
                    if a == b && j < i {
                        continue;
                    }
                    let row = elements[first].dof_addresses[i];
                    let column = elements[second].dof_addresses[j];
                    let single = pair.basis_results[i][j].g_integral.re;
                    if a != b {
                        // K is not symmetric. Reversing integration domains
                        // uses the other physical normal derivative, not the
                        // same value or an average of assembled entries.
                        k[[row, column]].re += pair.basis_results[i][j].dg_dn_integral.re;
                        k[[column, row]].re += pair.basis_results[i][j].dg_dnx_integral.re;
                    }
                    let curl_integral = if let Some(linear_g) = &linear_g {
                        (0..3)
                            .flat_map(|l| (0..3).map(move |m| (l, m)))
                            .map(|(l, m)| dot(curls[a][i][l], curls[b][j][m]) * linear_g[l][m])
                            .sum::<f64>()
                    } else {
                        dot(geometry[a].curls[i], geometry[b].curls[j]) * constant
                    };
                    let hyper = -curl_integral + k2 * normal_dot * single;
                    v[[row, column]].re += single;
                    h[[row, column]].re += hyper;
                    // Off-panel domains both occur even when global DOFs
                    // coincide. Self-panel diagonals occur only once.
                    if a != b || i != j {
                        v[[column, row]].re += single;
                        h[[column, row]].re += hyper;
                    }
                }
            }
        }
    }

    let (polar, polar_weights) = gauss_legendre(angular_order);
    let (triangle, triangle_weights) = gauss_legendre(gauss_order);
    let azimuth_count = 2 * angular_order;
    let azimuth_weight = TAU / azimuth_count as f64;
    // Translation only adds a common unit phase to the moments. Centering
    // prevents unnecessary phase loss for meshes far from the origin.
    let origin = nodes[elements[active[0]].connectivity[0]];
    for (&mu, &mu_weight) in polar.iter().zip(&polar_weights) {
        for azimuth in 0..azimuth_count {
            let phi = azimuth as f64 * azimuth_weight;
            let radius = (1. - mu * mu).sqrt();
            let direction = [radius * phi.cos(), radius * phi.sin(), mu];
            let mut single = vec![Complex64::new(0., 0.); global_dof_count];
            let mut double = single.clone();
            for (a, &index) in active.iter().enumerate() {
                let element = &elements[index];
                let vertices: [[f64; 3]; 3] =
                    std::array::from_fn(|i| nodes[element.connectivity[i]]);
                let edge1: [f64; 3] = std::array::from_fn(|i| vertices[1][i] - vertices[0][i]);
                let edge2: [f64; 3] = std::array::from_fn(|i| vertices[2][i] - vertices[0][i]);
                let cross = [
                    edge1[1] * edge2[2] - edge1[2] * edge2[1],
                    edge1[2] * edge2[0] - edge1[0] * edge2[2],
                    edge1[0] * edge2[1] - edge1[1] * edge2[0],
                ];
                let jacobian = dot(cross, cross).sqrt();
                let derivative = Complex64::new(
                    0.,
                    -physics.wave_number * dot(direction, geometry[a].normal),
                );
                for (&u, &wu) in triangle.iter().zip(&triangle_weights) {
                    let u = (u + 1.) * 0.5;
                    for (&z, &wz) in triangle.iter().zip(&triangle_weights) {
                        let z = (z + 1.) * 0.5;
                        let barycentric = [1. - u, u * (1. - z), u * z];
                        let values = continuous_triangle_trace_values(barycentric, basis);
                        let point = std::array::from_fn(|i| {
                            (0..3)
                                .map(|j| barycentric[j] * (vertices[j][i] - origin[i]))
                                .sum::<f64>()
                        });
                        let moment = Complex64::from_polar(
                            jacobian * u * wu * wz * 0.25,
                            -physics.wave_number * dot(direction, point),
                        );
                        for (i, &basis) in values.iter().take(local_count).enumerate() {
                            let dof = element.dof_addresses[i];
                            single[dof] += moment * basis;
                            double[dof] += derivative * moment * basis;
                        }
                    }
                }
            }
            let weight = physics.harmonic_factor * physics.wave_number / (16. * PI * PI)
                * mu_weight
                * azimuth_weight;
            for i in 0..global_dof_count {
                for j in i..global_dof_count {
                    let vi = weight * (single[i].conj() * single[j]).re;
                    let hi = weight * (double[i].conj() * double[j]).re;
                    v[[i, j]].im += vi;
                    h[[i, j]].im += hi;
                    if i != j {
                        v[[j, i]].im += vi;
                        h[[j, i]].im += hi;
                    }
                }
                for j in 0..global_dof_count {
                    k[[i, j]].im += weight * (single[i].conj() * double[j]).re;
                }
            }
        }
    }
    for i in 0..global_dof_count {
        for j in 0..global_dof_count {
            if !v[[i, j]].is_finite() || !k[[i, j]].is_finite() || !h[[i, j]].is_finite() {
                return Err(GalerkinAssemblyError::NonFiniteEntry { row: i, column: j });
            }
        }
    }
    Ok(RadiationConsistentOperators {
        single_layer: v,
        double_layer: k,
        hypersingular: h,
        real_pair_order_counts,
        real_pair_work_units,
    })
}

#[derive(Debug)]
struct PanelBounds {
    lower: [f64; 3],
    upper: [f64; 3],
    diameter: f64,
}

impl PanelBounds {
    fn new(vertices: &[[f64; 3]]) -> Self {
        Self {
            lower: std::array::from_fn(|a| {
                vertices.iter().map(|p| p[a]).fold(f64::INFINITY, f64::min)
            }),
            upper: std::array::from_fn(|a| {
                vertices
                    .iter()
                    .map(|p| p[a])
                    .fold(f64::NEG_INFINITY, f64::max)
            }),
            diameter: [(0, 1), (1, 2), (2, 0)]
                .into_iter()
                .map(|(i, j)| {
                    (0..3).fold(0_f64, |length, a| {
                        length.hypot(vertices[i][a] - vertices[j][a])
                    })
                })
                .fold(0_f64, f64::max),
        }
    }

    fn admits_far(&self, other: &Self, policy: SeparatedPairQuadrature, wave_number: f64) -> bool {
        let diameter = self.diameter.max(other.diameter);
        let gap = (0..3).fold(0_f64, |gap, a| {
            gap.hypot(
                (self.lower[a] - other.upper[a])
                    .max(other.lower[a] - self.upper[a])
                    .max(0.),
            )
        });
        wave_number.abs() * diameter <= 1. && gap >= policy.minimum_separation_ratio * diameter
    }
}

/// Evaluates continuous affine-triangle Lagrange traces without allocating.
///
/// Active entries are one, three or six for constant, linear or quadratic
/// order. Quadratic ordering is vertices followed by edges 01, 12, 20.
/// Barycentric coordinates are neither clamped nor normalized; checked
/// assembly/evaluation callers validate their geometry. This differs from
/// the shifted discontinuous linear TBEM basis used by collocation.
pub fn continuous_triangle_trace_values(l: [f64; 3], basis: BasisOrder) -> [f64; 6] {
    if basis == BasisOrder::Constant {
        return [1., 0., 0., 0., 0., 0.];
    }
    if basis == BasisOrder::Quadratic {
        [
            l[0] * (2. * l[0] - 1.),
            l[1] * (2. * l[1] - 1.),
            l[2] * (2. * l[2] - 1.),
            4. * l[0] * l[1],
            4. * l[1] * l[2],
            4. * l[2] * l[0],
        ]
    } else {
        [l[0], l[1], l[2], 0., 0., 0.]
    }
}

fn linear_moments(pair: &super::GalerkinIntegrationResult) -> [[f64; 3]; 3] {
    // lambda_i = phi_i + (phi_ij + phi_ik)/2 in the quadratic basis.
    let lift = [
        [1., 0., 0., 0.5, 0., 0.5],
        [0., 1., 0., 0.5, 0.5, 0.],
        [0., 0., 1., 0., 0.5, 0.5],
    ];
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            (0..6)
                .flat_map(|a| (0..6).map(move |b| (a, b)))
                .map(|(a, b)| lift[i][a] * pair.basis_results[a][b].g_integral.re * lift[j][b])
                .sum()
        })
    })
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{
        assembly::galerkin::assemble_galerkin_double_layer_with_global_dofs, types::BasisOrder,
    };

    #[test]
    fn explicit_reference_capacity_checks_storage_without_relaxing_default_limits() {
        let ordinary = RadiationReferenceLimits::default();
        assert_eq!(
            ordinary
                .check_capacity(600, 1200)
                .expect("default boundary"),
            92_160_000
        );
        assert!(ordinary.check_capacity(601, 1200).is_err());
        assert!(ordinary.check_capacity(600, 1201).is_err());
        let larger = RadiationReferenceLimits {
            max_trace_dofs: 900,
            max_panels: 1800,
            ..ordinary
        };
        assert_eq!(
            larger.check_capacity(900, 1800).expect("explicit boundary"),
            207_360_000
        );
        assert!(larger.check_capacity(901, 1800).is_err());
        assert!(larger.check_capacity(900, 1801).is_err());
        assert!(
            (RadiationReferenceLimits {
                max_dense_storage_bytes: 207_359_999,
                ..larger
            })
            .check_capacity(900, 1800)
            .is_err()
        );
        for invalid in [
            RadiationReferenceLimits {
                max_trace_dofs: usize::MAX,
                ..larger
            },
            RadiationReferenceLimits {
                max_panels: 0,
                ..larger
            },
            RadiationReferenceLimits {
                max_dense_storage_bytes: 256 * 1024 * 1024 + 1,
                ..larger
            },
        ] {
            assert!(invalid.check_capacity(12, 20).is_err());
        }
    }

    #[test]
    fn separated_rule_uses_true_gap_and_preserves_radiation_moments() {
        let a = PanelBounds::new(&[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]);
        let b = PanelBounds::new(&[[4., 0., 0.], [5., 0., 0.], [4., 1., 0.]]);
        let policy = SeparatedPairQuadrature {
            far_order: 3,
            minimum_separation_ratio: 2.,
        };
        assert!(a.admits_far(&b, policy, 0.1));
        assert!(b.admits_far(&a, policy, 0.1));
        assert!(!a.admits_far(&a, policy, 0.1));
        assert!(!a.admits_far(&b, policy, 1.));
        let touching = PanelBounds::new(&[[1., 0., 0.], [2., 0., 0.], [1., 1., 0.]]);
        assert!(!a.admits_far(&touching, policy, 0.1));

        let mut mesh = crate::core::mesh::generators::generate_icosphere_mesh(0.1, 1);
        for e in &mut mesh.elements {
            e.dof_addresses = e.connectivity.clone();
        }
        let physics = PhysicsParams::try_new(120., 343., 1.21, false).expect("air");
        let n = mesh.nodes.len();
        let fixed =
            assemble_radiation_consistent_p1(&mesh.elements, &mesh.nodes, &physics, 5, 8, n)
                .expect("fixed");
        let config = RadiationConsistentQuadrature {
            triangle_order: 5,
            angular_order: 8,
            separated_pairs: Some(policy),
        };
        let mixed = assemble_radiation_consistent_with_quadrature(
            &mesh.elements,
            &mesh.nodes,
            &physics,
            config,
            n,
            BasisOrder::Linear,
        )
        .expect("separated");
        assert!(mixed.real_pair_order_counts[&3] > 0);
        assert!(mixed.real_pair_order_counts[&5] > 0);
        assert_eq!(
            mixed.real_pair_order_counts.values().sum::<usize>(),
            mesh.elements.len() * (mesh.elements.len() + 1) / 2
        );
        assert_eq!(
            mixed.real_pair_work_units,
            mixed
                .real_pair_order_counts
                .iter()
                .map(|(order, count)| count * order.pow(4))
                .sum::<usize>()
        );
        assert!(mixed.real_pair_work_units < fixed.real_pair_work_units);
        for (exact, actual) in [
            (&fixed.single_layer, &mixed.single_layer),
            (&fixed.double_layer, &mixed.double_layer),
            (&fixed.hypersingular, &mixed.hypersingular),
        ] {
            let scale = exact
                .as_slice()
                .iter()
                .map(|z| z.norm())
                .fold(0_f64, f64::max);
            let error = exact
                .as_slice()
                .iter()
                .zip(actual.as_slice())
                .map(|(a, b)| {
                    assert_eq!(a.im, b.im, "radiation moments must retain near order");
                    (a - b).norm()
                })
                .fold(0_f64, f64::max)
                / scale;
            assert!(error < 1e-3, "separated/fixed operator error {error}");
        }
        for bad in [
            SeparatedPairQuadrature {
                far_order: 1,
                ..policy
            },
            SeparatedPairQuadrature {
                far_order: 6,
                ..policy
            },
            SeparatedPairQuadrature {
                minimum_separation_ratio: f64::NAN,
                ..policy
            },
            SeparatedPairQuadrature {
                minimum_separation_ratio: 0.5,
                ..policy
            },
        ] {
            assert_eq!(
                assemble_radiation_consistent_with_quadrature(
                    &mesh.elements,
                    &mesh.nodes,
                    &physics,
                    RadiationConsistentQuadrature {
                        separated_pairs: Some(bad),
                        ..config
                    },
                    n,
                    BasisOrder::Linear
                )
                .expect_err("invalid policy"),
                GalerkinAssemblyError::InvalidSeparatedPairQuadrature
            );
        }
    }

    #[test]
    fn quadratic_restriction_recovers_linear_trace_operators() {
        use std::collections::BTreeMap;
        let mut linear = crate::core::mesh::generators::generate_icosphere_mesh(0.1, 0);
        for e in &mut linear.elements {
            e.dof_addresses = e.connectivity.clone();
        }
        let mut quadratic = linear.elements.clone();
        let mut edges = BTreeMap::new();
        let mut count = linear.nodes.len();
        for e in &mut quadratic {
            let t = &e.connectivity;
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let dof = *edges.entry((a.min(b), a.max(b))).or_insert_with(|| {
                    let n = count;
                    count += 1;
                    n
                });
                e.dof_addresses.push(dof);
            }
        }
        let physics = PhysicsParams::try_new(120., 343., 1.21, false).expect("air");
        let p1 = assemble_radiation_consistent_p1(
            &linear.elements,
            &linear.nodes,
            &physics,
            6,
            8,
            linear.nodes.len(),
        )
        .expect("P1");
        let p2 = assemble_radiation_consistent_p2(&quadratic, &linear.nodes, &physics, 6, 8, count)
            .expect("P2");
        let direct_v = super::super::assemble_galerkin_single_layer_with_global_dofs(
            &quadratic,
            &linear.nodes,
            &physics,
            BasisOrder::Quadratic,
            6,
            count,
        )
        .expect("direct P2 V");
        let direct_k = assemble_galerkin_double_layer_with_global_dofs(
            &quadratic,
            &linear.nodes,
            &physics,
            BasisOrder::Quadratic,
            6,
            count,
        )
        .expect("direct P2 K")
        .double_layer;
        let direct_h = super::super::assemble_galerkin_hypersingular_with_global_dofs(
            &quadratic,
            &linear.nodes,
            &physics,
            BasisOrder::Quadratic,
            6,
            count,
        )
        .expect("direct P2 H")
        .hypersingular;
        for (name, actual, direct) in [
            ("V", &p2.single_layer, direct_v),
            ("K", &p2.double_layer, direct_k),
            ("H", &p2.hypersingular, direct_h),
        ] {
            let scale = direct
                .as_slice()
                .iter()
                .map(|z| z.im.abs())
                .fold(0_f64, f64::max);
            let error = actual
                .as_slice()
                .iter()
                .zip(direct.as_slice())
                .map(|(a, b)| (a.im - b.im).abs())
                .fold(0_f64, f64::max)
                / scale;
            assert!(
                error < 5e-6,
                "P2 {name} shared/direct imaginary relative error {error}"
            );
        }
        let mut prolongation = vec![Vec::new(); count];
        for (i, row) in prolongation.iter_mut().take(linear.nodes.len()).enumerate() {
            row.push((i, 1.));
        }
        for ((a, b), i) in edges {
            prolongation[i] = vec![(a, 0.5), (b, 0.5)];
        }
        for (name, coarse, fine) in [
            ("V", p1.single_layer, p2.single_layer),
            ("K", p1.double_layer, p2.double_layer),
            ("H", p1.hypersingular, p2.hypersingular),
        ] {
            let mut restricted =
                DenseMatrix::<Complex64>::zeros(linear.nodes.len(), linear.nodes.len());
            for r in 0..count {
                for s in 0..count {
                    for &(i, wi) in &prolongation[r] {
                        for &(j, wj) in &prolongation[s] {
                            restricted[[i, j]] += wi * wj * fine[[r, s]];
                        }
                    }
                }
            }
            let scale = coarse
                .as_slice()
                .iter()
                .map(|v| v.norm())
                .fold(0_f64, f64::max);
            let error = coarse
                .as_slice()
                .iter()
                .zip(restricted.as_slice())
                .map(|(a, b)| (a - b).norm())
                .fold(0_f64, f64::max)
                / scale;
            assert!(
                error < 2e-11,
                "{name} P1 restriction relative error {error}"
            );
        }
        let mut open = quadratic.clone();
        open.pop();
        assert!(
            assemble_radiation_consistent_p2(&open, &linear.nodes, &physics, 4, 8, count).is_err()
        );
        assert!(
            assemble_radiation_consistent_p2(&quadratic, &linear.nodes, &physics, 4, 8, 601)
                .is_err()
        );
    }

    #[test]
    fn shared_imaginary_kernels_agree_with_direct_helmholtz_integrals() {
        let mut mesh = crate::core::mesh::generators::generate_icosphere_mesh(0.1, 0);
        for element in &mut mesh.elements {
            element.dof_addresses = element.connectivity.clone();
        }
        let physics = PhysicsParams::try_new(500., 343., 1.21, false).expect("air");
        let n = mesh.nodes.len();
        let shared =
            assemble_radiation_consistent_p1(&mesh.elements, &mesh.nodes, &physics, 6, 10, n)
                .expect("shared kernels");
        let v = super::super::assemble_galerkin_single_layer_with_global_dofs(
            &mesh.elements,
            &mesh.nodes,
            &physics,
            BasisOrder::Linear,
            6,
            n,
        )
        .expect("direct V");
        let k = assemble_galerkin_double_layer_with_global_dofs(
            &mesh.elements,
            &mesh.nodes,
            &physics,
            BasisOrder::Linear,
            6,
            n,
        )
        .expect("direct K")
        .double_layer;
        let k_scale = k
            .as_slice()
            .iter()
            .map(|v| v.re.abs())
            .fold(0_f64, f64::max);
        let k_difference = shared
            .double_layer
            .as_slice()
            .iter()
            .zip(k.as_slice())
            .map(|(a, b)| (a.re - b.re).abs())
            .fold(0_f64, f64::max)
            / k_scale;
        assert!(
            k_difference < 1e-4,
            "one-sweep real K versus independent ordered charts: {k_difference}"
        );
        let h = super::super::assemble_galerkin_hypersingular_with_global_dofs(
            &mesh.elements,
            &mesh.nodes,
            &physics,
            BasisOrder::Linear,
            6,
            n,
        )
        .expect("weak H")
        .hypersingular;
        for (name, actual, reference) in [
            ("V", &shared.single_layer, &v),
            ("K", &shared.double_layer, &k),
            ("H", &shared.hypersingular, &h),
        ] {
            let scale = reference
                .as_slice()
                .iter()
                .map(|z| z.im.abs())
                .fold(0_f64, f64::max);
            let error = actual
                .as_slice()
                .iter()
                .zip(reference.as_slice())
                .map(|(a, b)| (a.im - b.im).abs())
                .fold(0_f64, f64::max)
                / scale;
            assert!(
                error < 5e-6,
                "{name} imaginary kernel relative error {error}"
            );
        }
        let mut conjugate_physics = physics.clone();
        conjugate_physics.harmonic_factor = -1.;
        conjugate_physics.pressure_factor = -physics.pressure_factor;
        let conjugate = assemble_radiation_consistent_p1(
            &mesh.elements,
            &mesh.nodes,
            &conjugate_physics,
            6,
            10,
            n,
        )
        .expect("conjugate Green convention");
        for (positive, negative) in [
            (&shared.single_layer, &conjugate.single_layer),
            (&shared.double_layer, &conjugate.double_layer),
            (&shared.hypersingular, &conjugate.hypersingular),
        ] {
            for (a, b) in positive.as_slice().iter().zip(negative.as_slice()) {
                assert!((a.conj() - b).norm() <= 1e-14 * a.norm().max(1e-30));
            }
        }
        assert!(
            assemble_radiation_consistent_p1(
                &mesh.elements,
                &mesh.nodes,
                &physics,
                6,
                usize::MAX,
                n
            )
            .is_err()
        );
        mesh.elements.pop();
        assert!(matches!(
            assemble_radiation_consistent_p1(&mesh.elements, &mesh.nodes, &physics, 4, 8, n),
            Err(GalerkinAssemblyError::OpenHypersingularSurface { .. })
        ));
    }
}
