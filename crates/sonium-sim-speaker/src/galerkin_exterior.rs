//! Bounded rigid-wall exterior reference using a symmetric Galerkin trace operator.
//!
//! Continuous P1/P2 pressure and auxiliary traces use the existing single-layer,
//! double-layer and weak hypersingular integrators. Prescribed aperture flows
//! enter through exact triangle integrals, without smoothing aperture edges.
//! This reference is not a Burton–Miller replacement or a qualified full-band
//! solver: single-layer interior resonances and dense scaling remain limitations.

// Rust guideline compliant 2026-02-21

use crate::mesh_gen::{MeshRegion, SpeakerMesh};
use num_complex::Complex64;
use sonium_bem::core::{
    assembly::galerkin::{
        RadiationConsistentQuadrature, RadiationReferenceLimits,
        assemble_galerkin_double_layer_with_global_dofs,
        assemble_galerkin_hypersingular_with_global_dofs,
        assemble_galerkin_single_layer_with_global_dofs, assemble_radiation_consistent_with_limits,
        continuous_triangle_trace_values,
    },
    types::{BasisOrder, BoundaryCondition, Element, ElementProperty, ElementType, PhysicsParams},
};
use sonium_solvers::{dense::DenseMatrix, direct::lu_factorize};
use sonium_speaker_contract::passive_result::ExteriorAcousticLoadPoint;
use std::collections::BTreeMap;

/// Explicit settings for a bounded exterior reference, not a qualification claim.
#[derive(Debug, Clone, Copy)]
pub struct GalerkinExteriorReferenceConfig {
    /// Continuous pressure/auxiliary degree, one or two.
    pub pressure_degree: usize,
    /// Full near/radiation orders and optional separated real-pair rule.
    pub quadrature: RadiationConsistentQuadrature,
    /// Explicit trace/panel and planned dense storage capacities.
    pub limits: RadiationReferenceLimits,
}

/// Numerical diagnostics; algebraic residuals do not qualify acoustic accuracy.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GalerkinExteriorDiagnostics {
    /// Number of continuous surface pressure DOFs.
    pub pressure_dofs: usize,
    /// Geometric vertices, excluding quadratic trace-edge coordinates.
    pub geometric_nodes: usize,
    /// Actual continuous pressure and auxiliary trace degree, one or two.
    pub pressure_degree: usize,
    /// Actual trace capacity admitted by this entry point.
    pub reference_trace_dof_limit: usize,
    /// Actual panel capacity admitted by this entry point.
    pub reference_panel_limit: usize,
    /// Conservative planned storage for sixteen dense Complex64 blocks.
    pub planned_dense_storage_bytes: usize,
    /// Caller-declared dense payload budget, excluding process/runtime memory.
    pub dense_storage_budget_bytes: usize,
    /// Number of planar triangles in the actual surface.
    pub triangles: usize,
    /// Requested Duffy/Sauter–Schwab/tensor quadrature order.
    pub quadrature_order: usize,
    /// Shared outgoing-radiation angular order, absent for the original charts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub radiation_angular_order: Option<usize>,
    /// Actual unordered panel-pair evaluations shared by the real V/K/H kernels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub real_kernel_pair_evaluations: Option<usize>,
    /// Sum of executed pair orders to the fourth, times the basis-work factor.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub real_kernel_pair_work_units: Option<usize>,
    /// Actual unordered pair counts at each executed real-kernel order.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub real_kernel_pair_order_counts: Option<BTreeMap<usize, usize>>,
    /// Explicit separated-pair order, absent for fixed-order assembly.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub separated_pair_far_order: Option<usize>,
    /// Requested bounding-box gap/diameter ratio for separated real kernels.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub separated_pair_minimum_ratio: Option<f64>,
    /// True residual of V times the auxiliary trace map minus C.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub auxiliary_trace_relative_residual: Option<f64>,
    /// Area-weighted constant-pressure double-layer trace; approaches -1/2 as k tends to zero.
    pub constant_double_layer_area_mean: [f64; 2],
    /// Integral of the hypersingular form acting on constant pressure.
    pub constant_hypersingular_integral_m: [f64; 2],
    /// Raw single-layer complex transpose symmetry defect.
    pub single_layer_transpose_relative_defect: f64,
    /// Raw composed trace-operator complex transpose symmetry defect.
    pub trace_transpose_relative_defect: f64,
    /// Largest independently reconstructed unit-source linear residual.
    pub maximum_linear_relative_residual: f64,
    /// Largest source-map complex transpose symmetry defect.
    pub load_transpose_relative_defect: f64,
}

/// A rigid, closed, bounded exterior pressure/volume-flow reference.
///
/// Uses RMS exp(+i omega t) at the public boundary. Source columns correspond
/// to actual mesh regions, and each source has its own polygonal area.
/// It never symmetrizes or clips the returned load matrix. The existing weak
/// hypersingular integrator averages touching-chart quadrature asymmetry;
/// independent quadrature and mesh comparisons remain necessary.
#[derive(Debug)]
pub struct GalerkinExteriorOperator {
    /// Exact matrix produced by this discretization, not acceptance evidence.
    load: ExteriorAcousticLoadPoint,
    /// True numerical diagnostics for this assembly and its source solves.
    diagnostics: GalerkinExteriorDiagnostics,
    /// Per-source continuous nodal boundary pressure, RMS exp(+i omega t).
    unit_boundary_pressure_rms_pa: Vec<Vec<[f64; 2]>>,
    /// Actual polygonal source areas in square meters.
    source_areas_m2: Vec<f64>,
    nodes: Vec<[f64; 3]>,
    elements: Vec<Element>,
    source_index: Vec<Option<usize>>,
    physics: PhysicsParams,
    trace_matrix: DenseMatrix<Complex64>,
    source_coupling: DenseMatrix<Complex64>,
    /// Optional V^-1 C map used by the shared-radiation reconstruction.
    auxiliary_trace_map: Option<DenseMatrix<Complex64>>,
    trace_basis: BasisOrder,
}

fn root(parents: &[usize], mut index: usize) -> usize {
    while parents[index] != index {
        index = parents[index];
    }
    index
}

fn transpose_defect(matrix: &DenseMatrix<Complex64>) -> f64 {
    let n = matrix.nrows();
    let mut error = 0.0_f64;
    let mut scale = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            error = error.max((matrix[[i, j]] - matrix[[j, i]]).norm());
            scale = scale.max(matrix[[i, j]].norm());
        }
    }
    error / scale.max(1e-30)
}

impl GalerkinExteriorOperator {
    /// Returns the unmodified aperture pressure/volume-flow matrix.
    pub fn load(&self) -> &ExteriorAcousticLoadPoint {
        &self.load
    }

    /// Returns diagnostics from actual assembly and unit solves.
    pub fn diagnostics(&self) -> &GalerkinExteriorDiagnostics {
        &self.diagnostics
    }

    /// Returns exact polygonal source areas in square meters.
    pub fn source_areas_m2(&self) -> &[f64] {
        &self.source_areas_m2
    }

    /// Returns per-source trace nodal boundary pressure in RMS pascals.
    pub fn unit_boundary_pressure_rms_pa(&self) -> &[Vec<[f64; 2]>] {
        &self.unit_boundary_pressure_rms_pa
    }

    /// Returns trace-node coordinates, including shared quadratic edge midpoints.
    pub fn trace_nodes_m(&self) -> &[[f64; 3]] {
        &self.nodes
    }

    /// Returns element trace DOFs in vertex/01/12/20 order.
    pub fn trace_element_dofs(&self) -> impl Iterator<Item = &[usize]> {
        self.elements.iter().map(|e| e.dof_addresses.as_slice())
    }

    /// Samples reusable unit-volume-flow fields at explicit physical receivers.
    ///
    /// Caller-supplied identities label the actual operator column order; the
    /// geometric mesh stores source indices, not names. All unit fields use the
    /// existing checked response path, including residual and exterior-position
    /// admission. The returned content identity is not a pre-solve cache key.
    /// This field transfer does not contain aperture-average loading pressures.
    ///
    /// # Errors
    /// Rejects incomplete/duplicate identities, invalid receiver coverage,
    /// response failures and invalid or nonfinite transfer values.
    pub fn receiver_transfer(
        &self,
        source_ids: &[String],
        receivers_m: &[[f64; 3]],
    ) -> Result<sonium_speaker_contract::coherent_pressure::ExteriorReceiverTransfer, String> {
        if source_ids.len() != self.source_areas_m2.len()
            || source_ids.iter().any(|s| s.trim().is_empty())
            || source_ids
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != source_ids.len()
            || !(1..=4096).contains(&receivers_m.len())
        {
            return Err(
                "receiver transfer requires exact unique source identities and 1..4096 receivers"
                    .into(),
            );
        }
        let mut fields = Vec::with_capacity(source_ids.len());
        // Numerical unit-flow sampling only; this is not an admissible drive
        // level. Use the same modest basis amplitude as the outgoing audits.
        let basis_flow = 1e-5;
        for source in 0..source_ids.len() {
            let mut flow = vec![Complex64::new(0., 0.); source_ids.len()];
            flow[source] = Complex64::new(basis_flow, 0.);
            fields.push(
                self.response(&flow, receivers_m)?
                    .receiver_pressure_rms_pa
                    .iter()
                    .map(|p| [p.re / basis_flow, p.im / basis_flow])
                    .collect(),
            );
        }
        sonium_speaker_contract::coherent_pressure::ExteriorReceiverTransfer::new(
            self.physics.frequency,
            source_ids.to_vec(),
            receivers_m.to_vec(),
            fields,
        )
    }

    /// Composes coherent sources and evaluates their exterior pressure field.
    ///
    /// The original builder uses the exact P0 source-velocity potential. The
    /// shared-radiation builders use their solved auxiliary trace instead,
    /// satisfying the same weak pressure and prescribed-normal-flow equations
    /// as its load operator. Receiver points must lie outside the
    /// surface bounding box; interior/near-boundary classifications are unsupported.
    ///
    /// # Errors
    /// Rejects malformed flows, receiver bounds, nonfinite data and residual failures.
    pub fn response(
        &self,
        flows_rms_m3_per_s: &[Complex64],
        receivers_m: &[[f64; 3]],
    ) -> Result<crate::aperture_exterior::ApertureExteriorResponse, String> {
        let flows = flows_rms_m3_per_s;
        if flows.len() != self.source_areas_m2.len()
            || flows.iter().any(|v| !v.is_finite())
            || receivers_m.len() > 4096
        {
            return Err("Galerkin response requires exact finite source coverage and at most 4096 receivers".into());
        }
        let minimum: [f64; 3] = std::array::from_fn(|a| {
            self.nodes
                .iter()
                .map(|p| p[a])
                .fold(f64::INFINITY, f64::min)
        });
        let maximum: [f64; 3] = std::array::from_fn(|a| {
            self.nodes
                .iter()
                .map(|p| p[a])
                .fold(f64::NEG_INFINITY, f64::max)
        });
        if receivers_m.iter().any(|p| {
            p.iter().any(|v| !v.is_finite())
                || (0..3).all(|a| p[a] >= minimum[a] && p[a] <= maximum[a])
        }) {
            return Err(
                "Galerkin reference receivers must be finite and outside the surface bounding box"
                    .into(),
            );
        }
        let n = self.nodes.len();
        let pressure: Vec<Complex64> = (0..n)
            .map(|i| {
                flows
                    .iter()
                    .enumerate()
                    .map(|(s, q)| {
                        let [re, im] = self.unit_boundary_pressure_rms_pa[s][i];
                        Complex64::new(re, im) * q
                    })
                    .sum::<Complex64>()
                    .conj()
            })
            .collect();
        let rhs: Vec<_> = (0..n)
            .map(|i| {
                Complex64::new(
                    0.,
                    -std::f64::consts::TAU * self.physics.frequency * self.physics.density,
                ) * flows
                    .iter()
                    .enumerate()
                    .map(|(s, q)| self.source_coupling[[i, s]] * q.conj())
                    .sum::<Complex64>()
            })
            .collect();
        let residual = (0..n)
            .map(|i| {
                ((0..n)
                    .map(|j| self.trace_matrix[[i, j]] * pressure[j])
                    .sum::<Complex64>()
                    - rhs[i])
                    .norm_sqr()
            })
            .sum::<f64>()
            .sqrt();
        let scale = rhs.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt();
        if !residual.is_finite() || residual > 1e-20 + 1e-8 * scale {
            return Err("Galerkin coherent response failed the true linear residual gate".into());
        }
        let auxiliary = if let Some(map) = &self.auxiliary_trace_map {
            (0..n)
                .map(|i| (0..n).map(|j| map[[i, j]] * pressure[j]).sum::<Complex64>())
                .collect::<Vec<_>>()
        } else {
            // Original formulation: exact panel-constant prescribed flux.
            self.source_index
                .iter()
                .map(|s| {
                    s.map_or(Complex64::new(0., 0.), |s| {
                        Complex64::new(0., -self.physics.pressure_factor) * flows[s].conj()
                            / self.source_areas_m2[s]
                    })
                })
                .collect()
        };
        let field = self.consistent_trace_field(&pressure, &auxiliary, receivers_m)?;
        Ok(crate::aperture_exterior::ApertureExteriorResponse {
            aperture_pressure_rms_pa: (0..flows.len())
                .map(|s| {
                    (0..n)
                        .map(|i| self.source_coupling[[i, s]] * pressure[i])
                        .sum::<Complex64>()
                        .conj()
                })
                .collect(),
            receiver_pressure_rms_pa: field.into_iter().map(|p| p.conj()).collect(),
        })
    }

    fn consistent_trace_field(
        &self,
        pressure: &[Complex64],
        auxiliary: &[Complex64],
        receivers: &[[f64; 3]],
    ) -> Result<Vec<Complex64>, String> {
        use sonium_bem::core::integration::gauss::gauss_legendre;
        let (points, weights) = gauss_legendre(self.diagnostics.quadrature_order);
        let mut values = vec![Complex64::new(0., 0.); receivers.len()];
        for (element_index, element) in self.elements.iter().enumerate() {
            for (&u, &wu) in points.iter().zip(&weights) {
                let u = (u + 1.) * 0.5;
                for (&z, &wz) in points.iter().zip(&weights) {
                    let z = (z + 1.) * 0.5;
                    let basis = [1. - u, u * (1. - z), u * z];
                    let y: [f64; 3] = std::array::from_fn(|a| {
                        (0..3)
                            .map(|j| basis[j] * self.nodes[element.connectivity[j]][a])
                            .sum()
                    });
                    let trace_values = continuous_triangle_trace_values(basis, self.trace_basis);
                    let p: Complex64 = element
                        .dof_addresses
                        .iter()
                        .zip(&trace_values)
                        .map(|(&dof, &value)| value * pressure[dof])
                        .sum();
                    let t: Complex64 = if self.auxiliary_trace_map.is_some() {
                        element
                            .dof_addresses
                            .iter()
                            .zip(&trace_values)
                            .map(|(&dof, &value)| value * auxiliary[dof])
                            .sum()
                    } else {
                        auxiliary[element_index]
                    };
                    let weight = 2. * element.area * u * wu * wz * 0.25;
                    for (value, x) in values.iter_mut().zip(receivers) {
                        let delta: [f64; 3] = std::array::from_fn(|a| y[a] - x[a]);
                        let r = delta.iter().map(|v| v * v).sum::<f64>().sqrt();
                        let normal = (0..3).map(|a| delta[a] * element.normal[a]).sum::<f64>() / r;
                        let green = Complex64::from_polar(
                            weight / (4. * std::f64::consts::PI * r),
                            self.physics.wave_number * r,
                        );
                        *value += green
                            * (t + Complex64::new(-1. / r, self.physics.wave_number) * normal * p);
                    }
                }
            }
        }
        if values.iter().any(|p| !p.is_finite()) {
            return Err("shared-radiation field quadrature produced nonfinite pressure".into());
        }
        Ok(values)
    }

    /// Assembles the symmetric exterior trace representation and every source load.
    ///
    /// The rigid surface uses `S = -H + Cᵀ V⁻¹ C`, `C = M/2 - K`.
    /// Here Sonium's `H = ∂nx∂ny G` has the opposite sign from the usual positive
    /// Laplace hypersingular operator. With outward body normals and BEM
    /// exp(-i omega t), `S p = -i omega rho B Q`; B integrates P1 tests against
    /// each unit-volume-flow aperture. The modeling convention is its conjugate.
    ///
    /// # Errors
    /// Rejects invalid medium/frequency, open/inward/nonmanifold geometry, source
    /// coverage, dense budgets, singular operators and nonfinite/failed residuals.
    pub fn build(
        mesh: &SpeakerMesh,
        source_count: usize,
        frequency_hz: f64,
        air_density_kg_per_m3: f64,
        sound_speed_m_per_s: f64,
        quadrature_order: usize,
    ) -> Result<Self, String> {
        Self::build_with_quadrature(
            mesh,
            source_count,
            frequency_hz,
            air_density_kg_per_m3,
            sound_speed_m_per_s,
            quadrature_order,
            None,
        )
    }

    /// Builds the reference with reciprocal kernels and shared radiation quadrature.
    ///
    /// Smooth imaginary V/K/H kernels share positive angular quadrature.
    /// Real V/H kernels use unordered-pair assembly. Receiver fields use the
    /// solved auxiliary trace, so boundary work and outgoing radiation derive
    /// from one discretization. No load averaging or clipping is performed.
    /// Dense size limits and single-layer interior resonances remain.
    ///
    /// # Errors
    /// Rejects invalid geometry/physics, quadrature budgets, singular systems
    /// and failed true-residual checks.
    pub fn build_radiation_consistent(
        mesh: &SpeakerMesh,
        source_count: usize,
        frequency_hz: f64,
        air_density_kg_per_m3: f64,
        sound_speed_m_per_s: f64,
        quadrature_order: usize,
        angular_order: usize,
    ) -> Result<Self, String> {
        Self::build_with_quadrature(
            mesh,
            source_count,
            frequency_hz,
            air_density_kg_per_m3,
            sound_speed_m_per_s,
            quadrature_order,
            Some((
                RadiationConsistentQuadrature {
                    triangle_order: quadrature_order,
                    angular_order,
                    separated_pairs: None,
                },
                BasisOrder::Linear,
                RadiationReferenceLimits::default(),
            )),
        )
    }

    /// Builds quadratic pressure/auxiliary traces on unchanged affine geometry.
    ///
    /// Shared edge DOFs enrich pressure, not the cabinet or source polygons.
    /// Source integrals, mass, kernels and receiver reconstruction all use P2.
    /// The same strict physical gates and 600-trace-DOF limit remain; pair work
    /// accounts for four times the P1 basis-entry work.
    ///
    /// # Errors
    /// Rejects invalid geometry/physics, exceeded trace/work budgets, singular
    /// systems and failed true-residual checks.
    pub fn build_radiation_consistent_quadratic(
        mesh: &SpeakerMesh,
        source_count: usize,
        frequency_hz: f64,
        air_density_kg_per_m3: f64,
        sound_speed_m_per_s: f64,
        quadrature_order: usize,
        angular_order: usize,
    ) -> Result<Self, String> {
        Self::build_with_quadrature(
            mesh,
            source_count,
            frequency_hz,
            air_density_kg_per_m3,
            sound_speed_m_per_s,
            quadrature_order,
            Some((
                RadiationConsistentQuadrature {
                    triangle_order: quadrature_order,
                    angular_order,
                    separated_pairs: None,
                },
                BasisOrder::Quadratic,
                RadiationReferenceLimits::default(),
            )),
        )
    }

    /// Builds continuous traces with an explicit separated-pair integration policy.
    ///
    /// Pressure degree is one or two. Near/singular kernels, radiation moments
    /// and receiver fields retain the requested triangle order. Separated real
    /// pairs use the explicit lower order only inside its geometric/electrical
    /// admission domain. This is not error-controlled acoustic qualification.
    ///
    /// # Errors
    /// Rejects unsupported pressure degree, invalid geometry/physics/policy,
    /// exceeded unchanged dense/work budgets and failed residual checks.
    pub fn build_radiation_consistent_with_pair_quadrature(
        mesh: &SpeakerMesh,
        source_count: usize,
        frequency_hz: f64,
        air_density_kg_per_m3: f64,
        sound_speed_m_per_s: f64,
        pressure_degree: usize,
        quadrature: RadiationConsistentQuadrature,
    ) -> Result<Self, String> {
        let basis = match pressure_degree {
            1 => BasisOrder::Linear,
            2 => BasisOrder::Quadratic,
            _ => return Err("pressure degree must be one or two".into()),
        };
        Self::build_with_quadrature(
            mesh,
            source_count,
            frequency_hz,
            air_density_kg_per_m3,
            sound_speed_m_per_s,
            quadrature.triangle_order,
            Some((quadrature, basis, RadiationReferenceLimits::default())),
        )
    }

    /// Builds an explicitly bounded dense reference for independent refinement studies.
    ///
    /// Existing entry points keep their default 600-DOF/1200-panel envelope.
    /// This path permits up to 900 DOFs/1800 panels with a checked storage ledger;
    /// pair/Gram budgets and all physical residual gates remain unchanged.
    /// Numerical qualification and measured RSS are separate requirements.
    ///
    /// # Errors
    /// Rejects unsupported degree, invalid capacity/storage or physics, invalid
    /// geometry, exceeded work budgets, singular systems and failed residuals.
    pub fn build_radiation_consistent_reference(
        mesh: &SpeakerMesh,
        source_count: usize,
        frequency_hz: f64,
        air_density_kg_per_m3: f64,
        sound_speed_m_per_s: f64,
        config: GalerkinExteriorReferenceConfig,
    ) -> Result<Self, String> {
        let basis = match config.pressure_degree {
            1 => BasisOrder::Linear,
            2 => BasisOrder::Quadratic,
            _ => return Err("pressure degree must be one or two".into()),
        };
        Self::build_with_quadrature(
            mesh,
            source_count,
            frequency_hz,
            air_density_kg_per_m3,
            sound_speed_m_per_s,
            config.quadrature.triangle_order,
            Some((config.quadrature, basis, config.limits)),
        )
    }

    fn build_with_quadrature(
        mesh: &SpeakerMesh,
        source_count: usize,
        frequency_hz: f64,
        air_density_kg_per_m3: f64,
        sound_speed_m_per_s: f64,
        quadrature_order: usize,
        angular_basis: Option<(
            RadiationConsistentQuadrature,
            BasisOrder,
            RadiationReferenceLimits,
        )>,
    ) -> Result<Self, String> {
        let angular_order = angular_basis.map(|(q, _, _)| q.angular_order);
        let limits =
            angular_basis.map_or(RadiationReferenceLimits::default(), |(_, _, limits)| limits);
        limits
            .check_capacity(mesh.nodes.len(), mesh.triangles.len())
            .map_err(|e| e.to_string())?;
        let trace_basis = angular_basis.map_or(BasisOrder::Linear, |(_, basis, _)| basis);
        let quadratic = trace_basis == BasisOrder::Quadratic;
        // The six dense reference blocks and quadrature work are intentionally
        // bounded; this path makes no accelerated/full-product scale claim.
        if mesh.nodes.is_empty()
            || mesh.nodes.len() > limits.max_trace_dofs
            || mesh.triangles.is_empty()
            || mesh.triangles.len()
                > if angular_order.is_some() {
                    limits.max_panels
                } else {
                    1024
                }
            || mesh.region.len() != mesh.triangles.len()
            || !(1..=64).contains(&source_count)
            || !(2..=10).contains(&quadrature_order)
            || (angular_order.is_none()
                && mesh
                    .triangles
                    .len()
                    .saturating_pow(2)
                    .saturating_mul(quadrature_order.saturating_pow(4))
                    > 200_000_000)
        {
            return Err("Galerkin reference exceeds declared geometry capacity or requires 1..64 sources and quadrature orders 2..10".into());
        }
        let physics = PhysicsParams::try_new(
            frequency_hz,
            sound_speed_m_per_s,
            air_density_kg_per_m3,
            false,
        )
        .map_err(|e| e.to_string())?;
        if mesh.nodes.iter().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite surface node".into());
        }
        let mut edges = BTreeMap::<(usize, usize), (usize, i32)>::new();
        let mut volume = 0.;
        let mut parents: Vec<_> = (0..mesh.nodes.len()).collect();
        let mut elements = Vec::new();
        let mut indices = Vec::new();
        let mut areas = vec![0.; source_count];
        for (triangle, region) in mesh.triangles.iter().zip(&mesh.region) {
            if triangle.iter().any(|i| *i >= mesh.nodes.len())
                || triangle[0] == triangle[1]
                || triangle[1] == triangle[2]
                || triangle[0] == triangle[2]
            {
                return Err("invalid surface connectivity".into());
            }
            for [a, b] in [
                [triangle[0], triangle[1]],
                [triangle[1], triangle[2]],
                [triangle[2], triangle[0]],
            ] {
                let first = root(&parents, a);
                let second = root(&parents, b);
                parents[second] = first;
                let e = edges.entry((a.min(b), a.max(b))).or_default();
                e.0 += 1;
                e.1 += if a < b { 1 } else { -1 };
            }
            let [a, b, c] = triangle.map(|i| mesh.nodes[i]);
            let origin = mesh.nodes[0];
            let ra: [f64; 3] = std::array::from_fn(|i| a[i] - origin[i]);
            let rb: [f64; 3] = std::array::from_fn(|i| b[i] - origin[i]);
            let rc: [f64; 3] = std::array::from_fn(|i| c[i] - origin[i]);
            volume += (ra[0] * (rb[1] * rc[2] - rb[2] * rc[1])
                + ra[1] * (rb[2] * rc[0] - rb[0] * rc[2])
                + ra[2] * (rb[0] * rc[1] - rb[1] * rc[0]))
                / 6.;
            let mut element = Element {
                connectivity: triangle.to_vec(),
                element_type: ElementType::Tri3,
                property: ElementProperty::Surface,
                normal: [0.; 3],
                node_normals: vec![[0.; 3]; 3],
                center: [0.; 3],
                area: 0.,
                boundary_condition: BoundaryCondition::Velocity(vec![Complex64::new(0., 0.)]),
                group: 0,
                dof_addresses: triangle.to_vec(),
            };
            let u: [f64; 3] = std::array::from_fn(|i| b[i] - a[i]);
            let w: [f64; 3] = std::array::from_fn(|i| c[i] - a[i]);
            let cross = [
                u[1] * w[2] - u[2] * w[1],
                u[2] * w[0] - u[0] * w[2],
                u[0] * w[1] - u[1] * w[0],
            ];
            let length = cross.iter().map(|v| v * v).sum::<f64>().sqrt();
            element.area = length / 2.;
            element.normal = cross.map(|v| v / length);
            element.center = std::array::from_fn(|i| (a[i] + b[i] + c[i]) / 3.);
            if !element.area.is_finite() || element.area <= 0. {
                return Err("degenerate surface triangle".into());
            }
            let source = match region {
                MeshRegion::WooferAperture => Some(0),
                MeshRegion::TweeterAperture => Some(1),
                MeshRegion::DriverAperture(i) => Some(*i),
                MeshRegion::CabinetWall | MeshRegion::Waveguide => None,
                MeshRegion::PortAperture => return Err(
                    "implicit port termination is unsupported; identify its physical flow source"
                        .into(),
                ),
            };
            if let Some(i) = source {
                if i >= source_count {
                    return Err("source index exceeds declared coverage".into());
                }
                areas[i] += element.area;
            }
            indices.push(source);
            elements.push(element);
        }
        let components: std::collections::BTreeSet<_> =
            (0..parents.len()).map(|i| root(&parents, i)).collect();
        if components.len() != 1 {
            return Err(format!(
                "Galerkin exterior requires one connected surface without unused vertices; found {} vertex components",
                components.len()
            ));
        }
        let bad_edges = edges
            .values()
            .filter(|(n, sign)| *n != 2 || *sign != 0)
            .count();
        if bad_edges > 0 {
            return Err(format!(
                "Galerkin exterior requires a closed outward manifold; {bad_edges} edges have missing/duplicate/inconsistent incidences"
            ));
        }
        if !volume.is_finite() || volume <= 0. {
            return Err(
                "Galerkin exterior surface must have positive outward signed volume".into(),
            );
        }
        if areas.iter().any(|a| !a.is_finite() || *a <= 0.) {
            return Err("every declared source requires positive polygonal area".into());
        }
        let n = mesh.nodes.len() + if quadratic { edges.len() } else { 0 };
        if n > limits.max_trace_dofs {
            return Err(format!(
                "exterior requires {n} trace DOFs, exceeding {}; geometry has {} vertices and {} edges",
                limits.max_trace_dofs,
                mesh.nodes.len(),
                edges.len()
            ));
        }
        let planned_dense_storage_bytes = limits
            .check_capacity(n, mesh.triangles.len())
            .map_err(|e| e.to_string())?;
        let mut trace_nodes = mesh.nodes.clone();
        if quadratic {
            let midpoint_dofs: BTreeMap<_, _> = edges
                .keys()
                .map(|&(a, b)| {
                    let index = trace_nodes.len();
                    trace_nodes.push(std::array::from_fn(|axis| {
                        0.5 * mesh.nodes[a][axis] + 0.5 * mesh.nodes[b][axis]
                    }));
                    ((a, b), index)
                })
                .collect();
            for element in &mut elements {
                let t = &element.connectivity;
                for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                    element
                        .dof_addresses
                        .push(midpoint_dofs[&(a.min(b), a.max(b))]);
                }
            }
        }
        let mut pair_order_counts = None;
        let mut pair_work_units = None;
        let (v, k, h) = if let Some((quadrature, basis, limits)) = angular_basis {
            let operators = assemble_radiation_consistent_with_limits(
                &elements,
                &mesh.nodes,
                &physics,
                quadrature,
                n,
                basis,
                limits,
            )
            .map_err(|e| e.to_string())?;
            pair_order_counts = Some(operators.real_pair_order_counts);
            pair_work_units = Some(operators.real_pair_work_units);
            (
                operators.single_layer,
                operators.double_layer,
                operators.hypersingular,
            )
        } else {
            let v = assemble_galerkin_single_layer_with_global_dofs(
                &elements,
                &mesh.nodes,
                &physics,
                BasisOrder::Linear,
                quadrature_order,
                n,
            )
            .map_err(|e| e.to_string())?;
            let k = assemble_galerkin_double_layer_with_global_dofs(
                &elements,
                &mesh.nodes,
                &physics,
                BasisOrder::Linear,
                quadrature_order,
                n,
            )
            .map_err(|e| e.to_string())?
            .double_layer;
            let h = assemble_galerkin_hypersingular_with_global_dofs(
                &elements,
                &mesh.nodes,
                &physics,
                BasisOrder::Linear,
                quadrature_order,
                n,
            )
            .map_err(|e| e.to_string())?
            .hypersingular;
            (v, k, h)
        };
        let mut c = DenseMatrix::zeros(n, n);
        let mut b = DenseMatrix::<Complex64>::zeros(n, source_count);
        let quadratic_mass = quadratic_half_mass();
        for (element, source) in elements.iter().zip(&indices) {
            for (local_i, &i) in element.dof_addresses.iter().enumerate() {
                for (local_j, &j) in element.dof_addresses.iter().enumerate() {
                    c[[i, j]] += Complex64::new(
                        element.area
                            * if quadratic {
                                quadratic_mass[local_i][local_j]
                            } else if local_i == local_j {
                                1. / 12.
                            } else {
                                1. / 24.
                            },
                        0.,
                    );
                }
                if let Some(source) = source
                    && (!quadratic || local_i >= 3)
                {
                    b[[i, *source]] += Complex64::new(element.area / (3. * areas[*source]), 0.);
                }
            }
        }
        for i in 0..n {
            for j in 0..n {
                c[[i, j]] -= k[[i, j]];
            }
        }
        let factor = lu_factorize(&v).map_err(|e| format!("single-layer factorization: {e}"))?;
        let mut vc = DenseMatrix::zeros(n, n);
        for j in 0..n {
            let rhs = (0..n).map(|i| c[[i, j]]).collect::<Vec<_>>();
            let x = factor.solve(&rhs).map_err(|e| e.to_string())?;
            for i in 0..n {
                vc[[i, j]] = x[i];
            }
        }
        let auxiliary_residual = if angular_order.is_some() {
            let error = (0..n)
                .flat_map(|i| (0..n).map(move |j| (i, j)))
                .map(|(i, j)| {
                    ((0..n).map(|r| v[[i, r]] * vc[[r, j]]).sum::<Complex64>() - c[[i, j]])
                        .norm_sqr()
                })
                .sum::<f64>()
                .sqrt();
            let scale = c
                .as_slice()
                .iter()
                .map(Complex64::norm_sqr)
                .sum::<f64>()
                .sqrt();
            let relative = error / scale.max(1e-30);
            if !relative.is_finite() || relative > 1e-8 {
                return Err("Galerkin auxiliary trace failed the true residual gate".into());
            }
            Some(relative)
        } else {
            None
        };
        let mut s = DenseMatrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                s[[i, j]] = -h[[i, j]] + (0..n).map(|r| c[[r, i]] * vc[[r, j]]).sum::<Complex64>();
            }
        }
        let factor = lu_factorize(&s).map_err(|e| format!("exterior trace factorization: {e}"))?;
        let mut load = DenseMatrix::zeros(source_count, source_count);
        let mut unit = Vec::new();
        let mut residual = 0.0_f64;
        for source in 0..source_count {
            let rhs = (0..n)
                .map(|i| {
                    Complex64::new(
                        0.,
                        -std::f64::consts::TAU * frequency_hz * air_density_kg_per_m3,
                    ) * b[[i, source]]
                })
                .collect::<Vec<_>>();
            let p = factor.solve(&rhs).map_err(|e| e.to_string())?;
            let r = (0..n)
                .map(|i| ((0..n).map(|j| s[[i, j]] * p[j]).sum::<Complex64>() - rhs[i]).norm_sqr())
                .sum::<f64>()
                .sqrt()
                / rhs
                    .iter()
                    .map(Complex64::norm_sqr)
                    .sum::<f64>()
                    .sqrt()
                    .max(1e-30);
            residual = residual.max(r);
            for target in 0..source_count {
                load[[target, source]] = (0..n)
                    .map(|i| b[[i, target]] * p[i])
                    .sum::<Complex64>()
                    .conj();
            }
            unit.push(p.into_iter().map(|p| [p.re, -p.im]).collect());
        }
        if !residual.is_finite()
            || residual > 1e-8
            || load.as_slice().iter().any(|z| !z.is_finite())
        {
            return Err("Galerkin exterior nonfinite/linear-residual gate failed".into());
        }
        Ok(Self {
            diagnostics: GalerkinExteriorDiagnostics {
                constant_double_layer_area_mean: {
                    let value = (0..n)
                        .flat_map(|i| (0..n).map(move |j| (i, j)))
                        .map(|(i, j)| k[[i, j]])
                        .sum::<Complex64>()
                        / elements.iter().map(|e| e.area).sum::<f64>();
                    [value.re, value.im]
                },
                constant_hypersingular_integral_m: {
                    let value = (0..n)
                        .flat_map(|i| (0..n).map(move |j| (i, j)))
                        .map(|(i, j)| h[[i, j]])
                        .sum::<Complex64>();
                    [value.re, value.im]
                },
                pressure_dofs: n,
                geometric_nodes: mesh.nodes.len(),
                pressure_degree: if quadratic { 2 } else { 1 },
                reference_trace_dof_limit: limits.max_trace_dofs,
                reference_panel_limit: limits.max_panels,
                planned_dense_storage_bytes,
                dense_storage_budget_bytes: limits.max_dense_storage_bytes,
                triangles: elements.len(),
                quadrature_order,
                radiation_angular_order: angular_order,
                real_kernel_pair_evaluations: angular_order
                    .map(|_| elements.len() * (elements.len() + 1) / 2),
                real_kernel_pair_work_units: pair_work_units,
                real_kernel_pair_order_counts: pair_order_counts,
                separated_pair_far_order: angular_basis
                    .and_then(|(q, _, _)| q.separated_pairs.map(|p| p.far_order)),
                separated_pair_minimum_ratio: angular_basis
                    .and_then(|(q, _, _)| q.separated_pairs.map(|p| p.minimum_separation_ratio)),
                auxiliary_trace_relative_residual: auxiliary_residual,
                single_layer_transpose_relative_defect: transpose_defect(&v),
                trace_transpose_relative_defect: transpose_defect(&s),
                maximum_linear_relative_residual: residual,
                load_transpose_relative_defect: transpose_defect(&load),
            },
            load: ExteriorAcousticLoadPoint {
                frequency_hz,
                impedance_pa_s_per_m3: (0..source_count)
                    .map(|i| {
                        (0..source_count)
                            .map(|j| [load[[i, j]].re, load[[i, j]].im])
                            .collect()
                    })
                    .collect(),
            },
            unit_boundary_pressure_rms_pa: unit,
            source_areas_m2: areas,
            nodes: trace_nodes,
            elements,
            source_index: indices,
            physics,
            trace_matrix: s,
            source_coupling: b,
            auxiliary_trace_map: angular_order.map(|_| vc),
            trace_basis,
        })
    }
}

fn quadratic_half_mass() -> [[f64; 6]; 6] {
    // Positive 3x3 tensor Gauss integrates the degree-four mass exactly,
    // including the Duffy Jacobian. Geometry area is multiplied by the caller.
    let (points, weights) = sonium_bem::core::integration::gauss::gauss_legendre(3);
    let mut mass = [[0.; 6]; 6];
    for (&u, &wu) in points.iter().zip(&weights) {
        let u = (u + 1.) * 0.5;
        for (&z, &wz) in points.iter().zip(&weights) {
            let z = (z + 1.) * 0.5;
            let values = continuous_triangle_trace_values(
                [1. - u, u * (1. - z), u * z],
                BasisOrder::Quadratic,
            );
            for (i, &vi) in values.iter().enumerate() {
                for (j, &vj) in values.iter().enumerate() {
                    mass[i][j] += u * wu * wz * 0.25 * vi * vj;
                }
            }
        }
    }
    mass
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampled_receiver_transfer_matches_direct_complex_flow_fields() {
        for degree in [1, 2] {
            let op = GalerkinExteriorOperator::build_radiation_consistent_reference(
                &sphere(0),
                1,
                120.,
                1.21,
                343.,
                GalerkinExteriorReferenceConfig {
                    pressure_degree: degree,
                    quadrature: RadiationConsistentQuadrature {
                        triangle_order: 5,
                        angular_order: 8,
                        separated_pairs: None,
                    },
                    limits: RadiationReferenceLimits::default(),
                },
            )
            .expect("closed sphere");
            let ids = vec!["sphere".into()];
            let receivers = [[0., 0., 1.], [0.5, 0.3, 2.]];
            let transfer = op
                .receiver_transfer(&ids, &receivers)
                .expect("sampled transfer");
            let flow = Complex64::new(2e-5, -3e-5);
            let direct = op
                .response(&[flow], &receivers)
                .expect("direct coherent solve");
            let reconstructed = transfer
                .compose(&ids, &[[flow.re, flow.im]])
                .expect("coherent transfer");
            for (sample, expected) in reconstructed.iter().zip(&direct.receiver_pressure_rms_pa) {
                let actual = Complex64::new(sample.pressure_rms_pa[0], sample.pressure_rms_pa[1]);
                assert!((actual - expected).norm() <= 1e-12 * expected.norm());
            }
            assert!(op.receiver_transfer(&[], &receivers).is_err());
            assert!(op.receiver_transfer(&ids, &[[0., 0., 0.]]).is_err());
        }
    }

    #[test]
    fn continuous_linear_field_satisfies_static_green_identity() {
        let op = GalerkinExteriorOperator::build(&sphere(0), 1, 1e-3, 1.21, 343., 6)
            .expect("near-static exterior");
        // Interior harmonic polynomial p=x has q=normal_x. Its closed-surface
        // Double(p)-Single(q) vanishes outside in the static limit. At this
        // positive frequency the k² volume remainder is below 2e-14 Pa.
        let pressure: Vec<_> = op.nodes.iter().map(|p| Complex64::new(p[0], 0.)).collect();
        let auxiliary: Vec<_> = op
            .elements
            .iter()
            .map(|e| Complex64::new(-e.normal[0], 0.))
            .collect();
        let field = op
            .consistent_trace_field(
                &pressure,
                &auxiliary,
                &[[0., 0., 1.], [1., 0., 0.], [0.5, 0.4, 1.2]],
            )
            .expect("Green representation");
        assert!(
            field.iter().all(|p| p.norm() < 1e-12),
            "continuous trace Green residuals {field:?}"
        );
    }

    #[test]
    fn quadratic_mass_and_source_weights_match_exact_simplex_moments() {
        let expected = [
            [6., -1., -1., 0., -4., 0.],
            [-1., 6., -1., 0., 0., -4.],
            [-1., -1., 6., -4., 0., 0.],
            [0., 0., -4., 32., 16., 16.],
            [-4., 0., 0., 16., 32., 16.],
            [0., -4., 0., 16., 16., 32.],
        ];
        let actual = quadratic_half_mass();
        for i in 0..6 {
            for j in 0..6 {
                assert!((actual[i][j] - expected[i][j] / 360.).abs() < 1e-15);
            }
        }
        let mesh = sphere(0);
        let op = GalerkinExteriorOperator::build_radiation_consistent_quadratic(
            &mesh, 1, 120., 1.21, 343., 4, 8,
        )
        .expect("P2 exterior");
        assert_eq!(op.diagnostics.pressure_degree, 2);
        assert_eq!(op.diagnostics.geometric_nodes, 12);
        assert_eq!(op.diagnostics.pressure_dofs, 42);
        assert!(
            op.source_coupling.as_slice()[..mesh.nodes.len()]
                .iter()
                .all(|x| x.norm() == 0.)
        );
        let sum = op
            .source_coupling
            .as_slice()
            .iter()
            .copied()
            .sum::<Complex64>();
        assert!((sum - Complex64::new(1., 0.)).norm() < 1e-14);
        let zero = op
            .response(&[Complex64::new(0., 0.)], &[[0., 0., 1.]])
            .expect("zero source");
        assert_eq!(zero.receiver_pressure_rms_pa[0].norm(), 0.);
    }

    fn sphere(level: usize) -> SpeakerMesh {
        let mesh = sonium_bem::core::mesh::generators::generate_icosphere_mesh(0.1, level);
        let triangles: Vec<_> = mesh
            .elements
            .iter()
            .map(|e| [e.connectivity[0], e.connectivity[1], e.connectivity[2]])
            .collect();
        SpeakerMesh {
            node_normals: vec![[0.; 3]; mesh.nodes.len()],
            nodes: mesh.nodes,
            region: vec![MeshRegion::DriverAperture(0); triangles.len()],
            triangles,
        }
    }

    #[test]
    fn refined_pulsating_sphere_approaches_independent_rms_impedance_limit() {
        let frequency = 120.;
        let rho = 1.21;
        let c = 343.;
        let radius = 0.1;
        let ka = std::f64::consts::TAU * frequency * radius / c;
        let exact = rho * c / (4. * std::f64::consts::PI * radius * radius)
            * Complex64::new(ka * ka, ka)
            / (1. + ka * ka);
        let mut errors = Vec::new();
        for level in 0..=1 {
            let operator = GalerkinExteriorOperator::build(&sphere(level), 1, frequency, rho, c, 4)
                .expect("sphere reference");
            let [re, im] = operator.load().impedance_pa_s_per_m3[0][0];
            errors.push((Complex64::new(re, im) - exact).norm() / exact.norm());
            assert!(
                re > 0. && im > 0.,
                "passive radiation and inertive exp(+i omega t) reactance"
            );
        }
        assert!(
            errors[1] < 0.07 && errors[1] < 0.5 * errors[0],
            "facet refinement errors: {errors:?}"
        );
    }

    #[test]
    fn coherent_receiver_field_preserves_complex_phase_and_zero_drive() {
        let operator =
            GalerkinExteriorOperator::build(&sphere(0), 1, 120., 1.21, 343., 3).expect("operator");
        let receivers = [[0., 0., 1.], [0., 1., 0.]];
        let real = operator
            .response(&[Complex64::new(1e-5, 0.)], &receivers)
            .expect("real drive");
        let imaginary = operator
            .response(&[Complex64::new(0., 1e-5)], &receivers)
            .expect("quadrature drive");
        for (a, b) in real
            .receiver_pressure_rms_pa
            .iter()
            .zip(&imaginary.receiver_pressure_rms_pa)
        {
            assert!((*b - Complex64::new(0., 1.) * a).norm() < 1e-12 * a.norm().max(1e-30));
        }
        let zero = operator
            .response(&[Complex64::new(0., 0.)], &receivers)
            .expect("zero drive");
        assert!(
            zero.receiver_pressure_rms_pa
                .iter()
                .chain(&zero.aperture_pressure_rms_pa)
                .all(|p| p.norm() == 0.)
        );
        assert!(operator.response(&[], &receivers).is_err());
        assert!(
            operator
                .response(&[Complex64::new(1., 0.)], &[[0.; 3]])
                .is_err()
        );
    }

    #[test]
    fn open_inward_missing_source_and_work_excess_are_rejected() {
        let mesh = sphere(0);
        let mut open = mesh.clone();
        open.triangles.pop();
        open.region.pop();
        assert!(
            GalerkinExteriorOperator::build(&open, 1, 120., 1.21, 343., 3)
                .unwrap_err()
                .contains("manifold")
        );
        let mut inward = mesh.clone();
        for t in &mut inward.triangles {
            t.swap(0, 1);
        }
        assert!(GalerkinExteriorOperator::build(&inward, 1, 120., 1.21, 343., 3).is_err());
        assert!(GalerkinExteriorOperator::build(&mesh, 2, 120., 1.21, 343., 3).is_err());
        assert!(GalerkinExteriorOperator::build(&sphere(2), 1, 120., 1.21, 343., 10).is_err());
    }

    #[test]
    fn shared_radiation_sphere_refines_toward_analytic_load_and_field() {
        let frequency = 120.;
        let rho = 1.21;
        let c = 343.;
        let radius = 0.1;
        let ka = std::f64::consts::TAU * frequency * radius / c;
        let exact = rho * c / (4. * std::f64::consts::PI * radius * radius)
            * Complex64::new(ka * ka, ka)
            / (1. + ka * ka);
        let expected_field = exact
            * radius
            * Complex64::from_polar(1., -std::f64::consts::TAU * frequency * (1. - radius) / c);
        let mut errors = Vec::new();
        for level in 0..=1 {
            let operator = GalerkinExteriorOperator::build_radiation_consistent(
                &sphere(level),
                1,
                frequency,
                rho,
                c,
                4,
                8,
            )
            .expect("shared quadrature");
            let z = operator.load.impedance_pa_s_per_m3[0][0];
            let z = Complex64::new(z[0], z[1]);
            let field = operator
                .response(&[Complex64::new(1., 0.)], &[[0., 0., 1.]])
                .expect("field")
                .receiver_pressure_rms_pa[0];
            errors.push((
                (z - exact).norm() / exact.norm(),
                (field - expected_field).norm() / expected_field.norm(),
            ));
            assert!(operator.diagnostics.single_layer_transpose_relative_defect < 1e-14);
            assert!(operator.diagnostics.trace_transpose_relative_defect < 1e-12);
        }
        assert!(
            errors[1].0 < 0.07 && errors[1].0 < 0.5 * errors[0].0,
            "impedance {errors:?}"
        );
        assert!(
            errors[1].1 < 0.01 && errors[1].1 < 0.5 * errors[0].1,
            "field {errors:?}"
        );
    }

    #[test]
    fn shared_radiation_five_sources_close_independent_outgoing_work() {
        let mut mesh = sphere(0);
        for (i, region) in mesh.region.iter_mut().enumerate() {
            *region = MeshRegion::DriverAperture(i % 5);
        }
        let operator =
            GalerkinExteriorOperator::build_radiation_consistent(&mesh, 5, 30., 1.21, 343., 4, 8)
                .expect("five-source operator");
        assert!(operator.diagnostics.load_transpose_relative_defect < 1e-11);
        // Independent Fibonacci observation sphere; it is not the angular
        // quadrature used to assemble the kernels. At 200 m, kR > 100,
        // bounding the reactive pressure-only power error for dipole modes.
        let receivers: Vec<_> = (0..512)
            .map(|i| {
                let z = 1. - 2. * (i as f64 + 0.5) / 512.;
                let phi = i as f64 * std::f64::consts::PI * (3. - 5_f64.sqrt());
                [
                    200. * (1. - z * z).sqrt() * phi.cos(),
                    200. * (1. - z * z).sqrt() * phi.sin(),
                    200. * z,
                ]
            })
            .collect();
        for phase_case in 0..7 {
            let flows: Vec<_> = (0..5)
                .map(|i| {
                    if phase_case < 5 {
                        Complex64::new(if i == phase_case { 1e-5 } else { 0. }, 0.)
                    } else if phase_case == 5 {
                        Complex64::new(if i % 2 == 0 { 1e-5 } else { -1e-5 }, 0.)
                    } else {
                        Complex64::from_polar(1e-5, i as f64 * std::f64::consts::TAU / 5.)
                    }
                })
                .collect();
            let response = operator
                .response(&flows, &receivers)
                .expect("coherent field");
            let work = response
                .aperture_pressure_rms_pa
                .iter()
                .zip(&flows)
                .map(|(p, q)| (p * q.conj()).re)
                .sum::<f64>();
            let outgoing = response
                .receiver_pressure_rms_pa
                .iter()
                .map(Complex64::norm_sqr)
                .sum::<f64>()
                / 512.
                * 4.
                * std::f64::consts::PI
                * 200_f64.powi(2)
                / (1.21 * 343.);
            assert!(
                work > 0. && (work - outgoing).abs() / work < 3e-4,
                "case {phase_case}: boundary {work}, outgoing {outgoing}"
            );
        }
        assert!(
            GalerkinExteriorOperator::build_radiation_consistent(&mesh, 5, 30., 1.21, 343., 4, 0)
                .is_err()
        );
    }
}
