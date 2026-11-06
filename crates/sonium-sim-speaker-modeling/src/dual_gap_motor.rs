//! Shared axisymmetric permanent-magnet field and two-coil parameter extraction.
//!
//! The linear `A_theta` weak form includes remanence as `nu Br dot curl(test)`.
//! Both windings occupy the same field domain. Unit-current solves give the
//! complete inductance matrix, including signed mutual inductance. Axial force
//! uses `BL = -integral(J_theta_per_amp * B_r dV)`; the minus sign follows
//! `e_theta cross e_r = -e_z`. Flux linkage uses the same winding references.
//! Materials have constant permeability: saturation, eddy currents, hysteresis,
//! cooling and mechanical deformation are outside this model.

// Rust guideline compliant 2026-10-09
/// Nonlinear steel bias and differential two-coil inductance.
pub mod nonlinear;

use crate::dual_coil::Polarity;
use serde::{Deserialize, Serialize};
use sonium_fem::basis::PolynomialDegree;
use sonium_fem::boundary::generic::{FemSystem, try_apply_homogeneous_dirichlet_dofs};
use sonium_fem::mesh::{ElementType, Mesh, Point};
use sonium_fem::physics::electromagnetics::magnetostatics::{
    AxisymmetricNonlinearMagneticProblem, MU_0, MagneticConstitutiveLaw,
};
use sonium_fem::quadrature::QuadratureRule;
use sonium_fem::spaces::{FunctionSpace, H1Space};
use sonium_solvers::traits::LinearOperator;
use std::collections::BTreeMap;
use std::f64::consts::TAU;

/// Rectangular meridional extent, in meters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bounds {
    /// Inner and outer radii.
    pub radius_m: [f64; 2],
    /// Lower and upper axial coordinates.
    pub axial_m: [f64; 2],
}

impl Bounds {
    fn area(self) -> f64 {
        (self.radius_m[1] - self.radius_m[0]) * (self.axial_m[1] - self.axial_m[0])
    }
    fn contains(self, r: f64, z: f64) -> bool {
        r >= self.radius_m[0]
            && r <= self.radius_m[1]
            && z >= self.axial_m[0]
            && z <= self.axial_m[1]
    }
    fn overlaps(self, other: Self) -> bool {
        self.radius_m[1].min(other.radius_m[1]) > self.radius_m[0].max(other.radius_m[0])
            && self.axial_m[1].min(other.axial_m[1]) > self.axial_m[0].max(other.axial_m[0])
    }
    fn validate(self) -> Result<(), MotorError> {
        // Reject submicrometer slivers before constructing a conforming strip mesh.
        const MIN_FEATURE_M: f64 = 1.0e-7;
        if self
            .radius_m
            .iter()
            .chain(&self.axial_m)
            .any(|v| !v.is_finite())
            || self.radius_m[0] < 0.0
            || self.radius_m[1] - self.radius_m[0] < MIN_FEATURE_M
            || self.axial_m[1] - self.axial_m[0] < MIN_FEATURE_M
        {
            return Err(MotorError::InvalidGeometry);
        }
        Ok(())
    }
}

/// One linear magnetic region, revolved around the axis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Region {
    /// Unique nonempty physical-region name.
    pub name: String,
    /// Region cross section; touching interfaces are permitted, overlaps are not.
    pub bounds: Bounds,
    /// Constant relative permeability.
    pub relative_permeability: f64,
    /// Signed radial and axial remanent flux density, in teslas.
    pub remanence_rz_t: [f64; 2],
}

/// One uniformly filled winding with its own electrical reference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Winding {
    /// Winding cross section, wholly inside air and outside other regions.
    pub bounds: Bounds,
    /// Number of active conductor turns.
    pub turns: u32,
    /// Forward means positive azimuthal current for positive terminal current.
    pub orientation: Polarity,
}

impl Winding {
    fn current_density_per_amp(&self) -> f64 {
        let sign = match self.orientation {
            Polarity::Forward => 1.0,
            Polarity::Reversed => -1.0,
        };
        sign * f64::from(self.turns) / self.bounds.area()
    }
}

/// Complete air domain, magnetic regions and two moving-coil cross sections.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Geometry {
    /// Truncated air-domain radius; `A_theta=0` on its exterior and symmetry axis.
    pub outer_radius_m: f64,
    /// Truncated lower and upper axial extents, with homogeneous exterior potential.
    pub axial_domain_m: [f64; 2],
    /// Nonoverlapping permanent magnets, pole pieces and return paths.
    pub regions: Vec<Region>,
    /// Two nonoverlapping winding regions; their permeability equals air.
    pub windings: [Winding; 2],
}

/// Explicit mesh resolution and admission budget.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Resolution {
    /// Uniform maximum cell edge, in meters; optional nonlinear grading relaxes exterior air.
    pub maximum_cell_size_m: f64,
    /// Minimum subdivisions between every pair of physical feature coordinates.
    pub subdivisions_per_strip: usize,
    /// Maximum admitted P1 nodes, checked before any mesh allocation or solve.
    pub maximum_nodes: usize,
    /// Triangle quadrature order; independently varied from spatial resolution.
    pub quadrature_order: usize,
    /// Maximum recovered quadrature samples admitted in any one field state.
    #[serde(default = "default_quadrature_budget")]
    pub maximum_quadrature_states: usize,
}

fn default_quadrature_budget() -> usize {
    4_000_000
}

/// Prescribed resistive data used after fresh field extraction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ElectricalState {
    /// Separate coil DC resistances at20°C, in ohms.
    pub resistance_20c_ohm: [f64; 2],
    /// Separate linear resistance temperature coefficients, in inverse kelvin.
    pub resistance_temperature_coefficient_per_k: [f64; 2],
    /// Prescribed coil temperatures, in degrees Celsius; no cooling is predicted.
    pub temperature_c: [f64; 2],
}

/// One solved potential, true residual and quadratic field-energy closure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Field {
    /// Nodal azimuthal vector potential, in tesla meters.
    pub potential_atheta_tm: Vec<f64>,
    /// Relative residual of the constrained assembled linear system.
    pub true_relative_residual: f64,
    /// Initial and accepted refinement residuals; absent in older extraction records.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub residual_history: Vec<f64>,
    /// Integral of `nu |B|^2 / 2`, in joules.
    /// For the bias this is a quadratic field quantity, not total magnet energy.
    pub quadratic_field_energy_j: f64,
    /// Assembled source work `rhs dot A / 2`, in joules.
    pub source_work_half_j: f64,
    /// Relative difference between the preceding two quantities.
    pub energy_relative_defect: f64,
}

/// Shared-domain field evidence and independently resolved two-coil parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Extraction {
    /// Exact declared geometry and material assumptions.
    pub geometry: Geometry,
    /// Actual mesh settings.
    pub resolution: Resolution,
    /// Meridional node coordinates, in meters.
    pub positions_rz_m: Vec<[f64; 2]>,
    /// P1 triangle connectivity.
    pub triangles: Vec<[usize; 3]>,
    /// Air is0, named regions are1..N, windings are1001/1002.
    pub element_markers: Vec<i32>,
    /// Permanent-magnet bias with both currents zero.
    pub bias: Field,
    /// One ampere in each winding separately, with remanence sources removed.
    pub unit_current: [Field; 2],
    /// Signed axial force factors, in newtons per ampere.
    pub force_factor_tm: [f64; 2],
    /// Permanent-magnet flux linkage in each coil reference, in webers.
    pub bias_flux_linkage_wb: [f64; 2],
    /// `L[i][j]` is winding-i flux linkage from one ampere in winding j.
    /// Both off-diagonal entries are retained without averaging or repairing them.
    pub inductance_h: [[f64; 2]; 2],
    /// Relative off-diagonal reciprocity defect, normalized by geometric-mean self L.
    pub reciprocity_relative_defect: f64,
}

/// Invalid geometry, admission failure or failed magnetic extraction.
#[derive(Debug, thiserror::Error)]
pub enum MotorError {
    /// Invalid extents, materials, names or winding regions.
    #[error(
        "dual-gap geometry requires finite, disjoint regions and two air windings inside the domain"
    )]
    InvalidGeometry,
    /// Unsupported mesh controls or a mesh exceeding the declared node budget.
    #[error("dual-gap mesh controls are invalid or exceed the declared node budget")]
    MeshBudget,
    /// FEM assembly or linear solve failed.
    #[error("dual-gap field solve failed: {0}")]
    Solve(String),
    /// Field extraction did not satisfy finite-state, residual, reciprocity or energy checks.
    #[error("dual-gap field extraction failed: {0}")]
    Extraction(String),
}

impl Geometry {
    /// Construct an assumed symmetric two-magnet/two-gap demonstration geometry.
    ///
    /// Both magnets have the same positive global axial remanence; gap polarity
    /// is determined by the shared field solution, never assigned from a label.
    /// This arrangement and its constant steel permeability do not identify JBL hardware.
    #[must_use]
    pub fn assumed_symmetric_dual_gap() -> Self {
        let mut regions = vec![Region {
            name: "central pole".into(),
            bounds: Bounds {
                radius_m: [0.0, 0.030],
                axial_m: [-0.024, 0.024],
            },
            relative_permeability: 1000.0,
            remanence_rz_t: [0.0, 0.0],
        }];
        for (name, axial) in [
            ("lower plate", [-0.024, -0.016]),
            ("central plate", [-0.004, 0.004]),
            ("upper plate", [0.016, 0.024]),
        ] {
            regions.push(Region {
                name: name.into(),
                bounds: Bounds {
                    radius_m: [0.032, 0.065],
                    axial_m: axial,
                },
                relative_permeability: 1000.0,
                remanence_rz_t: [0.0, 0.0],
            });
        }
        for (name, axial) in [("lower", [-0.016, -0.004]), ("upper", [0.004, 0.016])] {
            regions.push(Region {
                name: format!("{name} magnet"),
                bounds: Bounds {
                    radius_m: [0.032, 0.055],
                    axial_m: axial,
                },
                relative_permeability: 1.05,
                remanence_rz_t: [0.0, 1.2],
            });
            regions.push(Region {
                name: format!("{name} outer return"),
                bounds: Bounds {
                    radius_m: [0.055, 0.065],
                    axial_m: axial,
                },
                relative_permeability: 1000.0,
                remanence_rz_t: [0.0, 0.0],
            });
        }
        Self {
            outer_radius_m: 0.120,
            axial_domain_m: [-0.080, 0.080],
            regions,
            windings: [
                Winding {
                    bounds: Bounds {
                        radius_m: [0.0304, 0.0316],
                        axial_m: [-0.022, -0.018],
                    },
                    turns: 60,
                    orientation: Polarity::Forward,
                },
                Winding {
                    bounds: Bounds {
                        radius_m: [0.0304, 0.0316],
                        axial_m: [0.018, 0.022],
                    },
                    turns: 60,
                    orientation: Polarity::Reversed,
                },
            ],
        }
    }

    /// Validate material data, region ordering, overlap and winding clearance.
    ///
    /// # Errors
    /// Rejects unsupported geometry, nonpositive permeability and nonfinite sources.
    pub fn validate(&self) -> Result<(), MotorError> {
        let domain = Bounds {
            radius_m: [0.0, self.outer_radius_m],
            axial_m: self.axial_domain_m,
        };
        domain.validate()?;
        // A bounded speaker-scale domain prevents accidental pathological allocations.
        if self.outer_radius_m > 1.0
            || self.axial_domain_m[1] - self.axial_domain_m[0] > 2.0
            || self.regions.len() > 32
        {
            return Err(MotorError::InvalidGeometry);
        }
        let inside = |b: Bounds| {
            b.radius_m[1] < self.outer_radius_m
                && b.axial_m[0] > self.axial_domain_m[0]
                && b.axial_m[1] < self.axial_domain_m[1]
        };
        for (i, region) in self.regions.iter().enumerate() {
            region.bounds.validate()?;
            if !inside(region.bounds)
                || region.name.trim().is_empty()
                || region.name.len() > 128
                || !region.relative_permeability.is_finite()
                || region.relative_permeability <= 0.0
                || region.remanence_rz_t.iter().any(|v| !v.is_finite())
                || self.regions[..i].iter().any(|previous| {
                    previous.name == region.name || previous.bounds.overlaps(region.bounds)
                })
            {
                return Err(MotorError::InvalidGeometry);
            }
        }
        for winding in &self.windings {
            winding.bounds.validate()?;
            if !inside(winding.bounds)
                || winding.bounds.radius_m[0] <= 0.0
                || winding.turns == 0
                || winding.turns > 10_000
                || self
                    .regions
                    .iter()
                    .any(|r| r.bounds.overlaps(winding.bounds))
            {
                return Err(MotorError::InvalidGeometry);
            }
        }
        if self.windings[0].bounds.overlaps(self.windings[1].bounds) {
            return Err(MotorError::InvalidGeometry);
        }
        Ok(())
    }
}

/// Extract fresh field parameters and construct their reciprocal reduced assembly.
///
/// Self and mutual inductances and both signed BL values come from the shared
/// FEM solve. Resistances, temperatures and mechanics remain declared inputs.
/// The reduced coil's gap field is the force-equivalent negative radial bias
/// field, consistent with the reduced API's positive-force reference. This
/// function does not promote a serialized or externally modified extraction.
///
/// # Errors
/// Rejects invalid field/model inputs and any failed extraction or assembly gate.
pub fn extract_assembly(
    geometry: &Geometry,
    resolution: Resolution,
    electrical: ElectricalState,
    moving_system: crate::MovingSystemSpec,
) -> Result<(Extraction, crate::dual_coil::DualCoilAssembly), MotorError> {
    moving_system
        .validate()
        .map_err(|e| MotorError::Solve(e.to_string()))?;
    // Validate resistive inputs before admitting any FEM work.
    let mut coils: [crate::dual_coil::Coil; 2] = std::array::from_fn(|i| {
        let winding = &geometry.windings[i];
        crate::dual_coil::Coil {
            resistance_20c_ohm: electrical.resistance_20c_ohm[i],
            resistance_temperature_coefficient_per_k: electrical
                .resistance_temperature_coefficient_per_k[i],
            temperature_c: electrical.temperature_c[i],
            inductance_h: 0.0,
            active_wire_length_m: TAU
                * 0.5
                * (winding.bounds.radius_m[0] + winding.bounds.radius_m[1])
                * f64::from(winding.turns),
            gap_flux_density_t: 0.0,
            winding: winding.orientation,
        }
    });
    for coil in &coils {
        coil.resistance_ohm()
            .map_err(|e| MotorError::Solve(e.to_string()))?;
    }
    let extracted = extract(geometry, resolution)?;
    for (i, coil) in coils.iter_mut().enumerate() {
        let sign = match coil.winding {
            Polarity::Forward => 1.0,
            Polarity::Reversed => -1.0,
        };
        coil.gap_flux_density_t = extracted.force_factor_tm[i] / (sign * coil.active_wire_length_m);
        coil.inductance_h = extracted.inductance_h[i][i];
    }
    let assembly = crate::dual_coil::DualCoilAssembly {
        coils,
        mutual_inductance_h: extracted.inductance_h[0][1],
        moving_system,
    };
    assembly
        .validate()
        .map_err(|e| MotorError::Solve(e.to_string()))?;
    Ok((extracted, assembly))
}

fn coordinates(mut points: Vec<f64>, resolution: Resolution) -> Result<Vec<f64>, MotorError> {
    points.sort_by(f64::total_cmp);
    points.dedup();
    // Do not silently merge distinct physical interfaces or tiny air clearances.
    if points.windows(2).any(|p| p[1] - p[0] < 1.0e-7) {
        return Err(MotorError::InvalidGeometry);
    }
    let mut fine = Vec::new();
    for pair in points.windows(2) {
        let count = ((pair[1] - pair[0]) / resolution.maximum_cell_size_m).ceil() as usize;
        let count = count.max(resolution.subdivisions_per_strip);
        if fine.len().saturating_add(count) >= resolution.maximum_nodes {
            return Err(MotorError::MeshBudget);
        }
        fine.extend((0..count).map(|i| pair[0] + (pair[1] - pair[0]) * i as f64 / count as f64));
    }
    if let Some(&last) = points.last() {
        fine.push(last);
    }
    Ok(fine)
}

fn graded_coordinates(
    mut points: Vec<f64>,
    resolution: Resolution,
    interior: [f64; 2],
    exterior_length_m: Option<f64>,
) -> Result<Vec<f64>, MotorError> {
    let Some(scale) = exterior_length_m else {
        return coordinates(points, resolution);
    };
    points.sort_by(f64::total_cmp);
    points.dedup();
    if points.windows(2).any(|p| p[1] - p[0] < 1.0e-7) {
        return Err(MotorError::InvalidGeometry);
    }
    let mut fine = Vec::new();
    for pair in points.windows(2) {
        let width = pair[1] - pair[0];
        let lower = pair[1] <= interior[0];
        let upper = pair[0] >= interior[1];
        let graded = lower || upper;
        let log_width = (width / scale).ln_1p();
        // The first outward step is <= h; spacing grows smoothly farther away.
        let count = if graded {
            (log_width / (resolution.maximum_cell_size_m / scale).ln_1p()).ceil() as usize
        } else {
            (width / resolution.maximum_cell_size_m).ceil() as usize
        }
        .max(resolution.subdivisions_per_strip);
        if fine.len().saturating_add(count) >= resolution.maximum_nodes {
            return Err(MotorError::MeshBudget);
        }
        for i in 0..count {
            let fraction = i as f64 / count as f64;
            let coordinate = if i == 0 {
                pair[0] // Preserve feature and boundary coordinates bit-for-bit.
            } else if lower {
                pair[1] - scale * (log_width * (1.0 - fraction)).exp_m1()
            } else if upper {
                pair[0] + scale * (log_width * fraction).exp_m1()
            } else {
                pair[0] + width * i as f64 / count as f64
            };
            fine.push(coordinate);
        }
    }
    if let Some(&last) = points.last() {
        fine.push(last);
    }
    if fine.iter().any(|x| !x.is_finite()) || fine.windows(2).any(|p| p[1] <= p[0]) {
        return Err(MotorError::MeshBudget);
    }
    Ok(fine)
}

fn build_mesh(
    geometry: &Geometry,
    resolution: Resolution,
) -> Result<(Mesh, Vec<usize>), MotorError> {
    build_mesh_with_grading(geometry, resolution, None)
}

fn build_mesh_with_grading(
    geometry: &Geometry,
    resolution: Resolution,
    exterior_length_m: Option<f64>,
) -> Result<(Mesh, Vec<usize>), MotorError> {
    geometry.validate()?;
    // Bound the mapping scale to the admitted speaker-domain length range.
    if exterior_length_m.is_some_and(|s| !s.is_finite() || !(1e-7..=2.0).contains(&s)) {
        return Err(MotorError::MeshBudget);
    }
    if !resolution.maximum_cell_size_m.is_finite()
        || resolution.maximum_cell_size_m <= 0.0
        || !(1..=128).contains(&resolution.subdivisions_per_strip)
        || !(16..=2_000_000).contains(&resolution.maximum_nodes)
        || !(2..=12).contains(&resolution.quadrature_order)
        || !(1..=32_000_000).contains(&resolution.maximum_quadrature_states)
    {
        return Err(MotorError::MeshBudget);
    }
    let mut radial = vec![0.0, geometry.outer_radius_m];
    let mut axial = geometry.axial_domain_m.to_vec();
    for bounds in geometry
        .regions
        .iter()
        .map(|r| r.bounds)
        .chain(geometry.windings.iter().map(|w| w.bounds))
    {
        radial.extend(bounds.radius_m);
        axial.extend(bounds.axial_m);
    }
    // Only complete strips outside the physical assembly's bounding box are graded.
    // All material and winding feature coordinates and interior cells stay exact.
    let radial_extent = radial[2..].iter().copied().fold(0.0_f64, f64::max);
    let axial_extent = axial[2..]
        .iter()
        .fold([f64::INFINITY, f64::NEG_INFINITY], |v, &z| {
            [v[0].min(z), v[1].max(z)]
        });
    let radial = graded_coordinates(radial, resolution, [0.0, radial_extent], exterior_length_m)?;
    let axial = graded_coordinates(axial, resolution, axial_extent, exterior_length_m)?;
    if radial.len().saturating_mul(axial.len()) > resolution.maximum_nodes {
        return Err(MotorError::MeshBudget);
    }
    // Bound the recovered quadrature-state allocation as well as nodal storage.
    let cells = (radial.len() - 1)
        .saturating_mul(axial.len() - 1)
        .saturating_mul(2);
    let points = QuadratureRule::new(ElementType::Triangle, resolution.quadrature_order)
        .iter()
        .count();
    if cells.saturating_mul(points) > resolution.maximum_quadrature_states {
        return Err(MotorError::MeshBudget);
    }
    let mut mesh = Mesh::new(2);
    let mut constrained = Vec::new();
    for (j, &z) in axial.iter().enumerate() {
        for (i, &r) in radial.iter().enumerate() {
            if i == 0 || i + 1 == radial.len() || j == 0 || j + 1 == axial.len() {
                constrained.push(mesh.num_nodes());
            }
            mesh.add_node(Point::new_2d(r, z));
        }
    }
    for (j, z) in axial.windows(2).enumerate() {
        for (i, r) in radial.windows(2).enumerate() {
            let r = 0.5 * (r[0] + r[1]);
            let z = 0.5 * (z[0] + z[1]);
            let mut marker = geometry
                .regions
                .iter()
                .position(|region| region.bounds.contains(r, z))
                .map_or(0, |i| (i + 1) as i32);
            for (k, winding) in geometry.windings.iter().enumerate() {
                if winding.bounds.contains(r, z) {
                    marker = 1001 + k as i32;
                }
            }
            let a = j * radial.len() + i;
            let b = a + 1;
            let c = a + radial.len();
            let d = c + 1;
            // Mirrored diagonals preserve a symmetric fixture's axial reflection.
            let triangles = if z < 0.0 {
                [[a, b, d], [a, d, c]]
            } else {
                [[a, b, c], [b, d, c]]
            };
            for triangle in triangles {
                let index = mesh.num_elements();
                mesh.add_element(ElementType::Triangle, triangle.to_vec());
                mesh.elements[index].marker = marker;
            }
        }
    }
    Ok((mesh, constrained))
}

/// Extract bias BL, flux linkage and the full signed inductance matrix.
///
/// One constrained field matrix is factored once for the bias and both unit
/// currents. These are three shared-domain FEM states, not isolated coil solves.
///
/// # Errors
/// Rejects invalid inputs, mesh admission failures, failed solves and failed closure gates.
pub fn extract(geometry: &Geometry, resolution: Resolution) -> Result<Extraction, MotorError> {
    let (mesh, constrained) = build_mesh(geometry, resolution)?;
    let mut materials = BTreeMap::new();
    for marker in [0, 1001, 1002] {
        materials.insert(
            marker,
            MagneticConstitutiveLaw::linear(MU_0).map_err(|e| MotorError::Solve(e.to_string()))?,
        );
    }
    for (i, region) in geometry.regions.iter().enumerate() {
        materials.insert(
            (i + 1) as i32,
            MagneticConstitutiveLaw::linear(MU_0 * region.relative_permeability)
                .map_err(|e| MotorError::Solve(e.to_string()))?,
        );
    }
    // The rational A_theta/r terms require a separate quadrature-control study.
    let problem = AxisymmetricNonlinearMagneticProblem {
        mesh,
        materials,
        azimuthal_current_density_a_per_m2: BTreeMap::new(),
        quadrature_order: resolution.quadrature_order,
    };
    let zeros = vec![0.0; problem.num_dofs()];
    let (_, matrix) = problem
        .assemble(&zeros, 1.0)
        .map_err(|e| MotorError::Solve(e.to_string()))?;
    let (bias_rhs, mut coil_rhs) = source_vectors(&problem, geometry);
    let mut system =
        FemSystem::try_new(matrix, bias_rhs).map_err(|e| MotorError::Solve(e.to_string()))?;
    try_apply_homogeneous_dirichlet_dofs(&mut system, &constrained)
        .map_err(|e| MotorError::Solve(e.to_string()))?;
    for rhs in &mut coil_rhs {
        for &dof in &constrained {
            rhs[dof] = 0.0;
        }
    }
    let csr = system.matrix.to_csr();
    let factor = sonium_solvers::factorize_sparse(
        &csr,
        &sonium_solvers::SparseDirectConfig {
            matrix_class: sonium_solvers::MatrixClass::SymmetricPositiveDefinite,
            method: sonium_solvers::SparseDirectMethod::SimplicialCholesky,
            ordering: sonium_solvers::Ordering::Auto,
            ..Default::default()
        },
        None,
    )
    .map_err(|e| MotorError::Solve(e.to_string()))?;
    let solve = |rhs: &[f64]| -> Result<Field, MotorError> {
        let mut potential = factor
            .solve(rhs)
            .map_err(|e| MotorError::Solve(e.to_string()))?;
        let norm = |x: &[f64]| x.iter().fold(0.0_f64, |sum, v| sum.hypot(*v));
        let mut residual: Vec<_> = csr
            .apply(&potential)
            .iter()
            .zip(rhs)
            .map(|(a, b)| b - a)
            .collect();
        let rhs_norm = norm(rhs);
        let scaled_norm = |r: &[f64]| {
            if rhs_norm == 0.0 {
                norm(r)
            } else {
                norm(r) / rhs_norm
            }
        };
        let mut true_relative_residual = scaled_norm(&residual);
        let mut residual_history = vec![true_relative_residual];
        // Correct factorization roundoff, retaining only measured improvements.
        // This target is stricter than the unchanged 1e-9 publication gate.
        const REFINEMENT_TARGET: f64 = 1.0e-11;
        const MAX_REFINEMENT_STEPS: usize = 3;
        for _ in 0..MAX_REFINEMENT_STEPS {
            if true_relative_residual <= REFINEMENT_TARGET {
                break;
            }
            let correction = factor
                .solve(&residual)
                .map_err(|e| MotorError::Solve(e.to_string()))?;
            let candidate: Vec<_> = potential
                .iter()
                .zip(correction)
                .map(|(x, dx)| x + dx)
                .collect();
            let candidate_residual: Vec<_> = rhs
                .iter()
                .zip(csr.apply(&candidate))
                .map(|(b, a)| b - a)
                .collect();
            let candidate_norm = scaled_norm(&candidate_residual);
            if !candidate_norm.is_finite() || candidate_norm >= true_relative_residual {
                break;
            }
            potential = candidate;
            residual = candidate_residual;
            true_relative_residual = candidate_norm;
            residual_history.push(true_relative_residual);
        }
        let states = problem
            .quadrature_state(&potential)
            .map_err(|e| MotorError::Solve(e.to_string()))?;
        let quadratic_field_energy_j: f64 = states
            .iter()
            .map(|s| s.energy_density_j_per_m3 * s.integration_weight_m3)
            .sum();
        let source_work_half_j: f64 = rhs.iter().zip(&potential).map(|(f, a)| 0.5 * f * a).sum();
        let scale = quadratic_field_energy_j.abs().max(source_work_half_j.abs());
        let energy_relative_defect = if scale == 0.0 {
            0.0
        } else {
            (quadratic_field_energy_j - source_work_half_j).abs() / scale
        };
        if potential.iter().any(|v| !v.is_finite())
            || !true_relative_residual.is_finite()
            || true_relative_residual > 1e-9
            || !energy_relative_defect.is_finite()
            || energy_relative_defect > 1e-9
        {
            return Err(MotorError::Extraction(format!(
                "nonfinite state={}, true residual={true_relative_residual:.6e}, energy defect={energy_relative_defect:.6e}",
                potential.iter().any(|v| !v.is_finite())
            )));
        }
        Ok(Field {
            potential_atheta_tm: potential,
            true_relative_residual,
            residual_history,
            quadratic_field_energy_j,
            source_work_half_j,
            energy_relative_defect,
        })
    };
    let bias = solve(&system.rhs)?;
    let unit_current = [solve(&coil_rhs[0])?, solve(&coil_rhs[1])?];
    let mut force_factor_tm = [0.0; 2];
    for state in problem
        .quadrature_state(&bias.potential_atheta_tm)
        .map_err(|e| MotorError::Solve(e.to_string()))?
    {
        if state.marker == 1001 || state.marker == 1002 {
            let k = (state.marker - 1001) as usize;
            force_factor_tm[k] -= geometry.windings[k].current_density_per_amp()
                * state.flux_density_rz_t[0]
                * state.integration_weight_m3;
        }
    }
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let bias_flux_linkage_wb = [
        dot(&coil_rhs[0], &bias.potential_atheta_tm),
        dot(&coil_rhs[1], &bias.potential_atheta_tm),
    ];
    let inductance_h = std::array::from_fn(|i| {
        std::array::from_fn(|j| dot(&coil_rhs[i], &unit_current[j].potential_atheta_tm))
    });
    let scale = inductance_h[0][0].sqrt() * inductance_h[1][1].sqrt();
    let reciprocity_relative_defect = (inductance_h[0][1] - inductance_h[1][0]).abs() / scale;
    if force_factor_tm
        .iter()
        .chain(&bias_flux_linkage_wb)
        .any(|v| !v.is_finite())
        || inductance_h.iter().flatten().any(|v| !v.is_finite())
        || !scale.is_finite()
        || scale <= 0.0
        || inductance_h[0][1].abs().max(inductance_h[1][0].abs()) > scale
        || !reciprocity_relative_defect.is_finite()
        || reciprocity_relative_defect > 1e-9
    {
        return Err(MotorError::Extraction(format!(
            "BL={force_factor_tm:?}, L={inductance_h:?}, reciprocity defect={reciprocity_relative_defect:.6e}"
        )));
    }
    Ok(Extraction {
        geometry: geometry.clone(),
        resolution,
        positions_rz_m: problem.mesh.nodes.iter().map(|p| [p.x, p.y]).collect(),
        triangles: problem
            .mesh
            .elements
            .iter()
            .map(|e| [e.nodes[0], e.nodes[1], e.nodes[2]])
            .collect(),
        element_markers: problem.mesh.elements.iter().map(|e| e.marker).collect(),
        bias,
        unit_current,
        force_factor_tm,
        bias_flux_linkage_wb,
        inductance_h,
        reciprocity_relative_defect,
    })
}

fn source_vectors(
    problem: &AxisymmetricNonlinearMagneticProblem,
    geometry: &Geometry,
) -> (Vec<f64>, [Vec<f64>; 2]) {
    let space = H1Space::new(PolynomialDegree::P1);
    let mut bias_rhs = vec![0.0; problem.num_dofs()];
    let mut coil_rhs = [bias_rhs.clone(), bias_rhs.clone()];
    for (index, element) in problem.mesh.elements.iter().enumerate() {
        let dofs = space.local_to_global(&problem.mesh, index);
        for point in QuadratureRule::new(ElementType::Triangle, problem.quadrature_order).iter() {
            let tab = space.tabulate(&problem.mesh, index, point.xi(), point.eta(), point.zeta());
            let r = tab.physical_coords[0];
            let weight = TAU * r * tab.det_j * point.weight;
            if element.marker > 0 && element.marker < 1001 {
                let region = &geometry.regions[element.marker as usize - 1];
                let nu = 1.0 / (MU_0 * region.relative_permeability);
                for (local, &global) in dofs.iter().enumerate() {
                    bias_rhs[global] += nu
                        * (-region.remanence_rz_t[0] * tab.grad(local, 1)
                            + region.remanence_rz_t[1]
                                * (tab.grad(local, 0) + tab.value(local) / r))
                        * weight;
                }
            }
            if element.marker == 1001 || element.marker == 1002 {
                let k = (element.marker - 1001) as usize;
                let density = geometry.windings[k].current_density_per_amp();
                for (local, &global) in dofs.iter().enumerate() {
                    coil_rhs[k][global] += density * tab.value(local) * weight;
                }
            }
        }
    }
    (bias_rhs, coil_rhs)
}
