//! Geometry-derived, lossless interior pressure/volume-flow reference maps.
//!
//! Reuses the existing product interior mesh and P1/P2 Helmholtz FEM assembler.
//! RMS exp(+iωt) phasors are used. Each source prescribes uniform **inward**
//! volume flow on its identified patch; positive pressure acts against that
//! flow. All remaining boundaries are rigid. The matrix is
//! `Z = iωρ Bᵀ (K − k²M)⁻¹ B`, where each column of B integrates the
//! patch's basis functions divided by its actual area. It includes mutual
//! cavity loading and standing waves, without a volume-equivalent cylinder.
//!
//! This bounded reference does not add damping, remove physical poles, model
//! vibrating walls, or itself select the project/circuit. The canonical
//! `interior_system` adapter supplies geometry and closes the circuit. A
//! resolved port bore is already part of the supplied fluid mesh; its lumped
//! inertance must not be added a second time by the coupling adapter.

// Rust guideline compliant 2026-02-21

use std::collections::{BTreeMap, BTreeSet};

use num_complex::Complex64;
use serde::Serialize;
use sonium_fem::{
    basis::PolynomialDegree,
    mesh::ElementType,
    physics::acoustics::pressure::{AcousticsAssemblerExt, build_acoustics_assembler},
};
use sonium_sim_speaker_modeling::{ProductInteriorMesh, ProductInteriorPatchKind};
use sonium_solvers::{direct::SparseLuFactorization, sparse::CsrMatrix};
use sonium_speaker_contract::interior_result::{
    MAX_INTERIOR_PRESSURE_NODES, MAX_INTERIOR_TETRAHEDRA,
};

/// A stable source identity and its existing interior boundary selection.
#[derive(Debug, Clone, Serialize)]
pub struct InteriorFlowSource {
    /// Identity retained in matrix row and column order.
    pub id: String,
    /// One driver rear or resolved port mouth from the mesh registry.
    pub patch: ProductInteriorPatchKind,
}

/// Numerical checks on the raw, unsymmetrized interior matrix.
#[derive(Debug, Clone, Serialize)]
pub struct InteriorLoadDiagnostics {
    /// Physical frequency in hertz.
    pub frequency_hz: f64,
    /// Pressure degrees of freedom.
    pub pressure_dofs: usize,
    /// Unit input used by the retained pressure basis.
    pub basis_kind: String,
    /// Scattering-energy defect for a reference-effort basis, when applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub maximum_reference_energy_identity_error: Option<f64>,
    /// Actual pressure polynomial degree (1 or 2).
    pub pressure_degree: u8,
    /// Actual numeric backend and scalar arithmetic.
    pub linear_solver: String,
    /// Nonzeros of the actual unmodified sparse Helmholtz matrix.
    pub helmholtz_nonzeros: usize,
    /// Stored LU entries, including the unit diagonal, before factor release.
    pub factor_nonzeros: usize,
    /// Largest number of true-residual iterative-refinement corrections.
    pub maximum_refinement_iterations: usize,
    /// Actual tetrahedral fluid volume in cubic meters.
    pub fluid_volume_m3: f64,
    /// Maximum unit-source true relative equation residual.
    pub maximum_relative_residual: f64,
    /// Maximum deviation of integrated injection weights from unity.
    pub maximum_flow_normalization_error: f64,
    /// Relative complex-transpose defect; no averaging is applied.
    pub relative_reciprocity_defect: f64,
    /// Maximum relative error in the integrated acoustic continuity equation.
    pub maximum_continuity_error: f64,
}

/// Full mutual cavity loading and retained unit-flow nodal fields.
#[derive(Debug, Clone)]
pub struct InteriorAcousticOperator {
    sources: Vec<InteriorFlowSource>,
    areas_m2: Vec<f64>,
    impedance: Vec<Vec<Complex64>>,
    unit_pressure: Vec<Vec<Complex64>>,
    volume_mean_pressure_per_flow: Vec<Complex64>,
    diagnostics: InteriorLoadDiagnostics,
}

impl InteriorAcousticOperator {
    /// Condense one connected tetrahedral cavity onto all named flow interfaces.
    ///
    /// Admits at most 50,000 pressure nodes, 250,000 tetrahedra, 2.5 million
    /// Helmholtz nonzeros, and 32 sources. Existing real supernodal sparse LU
    /// with strict partial pivoting factors the unmodified lossless P1/P2 matrix
    /// (COLAMD for P1; nested dissection for the denser symmetric P2 graph)
    /// once per frequency. Complex pressure is restored before true checks.
    /// At most three residual corrections are attempted. The original 1e-8
    /// residual/continuity/reciprocity gates remain unchanged; no diagonal
    /// shift, damping, symmetry repair, or pole removal is introduced.
    /// Factor fill is checked after factorization (50 million entries); these
    /// input/fill limits do not promise a universal peak memory or runtime.
    /// Every driver-rear/port-mouth patch must occur exactly once; other
    /// registered patches remain rigid. Stored patch areas and volume are
    /// checked against geometry, rather than used as normalization constants.
    ///
    /// # Errors
    /// Rejects invalid medium/frequency, unsupported or malformed meshes,
    /// incomplete/duplicate source selections, inconsistent geometry metadata,
    /// resource overruns, singular systems, nonfinite fields, or failed true
    /// residual/continuity/reciprocity checks. Near cavity poles a successful
    /// solve alone does not establish mesh convergence.
    pub fn build(
        interior: &ProductInteriorMesh,
        sources: &[InteriorFlowSource],
        frequency_hz: f64,
        density_kg_per_m3: f64,
        sound_speed_m_per_s: f64,
    ) -> Result<Self, String> {
        let InteriorDiscretization {
            n,
            volume,
            volume_weights,
            weights,
            areas_m2,
            omega,
            csr,
            node_count,
        } = prepare_discretization(
            interior,
            sources,
            frequency_hz,
            density_kg_per_m3,
            sound_speed_m_per_s,
        )?;
        // K-k²M is exactly real in this explicitly rigid, lossless model.
        // A unit real inward flow gives purely imaginary RMS pressure. Solve
        // that real system exactly, then restore i before checking the original
        // complex FEM equation. This is not clipping or symmetry repair.
        let real_matrix = CsrMatrix::try_from_raw_parts(
            n,
            n,
            csr.row_ptrs.clone(),
            csr.col_indices.clone(),
            csr.values.iter().map(|v| v.re).collect(),
        )
        .map_err(|e| e.to_string())?;
        let linear_solver;
        let factors = if node_count == 10 {
            linear_solver = "real supernodal sparse LU, nested dissection, strict partial pivoting";
            let symbolic = SparseLuFactorization::analyze_supernodal_with_column_perm(
                &real_matrix,
                sonium_solvers::direct::sparse_lu::nd_ordering(&real_matrix),
            )
            .map_err(|e| format!("interior sparse symbolic analysis: {e}"))?;
            SparseLuFactorization::factorize_supernodal_with_symbolic(&real_matrix, &symbolic, 1.0)
        } else {
            linear_solver = "real supernodal sparse LU, COLAMD, strict partial pivoting";
            SparseLuFactorization::factorize_supernodal(&real_matrix)
        }
        .map_err(|e| format!("interior sparse factorization: {e}"))?;
        if factors.factor_nonzeros() > 50_000_000 {
            return Err("interior sparse factor fill exceeds 50 million entries".into());
        }
        let factor_nonzeros = factors.factor_nonzeros();
        let mut maximum_refinement_iterations = 0;
        let mut unit_pressure = Vec::new();
        let mut maximum_relative_residual = 0.0_f64;
        let mut maximum_continuity_error = 0.0_f64;
        for w in &weights {
            let rhs: Vec<_> = w
                .iter()
                .map(|v| Complex64::new(0.0, omega * density_kg_per_m3 * v))
                .collect();
            // Tight refinement target improves accuracy when attainable. The
            // independently reconstructed original 1e-8 gate decides admission.
            let real_rhs: Vec<_> = rhs.iter().map(|v| v.im).collect();
            let refined = factors
                .solve_refined(&real_matrix, &real_rhs, 1e-11, 3)
                .map_err(|e| format!("interior sparse solve/refinement: {e}"))?;
            maximum_refinement_iterations = maximum_refinement_iterations.max(refined.iterations);
            let state: Vec<_> = refined
                .x
                .into_iter()
                .map(|v| Complex64::new(0.0, v))
                .collect();
            if state.iter().any(|v| !v.is_finite()) {
                return Err("interior solve returned nonfinite pressure".into());
            }
            let action = csr.matvec(&state);
            let residual: f64 = action
                .iter()
                .zip(&rhs)
                .map(|(a, b)| (a - b).norm_sqr())
                .sum();
            let rhs_norm_squared = rhs.iter().map(Complex64::norm_sqr).sum::<f64>();
            if !residual.is_finite() || !rhs_norm_squared.is_finite() || rhs_norm_squared <= 0.0 {
                return Err("interior equation norm overflowed or underflowed".into());
            }
            let relative_residual = (residual / rhs_norm_squared).sqrt();
            maximum_relative_residual = maximum_relative_residual.max(relative_residual);
            // Constant test function: iω ∫p dV/(ρc²) = Qin = 1 m³/s.
            let integral: Complex64 = volume_weights.iter().zip(&state).map(|(v, p)| v * p).sum();
            let continuity = Complex64::new(0.0, omega)
                / (density_kg_per_m3 * sound_speed_m_per_s.powi(2))
                * integral;
            if !continuity.is_finite() {
                return Err("interior continuity norm overflowed".into());
            }
            maximum_continuity_error = maximum_continuity_error.max((continuity - 1.0).norm());
            unit_pressure.push(state);
        }
        let impedance: Vec<Vec<Complex64>> = weights
            .iter()
            .map(|w| {
                unit_pressure
                    .iter()
                    .map(|p| w.iter().zip(p).map(|(a, b)| a * b).sum())
                    .collect()
            })
            .collect();
        let scale = impedance
            .iter()
            .flatten()
            .map(|z| z.norm())
            .fold(0.0_f64, f64::max)
            .max(f64::MIN_POSITIVE);
        if !scale.is_finite() || impedance.iter().flatten().any(|z| !z.is_finite()) {
            return Err("interior load normalization overflowed".into());
        }
        let relative_reciprocity_defect = (0..sources.len())
            .flat_map(|i| (0..sources.len()).map(move |j| (i, j)))
            .map(|(i, j)| (impedance[i][j] - impedance[j][i]).norm() / scale)
            .fold(0.0_f64, f64::max);
        if maximum_relative_residual > 1e-8
            || maximum_continuity_error > 1e-8
            || relative_reciprocity_defect > 1e-8
            || !maximum_relative_residual.is_finite()
            || impedance.iter().flatten().any(|z| !z.is_finite())
        {
            return Err(format!(
                "interior checks failed: residual={maximum_relative_residual:e}, continuity={maximum_continuity_error:e}, reciprocity={relative_reciprocity_defect:e}"
            ));
        }
        let diagnostics = InteriorLoadDiagnostics {
            frequency_hz,
            pressure_dofs: n,
            basis_kind: "unit_inward_volume_flow".into(),
            maximum_reference_energy_identity_error: None,
            pressure_degree: if node_count == 4 { 1 } else { 2 },
            linear_solver: linear_solver.into(),
            helmholtz_nonzeros: csr.nnz(),
            factor_nonzeros,
            maximum_refinement_iterations,
            fluid_volume_m3: volume,
            maximum_relative_residual,
            maximum_flow_normalization_error: weights
                .iter()
                .map(|w| (w.iter().sum::<f64>() - 1.0).abs())
                .fold(0.0_f64, f64::max),
            relative_reciprocity_defect,
            maximum_continuity_error,
        };
        let volume_mean_pressure_per_flow = unit_pressure
            .iter()
            .map(|state| {
                volume_weights
                    .iter()
                    .zip(state)
                    .map(|(v, p)| v * p)
                    .sum::<Complex64>()
                    / volume
            })
            .collect();
        Ok(Self {
            sources: sources.to_vec(),
            areas_m2,
            impedance,
            unit_pressure,
            volume_mean_pressure_per_flow,
            diagnostics,
        })
    }

    /// Return source identities in pressure-row and inward-flow-column order.
    pub fn sources(&self) -> &[InteriorFlowSource] {
        &self.sources
    }

    /// Return actual source areas in square meters.
    pub fn areas_m2(&self) -> &[f64] {
        &self.areas_m2
    }

    /// Return the raw RMS pressure/inward-volume-flow matrix in Pa s/m³.
    pub fn impedance(&self) -> &[Vec<Complex64>] {
        &self.impedance
    }

    /// Return raw volume-average pressure per unit inward flow in Pa s/m³.
    pub fn volume_mean_pressure_per_flow(&self) -> &[Complex64] {
        &self.volume_mean_pressure_per_flow
    }

    /// Return numerical reference checks without a physical qualification claim.
    pub fn diagnostics(&self) -> &InteriorLoadDiagnostics {
        &self.diagnostics
    }

    /// Recompose nodal RMS pressure for arbitrary coherent inward volume flows.
    ///
    /// # Errors
    /// Rejects wrong source count, nonfinite flows, or overflowed pressure.
    pub fn pressure(&self, inward_flows_m3_per_s: &[Complex64]) -> Result<Vec<Complex64>, String> {
        if inward_flows_m3_per_s.len() != self.sources.len()
            || inward_flows_m3_per_s.iter().any(|q| !q.is_finite())
        {
            return Err("interior flows must be finite and match source order".into());
        }
        let pressure: Vec<Complex64> = (0..self.diagnostics.pressure_dofs)
            .map(|i| {
                self.unit_pressure
                    .iter()
                    .zip(inward_flows_m3_per_s)
                    .map(|(p, q)| p[i] * q)
                    .sum()
            })
            .collect();
        if pressure.iter().any(|p| !p.is_finite()) {
            return Err("interior pressure overflowed".into());
        }
        Ok(pressure)
    }
}

#[derive(Debug)]
pub(crate) struct InteriorDiscretization {
    pub n: usize,
    pub volume: f64,
    pub volume_weights: Vec<f64>,
    pub weights: Vec<Vec<f64>>,
    pub areas_m2: Vec<f64>,
    pub omega: f64,
    pub csr: CsrMatrix<Complex64>,
    pub node_count: usize,
}

pub(crate) fn prepare_discretization(
    interior: &ProductInteriorMesh,
    sources: &[InteriorFlowSource],
    frequency_hz: f64,
    density_kg_per_m3: f64,
    sound_speed_m_per_s: f64,
) -> Result<InteriorDiscretization, String> {
    if [frequency_hz, density_kg_per_m3, sound_speed_m_per_s]
        .into_iter()
        .any(|v| !v.is_finite() || v <= 0.0)
    {
        return Err(
            "interior frequency, density and sound speed must be finite and positive".into(),
        );
    }
    let mesh = &interior.mesh;
    let n = mesh.nodes.len();
    if mesh.dimension != 3
        || !(4..=MAX_INTERIOR_PRESSURE_NODES).contains(&n)
        || mesh.elements.is_empty()
        || mesh.elements.len() > MAX_INTERIOR_TETRAHEDRA
        || !(1..=32).contains(&sources.len())
        || mesh.boundaries.len() > 100_000
        || interior.patches.len() > 16384
    {
        return Err(
            "interior sparse reference resource limits exceeded or empty mesh/sources".into(),
        );
    }
    if mesh
        .nodes
        .iter()
        .any(|p| !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite())
    {
        return Err("interior mesh has nonfinite coordinates".into());
    }
    let mut face_counts = BTreeMap::<[usize; 3], usize>::new();
    let mut face_owner = BTreeMap::<[usize; 3], usize>::new();
    let mut adjacency = vec![Vec::new(); mesh.elements.len()];
    let mut volume_weights = vec![0.0; n];
    let node_count = mesh.elements[0].nodes.len();
    let degree = match node_count {
        4 => PolynomialDegree::P1,
        10 => PolynomialDegree::P2,
        _ => return Err("interior requires P1 or affine P2 tetrahedra".into()),
    };
    let mut used = vec![false; n];
    let mut edge_nodes = BTreeMap::new();
    let corners: BTreeSet<_> = mesh
        .elements
        .iter()
        .flat_map(|e| e.nodes.iter().take(4))
        .copied()
        .collect();
    let mut midpoint_edges = BTreeMap::new();
    for (element_index, element) in mesh.elements.iter().enumerate() {
        if element.element_type != ElementType::Tetrahedron
            || element.nodes.len() != node_count
            || element.nodes.iter().any(|&i| i >= n)
            || element.nodes.iter().copied().collect::<BTreeSet<_>>().len() != node_count
        {
            return Err("interior requires uniform valid P1 or affine P2 tetrahedra".into());
        }
        let [a, b, c, d] = [
            element.nodes[0],
            element.nodes[1],
            element.nodes[2],
            element.nodes[3],
        ];
        let x = difference(mesh, b, a);
        let y = difference(mesh, c, a);
        let z = difference(mesh, d, a);
        let volume = dot(x, cross(y, z)).abs() / 6.0;
        if !volume.is_finite() || volume <= 0.0 {
            return Err("interior contains a degenerate tetrahedron".into());
        }
        for (local, &i) in element.nodes.iter().enumerate() {
            used[i] = true;
            // Exact affine tetrahedron integrals: P2 vertices -V/20,
            // edge nodes V/5. Negative vertex weights are physical basis
            // integrals, and must not be clipped or mass-lumped.
            volume_weights[i] += if node_count == 4 {
                volume / 4.0
            } else if local < 4 {
                -volume / 20.0
            } else {
                volume / 5.0
            };
        }
        if node_count == 10 {
            for (local, &(a, b)) in ElementType::Tetrahedron.local_edges().iter().enumerate() {
                let mut edge = [element.nodes[a], element.nodes[b]];
                edge.sort_unstable();
                let midpoint = element.nodes[4 + local];
                if corners.contains(&midpoint)
                    || midpoint_edges
                        .insert(midpoint, edge)
                        .is_some_and(|old| old != edge)
                    || edge_nodes
                        .insert(edge, midpoint)
                        .is_some_and(|old| old != midpoint)
                    || mesh.nodes[edge[0]]
                        .midpoint(&mesh.nodes[edge[1]])
                        .distance(&mesh.nodes[midpoint])
                        > 1e-12
                {
                    return Err("interior P2 nodes must be shared affine edge midpoints".into());
                }
            }
        }
        for mut face in [[a, b, c], [a, b, d], [a, c, d], [b, c, d]] {
            face.sort_unstable();
            *face_counts.entry(face).or_default() += 1;
            if let Some(&owner) = face_owner.get(&face) {
                adjacency[element_index].push(owner);
                adjacency[owner].push(element_index);
            } else {
                face_owner.insert(face, element_index);
            }
        }
    }
    let mut visited = BTreeSet::new();
    let mut pending = vec![0];
    while let Some(i) = pending.pop() {
        if visited.insert(i) {
            pending.extend(
                adjacency[i]
                    .iter()
                    .copied()
                    .filter(|j| !visited.contains(j)),
            );
        }
    }
    if visited.len() != mesh.elements.len()
        || used.iter().any(|v| !v)
        || face_counts.values().any(|&count| count > 2)
    {
        return Err("interior must be one connected manifold volume with no unused nodes".into());
    }
    let expected_boundary: BTreeSet<_> = face_counts
        .iter()
        .filter_map(|(f, &count)| (count == 1).then_some(*f))
        .collect();
    let mut actual_boundary = BTreeSet::new();
    for face in &mesh.boundaries {
        if face.nodes.len() != if node_count == 4 { 3 } else { 6 }
            || face.nodes.iter().any(|&i| i >= n)
        {
            return Err("interior requires triangular boundary faces".into());
        }
        let mut key = [face.nodes[0], face.nodes[1], face.nodes[2]];
        key.sort_unstable();
        if !actual_boundary.insert(key) {
            return Err("duplicate interior boundary face".into());
        }
        if node_count == 10 {
            for (local, &(a, b)) in ElementType::Triangle.local_edges().iter().enumerate() {
                let mut edge = [face.nodes[a], face.nodes[b]];
                edge.sort_unstable();
                if edge_nodes.get(&edge) != Some(&face.nodes[3 + local]) {
                    return Err("interior P2 trace does not match volume edge nodes".into());
                }
            }
        }
    }
    if actual_boundary != expected_boundary {
        return Err("interior boundary does not cover the tetrahedral exterior exactly".into());
    }
    let volume: f64 = volume_weights.iter().sum();
    if !relative_agreement(volume, interior.diagnostics.fluid_volume_m3) {
        return Err("interior stored fluid volume differs from tetrahedral volume".into());
    }
    let required: BTreeSet<_> = interior
        .patches
        .iter()
        .filter_map(|p| is_interface(p.kind).then_some(p.kind))
        .collect();
    let selected: BTreeSet<_> = sources.iter().map(|s| s.patch).collect();
    let ids: BTreeSet<_> = sources.iter().map(|s| s.id.as_str()).collect();
    if selected != required
        || selected.len() != sources.len()
        || ids.len() != sources.len()
        || ids.iter().any(|s| s.trim().is_empty())
        || selected.iter().any(|&s| !is_interface(s))
    {
        return Err("interior sources must uniquely cover every driver rear and port mouth".into());
    }
    let mut covered = BTreeSet::new();
    let mut kinds = BTreeSet::new();
    for patch in &interior.patches {
        if !kinds.insert(patch.kind) || patch.boundary_faces.is_empty() {
            return Err("interior patch identities must be unique and nonempty".into());
        }
        for &i in &patch.boundary_faces {
            if i >= mesh.boundaries.len()
                || !covered.insert(i)
                || mesh.boundaries[i].marker != patch.marker
            {
                return Err(
                    "interior patch faces must be disjoint, valid and match their marker".into(),
                );
            }
        }
    }
    if covered.len() != mesh.boundaries.len() {
        return Err("interior patch registry must cover every boundary face".into());
    }
    let mut weights = Vec::new();
    let mut areas_m2 = Vec::new();
    for source in sources {
        let patch = interior
            .patch(source.patch)
            .ok_or("missing interior patch")?;
        let mut column = vec![0.0; n];
        let mut area = 0.0;
        for &i in &patch.boundary_faces {
            let face = &mesh.boundaries[i];
            let [a, b, c] = [face.nodes[0], face.nodes[1], face.nodes[2]];
            let normal = cross(difference(mesh, b, a), difference(mesh, c, a));
            let face_area = dot(normal, normal).sqrt() / 2.0;
            if !face_area.is_finite() || face_area <= 0.0 {
                return Err("degenerate interior interface face".into());
            }
            area += face_area;
            // Exact P2 face integrals: vertices zero, three edge nodes A/3.
            let active = if node_count == 4 {
                &face.nodes[..]
            } else {
                &face.nodes[3..]
            };
            for &node in active {
                column[node] += face_area / 3.0;
            }
        }
        if !relative_agreement(area, patch.area_m2) {
            return Err("interior stored patch area differs from geometry".into());
        }
        for w in &mut column {
            *w /= area;
        }
        weights.push(column);
        areas_m2.push(area);
    }
    let omega = std::f64::consts::TAU * frequency_hz;
    if !omega.is_finite()
        || !(omega * density_kg_per_m3).is_finite()
        || !(omega / sound_speed_m_per_s).is_finite()
    {
        return Err("interior angular frequency or medium scaling overflowed".into());
    }
    let assembler = build_acoustics_assembler(mesh, degree);
    let csr = assembler.assemble_helmholtz(
        Complex64::new(omega / sound_speed_m_per_s, 0.0),
        &Default::default(),
    );
    if csr.nnz() > 2_500_000 || csr.values.iter().any(|value| !value.is_finite()) {
        return Err("interior Helmholtz sparse nonzero/finite-value budget exceeded".into());
    }
    if csr.values.iter().any(|v| v.im != 0.0) {
        return Err("lossless interior requires an exactly real Helmholtz operator".into());
    }
    Ok(InteriorDiscretization {
        n,
        volume,
        volume_weights,
        weights,
        areas_m2,
        omega,
        csr,
        node_count,
    })
}

fn is_interface(kind: ProductInteriorPatchKind) -> bool {
    matches!(
        kind,
        ProductInteriorPatchKind::DriverRear { .. }
            | ProductInteriorPatchKind::PortMouth
            | ProductInteriorPatchKind::PortMouthIndexed { .. }
    )
}
fn relative_agreement(actual: f64, stored: f64) -> bool {
    actual.is_finite()
        && actual > 0.0
        && stored.is_finite()
        && stored > 0.0
        && (actual - stored).abs() <= 1e-8 * actual
}
fn difference(mesh: &sonium_fem::mesh::Mesh, b: usize, a: usize) -> [f64; 3] {
    let p = &mesh.nodes[b];
    let q = &mesh.nodes[a];
    [p.x - q.x, p.y - q.y, p.z - q.z]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(a, b)| a * b).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use sonium_fem::mesh::box_mesh_tetrahedra;
    use sonium_sim_speaker_modeling::{
        InteriorWall, ProductInteriorMeshDiagnostics, ProductInteriorPatch,
    };

    fn duct(nz: usize) -> (ProductInteriorMesh, Vec<InteriorFlowSource>) {
        duct_with_cross_section(nz, 2)
    }

    fn duct_with_cross_section(
        nz: usize,
        nxy: usize,
    ) -> (ProductInteriorMesh, Vec<InteriorFlowSource>) {
        let mut mesh = box_mesh_tetrahedra(0.0, 0.2, 0.0, 0.3, 0.0, 0.5, nxy, nxy, nz);
        let mut patches = BTreeMap::<ProductInteriorPatchKind, ProductInteriorPatch>::new();
        for i in 0..mesh.boundaries.len() {
            let face = &mesh.boundaries[i];
            let points: Vec<_> = face.nodes.iter().map(|&j| &mesh.nodes[j]).collect();
            let (kind, marker) = if points.iter().all(|p| p.z.abs() < 1e-12) {
                (ProductInteriorPatchKind::DriverRear { driver_index: 0 }, 1)
            } else if points.iter().all(|p| (p.z - 0.5).abs() < 1e-12) {
                (ProductInteriorPatchKind::DriverRear { driver_index: 1 }, 2)
            } else if points.iter().all(|p| p.x.abs() < 1e-12) {
                (ProductInteriorPatchKind::RigidWall(InteriorWall::Left), 3)
            } else if points.iter().all(|p| (p.x - 0.2).abs() < 1e-12) {
                (ProductInteriorPatchKind::RigidWall(InteriorWall::Right), 4)
            } else if points.iter().all(|p| p.y.abs() < 1e-12) {
                (ProductInteriorPatchKind::RigidWall(InteriorWall::Bottom), 5)
            } else {
                (ProductInteriorPatchKind::RigidWall(InteriorWall::Top), 6)
            };
            let normal = cross(
                difference(&mesh, face.nodes[1], face.nodes[0]),
                difference(&mesh, face.nodes[2], face.nodes[0]),
            );
            let area = dot(normal, normal).sqrt() / 2.0;
            let patch = patches.entry(kind).or_insert(ProductInteriorPatch {
                kind,
                marker,
                boundary_faces: Vec::new(),
                area_m2: 0.0,
                canonical_normal_m: None,
            });
            patch.boundary_faces.push(i);
            patch.area_m2 += area;
            mesh.boundaries[i].marker = marker;
        }
        let diagnostics = ProductInteriorMeshDiagnostics {
            node_count: mesh.nodes.len(),
            tetrahedron_count: mesh.elements.len(),
            boundary_face_count: mesh.boundaries.len(),
            fluid_volume_m3: 0.03,
            expected_box_volume_m3: 0.03,
            patch_area_m2: BTreeMap::new(),
        };
        let sources = (0..2)
            .map(|i| InteriorFlowSource {
                id: format!("end-{i}"),
                patch: ProductInteriorPatchKind::DriverRear { driver_index: i },
            })
            .collect();
        (
            ProductInteriorMesh {
                mesh,
                patches: patches.into_values().collect(),
                diagnostics,
                geometry_fingerprint: "analytic-rectangular-duct".into(),
            },
            sources,
        )
    }

    fn build(
        mesh: &ProductInteriorMesh,
        sources: &[InteriorFlowSource],
        f: f64,
    ) -> InteriorAcousticOperator {
        InteriorAcousticOperator::build(mesh, sources, f, 1.204, 343.0).unwrap()
    }

    #[test]
    fn quadratic_duct_fields_converge_to_independent_plane_wave_without_lumping() {
        for f in [70.0, 220.0] {
            let mut previous = f64::INFINITY;
            for nz in [4, 8, 16] {
                let (mut interior, sources) = duct(nz);
                interior.mesh = sonium_mesher::mesh::promote_to_p2(&interior.mesh);
                interior.diagnostics.node_count = interior.mesh.nodes.len();
                let operator = build(&interior, &sources, f);
                assert_eq!(operator.diagnostics().pressure_degree, 2);
                let pressure = operator
                    .pressure(&[Complex64::new(1.0, 0.0), Complex64::default()])
                    .unwrap();
                let k = std::f64::consts::TAU * f / 343.0;
                let coefficient = Complex64::new(0.0, -1.204 * 343.0 / (0.06 * (k * 0.5).sin()));
                let error = interior
                    .mesh
                    .nodes
                    .iter()
                    .zip(&pressure)
                    .map(|(p, value)| {
                        (value - coefficient * (k * (0.5 - p.z)).cos()).norm() / coefficient.norm()
                    })
                    .fold(0.0, f64::max);
                assert!(
                    error < previous / 3.0,
                    "f={f}, nz={nz}, error={error}, previous={previous}"
                );
                previous = error;
                assert!(operator.diagnostics().maximum_continuity_error < 1e-9);
            }
            assert!(
                previous < 0.0002,
                "quadratic full field error at {f} Hz: {previous}"
            );
        }
        let (mut interior, sources) = duct(4);
        interior.mesh = sonium_mesher::mesh::promote_to_p2(&interior.mesh);
        let mut curved = interior.clone();
        let midpoint = curved.mesh.elements[0].nodes[4];
        curved.mesh.nodes[midpoint].x += 0.001;
        assert!(
            InteriorAcousticOperator::build(&curved, &sources, 70., 1.204, 343.)
                .unwrap_err()
                .contains("affine edge midpoints")
        );
        interior.mesh.boundaries[0].nodes.swap(3, 4);
        assert!(
            InteriorAcousticOperator::build(&interior, &sources, 70., 1.204, 343.)
                .unwrap_err()
                .contains("trace")
        );
    }

    #[test]
    fn rectangular_duct_mutual_map_converges_to_independent_plane_wave_solution() {
        for f in [70.0, 220.0] {
            let k = std::f64::consts::TAU * f / 343.0;
            let coefficient = Complex64::new(0.0, -1.204 * 343.0 / (0.06 * (k * 0.5).sin()));
            let exact = [
                [coefficient * (k * 0.5).cos(), coefficient],
                [coefficient, coefficient * (k * 0.5).cos()],
            ];
            let mut previous = f64::INFINITY;
            for cells in [4, 8, 16, 32] {
                let (mesh, sources) = duct(cells);
                let operator = build(&mesh, &sources, f);
                let scale = exact
                    .iter()
                    .flatten()
                    .map(|z| z.norm())
                    .fold(0.0_f64, f64::max);
                let error = (0..2)
                    .flat_map(|i| (0..2).map(move |j| (i, j)))
                    .map(|(i, j)| (operator.impedance()[i][j] - exact[i][j]).norm() / scale)
                    .fold(0.0_f64, f64::max);
                assert!(
                    error < previous,
                    "f={f}, cells={cells}, error={error}, previous={previous}"
                );
                previous = error;
                assert!(operator.diagnostics().maximum_relative_residual < 1e-10);
                assert!(operator.diagnostics().maximum_continuity_error < 1e-10);
                assert!(operator.diagnostics().relative_reciprocity_defect < 1e-10);
                assert!(
                    operator
                        .impedance()
                        .iter()
                        .flatten()
                        .all(|z| z.re.abs() < 1e-10)
                );
            }
            assert!(
                previous < 0.003,
                "full mutual map relative error at {f} Hz: {previous}"
            );
        }
    }

    #[test]
    fn interior_fields_preserve_rms_phase_and_low_frequency_compliance() {
        let (low_mesh, low_sources) = duct(8);
        let low = build(&low_mesh, &low_sources, 0.5);
        let expected = Complex64::new(
            0.0,
            -1.204 * 343.0_f64.powi(2) / (std::f64::consts::TAU * 0.5 * 0.03),
        );
        for z in low.impedance().iter().flatten() {
            assert!((*z / expected - 1.0).norm() < 1e-4);
        }
        let (mesh, sources) = duct(55);
        let f = 220.0;
        let k = std::f64::consts::TAU * f / 343.0;
        let operator = build(&mesh, &sources, f);
        let flows = [Complex64::new(1e-5, 2e-5), Complex64::new(-1.5e-5, 0.5e-5)];
        let pressure = operator.pressure(&flows).unwrap();
        let factor = Complex64::new(0.0, -1.204 * 343.0 / (0.06 * (k * 0.5).sin()));
        let exact: Vec<_> = mesh
            .mesh
            .nodes
            .iter()
            .map(|p| factor * (flows[0] * (k * (0.5 - p.z)).cos() + flows[1] * (k * p.z).cos()))
            .collect();
        let scale = exact.iter().map(|p| p.norm()).fold(0.0_f64, f64::max);
        let error = pressure
            .iter()
            .zip(exact)
            .map(|(a, b)| (*a - b).norm() / scale)
            .fold(0.0_f64, f64::max);
        assert!(error < 0.004, "nodal pressure error {error}");
        assert!(
            operator
                .pressure(&[Complex64::default(); 2])
                .unwrap()
                .iter()
                .all(|p| p.norm() == 0.0)
        );
        assert!(operator.pressure(&flows[..1]).is_err());
        assert!(
            operator
                .pressure(&[Complex64::new(f64::NAN, 0.0); 2])
                .is_err()
        );
        let swapped = [sources[1].clone(), sources[0].clone()];
        let reordered = build(&mesh, &swapped, f)
            .pressure(&[flows[1], flows[0]])
            .unwrap();
        assert!(
            pressure
                .iter()
                .zip(reordered)
                .all(|(a, b)| (*a - b).norm() < 1e-12)
        );
    }

    #[test]
    fn interior_rejects_unbound_interfaces_corrupt_geometry_and_resource_overruns() {
        let (mesh, sources) = duct(4);
        let attempt = |m: &ProductInteriorMesh, s: &[InteriorFlowSource]| {
            InteriorAcousticOperator::build(m, s, 70.0, 1.204, 343.0)
        };
        assert!(attempt(&mesh, &sources[..1]).is_err());
        let mut bad = sources.clone();
        bad[1].id = bad[0].id.clone();
        assert!(attempt(&mesh, &bad).is_err());
        let mut bad = mesh.clone();
        let source_patch = bad
            .patches
            .iter_mut()
            .find(|p| p.kind == sources[0].patch)
            .unwrap();
        source_patch.area_m2 *= 1.01;
        assert!(attempt(&bad, &sources).is_err());
        let mut bad = mesh.clone();
        bad.diagnostics.fluid_volume_m3 *= 1.01;
        assert!(attempt(&bad, &sources).is_err());
        let mut bad = mesh.clone();
        bad.mesh.boundaries.pop();
        assert!(attempt(&bad, &sources).is_err());
        let mut bad = mesh.clone();
        bad.mesh.elements[0].nodes[0] = usize::MAX;
        assert!(attempt(&bad, &sources).is_err());
        let mut bad = mesh.clone();
        bad.mesh.nodes[0].x = f64::NAN;
        assert!(attempt(&bad, &sources).is_err());
        // Two fluid volumes meeting only at a point are not one cavity.
        // Vertex adjacency would incorrectly admit this as connected.
        let mut bad = mesh.clone();
        bad.mesh = sonium_fem::mesh::Mesh::new(3);
        for [x, y, z] in [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ] {
            bad.mesh.add_node(sonium_fem::mesh::Point::new_3d(x, y, z));
        }
        bad.mesh
            .add_element(ElementType::Tetrahedron, vec![0, 1, 2, 3]);
        bad.mesh
            .add_element(ElementType::Tetrahedron, vec![0, 4, 5, 6]);
        bad.mesh.detect_boundaries();
        assert!(
            attempt(&bad, &sources)
                .unwrap_err()
                .contains("one connected")
        );
        let (mut big, s) = duct(4);
        big.mesh
            .nodes
            .resize(MAX_INTERIOR_PRESSURE_NODES + 1, big.mesh.nodes[0]);
        assert!(attempt(&big, &s).is_err());
        assert!(InteriorAcousticOperator::build(&mesh, &sources, 0.0, 1.204, 343.0).is_err());
    }
}
