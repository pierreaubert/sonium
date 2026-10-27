//! Opt-in composite-driver studies on speaker product radiation geometry.
//!
//! This bounded MVP excites one woofer/tweeter patch at a time, with the
//! remaining cabinet, waveguide, and driver surfaces rigid. The actual
//! triangle velocity distribution drives the existing exterior TBEM and
//! its full pressure load feeds back into the shell solve. It does not
//! replace the system-level lumped/thermal/crossover simulation path.

// Rust guideline compliant 2026-02-21

use crate::mesh_gen::{MeshRegion, SpeakerMesh};
use num_complex::Complex64;
use sonium_bem::core::{
    postprocess::pressure::compute_scattered_field,
    types::{
        BasisOrder, BoundaryCondition, Element, ElementProperty, ElementType, Mesh as BemMesh,
    },
};
use sonium_sim_speaker_modeling::{
    composite_diaphragm::{
        CompositeDiaphragmConfig, CompositeDiaphragmError, CompositeDiaphragmModel,
        CompositeDiaphragmResponse,
    },
    fem_bem_coupling::DtnBuilder,
};
use std::collections::{BTreeMap, BTreeSet};

/// Local structural patch extracted without losing acoustic triangle ordering.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CompositeDriverPatch {
    pub nodes: Vec<[f64; 3]>,
    pub triangles: Vec<[usize; 3]>,
    pub product_node_indices: Vec<usize>,
    /// Coincident acoustic seam nodes sharing each structural node.
    pub product_node_groups: Vec<Vec<usize>>,
    pub product_triangle_indices: Vec<usize>,
    /// Six fixed DOFs per rim node, suitable for a clamped-diaphragm reference.
    pub clamped_rim_dofs: Vec<usize>,
}

impl CompositeDriverPatch {
    /// Extract a woofer, tweeter, or additional driver from a product mesh.
    ///
    /// Exactly coincident nodes are welded for structural continuity across
    /// acoustic normal seams (for example the cone/dustcap junction).
    ///
    /// # Errors
    /// Rejects invalid connectivity, empty/non-driver regions, and nonmanifold patches.
    pub fn extract(
        mesh: &SpeakerMesh,
        region: MeshRegion,
    ) -> Result<Self, CompositeDiaphragmError> {
        let error = |s: &str| CompositeDiaphragmError(s.into());
        if !matches!(
            region,
            MeshRegion::WooferAperture
                | MeshRegion::TweeterAperture
                | MeshRegion::DriverAperture(_)
        ) || mesh.region.len() != mesh.triangles.len()
            || mesh
                .triangles
                .iter()
                .flatten()
                .any(|&i| i >= mesh.nodes.len())
        {
            return Err(error("invalid driver region or product mesh"));
        }
        let product_triangle_indices: Vec<_> = mesh
            .region
            .iter()
            .enumerate()
            .filter_map(|(i, &r)| (r == region).then_some(i))
            .collect();
        let node_set: BTreeSet<_> = product_triangle_indices
            .iter()
            .flat_map(|&i| mesh.triangles[i])
            .collect();
        if node_set.is_empty() {
            return Err(error("driver patch is empty"));
        }
        let mut coordinates = BTreeMap::new();
        let mut nodes = Vec::new();
        let mut product_node_indices = Vec::new();
        let mut product_node_groups: Vec<Vec<usize>> = Vec::new();
        let mut inverse = BTreeMap::new();
        for j in node_set {
            let p = mesh.nodes[j];
            if p.iter().any(|v| !v.is_finite()) {
                return Err(error("nonfinite driver node"));
            }
            let key = p.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
            let i = *coordinates.entry(key).or_insert_with(|| {
                let i = nodes.len();
                nodes.push(p);
                product_node_indices.push(j);
                product_node_groups.push(Vec::new());
                i
            });
            product_node_groups[i].push(j);
            inverse.insert(j, i);
        }
        let triangles: Vec<_> = product_triangle_indices
            .iter()
            .map(|&i| mesh.triangles[i].map(|j| inverse[&j]))
            .collect();
        let mut edges = BTreeMap::new();
        for t in &triangles {
            if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
                return Err(error("degenerate welded driver triangle"));
            }
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                *edges.entry((a.min(b), a.max(b))).or_insert(0usize) += 1;
            }
        }
        if edges.values().any(|&count| count > 2) {
            return Err(error("nonmanifold driver patch"));
        }
        let rim: BTreeSet<_> = edges
            .iter()
            .filter(|(_, count)| **count == 1)
            .flat_map(|(&(a, b), _)| [a, b])
            .collect();
        let clamped_rim_dofs = rim
            .into_iter()
            .flat_map(|n| (0..6).map(move |d| 6 * n + d))
            .collect();
        Ok(Self {
            nodes,
            triangles,
            product_node_indices,
            product_node_groups,
            product_triangle_indices,
            clamped_rim_dofs,
        })
    }
}

/// Dense coupled composite-driver study using the product exterior BEM.
#[derive(Debug, Clone)]
pub struct CompositeSpeakerStudy {
    structural: CompositeDiaphragmModel,
    exterior: DtnBuilder,
    aperture_elements: Vec<usize>,
}

/// Coupled structural response and complex radiated pressure at requested points.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CompositeSpeakerResponse {
    pub driver: CompositeDiaphragmResponse,
    /// RMS complex pressures in the modeling exp(+iωt) convention.
    pub pressure_rms_pa: Vec<Complex64>,
    /// Relative residual of the independent final exterior TBEM solve.
    pub exterior_relative_residual: f64,
    /// Relative agreement between condensed and final exterior pressure traces.
    pub exterior_trace_relative_error: f64,
}

impl CompositeSpeakerStudy {
    /// Assemble one composite driver on an outward-oriented closed speaker surface.
    ///
    /// Config node/DOF arrays use [`CompositeDriverPatch::extract`] ordering.
    /// All other surfaces are rigid. The MVP is limited to 800 BEM triangles
    /// and 600 free shell DOFs; larger studies require the compressed path.
    /// Flat-facet normals are shared by FEM and BEM to preserve acoustic work.
    ///
    /// # Errors
    /// Rejects invalid geometry, medium, dense budgets, or structural inputs.
    pub fn new(
        mesh: &SpeakerMesh,
        region: MeshRegion,
        config: CompositeDiaphragmConfig,
        sound_speed_m_per_s: f64,
        density_kg_m3: f64,
    ) -> Result<Self, CompositeDiaphragmError> {
        let error = |s: &str| CompositeDiaphragmError(s.into());
        if mesh.triangles.len() > 800
            || !sound_speed_m_per_s.is_finite()
            || sound_speed_m_per_s <= 0.0
            || !density_kg_m3.is_finite()
            || density_kg_m3 <= 0.0
        {
            return Err(error("invalid medium or dense exterior budget exceeded"));
        }
        let patch = CompositeDriverPatch::extract(mesh, region)?;
        let structural = CompositeDiaphragmModel::build(&patch.nodes, &patch.triangles, config)?;
        let mut elements = Vec::new();
        for (index, t) in mesh.triangles.iter().enumerate() {
            let [p, a, b] = t.map(|i| mesh.nodes[i]);
            let u = [a[0] - p[0], a[1] - p[1], a[2] - p[2]];
            let v = [b[0] - p[0], b[1] - p[1], b[2] - p[2]];
            let cross = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            let length = cross.iter().map(|v| v * v).sum::<f64>().sqrt();
            if !length.is_finite() || length <= 0.0 {
                return Err(error("invalid exterior triangle"));
            }
            let normal = cross.map(|v| v / length);
            elements.push(Element {
                connectivity: t.to_vec(),
                element_type: ElementType::Tri3,
                property: ElementProperty::Surface,
                normal,
                node_normals: vec![normal; 3],
                center: [
                    (p[0] + a[0] + b[0]) / 3.0,
                    (p[1] + a[1] + b[1]) / 3.0,
                    (p[2] + a[2] + b[2]) / 3.0,
                ],
                area: length / 2.0,
                boundary_condition: BoundaryCondition::Velocity(vec![Complex64::default()]),
                group: 0,
                dof_addresses: vec![index],
            });
        }
        let nn = mesh.nodes.len();
        let ne = elements.len();
        let bem = BemMesh {
            nodes: mesh.nodes.clone(),
            elements,
            external_node_numbers: (0..nn as i32).collect(),
            external_element_numbers: (0..ne as i32).collect(),
            num_boundary_nodes: nn,
            num_evaluation_nodes: 0,
            num_boundary_elements: ne,
            num_evaluation_elements: 0,
            symmetry_planes: [0; 3],
            symmetry_coordinates: [0.0; 3],
            num_reflections: 0,
            node_to_elements: Vec::new(),
        };
        let aperture_elements = patch.product_triangle_indices;
        let exterior = DtnBuilder::new(
            bem,
            aperture_elements.clone(),
            sound_speed_m_per_s,
            density_kg_m3,
        )
        .map_err(|e| error(&e.to_string()))?;
        Ok(Self {
            structural,
            exterior,
            aperture_elements,
        })
    }

    /// Solve one frequency with full distributed exterior pressure feedback.
    ///
    /// # Errors
    /// Rejects invalid input, failed FEM/BEM solves, or physical acceptance gates.
    pub fn solve_frequency(
        &self,
        frequency_hz: f64,
        voltage_rms: Complex64,
        evaluation_points: &[[f64; 3]],
    ) -> Result<CompositeSpeakerResponse, CompositeDiaphragmError> {
        let error = |s: &str| CompositeDiaphragmError(s.into());
        if !frequency_hz.is_finite()
            || frequency_hz <= 0.0
            || !voltage_rms.is_finite()
            || evaluation_points.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(error("invalid frequency, voltage or evaluation point"));
        }
        let factors = self
            .exterior
            .factor(frequency_hz)
            .map_err(|e| error(&e.to_string()))?;
        let load = factors.build_dtn().map_err(|e| error(&e.to_string()))?;
        let driver = self
            .structural
            .solve_frequency(frequency_hz, voltage_rms, Some(&load))?;
        // Same RMS amplitudes; only change the time convention at the BEM boundary.
        let velocity: Vec<_> = driver
            .element_normal_velocity_rms
            .iter()
            .map(|v| v.conj())
            .collect();
        let (pressure, surface_velocity) = factors
            .solve_prescribed_velocity(&velocity)
            .map_err(|e| error(&e.to_string()))?;
        let pressure_rms_pa: Vec<Complex64> = compute_scattered_field(
            evaluation_points,
            factors.elements(),
            factors.nodes(),
            &pressure,
            Some(&surface_velocity),
            factors.physics(),
            BasisOrder::Constant,
        )
        .into_iter()
        .map(|p| p.conj())
        .collect();
        if pressure_rms_pa.iter().any(|p| !p.is_finite()) {
            return Err(error("nonfinite radiated field"));
        }
        // Compare the independently solved exterior aperture pressure with
        // the condensed operator used in the coupled structural equations.
        let condensed = load.apply(&velocity);
        let solved: Vec<_> = self
            .aperture_elements
            .iter()
            .map(|&i| pressure[i])
            .collect();
        let norm = condensed.iter().map(|p| p.norm_sqr()).sum::<f64>().sqrt();
        let exterior_trace_relative_error = condensed
            .iter()
            .zip(&solved)
            .map(|(a, b)| (*a - *b).norm_sqr())
            .sum::<f64>()
            .sqrt()
            / norm.max(1e-30);
        use sonium_bem::core::assembly::tbem::{
            build_tbem_rhs_stabilized, build_tbem_system_stabilized,
        };
        let mut elements = factors.elements().to_vec();
        for (i, element) in elements.iter_mut().enumerate() {
            element.boundary_condition = BoundaryCondition::Velocity(vec![surface_velocity[i]]);
        }
        let system =
            build_tbem_system_stabilized(&elements, factors.nodes(), factors.physics(), 1.0, 0.2);
        let rhs =
            build_tbem_rhs_stabilized(&elements, factors.nodes(), factors.physics(), 1.0, 0.2);
        let ax = system.matrix.matvec(&pressure);
        let exterior_relative_residual = ax
            .iter()
            .zip(&rhs)
            .map(|(a, b)| (*a - *b).norm_sqr())
            .sum::<f64>()
            .sqrt()
            / rhs
                .iter()
                .map(|v| v.norm_sqr())
                .sum::<f64>()
                .sqrt()
                .max(1e-30);
        if !exterior_trace_relative_error.is_finite()
            || exterior_trace_relative_error > 1e-8
            || !exterior_relative_residual.is_finite()
            || exterior_relative_residual > 1e-8
        {
            return Err(error("exterior trace agreement gate failed"));
        }
        Ok(CompositeSpeakerResponse {
            driver,
            pressure_rms_pa,
            exterior_relative_residual,
            exterior_trace_relative_error,
        })
    }
}
