//! Consistent P1/P2 radial trace integrals on a common edge refinement.

// Rust guideline compliant 2026-10-09

use super::{Error, finite};
use num_complex::Complex64;
use sonium_fem::{
    basis::PolynomialDegree,
    mesh::{ElementType, Mesh},
    spaces::{FunctionSpace, H1Space},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    f64::consts::PI,
};

/// One connected planar radial face in original scalar interpolation order.
#[derive(Debug, Clone)]
pub struct Trace {
    pub(crate) nodes: Vec<usize>,
    pub(crate) radii_m: Vec<f64>,
    pub(crate) axial_position_m: f64,
    pub(crate) mesh_node_count: usize,
    degree: usize,
}
impl Trace {
    /// Original scalar interpolation DOF IDs in increasing radial order.
    pub fn nodes(&self) -> &[usize] {
        &self.nodes
    }
    /// Radial coordinates corresponding to `nodes()`.
    pub fn radii_m(&self) -> &[f64] {
        &self.radii_m
    }
    /// Original horizontal face position.
    pub fn axial_position_m(&self) -> f64 {
        self.axial_position_m
    }
    /// Number of scalar interpolation DOFs; equals mesh nodes for P1.
    pub fn mesh_node_count(&self) -> usize {
        self.mesh_node_count
    }
    /// Polynomial degree of the original face interpolation.
    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Read a horizontal connected face without guessing gaps or curved geometry.
    ///
    /// # Errors
    /// Rejects missing/duplicate/nonlinear edges, nonfinite geometry, gaps,
    /// repeated radii, negative radius or nonplanar selected boundaries.
    pub fn from_mesh(mesh: &Mesh, marker: i32) -> Result<Self, Error> {
        let mut edges = Vec::new();
        let mut unique = BTreeSet::new();
        for edge in mesh.boundaries.iter().filter(|b| b.marker == marker) {
            if edge.nodes.len() != 2 || edge.nodes.iter().any(|&i| i >= mesh.nodes.len()) {
                return Err(Error::Trace("P1 boundary edges required"));
            }
            let mut pair = [edge.nodes[0], edge.nodes[1]];
            if mesh.nodes[pair[0]].x > mesh.nodes[pair[1]].x {
                pair.swap(0, 1);
            }
            let a = mesh.nodes[pair[0]];
            let b = mesh.nodes[pair[1]];
            if ![a.x, a.y, a.z, b.x, b.y, b.z].iter().all(|x| x.is_finite())
                || a.x < 0.
                || a.x >= b.x
                || !unique.insert(pair)
            {
                return Err(Error::Trace("Invalid or duplicated radial edge"));
            }
            edges.push(pair);
        }
        edges.sort_by(|a, b| mesh.nodes[a[0]].x.total_cmp(&mesh.nodes[b[0]].x));
        if edges.is_empty() || edges.windows(2).any(|w| w[0][1] != w[1][0]) {
            return Err(Error::Trace("One connected radial face required"));
        }
        let mut nodes = vec![edges[0][0]];
        nodes.extend(edges.iter().map(|e| e[1]));
        let radii_m = nodes.iter().map(|&i| mesh.nodes[i].x).collect::<Vec<_>>();
        let axial_position_m = mesh.nodes[nodes[0]].y;
        // Permit only coordinate roundoff, not physical axial offsets or curvature.
        let tolerance = 128.
            * f64::EPSILON
            * radii_m
                .last()
                .copied()
                .unwrap_or(0.)
                .max(axial_position_m.abs())
                .max(1e-6);
        if nodes.iter().any(|&i| {
            (mesh.nodes[i].y - axial_position_m).abs() > tolerance || mesh.nodes[i].z != 0.
        }) {
            return Err(Error::Trace("Horizontal axisymmetric face required"));
        }
        Ok(Self {
            nodes,
            radii_m,
            axial_position_m,
            mesh_node_count: mesh.num_nodes(),
            degree: 1,
        })
    }
    /// Read a straight-sided quadratic face with original H1 edge DOF ownership.
    ///
    /// Geometry remains the original three-node triangles; edge interpolation
    /// IDs come from the public H1 space, never coordinate-nearest resampling.
    ///
    /// # Errors
    /// Rejects invalid P1 geometry, unsupported curved/explicit quadratic cells,
    /// inconsistent edge ownership, or displaced/nonfinite edge coordinates.
    pub fn quadratic(mesh: &Mesh, marker: i32) -> Result<Self, Error> {
        let base = Self::from_mesh(mesh, marker)?;
        if mesh
            .elements
            .iter()
            .any(|e| e.element_type != ElementType::Triangle || e.nodes.len() != 3)
        {
            return Err(Error::Trace(
                "Straight three-node triangle geometry required",
            ));
        }
        let space = H1Space::new(PolynomialDegree::P2);
        space
            .validate(mesh)
            .map_err(|_| Error::Trace("Invalid quadratic scalar space"))?;
        let coordinates = space
            .dof_coordinates(mesh)
            .ok_or(Error::Trace("Missing quadratic coordinates"))?;
        let maps = space.local_to_global_all(mesh);
        let mut edge_dofs = BTreeMap::new();
        for (element, dofs) in mesh.elements.iter().zip(&maps) {
            for (edge, &(a, b)) in element.element_type.local_edges().iter().enumerate() {
                let mut pair = [element.nodes[a], element.nodes[b]];
                pair.sort_unstable();
                let dof = *dofs
                    .get(3 + edge)
                    .ok_or(Error::Trace("Missing quadratic edge DOF"))?;
                if let Some(old) = edge_dofs.insert(pair, dof)
                    && old != dof
                {
                    return Err(Error::Trace("Inconsistent quadratic edge ownership"));
                }
            }
        }
        let mut nodes = vec![base.nodes[0]];
        let mut radii_m = vec![base.radii_m[0]];
        let tolerance = 128. * f64::EPSILON * base.radii_m.last().copied().unwrap_or(0.).max(1e-6);
        for edge in base.nodes.windows(2) {
            let mut pair = [edge[0], edge[1]];
            pair.sort_unstable();
            let dof = *edge_dofs
                .get(&pair)
                .ok_or(Error::Trace("Boundary edge has no quadratic owner"))?;
            let p = coordinates
                .get(dof)
                .ok_or(Error::Trace("Quadratic edge DOF out of range"))?;
            let midpoint = 0.5 * (mesh.nodes[edge[0]].x + mesh.nodes[edge[1]].x);
            if !p.iter().all(|x| x.is_finite())
                || (p[0] - midpoint).abs() > tolerance
                || (p[1] - base.axial_position_m).abs() > tolerance
                || p[2] != 0.
            {
                return Err(Error::Trace("Quadratic edge geometry is not straight"));
            }
            nodes.extend([dof, edge[1]]);
            radii_m.extend([p[0], mesh.nodes[edge[1]].x]);
        }
        if nodes.iter().copied().collect::<BTreeSet<_>>().len() != nodes.len() {
            return Err(Error::Trace("Repeated quadratic interpolation DOF"));
        }
        Ok(Self {
            nodes,
            radii_m,
            axial_position_m: base.axial_position_m,
            mesh_node_count: coordinates.len(),
            degree: 2,
        })
    }
}

/// Sparse `B_ij = integral Nt_i Ns_j 2 pi r dr`, using original interpolation IDs.
#[derive(Debug, Clone)]
pub struct Mortar {
    pub(crate) source: Trace,
    pub(crate) target: Trace,
    pub(crate) entries: Vec<(usize, usize, f64)>,
    pub(crate) mapped_area_m2: f64,
}
impl Mortar {
    /// Source structural face.
    pub fn source(&self) -> &Trace {
        &self.source
    }
    /// Target acoustic face.
    pub fn target(&self) -> &Trace {
        &self.target
    }
    /// Sparse (target node, source node, integral) entries.
    pub fn entries(&self) -> &[(usize, usize, f64)] {
        &self.entries
    }
    /// Integrated axisymmetric interface area.
    pub fn mapped_area_m2(&self) -> f64 {
        self.mapped_area_m2
    }
    /// Integrate overlapping P1/P2 edges exactly on their common geometric refinement.
    ///
    /// Face axial translation is explicit: only radial extents are matched.
    /// P1/P1 retains its original two-point rule. Any P2 trace uses three
    /// points, exactly integrating the degree-five `r Nt Ns` product. Endpoint
    /// disagreement is limited to coordinate roundoff; no profile is resampled.
    ///
    /// # Errors
    /// Rejects mismatched radial extents, invalid areas or trace geometry.
    pub fn new(source: Trace, target: Trace) -> Result<Self, Error> {
        let end = *source
            .radii_m
            .last()
            .ok_or(Error::Trace("Empty source trace"))?;
        let target_end = *target
            .radii_m
            .last()
            .ok_or(Error::Trace("Empty target trace"))?;
        let tolerance = 128. * f64::EPSILON * end.max(target_end).max(1e-6);
        if (source.radii_m[0] - target.radii_m[0]).abs() > tolerance
            || (end - target_end).abs() > tolerance
        {
            return Err(Error::Trace("Radial interface extents differ"));
        }
        let mut entries = BTreeMap::<(usize, usize), f64>::new();
        let (mut s, mut t) = (0, 0);
        while s + source.degree < source.nodes.len() && t + target.degree < target.nodes.len() {
            let sa = source.radii_m[s];
            let sb = source.radii_m[s + source.degree];
            let ta = target.radii_m[t];
            let tb = target.radii_m[t + target.degree];
            let lo = sa.max(ta);
            let hi = sb.min(tb);
            if hi > lo {
                let linear = source.degree == 1 && target.degree == 1;
                // Preserve P1 arithmetic/order; P2 needs degree-five integration.
                let gauss = if linear {
                    vec![(-1_f64 / 3_f64.sqrt(), 1.), (1_f64 / 3_f64.sqrt(), 1.)]
                } else {
                    vec![
                        (-(3_f64 / 5.).sqrt(), 5. / 9.),
                        (0., 8. / 9.),
                        ((3_f64 / 5.).sqrt(), 5. / 9.),
                    ]
                };
                for (xi, weight) in gauss {
                    let r = lo + (hi - lo) * (xi + 1.) / 2.;
                    let w = PI * (hi - lo) * r * weight;
                    let shape = |degree, a, b| {
                        if degree == 1 {
                            vec![(b - r) / (b - a), (r - a) / (b - a)]
                        } else {
                            let x = (r - a) / (b - a);
                            vec![
                                (1. - x) * (1. - 2. * x),
                                4. * x * (1. - x),
                                x * (2. * x - 1.),
                            ]
                        }
                    };
                    let ns = shape(source.degree, sa, sb);
                    let nt = shape(target.degree, ta, tb);
                    for (a, nt_a) in nt.iter().enumerate() {
                        for (b, ns_b) in ns.iter().enumerate() {
                            *entries
                                .entry((target.nodes[t + a], source.nodes[s + b]))
                                .or_default() += w * nt_a * ns_b;
                        }
                    }
                }
            }
            if sb <= tb {
                s += source.degree;
            } else {
                t += target.degree;
            }
        }
        let entries = entries
            .into_iter()
            .map(|((i, j), v)| (i, j, v))
            .collect::<Vec<_>>();
        let mapped_area_m2 = entries.iter().map(|e| e.2).sum::<f64>();
        if !mapped_area_m2.is_finite()
            || mapped_area_m2 <= 0.
            || entries
                .iter()
                .any(|e| !e.2.is_finite() || (source.degree == 1 && target.degree == 1 && e.2 < 0.))
        {
            return Err(Error::Trace("Invalid interface measure"));
        }
        Ok(Self {
            source,
            target,
            entries,
            mapped_area_m2,
        })
    }
    /// Replace only this face's motion by its consistent area-weighted mean.
    pub fn face_average(&self) -> Self {
        let mut rows = BTreeMap::<usize, f64>::new();
        let mut columns = BTreeMap::<usize, f64>::new();
        for &(i, j, w) in &self.entries {
            *rows.entry(i).or_default() += w;
            *columns.entry(j).or_default() += w;
        }
        let mut averaged = self.clone();
        averaged.entries = rows
            .into_iter()
            .flat_map(|(i, a)| {
                columns
                    .iter()
                    .map(move |(&j, &b)| (i, j, a * b / self.mapped_area_m2))
            })
            .collect();
        averaged
    }
    /// Apply the integrated velocity load without constructing target nodal velocities.
    ///
    /// # Errors
    /// Rejects wrong original source node count or nonfinite values.
    pub fn velocity_load(&self, velocity: &[Complex64]) -> Result<Vec<Complex64>, Error> {
        if velocity.len() != self.source.mesh_node_count || velocity.iter().any(|x| !finite(*x)) {
            return Err(Error::Drive);
        }
        let mut load = vec![Complex64::default(); self.target.mesh_node_count];
        for &(i, j, w) in &self.entries {
            load[i] += w * velocity[j];
        }
        Ok(load)
    }
    /// Pull target pressure back with the exact transpose of the velocity map.
    ///
    /// # Errors
    /// Rejects wrong original target node count or nonfinite values.
    pub fn opposing_force(&self, pressure: &[Complex64]) -> Result<Vec<Complex64>, Error> {
        if pressure.len() != self.target.mesh_node_count || pressure.iter().any(|x| !finite(*x)) {
            return Err(Error::Drive);
        }
        let mut force = vec![Complex64::default(); self.source.mesh_node_count];
        for &(i, j, w) in &self.entries {
            force[j] += w * pressure[i];
        }
        Ok(force)
    }
}
