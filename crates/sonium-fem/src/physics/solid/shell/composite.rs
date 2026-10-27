//! Linear laminated triangular shells with extension–bending coupling.
//!
//! CST membrane strains and DKT curvatures share the full laminate ABD
//! energy. Ply angles are measured from a reference direction projected
//! onto each element, rather than from its arbitrarily numbered first edge.
//! Thin-shell kinematics omit transverse shear and interlaminar stresses.

// Rust guideline compliant 2026-02-21

use super::element::transform_block_diagonal;
use super::{ShellElement, ShellSection, dkt::dkt_b_matrix_at};
use crate::{
    mesh::Point,
    physics::solid::composites::{Laminate, LaminateStiffness},
};

/// Invalid composite section, triangle, or material reference direction.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error("invalid composite shell: {0}")]
pub struct CompositeShellError(pub String);

/// Laminate stiffness and through-thickness density moments in SI units.
#[derive(Debug, Clone)]
pub struct CompositeShellSection {
    laminate: Laminate,
    density_moments: [f64; 3],
}

impl CompositeShellSection {
    /// Build a validated laminate with one density per ply.
    ///
    /// Plies are ordered from negative to positive thickness coordinate.
    ///
    /// # Errors
    /// Returns an error for empty, mismatched, nonfinite, or unstable material data.
    pub fn new(laminate: Laminate, densities_kg_m3: &[f64]) -> Result<Self, CompositeShellError> {
        let invalid = |message: &str| CompositeShellError(message.into());
        if laminate.plies.is_empty() || laminate.plies.len() != densities_kg_m3.len() {
            return Err(invalid("one positive density is required per ply"));
        }
        for (ply, &density) in laminate.plies.iter().zip(densities_kg_m3) {
            if [ply.e1, ply.e2, ply.g12, ply.thickness, density]
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.0)
                || !ply.nu12.is_finite()
                || !ply.angle_rad.is_finite()
                || 1.0 - ply.nu12.powi(2) * ply.e2 / ply.e1 <= 0.0
            {
                return Err(invalid(
                    "ply requires positive moduli, thickness, density and stable Poisson coupling",
                ));
            }
        }
        let mut moments = [0.0; 3];
        let mut z = -0.5 * laminate.total_thickness();
        for (ply, &density) in laminate.plies.iter().zip(densities_kg_m3) {
            let next = z + ply.thickness;
            for (power, moment) in moments.iter_mut().enumerate() {
                let n = (power + 1) as i32;
                *moment += density * (next.powi(n) - z.powi(n)) / f64::from(n);
            }
            z = next;
        }
        let abd = laminate.stiffness_abd();
        if !moments.iter().all(|v| v.is_finite())
            || moments[0] <= 0.0
            || moments[2] <= 0.0
            || abd
                .a
                .iter()
                .chain(&abd.b)
                .chain(&abd.d)
                .flatten()
                .any(|v| !v.is_finite())
        {
            return Err(invalid("section overflow or underflow"));
        }
        Ok(Self {
            laminate,
            density_moments: moments,
        })
    }

    /// Return density integrals of 1, z, and z² across the section.
    pub fn density_moments(&self) -> [f64; 3] {
        self.density_moments
    }

    /// Return the laminate's total thickness in meters.
    pub fn thickness_m(&self) -> f64 {
        self.laminate.total_thickness()
    }

    /// Return ABD in axes rotated relative to the laminate reference.
    ///
    /// `reference_angle_rad` is the reference direction's angle in element axes.
    pub fn stiffness_abd_at(&self, reference_angle_rad: f64) -> LaminateStiffness {
        let mut laminate = self.laminate.clone();
        for ply in &mut laminate.plies {
            ply.angle_rad += reference_angle_rad;
        }
        laminate.stiffness_abd()
    }
}

/// Three-node composite shell with six global DOFs per node.
#[derive(Debug, Clone)]
pub struct CompositeShellElement {
    geometry: ShellElement,
    section: CompositeShellSection,
    abd: LaminateStiffness,
}

impl CompositeShellElement {
    /// Build a shell with a projected global material reference direction.
    ///
    /// # Errors
    /// Rejects nonfinite/degenerate geometry and directions parallel to the normal.
    pub fn from_points(
        nodes: [usize; 3],
        points: &[Point; 3],
        section: CompositeShellSection,
        reference_direction: [f64; 3],
    ) -> Result<Self, CompositeShellError> {
        let invalid = |message: &str| CompositeShellError(message.into());
        if points
            .iter()
            .any(|p| ![p.x, p.y, p.z].iter().all(|v| v.is_finite()))
            || reference_direction.iter().any(|v| !v.is_finite())
            || nodes[0] == nodes[1]
            || nodes[1] == nodes[2]
            || nodes[2] == nodes[0]
        {
            return Err(invalid("invalid triangle or reference direction"));
        }
        let edge = |j: usize| {
            [
                points[j].x - points[0].x,
                points[j].y - points[0].y,
                points[j].z - points[0].z,
            ]
        };
        let a = edge(1);
        let b = edge(2);
        let cross = [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ];
        let norm2 = |v: [f64; 3]| v.iter().map(|x| x * x).sum::<f64>();
        if norm2(a) == 0.0
            || norm2(b) == 0.0
            || !norm2(cross).is_finite()
            || norm2(cross) <= 1e-24 * norm2(a) * norm2(b)
        {
            return Err(invalid("degenerate triangle"));
        }
        // Geometry and CST/DKT operators are shared with the isotropic shell.
        let geometry = ShellElement::from_points(
            nodes,
            &points[0],
            &points[1],
            &points[2],
            ShellSection::new(1.0, 0.0, section.thickness_m(), 1.0),
        );
        let r = geometry.rotation;
        let x: f64 = (0..3).map(|i| r[3 * i] * reference_direction[i]).sum();
        let y: f64 = (0..3).map(|i| r[3 * i + 1] * reference_direction[i]).sum();
        if !x.is_finite() || !y.is_finite() || x * x + y * y <= 1e-24 * norm2(reference_direction) {
            return Err(invalid("material direction has no tangential projection"));
        }
        let abd = section.stiffness_abd_at(y.atan2(x));
        Ok(Self {
            geometry,
            section,
            abd,
        })
    }

    /// Return the shell geometry and global DOF numbering.
    pub fn geometry(&self) -> &ShellElement {
        &self.geometry
    }

    /// Return the section matrices in local element axes.
    pub fn stiffness_abd(&self) -> LaminateStiffness {
        self.abd
    }

    /// Assemble the full local CST/DKT energy, including both B coupling blocks.
    pub fn stiffness_local(&self) -> Vec<f64> {
        let bm = self.geometry.cst_b_matrix();
        let mut k = vec![0.0; 18 * 18];
        let mem = [0, 1, 6, 7, 12, 13];
        let bend = [2, 3, 4, 8, 9, 10, 14, 15, 16];
        for (xi, eta) in [
            (1.0 / 6.0, 1.0 / 6.0),
            (2.0 / 3.0, 1.0 / 6.0),
            (1.0 / 6.0, 2.0 / 3.0),
        ] {
            let bb = dkt_b_matrix_at(&self.geometry.local_coords, self.geometry.area, xi, eta);
            let mut strain = [[0.0; 18]; 6];
            for i in 0..3 {
                for (j, &dof) in mem.iter().enumerate() {
                    strain[i][dof] = bm[i * 6 + j];
                }
                for (j, &dof) in bend.iter().enumerate() {
                    strain[i + 3][dof] = bb[i * 9 + j];
                }
            }
            for i in 0..18 {
                for j in 0..18 {
                    for p in 0..6 {
                        for q in 0..6 {
                            let c = match (p < 3, q < 3) {
                                (true, true) => self.abd.a[p][q],
                                (false, false) => self.abd.d[p - 3][q - 3],
                                (true, false) => self.abd.b[p][q - 3],
                                (false, true) => self.abd.b[q][p - 3],
                            };
                            k[i * 18 + j] +=
                                self.geometry.area / 3.0 * strain[p][i] * c * strain[q][j];
                        }
                    }
                }
            }
        }
        // Same small drilling regularization as the existing isotropic shell.
        // Use the laminate reference axes so triangle numbering cannot
        // change the artificial drilling scale of an anisotropic section.
        let reference = self.section.stiffness_abd_at(0.0).a;
        let drill = reference[0][0].max(reference[1][1]) * self.geometry.area * 1e-6;
        for i in 0..3 {
            k[(6 * i + 5) * 18 + 6 * i + 5] += drill;
        }
        k
    }

    /// Return the global symmetric 18×18 stiffness matrix, row major.
    pub fn stiffness_global(&self) -> Vec<f64> {
        transform_block_diagonal(&self.stiffness_local(), &self.geometry.rotation, 18)
    }

    /// Return nodally lumped inertia, including asymmetric-density translation–rotation coupling.
    ///
    /// Local kinematics are u(z)=u+z θy and v(z)=v−z θx.
    /// Drilling inertia is regularized with the same second density moment.
    pub fn mass_global(&self) -> Vec<f64> {
        let [m0, m1, m2] = self.section.density_moments();
        let mut mass = vec![0.0; 18 * 18];
        let scale = self.geometry.area / 3.0;
        for node in 0..3 {
            let offset = 6 * node;
            for i in 0..6 {
                mass[(offset + i) * 18 + offset + i] = scale * if i < 3 { m0 } else { m2 };
            }
            for (i, j, value) in [(0, 4, m1), (1, 3, -m1)] {
                mass[(offset + i) * 18 + offset + j] = scale * value;
                mass[(offset + j) * 18 + offset + i] = scale * value;
            }
        }
        transform_block_diagonal(&mass, &self.geometry.rotation, 18)
    }
}
