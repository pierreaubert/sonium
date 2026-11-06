//! Ordinary explicit fabric shell lumped masses and scalar rotational inertias.
//!
//! These rules cover unstacked, zero-offset reference shells without added mass,
//! draping, or perturbations. They reproduce CINMAS with an explicit quad
//! formulation and C3INMAS for triangles. Callers must assemble the
//! returned elemental contributions and apply constraints separately.

// Rust guideline compliant 2026-02-21

/// Elemental contributions to nodal translation mass and isotropic rotation inertia.
#[derive(Debug, Clone, Copy)]
pub struct FabricShellMass<const N: usize> {
    /// Translation mass at each corner, shared by all three translation axes.
    pub mass: [f64; N],
    /// Scalar rotation inertia at each corner, shared by all three rotation axes.
    pub inertia: [f64; N],
}

/// Quad rotational inertia branch selected by the processed shell formulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuadInertia {
    /// Ordinary four-node shells, including original LEAK IHBE=4: divisor 9.
    Ordinary,
    /// Batoz shells with IHBE>=11: divisor 12.
    Batoz,
}

fn validate(area: f64, density: f64, thickness: f64) -> Result<(), String> {
    if [area, density, thickness]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.)
    {
        return Err("fabric shell area, density, and thickness must be finite and positive".into());
    }
    Ok(())
}

impl FabricShellMass<4> {
    /// Creates quad masses with an explicitly selected rotational inertia branch.
    ///
    /// Uses CINMAS's default divisor 9 for ordinary shells or 12 for Batoz,
    /// with zero shell offset. Original LEAK selects `QuadInertia::Ordinary`.
    ///
    /// # Errors
    /// Rejects nonpositive inputs or nonfinite results.
    pub fn quadrilateral(
        area: f64,
        density: f64,
        thickness: f64,
        formulation: QuadInertia,
    ) -> Result<Self, String> {
        validate(area, density, thickness)?;
        let mass = density * thickness * area * 0.25;
        let divisor = match formulation {
            QuadInertia::Ordinary => 9.,
            QuadInertia::Batoz => 12.,
        };
        let inertia = mass * (area / divisor + thickness * thickness * (1. / 12.));
        if !mass.is_finite() || !inertia.is_finite() {
            return Err("nonfinite fabric quadrilateral mass or inertia".into());
        }
        Ok(Self {
            mass: [mass; 4],
            inertia: [inertia; 4],
        })
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

impl FabricShellMass<3> {
    /// Creates triangle masses using reference corner angles as nodal weights.
    ///
    /// Matches the first-edge C3EVEC3 frame and C3INMAS compatibility inertia
    /// divisor of 4.5. The weights are angle/π, rather than equal thirds.
    ///
    /// # Errors
    /// Rejects nonfinite, collapsed, or numerically degenerate triangles,
    /// nonpositive density or thickness, and nonfinite mass or inertia.
    pub fn triangle(
        reference: [[f64; 3]; 3],
        density: f64,
        thickness: f64,
    ) -> Result<Self, String> {
        if reference.iter().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite fabric triangle reference coordinates".into());
        }
        let x21 = sub(reference[1], reference[0]);
        let x31 = sub(reference[2], reference[0]);
        let x32 = sub(reference[2], reference[1]);
        let length = dot(x21, x21).sqrt();
        // C3EVEC3 computes the normal from these relative edges, before normalizing.
        let normal = cross(x31, x32);
        let determinant = dot(normal, normal).sqrt();
        let area = 0.5 * determinant;
        validate(area, density, thickness)?;
        if !length.is_finite() || length <= 0. {
            return Err("collapsed fabric triangle first edge".into());
        }
        let e1 = x21.map(|v| v / length);
        let e3 = normal.map(|v| v / determinant);
        let e2 = cross(e3, e1);
        let e2_length = dot(e2, e2).sqrt();
        let e2 = e2.map(|v| v / e2_length);
        let x3 = dot(e1, x31);
        let y3 = dot(e2, x31);
        let a2 = length.powi(2);
        let b2 = (length - x3).powi(2) + y3.powi(2);
        let b = b2.sqrt();
        let c2 = x3.powi(2) + y3.powi(2);
        let c = c2.sqrt();
        let cosines = [
            (a2 + c2 - b2) / (2. * length * c),
            (a2 + b2 - c2) / (2. * length * b),
            (b2 + c2 - a2) / (2. * b * c),
        ];
        if cosines
            .iter()
            .any(|v| !v.is_finite() || *v <= -1. || *v >= 1.)
        {
            return Err("numerically degenerate fabric triangle corner angle".into());
        }
        let weights = cosines.map(|v| v.acos() / std::f64::consts::PI);
        let total_mass = density * thickness * area;
        // C3INMAS uses 9/2 for compatibility with four-node shells.
        let total_inertia = total_mass * (area / 4.5 + thickness * thickness * (1. / 12.));
        if !total_mass.is_finite() || !total_inertia.is_finite() {
            return Err("nonfinite fabric triangle mass or inertia".into());
        }
        Ok(Self {
            mass: weights.map(|v| total_mass * v),
            inertia: weights.map(|v| total_inertia * v),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate_source(data: &str, formulation: QuadInertia) {
        #[derive(serde::Deserialize)]
        struct Control {
            reference: Vec<[f64; 3]>,
            area: f64,
            density: f64,
            thickness: f64,
            mass: Vec<f64>,
            inertia: Vec<f64>,
        }
        #[derive(serde::Deserialize)]
        struct Fixture {
            commit: String,
            controls: Vec<Control>,
        }
        let data: Fixture = serde_json::from_str(data).unwrap();
        assert_eq!(data.commit, "33e685176cccf0c539a3ce07aa2096985a284e2a");
        assert_eq!(data.controls.len(), 612);
        let mut triangles = 0;
        let mut total_mass = 0.;
        for (id, c) in data.controls.iter().enumerate() {
            let (mass, inertia) = match c.reference.len() {
                4 => {
                    let a =
                        FabricShellMass::quadrilateral(c.area, c.density, c.thickness, formulation)
                            .unwrap();
                    (a.mass.to_vec(), a.inertia.to_vec())
                }
                3 => {
                    triangles += 1;
                    let a = FabricShellMass::triangle(
                        c.reference.clone().try_into().unwrap(),
                        c.density,
                        c.thickness,
                    )
                    .unwrap();
                    (a.mass.to_vec(), a.inertia.to_vec())
                }
                _ => panic!("unexpected shell topology"),
            };
            total_mass += mass.iter().sum::<f64>();
            for (value, expected) in mass
                .iter()
                .chain(&inertia)
                .zip(c.mass.iter().chain(&c.inertia))
            {
                assert!(
                    (value - expected).abs() <= 1e-12 * expected.abs().max(1e-20),
                    "element {id}: {value} != {expected}"
                );
            }
        }
        assert_eq!(triangles, 24);
        // Printed original-source MASS0 admits only this total-mass comparison.
        assert!((total_mass - 0.05778437).abs() < 5e-9);
    }

    #[test]
    fn conditional_batoz_and_triangle_controls_match_compiled_source() {
        validate_source(
            include_str!("../../../../tests/fixtures/fabric_mass_source.json"),
            QuadInertia::Batoz,
        );
    }

    #[test]
    fn selected_ordinary_quad_and_triangle_controls_match_compiled_source() {
        validate_source(
            include_str!("../../../../tests/fixtures/fabric_mass_selected_source.json"),
            QuadInertia::Ordinary,
        );
        let ordinary = FabricShellMass::quadrilateral(9., 4., 3., QuadInertia::Ordinary).unwrap();
        let batoz = FabricShellMass::quadrilateral(9., 4., 3., QuadInertia::Batoz).unwrap();
        assert_eq!(ordinary.mass, batoz.mass);
        assert_eq!(ordinary.inertia, [47.25; 4]);
        assert_eq!(batoz.inertia, [40.5; 4]);
    }

    #[test]
    fn angle_weights_and_invalid_inputs() {
        let m =
            FabricShellMass::triangle([[0., 0., 0.], [2., 0., 0.], [0., 3., 0.]], 2., 0.3).unwrap();
        assert!((m.mass[0] - 0.9).abs() < 1e-14);
        assert!((m.mass.iter().sum::<f64>() - 1.8).abs() < 1e-14);
        assert_ne!(m.mass[0], m.mass[1]);
        assert!(FabricShellMass::triangle([[0.; 3]; 3], 2., 0.3).is_err());
        assert!(FabricShellMass::triangle([[f64::NAN; 3]; 3], 2., 0.3).is_err());
        assert!(FabricShellMass::quadrilateral(1., -2., 0.3, QuadInertia::Ordinary).is_err());
        assert!(
            FabricShellMass::quadrilateral(f64::MAX, f64::MAX, 0.3, QuadInertia::Ordinary).is_err()
        );
    }
}
