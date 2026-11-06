//! Folded reference initialization for explicit fabric shells.

// Rust guideline compliant 2026-02-21

type Vector = [f64; 3];

/// Small-strain reference geometry and initial membrane strain of a fabric quadrilateral.
///
/// This is the CNEPSINI small-strain initialization, including its symmetric
/// frame and finite iteration accumulation. It supplies reference geometry for
/// the shell caller; it does not advance dynamics or assemble shell forces.
#[derive(Debug, Clone, Copy)]
pub struct FabricQuadReference {
    /// Reference local corner coordinates, with corner zero at the origin.
    pub local: [[f64; 2]; 4],
    /// Reference frame axes expressed in global coordinates.
    pub frame: [Vector; 3],
    /// Initial total membrane engineering strain `[xx, yy, xy]` in that frame.
    pub strain: [f64; 3],
    /// Fixed membrane strain increment used during reference preloading.
    pub increment: [f64; 3],
    /// Projected reference area used by CPXPYI and CDEFOI.
    pub area: f64,
}

/// Small-strain reference geometry and initial strain of a DKT fabric triangle.
///
/// Follows CDKEPSINI with ISMSTR=1, using the symmetric CDKEVEC3 frame.
/// The first-edge frame used for triangle mass allocation is different.
/// This initializer does not assemble forces or advance shell dynamics.
/// It does not implement the separate C3EPSINI/TR3 initializer selected by ISH3N=2.
#[derive(Debug, Clone, Copy)]
pub struct FabricTriReference {
    /// Reference corner coordinates in the symmetric frame, relative to corner zero.
    pub local: [[f64; 2]; 3],
    /// Reference frame axes expressed in global coordinates.
    pub frame: [Vector; 3],
    /// Accumulated initial membrane engineering strain `[xx, yy, xy]`.
    pub strain: [f64; 3],
    /// Fixed membrane strain increment used during reference preloading.
    pub increment: [f64; 3],
    /// Reference triangle area.
    pub area: f64,
}

pub(super) fn triangle_frame(corners: [Vector; 3]) -> Result<([Vector; 3], f64), String> {
    let r = subtract(corners[1], corners[0]);
    let s = subtract(corners[2], corners[0]);
    let normal = cross(r, s);
    let determinant = dot(normal, normal).sqrt();
    if !determinant.is_finite() || determinant <= 1e-20 {
        return Err("collapsed fabric triangle reference frame".into());
    }
    let normal = normal.map(|v| v * (1. / determinant));
    let c1 = dot(r, r).sqrt();
    let c2 = dot(s, s).sqrt();
    let perpendicular = cross(s, normal);
    let tangent: Vector = std::array::from_fn(|i| r[i] * c2 + perpendicular[i] * c1);
    let length = dot(tangent, tangent).sqrt();
    if !length.is_finite() || length <= 1e-20 {
        return Err("collapsed fabric triangle reference tangent".into());
    }
    let tangent = tangent.map(|v| v * (1. / length));
    Ok(([tangent, cross(normal, tangent), normal], 0.5 * determinant))
}

impl FabricTriReference {
    /// Initializes a folded triangle against its unfolded reference corners.
    ///
    /// `iterations=0` selects the starter's default of 100 preload increments.
    /// Strains and increments use the reference frame, before material rotation.
    ///
    /// # Errors
    /// Rejects nonfinite coordinates, collapsed frames, or nonfinite strains.
    pub fn from_corners(
        folded: [Vector; 3],
        reference: [Vector; 3],
        iterations: usize,
    ) -> Result<Self, String> {
        if folded
            .iter()
            .chain(&reference)
            .flatten()
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite fabric triangle reference coordinates".into());
        }
        let iterations = if iterations == 0 { 100 } else { iterations };
        let (initial_frame, _) = triangle_frame(folded)?;
        let (frame, area) = triangle_frame(reference)?;
        let local = reference.map(|corner| {
            let relative = subtract(corner, reference[0]);
            [dot(frame[0], relative), dot(frame[1], relative)]
        });
        let initial_local = folded.map(|corner| {
            let relative = subtract(corner, folded[0]);
            [
                dot(initial_frame[0], relative),
                dot(initial_frame[1], relative),
            ]
        });
        let displacement: [Vector; 3] = std::array::from_fn(|i| {
            let relative = subtract(reference[i], reference[0]);
            std::array::from_fn(|j| {
                (frame[0][j] * initial_local[i][0] + frame[1][j] * initial_local[i][1]
                    - relative[j])
                    * (1. / iterations as f64)
            })
        });
        let velocity = displacement.map(|v| frame.map(|axis| dot(axis, v)));
        let area_inverse = 0.5 / area;
        let px2 = local[2][1] * area_inverse;
        let py2 = -local[2][0] * area_inverse;
        let px3 = -local[1][1] * area_inverse;
        let py3 = local[1][0] * area_inverse;
        let vx12 = -velocity[0][0] + velocity[1][0];
        let vx13 = -velocity[0][0] + velocity[2][0];
        let vy12 = -velocity[0][1] + velocity[1][1];
        let vy13 = -velocity[0][1] + velocity[2][1];
        let increment = [
            px2 * vx12 + px3 * vx13,
            py2 * vy12 + py3 * vy13,
            py2 * vx12 + py3 * vx13 + px2 * vy12 + px3 * vy13,
        ];
        let mut strain = [0.; 3];
        // Preserve the starter's accumulation order over reference preload steps.
        for _ in 0..iterations {
            for i in 0..3 {
                strain[i] += increment[i];
            }
        }
        if strain.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite fabric triangle reference strain".into());
        }
        Ok(Self {
            local,
            frame,
            strain,
            increment,
            area,
        })
    }
}

fn subtract(a: Vector, b: Vector) -> Vector {
    std::array::from_fn(|i| a[i] - b[i])
}

fn dot(a: Vector, b: Vector) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vector, b: Vector) -> Vector {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn frame(corners: [Vector; 4]) -> Result<[Vector; 3], String> {
    let diagonal = subtract(corners[2], corners[0]);
    let opposite = subtract(corners[3], corners[1]);
    let r = subtract(diagonal, opposite);
    let s = std::array::from_fn(|i| diagonal[i] + opposite[i]);
    let normal = cross(r, s);
    let determinant = dot(normal, normal).sqrt();
    if !determinant.is_finite() || determinant <= 1e-20 {
        return Err("collapsed fabric reference frame".into());
    }
    let normal = normal.map(|v| v * (1. / determinant));
    let c1 = dot(r, r).sqrt();
    let c2 = dot(s, s).sqrt();
    let perpendicular = cross(s, normal);
    let tangent: Vector = std::array::from_fn(|i| r[i] * c2 + perpendicular[i] * c1);
    let length = dot(tangent, tangent).sqrt();
    if !length.is_finite() || length <= 1e-20 {
        return Err("collapsed fabric reference tangent".into());
    }
    let tangent = tangent.map(|v| v * (1. / length));
    Ok([tangent, cross(normal, tangent), normal])
}

impl FabricQuadReference {
    /// Initializes folded geometry against the separate unfolded reference corners.
    ///
    /// `iterations=0` selects the original `/REFSTA` default of 100. The shell
    /// caller must rotate the resulting total strains into the material frame
    /// before updating LAW19. LAW19's processed shell formulation then uses
    /// ISMSTR=11, even when the input property requests ISMSTR=1.
    ///
    /// # Errors
    /// Rejects nonfinite corners, collapsed frames, nonpositive projected area,
    /// or nonfinite deformation measures.
    pub fn from_corners(
        folded: [Vector; 4],
        reference: [Vector; 4],
        iterations: usize,
    ) -> Result<Self, String> {
        if folded
            .iter()
            .chain(&reference)
            .flatten()
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite fabric reference coordinates".into());
        }
        let iterations = if iterations == 0 { 100 } else { iterations };
        let initial_frame = frame(folded)?;
        let reference_frame = frame(reference)?;
        let local = reference.map(|corner| {
            let relative = subtract(corner, reference[0]);
            [
                dot(reference_frame[0], relative),
                dot(reference_frame[1], relative),
            ]
        });
        let initial_local = folded.map(|corner| {
            let relative = subtract(corner, folded[0]);
            [
                dot(initial_frame[0], relative),
                dot(initial_frame[1], relative),
            ]
        });
        let displacement: [Vector; 4] = std::array::from_fn(|i| {
            let relative = subtract(reference[i], reference[0]);
            std::array::from_fn(|j| {
                (reference_frame[0][j] * initial_local[i][0]
                    + reference_frame[1][j] * initial_local[i][1]
                    - relative[j])
                    * (1. / iterations as f64)
            })
        });
        let velocity = displacement.map(|v| reference_frame.map(|axis| dot(axis, v)));
        let px1 = 0.5 * (local[1][1] - local[3][1]);
        let py1 = 0.5 * (local[3][0] - local[1][0]);
        let px2 = 0.5 * local[2][1];
        let py2 = -0.5 * local[2][0];
        let area = 2. * (py2 * px1 - py1 * px2);
        if !area.is_finite() || area <= 0. {
            return Err("nonpositive fabric reference area".into());
        }
        let vz13 = velocity[0][2] - velocity[2][2];
        let vz24 = velocity[1][2] - velocity[3][2];
        let denominator_x = (py2 + py1).abs().max(1e-20).copysign(py2 + py1);
        let correction_x = 0.25 * (vz13 - vz24).powi(2) / denominator_x;
        let vx13 = velocity[0][0] - velocity[2][0] - correction_x;
        let vx24 = velocity[1][0] - velocity[3][0] + correction_x;
        let denominator_y = (px2 - px1).abs().max(1e-20).copysign(px2 - px1);
        let correction_y = 0.25 * (vz13 + vz24).powi(2) / denominator_y;
        let vy13 = velocity[0][1] - velocity[2][1] + correction_y;
        let vy24 = velocity[1][1] - velocity[3][1] + correction_y;
        let increment = [
            (px1 * vx13 + px2 * vx24) * (1. / area),
            (py1 * vy13 + py2 * vy24) * (1. / area),
            (py1 * vx13 + py2 * vx24 + px1 * vy13 + px2 * vy24) * (1. / area),
        ];
        let mut strain = [0.; 3];
        // Retain the starter's summation order rather than replacing N steps
        // with one multiplication; it initializes the stored total strains.
        for _ in 0..iterations {
            for i in 0..3 {
                strain[i] += increment[i];
            }
        }
        if strain.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite fabric reference strain".into());
        }
        Ok(Self {
            local,
            frame: reference_frame,
            strain,
            increment,
            area,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_triangles_and_distorted_controls_match_compiled_starter() {
        #[derive(serde::Deserialize)]
        struct Control {
            folded: [Vector; 3],
            reference: [Vector; 3],
            iterations: usize,
            local: [[f64; 2]; 3],
            frame: [Vector; 3],
            strain: [f64; 3],
            increment: [f64; 3],
            area: f64,
        }
        #[derive(serde::Deserialize)]
        struct Fixture {
            commit: String,
            deck_sha256: String,
            reference_sha256: String,
            controls: Vec<Control>,
        }
        let fixture: Fixture = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/fabric_triangle_reference_source.json"
        ))
        .unwrap();
        assert_eq!(fixture.commit, "33e685176cccf0c539a3ce07aa2096985a284e2a");
        assert_eq!(
            fixture.deck_sha256,
            "902f140a04273969dc9bcbcc3a072bb5939e61527ebe14c0d5cd0698135858ab"
        );
        assert_eq!(
            fixture.reference_sha256,
            "45f246bf9d23e63cf7718eb97aef7046a9bfb90e9d47930cb7136c3ad78dad15"
        );
        assert_eq!(fixture.controls.len(), 27);
        for (id, expected) in fixture.controls.iter().enumerate() {
            let actual = FabricTriReference::from_corners(
                expected.folded,
                expected.reference,
                expected.iterations,
            )
            .unwrap();
            for (component, (value, reference)) in actual
                .local
                .iter()
                .flatten()
                .chain(actual.frame.iter().flatten())
                .chain(&actual.strain)
                .chain(&actual.increment)
                .chain([&actual.area])
                .zip(
                    expected
                        .local
                        .iter()
                        .flatten()
                        .chain(expected.frame.iter().flatten())
                        .chain(&expected.strain)
                        .chain(&expected.increment)
                        .chain([&expected.area]),
                )
                .enumerate()
            {
                assert!(
                    (value - reference).abs() <= 5e-13 * reference.abs().max(1.),
                    "triangle {id} component {component}: {value} != {reference}"
                );
            }
        }
    }

    #[test]
    fn triangle_rigid_rotation_and_invalid_geometry() {
        let reference = [[0., 0., 0.], [2., 0., 0.], [0., 3., 0.]];
        let folded = reference.map(|[x, y, z]| [10. + z, 20. + y, 30. - x]);
        let state = FabricTriReference::from_corners(folded, reference, 0).unwrap();
        assert_eq!(state.area, 3.);
        assert!(state.strain.iter().all(|v| v.abs() < 1e-14));
        assert!(FabricTriReference::from_corners([[0.; 3]; 3], reference, 0).is_err());
        assert!(FabricTriReference::from_corners(folded, [[f64::NAN; 3]; 3], 0).is_err());
    }

    #[test]
    fn original_quadrilaterals_and_warped_controls_match_compiled_starter() {
        #[derive(serde::Deserialize)]
        struct Control {
            folded: [Vector; 4],
            reference: [Vector; 4],
            iterations: usize,
            local: [[f64; 2]; 4],
            frame: [Vector; 3],
            strain: [f64; 3],
            area: f64,
        }
        #[derive(serde::Deserialize)]
        struct Fixture {
            commit: String,
            deck_sha256: String,
            controls: Vec<Control>,
        }
        let fixture: Fixture = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/fabric_reference_source.json"
        ))
        .unwrap();
        assert_eq!(fixture.commit, "33e685176cccf0c539a3ce07aa2096985a284e2a");
        assert_eq!(
            fixture.deck_sha256,
            "902f140a04273969dc9bcbcc3a072bb5939e61527ebe14c0d5cd0698135858ab"
        );
        assert_eq!(fixture.controls.len(), 591);
        for (id, expected) in fixture.controls.iter().enumerate() {
            let actual = FabricQuadReference::from_corners(
                expected.folded,
                expected.reference,
                expected.iterations,
            )
            .unwrap();
            for (component, (value, reference)) in actual
                .local
                .iter()
                .flatten()
                .chain(actual.frame.iter().flatten())
                .chain(&actual.strain)
                .chain([&actual.area])
                .zip(
                    expected
                        .local
                        .iter()
                        .flatten()
                        .chain(expected.frame.iter().flatten())
                        .chain(&expected.strain)
                        .chain([&expected.area]),
                )
                .enumerate()
            {
                assert!(
                    (value - reference).abs() <= 5e-13 * reference.abs().max(1.),
                    "control {id} component {component}: {value} != {reference}"
                );
            }
        }
    }

    #[test]
    fn a_rigid_fold_rotation_does_not_create_reference_strain() {
        let reference = [[0., 0., 0.], [2., 0., 0.], [2., 3., 0.], [0., 3., 0.]];
        let folded = reference.map(|[x, y, z]| [10. + z, 20. + y, 30. - x]);
        let state = FabricQuadReference::from_corners(folded, reference, 0).unwrap();
        assert_eq!(state.area, 6.);
        assert_eq!(state.strain, [0.; 3]);
        assert!(FabricQuadReference::from_corners([[0.; 3]; 4], reference, 0).is_err());
        assert!(FabricQuadReference::from_corners(folded, [[f64::NAN; 3]; 4], 0).is_err());
    }
}
