//! Selected TR3 fabric reference initialization with the original strain rotation sequence.
//!
//! Implements C3EPSINI for ISMSTR1 with an explicit material-frame choice.
//! Original LEAK selects the legacy first-edge frame (IFRAM_OLD=1). The modern
//! branch instead uses a symmetric material frame and rotates accumulated strain
//! during preload. Geometry and preload work are supplied separately from dynamics.

// Rust guideline compliant 2026-02-21

use super::super::plasticity::fabric19::ExplicitFabric19;
use super::fabric_reference::triangle_frame;
use super::fabric19_point::{Fabric19Frame, Fabric19Preload};
type Vector = [f64; 3];

/// Material-frame branch used by the original TR3 caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tr3Frame {
    /// First-edge geometry and material axes; selected by original LEAK.
    LegacyFirstEdge,
    /// First-edge geometry with symmetric material axes and repeated strain rotation.
    SymmetricMaterial,
}

/// First-edge reference geometry and rotated preload strains for a TR3 fabric triangle.
#[derive(Debug, Clone, Copy)]
pub struct Tr3Reference {
    iterations: usize,
    frame_mode: Tr3Frame,
    /// Frozen first-edge local coordinates `[x2,x3,y3]`, relative to corner zero.
    pub local: [f64; 3],
    /// First-edge reference frame axes, expressed in global coordinates.
    pub frame: [Vector; 3],
    /// Reference material frame selected by the explicit frame mode.
    pub material_frame: [Vector; 3],
    /// Reference area from C3EVEC3, or C3NEWVE3 for the modern frame branch.
    pub area: f64,
    /// Rotation `[cosine,sine]` passed to SHTROTO3 after each preload increment.
    pub rotation: [f64; 2],
    /// Fixed first-edge membrane engineering increment `[xx,yy,xy]`.
    pub increment: [f64; 3],
    /// Accumulated membrane strain after the repeated SHTROTO3 operations.
    pub strain: [f64; 3],
}
fn sub(a: Vector, b: Vector) -> Vector {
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
fn first_edge(corners: [Vector; 3]) -> Result<([Vector; 3], f64), String> {
    let r = sub(corners[1], corners[0]);
    let s = sub(corners[2], corners[0]);
    let edge = sub(corners[2], corners[1]);
    let length = dot(r, r).sqrt();
    let normal = cross(s, edge);
    let determinant = dot(normal, normal).sqrt();
    if !length.is_finite() || length <= 1e-20 || !determinant.is_finite() || determinant <= 1e-20 {
        return Err("collapsed TR3 first-edge frame".into());
    }
    let e1 = r.map(|v| v / length);
    let e3 = normal.map(|v| v / determinant);
    let e2 = cross(e3, e1);
    let length = dot(e2, e2).sqrt();
    if !length.is_finite() || length <= 1e-20 {
        return Err("collapsed TR3 second axis".into());
    }
    Ok(([e1, e2.map(|v| v / length), e3], 0.5 * determinant))
}

impl Tr3Reference {
    /// Returns the explicitly selected reference material-frame branch.
    pub fn frame_mode(&self) -> Tr3Frame {
        self.frame_mode
    }

    /// Initializes selected TR3 small-strain reference geometry and preload strain.
    ///
    /// `iterations=0` selects the original REFSTA default of 100. Frame choice
    /// is explicit: original LEAK selects `LegacyFirstEdge`. The modern branch
    /// rotates total strain after every addition; the legacy branch does not.
    ///
    /// # Errors
    /// Rejects nonfinite coordinates, collapsed frames, or overflowing strains.
    pub fn from_corners(
        folded: [Vector; 3],
        reference: [Vector; 3],
        iterations: usize,
        frame_mode: Tr3Frame,
    ) -> Result<Self, String> {
        if folded
            .iter()
            .chain(&reference)
            .flatten()
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite TR3 reference coordinates".into());
        }
        let iterations = if iterations == 0 { 100 } else { iterations };
        let (initial, _) = first_edge(folded)?;
        let (frame, first_area) = first_edge(reference)?;
        let (material_frame, area) = match frame_mode {
            Tr3Frame::LegacyFirstEdge => (frame, first_area),
            Tr3Frame::SymmetricMaterial => triangle_frame(reference)?,
        };
        let cosine = if frame_mode == Tr3Frame::LegacyFirstEdge {
            1.
        } else {
            dot(material_frame[0], frame[0])
        };
        let mut sine = (1. - cosine * cosine).max(0.).sqrt();
        if dot(material_frame[0], frame[1]) > 0. {
            sine = -sine;
        }
        let initial_local = folded.map(|p| {
            let r = sub(p, folded[0]);
            [dot(initial[0], r), dot(initial[1], r)]
        });
        let ref2 = sub(reference[1], reference[0]);
        let ref3 = sub(reference[2], reference[0]);
        let local = [
            dot(frame[0], ref2),
            dot(frame[0], ref3),
            dot(frame[1], ref3),
        ];
        let displacement: [Vector; 3] = std::array::from_fn(|i| {
            let relative = sub(reference[i], reference[0]);
            std::array::from_fn(|j| {
                (frame[0][j] * initial_local[i][0] + frame[1][j] * initial_local[i][1]
                    - relative[j])
                    * (1. / iterations as f64)
            })
        });
        let mut velocity = displacement.map(|v| frame.map(|axis| dot(axis, v)));
        let px1 = -0.5 * local[2];
        let py1 = 0.5 * (local[1] - local[0]);
        let py2 = -0.5 * local[1];
        let vz12 = velocity[0][2] - velocity[1][2];
        let tmp1 = 0.25 * vz12 / (py1 + py2);
        let tmp2 = (py1 * velocity[0][2] + py2 * velocity[1][2]) / (py1 + py2);
        let tmp2 = 0.25 * (tmp2 - velocity[2][2]) / px1;
        for v in &mut velocity {
            v[0] -= v[2] * tmp1;
            v[1] -= v[2] * tmp2;
        }
        let vx12 = velocity[0][0] - velocity[1][0];
        let vy12 = velocity[0][1] - velocity[1][1];
        let vx13 = velocity[0][0] - velocity[2][0];
        let vy13 = velocity[0][1] - velocity[2][1];
        let vx23 = velocity[1][0] - velocity[2][0];
        let vy23 = velocity[1][1] - velocity[2][1];
        let increment = [
            px1 * vx12 * (1. / area),
            (py1 * vy13 + py2 * vy23) * (1. / area),
            (py1 * vx13 + py2 * vx23 + px1 * vy12) * (1. / area),
        ];
        let mut strain = [0.; 3];
        let m2 = cosine * cosine;
        let n2 = sine * sine;
        let mn = cosine * sine;
        let mn2 = 2. * mn;
        for _ in 0..iterations {
            for (s, e) in strain.iter_mut().zip(increment) {
                *s += e;
            }
            if frame_mode == Tr3Frame::LegacyFirstEdge {
                continue;
            }
            let t1 = strain[2] * mn;
            strain = [
                m2 * strain[0] + n2 * strain[1] - t1,
                n2 * strain[0] + m2 * strain[1] + t1,
                (strain[0] - strain[1]) * mn2 + strain[2] * (m2 - n2),
            ];
        }
        if strain.iter().chain(&increment).any(|v| !v.is_finite()) {
            return Err("overflowing TR3 reference strain".into());
        }
        Ok(Self {
            iterations,
            frame_mode,
            local,
            frame,
            material_frame,
            area,
            rotation: [cosine, sine],
            increment,
            strain,
        })
    }

    /// Integrates TR3 preload work using the explicitly selected frame branch.
    ///
    /// `law` carries the legacy CM19INI PM55 flag for initialization. The modern
    /// original LAW19 reader leaves that flag zero, independently of runtime
    /// ZEROSTRESS in UPARAM14. `frame` is the material direction in the selected
    /// reference material frame. Work increments remain in the first-edge coordinates,
    /// exactly as passed by C3EPSINI; they are not differences of rotated totals.
    ///
    /// # Errors
    /// Rejects overflowing constitutive stresses or cumulative preload work.
    pub fn preload(
        &self,
        law: ExplicitFabric19,
        frame: Fabric19Frame,
    ) -> Result<Fabric19Preload, String> {
        let mut result = Fabric19Preload {
            strain: [0.; 3],
            shell_stress: [0.; 3],
            reference_stress: [0.; 3],
            work_density: 0.,
        };
        let [cosine, sine] = self.rotation;
        let m2 = cosine * cosine;
        let n2 = sine * sine;
        let mn = cosine * sine;
        let mn2 = 2. * mn;
        for _ in 0..self.iterations {
            let s: [f64; 3] = std::array::from_fn(|i| result.strain[i] + self.increment[i]);
            let t = s[2] * mn;
            let strain = if self.frame_mode == Tr3Frame::LegacyFirstEdge {
                s
            } else {
                [
                    m2 * s[0] + n2 * s[1] - t,
                    n2 * s[0] + m2 * s[1] + t,
                    (s[0] - s[1]) * mn2 + s[2] * (m2 - n2),
                ]
            };
            result.advance_reference(law, frame, strain, self.increment)?;
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selected_tr3_original_and_distorted_controls_match_compiled_starter() {
        #[derive(serde::Deserialize)]
        struct Control {
            folded: [Vector; 3],
            reference: [Vector; 3],
            iterations: usize,
            legacy_frame: usize,
            local: [f64; 3],
            strain: [f64; 3],
            frame: [Vector; 3],
            material_frame: [Vector; 3],
            area: f64,
            rotation: [f64; 2],
            increment: [f64; 3],
        }
        #[derive(serde::Deserialize)]
        struct Fixture {
            commit: String,
            controls: Vec<Control>,
        }
        let f: Fixture = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/tr3_reference_source.json"
        ))
        .unwrap();
        assert_eq!(f.commit, "33e685176cccf0c539a3ce07aa2096985a284e2a");
        assert_eq!(f.controls.len(), 54);
        for (i, c) in f.controls.iter().enumerate() {
            let a = Tr3Reference::from_corners(
                c.folded,
                c.reference,
                c.iterations,
                if c.legacy_frame == 1 {
                    Tr3Frame::LegacyFirstEdge
                } else {
                    Tr3Frame::SymmetricMaterial
                },
            )
            .unwrap();
            for (v, e) in a
                .local
                .iter()
                .chain(&a.strain)
                .chain(a.frame.iter().flatten())
                .chain(a.material_frame.iter().flatten())
                .chain([&a.area])
                .chain(&a.rotation)
                .chain(&a.increment)
                .zip(
                    c.local
                        .iter()
                        .chain(&c.strain)
                        .chain(c.frame.iter().flatten())
                        .chain(c.material_frame.iter().flatten())
                        .chain([&c.area])
                        .chain(&c.rotation)
                        .chain(&c.increment),
                )
            {
                assert!(
                    (v - e).abs() <= 5e-13 * e.abs().max(1.),
                    "TR3 control {i}: {v} != {e}"
                );
            }
        }
    }
    #[test]
    fn selected_tr3_preload_matches_compiled_starter_work_and_offsets() {
        #[derive(serde::Deserialize)]
        struct Control {
            element: Option<i64>,
            folded: [Vector; 3],
            reference: [Vector; 3],
            iterations: usize,
            legacy_frame: usize,
            vector: Vector,
            phi: f64,
            young: [f64; 2],
            poisson12: f64,
            shear: f64,
            compression_ratio: f64,
            legacy_zero_stress: f64,
            direction: [f64; 2],
            shell_stress: [f64; 3],
            reference_stress: [f64; 3],
            accumulated_strain: [f64; 3],
            energy: f64,
            thickness: f64,
        }
        #[derive(serde::Deserialize)]
        struct Fixture {
            commit: String,
            controls: Vec<Control>,
        }
        let f: Fixture = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/tr3_preload_source.json"
        ))
        .unwrap();
        assert_eq!(f.commit, "33e685176cccf0c539a3ce07aa2096985a284e2a");
        assert_eq!(f.controls.len(), 30);
        for (id, c) in f.controls.iter().enumerate() {
            let geometry = Tr3Reference::from_corners(
                c.folded,
                c.reference,
                c.iterations,
                if c.legacy_frame == 1 {
                    Tr3Frame::LegacyFirstEdge
                } else {
                    Tr3Frame::SymmetricMaterial
                },
            )
            .unwrap();
            let frame = Fabric19Frame::from_global_vector(geometry.material_frame, c.vector, c.phi)
                .unwrap();
            let law = ExplicitFabric19::new(
                c.young,
                c.poisson12,
                [c.shear; 3],
                8e-7,
                c.compression_ratio,
                c.legacy_zero_stress,
            )
            .unwrap();
            let a = geometry.preload(law, frame).unwrap();
            let energy = a.work_density * c.thickness * geometry.area;
            for (v, e) in frame
                .direction()
                .iter()
                .zip(c.direction)
                .chain(a.strain.iter().zip(c.accumulated_strain))
                .chain(a.shell_stress.iter().zip(c.shell_stress))
                .chain(a.reference_stress.iter().zip(c.reference_stress))
                .chain([(&energy, c.energy)])
            {
                assert!(
                    (v - e).abs() <= 1e-12 * e.abs().max(1.),
                    "TR3 preload {id}: {v} != {e}"
                );
            }
            if c.element.is_some() {
                assert_eq!(a.reference_stress, [0.; 3]);
            }
            if c.element.is_none() && c.iterations == 100 && c.legacy_frame == 0 {
                let wrong =
                    Fabric19Preload::from_increment(law, frame, geometry.increment, c.iterations)
                        .unwrap();
                assert!(
                    (wrong.work_density - a.work_density).abs() > 1e-8,
                    "rotated TR3 totals must not be replaced by straight accumulation"
                );
            }
        }
    }

    #[test]
    fn rigid_rotation_and_invalid_coordinates() {
        let r = [[0., 0., 0.], [2., 0., 0.], [0., 3., 0.]];
        let f = r.map(|[x, y, z]| [10. + z, 20. + y, 30. - x]);
        let a = Tr3Reference::from_corners(f, r, 0, Tr3Frame::LegacyFirstEdge).unwrap();
        assert_eq!(a.area, 3.);
        assert!(a.strain.iter().all(|v| v.abs() < 1e-14));
        assert!(Tr3Reference::from_corners([[0.; 3]; 3], r, 0, Tr3Frame::LegacyFirstEdge).is_err());
        assert!(
            Tr3Reference::from_corners(f, [[f64::NAN; 3]; 3], 0, Tr3Frame::LegacyFirstEdge)
                .is_err()
        );
    }
}
