//! Parametric LAW58 yarn transport and finite-strain shell reference preload.
//!
//! The reference initializer advances material history independently from raw
//! folded/reference corners, including ordinary-shell characteristic lengths.
//! This module does not assemble dynamic shell forces.

// Rust guideline compliant 2026-10-09

use super::super::plasticity::fabric58::{ExplicitFabric58, Fabric58State};
use super::fabric58_point::{Fabric58Directions, Fabric58PreloadPoint};

type Vector = [f64; 3];
type Frame = [Vector; 3];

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

fn frame(corners: [Vector; 4]) -> Result<Frame, String> {
    // CEVECI's ordinary-shell ISHFRAM=0 operation order differs from CNEVECI.
    let [r, s] = spans(&corners)?;
    let normal = cross(r, s);
    let norm = dot(normal, normal).sqrt();
    if !norm.is_finite() || norm <= 1e-20 {
        return Err("collapsed LAW58 ordinary reference frame".into());
    }
    let normal = normal.map(|v| v * (1. / norm));
    let ratio = (dot(r, r) / dot(s, s)).sqrt();
    let perpendicular = cross(s, normal);
    let tangent: Vector = std::array::from_fn(|d| r[d] + perpendicular[d] * ratio);
    let norm = dot(tangent, tangent).sqrt();
    if !norm.is_finite() || norm <= 1e-20 {
        return Err("collapsed LAW58 ordinary reference tangent".into());
    }
    let tangent = tangent.map(|v| v * (1. / norm));
    Ok([tangent, cross(normal, tangent), normal])
}

fn ordinary_length(corners: [Vector; 4], axes: Frame) -> Result<f64, String> {
    let p = relative(corners).map(|p| [dot(axes[0], p), dot(axes[1], p)]);
    let squared = |a: usize, b: usize| (p[a][0] - p[b][0]).powi(2) + (p[a][1] - p[b][1]).powi(2);
    let edges = [
        squared(1, 0),
        squared(2, 1),
        squared(3, 2),
        squared(3, 0),
        squared(3, 1),
        squared(2, 0),
    ];
    let shortest = if edges[2] == 0. {
        edges[0].min(edges[1]).min(edges[3]).sqrt()
    } else {
        edges.into_iter().fold(f64::INFINITY, f64::min).sqrt()
    };
    let px1 = 0.5 * (p[1][1] - p[3][1]);
    let py1 = 0.5 * (p[3][0] - p[1][0]);
    let px2 = 0.5 * p[2][1];
    let py2 = -0.5 * p[2][0];
    let area = 2. * (py2 * px1 - py1 * px2);
    // CDLENI takes the maximum of its diagonal-based and shortest-edge lengths.
    let length = (area / edges[4].max(edges[5]).sqrt()).max(shortest);
    if !length.is_finite() || length <= 0. {
        return Err("collapsed LAW58 characteristic length".into());
    }
    Ok(length)
}

fn triangle_frame(corners: [Vector; 3]) -> Result<(Frame, f64), String> {
    let r: Vector = std::array::from_fn(|d| corners[1][d] - corners[0][d]);
    let s: Vector = std::array::from_fn(|d| corners[2][d] - corners[0][d]);
    let edge: Vector = std::array::from_fn(|d| corners[2][d] - corners[1][d]);
    let length = dot(r, r).sqrt();
    let normal = cross(s, edge);
    let norm = dot(normal, normal).sqrt();
    if !length.is_finite() || length <= 1e-20 || !norm.is_finite() || norm <= 1e-20 {
        return Err("collapsed LAW58 legacy triangle frame".into());
    }
    let tangent = r.map(|v| v / length);
    let normal = normal.map(|v| v / norm);
    let second = cross(normal, tangent);
    let length = dot(second, second).sqrt();
    if !length.is_finite() || length <= 1e-20 {
        return Err("collapsed LAW58 triangle second axis".into());
    }
    Ok(([tangent, second.map(|v| v / length), normal], 0.5 * norm))
}

fn relative<const N: usize>(corners: [Vector; N]) -> [Vector; N] {
    corners.map(|p| std::array::from_fn(|d| p[d] - corners[0][d]))
}

fn validate_frame(axes: Frame) -> Result<(), String> {
    for i in 0..3 {
        for j in 0..3 {
            let product = dot(axes[i], axes[j]);
            let expected = if i == j { 1. } else { 0. };
            if !product.is_finite() || (product - expected).abs() > 1e-12 {
                return Err("LAW58 yarn transport requires orthonormal shell axes".into());
            }
        }
    }
    Ok(())
}

fn spans(corners: &[Vector]) -> Result<[Vector; 2], String> {
    if corners.iter().flatten().any(|v| !v.is_finite()) {
        return Err("nonfinite LAW58 yarn geometry".into());
    }
    match corners.len() {
        3 => Ok([
            std::array::from_fn(|d| corners[1][d] - corners[0][d]),
            std::array::from_fn(|d| corners[2][d] - corners[0][d]),
        ]),
        4 => Ok([
            std::array::from_fn(|d| corners[1][d] + corners[2][d] - corners[0][d] - corners[3][d]),
            std::array::from_fn(|d| corners[2][d] + corners[3][d] - corners[0][d] - corners[1][d]),
        ]),
        _ => Err("LAW58 yarn transport requires three or four corners".into()),
    }
}

/// Two material yarns stored as fixed normalized isoparametric coefficients.
#[derive(Debug, Clone, Copy)]
pub struct Fabric58Axes {
    coefficients: [[f64; 2]; 2],
    corners: usize,
}

#[derive(Clone, Copy)]
enum DirectionPhase {
    Initialization,
    Preload,
    Runtime,
}

impl Fabric58Axes {
    /// Initializes two yarns from a defined global vector and two material angles.
    ///
    /// Angles are in radians: rotation of the first yarn from the projected
    /// vector, then rotation of the second yarn from the first. Implements the
    /// undraped IREP=2 path; local orthotropy overrides require their own caller.
    ///
    /// # Errors
    /// Rejects invalid frames, corners, collapsed projections or parametric bases.
    pub fn from_reference(
        corners: &[Vector],
        axes: Frame,
        vector: Vector,
        angles: [f64; 2],
    ) -> Result<Self, String> {
        validate_frame(axes)?;
        let basis = spans(corners)?;
        if vector.iter().chain(&angles).any(|v| !v.is_finite()) {
            return Err("invalid LAW58 initial material vector or angles".into());
        }
        let normal = dot(vector, axes[2]);
        let projection: Vector = std::array::from_fn(|d| vector[d] - normal * axes[2][d]);
        let norm = dot(projection, projection).sqrt();
        // Defined-vector projection is checked against EM3 in CORTHINI.
        if !norm.is_finite() || norm < 1e-3 {
            return Err("LAW58 defined material vector collapses in the shell plane".into());
        }
        let projection = projection.map(|v| v / norm);
        let r = dot(projection, axes[0]);
        let s = dot(projection, axes[1]);
        let a = angles[0];
        let b = angles[1];
        let first = [r * a.cos() - s * a.sin(), s * a.cos() + r * a.sin()];
        let second = [
            first[0] * b.cos() - first[1] * b.sin(),
            first[1] * b.cos() + first[0] * b.sin(),
        ];
        let u1 = [dot(basis[0], axes[0]), dot(basis[0], axes[1])];
        let u2 = [dot(basis[1], axes[0]), dot(basis[1], axes[1])];
        let determinant = u1[0] * u2[1] - u1[1] * u2[0];
        if !determinant.is_finite() || determinant == 0. {
            return Err("collapsed LAW58 parametric reference basis".into());
        }
        let inverse = [
            [u2[1] / determinant, -u2[0] / determinant],
            [-u1[1] / determinant, u1[0] / determinant],
        ];
        let mut coefficients = [[0.; 2]; 2];
        for (out, direction) in coefficients.iter_mut().zip([first, second]) {
            let r = inverse[0][0] * direction[0] + inverse[0][1] * direction[1];
            let s = inverse[1][0] * direction[0] + inverse[1][1] * direction[1];
            let norm = (r * r + s * s).sqrt();
            if !norm.is_finite() || norm == 0. {
                return Err("invalid LAW58 parametric material coefficients".into());
            }
            *out = [r / norm, s / norm];
        }
        Ok(Self {
            coefficients,
            corners: corners.len(),
        })
    }

    /// Returns the two stored isoparametric direction coefficients.
    pub fn coefficients(self) -> [[f64; 2]; 2] {
        self.coefficients
    }

    /// Transports fixed parametric yarns into the current shell frame.
    ///
    /// # Errors
    /// Rejects invalid frames, changed topology, or collapsed current directions.
    pub fn directions(self, corners: &[Vector], axes: Frame) -> Result<Fabric58Directions, String> {
        self.transport(corners, axes, DirectionPhase::Runtime)
    }

    fn transport(
        self,
        corners: &[Vector],
        axes: Frame,
        phase: DirectionPhase,
    ) -> Result<Fabric58Directions, String> {
        validate_frame(axes)?;
        if corners.len() != self.corners {
            return Err("LAW58 yarn geometry changed its corner count".into());
        }
        let basis = if matches!(phase, DirectionPhase::Runtime) && corners.len() == 4 {
            // Runtime CNVEC3 supplies sums of opposing edges to CORTDIR3;
            // starter CORTHDIR and preload CORTH3 use corner sums instead.
            [
                std::array::from_fn(|d| {
                    (corners[1][d] - corners[0][d]) + (corners[2][d] - corners[3][d])
                }),
                std::array::from_fn(|d| {
                    (corners[2][d] - corners[1][d]) + (corners[3][d] - corners[0][d])
                }),
            ]
        } else {
            spans(corners)?
        };
        let mut directions = [[0.; 2]; 2];
        for (out, coefficient) in directions.iter_mut().zip(self.coefficients) {
            let v: Vector = std::array::from_fn(|d| {
                coefficient[0] * basis[0][d] + coefficient[1] * basis[1][d]
            });
            let r = dot(v, axes[0]);
            let s = dot(v, axes[1]);
            let norm = (r * r + s * s).sqrt().max(1e-20);
            *out = if matches!(phase, DirectionPhase::Preload)
                || (matches!(phase, DirectionPhase::Runtime) && self.corners == 3)
            {
                // CORTH3 preload and C3EVEC3 runtime multiply by reciprocal norms.
                let inverse = 1. / norm;
                [r * inverse, s * inverse]
            } else {
                // CM58IN3 initialization and CORTDIR3 quad runtime divide directly.
                [r / norm, s / norm]
            };
        }
        Fabric58Directions::new(directions)
    }
}

/// Physical inputs for independent finite-strain quadrilateral reference initialization.
#[derive(Debug, Clone, Copy)]
pub struct Fabric58QuadInput {
    /// Actual folded corner coordinates.
    pub folded: [Vector; 4],
    /// Separate unfolded reference corners.
    pub reference: [Vector; 4],
    /// Defined global yarn reference vector.
    pub vector: Vector,
    /// First-yarn rotation and angle between yarns, in radians.
    pub angles: [f64; 2],
    /// Physical shell thickness.
    pub thickness: f64,
    /// Initial characteristic length; zero computes the ordinary-shell CDLENI measure.
    pub characteristic_length: f64,
    /// Reference interpolation count; zero selects the source default of100.
    pub iterations: usize,
}

/// Native LAW58 reference geometry and material history after finite interpolation.
#[derive(Debug, Clone, Copy)]
pub struct Fabric58QuadReference {
    /// Initialized material state, including reference stress offsets.
    pub material: Fabric58State,
    /// Fixed parametric yarn coefficients for subsequent motion.
    pub yarn_axes: Fabric58Axes,
    /// Last reference integration frame.
    pub frame: Frame,
    /// Last reference integration local corner coordinates.
    pub local: [[f64; 2]; 4],
    /// Accumulated reference membrane strain.
    pub strain: [f64; 3],
    /// Last projected reference integration area.
    pub area: f64,
    /// Unshifted membrane force resultants from the last preload update.
    pub resultants: [f64; 3],
    /// Source reference-work observation, including its extra thickness factor.
    pub reported_work: f64,
    /// Membrane-resultant work before the extra source thickness factor.
    pub membrane_work: f64,
}

impl Fabric58QuadReference {
    /// Reconstructs finite reference preload from physical corner and material inputs.
    ///
    /// Follows the ordinary-shell ISMSTR=4 CEPSINI path. The final material update
    /// uses the geometry at `(iterations-1)/iterations`, as in the original.
    /// This does not substitute the separate LAW19 small-strain initializer.
    ///
    /// # Errors
    /// Rejects invalid geometry, yarn transport, material updates or reference work.
    pub fn initialize(law: ExplicitFabric58, input: Fabric58QuadInput) -> Result<Self, String> {
        if input
            .folded
            .iter()
            .chain(&input.reference)
            .flatten()
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite LAW58 reference corner inputs".into());
        }
        let count = if input.iterations == 0 {
            100
        } else {
            input.iterations
        };
        let folded = relative(input.folded);
        let reference = relative(input.reference);
        let folded_frame = frame(folded)?;
        let reference_frame = frame(reference)?;
        let yarn_axes = Fabric58Axes::from_reference(
            &input.reference,
            frame(input.reference)?,
            input.vector,
            input.angles,
        )?;
        let directions = yarn_axes.transport(
            &input.reference,
            frame(input.reference)?,
            DirectionPhase::Initialization,
        )?;
        let length = if input.characteristic_length == 0. {
            ordinary_length(input.reference, frame(input.reference)?)?
        } else {
            input.characteristic_length
        };
        let initial = law.initialize(directions.shear_tangent(), length)?;
        let mut point = Fabric58PreloadPoint::new(law, initial);
        let folded_local = folded.map(|p| [dot(folded_frame[0], p), dot(folded_frame[1], p)]);
        let velocity: [Vector; 4] = std::array::from_fn(|i| {
            std::array::from_fn(|d| {
                (reference_frame[0][d] * folded_local[i][0]
                    + reference_frame[1][d] * folded_local[i][1]
                    - reference[i][d])
                    * (1. / count as f64)
            })
        });
        let mut strain = [0.; 3];
        let mut last_frame = reference_frame;
        let mut last_local = [[0.; 2]; 4];
        let mut last_area = 0.;
        let mut resultants = [0.; 3];
        for n in 0..count {
            let corners: [Vector; 4] = std::array::from_fn(|i| {
                std::array::from_fn(|d| input.reference[i][d] + n as f64 * velocity[i][d])
            });
            let axes = frame(corners)?;
            let local = relative(corners).map(|p| [dot(axes[0], p), dot(axes[1], p)]);
            let px1 = 0.5 * (local[1][1] - local[3][1]);
            let py1 = 0.5 * (local[3][0] - local[1][0]);
            let px2 = 0.5 * local[2][1];
            let py2 = -0.5 * local[2][0];
            let area = 2. * (py2 * px1 - py1 * px2);
            if !area.is_finite() || area <= 0. {
                return Err("collapsed LAW58 reference integration area".into());
            }
            let v = velocity.map(|v| axes.map(|a| dot(a, v)));
            let vz13 = v[0][2] - v[2][2];
            let vz24 = v[1][2] - v[3][2];
            let xden = (py2 + py1).abs().max(1e-20).copysign(py2 + py1);
            let xcor = 0.25 * (vz13 - vz24).powi(2) / xden;
            let vx13 = v[0][0] - v[2][0] - xcor;
            let vx24 = v[1][0] - v[3][0] + xcor;
            let yden = (px2 - px1).abs().max(1e-20).copysign(px2 - px1);
            let ycor = 0.25 * (vz13 + vz24).powi(2) / yden;
            let vy13 = v[0][1] - v[2][1] + ycor;
            let vy24 = v[1][1] - v[3][1] + ycor;
            let increment = [
                (px1 * vx13 + px2 * vx24) * (1. / area),
                (py1 * vy13 + py2 * vy24) * (1. / area),
                (py1 * vx13 + py2 * vx24 + px1 * vy13 + px2 * vy24) * (1. / area),
            ];
            for d in 0..3 {
                strain[d] += increment[d];
            }
            resultants = point
                .update(
                    yarn_axes.transport(&corners, axes, DirectionPhase::Preload)?,
                    increment,
                    strain,
                    area,
                    input.thickness,
                )?
                .resultants;
            last_frame = axes;
            last_local = local;
            last_area = area;
        }
        Ok(Self {
            material: point.material_state(),
            yarn_axes,
            frame: last_frame,
            local: last_local,
            strain,
            area: last_area,
            resultants,
            reported_work: point.reported_work(),
            membrane_work: point.membrane_work(),
        })
    }
}

/// Inputs for the original LAW58 legacy first-edge triangle reference path.
#[derive(Debug, Clone, Copy)]
pub struct Fabric58TriInput {
    /// Actual folded triangle coordinates.
    pub folded: [Vector; 3],
    /// Separate unfolded reference triangle coordinates.
    pub reference: [Vector; 3],
    /// Defined global yarn reference vector.
    pub vector: Vector,
    /// First-yarn rotation and angle between yarns, in radians.
    pub angles: [f64; 2],
    /// Physical shell thickness.
    pub thickness: f64,
    /// Initial characteristic length; zero computes C3DERII's altitude measure.
    pub characteristic_length: f64,
    /// Reference interpolation count; zero selects the source default of100.
    pub iterations: usize,
}

/// Independently reconstructed material and geometry for a legacy LAW58 triangle.
#[derive(Debug, Clone, Copy)]
pub struct Fabric58TriReference {
    /// Initialized material state and reference stress offsets.
    pub material: Fabric58State,
    /// Fixed isoparametric yarn coefficients for subsequent motion.
    pub yarn_axes: Fabric58Axes,
    /// Last reference integration frame.
    pub frame: Frame,
    /// Last reference integration local triangle coordinates.
    pub local: [[f64; 2]; 3],
    /// Accumulated membrane reference strain.
    pub strain: [f64; 3],
    /// Last reference integration area.
    pub area: f64,
    /// Last unshifted membrane force resultants.
    pub resultants: [f64; 3],
    /// Source preload-work observation, including its extra thickness factor.
    pub reported_work: f64,
    /// Membrane-resultant work before the extra source thickness factor.
    pub membrane_work: f64,
}

impl Fabric58TriReference {
    /// Reconstructs the incremental ISMSTR=4, legacy-frame C3EPSINI reference path.
    ///
    /// This is the selected first-edge triangle frame. The separate symmetric
    /// material-frame branch requires its own geometry caller and strain rotation.
    ///
    /// # Errors
    /// Rejects invalid geometry, yarn directions, material history or reference work.
    pub fn initialize(law: ExplicitFabric58, input: Fabric58TriInput) -> Result<Self, String> {
        if input
            .folded
            .iter()
            .chain(&input.reference)
            .flatten()
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite LAW58 triangle reference inputs".into());
        }
        let count = if input.iterations == 0 {
            100
        } else {
            input.iterations
        };
        let folded = relative(input.folded);
        let reference = relative(input.reference);
        let (folded_frame, _) = triangle_frame(folded)?;
        let (reference_frame, _) = triangle_frame(reference)?;
        let (initial_frame, initial_area) = triangle_frame(input.reference)?;
        let yarn_axes = Fabric58Axes::from_reference(
            &input.reference,
            initial_frame,
            input.vector,
            input.angles,
        )?;
        let directions = yarn_axes.transport(
            &input.reference,
            initial_frame,
            DirectionPhase::Initialization,
        )?;
        // C3EVEC3 supplies the edge length and projected third corner;
        // C3DERII measures all three edges in those local coordinates.
        let edge: Vector = std::array::from_fn(|d| input.reference[1][d] - input.reference[0][d]);
        let third: Vector = std::array::from_fn(|d| input.reference[2][d] - input.reference[0][d]);
        let x2 = dot(edge, edge).sqrt();
        let x3 = dot(initial_frame[0], third);
        let y3 = dot(initial_frame[1], third);
        let longest = (x2 * x2)
            .max((x3 - x2) * (x3 - x2) + y3 * y3)
            .max(x3 * x3 + y3 * y3)
            .sqrt();
        let length = if input.characteristic_length == 0. {
            2. * initial_area / longest
        } else {
            input.characteristic_length
        };
        let initial = law.initialize(directions.shear_tangent(), length)?;
        let mut point = Fabric58PreloadPoint::new(law, initial);
        let folded_local = folded.map(|p| [dot(folded_frame[0], p), dot(folded_frame[1], p)]);
        let velocity: [Vector; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|d| {
                (reference_frame[0][d] * folded_local[i][0]
                    + reference_frame[1][d] * folded_local[i][1]
                    - reference[i][d])
                    * (1. / count as f64)
            })
        });
        let mut strain = [0.; 3];
        let mut last_frame = reference_frame;
        let mut last_local = [[0.; 2]; 3];
        let mut last_area = 0.;
        let mut resultants = [0.; 3];
        for n in 0..count {
            let corners: [Vector; 3] = std::array::from_fn(|i| {
                std::array::from_fn(|d| input.reference[i][d] + n as f64 * velocity[i][d])
            });
            let (axes, area) = triangle_frame(corners)?;
            let local = relative(corners).map(|p| [dot(axes[0], p), dot(axes[1], p)]);
            let px1 = -0.5 * local[2][1];
            let py1 = 0.5 * (local[2][0] - local[1][0]);
            let py2 = -0.5 * local[2][0];
            let v = velocity.map(|v| axes.map(|a| dot(a, v)));
            let z12 = v[0][2] - v[1][2];
            let xcor = 0.25 * z12 / (py1 + py2);
            let average = (py1 * v[0][2] + py2 * v[1][2]) / (py1 + py2);
            let ycor = 0.25 * (average - v[2][2]) / px1;
            let vx = v.map(|v| v[0] - v[2] * xcor);
            let vy = v.map(|v| v[1] - v[2] * ycor);
            let vx12 = vx[0] - vx[1];
            let vy12 = vy[0] - vy[1];
            let vx13 = vx[0] - vx[2];
            let vy13 = vy[0] - vy[2];
            let vx23 = vx[1] - vx[2];
            let vy23 = vy[1] - vy[2];
            let increment = [
                px1 * vx12 * (1. / area),
                (py1 * vy13 + py2 * vy23) * (1. / area),
                (py1 * vx13 + py2 * vx23 + px1 * vy12) * (1. / area),
            ];
            for d in 0..3 {
                strain[d] += increment[d];
            }
            resultants = point
                .update(
                    yarn_axes.transport(&corners, axes, DirectionPhase::Preload)?,
                    increment,
                    strain,
                    area,
                    input.thickness,
                )?
                .resultants;
            last_frame = axes;
            last_local = local;
            last_area = area;
        }
        Ok(Self {
            material: point.material_state(),
            yarn_axes,
            frame: last_frame,
            local: last_local,
            strain,
            area: last_area,
            resultants,
            reported_work: point.reported_work(),
            membrane_work: point.membrane_work(),
        })
    }
}
