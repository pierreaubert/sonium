//! Original TYPE2 formulation28 kinematic force, mass, and inertia transfer.
//!
//! Both original ties have rotational DOFs, no deletion, unit secondary ownership,
//! and positive main-node inertia. This operator admits that observed branch.
//! Velocity/acceleration projection uses the retained current face tensor.

// Rust guideline compliant 2026-10-09
#[derive(Debug, Clone, Copy, serde::Deserialize)]
pub(crate) struct Node {
    pub(crate) position: [f64; 3],
    pub(crate) force: [f64; 3],
    pub(crate) moment: [f64; 3],
    pub(crate) mass: f64,
    pub(crate) inertia: f64,
    pub(crate) stiffness: [f64; 2],
}
#[derive(Debug, Clone, Copy, serde::Deserialize)]
pub(crate) struct Contribution {
    pub(crate) force: [f64; 3],
    pub(crate) mass: f64,
    pub(crate) stiffness: f64,
    pub(crate) inertia: f64,
}
#[derive(Debug)]
pub(crate) struct Transfer {
    /// Reciprocal determinant, diagonal cofactors, then YZ, ZX, XY cofactors.
    pub(crate) matrix: [f64; 7],
    pub(crate) main: [Contribution; 4],
}

/// Projects main-node translations to secondary translation and angular motion.
///
/// Pass velocities or accelerations to reproduce I2VIROT3. Main rotational
/// motion is reconstructed from their translations, including the offset.
///
/// # Errors
/// Rejects nonfinite geometry/motion, invalid tensor data, or nonfinite output.
pub(crate) fn project(
    secondary: [f64; 3],
    main: [[f64; 3]; 4],
    motion: [[f64; 3]; 4],
    matrix: [f64; 7],
) -> Result<[f64; 6], String> {
    if secondary
        .iter()
        .chain(main.iter().flatten())
        .chain(motion.iter().flatten())
        .chain(&matrix)
        .any(|v| !v.is_finite())
        || matrix[0] <= 0.
    {
        return Err("invalid original TYPE2 motion projection".into());
    }
    let center = std::array::from_fn::<_, 3, _>(|d| 0.25 * sum4(main.map(|p| p[d])));
    let mean = std::array::from_fn::<_, 3, _>(|d| 0.25 * sum4(motion.map(|v| v[d])));
    let r = main.map(|p| std::array::from_fn::<_, 3, _>(|d| p[d] - center[d]));
    let offset = std::array::from_fn::<_, 3, _>(|d| secondary[d] - center[d]);
    let torque = std::array::from_fn::<_, 3, _>(|d| {
        let a = (d + 1) % 3;
        let b = (d + 2) % 3;
        // I2VIROT3 adds all positive terms before subtracting negative terms.
        sum4(std::array::from_fn(|i| r[i][a] * motion[i][b]))
            - r[0][b] * motion[0][a]
            - r[1][b] * motion[1][a]
            - r[2][b] * motion[2][a]
            - r[3][b] * motion[3][a]
    });
    let [det, b1, b2, b3, c1, c2, c3] = matrix;
    let [mx, my, mz] = torque;
    let omega = [
        det * (mx * b1 + my * c3 + mz * c2),
        det * (my * b2 + mz * c1 + mx * c3),
        det * (mz * b3 + mx * c2 + my * c1),
    ];
    let rotational = cross(omega, offset);
    let result = std::array::from_fn(|d| {
        if d < 3 {
            mean[d] + rotational[d]
        } else {
            omega[d - 3]
        }
    });
    if result.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite original TYPE2 projected motion".into());
    }
    Ok(result)
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn sum4(v: [f64; 4]) -> f64 {
    v[0] + v[1] + v[2] + v[3]
}
// Preserve pinned M33_P1 arithmetic, including its determinant normalization.
// This is the source's stiffness estimate, not a replacement eigensolver.
fn source_spectrum_bound([b1, b2, b3, c1, c2, c3]: [f64; 6]) -> f64 {
    let s1 = c1 * c1 + c2 * c2 + c3 * c3;
    if s1 <= 1e-10 {
        return b1.max(b2).max(b3);
    }
    let t1 = (1. / 3.) * (b1 + b2 + b3);
    let s = [b1 - t1, b2 - t1, b3 - t1, c3, c1, c2];
    let t2 = s[0] * s[0] + s[1] * s[1] + s[2] * s[2] + 2. * s1;
    let p1 = (t2 / 6.).sqrt();
    let dets = s[0] * (s[1] * s[2] - s[5] * s[5]) - s[3] * (s[3] * s[2] - s[4] * s[5])
        + s[4] * (s[3] * s[5] - s[1] * s[4]);
    let r = 0.5 * (dets / p1);
    let alpha = if r <= -1. {
        std::f64::consts::PI / 3.
    } else if r >= 1. {
        0.
    } else {
        (1. / 3.) * r.acos()
    };
    t1 + 2. * p1 * alpha.cos()
}
/// Transfers a secondary's loads and physical inertia to its four main nodes.
///
/// Uniform force weights and the current main-face rotational tensor preserve
/// the secondary's force and total moment, including its geometric offset.
///
/// # Errors
/// Rejects nonfinite inputs, negative physical masses/stiffnesses, nonpositive
/// main inertia, and a singular or nonfinite current main-face tensor.
pub(crate) fn transfer(secondary: Node, main: [Node; 4]) -> Result<Transfer, String> {
    for node in std::iter::once(&secondary).chain(&main) {
        if node
            .position
            .iter()
            .chain(&node.force)
            .chain(&node.moment)
            .chain([node.mass, node.inertia].iter())
            .chain(&node.stiffness)
            .any(|v| !v.is_finite())
            || node.mass < 0.
            || node.inertia < 0.
            || node.stiffness.iter().any(|v| *v < 0.)
        {
            return Err("invalid original TYPE2 force-transfer node".into());
        }
    }
    if main.iter().any(|n| n.inertia <= 0.) {
        return Err("unsupported original TYPE2 transfer without main rotational inertia".into());
    }
    let center = std::array::from_fn::<_, 3, _>(|d| 0.25 * sum4(main.map(|n| n.position[d])));
    let corners = main.map(|n| std::array::from_fn::<_, 3, _>(|d| n.position[d] - center[d]));
    let offset = std::array::from_fn::<_, 3, _>(|d| secondary.position[d] - center[d]);
    let xx = sum4(corners.map(|p| p[0] * p[0]));
    let yy = sum4(corners.map(|p| p[1] * p[1]));
    let zz = sum4(corners.map(|p| p[2] * p[2]));
    let xy = sum4(corners.map(|p| p[0] * p[1]));
    let yz = sum4(corners.map(|p| p[1] * p[2]));
    let zx = sum4(corners.map(|p| p[2] * p[0]));
    let [xxx, yyy, zzz] = [yy + zz, zz + xx, xx + yy];
    let [xy2, yz2, zx2] = [xy * xy, yz * yz, zx * zx];
    let det = xxx * yyy * zzz - xxx * yz2 - yyy * zx2 - zzz * xy2 - 2. * xy * yz * zx;
    if !det.is_finite() || det <= 0. {
        return Err("singular original TYPE2 main-face rotational tensor".into());
    }
    let det = 1. / det;
    let [b1, b2, b3] = [zzz * yyy - yz2, xxx * zzz - zx2, yyy * xxx - xy2];
    let [c1, c2, c3] = [xxx * yz + zx * xy, yyy * zx + xy * yz, zzz * xy + yz * zx];
    let eccentric = cross(offset, secondary.force);
    let [mx, my, mz] = std::array::from_fn(|d| secondary.moment[d] + eccentric[d]);
    let a = [
        det * (mx * b1 + my * c3 + mz * c2),
        det * (my * b2 + mz * c1 + mx * c3),
        det * (mz * b3 + mx * c2 + my * c1),
    ];
    let f0 = secondary.force.map(|f| f * 0.25);
    let radius2 = offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2];
    let inertia = secondary.inertia + secondary.mass * radius2;
    let bound = source_spectrum_bound([b1, b2, b3, c1, c2, c3]);
    let stiffness = 0.25 * secondary.stiffness[0]
        + det * bound * (secondary.stiffness[1] + secondary.stiffness[0] * radius2);
    let transferred = corners.map(|p| {
        let torque_force = cross(a, p);
        Contribution {
            force: std::array::from_fn(|d| f0[d] + torque_force[d]),
            mass: secondary.mass * 0.25,
            stiffness,
            inertia: inertia * 0.25,
        }
    });
    let matrix = [det, b1, b2, b3, c1, c2, c3];
    if matrix.iter().any(|v| !v.is_finite())
        || transferred.iter().any(|n| {
            n.force
                .iter()
                .chain([n.mass, n.stiffness, n.inertia].iter())
                .any(|v| !v.is_finite())
        })
    {
        return Err("nonfinite original TYPE2 force/mass transfer".into());
    }
    Ok(Transfer {
        matrix,
        main: transferred,
    })
}
