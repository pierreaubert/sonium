//! Principal-inertia rotation and secondary-node motion for the original IDEL plate.
//!
//! Implements the explicit, unconstrained ISPHER2 RGBODFP/RGBODV branches.
//! Scalar main-node inertia is the smallest principal moment; physical kinetic
//! energy uses the complete principal tensor instead of that scalar surrogate.

// Rust guideline compliant 2026-10-09
use serde::Deserialize;
type Vector = [f64; 3];
#[derive(Debug, Clone, Copy, Deserialize, PartialEq)]
pub(crate) struct Rotor {
    pub(crate) axes: [Vector; 3],
    pub(crate) moments: Vector,
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Rotation {
    pub(crate) rotor: Rotor,
    pub(crate) acceleration: Vector,
    pub(crate) inertia: [Vector; 3],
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
fn unit(v: Vector) -> Result<Vector, String> {
    let n = dot(v, v).sqrt();
    if !n.is_finite() || n <= 0. {
        return Err("invalid rigid principal axis".into());
    }
    Ok(v.map(|x| x / n))
}
fn packed(i: usize, j: usize) -> usize {
    let (i, j) = (i.min(j), i.max(j));
    i + j * (j + 1) / 2
}
/// Computes source principal inertia and default ISPHER2 conditioning.
///
/// Preserves VALPR's thresholded Jacobi iteration, descending moments and
/// right-handed axis construction. Only near-singular moments receive the
/// original ten-percent regularization; ordinary IDEL moments retain physics.
///
/// # Errors
/// Rejects nonfinite, asymmetric or nonpositive inertia and failed iterations.
pub(crate) fn principal(tensor: [Vector; 3]) -> Result<Rotor, String> {
    if tensor.iter().flatten().any(|x| !x.is_finite())
        || (0..3).any(|i| (0..3).any(|j| tensor[i][j] != tensor[j][i]))
    {
        return Err("invalid rigid inertia tensor".into());
    }
    let mut a = [
        tensor[0][0],
        tensor[0][1],
        tensor[1][1],
        tensor[0][2],
        tensor[1][2],
        tensor[2][2],
    ];
    let mut axes = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    // VALPR's original norm sums its packed lookup over every off-diagonal
    // (i,j), including the asymmetric packed index for i>j.
    let mut anorm = 0.;
    for i in 0..3 {
        for j in 0..3 {
            if i != j {
                let k = i + j * (j + 1) / 2;
                anorm += a[k] * a[k];
            }
        }
    }
    if anorm > 0. {
        // Source literals have default REAL precision before promotion.
        anorm = 1.414_f32 as f64 * anorm.sqrt();
        let minimum = anorm * (1e-7_f32 as f64) / 3.;
        let mut threshold = anorm / 3.;
        let mut sweeps = 0;
        loop {
            let mut changed = false;
            for l in 0..2 {
                for m in l + 1..3 {
                    let lm = packed(l, m);
                    if a[lm].abs() < threshold {
                        continue;
                    }
                    changed = true;
                    let ll = packed(l, l);
                    let mm = packed(m, m);
                    let x = 0.5 * (a[ll] - a[mm]);
                    let mut y = -a[lm] / (a[lm] * a[lm] + x * x).sqrt();
                    if x < 0. {
                        y = -y;
                    } else if x == 0. {
                        y = -1.;
                    }
                    let sin = y / (2. * (1. + (1. - y * y).sqrt())).sqrt();
                    let sin2 = sin * sin;
                    let cos = (1. - sin2).sqrt();
                    let cos2 = cos * cos;
                    let sc = sin * cos;
                    for i in 0..3 {
                        if i != l && i != m {
                            let il = packed(i, l);
                            let im = packed(i, m);
                            let x = a[il] * cos - a[im] * sin;
                            a[im] = a[il] * sin + a[im] * cos;
                            a[il] = x;
                        }
                        let x = axes[l][i] * cos - axes[m][i] * sin;
                        axes[m][i] = axes[l][i] * sin + axes[m][i] * cos;
                        axes[l][i] = x;
                    }
                    let x = 2. * a[lm] * sc;
                    let y = a[ll] * cos2 + a[mm] * sin2 - x;
                    let x = a[ll] * sin2 + a[mm] * cos2 + x;
                    a[lm] = (a[ll] - a[mm]) * sc + a[lm] * (cos2 - sin2);
                    a[ll] = y;
                    a[mm] = x;
                }
            }
            sweeps += 1;
            if sweeps > 10000 {
                return Err("rigid inertia diagonalization did not converge".into());
            }
            if changed {
                continue;
            }
            if threshold > minimum {
                threshold /= 3.;
            } else {
                break;
            }
        }
    }
    let mut moments = [a[0], a[2], a[5]];
    for i in 0..3 {
        for j in i..3 {
            if moments[i] < moments[j] {
                moments.swap(i, j);
                axes.swap(i, j);
            }
        }
    }
    axes[0] = unit(axes[0])?;
    axes[1] = unit(axes[1])?;
    axes[2] = unit(cross(axes[0], axes[1]))?;
    let maximum = moments.into_iter().fold(0_f64, f64::max);
    if moments.iter().any(|v| !v.is_finite() || *v <= 0.) {
        return Err("nonpositive rigid principal inertia".into());
    }
    if moments.into_iter().fold(f64::INFINITY, f64::min) <= (1e-3_f32 as f64) * maximum {
        for v in &mut moments {
            if *v / maximum < 1e-3 {
                *v += 0.1 * maximum;
            }
        }
    }
    Ok(Rotor { axes, moments })
}
/// Advances principal axes and computes explicit free rigid angular acceleration.
///
/// RGBODFP rotates the basis with old angular velocity before projecting the
/// torque, while its gyroscopic product uses the old principal velocity.
///
/// # Errors
/// Rejects nonfinite or invalid state, step scales and arithmetic overflow.
pub(crate) fn rotate(
    old: Rotor,
    omega: Vector,
    torque: Vector,
    dt: f64,
) -> Result<Rotation, String> {
    if old
        .axes
        .iter()
        .flatten()
        .chain(&omega)
        .chain(&torque)
        .any(|v| !v.is_finite())
        || old.moments.iter().any(|v| !v.is_finite() || *v <= 0.)
        || !dt.is_finite()
        || dt < 0.
    {
        return Err("invalid rigid rotation state".into());
    }
    let vi = old.axes.map(|a| dot(a, omega));
    let [rx, ry, rz] = vi.map(|v| dt * v);
    let rx2 = rx * rx;
    let ry2 = ry * ry;
    let rz2 = rz * rz;
    let r2 = (rx2 + ry2 + rz2).max(1e-10);
    let r = r2.sqrt();
    let cosine = r.cos();
    let cm1 = 1. - cosine;
    let c = cosine * r2;
    let s = r.sin() * r;
    let sz = rz * s;
    let cz = rz * cm1;
    let e11 = rx2 * cm1 + c;
    let e22 = ry2 * cm1 + c;
    let e12 = rx * ry * cm1;
    let e21 = e12 - sz;
    let e12 = e12 + sz;
    let e13 = rx * cz - ry * s;
    let e23 = ry * cz + rx * s;
    let a = unit(std::array::from_fn(|i| {
        old.axes[0][i] * e11 + old.axes[1][i] * e12 + old.axes[2][i] * e13
    }))?;
    let b = unit(std::array::from_fn(|i| {
        old.axes[0][i] * e21 + old.axes[1][i] * e22 + old.axes[2][i] * e23
    }))?;
    let axes = [a, b, cross(a, b)];
    let moments = old.moments;
    let local = axes.map(|a| dot(a, torque));
    let local = [
        local[0] + (moments[1] - moments[2]) * vi[1] * vi[2],
        local[1] + (moments[2] - moments[0]) * vi[2] * vi[0],
        local[2] + (moments[0] - moments[1]) * vi[0] * vi[1],
    ];
    let scalar = moments.into_iter().fold(f64::INFINITY, f64::min);
    let pseudo: Vector = std::array::from_fn(|i| local[i] * scalar / moments[i]);
    let acceleration = std::array::from_fn(|i| {
        (axes[0][i] * pseudo[0] + axes[1][i] * pseudo[1] + axes[2][i] * pseudo[2]) / scalar
    });
    let inertia = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            axes[0][i] * (moments[0] * axes[0][j])
                + axes[1][i] * (moments[1] * axes[1][j])
                + axes[2][i] * (moments[2] * axes[2][j])
        })
    });
    if acceleration
        .iter()
        .chain(inertia.iter().flatten())
        .any(|v| !v.is_finite())
    {
        return Err("overflowing rigid rotational response".into());
    }
    Ok(Rotation {
        rotor: Rotor { axes, moments },
        acceleration,
        inertia,
    })
}
/// Maps master acceleration to original rigid-member accelerations (NSN>2).
///
/// Preserves RGBODV's second-order centripetal term and variable-step DT12.
///
/// # Errors
/// Rejects nonpositive step scales, nonfinite inputs or overflowing responses.
pub(crate) fn member(
    offset: Vector,
    velocity: [f64; 6],
    master_velocity: [f64; 6],
    master_acceleration: [f64; 6],
    dt12: f64,
    dt2: f64,
) -> Result<[f64; 6], String> {
    if offset
        .iter()
        .chain(&velocity)
        .chain(&master_velocity)
        .chain(&master_acceleration)
        .any(|v| !v.is_finite())
        || !dt12.is_finite()
        || dt12 <= 0.
        || !dt2.is_finite()
        || dt2 < 0.
    {
        return Err("invalid rigid member motion".into());
    }
    let omega: Vector =
        std::array::from_fn(|i| master_velocity[i + 3] + master_acceleration[i + 3] * dt12);
    let spin = cross(omega, offset);
    let radial = cross(omega, spin);
    let inverse = 1. / dt12;
    let out = std::array::from_fn(|i| {
        if i < 3 {
            master_acceleration[i]
                + (master_velocity[i] + spin[i] + 0.5 * dt2 * radial[i] - velocity[i]) * inverse
        } else {
            (omega[i - 3] - velocity[i]) * inverse
        }
    });
    if out.iter().any(|v| !v.is_finite()) {
        return Err("overflowing rigid member motion".into());
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, Deserialize)]
pub(crate) struct Load {
    pub(crate) offset: Vector,
    pub(crate) force: [f64; 6],
    pub(crate) stiffness: [f64; 2],
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Loads {
    pub(crate) force: [f64; 6],
    pub(crate) stiffness: [f64; 2],
}
/// Condenses original plate-member forces, moments and stability coefficients.
///
/// Forces retain their applied sign. RGBODFP adds every member's moment and
/// offset cross force to the master, and radius-squared translation stiffness
/// to its rotational stiffness. The caller excludes secondary nodes from
/// independent acceleration updates and uses the aggregated physical body mass.
///
/// # Errors
/// Rejects nonfinite loads/offsets, negative stiffness or overflowing sums.
pub(crate) fn condense(master: Load, members: &[Load]) -> Result<Loads, String> {
    let mut out = Loads {
        force: master.force,
        stiffness: master.stiffness,
    };
    for p in std::iter::once(&master).chain(members) {
        if p.offset
            .iter()
            .chain(&p.force)
            .chain(&p.stiffness)
            .any(|v| !v.is_finite())
            || p.stiffness.iter().any(|v| *v < 0.)
        {
            return Err("invalid rigid member load".into());
        }
    }
    for p in members {
        let radius2 = dot(p.offset, p.offset);
        for i in 0..3 {
            out.force[i] += p.force[i];
        }
        out.force[3] += p.force[3] + p.offset[1] * p.force[2] - p.offset[2] * p.force[1];
        out.force[4] += p.force[4] + p.offset[2] * p.force[0] - p.offset[0] * p.force[2];
        out.force[5] += p.force[5] + p.offset[0] * p.force[1] - p.offset[1] * p.force[0];
        out.stiffness[0] += p.stiffness[0];
        out.stiffness[1] += p.stiffness[1] + radius2 * p.stiffness[0];
    }
    if out
        .force
        .iter()
        .chain(&out.stiffness)
        .any(|v| !v.is_finite())
    {
        return Err("overflowing rigid force/stiffness reduction".into());
    }
    Ok(out)
}

#[derive(Debug)]
pub(crate) struct Plate {
    pub(crate) master: usize,
    pub(crate) members: std::collections::BTreeSet<usize>,
    pub(crate) mass: f64,
    pub(crate) rotor: Rotor,
}
#[derive(Debug)]
pub(crate) struct PlateStep {
    pub(crate) rotor: Rotor,
    pub(crate) acceleration: std::collections::BTreeMap<usize, [f64; 6]>,
    pub(crate) force: [f64; 6],
    pub(crate) stiffness: [f64; 2],
}
impl Plate {
    /// Initializes an unconstrained physical plate without condensing mass twice.
    ///
    /// # Errors
    /// Rejects invalid mass/inertia, empty membership or an included master.
    pub(crate) fn new(
        master: usize,
        members: std::collections::BTreeSet<usize>,
        mass: f64,
        inertia: [Vector; 3],
    ) -> Result<Self, String> {
        if !mass.is_finite() || mass <= 0. || members.is_empty() || members.contains(&master) {
            return Err("invalid rigid plate membership/mass".into());
        }
        Ok(Self {
            master,
            members,
            mass,
            rotor: principal(inertia)?,
        })
    }
    /// Reduces loads and returns every plate acceleration without mutating state.
    ///
    /// Old/new timesteps correspond to DT1/DT2; DT12 is their half sum. The
    /// caller applies the returned accelerations in its nodal velocity/drift
    /// update and commits the new rotor only after all coupled work succeeds.
    ///
    /// # Errors
    /// Rejects incomplete/nonfinite nodal data, invalid steps and overflow.
    pub(crate) fn evaluate(
        &self,
        position: &std::collections::BTreeMap<usize, Vector>,
        velocity: &std::collections::BTreeMap<usize, [f64; 6]>,
        force: &std::collections::BTreeMap<usize, [f64; 6]>,
        stiffness: &std::collections::BTreeMap<usize, [f64; 2]>,
        old_dt: f64,
        new_dt: f64,
    ) -> Result<PlateStep, String> {
        if !old_dt.is_finite() || old_dt < 0. || !new_dt.is_finite() || new_dt <= 0. {
            return Err("invalid rigid plate timesteps".into());
        }
        let center = *position
            .get(&self.master)
            .ok_or("missing rigid master position")?;
        let load = |id: usize| -> Result<Load, String> {
            let p = *position.get(&id).ok_or("missing rigid member position")?;
            Ok(Load {
                offset: std::array::from_fn(|i| p[i] - center[i]),
                force: *force.get(&id).ok_or("missing rigid nodal force")?,
                stiffness: *stiffness.get(&id).ok_or("missing rigid nodal stiffness")?,
            })
        };
        let loads = self
            .members
            .iter()
            .map(|&id| load(id))
            .collect::<Result<Vec<_>, _>>()?;
        let reduced = condense(load(self.master)?, &loads)?;
        let v = *velocity
            .get(&self.master)
            .ok_or("missing rigid master velocity")?;
        let rotation = rotate(
            self.rotor,
            [v[3], v[4], v[5]],
            [reduced.force[3], reduced.force[4], reduced.force[5]],
            old_dt,
        )?;
        let master_acceleration = std::array::from_fn(|i| {
            if i < 3 {
                reduced.force[i] / self.mass
            } else {
                rotation.acceleration[i - 3]
            }
        });
        let dt12 = 0.5 * (old_dt + new_dt);
        let mut acceleration = std::collections::BTreeMap::new();
        acceleration.insert(self.master, master_acceleration);
        for (&id, l) in self.members.iter().zip(loads) {
            let a = member(
                l.offset,
                *velocity.get(&id).ok_or("missing rigid member velocity")?,
                v,
                master_acceleration,
                dt12,
                new_dt,
            )?;
            acceleration.insert(id, a);
        }
        if master_acceleration.iter().any(|v| !v.is_finite()) {
            return Err("overflowing rigid plate acceleration".into());
        }
        Ok(PlateStep {
            rotor: rotation.rotor,
            acceleration,
            force: reduced.force,
            stiffness: reduced.stiffness,
        })
    }
}
