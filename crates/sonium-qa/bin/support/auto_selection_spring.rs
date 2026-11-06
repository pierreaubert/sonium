//! Original six-component SPR_BEAM deformation, isotropic response, and failure.
//!
//! Physical curves and stiffnesses come from the hash-admitted original model.
//! Frames and velocities are current native kinematics. Frame construction,
//! force assembly, and the coupled trajectory remain separate. R4DEF3 evaluates
//! all component forces before its uniaxial maximum criterion deactivates the
//! whole element. Assembly retains those current forces; the next constitutive
//! update applies the inactive flag.

// Rust guideline compliant 2026-10-09
use super::model::Model;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub(crate) struct State {
    pub(crate) active: f64,
    pub(crate) energy: f64,
    pub(crate) displacement: [f64; 6],
    pub(crate) force: [f64; 6],
    pub(crate) elastic_force: [f64; 6],
    pub(crate) plastic: [f64; 6],
    pub(crate) negative_plastic: [f64; 6],
    pub(crate) work: [f64; 6],
    pub(crate) criterion: f64,
    pub(crate) reference: [f64; 3],
}
impl State {
    /// Initializes a stress-free original spring from its physical length.
    ///
    /// # Errors
    /// Rejects nonfinite or nonpositive original separation.
    pub(crate) fn virgin(length: f64) -> Result<Self, String> {
        if !length.is_finite() || length <= 0. {
            return Err("invalid original spring length".into());
        }
        Ok(Self {
            active: 1.,
            energy: 0.,
            displacement: [0.; 6],
            force: [0.; 6],
            elastic_force: [0.; 6],
            plastic: [0.; 6],
            negative_plastic: [0.; 6],
            work: [0.; 6],
            criterion: 0.,
            reference: [length, 0., 0.],
        })
    }
    fn finite(&self) -> bool {
        [self.active, self.energy, self.criterion]
            .iter()
            .chain(&self.displacement)
            .chain(&self.force)
            .chain(&self.elastic_force)
            .chain(&self.plastic)
            .chain(&self.negative_plastic)
            .chain(&self.work)
            .chain(&self.reference)
            .all(|v| v.is_finite())
            && [0., 1.].contains(&self.active)
            && self.reference[0] > 0.
            && self.plastic.iter().all(|v| *v >= 0.)
    }
}
#[derive(Debug, Clone, Copy, serde::Deserialize)]
pub(crate) struct Increment {
    /// Half-step local axes X, Y, Z in global coordinates.
    pub(crate) half_frame: [[f64; 3]; 3],
    pub(crate) angular: [[f64; 3]; 2],
    pub(crate) velocity: [[f64; 3]; 2],
    pub(crate) length: f64,
    pub(crate) half_length: f64,
    pub(crate) dt: f64,
}
#[derive(Debug, Clone)]
pub(crate) struct Law {
    stiffness: [f64; 6],
    curves: [Vec<[f64; 2]>; 3],
    lower: [f64; 6],
    upper: [f64; 6],
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn envelope(points: &[[f64; 2]], x: f64) -> f64 {
    let i = points
        .partition_point(|p| p[0] <= x)
        .saturating_sub(1)
        .min(points.len() - 2);
    let [x0, y0] = points[i];
    let [x1, y1] = points[i + 1];
    y0 + (x - x0) * ((y1 - y0) / (x1 - x0))
}
impl Law {
    /// Admits the original independent H1 components and displacement failure.
    ///
    /// # Errors
    /// Rejects unsupported spring controls or changed physical model properties.
    pub(crate) fn original(model: &Model) -> Result<Self, String> {
        let p = &model.spring_property;
        if p.len() != 26 || p[0] != [2e-7, 2e-6, 0., 0., 0., 0., 0., 0.] {
            return Err("unsupported original spring header".into());
        }
        let mut stiffness = [0.; 6];
        for (i, k) in stiffness.iter_mut().enumerate() {
            let base = 1 + 3 * i;
            let curve = [2., 3., 3., 0., 0., 0.][i];
            let limits = if i == 0 { [0.5, 0.5] } else { [0., 0.] };
            if p[base].len() != 5
                || p[base][1..] != [0.; 4]
                || p[base + 1] != [curve, 1., 0., 0., limits[0], limits[1]]
                || p[base + 2] != [0., 0.]
                || p[base][0] <= 0.
            {
                return Err("unsupported original six-component spring law".into());
            }
            *k = p[base][0];
        }
        // Starter preserves the positive compression limit in this exact deck.
        // Zero limits on other components become the source's +/-1e30 defaults.
        Ok(Self {
            stiffness,
            curves: [
                model.functions[&2].clone(),
                model.functions[&3].clone(),
                model.functions[&3].clone(),
            ],
            lower: [0.5, -1e30, -1e30, -1e30, -1e30, -1e30],
            upper: [0.5, 1e30, 1e30, 1e30, 1e30, 1e30],
        })
    }
    /// Advances the original finite-displacement branch without mutating input state.
    ///
    /// # Errors
    /// Rejects nonfinite state/kinematics or degenerate current geometry.
    pub(crate) fn advance(&self, old: &State, input: Increment) -> Result<State, String> {
        if !old.finite()
            || input
                .half_frame
                .iter()
                .flatten()
                .chain(input.angular.iter().flatten())
                .chain(input.velocity.iter().flatten())
                .chain([input.length, input.half_length, input.dt].iter())
                .any(|v| !v.is_finite())
            || input.length <= 0.
            || input.half_length <= 0.
            || input.dt < 0.
        {
            return Err("invalid original spring increment".into());
        }
        let mut next = old.clone();
        let dv = std::array::from_fn(|i| input.velocity[1][i] - input.velocity[0][i]);
        let sum = std::array::from_fn(|i| input.angular[1][i] + input.angular[0][i]);
        let half_dt = 0.5 * input.dt;
        let ep_y = dot(dv, input.half_frame[1]) * half_dt;
        let ep_z = dot(dv, input.half_frame[2]) * half_dt;
        let ry = half_dt * dot(sum, input.half_frame[1])
            + 2. * (ep_z / input.half_length.max(1e-30)).atan();
        let rz = half_dt * dot(sum, input.half_frame[2])
            - 2. * (ep_y / input.half_length.max(1e-30)).atan();
        next.displacement[0] = input.length - old.reference[0];
        next.displacement[1] = old.displacement[1] - rz * input.half_length;
        next.displacement[2] = old.displacement[2] + ry * input.half_length;
        let dr = std::array::from_fn(|i| (input.angular[1][i] - input.angular[0][i]) * input.dt);
        for (i, axis) in input.half_frame.iter().enumerate() {
            next.displacement[3 + i] = old.displacement[3 + i] + dot(dr, *axis);
        }
        let mut criterion = 0_f64;
        for i in 0..6 {
            let delta = next.displacement[i] - old.displacement[i];
            let mut force = self.stiffness[i] * next.displacement[i];
            if i < 3 {
                force = old.elastic_force[i] + self.stiffness[i] * delta;
                let x = if force >= 0. {
                    old.plastic[i] + force / self.stiffness[i]
                } else {
                    -old.plastic[i] + force / self.stiffness[i]
                };
                let bound = envelope(&self.curves[i], x);
                if force >= 0. && force > bound {
                    next.plastic[i] += (force - bound) / self.stiffness[i];
                    force = bound;
                } else if force < 0. && force < bound {
                    next.plastic[i] += (bound - force) / self.stiffness[i];
                    force = bound;
                }
                next.elastic_force[i] = force;
            }
            next.force[i] = force * old.active;
            next.work[i] += delta * (next.force[i] + old.force[i]) * 0.5;
            if old.active == 1. {
                let limit = if next.displacement[i] > 0. {
                    self.upper[i]
                } else {
                    self.lower[i]
                };
                criterion = criterion.max(next.displacement[i] / limit);
            }
        }
        next.energy = next.work.iter().sum();
        next.criterion = if old.criterion < 1. {
            criterion.min(1.)
        } else {
            1.
        };
        if criterion >= 1. {
            next.active = 0.;
        }
        if !next.finite() {
            return Err("nonfinite original spring response".into());
        }
        Ok(next)
    }
}
