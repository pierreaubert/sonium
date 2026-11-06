//! Selected NPT1 MHVIS3 hourglass history, loads and source-reported work.
//!
//! Implements active IHBE4/ISMSTR11 shells without nodal timestep control or
//! mass scaling. Membrane/flexural elastic history and optional V-shape viscous
//! forces are retained. MHVIS3 sets every rotational hourglass moment to zero.

// Rust guideline compliant 2026-02-21

#[derive(Debug, Clone, Copy)]
pub(crate) struct Parameters {
    pub(crate) density: f64,
    /// Processed PM20 passed as YM, including the LAW19 Poisson denominator.
    pub(crate) young: f64,
    pub(crate) thickness: f64,
    pub(crate) sound_speed: f64,
    pub(crate) membrane_coefficient: f64,
    pub(crate) flexural_coefficient: f64,
    pub(crate) v_shape_coefficient: f64,
    pub(crate) hvisc: f64,
    pub(crate) helas: f64,
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) area: f64,
    pub(crate) coefficient: [f64; 4],
    pub(crate) hourglass: [f64; 2],
    pub(crate) velocity: [[f64; 4]; 3],
    pub(crate) dt: f64,
}
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct State {
    /// The source keeps five slots; the selected routine updates the first three.
    pub(crate) history: [f64; 5],
    /// Source right-endpoint force/velocity integral, not physical energy certification.
    pub(crate) reported_work: f64,
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Response {
    pub(crate) force: [[f64; 4]; 3],
    pub(crate) moment: [[f64; 4]; 2],
    pub(crate) increment_coefficient: [f64; 2],
    pub(crate) work_increment: f64,
    pub(crate) reported_work: f64,
}
impl State {
    /// Advances the selected MHVIS3 history and reports local hourglass loads.
    ///
    /// # Errors
    /// Rejects invalid parameters/geometry/state or overflowing forces/work.
    /// Failure leaves the committed history and reported work unchanged.
    pub(crate) fn update(&mut self, input: Input, p: Parameters) -> Result<Response, String> {
        if [p.density, p.young, p.thickness, p.sound_speed, input.area]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
            || [
                p.membrane_coefficient,
                p.flexural_coefficient,
                p.v_shape_coefficient,
                p.hvisc,
                p.helas,
                input.dt,
            ]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.)
            || input
                .coefficient
                .iter()
                .chain(&input.hourglass)
                .chain(input.velocity.iter().flatten())
                .chain(&self.history)
                .chain([&self.reported_work])
                .any(|v| !v.is_finite())
        {
            return Err("invalid selected MHVIS3 inputs".into());
        }
        let [px1, px2, py1, py2] = input.coefficient;
        let [vhx, vhy] = input.hourglass;
        let px1v = px1 * vhx;
        let px2v = px2 * vhx;
        let py1v = py1 * vhy;
        let py2v = py2 * vhy;
        let gamma = [
            1. - px1v - py1v,
            -1. - px2v - py2v,
            1. + px1v + py1v,
            -1. + px2v + py2v,
        ];
        let fac = 0.25 * p.density * p.thickness;
        let h4l = fac * (p.hvisc * p.v_shape_coefficient * input.area).sqrt();
        let h4q = (p.hvisc * p.v_shape_coefficient).sqrt() * h4l * 100.;
        let h4l = h4l * p.sound_speed;
        let fac = 0.25 * p.young * p.thickness * input.dt * p.helas;
        let h1 = p.membrane_coefficient * fac;
        let h2 = p.flexural_coefficient * fac;
        let mut history = self.history;
        let mut force = [[0.; 4]; 3];
        for axis in 0..3 {
            let v = input.velocity[axis];
            let mode = v[0] * gamma[0] + v[1] * gamma[1] + v[2] * gamma[2] + v[3] * gamma[3];
            history[axis] += mode * if axis == 2 { h2 } else { h1 };
            for node in 0..4 {
                force[axis][node] = history[axis] * gamma[node];
            }
        }
        let z = input.velocity[2];
        let mode = z[0] + z[1] - z[2] - z[3];
        let load = mode * (h4l + h4q * mode.abs());
        force[2][0] += load;
        force[2][1] += load;
        force[2][2] -= load;
        force[2][3] -= load;
        let mode = z[0] - z[1] - z[2] + z[3];
        let load = mode * (h4l + h4q * mode.abs());
        force[2][0] += load;
        force[2][1] -= load;
        force[2][2] -= load;
        force[2][3] += load;
        let [x, y, z] = input.velocity;
        let [fx, fy, fz] = force;
        let power = x[0] * fx[0]
            + x[1] * fx[1]
            + x[2] * fx[2]
            + x[3] * fx[3]
            + y[0] * fy[0]
            + y[1] * fy[1]
            + y[2] * fy[2]
            + y[3] * fy[3];
        let power = power + z[0] * fz[0] + z[1] * fz[1] + z[2] * fz[2] + z[3] * fz[3];
        let work_increment = input.dt * power;
        let reported_work = self.reported_work + work_increment;
        if history
            .iter()
            .chain(force.iter().flatten())
            .chain([&h1, &h2, &work_increment, &reported_work])
            .any(|v| !v.is_finite())
        {
            return Err("overflowing MHVIS3 history/load/work".into());
        }
        self.history = history;
        self.reported_work = reported_work;
        Ok(Response {
            force,
            moment: [[0.; 4]; 2],
            increment_coefficient: [h1, h2],
            work_increment,
            reported_work,
        })
    }
}
