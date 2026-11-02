//! Complete QBAT transient development path for the original twisted beams.

// Rust guideline compliant 2026-02-21
#[expect(
    dead_code,
    reason = "Shared kernel also supplies exports for the separate operator oracle example."
)]
#[path = "qbat_geometry.rs"]
mod kernel;

use super::{END, Model, NU, RHO, Sample, THICKNESS, YOUNG, add};

// /PROP DN=0 selects this effective QBAT default in CNCOEF3 (IHBE=11).
const NUMERICAL_DAMPING: f64 = 0.001;

fn stress_increment(strain: [f64; 8]) -> [f64; 8] {
    let normal = YOUNG / (1. - NU * NU);
    let coupling = NU * normal;
    let shear = YOUNG / (2. * (1. + NU));
    [
        normal * strain[0] + coupling * strain[1],
        coupling * strain[0] + normal * strain[1],
        shear * strain[2],
        0.833 * shear * strain[3],
        0.833 * shear * strain[4],
        normal * strain[5] + coupling * strain[6],
        coupling * strain[5] + normal * strain[6],
        shear * strain[7],
    ]
}

impl Model {
    /// Integrate all original QBAT shells with independent Gauss material states.
    ///
    /// # Errors
    /// Rejects invalid intervals, degenerate evolved geometry or nonfinite dynamics.
    pub fn solve(&self, dt: f64, output_interval: f64) -> Result<Vec<Sample>, String> {
        if !dt.is_finite() || dt <= 0. || !output_interval.is_finite() || output_interval < dt {
            return Err("invalid QBAT integration intervals".into());
        }
        let steps = (END / dt).round() as usize;
        let stride = (output_interval / dt).round() as usize;
        if steps == 0
            || (steps as f64 * dt - END).abs() > 1e-13
            || (stride as f64 * dt - output_interval).abs() > 1e-13
        {
            return Err("intervals must divide original duration and output period".into());
        }
        let n = self.mass.len();
        let mut q = vec![0.; n];
        let mut q_before = vec![0.; n];
        let mut velocity = vec![0.; n];
        let mut q_correction = vec![0.; n];
        let mut v_correction = vec![0.; n];
        let mut force = vec![0.; n];
        let mut states = vec![[[0.; 8]; 4]; self.dofs.len()];
        let mut state_correction = states.clone();
        let mut work = 0.;
        let mut work_correction = 0.;
        let mut internal = 0.;
        let mut internal_correction = 0.;
        let mut dissipation = 0.;
        let mut dissipation_correction = 0.;
        let mut reported_numerical_work = 0.;
        let mut reported_numerical_correction = 0.;
        let mut samples = Vec::new();
        for step in 0..=steps {
            if step % stride == 0 || step == steps {
                let centered: Vec<_> = (0..n)
                    .map(|i| {
                        if step == 0 || self.fixed[i] {
                            velocity[i]
                        } else {
                            velocity[i] + 0.5 * dt * (self.load[i] - force[i]) / self.mass[i]
                        }
                    })
                    .collect();
                let kinetic = (0..n)
                    .filter(|i| i % 6 < 3)
                    .map(|i| 0.5 * self.mass[i] * centered[i].powi(2))
                    .sum::<f64>();
                let rotation = (0..n)
                    .filter(|i| i % 6 >= 3)
                    .map(|i| 0.5 * self.mass[i] * centered[i].powi(2))
                    .sum::<f64>();
                samples.push(Sample {
                    time: step as f64 * dt,
                    ids: self.ids.clone(),
                    displacement: q.clone(),
                    velocity: centered.clone(),
                    internal: internal + reported_numerical_work,
                    numerical_dissipation: dissipation,
                    material_work: internal,
                    reported_numerical_work,
                    kinetic,
                    rotation,
                    external_work: work,
                    mass: self.mass.iter().step_by(6).sum(),
                    momentum: std::array::from_fn(|d| {
                        (0..self.ids.len())
                            .map(|j| self.mass[6 * j + d] * centered[6 * j + d])
                            .sum()
                    }),
                    work_residual: internal + kinetic + rotation + dissipation - work,
                });
            }
            if step == steps {
                break;
            }
            q_before.copy_from_slice(&q);
            let kick = if step == 0 { 0.5 * dt } else { dt };
            for i in 0..n {
                if self.fixed[i] {
                    continue;
                }
                add(
                    &mut velocity[i],
                    &mut v_correction[i],
                    kick * (self.load[i] - force[i]) / self.mass[i],
                );
                add(&mut q[i], &mut q_correction[i], dt * velocity[i]);
                add(
                    &mut work,
                    &mut work_correction,
                    self.load[i] * dt * velocity[i],
                );
            }
            force.fill(0.);
            for (element, dofs) in self.dofs.iter().enumerate() {
                let midpoint = std::array::from_fn(|node| {
                    std::array::from_fn(|axis| {
                        self.reference_corners[element][node][axis]
                            + 0.5 * (q_before[dofs[node * 6 + axis]] + q[dofs[node * 6 + axis]])
                    })
                });
                let endpoint = std::array::from_fn(|node| {
                    std::array::from_fn(|axis| {
                        self.reference_corners[element][node][axis] + q[dofs[node * 6 + axis]]
                    })
                });
                let geometry = kernel::Geometry::from_corners(midpoint)?;
                let v = std::array::from_fn(|node| {
                    std::array::from_fn(|axis| velocity[dofs[node * 6 + axis]])
                });
                let angular = std::array::from_fn(|node| {
                    std::array::from_fn(|axis| velocity[dofs[node * 6 + 3 + axis]])
                });
                for gauss in 0..4 {
                    let rate = geometry.strain_rates(gauss, v, angular)?;
                    let increment = rate.map(|rate| rate * dt);
                    let change = stress_increment(increment);
                    let old = states[element][gauss];
                    for component in 0..8 {
                        add(
                            &mut states[element][gauss][component],
                            &mut state_correction[element][gauss][component],
                            change[component],
                        );
                    }
                    // Independent constitutive work, with the same separate
                    // constant membrane shear quadrature as force assembly.
                    let weights = geometry.work_weights(gauss, THICKNESS)?;
                    let material_work = (0..8)
                        .map(|i| {
                            weights[i] * 0.5 * (old[i] + states[element][gauss][i]) * increment[i]
                        })
                        .sum();
                    add(&mut internal, &mut internal_correction, material_work);
                    let viscous = geometry.numerical_stress(
                        gauss,
                        rate,
                        RHO,
                        (YOUNG / RHO).sqrt(),
                        NU,
                        NUMERICAL_DAMPING,
                    )?;
                    let lost_work = (0..8).map(|i| weights[i] * viscous[i] * increment[i]).sum();
                    add(&mut dissipation, &mut dissipation_correction, lost_work);
                    // MULAWGLC's energy report includes half the previous
                    // numerical normal stress; CBAENERS includes the complete
                    // constant membrane shear contribution. These reporting
                    // terms never enter physical material memory or closure.
                    let reported_work = 0.5
                        * (weights[0] * viscous[0] * increment[0]
                            + weights[1] * viscous[1] * increment[1])
                        + weights[2] * viscous[2] * increment[2];
                    add(
                        &mut reported_numerical_work,
                        &mut reported_numerical_correction,
                        reported_work,
                    );
                }
                let endpoint_geometry = kernel::Geometry::from_corners(endpoint)?;
                let mut force_stress = states[element];
                for (gauss, stress) in force_stress.iter_mut().enumerate() {
                    let rate = endpoint_geometry.strain_rates(gauss, v, angular)?;
                    let viscous = endpoint_geometry.numerical_stress(
                        gauss,
                        rate,
                        RHO,
                        (YOUNG / RHO).sqrt(),
                        NU,
                        NUMERICAL_DAMPING,
                    )?;
                    for i in 0..8 {
                        stress[i] += viscous[i];
                    }
                }
                let local_force = endpoint_geometry.internal_force(force_stress, THICKNESS)?;
                for i in 0..24 {
                    force[dofs[i]] += local_force[i];
                }
            }
            if !q
                .iter()
                .chain(&velocity)
                .chain(&force)
                .all(|x| x.is_finite())
                || !internal.is_finite()
            {
                return Err(format!("nonfinite QBAT state at step {step}"));
            }
        }
        Ok(samples)
    }
}
