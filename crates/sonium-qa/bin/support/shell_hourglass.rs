//! Original CHVIS3 incremental hourglass forces shared by shell parity drivers.

// Rust guideline compliant 2026-02-21
use sonium_fem::physics::solid::shell::crash::Q4CrashGeom;

#[derive(Debug, Clone, Default)]
pub struct Hourglass {
    force: [f64; 3],
    previous_viscous_power: f64,
    viscous_work: f64,
}

pub struct Response {
    pub forces: [f64; 24],
}

/// Geometry and actual drift used to integrate elastic modal-force history.
#[derive(Debug)]
pub struct ElasticStep<'a> {
    pub geometry: &'a Q4CrashGeom,
    pub velocity: &'a [f64; 24],
    pub stiffness: [f64; 3],
}

impl Hourglass {
    /// Returns accumulated nonnegative work of the quadratic viscous modes.
    pub fn viscous_work(&self) -> f64 {
        self.viscous_work
    }
    /// Advances modal forces with the current stiffness and original quadratic damping.
    ///
    /// The constitutive history is force, not displacement: CHVIS3 updates
    /// HOUR(1:3) by the current HH1/HH2 times modal velocity. Revaluing previous
    /// displacement with a new geometry-dependent stiffness changes that law.
    pub fn advance(
        &mut self,
        geometry: &Q4CrashGeom,
        velocity: &[f64; 24],
        dt: f64,
        stiffness: [f64; 3],
        quadratic: [f64; 5],
    ) -> Response {
        self.advance_with_work(geometry, velocity, dt, stiffness, quadratic)
            .0
    }

    /// Advance unchanged modal forces and integrate physical elastic/viscous work.
    ///
    /// Elastic work uses the mean old/new modal force over the completed
    /// displacement. Quadratic damping uses its instantaneous positive power.
    pub fn advance_with_work(
        &mut self,
        geometry: &Q4CrashGeom,
        velocity: &[f64; 24],
        dt: f64,
        stiffness: [f64; 3],
        quadratic: [f64; 5],
    ) -> (Response, f64) {
        self.advance_with_velocity_epoch(
            geometry,
            velocity,
            None,
            dt,
            ElasticStep {
                geometry,
                velocity,
                stiffness,
            },
            quadratic,
        )
    }

    /// Evaluates quadratic damping with a predicted current-time velocity.
    ///
    /// Elastic history still uses the completed physical drift velocity.
    /// Viscous work integrates the nonnegative current-time modal power with
    /// the trapezoidal rule. Seed with dt=0 if initial viscous power is nonzero.
    pub fn advance_with_centered_damping(
        &mut self,
        geometry: &Q4CrashGeom,
        drift_velocity: &[f64; 24],
        damping_velocity: &[f64; 24],
        dt: f64,
        stiffness: [f64; 3],
        quadratic: [f64; 5],
    ) -> (Response, f64) {
        self.advance_with_velocity_epoch(
            geometry,
            drift_velocity,
            Some(damping_velocity),
            dt,
            ElasticStep {
                geometry,
                velocity: drift_velocity,
                stiffness,
            },
            quadratic,
        )
    }

    /// Integrates elastic modal history using a selected drift quadrature.
    ///
    /// The force pattern and damping use current geometry. Elastic force
    /// history remains incremental; its geometry, actual drift velocity and
    /// stiffness may be evaluated at the completed interval's midpoint.
    pub fn advance_with_history(
        &mut self,
        geometry: &Q4CrashGeom,
        drift_velocity: &[f64; 24],
        dt: f64,
        elastic: ElasticStep<'_>,
        quadratic: [f64; 5],
        damping_velocity: Option<&[f64; 24]>,
    ) -> (Response, f64) {
        self.advance_with_velocity_epoch(
            geometry,
            drift_velocity,
            damping_velocity,
            dt,
            elastic,
            quadratic,
        )
    }

    fn advance_with_velocity_epoch(
        &mut self,
        geometry: &Q4CrashGeom,
        velocity: &[f64; 24],
        damping_velocity: Option<&[f64; 24]>,
        dt: f64,
        elastic: ElasticStep<'_>,
        quadratic: [f64; 5],
    ) -> (Response, f64) {
        let mut physical_work = 0.;
        let mut forces = [0.; 24];
        let mut viscous_power = 0.;
        for component in 0..5 {
            let pattern = if component < 3 {
                geometry.gamma
            } else {
                [1., -1., 1., -1.]
            };
            let speed: f64 = (0..4)
                .map(|n| pattern[n] * velocity[6 * n + component])
                .sum();
            let damping_speed = damping_velocity.map_or(speed, |v| {
                (0..4).map(|n| pattern[n] * v[6 * n + component]).sum()
            });
            let mut force = quadratic[component] * damping_speed.abs() * damping_speed;
            if damping_velocity.is_some() {
                viscous_power += force * damping_speed;
            } else {
                // Preserve the original source-epoch operation order exactly.
                physical_work += dt * force * speed;
                self.viscous_work += dt * force * speed;
            }
            if component < 3 {
                let history_speed = if std::ptr::eq(geometry, elastic.geometry)
                    && std::ptr::eq(velocity, elastic.velocity)
                {
                    speed
                } else {
                    (0..4)
                        .map(|n| elastic.geometry.gamma[n] * elastic.velocity[6 * n + component])
                        .sum()
                };
                let old = self.force[component];
                self.force[component] += elastic.stiffness[component] * history_speed * dt;
                physical_work += 0.5 * (old + self.force[component]) * history_speed * dt;
                force += self.force[component];
            }
            for n in 0..4 {
                forces[6 * n + component] = pattern[n] * force;
            }
        }
        if damping_velocity.is_some() {
            let dissipated = 0.5 * dt * (self.previous_viscous_power + viscous_power);
            physical_work += dissipated;
            self.viscous_work += dissipated;
            self.previous_viscous_power = viscous_power;
        }
        (Response { forces }, physical_work)
    }
}

/// Computes quadratic rotational damping from the original shell parameters.
///
/// CHVIS3 forms R1=rho*100/4, A5=HELAS*Hr*R1*0.072169,
/// then H3Q=A5*thickness^2*area. HELAS is the original default 0.5.
pub fn rotational_quadratic(rho: f64, hr: f64, thickness: f64, area: f64) -> f64 {
    rho * 100. * 0.5 * hr * thickness * thickness * area * 0.072169 / 4.
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn midpoint_elastic_geometry_restores_second_order_incremental_force_history() {
        // Square side exp(-t/2) gives the bending stiffness K(t)=exp(t),
        // up to a fixed material factor. Unit modal drift then gives
        // F'=K(t), F=exp(t)-1 and work=exp(t)-1-t. Force remains history.
        fn geometry(time: f64) -> Q4CrashGeom {
            let side = (-0.5 * time).exp();
            Q4CrashGeom::from_corners(
                [
                    [0., 0., 0.],
                    [side, 0., 0.],
                    [side, side, 0.],
                    [0., side, 0.],
                ],
                1.,
            )
            .unwrap()
        }
        fn error(dt: f64, midpoint: bool) -> (f64, f64) {
            let mut state = Hourglass::default();
            let mut work = 0.;
            let (mut force_error, mut work_error) = (0_f64, 0_f64);
            let mut final_force = 0.;
            for step in 1..=(1. / dt).round() as usize {
                let t = step as f64 * dt;
                let current = geometry(t);
                let history = geometry(t - 0.5 * dt);
                let mut drift = [0.; 24];
                let mut history_drift = [0.; 24];
                for n in 0..4 {
                    drift[6 * n + 2] = current.gamma[n] / 4.;
                    history_drift[6 * n + 2] = history.gamma[n] / 4.;
                }
                let (response, increment) = if midpoint {
                    state.advance_with_history(
                        &current,
                        &drift,
                        dt,
                        ElasticStep {
                            geometry: &history,
                            velocity: &history_drift,
                            stiffness: [0., 0., (t - 0.5 * dt).exp()],
                        },
                        [0.; 5],
                        None,
                    )
                } else {
                    state.advance_with_work(&current, &drift, dt, [0., 0., t.exp()], [0.; 5])
                };
                work += increment;
                final_force = response.forces[2] / current.gamma[0];
                force_error = force_error.max((final_force - (t.exp() - 1.)).abs());
                work_error = work_error.max((work - (t.exp() - 1. - t)).abs());
            }
            assert!(
                (final_force - 1_f64.exp()).abs() > 0.5,
                "must not revalue accumulated displacement with current stiffness"
            );
            (force_error, work_error)
        }
        let endpoint = [0.05, 0.025, 0.0125].map(|dt| error(dt, false));
        let midpoint = [0.05, 0.025, 0.0125].map(|dt| error(dt, true));
        println!(
            "HOURGLASS_HISTORY_ORDER: {}",
            serde_json::json!({"verified":false,
            "scope":"closed-form variable-geometry incremental force-history quadrature control",
            "timesteps":[0.05,0.025,0.0125],"endpoint_force_errors":endpoint.map(|e|e.0),
            "endpoint_work_errors":endpoint.map(|e|e.1),"midpoint_force_errors":midpoint.map(|e|e.0),
            "midpoint_work_errors":midpoint.map(|e|e.1)})
        );
        for pair in midpoint.windows(2) {
            assert!(pair[0].0 / pair[1].0 > 3.5);
            assert!(pair[0].1 / pair[1].1 > 3.5);
        }
        assert!(endpoint[1].0 / endpoint[2].0 < 2.5);
    }

    #[test]
    fn midpoint_history_forces_use_current_configuration_pattern() {
        let current =
            Q4CrashGeom::from_corners([[0., 0., 0.], [2., 0., 0.], [3., 1., 0.], [0., 1., 0.]], 1.)
                .unwrap();
        let history =
            Q4CrashGeom::from_corners([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]], 1.)
                .unwrap();
        assert_ne!(current.gamma, history.gamma);
        let mut drift = [0.; 24];
        let norm = history.gamma.iter().map(|g| g * g).sum::<f64>();
        for n in 0..4 {
            drift[6 * n + 2] = history.gamma[n] / norm;
        }
        let (response, work) = Hourglass::default().advance_with_history(
            &current,
            &[0.; 24],
            0.1,
            ElasticStep {
                geometry: &history,
                velocity: &drift,
                stiffness: [0., 0., 2.],
            },
            [0.; 5],
            None,
        );
        for n in 0..4 {
            assert!((response.forces[6 * n + 2] - 0.2 * current.gamma[n]).abs() < 1e-14);
        }
        assert!((work - 0.01).abs() < 1e-14);
    }

    #[test]
    fn centered_damping_preserves_elastic_history_from_actual_drift() {
        let g =
            Q4CrashGeom::from_corners([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]], 1.)
                .unwrap();
        let mut original = Hourglass::default();
        let mut centered = Hourglass::default();
        for speed in [0.1, 0.2, -0.3, -0.1] {
            let mut drift = [0.; 24];
            let mut predicted = [0.; 24];
            for (n, sign) in [1., -1., 1., -1.].into_iter().enumerate() {
                drift[6 * n] = sign * speed;
                predicted[6 * n] = sign * (speed + 0.4);
            }
            let (a, aw) = original.advance_with_work(&g, &drift, 0.1, [2.; 3], [0.; 5]);
            let (b, bw) = centered
                .advance_with_centered_damping(&g, &drift, &predicted, 0.1, [2.; 3], [0.; 5]);
            assert_eq!(a.forces, b.forces);
            assert_eq!(aw, bw);
            assert_eq!(original.force, centered.force);
        }
    }

    #[test]
    fn predicted_quadratic_mode_and_positive_dissipation_converge_at_second_order() {
        // Four unit rotary inertias, v_i=gamma_i*u/4 and q=1/4 give
        // u'=-u^2. Exact u=1/(1+t), angle=ln(1+t), kinetic energy=u^2/8.
        fn error(dt: f64, predict: bool) -> (f64, f64) {
            let g = Q4CrashGeom::from_corners(
                [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
                1.,
            )
            .unwrap();
            let mut state = Hourglass::default();
            let (mut stored, mut previous_a, mut angle, mut work) = (1., 0., 0., 0.);
            let mut worst = 0_f64;
            let mut energy_error = 0_f64;
            let steps = (1. / dt).round() as usize;
            for step in 0..=steps {
                let time = step as f64 * dt;
                let elapsed = if step == 0 { 0. } else { dt };
                let current = if predict {
                    stored + 0.5 * elapsed * previous_a
                } else {
                    stored
                };
                let mut drift = [0.; 24];
                let mut damping = [0.; 24];
                for (n, sign) in [1., -1., 1., -1.].into_iter().enumerate() {
                    drift[6 * n + 3] = sign * stored / 4.;
                    damping[6 * n + 3] = sign * current / 4.;
                }
                let (response, dissipated) = if predict {
                    state.advance_with_centered_damping(
                        &g,
                        &drift,
                        &damping,
                        elapsed,
                        [0.; 3],
                        [0., 0., 0., 0.25, 0.],
                    )
                } else {
                    state.advance_with_work(&g, &drift, elapsed, [0.; 3], [0., 0., 0., 0.25, 0.])
                };
                assert!(dissipated >= 0.);
                work += dissipated;
                let acceleration = -4. * response.forces[3];
                let observed = stored + 0.5 * elapsed * acceleration;
                let exact = 1. / (1. + time);
                worst = worst
                    .max((observed - exact).abs())
                    .max((angle - (1. + time).ln()).abs());
                energy_error = energy_error.max((work - (1. - exact * exact) / 8.).abs());
                if step == steps {
                    break;
                }
                stored += 0.5 * (dt + elapsed) * acceleration;
                angle += dt * stored;
                previous_a = acceleration;
            }
            (worst, energy_error)
        }
        let lagged = [0.05, 0.025, 0.0125].map(|dt| error(dt, false).0);
        let predicted = [0.05, 0.025, 0.0125].map(|dt| error(dt, true));
        println!(
            "HOURGLASS_PREDICTOR_ORDER: {}",
            serde_json::json!({"verified":false,
            "scope":"closed-form quadratic rotary-mode timing and positive-dissipation control",
            "timesteps":[0.05,0.025,0.0125],"lagged_motion_errors":lagged,
            "predicted_motion_errors":predicted.map(|x|x.0),"predicted_dissipation_errors":predicted.map(|x|x.1)})
        );
        assert!(lagged[1] / lagged[2] < 2.5, "lagged {lagged:?}");
        for pair in predicted.windows(2) {
            assert!(pair[0].0 / pair[1].0 > 3.5, "motion {predicted:?}");
            assert!(pair[0].1 / pair[1].1 > 3.5, "dissipation {predicted:?}");
        }
    }

    #[test]
    fn original_rotational_mode_has_expected_moment_and_dissipation() {
        let g =
            Q4CrashGeom::from_corners([[0., 0., 0.], [2., 0., 0.], [2., 2., 0.], [0., 2., 0.]], 3.)
                .unwrap();
        let coefficient = rotational_quadratic(2., 0.01, 3., g.area);
        assert!((coefficient - 0.649521).abs() < 1e-14);
        let mut velocity = [0.; 24];
        for (n, sign) in [1., -1., 1., -1.].into_iter().enumerate() {
            velocity[6 * n + 3] = 0.5 * sign;
        }
        let response = Hourglass::default().advance(
            &g,
            &velocity,
            0.1,
            [0.; 3],
            [0., 0., 0., coefficient, coefficient],
        );
        assert!((response.forces[3] - 2.598084).abs() < 1e-13);
        let work: f64 = response
            .forces
            .iter()
            .zip(velocity)
            .map(|(f, v)| 0.1 * f * v)
            .sum();
        assert!((work - 0.5196168).abs() < 1e-13);
    }

    #[test]
    fn closed_hourglass_cycle_recovers_elastic_work_and_retains_only_dissipation() {
        let g =
            Q4CrashGeom::from_corners([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]], 1.)
                .unwrap();
        for damping in [0., 0.3] {
            let mut state = Hourglass::default();
            let mut work = 0.;
            for sign in [1., -1.] {
                let mut velocity = [0.; 24];
                for node in 0..4 {
                    velocity[6 * node + 2] = sign * g.gamma[node] / 4.;
                }
                let (response, increment) = state.advance_with_work(
                    &g,
                    &velocity,
                    0.25,
                    [0., 0., 2.],
                    [0., 0., damping, 0., 0.],
                );
                assert!(
                    (response.forces[2] - (if sign > 0. { 0.5 + damping } else { -damping })).abs()
                        < 1e-14
                );
                work += increment;
            }
            assert!((work - 0.5 * damping).abs() < 1e-14);
        }
    }

    #[test]
    fn changing_stiffness_preserves_prior_modal_force() {
        let g =
            Q4CrashGeom::from_corners([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]], 1.)
                .unwrap();
        let mut velocity = [0.; 24];
        for (n, sign) in [1., -1., 1., -1.].into_iter().enumerate() {
            velocity[6 * n + 2] = sign / 4.;
        }
        let mut state = Hourglass::default();
        let first = state.advance(&g, &velocity, 0.1, [0., 0., 2.], [0.; 5]);
        let second = state.advance(&g, &velocity, 0.1, [0., 0., 4.], [0.; 5]);
        assert!((first.forces[2] - 0.2).abs() < 1e-14);
        assert!((second.forces[2] - 0.6).abs() < 1e-14);
        let rest = state.advance(&g, &[0.; 24], 0.1, [0., 0., 8.], [0.; 5]);
        assert!((rest.forces[2] - 0.6).abs() < 1e-14);
    }
}
