//! Original CHVIS3 incremental hourglass forces shared by shell parity drivers.

// Rust guideline compliant 2026-02-21
use sonium_fem::physics::solid::shell::crash::Q4CrashGeom;

#[derive(Debug, Clone, Default)]
pub struct Hourglass {
    force: [f64; 3],
}

pub struct Response {
    pub forces: [f64; 24],
}

impl Hourglass {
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
        let mut forces = [0.; 24];
        for component in 0..5 {
            let pattern = if component < 3 {
                geometry.gamma
            } else {
                [1., -1., 1., -1.]
            };
            let speed: f64 = (0..4)
                .map(|n| pattern[n] * velocity[6 * n + component])
                .sum();
            let mut force = quadratic[component] * speed.abs() * speed;
            if component < 3 {
                self.force[component] += stiffness[component] * speed * dt;
                force += self.force[component];
            }
            for n in 0..4 {
                forces[6 * n + component] = pattern[n] * force;
            }
        }
        Response { forces }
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
