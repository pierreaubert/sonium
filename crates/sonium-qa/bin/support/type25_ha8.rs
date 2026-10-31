//! Local HA8 assumed-strain operator with adaptive plastic Poisson coupling.
//!
//! Coordinates and velocities must use the same element-local frame. This is
//! the ICP=0/2 branch: normal terms retain all four corrected trilinear
//! modes; xy, xz, and yz shear retain modes (1,2), (1,3), and (2,3).
//! The modal construction corresponds to S8ZDERIC3/S8ZDERIM3, while force
//! projection is the transpose used by S8ZFINT3. The corotational increment
//! includes S8ZDEFO3's quadratic correction. Frame evolution, material updates,
//! and failure remain separate operations.

// Rust guideline compliant 2026-02-21
use sonium_fem::physics::solid::nonlinear_solid::{
    HEX_NODES, hex_jacobian, hex_quadrature, hex_shape_derivatives, physical_gradients,
};

/// One integration point's work-conjugate strain operator.
#[derive(Debug, Clone)]
pub struct Point {
    /// Current differential volume including the quadrature weight.
    pub volume: f64,
    /// Engineering-strain order xx, yy, zz, xy, yz, zx; then node and component.
    pub strain: [[[f64; 3]; 8]; 6],
}

/// Separate material-strain and assumed-volume updates for one HA8 point.
#[derive(Debug, Clone, Copy)]
pub struct Kinematics {
    pub strain_increment: [f64; 6],
    /// DSV before the source's large-volume-change safeguard.
    pub assumed_volume_increment: f64,
    /// Multiplier for stored volume; specific energy uses its reciprocal.
    pub volume_scale: f64,
}

/// Persistent reference-volume and energy state before the HA8 density stage.
#[derive(Debug, Clone, Copy)]
pub struct VolumeState {
    pub reference_volume: f64,
    pub density: f64,
    /// Energy per stored reference volume, not energy per unit mass.
    pub specific_energy: f64,
}

/// Active Lagrangian density-stage inputs to the material update.
#[derive(Debug, Clone, Copy)]
pub struct VolumeUpdate {
    pub reference_volume: f64,
    pub density: f64,
    pub volume_increment: f64,
    pub compression: f64,
    /// Integrated energy before the material law adds this cycle's work.
    pub total_energy: f64,
}

impl VolumeState {
    /// Applies assumed-volume correction followed by the active SRHO3 density update.
    ///
    /// This covers ISMSTR=2, JLAG=1, OFF in (0,1], with equal stored and
    /// response reference volumes. The current volume is the geometric Gauss
    /// volume. The material law must add work and divide total energy by the
    /// returned reference volume before storing the next specific energy.
    /// Deleted elements and switches to small strain use separate source paths.
    ///
    /// # Errors
    /// Rejects nonpositive/nonfinite volumes or densities, nonfinite energy,
    /// invalid assumed-volume scales, and overflow.
    pub fn advance(
        &self,
        initial_density: f64,
        current_volume: f64,
        kinematics: &Kinematics,
    ) -> Result<VolumeUpdate, &'static str> {
        if [
            self.reference_volume,
            self.density,
            initial_density,
            current_volume,
            kinematics.volume_scale,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.)
            || !self.specific_energy.is_finite()
        {
            return Err("invalid HA8 density input");
        }
        let reference_volume = self.reference_volume * kinematics.volume_scale;
        let ratio = reference_volume / current_volume;
        let update = VolumeUpdate {
            reference_volume,
            density: initial_density * ratio,
            volume_increment: current_volume - (initial_density / self.density) * reference_volume,
            compression: ratio - 1.,
            total_energy: (self.specific_energy / kinematics.volume_scale) * reference_volume,
        };
        if [update.reference_volume, update.density]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
            || [
                update.volume_increment,
                update.compression,
                update.total_energy,
            ]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err("HA8 density update overflow");
        }
        Ok(update)
    }
}

impl Point {
    /// Computes the original active large-displacement HA8 point kinematics.
    ///
    /// S8ZDEFO3 forms DSV from the normal assumed-strain cross terms before
    /// its quadratic correction. Its volume update and inverse specific-energy
    /// update preserve their product; DSV remains separately available to SRHO3.
    ///
    /// # Errors
    /// Rejects invalid increments/activity or a singular volume correction.
    pub fn kinematics(
        &self,
        velocity: &[[f64; 3]; 8],
        dt: f64,
        activity: f64,
    ) -> Result<Kinematics, &'static str> {
        if !activity.is_finite() || !(0. ..=1.).contains(&activity) {
            return Err("invalid HA8 activity");
        }
        let strain_increment = self.corotated_increment(velocity, dt)?;
        let cross_rate: f64 = (0..3)
            .map(|normal| {
                self.strain[normal]
                    .iter()
                    .zip(velocity)
                    .map(|(b, v)| {
                        (0..3)
                            .filter(|&i| i != normal)
                            .map(|i| b[i] * v[i])
                            .sum::<f64>()
                    })
                    .sum::<f64>()
            })
            .sum();
        let assumed_volume_increment = dt * cross_rate * activity;
        // Source TOL=ONE-EM20 rounds to one in double precision. Excessive
        // corrections are skipped for volume, but the original DSV is retained.
        let volume_scale = if assumed_volume_increment.abs() > 1. {
            1.
        } else {
            1. - assumed_volume_increment
        };
        if !assumed_volume_increment.is_finite() || volume_scale <= 0. {
            return Err("singular HA8 assumed-volume correction");
        }
        Ok(Kinematics {
            strain_increment,
            assumed_volume_increment,
            volume_scale,
        })
    }

    /// Evaluates the unsymmetric assumed local velocity gradient.
    pub fn velocity_gradient(&self, velocity: &[[f64; 3]; 8]) -> [[f64; 3]; 3] {
        let mut gradient = [[0.; 3]; 3];
        for (i, row) in gradient.iter_mut().enumerate() {
            row[i] = self.strain[i]
                .iter()
                .zip(velocity)
                .map(|(b, v)| b.iter().zip(v).map(|(x, y)| x * y).sum::<f64>())
                .sum();
        }
        for (row, i, j) in [(3, 0, 1), (4, 1, 2), (5, 2, 0)] {
            for (b, v) in self.strain[row].iter().zip(velocity) {
                gradient[i][j] += b[i] * v[i];
                gradient[j][i] += b[j] * v[j];
            }
        }
        gradient
    }

    /// Computes the large-displacement corotational engineering strain increment.
    ///
    /// S8ZDEFO3's JCVT!=0, ISCAU=0 branch subtracts half the quadratic
    /// displacement-gradient product from the symmetric increment. The caller
    /// supplies velocities and geometry in the current element-local frame;
    /// this operation does not transport stresses or update that frame.
    ///
    /// # Errors
    /// Rejects nonpositive/nonfinite timesteps or nonfinite velocities/results.
    pub fn corotated_increment(
        &self,
        velocity: &[[f64; 3]; 8],
        dt: f64,
    ) -> Result<[f64; 6], &'static str> {
        if !dt.is_finite() || dt <= 0. || velocity.iter().flatten().any(|v| !v.is_finite()) {
            return Err("invalid HA8 increment input");
        }
        let displacement_gradient = self
            .velocity_gradient(velocity)
            .map(|row| row.map(|v| dt * v));
        let tensor: [[f64; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                0.5 * (displacement_gradient[i][j] + displacement_gradient[j][i]
                    - (0..3)
                        .map(|k| displacement_gradient[k][i] * displacement_gradient[k][j])
                        .sum::<f64>())
            })
        });
        let increment = [
            tensor[0][0],
            tensor[1][1],
            tensor[2][2],
            2. * tensor[0][1],
            2. * tensor[1][2],
            2. * tensor[2][0],
        ];
        if increment.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite HA8 increment");
        }
        Ok(increment)
    }

    /// Evaluates the local engineering strain rate.
    pub fn rate(&self, velocity: &[[f64; 3]; 8]) -> [f64; 6] {
        self.strain.map(|row| {
            row.iter()
                .zip(velocity)
                .map(|(b, v)| b.iter().zip(v).map(|(x, y)| x * y).sum::<f64>())
                .sum()
        })
    }

    /// Adds internal resisting force using Cauchy stress in matching Voigt order.
    pub fn add_force(&self, stress: &[f64; 6], force: &mut [[f64; 3]; 8]) {
        for (row, &sigma) in self.strain.iter().zip(stress) {
            for (gradient, nodal) in row.iter().zip(force.iter_mut()) {
                for (g, f) in gradient.iter().zip(nodal) {
                    *f += self.volume * sigma * g;
                }
            }
        }
    }
}

/// Builds eight HA8 integration operators from current element-local coordinates.
///
/// # Errors
/// Rejects nonfinite coordinates or nonpositive centroid/Gauss Jacobians.
pub fn points(coordinates: &[[f64; 3]; 8]) -> Result<[Point; 8], &'static str> {
    points_with_poisson(coordinates, 0.)
}

/// Evaluates the source's plastic-strain-dependent assumed Poisson coefficient.
///
/// # Errors
/// Rejects nonfinite values, negative plastic strain, or invalid elastic constants.
pub fn effective_poisson(
    stress: [f64; 6],
    plastic_strain: f64,
    young: f64,
    poisson: f64,
) -> Result<f64, &'static str> {
    if stress.iter().any(|v| !v.is_finite())
        || !plastic_strain.is_finite()
        || plastic_strain < 0.
        || !young.is_finite()
        || young <= 0.
        || !poisson.is_finite()
        || !(-1. ..0.5).contains(&poisson)
    {
        return Err("invalid HA8 effective Poisson input");
    }
    if plastic_strain == 0. {
        return Ok(poisson);
    }
    let q_squared = 0.5
        * ((stress[0] - stress[1]).powi(2)
            + (stress[1] - stress[2]).powi(2)
            + (stress[0] - stress[2]).powi(2))
        + 3. * stress[3..].iter().map(|v| v * v).sum::<f64>();
    if !q_squared.is_finite() {
        return Err("nonfinite HA8 equivalent stress");
    }
    let fraction = plastic_strain / (q_squared.sqrt() / young + plastic_strain);
    Ok(poisson + (0.5 - poisson) * fraction)
}

/// Builds HA8 operators including the assumed normal-strain cross terms.
///
/// `poisson` is the effective coefficient supplied by S8ZSIGP3 for ICP=2,
/// rather than the elastic material constant once plastic flow begins.
///
/// # Errors
/// Rejects invalid geometry or coefficients outside (-1, .5].
pub fn points_with_poisson(
    coordinates: &[[f64; 3]; 8],
    poisson: f64,
) -> Result<[Point; 8], &'static str> {
    if !poisson.is_finite() || poisson <= -1. || poisson > 0.5 {
        return Err("invalid HA8 assumed Poisson coefficient");
    }
    if coordinates.iter().flatten().any(|v| !v.is_finite()) {
        return Err("nonfinite HA8 geometry");
    }
    let center_derivatives = hex_shape_derivatives(&[0.; 3]);
    let (_, determinant, inverse) = hex_jacobian(coordinates, &center_derivatives);
    if !determinant.is_finite() || determinant <= 0. {
        return Err("nonpositive HA8 centroid Jacobian");
    }
    let center = physical_gradients(&inverse, &center_derivatives);
    // Modes eta*zeta, xi*zeta, xi*eta, xi*eta*zeta. Removing
    // their linear-coordinate content makes the operator affine-complete.
    let modes: [[f64; 4]; 8] = HEX_NODES.map(|[r, s, t]| [s * t, r * t, r * s, r * s * t]);
    let coordinates_by_mode: [[f64; 3]; 4] = std::array::from_fn(|m| {
        std::array::from_fn(|i| {
            coordinates
                .iter()
                .zip(modes)
                .map(|(x, h)| x[i] * h[m])
                .sum()
        })
    });
    let gamma: [[f64; 4]; 8] = std::array::from_fn(|a| {
        std::array::from_fn(|m| {
            modes[a][m]
                - (0..3)
                    .map(|i| center[a][i] * coordinates_by_mode[m][i])
                    .sum::<f64>()
        })
    });
    let mut result = Vec::with_capacity(8);
    // Source IP = IR + ((IS-1) + (IT-1)*NPTS)*NPTR: r varies fastest.
    let quadrature = hex_quadrature();
    for index in 0..8 {
        let ([t, s, r], weight) = quadrature[index];
        let natural = [r, s, t];
        let derivatives = hex_shape_derivatives(&natural);
        let (_, jacobian, inverse) = hex_jacobian(coordinates, &derivatives);
        if !jacobian.is_finite() || jacobian <= 0. {
            return Err("nonpositive HA8 Gauss Jacobian");
        }
        let modal = physical_gradients(
            &inverse,
            &[
                [0., t, s],
                [t, 0., r],
                [s, r, 0.],
                [s * t, r * t, r * s],
                [0.; 3],
                [0.; 3],
                [0.; 3],
                [0.; 3],
            ],
        );
        let gradient = |a: usize, direction: usize, selected: &[usize]| {
            center[a][direction]
                + selected
                    .iter()
                    .map(|&m| gamma[a][m] * modal[m][direction] / 8.)
                    .sum::<f64>()
        };
        let mut strain = [[[0.; 3]; 8]; 6];
        for a in 0..8 {
            for (i, row) in strain.iter_mut().enumerate().take(3) {
                row[a][i] = gradient(a, i, &[0, 1, 2, 3]);
            }
            for (row, i, j, selected) in [(3, 0, 1, [0, 1]), (4, 1, 2, [1, 2]), (5, 2, 0, [0, 2])] {
                strain[row][a][i] = gradient(a, j, &selected);
                strain[row][a][j] = gradient(a, i, &selected);
            }
            // BXY enters normal yy through velocity x, and similarly for
            // the other five source cross terms. Mode 4 contributes to all.
            for (normal, component, main, coupled) in [
                (1, 0, 0, 2),
                (2, 0, 0, 1),
                (0, 1, 1, 2),
                (2, 1, 1, 0),
                (0, 2, 2, 1),
                (1, 2, 2, 0),
            ] {
                strain[normal][a][component] = -(poisson
                    * (gamma[a][main] * modal[main][component]
                        + gamma[a][3] * modal[3][component])
                    + poisson / (1. - poisson) * gamma[a][coupled] * modal[coupled][component])
                    / 8.;
            }
        }
        if strain.iter().flatten().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite HA8 assumed-strain operator");
        }
        result.push(Point {
            volume: weight * jacobian,
            strain,
        });
    }
    result.try_into().map_err(|_| "HA8 requires eight points")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn density_stage_matches_compiled_source() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../decks/type25_original/hexa8/ha8_density_reference.json"
        ))
        .unwrap();
        let records = fixture["records"].as_array().unwrap();
        assert_eq!(records.len(), 108);
        for record in records {
            let value = |name: &str| record[name].as_f64().unwrap();
            let state = VolumeState {
                reference_volume: value("reference"),
                density: value("old_density"),
                specific_energy: value("old_specific_energy"),
            };
            let kinematics = Kinematics {
                strain_increment: [0.; 6],
                assumed_volume_increment: 1. - value("scale"),
                volume_scale: value("scale"),
            };
            let update = state
                .advance(
                    value("initial_density"),
                    value("current_volume"),
                    &kinematics,
                )
                .unwrap();
            for (name, actual) in [
                ("density", update.density),
                ("volume_increment", update.volume_increment),
                ("total_energy", update.total_energy),
                ("reference_volume", update.reference_volume),
                ("response_reference_volume", update.reference_volume),
            ] {
                assert!(
                    (actual - value(name)).abs() < 1e-13,
                    "{name}: {actual} != {}",
                    value(name)
                );
            }
            if record["response"].as_u64().unwrap() == 1 {
                assert!((update.compression - value("compression")).abs() < 1e-14);
            }
            assert!(
                (update.total_energy - state.specific_energy * state.reference_volume).abs()
                    < 1e-13
            );
        }
    }

    #[test]
    fn kinematics_match_compiled_source_and_preserve_volume_energy_product() {
        let operators: serde_json::Value = serde_json::from_str(include_str!(
            "../../decks/type25_original/hexa8/ha8_operator_reference.json"
        ))
        .unwrap();
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../decks/type25_original/hexa8/ha8_kinematics_reference.json"
        ))
        .unwrap();
        let records = fixture["records"].as_array().unwrap();
        assert_eq!(records.len(), 128);
        for record in records {
            let index = record["operator_index"].as_u64().unwrap() as usize;
            let operator = &operators["records"][index];
            let coordinates = serde_json::from_value(operator["coordinates"].clone()).unwrap();
            let point = &points_with_poisson(&coordinates, operator["poisson"].as_f64().unwrap())
                .unwrap()[index % 8];
            let velocity = serde_json::from_value(record["velocity"].clone()).unwrap();
            let actual = point
                .kinematics(
                    &velocity,
                    record["dt"].as_f64().unwrap(),
                    record["activity"].as_f64().unwrap(),
                )
                .unwrap();
            for (i, value) in actual.strain_increment.iter().enumerate() {
                let expected = record["strain_increment"][i].as_f64().unwrap();
                assert!(
                    (value - expected).abs() < 1e-14,
                    "operator {index} strain {i}: {value} != {expected}"
                );
            }
            for (name, value) in [
                ("assumed_volume_increment", actual.assumed_volume_increment),
                ("updated_volume", point.volume * actual.volume_scale),
                (
                    "updated_response_volume",
                    point.volume * actual.volume_scale,
                ),
                ("updated_specific_energy", 2. / actual.volume_scale),
            ] {
                let expected = record[name].as_f64().unwrap();
                assert!(
                    (value - expected).abs() < 1e-13,
                    "operator {index} {name}: {value} != {expected}"
                );
            }
            let product = point.volume * actual.volume_scale * (2. / actual.volume_scale);
            assert!((product - 2. * point.volume).abs() < 1e-13);
        }
    }

    #[test]
    fn volume_correction_rejects_invalid_activity_and_vanishes_for_affine_motion() {
        let coordinates = warped();
        let velocity = coordinates.map(|[x, y, z]| [x + y, y - z, 2. * z]);
        for point in points_with_poisson(&coordinates, 0.49).unwrap() {
            for activity in [-1., 1.1, f64::NAN] {
                assert!(point.kinematics(&velocity, 0.01, activity).is_err());
            }
            let update = point.kinematics(&velocity, 0.01, 1.).unwrap();
            assert!(update.assumed_volume_increment.abs() < 1e-14);
            assert!((update.volume_scale - 1.).abs() < 1e-14);
        }
    }

    #[test]
    fn plastic_poisson_has_elastic_and_incompressible_limits() {
        assert_eq!(effective_poisson([0.; 6], 0., 70., 0.).unwrap(), 0.);
        assert_eq!(effective_poisson([0.; 6], 0.1, 70., 0.).unwrap(), 0.5);
        let stress = [7., 0., 0., 0., 0., 0.];
        assert!((effective_poisson(stress, 0.1, 70., 0.).unwrap() - 0.25).abs() < 1e-15);
        let shifted = [107., 100., 100., 0., 0., 0.];
        assert_eq!(
            effective_poisson(stress, 0.1, 70., 0.),
            effective_poisson(shifted, 0.1, 70., 0.)
        );
        assert!(effective_poisson(stress, -0.1, 70., 0.).is_err());
        assert!(effective_poisson(stress, 0.1, 0., 0.).is_err());
        assert!(points_with_poisson(&HEX_NODES, f64::NAN).is_err());
        assert!(points_with_poisson(&HEX_NODES, 0.51).is_err());
    }

    #[test]
    fn adaptive_cross_terms_preserve_affine_motion() {
        let x = warped();
        let velocity = x.map(|[x, y, z]| {
            [
                2. * x + 3. * y - z,
                -x + 4. * y + 2. * z,
                3. * x - y + 5. * z,
            ]
        });
        for nu in [0.15, 0.49, 0.5] {
            for point in points_with_poisson(&x, nu).unwrap() {
                for (actual, expected) in point.rate(&velocity).iter().zip([2., 4., 5., 2., 1., 2.])
                {
                    assert!((actual - expected).abs() < 1e-13);
                }
                let g = point.velocity_gradient(&velocity);
                for (row, expected) in g.iter().zip([[2., 3., -1.], [-1., 4., 2.], [3., -1., 5.]]) {
                    assert!(row.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-13));
                }
            }
        }
    }

    #[test]
    fn finite_affine_increment_matches_current_configuration_strain() {
        let stretch = [0.8, 1.2, 1.05];
        let dt = 0.03;
        let old = warped();
        let current = old.map(|x| std::array::from_fn(|i| stretch[i] * x[i]));
        let velocity =
            std::array::from_fn(|n| std::array::from_fn(|i| (current[n][i] - old[n][i]) / dt));
        for point in points(&current).unwrap() {
            let actual = point.corotated_increment(&velocity, dt).unwrap();
            for i in 0..3 {
                let expected = 0.5 * (1. - 1. / stretch[i].powi(2));
                assert!((actual[i] - expected).abs() < 1e-13);
            }
            assert!(actual[3..].iter().all(|v| v.abs() < 1e-13));
        }
    }

    #[test]
    fn finite_rigid_rotation_has_zero_strain_increment() {
        let dt = 0.02;
        let (s, c) = 0.6_f64.sin_cos();
        let old = warped();
        let current = old.map(|[x, y, z]| [c * x - s * y, s * x + c * y, z]);
        let velocity =
            std::array::from_fn(|n| std::array::from_fn(|i| (current[n][i] - old[n][i]) / dt));
        for point in points(&current).unwrap() {
            assert!(point.rate(&velocity)[0].abs() > 1.);
            assert!(
                point
                    .corotated_increment(&velocity, dt)
                    .unwrap()
                    .iter()
                    .all(|v| v.abs() < 1e-13)
            );
        }
    }

    #[test]
    fn nonfinite_increment_input_is_rejected() {
        let point = &points(&HEX_NODES).unwrap()[0];
        for dt in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(point.corotated_increment(&[[0.; 3]; 8], dt).is_err());
        }
        assert!(point.corotated_increment(&[[f64::NAN; 3]; 8], 0.1).is_err());
    }

    #[test]
    fn derivative_coefficients_match_compiled_pinned_source() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../decks/type25_original/hexa8/ha8_operator_reference.json"
        ))
        .unwrap();
        let records = fixture["records"].as_array().unwrap();
        assert_eq!(records.len(), 64);
        for (index, record) in records.iter().enumerate() {
            let coordinates: [[f64; 3]; 8] =
                serde_json::from_value(record["coordinates"].clone()).unwrap();
            let point = &points_with_poisson(&coordinates, record["poisson"].as_f64().unwrap())
                .unwrap()[index % 8];
            assert!((point.volume - record["volume"].as_f64().unwrap()).abs() < 1e-13);
            for (row, component, prefix) in [
                (0, 0, "PX"),
                (1, 1, "PY"),
                (2, 2, "PZ"),
                (3, 0, "PXY"),
                (3, 1, "PYX"),
                (4, 1, "PYZ"),
                (4, 2, "PZY"),
                (5, 0, "PXZ"),
                (5, 2, "PZX"),
                (1, 0, "BXY"),
                (2, 0, "BXZ"),
                (0, 1, "BYX"),
                (2, 1, "BYZ"),
                (0, 2, "BZX"),
                (1, 2, "BZY"),
            ] {
                for node in 0..8 {
                    let name = format!("{prefix}{}", node + 1);
                    let expected = record["derivatives"][&name].as_f64().unwrap();
                    let actual = point.strain[row][node][component];
                    assert!(
                        (actual - expected).abs() < 1e-14,
                        "record {index} {name}: {actual} != {expected}"
                    );
                }
            }
        }
    }

    fn warped() -> [[f64; 3]; 8] {
        HEX_NODES.map(|[r, s, t]| {
            [
                2. * r + 0.1 * s * t,
                3. * s + 0.2 * r * t,
                4. * t + 0.3 * r * s,
            ]
        })
    }

    #[test]
    fn warped_affine_field_and_rigid_rotation() {
        let x = warped();
        let v = x.map(|[x, y, z]| {
            [
                2. * x + 3. * y - z + 7.,
                -x + 4. * y + 2. * z - 5.,
                3. * x - y + 5. * z + 2.,
            ]
        });
        let rigid = x.map(|[x, y, z]| [2. * z - 3. * y + 4., 3. * x - z - 8., y - 2. * x + 1.]);
        for point in points(&x).unwrap() {
            for (actual, expected) in point.rate(&v).iter().zip([2., 4., 5., 2., 1., 2.]) {
                assert!((actual - expected).abs() < 1e-13);
            }
            assert!(point.rate(&rigid).iter().all(|v| v.abs() < 1e-13));
        }
    }

    #[test]
    fn assumed_shear_removes_parasitic_bending_shear() {
        let x = HEX_NODES;
        // v_x=x*y, v_y=-x^2/2 sampled at nodes: xx varies with y;
        // standard trilinear interpolation has parasitic gamma_xy=x.
        let v = x.map(|[x, y, _]| [x * y, -0.5 * x * x, 0.]);
        let result = points(&x).unwrap();
        for point in &result {
            let rate = point.rate(&v);
            assert!(rate[0].abs() > 0.5);
            assert!(rate[3].abs() < 1e-14);
        }
        assert!((result.iter().map(|p| p.volume).sum::<f64>() - 8.).abs() < 1e-13);
    }

    #[test]
    fn forces_preserve_virtual_work_and_momentum() {
        let x = warped();
        let v: [[f64; 3]; 8] =
            std::array::from_fn(|a| std::array::from_fn(|i| ((a * 3 + i) as f64).sin()));
        let stress = [0.3, -0.2, 0.1, 0.17, -0.07, 0.09];
        let mut force = [[0.; 3]; 8];
        let mut power = 0.;
        for point in points_with_poisson(&x, 0.49).unwrap() {
            power += point.volume
                * point
                    .rate(&v)
                    .iter()
                    .zip(stress)
                    .map(|(a, b)| a * b)
                    .sum::<f64>();
            point.add_force(&stress, &mut force);
        }
        let nodal_power: f64 = force
            .iter()
            .flatten()
            .zip(v.iter().flatten())
            .map(|(a, b)| a * b)
            .sum();
        assert!((power - nodal_power).abs() < 1e-12);
        for i in 0..3 {
            assert!(force.iter().map(|f| f[i]).sum::<f64>().abs() < 1e-12);
        }
    }

    #[test]
    fn invalid_geometry_is_rejected() {
        assert!(points(&[[0.; 3]; 8]).is_err());
        let mut x = HEX_NODES;
        x[0][0] = f64::NAN;
        assert!(points(&x).is_err());
        assert!(points(&HEX_NODES.map(|[r, s, t]| [-r, s, t])).is_err());
    }
}
