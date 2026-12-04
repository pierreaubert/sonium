//! Original Lagrangian axisymmetric QUAD geometry, rates and stress forces.
//!
//! This path preserves the area-based QFINT2/QCUMU2 force convention. Physical
//! ring mass and acceleration mass are distinct; the transient driver must not
//! divide these residuals by the ring masses retained in the model admission.

// Rust guideline compliant 2026-02-21
use super::{energy, eos::Eos, hourglass, material, viscosity};

#[derive(Debug, Clone, serde::Serialize)]
pub struct State {
    pub material: material::State,
    pub stress: [f64; 6],
    pub energy: f64,
    /// Effective QVOLU2 volume, including its inactive placeholder.
    pub volume: f64,
    pub bulk_pressure: f64,
}
pub struct Step<'a> {
    pub old: &'a State,
    pub position: [[f64; 2]; 4],
    pub velocity: [[f64; 2]; 4],
    pub reference_volume: f64,
    pub dt: f64,
    pub active: bool,
}
#[derive(Debug, serde::Serialize)]
pub struct Update {
    pub state: State,
    pub geometry: Geometry,
    pub kinematics: Kinematics,
    pub constitutive: viscosity::Coupled,
    pub stress_residual: [[f64; 2]; 4],
    pub hourglass: hourglass::Hourglass,
    /// Positive total stress and hourglass residual for nodal assembly.
    pub residual: [[f64; 2]; 4],
    pub acceleration_mass: f64,
}

/// Advances the constitutive and internal-force portion of one original QUAD step.
///
/// Contact and nodal time integration remain driver operations.
/// QLAGR2 stores energy per reference volume; this API keeps extensive energy
/// and makes that storage conversion unnecessary.
///
/// # Errors
/// Rejects invalid geometry, state, kinematics or constitutive updates.
pub fn update(
    material: &material::Material,
    eos: &Eos,
    viscosity: &viscosity::Viscosity,
    step: Step<'_>,
) -> Result<Update, String> {
    let geometry = Geometry::new(step.position, step.active)?;
    let kinematics = kinematics(step.position, step.velocity, step.dt)?;
    let mut rotated = step.old.material.clone();
    rotated.deviator = rotate(step.old.stress, kinematics.rotation_increment)?;
    let constitutive = viscosity::update(
        material,
        eos,
        viscosity,
        &rotated,
        &energy::Increment {
            active: step.active,
            dt: step.dt,
            reference_volume: step.reference_volume,
            volume: geometry.volume,
            volume_change: geometry.volume - step.old.volume,
            energy: step.old.energy,
            old_viscosity: step.old.bulk_pressure,
            new_viscosity: 0.,
            pressure_shift: eos.pressure_shift,
            old_stress: step.old.stress,
            new_deviator: [0.; 6],
            strain_rate: kinematics.strain_rate,
        },
        [geometry.area, geometry.characteristic_length, 0.],
    )?;
    // QCOOR2 initializes transport velocity squared to zero for Lagrangian cells.
    let stress_residual = geometry.residual(
        constitutive.state.stress,
        constitutive.viscosity.bulk_pressure,
    )?;
    let density = material.density * step.reference_volume / geometry.volume;
    let hourglass = hourglass::evaluate(
        step.velocity,
        density,
        geometry.area,
        constitutive.sound_speed,
        step.dt,
        step.active,
    )?;
    let residual = std::array::from_fn(|i| {
        std::array::from_fn(|d| stress_residual[i][d] + hourglass.residual[i][d])
    });
    let acceleration_mass = geometry.acceleration_mass(density, step.active)?;
    let mut state_material = constitutive.state.material.state.clone();
    state_material.deviator = constitutive.state.stress;
    for s in &mut state_material.deviator[..3] {
        *s += constitutive.state.pressure;
    }
    let state = State {
        material: state_material,
        stress: constitutive.state.stress,
        energy: constitutive.state.energy,
        volume: geometry.volume,
        bulk_pressure: constitutive.viscosity.bulk_pressure,
    };
    Ok(Update {
        state,
        geometry,
        kinematics,
        constitutive,
        stress_residual,
        hourglass,
        residual,
        acceleration_mass,
    })
}

#[derive(Debug, serde::Serialize)]
pub struct Geometry {
    pub geometric_area: f64,
    pub geometric_volume: f64,
    /// QVOLU2 substitutes one for inactive elements without moving their nodes.
    pub area: f64,
    pub volume: f64,
    pub characteristic_length: f64,
    pub derivative: [[f64; 2]; 4],
}
fn measures(x: [[f64; 2]; 4]) -> Result<[f64; 2], String> {
    if x.iter().flatten().any(|v| !v.is_finite()) {
        return Err("nonfinite ACTIV element geometry".into());
    }
    let a1 = x[1][0] * (x[2][1] - x[3][1])
        + x[2][0] * (x[3][1] - x[1][1])
        + x[3][0] * (x[1][1] - x[2][1]);
    let a2 = x[1][0] * (x[3][1] - x[0][1])
        + x[3][0] * (x[0][1] - x[1][1])
        + x[0][0] * (x[1][1] - x[3][1]);
    let area = 0.5 * (a1 + a2);
    let volume = ((x[1][0] + x[2][0] + x[3][0]) * a1 + (x[0][0] + x[1][0] + x[3][0]) * a2) / 6.;
    if !area.is_finite() || !volume.is_finite() || area <= 0. || volume <= 0. {
        return Err("inverted ACTIV element geometry".into());
    }
    Ok([area, volume])
}
fn derivatives(x: [[f64; 2]; 4]) -> [[f64; 2]; 4] {
    std::array::from_fn(|i| {
        let n = (i + 1) % 4;
        let p = (i + 3) % 4;
        [0.5 * (x[n][1] - x[p][1]), 0.5 * (x[p][0] - x[n][0])]
    })
}
impl Geometry {
    /// Evaluates QVOLU2, QDLEN2 and current-position force derivatives.
    ///
    /// Original tiny negative axis radii are preserved. Their constraints are
    /// validated by the model parser; element measures must remain positive.
    ///
    /// # Errors
    /// Rejects nonfinite or inverted geometry and invalid characteristic length.
    pub fn new(position: [[f64; 2]; 4], active: bool) -> Result<Self, String> {
        let [geometric_area, geometric_volume] = measures(position)?;
        let area = if active { geometric_area } else { 1. };
        let volume = if active { geometric_volume } else { 1. };
        let distance = |i: usize, j: usize| {
            (position[i][0] - position[j][0]).powi(2) + (position[i][1] - position[j][1]).powi(2)
        };
        let edges: [f64; 4] = std::array::from_fn(|i| distance(i, (i + 1) % 4));
        let diagonals = [distance(0, 2), distance(1, 3)];
        let largest = edges.iter().chain(&diagonals).copied().fold(0., f64::max);
        // QDLEN2 reuses AL1/AL2 for diagonals, retaining edges 3/4 in AL3/AL4.
        let degenerate = [diagonals[0], diagonals[1], edges[2], edges[3]]
            .iter()
            .filter(|v| **v < 1e-4 * largest)
            .count()
            >= 2;
        let factor = if degenerate { 1e3 } else { 1. };
        let characteristic_length = area * factor / largest.sqrt();
        if !characteristic_length.is_finite() || characteristic_length <= 0. {
            return Err("invalid ACTIV characteristic length".into());
        }
        Ok(Self {
            geometric_area,
            geometric_volume,
            area,
            volume,
            characteristic_length,
            derivative: derivatives(position),
        })
    }
    /// Returns positive QFINT2/QCUMU2 residuals before hourglass assembly.
    ///
    /// # Errors
    /// Rejects nonfinite stress, negative viscosity or overflow.
    pub fn residual(&self, stress: [f64; 6], bulk_pressure: f64) -> Result<[[f64; 2]; 4], String> {
        if stress.iter().any(|v| !v.is_finite()) || !bulk_pressure.is_finite() || bulk_pressure < 0.
        {
            return Err("invalid ACTIV force state".into());
        }
        let fac = self.area * self.area / (4. * self.volume.max(1e-15));
        let radial = (stress[2] - stress[0]) * fac;
        let axial = stress[3] * fac;
        let result = self.derivative.map(|d| {
            [
                (stress[0] - bulk_pressure) * d[0] + stress[3] * d[1] + radial,
                (stress[1] - bulk_pressure) * d[1] + stress[3] * d[0] - axial,
            ]
        });
        if result.iter().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite ACTIV force residual".into());
        }
        Ok(result)
    }
    /// Returns QMASS2's per-node acceleration mass, including the OFF multiplier.
    ///
    /// # Errors
    /// Rejects nonpositive or nonfinite density and overflow.
    pub fn acceleration_mass(&self, density: f64, active: bool) -> Result<f64, String> {
        let mass = 0.25 * density * self.area * f64::from(active);
        if !density.is_finite() || density <= 0. || !mass.is_finite() {
            return Err("invalid ACTIV acceleration mass".into());
        }
        Ok(mass)
    }
}
#[derive(Debug, serde::Serialize)]
pub struct Kinematics {
    pub strain_rate: [f64; 6],
    pub rotation_increment: f64,
    pub midpoint_area: f64,
}
/// Evaluates QDEFO2 on the Lagrangian half-step mesh.
///
/// # Errors
/// Rejects invalid timestep, velocities or midpoint geometry.
pub fn kinematics(
    position: [[f64; 2]; 4],
    velocity: [[f64; 2]; 4],
    dt: f64,
) -> Result<Kinematics, String> {
    if !dt.is_finite() || dt <= 0. || velocity.iter().flatten().any(|v| !v.is_finite()) {
        return Err("invalid ACTIV kinematic state".into());
    }
    let middle = std::array::from_fn(|i| {
        std::array::from_fn(|d| position[i][d] - 0.5 * dt * velocity[i][d])
    });
    let [area, _] = measures(middle)?;
    let derivative = derivatives(middle);
    let gradient: [[f64; 2]; 2] = std::array::from_fn(|d| {
        std::array::from_fn(|a| {
            ((velocity[0][d] - velocity[2][d]) * derivative[0][a]
                + (velocity[1][d] - velocity[3][d]) * derivative[1][a])
                / area
        })
    });
    let radius_sum = middle.iter().map(|p| p[0]).sum::<f64>();
    let hoop = if radius_sum > 0. {
        velocity.iter().map(|v| v[0]).sum::<f64>() / radius_sum
    } else {
        0.
    };
    let strain_rate = [
        gradient[0][0],
        gradient[1][1],
        hoop,
        gradient[0][1] + gradient[1][0],
        0.,
        0.,
    ];
    let rotation_increment = 0.5 * dt * (gradient[1][0] - gradient[0][1]);
    if strain_rate.iter().any(|v| !v.is_finite()) || !rotation_increment.is_finite() {
        return Err("nonfinite ACTIV kinematics".into());
    }
    Ok(Kinematics {
        strain_rate,
        rotation_increment,
        midpoint_area: area,
    })
}
/// Applies QROTA2's isotropic stress predictor without modifying the old work stress.
///
/// # Errors
/// Rejects nonfinite inputs or outputs.
pub fn rotate(old: [f64; 6], increment: f64) -> Result<[f64; 6], String> {
    if old.iter().any(|s| !s.is_finite()) || !increment.is_finite() {
        return Err("invalid ACTIV stress rotation".into());
    }
    let mut result = old;
    result[0] += 2. * old[3] * increment;
    result[1] -= 2. * old[3] * increment;
    result[3] += increment * (old[1] - old[0]);
    if result.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite ACTIV rotated stress".into());
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::super::model::Model;
    use super::*;
    #[test]
    fn coupled_hourglass_mode_preserves_separate_energy_and_disables_cleanly() {
        let model = Model::original().unwrap();
        let mat = material::Material::original(&model, 1).unwrap();
        let eos = Eos::original(&model, 1).unwrap();
        let viscosity = viscosity::Viscosity::original(&model, 1).unwrap();
        let position = [[1., 0.], [2., 0.], [2., 1.], [1., 1.]];
        let velocity = [[0.1, -0.2], [-0.1, 0.2], [0.1, -0.2], [-0.1, 0.2]];
        let volume = Geometry::new(position, true).unwrap().volume;
        let old = State {
            material: material::State::default(),
            stress: [0.; 6],
            energy: 0.,
            volume,
            bulk_pressure: 0.,
        };
        for active in [true, false] {
            let result = update(
                &mat,
                &eos,
                &viscosity,
                Step {
                    old: &old,
                    position,
                    velocity,
                    reference_volume: volume,
                    dt: 0.001,
                    active,
                },
            )
            .unwrap();
            assert_eq!(result.state.energy, 0.);
            assert_eq!(result.stress_residual, [[0.; 2]; 4]);
            assert_eq!(result.residual, result.hourglass.residual);
            if active {
                assert!(result.hourglass.work > 0.);
            } else {
                assert_eq!(result.hourglass.work, 0.);
                assert_eq!(result.residual, [[0.; 2]; 4]);
                assert_eq!(result.acceleration_mass, 0.);
                assert_eq!(result.state.volume, 1.);
            }
        }
    }
    #[test]
    fn material_rotation_and_old_energy_stress_follow_separate_source_paths() {
        let model = Model::original().unwrap();
        let mat = material::Material::original(&model, 1).unwrap();
        let eos = Eos::original(&model, 1).unwrap();
        let vis = viscosity::Viscosity::original(&model, 1).unwrap();
        let x = [[1., 0.], [2., 0.], [2., 1.], [1., 1.]];
        let v = x.map(|p| [0.02 * p[1], -0.01 * p[0]]);
        let g = Geometry::new(x, true).unwrap();
        let old = State {
            material: material::State::default(),
            stress: [0.0002, -0.0001, -0.0001, 0.0001, 0., 0.],
            energy: 0.,
            volume: g.volume,
            bulk_pressure: 0.,
        };
        let result = update(
            &mat,
            &eos,
            &vis,
            Step {
                old: &old,
                position: x,
                velocity: v,
                reference_volume: g.volume,
                dt: 0.01,
                active: true,
            },
        )
        .unwrap();
        let mut rotated = old.material.clone();
        rotated.deviator = rotate(old.stress, result.kinematics.rotation_increment).unwrap();
        let expected = mat
            .update(
                &rotated,
                result.kinematics.strain_rate.map(|v| 0.01 * v),
                0.01,
                true,
            )
            .unwrap();
        assert_eq!(
            expected.state.deviator,
            result.constitutive.state.material.state.deviator
        );
        let work = 0.5
            * 0.01
            * g.volume
            * (0..6)
                .map(|i| {
                    result.kinematics.strain_rate[i] * (old.stress[i] + expected.state.deviator[i])
                })
                .sum::<f64>();
        assert!((result.constitutive.state.split.deviatoric_work - work).abs() < 1e-16);
        let wrong = 0.5
            * 0.01
            * g.volume
            * (0..6)
                .map(|i| {
                    result.kinematics.strain_rate[i]
                        * (rotated.deviator[i] + expected.state.deviator[i])
                })
                .sum::<f64>();
        assert!((wrong - work).abs() > 1e-13);
    }
    #[test]
    fn original_geometry_rates_rotation_and_force_terms_match() {
        let reference: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/element_reference.json"
        ))
        .unwrap();
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-12 + 3e-11 * b.abs(), "{a} != {b}");
        for record in reference["records"].as_array().unwrap() {
            let x = serde_json::from_value(record["position"].clone()).unwrap();
            let v = serde_json::from_value(record["velocity"].clone()).unwrap();
            let stress = serde_json::from_value(record["stress"].clone()).unwrap();
            let active = record["active"].as_bool().unwrap();
            let dt = record["dt"].as_f64().unwrap();
            let q = record["bulk_pressure"].as_f64().unwrap();
            let g = Geometry::new(x, active).unwrap();
            let k = kinematics(x, v, dt).unwrap();
            let rotated = rotate(stress, k.rotation_increment).unwrap();
            let expected = &record["expected"];
            for (key, value) in [
                ("area", g.area),
                ("volume", g.volume),
                ("characteristic_length", g.characteristic_length),
                ("midpoint_area", k.midpoint_area),
                ("rotation_increment", k.rotation_increment),
            ] {
                close(value, expected[key].as_f64().unwrap());
            }
            for (key, value) in [
                ("strain_rate", k.strain_rate),
                ("rotated_stress", rotated),
                ("old_stress", stress),
            ] {
                for (a, b) in value.into_iter().zip(expected[key].as_array().unwrap()) {
                    close(a, b.as_f64().unwrap());
                }
            }
            let terms = expected["force_terms"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect::<Vec<_>>();
            let forces = g.residual(rotated, q).unwrap();
            let wanted = [
                [terms[0] + terms[4], terms[2] - terms[5]],
                [terms[1] + terms[4], terms[3] - terms[5]],
                [-terms[0] + terms[4], -terms[2] - terms[5]],
                [-terms[1] + terms[4], -terms[3] - terms[5]],
            ];
            for (a, b) in forces.iter().flatten().zip(wanted.iter().flatten()) {
                close(*a, *b);
            }
            if !active {
                assert_eq!(g.acceleration_mass(2.77, false).unwrap(), 0.);
            }
        }
    }
    #[test]
    fn disabled_geometry_preserves_coordinates_and_physical_measures() {
        let x = [[-1e-7, 0.], [0.1, 0.], [0.1, 0.1], [-1e-7, 0.1]];
        let on = Geometry::new(x, true).unwrap();
        let off = Geometry::new(x, false).unwrap();
        assert_eq!(on.geometric_volume, off.geometric_volume);
        assert_eq!(on.derivative, off.derivative);
        assert_eq!([off.area, off.volume], [1., 1.]);
        assert_ne!(
            on.acceleration_mass(2.77, true).unwrap(),
            2.77 * on.volume / 4.
        );
        assert!(Geometry::new([[0.; 2]; 4], true).is_err());
    }
}
