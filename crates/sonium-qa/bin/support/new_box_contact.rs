//! TYPE7 pair response for the original NEW_BOX friction formulations.

// Rust guideline compliant 2026-02-21
#[cfg(any(test, feature = "qa-binaries"))]
use sha2::{Digest, Sha256};
use sonium_fem::physics::solid::contact::gap_penalty::{GapContactDamping, GapPenalty};

type Point = [f64; 3];
fn dot(a: Point, b: Point) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}

#[derive(Debug, Clone, Copy, Default)]
pub struct FrictionState {
    /// Force on the secondary node, stored in global coordinates.
    pub force: Point,
}
#[derive(Debug, Clone, Copy)]
pub struct PairInput {
    pub normal: Point,
    pub relative_velocity: Point,
    pub secondary_mass: f64,
    pub master_stiffness: f64,
    pub secondary_stiffness: f64,
    pub gap: f64,
    pub overlap: f64,
    pub friction: f64,
    pub formulation: usize,
    /// Midpoint-to-midpoint interval DT12 for incremental friction.
    pub friction_dt: f64,
}
#[derive(Debug, serde::Serialize)]
pub struct PairResponse {
    pub force: Point,
    pub normal_force: f64,
    pub normal_energy: f64,
    pub normal_dissipation: f64,
    pub tangent_energy: f64,
    pub friction_plastic_work: f64,
    /// Signed work removed by the tangential force during this update.
    pub tangent_work: f64,
    /// Work minus stored-energy change and plastic work, without correction.
    pub tangent_work_defect: f64,
}

/// Evaluates original ISTF=4 contact with viscous or incremental Coulomb friction.
///
/// Both original stiffnesses enter through their minimum. Normal response uses
/// half the pair stiffness; explicit incremental friction uses the full value.
/// The caller distributes the returned secondary force to the main nodes.
///
/// # Errors
/// Rejects nonfinite input, invalid stiffness/mass/gap, unsupported formulations,
/// non-unit normals, and complete gap closure.
pub fn response(input: PairInput, state: &mut FrictionState) -> Result<PairResponse, String> {
    if !input
        .normal
        .iter()
        .chain(input.relative_velocity.iter())
        .chain(state.force.iter())
        .all(|v| v.is_finite())
        || (dot(input.normal, input.normal) - 1.).abs() > 1e-10
        || ![
            input.master_stiffness,
            input.secondary_stiffness,
            input.friction_dt,
        ]
        .iter()
        .all(|x| x.is_finite() && *x > 0.)
        || !input.friction.is_finite()
        || input.friction < 0.
        || !matches!(input.formulation, 0 | 2)
    {
        return Err("invalid NEW_BOX contact pair".into());
    }
    let stiffness = input.master_stiffness.min(input.secondary_stiffness);
    let law = GapPenalty::new(0.5 * stiffness, input.gap)?;
    let vn = dot(input.relative_velocity, input.normal);
    let vt: Point = std::array::from_fn(|i| input.relative_velocity[i] - vn * input.normal[i]);
    let speed = dot(vt, vt).sqrt();
    let normal = law.damped_response(
        input.overlap,
        vn,
        [speed, 0.],
        input.secondary_mass,
        GapContactDamping {
            normal_ratio: 0.05,
            // I7FOR3 IVIS2=0/1: VISCA=ZEP4=FOUR/TEN.
            quadratic_ratio: 0.4,
            tangential_ratio: if input.formulation == 0 { 1. } else { 0. },
            friction: input.friction,
        },
    )?;
    let old_energy = dot(state.force, state.force) / (2. * stiffness);
    let mut plastic = 0.;
    let tangent = if input.overlap <= 0. {
        [0.; 3]
    } else if input.formulation == 0 {
        if speed > 0. {
            vt.map(|v| v * normal.tangential_force[0] / speed)
        } else {
            [0.; 3]
        }
    } else {
        // I7FOR3 stores resisting force on the main side. Here all signs
        // refer to the secondary, so the elastic predictor subtracts k*v*dt.
        let trial: Point = std::array::from_fn(|i| {
            state.force[i] - stiffness * input.friction_dt * input.relative_velocity[i]
        });
        let along = dot(trial, input.normal);
        let trial: Point = std::array::from_fn(|i| trial[i] - along * input.normal[i]);
        let norm = dot(trial, trial).sqrt();
        let beta = (input.friction * normal.normal_force.abs() / norm.max(1e-15)).min(1.);
        let force = trial.map(|v| beta * v);
        plastic = (0..3)
            .map(|i| (trial[i] - force[i]) * force[i])
            .sum::<f64>()
            / stiffness;
        force
    };
    let tangent_energy = if input.formulation == 2 {
        dot(tangent, tangent) / (2. * stiffness)
    } else {
        0.
    };
    let tangent_work = -dot(tangent, input.relative_velocity) * input.friction_dt;
    if input.formulation == 0 {
        plastic = tangent_work;
    }
    let tangent_work_defect = tangent_work - (tangent_energy - old_energy) - plastic;
    state.force = if input.formulation == 2 {
        tangent
    } else {
        [0.; 3]
    };
    Ok(PairResponse {
        force: std::array::from_fn(|i| normal.normal_force * input.normal[i] + tangent[i]),
        normal_force: normal.normal_force,
        normal_energy: normal.elastic.energy,
        normal_dissipation: normal.normal_dissipation,
        tangent_energy,
        friction_plastic_work: plastic,
        tangent_work,
        tangent_work_defect,
    })
}

/// Frozen checksum of the independently compiled normal-force controls.
#[cfg(any(test, feature = "qa-binaries"))]
pub const SOURCE_NORMAL_CONTROL_SHA256: &str =
    "6fa71876b0090969a29630f64de7059e415abcd6eb2f1b6d42f60b97f5675a3c";

/// Compare both friction callers' normal response with compiled I7FOR3 controls.
///
/// The four controls include rest, opening, closing and fast closing. Their
/// forces and dissipation come from the reference engine's source, independent
/// of the native law and full-history tolerances.
///
/// # Errors
/// Rejects altered source-control artifacts, malformed controls and invalid responses.
#[cfg(any(test, feature = "qa-binaries"))]
pub fn source_normal_control_errors() -> Result<Vec<(String, f64)>, String> {
    let bytes = include_bytes!(
        "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/onefile_rad/type7_damping_source_reference.json"
    );
    if format!("{:x}", Sha256::digest(bytes)) != SOURCE_NORMAL_CONTROL_SHA256 {
        return Err("compiled TYPE7 source-control hash changed".into());
    }
    let reference: serde_json::Value = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    let controls = reference["controls"]
        .as_array()
        .ok_or("missing source controls")?;
    if controls.len() != 4 || reference["source_quadratic_ratio"].as_f64() != Some(0.4) {
        return Err("TYPE7 source-control coverage or parameter mismatch".into());
    }
    let mut result = Vec::new();
    for control in controls {
        let p = &control["input"];
        let velocity: Point =
            serde_json::from_value(p["secondary_velocity"].clone()).map_err(|e| e.to_string())?;
        let expected: Point =
            serde_json::from_value(control["source_force"].clone()).map_err(|e| e.to_string())?;
        let label = control["label"]
            .as_str()
            .ok_or("missing source-control label")?;
        for formulation in [0, 2] {
            let stiffness = p["stiffness"].as_f64().ok_or("missing source stiffness")?;
            let input = PairInput {
                normal: [0., 1., 0.],
                relative_velocity: velocity,
                secondary_mass: p["secondary_mass"].as_f64().ok_or("missing source mass")?,
                master_stiffness: stiffness,
                secondary_stiffness: 2. * stiffness,
                gap: p["gap"].as_f64().ok_or("missing source gap")?,
                overlap: 0.75,
                friction: 0.,
                formulation,
                friction_dt: 0.001,
            };
            let response = response(input, &mut FrictionState::default())?;
            if response.force.iter().any(|v| !v.is_finite())
                || !response.normal_dissipation.is_finite()
            {
                return Err("nonfinite TYPE7 source-control response".into());
            }
            let dissipation = control["source_normal_dissipation"]
                .as_f64()
                .ok_or("missing source dissipation")?;
            let error = response
                .force
                .into_iter()
                .zip(expected)
                .map(|(actual, expected)| (actual - expected).abs() / (1. + expected.abs()))
                .chain(std::iter::once(
                    (response.normal_dissipation - dissipation).abs() / (1. + dissipation.abs()),
                ))
                .fold(0_f64, f64::max);
            result.push((format!("{label}:iform{formulation}"), error));
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_damping_matches_compiled_type7_source() {
        let controls = source_normal_control_errors().unwrap();
        assert_eq!(controls.len(), 8);
        for (label, error) in controls {
            assert!(error <= 1e-11, "{label}: {error}");
        }
    }

    fn input() -> PairInput {
        PairInput {
            normal: [0., 1., 0.],
            relative_velocity: [1., 0., 0.],
            secondary_mass: 1.,
            master_stiffness: 100.,
            secondary_stiffness: 200.,
            gap: 1.,
            overlap: 0.1,
            friction: 0.4,
            formulation: 2,
            friction_dt: 0.001,
        }
    }
    #[test]
    fn incremental_friction_sticks_then_slides_at_coulomb_limit() {
        let mut state = FrictionState::default();
        let first = response(input(), &mut state).unwrap();
        assert!((first.force[0] + 0.1).abs() < 1e-14);
        assert!((first.normal_force - 50. / 9.).abs() < 1e-14);
        assert_eq!(first.friction_plastic_work, 0.);
        assert!(first.tangent_energy > 0. && first.tangent_work_defect > 0.);
        let mut last = first;
        for _ in 0..100 {
            last = response(input(), &mut state).unwrap();
        }
        assert!((last.force[0].abs() - 0.4 * last.normal_force).abs() < 1e-14);
        assert!(last.friction_plastic_work > 0.);
    }
    #[test]
    fn sticking_force_can_return_stored_energy_on_reversal() {
        let mut state = FrictionState::default();
        response(input(), &mut state).unwrap();
        let mut reverse = input();
        reverse.relative_velocity = [-0.5, 0., 0.];
        let result = response(reverse, &mut state).unwrap();
        assert!(result.tangent_work < 0.);
        assert_eq!(result.friction_plastic_work, 0.);
        assert!((result.force[0] + 0.05).abs() < 1e-14);
    }
    #[test]
    fn opening_clears_history_and_reports_released_energy() {
        let mut state = FrictionState::default();
        response(input(), &mut state).unwrap();
        let mut separated = input();
        separated.overlap = -0.1;
        let result = response(separated, &mut state).unwrap();
        assert_eq!(result.force, [0.; 3]);
        assert_eq!(state.force, [0.; 3]);
        assert!(result.tangent_work_defect > 0.);
    }
    #[test]
    fn viscous_friction_has_no_elastic_memory_and_invalid_inputs_fail() {
        let mut p = input();
        p.formulation = 0;
        let mut state = FrictionState::default();
        let result = response(p, &mut state).unwrap();
        assert!(result.force[0] < 0. && result.tangent_work > 0.);
        assert_eq!(result.tangent_energy, 0.);
        assert_eq!(state.force, [0.; 3]);
        assert!(result.tangent_work_defect.abs() < 1e-14);
        p.master_stiffness = f64::NAN;
        assert!(response(p, &mut state).is_err());
    }
}
