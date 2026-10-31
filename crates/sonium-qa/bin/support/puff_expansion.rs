//! Full prescribed eight-node PUFF copper expansion model.
//!
//! Every original nodal displacement is specified. Uniform brick kinematics
//! make one material state exact for this mesh, without harvested strain input.

// Rust guideline compliant 2026-02-21

use sonium_fem::physics::solid::plasticity::{
    crash::{JohnsonCookMaterial, JohnsonCookState},
    eos::PuffEos,
    update::{StressUpdateModel, von_mises_c1},
};

pub const END: f64 = 1200.0;
pub const MASS: f64 = 15.75 * 2.25;
const REFERENCE_VOLUME: f64 = MASS / 8.93;
const INITIAL_ENERGY: f64 = 1.08670253;
const SPEED: f64 = 0.002;
const CAPACITY: f64 = 3.432e-5;

#[derive(Debug, Clone, Copy)]
pub struct Sample {
    pub time: f64,
    pub energy: f64,
    pub stress: [f64; 6],
    pub plastic_strain: f64,
    pub temperature: f64,
    pub plastic_work: f64,
    pub external_work: f64,
    pub density: f64,
    pub volume_defect: f64,
}

impl Sample {
    pub fn kinetic(&self) -> f64 {
        if self.time == 0.0 {
            0.0
        } else {
            0.25 * MASS * SPEED * SPEED
        }
    }
    pub fn momentum(&self) -> f64 {
        if self.time == 0.0 {
            0.0
        } else {
            0.5 * MASS * SPEED
        }
    }
    pub fn balance(&self) -> f64 {
        self.energy * REFERENCE_VOLUME + self.kinetic()
            - INITIAL_ENERGY * REFERENCE_VOLUME
            - self.external_work
    }
    pub fn channel(&self, name: &str) -> Option<f64> {
        if let Some((label, component)) = name.rsplit_once(" ~") {
            let component = component.parse::<usize>().ok()?;
            if label == "th_nodes 3" || label == "th_nodes 4" {
                return match component {
                    1 | 2 | 4 | 5 => Some(0.0),
                    3 => Some(SPEED * self.time),
                    6 => Some(if self.time == 0.0 { 0.0 } else { SPEED }),
                    _ => None,
                };
            }
            if label == "th_3Dsolid 1" {
                return match component {
                    1 => Some(1.0),
                    2..=7 => Some(self.stress[component - 2]),
                    8 => Some(self.energy),
                    9 => Some(self.density),
                    10 => Some(self.plastic_strain),
                    11 => Some(self.temperature),
                    _ => None,
                };
            }
            return None;
        }
        match name {
            "MASS" | "element MASS" => Some(MASS),
            "INTERNAL ENERGY" | "element IE" => Some(self.energy * REFERENCE_VOLUME),
            "KINETIC ENERGY" | "element KE" => Some(self.kinetic()),
            "Z-MOMENTUM" | "element ZMOM" => Some(self.momentum()),
            "EXTERNAL WORK" => Some(self.external_work),
            "PLASTIC WORK" => Some(self.plastic_work),
            "NO NAME" => Some(self.energy * REFERENCE_VOLUME + self.kinetic() - self.external_work),
            "ADDED MASS"
            | "CONTACT ENERGY"
            | "DAMPING CONTACT ENERGY"
            | "ELASTIC CONTACT ENERGY"
            | "FRICTIONAL CONTACT ENERGY"
            | "HOURGLASS ENERGY"
            | "INLET ENERGY"
            | "INLET MASS"
            | "OUTLET ENERGY"
            | "OUTLET MASS"
            | "PERCENTAGE ADDED MASS"
            | "ROTATION ENERGY"
            | "SPRING ENERGY"
            | "X-MOMENTUM"
            | "Y-MOMENTUM"
            | "element ERODED"
            | "element HE"
            | "element HEAT"
            | "element XMOM"
            | "element YMOM" => Some(0.0),
            _ => None,
        }
    }
}

fn eos() -> PuffEos {
    PuffEos {
        compression: [1.4238, 2.8476, 2.4916],
        expansion: [0.0; 2],
        gamma0: 1.97,
        sublimation_energy: 0.12282,
        vapor_gamma: 1.0,
        reference_density: 8.93,
        minimum_pressure: 0.0,
    }
}

fn nodes(time: f64) -> [[f64; 3]; 8] {
    let h = 1.5 + SPEED * time;
    [
        [0.0, 0.0, 0.0],
        [0.0, 1.5, 0.0],
        [-1.0, 1.5, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, h],
        [0.0, 1.5, h],
        [-1.0, 1.5, h],
        [-1.0, 0.0, h],
    ]
}

/// Integrate native EOS energy, plastic history and thermal response.
pub fn solve(dt: f64) -> Result<Vec<Sample>, String> {
    let steps = (END / dt).round() as usize;
    let stride = (0.5 / dt).round() as usize;
    if !dt.is_finite()
        || dt <= 0.0
        || stride == 0
        || (steps as f64 * dt - END).abs() > 1e-10
        || (stride as f64 * dt - 0.5).abs() > 1e-12
    {
        return Err("native timestep must divide the duration and output interval".into());
    }
    let eos = eos();
    let mut material = JohnsonCookMaterial::new(
        1.30, 0.34, 0.00090, 0.00292, 0.31, 0.025, 1.09, 1e-6, 300.0, 1356.0,
    );
    material.density = 15.75;
    material.specific_heat = CAPACITY / 15.75;
    material.taylor_quinney = 1.0;
    let mut state = JohnsonCookState::new(300.0);
    let mut energy = INITIAL_ENERGY;
    let mut plastic_work = 0.0;
    let mut boundary_work = 0.0;
    let mut output = Vec::new();
    let mut max_volume_defect = 0.0_f64;
    for step in 0..=steps {
        let t = step as f64 * dt;
        let p = nodes(t);
        let volume = (p[0][0] - p[3][0]) * (p[1][1] - p[0][1]) * (p[4][2] - p[0][2]);
        let pressure = eos.pressure(MASS / volume, energy);
        if step % stride == 0 {
            let mut stress = state.stress;
            for s in &mut stress[..3] {
                *s -= pressure;
            }
            output.push(Sample {
                time: t,
                energy,
                stress,
                plastic_strain: state.equiv_plastic_strain,
                temperature: state.temperature,
                plastic_work,
                external_work: boundary_work,
                density: MASS / volume,
                volume_defect: max_volume_defect,
            });
        }
        if step == steps {
            break;
        }
        let next = nodes(t + dt);
        let next_volume =
            (next[0][0] - next[3][0]) * (next[1][1] - next[0][1]) * (next[4][2] - next[0][2]);
        let middle = 0.5 * (volume + next_volume);
        let dv = next_volume - volume;
        let log_increment = (next_volume / volume).ln();
        let de = [
            -log_increment / 3.0,
            -log_increment / 3.0,
            2.0 * log_increment / 3.0,
            0.0,
            0.0,
            0.0,
        ];
        // LAW4 uses max(abs(D_ij)), which is the axial rate for this motion.
        let update = material.update_at_rate(&state, &de, log_increment / dt);
        let dev_mid = 0.5 * (state.stress[2] + update.stress[2]);
        let old_temp = state.temperature;
        material.commit(&mut state, &update);
        plastic_work += von_mises_c1(&update.stress) * update.delta_equiv_plastic_strain * middle;
        let mut next_energy = energy;
        let mut pressure_mid = pressure;
        for _ in 0..12 {
            pressure_mid = eos.pressure(MASS / middle, 0.5 * (energy + next_energy));
            let candidate = energy + (dev_mid - pressure_mid) * dv / REFERENCE_VOLUME;
            if (candidate - next_energy).abs() < 1e-14 {
                next_energy = candidate;
                break;
            }
            next_energy = candidate;
        }
        let residual = next_energy - energy - (dev_mid - pressure_mid) * dv / REFERENCE_VOLUME;
        if residual.abs() > 1e-12 {
            return Err("EOS midpoint energy solve did not converge".into());
        }
        let (_, coefficient) = eos.coefficients(MASS / middle, 0.5 * (energy + next_energy));
        // Original solid-material EOS convention: no Gruneisen cooling in
        // expansion below rho_ref. Plastic heating remains active there.
        if MASS / next_volume > eos.reference_density {
            state.temperature -= 0.5
                * (old_temp + state.temperature)
                * coefficient
                * (middle / REFERENCE_VOLUME)
                * log_increment;
        }
        // Assemble the midpoint internal nodal forces of the original brick.
        // At its center, dN/dz is +/-1/(4h); all lower nodes are fixed and
        // upper nodes have the original prescribed Z increment.
        let hmid = middle / 1.5;
        let mut nodal_work = 0.0;
        let mut volume_increment = 0.0;
        for i in 0..8 {
            let gradient = if i < 4 { -1.0 } else { 1.0 } / (4.0 * hmid);
            let displacement = next[i][2] - p[i][2];
            nodal_work += middle * (dev_mid - pressure_mid) * gradient * displacement;
            volume_increment += middle * gradient * displacement;
        }
        max_volume_defect = max_volume_defect.max((volume_increment - dv).abs() / volume);
        boundary_work += nodal_work;
        if step == 0 {
            boundary_work += 0.25 * MASS * SPEED * SPEED;
        }
        energy = next_energy;
        if ![
            energy,
            state.temperature,
            state.equiv_plastic_strain,
            boundary_work,
            plastic_work,
        ]
        .iter()
        .all(|x| x.is_finite())
            || state.temperature <= 0.0
        {
            return Err("nonfinite or nonphysical coupled expansion state".into());
        }
    }
    Ok(output)
}

pub fn at(run: &[Sample], time: f64, name: &str) -> Result<f64, String> {
    if run.is_empty() || !time.is_finite() || !(0.0..=END).contains(&time) {
        return Err("observation outside native history".into());
    }
    let j = run.partition_point(|s| s.time < time).min(run.len() - 1);
    let i = j.saturating_sub(1);
    let span = run[j].time - run[i].time;
    let w = if span > 0.0 {
        (time - run[i].time) / span
    } else {
        0.0
    };
    let a = run[i]
        .channel(name)
        .ok_or_else(|| format!("unsupported channel {name}"))?;
    let b = run[j]
        .channel(name)
        .ok_or_else(|| format!("unsupported channel {name}"))?;
    Ok(a + w * (b - a))
}
