//! Full-geometry LAW25 diagnostic; shell observation and failure parity remain pending.

// Rust guideline compliant 2026-02-21
use sonium_fem::physics::solid::{
    composites::crasurv::{CrasurvPlaneStress, CrasurvState, PlasticWorkHardening, TensileDamage},
    shell::crash::{Q4CrashGeom, QuadraticHourglass},
};
pub const END: f64 = 2.0;
const THICKNESS: f64 = 6.0;
const DENSITY: f64 = 0.00165;
const AREA: f64 = 115.0 * 15.0;
const MASS: f64 = 3.0 * AREA * THICKNESS * DENSITY;
const ANGLES: [[f64; 2]; 3] = [[45.0, -45.0], [0.0, 0.0], [90.0, 90.0]];
const ORIGINAL: [[f64; 3]; 4] = [
    [1.0, 0.0, 1.0],
    [116.0, 0.0, 1.0],
    [116.0, 0.0, 16.0],
    [1.0, 0.0, 16.0],
];
#[derive(Debug, Clone, serde::Serialize)]
pub struct Sample {
    pub time: f64,
    pub displacement: [f64; 24],
    pub velocity: [f64; 24],
    pub internal: [f64; 3],
    pub membrane_work: [f64; 3],
    pub bending_work: [f64; 3],
    pub hourglass: [f64; 3],
    pub kinetic: f64,
    pub rotation: f64,
    pub external_work: f64,
    pub plastic: f64,
    /// Legacy global diagnostic: von Mises stress times normalized work increment.
    /// This is separate from physical plastic work and never drives dynamics.
    pub observed_plastic: f64,
    pub layer_stress: [[[f64; 3]; 2]; 3],
    pub layer_work: [[f64; 2]; 3],
    pub layer_damage: [[[f64; 2]; 2]; 3],
    pub viscous_stress: [f64; 3],
}

impl Sample {
    /// Original history channel value, or `None` for an unmapped name.
    ///
    /// Used by the `qa-fem-opencourant-crasurv-shell` gate; the
    /// diagnostic example retains its own historical mapping copy.
    #[must_use]
    #[allow(dead_code)]
    pub fn channel(&self, name: &str) -> Option<f64> {
        let momentum = |a: usize| {
            (0..4)
                .map(|n| MASS / 4.0 * self.velocity[6 * n + a])
                .sum::<f64>()
        };
        let energy: f64 = self.internal.iter().sum();
        let hg: f64 = self.hourglass.iter().sum();
        if let Some(rest) = name.strip_prefix("th_nodes ") {
            let (n, a) = rest.split_once(" ~")?;
            let n = n.parse::<usize>().ok()?.checked_div(10)?.checked_sub(1)?;
            let a = a.parse::<usize>().ok()?.checked_sub(1)?;
            if n >= 4 || a >= 6 {
                return None;
            }
            return Some(if a < 3 {
                self.displacement[6 * n + a]
            } else {
                self.velocity[6 * n + a - 3]
            });
        }
        if let Some(rest) = name.strip_prefix("th_Shell ") {
            let (n, a) = rest.split_once(" ~")?;
            let n = n.parse::<usize>().ok()?.checked_sub(100)?;
            let a = a.parse::<usize>().ok()?.checked_sub(1)?;
            if n >= 3 || a >= 11 {
                return None;
            }
            let angles = [[45.0, -45.0], [0.0, 0.0], [90.0, 90.0]][n];
            let stresses = std::array::from_fn::<_, 2, _>(|p| {
                from_ply(self.layer_stress[n][p], angles[p])
            });
            return Some(match a {
                0..=2 => 0.5 * (stresses[0][a] + stresses[1][a]) + self.viscous_stress[a],
                3..=5 => (stresses[1][a - 3] - stresses[0][a - 3]) / 8.0,
                6 => self.membrane_work[n],
                7 => self.bending_work[n],
                8 => {
                    if self.layer_work[n].iter().any(|w| *w >= 13.0) {
                        0.0
                    } else {
                        1.0
                    }
                }
                9 => self.layer_work[n].into_iter().fold(f64::INFINITY, f64::min),
                _ => self.layer_work[n].into_iter().fold(0.0, f64::max),
            });
        }
        if let Some(rest) = name.strip_prefix("Part number 60 ") {
            let (field, n) = rest.split_once(" ~")?;
            let n = n.parse::<usize>().ok()?.checked_sub(1)?;
            if n >= 3 {
                return None;
            }
            return match field {
                "IE" => Some(self.internal[n]),
                "KE" => Some(self.kinetic / 3.0),
                "MASS" => Some(MASS / 3.0),
                "HE" => Some(self.hourglass[n]),
                "HEAT" => Some(0.0),
                "ERODED" => Some(if self.layer_work[n].iter().any(|w| *w >= 13.0) {
                    MASS / 3.0
                } else {
                    0.0
                }),
                "XMOM" => Some(momentum(0) / 3.0),
                "YMOM" => Some(momentum(1) / 3.0),
                "ZMOM" => Some(momentum(2) / 3.0),
                _ => None,
            };
        }
        Some(match name {
            "MASS" => MASS,
            "INTERNAL ENERGY" => energy,
            "KINETIC ENERGY" => self.kinetic,
            "ROTATION ENERGY" => self.rotation,
            "EXTERNAL WORK" => self.external_work,
            "PLASTIC WORK" => self.observed_plastic,
            "HOURGLASS ENERGY" => hg,
            "NO NAME" => energy + hg + self.kinetic + self.rotation - self.external_work,
            "X-MOMENTUM" => momentum(0),
            "Y-MOMENTUM" => momentum(1),
            "Z-MOMENTUM" => momentum(2),
            "ADDED MASS"
            | "CONTACT ENERGY"
            | "DAMPING CONTACT ENERGY"
            | "ELASTIC CONTACT ENERGY"
            | "FRICTIONAL CONTACT ENERGY"
            | "INLET ENERGY"
            | "INLET MASS"
            | "OUTLET ENERGY"
            | "OUTLET MASS"
            | "PERCENTAGE ADDED MASS"
            | "SPRING ENERGY" => 0.0,
            _ => return None,
        })
    }
}
// Preserve sub-ULP increments through long explicit trajectories.
fn compensated_add(value: &mut f64, correction: &mut f64, increment: f64) {
    let adjusted = increment - *correction;
    let next = *value + adjusted;
    *correction = (next - *value) - adjusted;
    *value = next;
}

fn fixed(i: usize) -> bool {
    if i % 6 >= 3 {
        return false;
    }
    match i / 6 {
        0 => true,
        1 => !i.is_multiple_of(6),
        2 => i % 6 == 1,
        3 => i % 6 != 2,
        _ => unreachable!(),
    }
}
fn imposed(i: usize) -> bool {
    i == 6 || i == 12
}
fn material() -> Result<CrasurvPlaneStress, String> {
    let entries = [
        [20.0, 200.0, 0.8, 1700.0],
        [30.0, 9.0, 0.33, 78.0],
        [40.0, 26.0, 0.33, 1200.0],
        [50.0, 3.55, 0.21, 277.0],
        [60.0, 0.45, 0.28, 91.2],
    ];
    let mut curves = Vec::new();
    for [a, b, n, cap] in entries {
        curves.push(PlasticWorkHardening::new(a, b, n, cap)?);
    }
    Ok(CrasurvPlaneStress::new(
        [170000.0, 8600.0, 0.3, 4410.0],
        curves
            .try_into()
            .map_err(|_| "five strength curves required")?,
        [
            TensileDamage::new(0.0107, 0.012, 0.999)?,
            TensileDamage::new(0.0095, 0.011, 0.999)?,
        ],
        1.0,
        1.0,
        13.0,
    )?)
}
fn ply_coefficients(degrees: f64) -> [f64; 4] {
    // The original 0, +/-45 and 90 degree plies have exact double-angle
    // identities. Preserve these identities so transforms do not seed
    // artificial normal/shear coupling through one-ULP sin/cos differences.
    let quadrant = degrees / 45.;
    let (sin, cos) = if quadrant.fract() == 0. {
        match quadrant.rem_euclid(4.) as usize {
            0 => (0., 1.),
            1 => (1., 0.),
            2 => (0., -1.),
            _ => (-1., 0.),
        }
    } else {
        (2. * degrees).to_radians().sin_cos()
    };
    [0.5 * (1. + cos), 0.5 * (1. - cos), 0.5 * sin, cos]
}
fn to_ply(e: [f64; 3], degrees: f64) -> [f64; 3] {
    let [cc, ss, cs, difference] = ply_coefficients(degrees);
    [
        cc * e[0] + ss * e[1] + cs * e[2],
        ss * e[0] + cc * e[1] - cs * e[2],
        2. * cs * (e[1] - e[0]) + difference * e[2],
    ]
}
pub fn from_ply(stress: [f64; 3], degrees: f64) -> [f64; 3] {
    let [cc, ss, cs, difference] = ply_coefficients(degrees);
    let [x, y, xy] = stress;
    [
        cc * x + ss * y - 2. * cs * xy,
        ss * x + cc * y + 2. * cs * xy,
        cs * (x - y) + difference * xy,
    ]
}
fn matrix(g: &Q4CrashGeom) -> [[f64; 24]; 8] {
    let mut b = [[0.0; 24]; 8];
    for n in 0..4 {
        for r in 0..3 {
            for a in 0..2 {
                b[r][6 * n + a] = g.membrane_b[8 * r + 2 * n + a];
            }
            for a in 0..3 {
                b[r + 3][6 * n + 2 + a] = g.bending_b[12 * r + 3 * n + a];
            }
        }
        for r in 0..2 {
            for a in 0..3 {
                b[r + 6][6 * n + 2 + a] = g.shear_b[12 * r + 3 * n + a];
            }
        }
    }
    b
}
fn local(g: &Q4CrashGeom, vector: [f64; 24]) -> [f64; 24] {
    let axes = [g.ex, g.ey, g.ez];
    std::array::from_fn(|i| {
        let base = 3 * (i / 3);
        (0..3).map(|d| axes[i % 3][d] * vector[base + d]).sum()
    })
}
fn global(g: &Q4CrashGeom, vector: [f64; 24]) -> [f64; 24] {
    let axes = [g.ex, g.ey, g.ez];
    std::array::from_fn(|i| {
        let base = 3 * (i / 3);
        (0..3).map(|d| axes[d][i % 3] * vector[base + d]).sum()
    })
}
/// Advances every original shell coordinate and all six material layers.
///
/// # Errors
/// Rejects invalid timesteps, degenerate geometry and nonfinite material/dynamic states.
pub fn solve(dt: f64) -> Result<Vec<Sample>, String> {
    if !dt.is_finite()
        || !(1e-7..=1e-4).contains(&dt)
        || (END / dt - (END / dt).round()).abs() > 1e-7
        || (0.001 / dt - (0.001 / dt).round()).abs() > 1e-7
    {
        return Err("invalid LAW25 timestep".into());
    }
    let model = material()?;
    let mut q = [0.0; 24];
    let mut v = [0.0; 24];
    let mut q_correction = [0.; 24];
    let mut v_correction = [0.; 24];
    v[6] = 1.0;
    v[12] = 1.0;
    let mass: [f64; 24] = std::array::from_fn(|i| {
        MASS / 4.0
            * if i % 6 < 3 {
                1.0
            } else {
                AREA / 9.0 + THICKNESS.powi(2) / 12.0
            }
    });
    let mut states = [[CrasurvState::default(); 2]; 3];
    let mut shear = [[[0.0; 2]; 2]; 3];
    let mut hg: [QuadraticHourglass; 3] = std::array::from_fn(|_| QuadraticHourglass::default());
    let mut hg_energy = [0.0; 3];
    let mut hg_stored = [0.0; 3];
    let mut internal = [0.0; 3];
    let mut membrane_work = [0.0; 3];
    let mut bending_work = [0.0; 3];
    let mut internal_correction = [0.; 3];
    let mut membrane_correction = [0.; 3];
    let mut bending_correction = [0.; 3];
    let mut hourglass_correction = [0.; 3];
    let mut work_correction = 0.;
    let mut plastic = 0.0;
    let mut observed_plastic = 0.0;
    let mut viscous_stress = [0.0; 3];
    let mut force = [0.0; 24];
    // Initial prescribed velocity introduces this kinetic energy impulsively.
    let mut work = MASS / 4.0;
    let mut output = Vec::new();
    let steps = (END / dt).round() as usize;
    let stride = (0.001 / dt).round() as usize;
    for step in 0..=steps {
        if step % stride == 0 {
            let centered: [f64; 24] = std::array::from_fn(|i| {
                if step == 0 || fixed(i) {
                    0.0
                } else if imposed(i) {
                    1.0
                } else {
                    v[i] + 0.5 * dt * force[i] / mass[i]
                }
            });
            let kinetic = (0..24)
                .filter(|i| i % 6 < 3)
                .map(|i| 0.5 * mass[i] * centered[i].powi(2))
                .sum();
            let rotation = (0..24)
                .filter(|i| i % 6 >= 3)
                .map(|i| 0.5 * mass[i] * centered[i].powi(2))
                .sum();
            output.push(Sample {
                time: step as f64 * dt,
                displacement: q,
                velocity: centered,
                internal,
                membrane_work,
                bending_work,
                hourglass: hg_energy,
                kinetic,
                rotation,
                external_work: if step == 0 { 0.0 } else { work },
                plastic,
                observed_plastic,
                layer_stress: states.map(|s| s.map(|p| p.stress)),
                layer_work: states.map(|s| s.map(|p| p.normalized_work)),
                layer_damage: states.map(|s| s.map(|p| p.damage)),
                viscous_stress,
            });
        }
        if step == steps {
            break;
        }
        let old_force = force;
        let corners = std::array::from_fn(|n| {
            std::array::from_fn(|a| ORIGINAL[n][a] + q[6 * n + a] + 0.5 * dt * v[6 * n + a])
        });
        let geom = Q4CrashGeom::from_corners_convected_v5(corners, THICKNESS)
            .map_err(|e| e.to_string())?;
        let b = matrix(&geom);
        let lv = local(&geom, v);
        let rates: [f64; 8] = std::array::from_fn(|r| (0..24).map(|i| b[r][i] * lv[i]).sum());
        for i in 0..24 {
            compensated_add(&mut q[i], &mut q_correction[i], dt * v[i]);
        }
        let end = Q4CrashGeom::from_corners_convected_v5(
            std::array::from_fn(|n| std::array::from_fn(|a| ORIGINAL[n][a] + q[6 * n + a])),
            THICKNESS,
        )
        .map_err(|e| e.to_string())?;
        let end_b = matrix(&end);
        force.fill(0.0);
        // PROP/TYPE11 with LAW25 defaults to Dm = 0.05. This numerical
        // membrane stress acts on the shell resultant, not the ply histories.
        // The characteristic speed uses the undamaged orthotropic modulus.
        let wave_modulus = 170000.0 / (1.0 - 0.3 * 0.3 * 8600.0 / 170000.0);
        let viscosity =
            2.0_f64.sqrt() * 0.05 * (wave_modulus / DENSITY).sqrt() * geom.area.sqrt() * DENSITY;
        let previous_viscous = viscous_stress;
        viscous_stress = [
            viscosity * (rates[0] + 0.5 * rates[1]),
            viscosity * (rates[1] + 0.5 * rates[0]),
            viscosity * rates[2] / 3.0,
        ];
        for e in 0..3 {
            let mut resultants = [0.0; 8];
            for p in 0..2 {
                let z = if p == 0 { -1.5 } else { 1.5 };
                let inc = std::array::from_fn(|a| dt * (rates[a] + z * rates[a + 3]));
                let old = states[e][p];
                let next = model.advance(&old, to_ply(inc, ANGLES[e][p]))?;
                let old_stress = from_ply(old.stress, ANGLES[e][p]);
                let stress = from_ply(next.stress, ANGLES[e][p]);
                for a in 0..3 {
                    resultants[a] += 3.0 * stress[a];
                    resultants[a + 3] += 3.0 * z * stress[a];
                    let mean = geom.area * 3.0 * 0.5 * (old_stress[a] + stress[a]);
                    let membrane = mean * dt * rates[a];
                    let bending = mean * dt * z * rates[a + 3];
                    compensated_add(&mut membrane_work[e], &mut membrane_correction[e], membrane);
                    compensated_add(&mut bending_work[e], &mut bending_correction[e], bending);
                    compensated_add(
                        &mut internal[e],
                        &mut internal_correction[e],
                        membrane + bending,
                    );
                }
                plastic += geom.area * 3.0 * (next.normalized_work - old.normalized_work);
                // MULAWC's generic global diagnostic treats LAW25's normalized
                // work history as PLA and multiplies its increment by Mises
                // stress. Keep that observable separate from physical work.
                let mises = |s: [f64; 3]| {
                    (s[0] * s[0] + s[1] * s[1] - s[0] * s[1] + 3.0 * s[2] * s[2]).sqrt()
                };
                observed_plastic += geom.area
                    * 3.0
                    * 0.5
                    * (mises(old.stress) + mises(next.stress))
                    * (next.normalized_work - old.normalized_work);
                // Material-axis transverse stresses use unilateral directional
                // stiffness: G31 follows damage 1 and G23 follows damage 2.
                let (sin, cos) = ANGLES[e][p].to_radians().sin_cos();
                let ds = [
                    dt * (cos * rates[6] + sin * rates[7]),
                    dt * (-sin * rates[6] + cos * rates[7]),
                ];
                let previous = shear[e][p];
                for a in 0..2 {
                    let old_retention = if old.stress[a] >= 0.0 {
                        1.0 - old.damage[a]
                    } else {
                        1.0
                    };
                    // Initiation occurs after constitutive stresses. Only a
                    // previously active crack changes stiffness in this step.
                    let damage = if old.damage[a] > 0.0 {
                        next.damage[a]
                    } else {
                        old.damage[a]
                    };
                    let retention = if old.stress[a] >= 0.0 {
                        1.0 - damage
                    } else {
                        1.0
                    };
                    let modulus = (5.0 / 6.0) * 4410.0;
                    shear[e][p][a] = if old.work_failed {
                        0.8 * previous[a]
                    } else {
                        (previous[a] / (modulus * old_retention) + ds[a]) * modulus * retention
                    };
                    let work = geom.area * 3.0 * 0.5 * (previous[a] + shear[e][p][a]) * ds[a];
                    compensated_add(&mut internal[e], &mut internal_correction[e], work);
                    compensated_add(&mut membrane_work[e], &mut membrane_correction[e], work);
                }
                resultants[6] += 3.0 * (cos * shear[e][p][0] - sin * shear[e][p][1]);
                resultants[7] += 3.0 * (sin * shear[e][p][0] + cos * shear[e][p][1]);
                states[e][p] = next;
            }
            for a in 0..3 {
                resultants[a] += THICKNESS * viscous_stress[a];
                let work = geom.area
                    * THICKNESS
                    * 0.5
                    * (previous_viscous[a] + viscous_stress[a])
                    * dt
                    * rates[a];
                compensated_add(&mut membrane_work[e], &mut membrane_correction[e], work);
                compensated_add(&mut internal[e], &mut internal_correction[e], work);
            }
            let nu21 = 0.3 * 8600.0 / 170000.0;
            let young = 170000.0 / (1.0 - 0.3 * nu21);
            let nu = (0.3_f64 * nu21).sqrt();
            let sf = (5.0 / 6.0) / (3.0 * (1.0 + nu));
            let gs = geom.area.powi(2)
                * (0..2)
                    .map(|i| {
                        geom.membrane_b[2 * i].powi(2) + geom.membrane_b[8 + 2 * i + 1].powi(2)
                    })
                    .sum::<f64>();
            let km = 0.01 * 0.5 * 0.25 * young * THICKNESS;
            let kt = 0.01 * 0.5 * 0.25 * young * sf * THICKNESS.powi(3) / gs;
            let cm = 0.01 * 0.5 * 25.0 * DENSITY * THICKNESS * geom.area.sqrt();
            let ct = 0.01 * 0.5 * 25.0 * DENSITY * sf.sqrt() * THICKNESS.powi(2);
            let cr = 0.01
                * 0.5
                * 25.0
                * DENSITY
                * (3.0_f64.sqrt() / 24.0)
                * THICKNESS.powi(2)
                * geom.area;
            let hr = hg[e].advance(&geom, &lv, dt, [km, km, kt], [cm, cm, ct, cr, cr]);
            compensated_add(
                &mut hg_energy[e],
                &mut hourglass_correction[e],
                hr.dissipated_increment + hr.stored_energy - hg_stored[e],
            );
            hg_stored[e] = hr.stored_energy;
            let lf = std::array::from_fn(|i| {
                end.area * (0..8).map(|r| end_b[r][i] * resultants[r]).sum::<f64>() + hr.forces[i]
            });
            let gf = global(&end, lf);
            for i in 0..24 {
                force[i] += gf[i];
            }
        }
        compensated_add(
            &mut work,
            &mut work_correction,
            0.5 * dt * (old_force[6] + old_force[12] + force[6] + force[12]),
        );
        for i in 0..24 {
            if fixed(i) {
                v[i] = 0.0;
            } else if imposed(i) {
                v[i] = 1.0;
            } else {
                compensated_add(&mut v[i], &mut v_correction[i], -dt * force[i] / mass[i]);
            }
        }
        if !q.iter().chain(&v).chain(&force).all(|x| x.is_finite()) {
            return Err(format!("nonfinite state at step {step}"));
        }
    }
    Ok(output)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_coordinates_mass_and_constraints() {
        assert!((MASS - 51.2325).abs() < 1e-12);
        assert_eq!((0..24).filter(|&i| !fixed(i) && !imposed(i)).count(), 14);
        let q = std::array::from_fn(|i| i as f64);
        let g = Q4CrashGeom::from_corners_convected_v5(ORIGINAL, THICKNESS).unwrap();
        assert_eq!(global(&g, local(&g, q)), q);
        assert!(solve(f64::NAN).is_err());
    }
    #[test]
    fn skewed_frame_transform_preserves_vector_work() {
        let mut corners = ORIGINAL;
        corners[2][0] += 3.;
        corners[3][1] += 0.2;
        let g = Q4CrashGeom::from_corners_convected_v5(corners, THICKNESS).unwrap();
        let velocity = std::array::from_fn(|i| (i as f64 + 0.3).sin());
        let force = std::array::from_fn(|i| (i as f64 - 0.7).cos());
        let local_velocity = local(&g, velocity);
        let global_force = global(&g, force);
        let power = (0..24).map(|i| local_velocity[i] * force[i]).sum::<f64>();
        let transformed = (0..24).map(|i| velocity[i] * global_force[i]).sum::<f64>();
        assert!((power - transformed).abs() < 1e-13);
        let recovered = global(&g, local_velocity);
        assert!((0..24).all(|i| (recovered[i] - velocity[i]).abs() < 1e-14));
    }

    #[test]
    fn original_ply_angles_preserve_exact_tensor_symmetries() {
        assert_eq!(to_ply([3., -7., 5.], 90.), [-7., 3., -5.]);
        assert_eq!(to_ply([3., -7., 5.], 45.), [0.5, -4.5, -10.]);
        let stress = [10., 10., 0.];
        for angle in [-90., -45., 0., 45., 90., 135., 180.] {
            assert_eq!(from_ply(stress, angle), stress);
        }
    }

    #[test]
    fn ply_transform_preserves_work() {
        let e = [0.01, -0.02, 0.03];
        let s = [40.0, -50.0, 60.0];
        for a in [-45.0, 0.0, 17.3, 45.0, 90.0] {
            let local_e = to_ply(e, a);
            let global_s = from_ply(s, a);
            let lhs = (0..3).map(|i| local_e[i] * s[i]).sum::<f64>();
            let rhs = (0..3).map(|i| e[i] * global_s[i]).sum::<f64>();
            assert!((lhs - rhs).abs() < 1e-14);
        }
    }
}
