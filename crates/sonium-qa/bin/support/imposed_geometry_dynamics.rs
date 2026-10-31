//! Full spatial elastic-shell evolution for the original FGEO fixture.
//!
//! All nodes, rotations, mass-scaling controls, and shell connectivity remain.
//! This driver is diagnostic until independent full-history convergence passes.

// Rust guideline compliant 2026-02-21
#[path = "shell_hourglass.rs"]
mod shell_hourglass;
use super::native::{DENSITY, END, Model, POISSON, YOUNG};
use sonium_fem::physics::solid::{
    plasticity::update::{StressUpdate, StressUpdateModel},
    shell::crash::{
        DefShell, ElasticShearHook, HourglassParams, LayerStates, Q4CrashGeom, q4_crash_forces,
    },
};
use std::collections::BTreeMap;

struct Elastic;
impl StressUpdateModel for Elastic {
    type State = [f64; 6];
    type StrainIncrement = [f64; 6];
    fn update(&self, state: &Self::State, strain: &Self::StrainIncrement) -> StressUpdate {
        let mu = YOUNG / (2. * (1. + POISSON));
        let lambda = YOUNG * POISSON / ((1. + POISSON) * (1. - 2. * POISSON));
        let mut tangent = [0.; 36];
        for i in 0..3 {
            for j in 0..3 {
                tangent[6 * i + j] = lambda + if i == j { 2. * mu } else { 0. };
            }
        }
        for i in 3..6 {
            tangent[7 * i] = mu;
        }
        StressUpdate {
            stress: std::array::from_fn(|i| {
                state[i] + (0..6).map(|j| tangent[6 * i + j] * strain[j]).sum::<f64>()
            }),
            tangent,
            delta_equiv_plastic_strain: 0.,
            yielding: false,
        }
    }
    fn commit(&self, state: &mut Self::State, update: &StressUpdate) {
        *state = update.stress;
    }
}

fn local(g: &Q4CrashGeom, v: [f64; 3]) -> [f64; 3] {
    [g.ex, g.ey, g.ez].map(|a| (0..3).map(|d| a[d] * v[d]).sum())
}
fn global(g: &Q4CrashGeom, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|d| g.ex[d] * v[0] + g.ey[d] * v[1] + g.ez[d] * v[2])
}

/// Original assembled nodal inertia and stability stiffness, before scaling.
#[derive(Debug, serde::Serialize)]
pub struct Inertia {
    pub node_ids: Vec<usize>,
    pub physical: Vec<[f64; 2]>,
    pub scaled: Vec<[f64; 2]>,
    pub stiffness: Vec<[f64; 2]>,
}

fn shell_stiffness(g: &Q4CrashGeom, initial: bool) -> [f64; 2] {
    let b: [f64; 2] = std::array::from_fn(|i| {
        0.25 * ((g.local[i + 2].0 - g.local[i].0).powi(2)
            + (g.local[i + 2].1 - g.local[i].1).powi(2))
    });
    // CHVIS3: first-cycle DT1C=0 removes the hourglass stiffness contribution.
    // hm_read_prop01 maps ISHELL=1 to IHBE=1; with ISMSTR=2, CHVIS3
    // projects the translational pattern and uses its maximum squared entry.
    let hg = if initial {
        0.
    } else {
        let modal = g.gamma.iter().map(|v| v * v).fold(0., f64::max);
        let transverse_ratio = 5. / (18. * (1. + POISSON) * (b[0] + b[1]));
        modal * 0.5 * YOUNG * 0.01 / 4. * transverse_ratio.max(1.)
    };
    let k = b[0].max(b[1]) * YOUNG / ((1. - POISSON * POISSON) * g.area) + hg;
    [k, k * (1. / 12. + g.area / 9.)]
}

fn scale_inertia(mass: &mut [[f64; 2]], stiffness: &[[f64; 2]]) {
    // Original /DT/NODA/CST/0 target .002, factor .9; DTNODA safety factor.
    let factor = 0.5 * (0.002_f64 / 0.9).powi(2) * 1.00001;
    for (m, k) in mass.iter_mut().zip(stiffness) {
        for d in 0..2 {
            if 0.9 * (2. * m[d] / k[d]).sqrt() < 0.002 {
                m[d] = k[d] * factor;
            }
        }
    }
}

/// Assembles complete initial translational and rotary inertia and applies original scaling.
///
/// # Errors
/// Rejects invalid original shell geometry.
pub fn initial_inertia(model: &Model) -> Result<Inertia, String> {
    let ids: Vec<_> = model.nodes.keys().copied().collect();
    let index: BTreeMap<_, _> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    let mut physical = vec![[0.; 2]; ids.len()];
    let mut stiffness = physical.clone();
    for shell in &model.shells {
        let g = Q4CrashGeom::from_corners(shell.nodes.map(|id| model.nodes[&id]), 1.)
            .map_err(|e| e.to_string())?;
        let k = shell_stiffness(&g, true);
        let m = DENSITY * g.area / 4.;
        for id in shell.nodes {
            let n = index[&id];
            physical[n][0] += m;
            physical[n][1] += m * (1. / 12. + g.area / 9.);
            for d in 0..2 {
                stiffness[n][d] += k[d];
            }
        }
    }
    let mut scaled = physical.clone();
    scale_inertia(&mut scaled, &stiffness);
    Ok(Inertia {
        node_ids: ids,
        physical,
        scaled,
        stiffness,
    })
}

#[derive(Debug, serde::Serialize)]
pub struct Sample {
    pub time: f64,
    pub internal: f64,
    pub hourglass: f64,
    pub kinetic: f64,
    pub rotation: f64,
    pub external: f64,
    pub mass: f64,
    pub added_mass: f64,
    pub momentum: [f64; 3],
    pub balance: f64,
    /// Kinetic energy introduced by changing mass, kept separate from boundary work.
    pub scaling_work: f64,
    pub observed: BTreeMap<usize, [f64; 6]>,
}

#[derive(Debug, serde::Serialize)]
pub struct Solution {
    pub samples: Vec<Sample>,
    pub node_ids: Vec<usize>,
    pub displacement: Vec<[f64; 6]>,
    pub velocity: Vec<[f64; 6]>,
    pub inertia: Vec<[f64; 2]>,
    pub max_work_residual: f64,
}

impl Sample {
    /// Maps every original physical observation and rejects unknown names.
    pub fn channel(&self, name: &str) -> Option<f64> {
        Some(match name {
            "INTERNAL ENERGY" => self.internal,
            "HOURGLASS ENERGY" => self.hourglass,
            "KINETIC ENERGY" => self.kinetic,
            "ROTATION ENERGY" => self.rotation,
            "EXTERNAL WORK" => self.external,
            "NO NAME" => self.balance,
            "MASS" => self.mass,
            "ADDED MASS" => self.added_mass,
            "PERCENTAGE ADDED MASS" => 100. * self.added_mass / (self.mass - self.added_mass),
            "X-MOMENTUM" => self.momentum[0],
            "Y-MOMENTUM" => self.momentum[1],
            "Z-MOMENTUM" => self.momentum[2],
            "PLASTIC WORK"
            | "SPRING ENERGY"
            | "CONTACT ENERGY"
            | "DAMPING CONTACT ENERGY"
            | "ELASTIC CONTACT ENERGY"
            | "FRICTIONAL CONTACT ENERGY"
            | "INLET ENERGY"
            | "INLET MASS"
            | "OUTLET ENERGY"
            | "OUTLET MASS" => 0.,
            _ => {
                let (prefix, slot) = name.rsplit_once(" ~")?;
                let id = prefix.strip_prefix("NULL ")?.parse::<usize>().ok()?;
                let slot = slot.parse::<usize>().ok()?.checked_sub(1)?;
                return self.observed.get(&id)?.get(slot).copied();
            }
        })
    }
}

/// Integrates every original spatial degree of freedom through the complete run.
///
/// # Errors
/// Rejects invalid steps, nonfinite states, failed material updates, or bad geometry.
pub fn solve(model: &Model, dt: f64, output: f64) -> Result<Solution, String> {
    if !dt.is_finite()
        || dt <= 0.
        || dt > 0.002
        || !output.is_finite()
        || output <= 0.
        || END / dt > 1e7
    {
        return Err("invalid original FGEO integration step".into());
    }
    let steps = (END / dt).ceil() as usize;
    let dt = END / steps as f64;
    let initial = initial_inertia(model)?;
    let ids = initial.node_ids;
    let index: BTreeMap<_, _> = ids.iter().enumerate().map(|(i, &n)| (n, i)).collect();
    let original: Vec<_> = ids.iter().map(|id| model.nodes[id]).collect();
    let mut x = original.clone();
    let connections: Vec<_> = model
        .shells
        .iter()
        .map(|s| s.nodes.map(|id| index[&id]))
        .collect();
    let targets: Vec<_> = ids.iter().map(|id| model.target.get(id).copied()).collect();
    let mut mass = initial.scaled;
    let physical_mass: f64 = initial.physical.iter().map(|m| m[0]).sum();
    let mut u = vec![[0.; 6]; ids.len()];
    let mut v = u.clone();
    let mut force = u.clone();
    let mut physical = u.clone();
    let mut stabilization = u.clone();
    // Two Gauss points integrate the original linear elastic membrane/bending
    // section exactly; NPT=0 selects analytical elastic section integration.
    let mut layers = (0..model.shells.len())
        .map(|_| LayerStates::new([0.; 6], 2, 1.).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let mut hg = vec![shell_hourglass::Hourglass::default(); model.shells.len()];
    let def = DefShell::from_flags(1, 2, 0, 0, 0, 2).map_err(|e| e.to_string())?;
    let shear = ElasticShearHook::new(YOUNG / (2. * (1. + POISSON)));
    let (mut internal, mut hourglass, mut external, mut scaling_work) = (0., 0., 0., 0.);
    let (mut next_output, mut max_work_residual) = (0., 0_f64);
    let mut samples = Vec::new();
    for step in 0..=steps {
        let time = step as f64 * dt;
        let kinetic: f64 = v
            .iter()
            .zip(&mass)
            .map(|(v, m)| 0.5 * m[0] * v[..3].iter().map(|a| a * a).sum::<f64>())
            .sum();
        let rotation: f64 = v
            .iter()
            .zip(&mass)
            .map(|(v, m)| 0.5 * m[1] * v[3..].iter().map(|a| a * a).sum::<f64>())
            .sum();
        let balance = internal + hourglass + kinetic + rotation - external;
        max_work_residual = max_work_residual.max((balance - scaling_work).abs());
        if time + dt * 1e-6 >= next_output || step == steps {
            let total: f64 = mass.iter().map(|m| m[0]).sum();
            let observed = model
                .observed_nodes
                .iter()
                .map(|&id| {
                    let n = index[&id];
                    (
                        id,
                        std::array::from_fn(|d| if d < 3 { u[n][d] } else { v[n][d - 3] }),
                    )
                })
                .collect();
            samples.push(Sample {
                time,
                internal,
                hourglass,
                kinetic,
                rotation,
                external,
                mass: total,
                added_mass: total - physical_mass,
                momentum: std::array::from_fn(|d| {
                    v.iter().zip(&mass).map(|(v, m)| m[0] * v[d]).sum()
                }),
                balance,
                scaling_work,
                observed,
            });
            next_output += output;
        }
        if step == steps {
            break;
        }
        let next_time = (step + 1) as f64 * dt;
        let [motion, rate] = model.motion(next_time)?;
        let mut half = v.clone();
        let mut delta = u.clone();
        for n in 0..ids.len() {
            for d in 0..6 {
                if d < 3 && targets[n].is_some() {
                    let target = targets[n].unwrap();
                    let desired = motion * (target[d] - original[n][d]);
                    delta[n][d] = desired - u[n][d];
                    half[n][d] = delta[n][d] / dt;
                } else {
                    half[n][d] -= 0.5 * dt * force[n][d] / mass[n][usize::from(d >= 3)];
                    delta[n][d] = dt * half[n][d];
                }
            }
        }
        let mid: Vec<[f64; 3]> = x
            .iter()
            .enumerate()
            .map(|(n, p)| std::array::from_fn(|d| p[d] + 0.5 * delta[n][d]))
            .collect();
        let mut new_physical = vec![[0.; 6]; ids.len()];
        let mut new_hg = new_physical.clone();
        let mut stiffness = vec![[0.; 2]; ids.len()];
        for (i, nodes) in connections.iter().copied().enumerate() {
            // No /SHFRA override: CNVEC3 uses the symmetric V5 frame.
            let g = Q4CrashGeom::from_corners_convected_v5(nodes.map(|n| mid[n]), 1.)
                .map_err(|e| format!("shell {} at {time}: {e}", model.shells[i].id))?;
            // ISHELL=1/ISMSTR=2 retains the projected translational pattern.
            let mut vel = [0.; 24];
            for (a, n) in nodes.into_iter().enumerate() {
                for block in 0..2 {
                    let lv = local(&g, std::array::from_fn(|d| half[n][3 * block + d]));
                    for d in 0..3 {
                        vel[6 * a + 3 * block + d] = lv[d];
                    }
                }
            }
            let out = q4_crash_forces(
                &g,
                &mut layers[i],
                &Elastic,
                &def,
                &[0.; 24],
                &vel,
                dt,
                &HourglassParams::default(),
                &shear,
            )
            .map_err(|e| e.to_string())?;
            let diagonal = 0.25
                * ((g.local[2].0 - g.local[0].0).powi(2)
                    + (g.local[2].1 - g.local[0].1).powi(2)
                    + (g.local[3].0 - g.local[1].0).powi(2)
                    + (g.local[3].1 - g.local[1].1).powi(2));
            let factor = (5. / (18. * (1. + POISSON))).sqrt();
            let km = 0.5 * YOUNG * 0.01 / 4.;
            let kw = km * factor * factor / diagonal;
            let qm = DENSITY * 100. * 0.5 * 0.01 * g.area.sqrt() / 4.;
            let qw = DENSITY * 100. * 0.5 * 0.01 * factor / 4.;
            let qr = shell_hourglass::rotational_quadratic(DENSITY, 0.01, 1., g.area);
            let response = hg[i].advance(&g, &vel, dt, [km, km, kw], [qm, qm, qw, qr, qr]);
            let k = shell_stiffness(&g, false);
            for (a, n) in nodes.into_iter().enumerate() {
                for block in 0..2 {
                    let f = global(
                        &g,
                        std::array::from_fn(|d| out.forces[6 * a + 3 * block + d]),
                    );
                    let h = global(
                        &g,
                        std::array::from_fn(|d| response.forces[6 * a + 3 * block + d]),
                    );
                    for d in 0..3 {
                        new_physical[n][3 * block + d] += f[d];
                        new_hg[n][3 * block + d] += h[d];
                    }
                    stiffness[n][block] += k[block];
                }
            }
        }
        let old_mass = mass.clone();
        scale_inertia(&mut mass, &stiffness);
        for n in 0..ids.len() {
            for d in 0..6 {
                let a = usize::from(d >= 3);
                let next_force = new_physical[n][d] + new_hg[n][d];
                internal += 0.5 * (physical[n][d] + new_physical[n][d]) * delta[n][d];
                hourglass += 0.5 * (stabilization[n][d] + new_hg[n][d]) * delta[n][d];
                scaling_work += 0.5 * (mass[n][a] - old_mass[n][a]) * half[n][d] * half[n][d];
                if d < 3 && targets[n].is_some() {
                    let new_v = rate * (targets[n].unwrap()[d] - original[n][d]);
                    external += 0.5 * (force[n][d] + next_force) * delta[n][d]
                        + 0.5 * mass[n][0] * (new_v * new_v - v[n][d] * v[n][d]);
                    v[n][d] = new_v;
                } else {
                    v[n][d] = half[n][d] - 0.5 * dt * next_force / mass[n][a];
                }
                u[n][d] += delta[n][d];
                if d < 3 {
                    x[n][d] = original[n][d] + u[n][d];
                }
                force[n][d] = next_force;
            }
        }
        physical = new_physical;
        stabilization = new_hg;
        if !u.iter().chain(&v).flatten().all(|v| v.is_finite()) || !internal.is_finite() {
            return Err(format!("nonfinite full FGEO state at {next_time}"));
        }
    }
    Ok(Solution {
        samples,
        node_ids: ids,
        displacement: u,
        velocity: v,
        inertia: mass,
        max_work_residual,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projected_pattern_preserves_affine_motion_and_original_stability_stiffness() {
        let g = Q4CrashGeom::from_corners_convected_v5(
            [[0., 0., 0.], [2., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
            1.,
        )
        .unwrap();
        // This trapezoid has max(gamma^2)=16/9. CHVIS3's elastic
        // contribution is (16/9)*(E*Hm*HELAS/4)=7/15.
        let increment = shell_stiffness(&g, false)[0] - shell_stiffness(&g, true)[0];
        assert!((increment - 7. / 15.).abs() < 1e-12);
        let mut v = [0.; 24];
        for (n, (x, y)) in g.local.iter().enumerate() {
            v[6 * n] = 1. + 2. * x - 3. * y;
        }
        let response = shell_hourglass::Hourglass::default().advance(&g, &v, 0.1, [1.; 3], [1.; 5]);
        assert!(response.forces.iter().all(|f| f.abs() < 1e-12));
    }
}
