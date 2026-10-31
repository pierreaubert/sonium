//! Native spatial model of miniqa OPTIONS/damp/new_test_v11.
//!
//! Both 15-ply panels, all 264 shell DOFs, six cylindrical walls, prescribed
//! punch motion, sliding supports and the finite damping window are retained.
//! Damage/plasticity is not active in this elastic implementation: a material
//! domain check must pass before its histories can establish parity. The default
//! damping law reproduces the original timestep cap; fixed Rayleigh damping is
//! retained only as an explicit diagnostic option.

// Rust guideline compliant 2026-02-21

use sonium_fem::physics::solid::{
    composites::{Laminate, OrthotropicPly},
    contact::cylinder::RigidCylinder,
    shell::{CorotationalQuadShellForm, QuadShellElement, ShellSection},
};
use sonium_fem::{forms::NonlinearElementForm, mesh::Point};

pub const END: f64 = 1.001;
const N: usize = 264;
const THICKNESS: f64 = 1.95;
const DAMPING: f64 = 0.0016;

/// A physical snapshot, independent of any reference response.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Sample {
    pub time: f64,
    pub internal: [f64; 2],
    pub kinetic: [f64; 2],
    pub rotation: [f64; 2],
    pub wall_impulse: [[f64; 3]; 6],
    pub wall_work: f64,
    pub contact_loss: f64,
    pub damping_work: f64,
    pub projection_energy: f64,
    pub max_ply_strain: f64,
    /// Center membrane strain and curvature for shell IDs 5, 6, 15, 16.
    pub strains: [[f64; 6]; 4],
    /// Original shell DEF/E1/E2/K1/K2/SIG_1/SIG_15 ordering.
    pub shells: [[f64; 25]; 4],
    pub momentum: [[f64; 3]; 2],
    pub hourglass: [f64; 2],
}

fn points() -> Vec<Point> {
    (0..44)
        .map(|node| {
            let panel = node / 22;
            let local = node % 22;
            Point::new_3d(
                10.0 * (local / 2) as f64,
                10.0 * (local % 2) as f64,
                50.0 * panel as f64,
            )
        })
        .collect()
}

fn constrained(dof: usize) -> bool {
    let node = (dof / 6) % 22;
    node / 2 == 5 && matches!(dof % 6, 0 | 4 | 5)
}

/// Integrate the original physical duration using a native fixed timestep.
///
/// The first-order kick/drift/contact scheme requires timestep refinement.
/// Projection energy is reported explicitly, never hidden as material damping.
///
/// # Errors
/// Returns an error for a timestep that does not divide the duration, nonfinite
/// evolution, or departure from the material's undamaged elastic strain domain.
pub fn solve(
    dt: f64,
    output_interval: f64,
    one_point: bool,
    rayleigh_diagnostic: bool,
) -> Result<Vec<Sample>, String> {
    let steps = (END / dt).round() as usize;
    let stride = (output_interval / dt).round() as usize;
    if !output_interval.is_finite()
        || output_interval <= 0.0
        || !dt.is_finite()
        || dt <= 0.0
        || stride == 0
        || ((steps as f64) * dt - END).abs() > 1e-12
    {
        return Err("native timestep must divide the full duration".into());
    }
    let points = points();
    let ply = OrthotropicPly {
        e1: 131563.0,
        e2: 10581.0,
        g12: 5466.0,
        nu12: 0.345,
        thickness: 0.13,
        // Element local X is global Y; material fiber direction is global X.
        angle_rad: std::f64::consts::FRAC_PI_2,
    };
    let mut abd = Laminate {
        plies: vec![ply; 15],
    }
    .stiffness_abd();
    // The original SH_SANDW property has one material point per ply.
    // Integrate z^2 with those fifteen midpoint weights, rather than using
    // the exact within-ply bending integral returned by stiffness_abd().
    abd.d = [[0.0; 3]; 3];
    let qbar = ply.transformed_stiffness();
    for layer in 0..15 {
        let z = -0.5 * THICKNESS + (layer as f64 + 0.5) * ply.thickness;
        for i in 0..3 {
            for j in 0..3 {
                abd.d[i][j] += ply.thickness * z * z * qbar[i][j];
            }
        }
    }
    let shear = (5.0 / 6.0) * 5466.0 * THICKNESS;
    let flatten = |a: [[f64; 3]; 3]| std::array::from_fn(|i| a[i / 3][i % 3]);
    let mut elements = Vec::new();
    let mut local_stiffness = Vec::new();
    let mut mass = [0.0; N];
    let mut element_masses = Vec::new();
    for panel in 0..2 {
        for x in 0..10 {
            let left = 22 * panel + 2 * x;
            let nodes = [left, left + 1, left + 3, left + 2];
            let e = QuadShellElement::from_points_with_section(
                nodes,
                &points[nodes[0]],
                &points[nodes[1]],
                &points[nodes[2]],
                &points[nodes[3]],
                ShellSection::new(131563.0, 0.345, THICKNESS, 0.00103),
            );
            let mut m = e.mass_global();
            // Original default shell rotary inertia includes area/9 (starter
            // coque/cinmas.F, INER_9_12=0 and IHBE<11). Preserve this numerical
            // inertia in the parity fixture; the library's physical mass stays
            // unchanged. The through-thickness contribution is already in m.
            for node in 0..4 {
                for rotation in 3..6 {
                    let i = 6 * node + rotation;
                    m[24 * i + i] += m[24 * (6 * node) + 6 * node] * e.area / 9.0;
                }
            }
            let dofs = e.global_dofs();
            for i in 0..24 {
                mass[dofs[i]] += m[24 * i + i];
            }
            element_masses.push(std::array::from_fn::<_, 24, _>(|i| m[24 * i + i]));
            let stiffness = if one_point {
                let geometry = sonium_fem::physics::solid::shell::crash::Q4CrashGeom::from_quad(&e)
                    .map_err(|error| error.to_string())?;
                let local = geometry.laminate_stiffness(&abd, shear);
                let mut global = vec![0.0; 24 * 24];
                for i in 0..24 {
                    for j in 0..24 {
                        for a in 0..3 {
                            for b in 0..3 {
                                global[24 * i + j] += e.rotation[3 * (i % 3) + a]
                                    * local[24 * (3 * (i / 3) + a) + 3 * (j / 3) + b]
                                    * e.rotation[3 * (j % 3) + b];
                            }
                        }
                    }
                }
                global
            } else {
                e.stiffness_global_general(&flatten(abd.a), &flatten(abd.b), &flatten(abd.d), shear)
            };
            local_stiffness.push((dofs, stiffness));
            elements.push(e);
        }
    }
    // One-point mode uses the original integration rule; its separate type-4
    // hourglass forces and energies are updated in the explicit loop.
    let form = if one_point {
        CorotationalQuadShellForm::new_one_point_layered(elements, &vec![(abd, shear); 20], N)
    } else {
        CorotationalQuadShellForm::new_layered(elements, &vec![(abd, shear); 20], N)
    };
    let mut q = [0.0; N];
    let mut v = [0.0_f64; N];
    let mut previous_force = [0.0; N];
    let mut hg_states =
        vec![sonium_fem::physics::solid::shell::crash::QuadraticHourglass::default(); 20];
    let mut hg_stored = [0.0; 20];
    let mut hg_dissipated = [0.0; 20];
    let mut membrane_dissipated = [0.0; 20];
    let mut viscous_stress = [[0.0; 3]; 20];
    let mut impulse = [[0.0; 3]; 6];
    let mut wall_work = 0.0;
    let mut contact_loss = 0.0;
    let mut damping_work = 0.0;
    let mut projection_energy = 0.0;
    let mut max_ply_strain: f64 = 0.0;
    let energy = |q: &[f64]| {
        (0..20)
            .map(|e| form.element_strain_energy(e, q))
            .sum::<f64>()
    };
    let mut output = Vec::new();
    for step in 0..=steps {
        let time = step as f64 * dt;
        // Guard the elastic domain at every step, including the final state.
        // The conservative stress bound uses the largest modulus and the
        // smallest original strength (20); it is stricter than the ply criteria.
        for e in 0..20 {
            let gauss = 1.0 / 3.0_f64.sqrt();
            let points = [
                (-gauss, -gauss),
                (-gauss, gauss),
                (gauss, -gauss),
                (gauss, gauss),
            ];
            let integration_points = if one_point {
                &[(0.0, 0.0)][..]
            } else {
                &points[..]
            };
            for &(xi, eta) in integration_points {
                let strain = form.element_strain(e, &q, xi, eta);
                for i in 0..3 {
                    max_ply_strain = max_ply_strain.max(
                        strain.membrane[i].abs() + 0.5 * THICKNESS * strain.curvature[i].abs(),
                    );
                }
                for value in strain.shear {
                    max_ply_strain = max_ply_strain.max(value.abs());
                }
            }
        }
        if max_ply_strain >= 0.0055 || 3.0 * 131563.0 * max_ply_strain >= 20.0 {
            return Err("native state leaves the conservatively bounded elastic domain".into());
        }
        if step % stride == 0 || step == steps {
            let mut sample = Sample {
                time,
                internal: [0.0; 2],
                kinetic: [0.0; 2],
                rotation: [0.0; 2],
                wall_impulse: impulse,
                wall_work,
                contact_loss,
                damping_work,
                projection_energy,
                max_ply_strain,
                strains: [[0.0; 6]; 4],
                shells: [[0.0; 25]; 4],
                momentum: [[0.0; 3]; 2],
                hourglass: std::array::from_fn(|panel| {
                    (10 * panel..10 * (panel + 1))
                        .map(|e| hg_stored[e] + hg_dissipated[e])
                        .sum()
                }),
            };
            for (e, (dofs, _)) in local_stiffness.iter().enumerate() {
                sample.internal[e / 10] +=
                    form.element_strain_energy(e, &q) + membrane_dissipated[e];
                for i in 0..24 {
                    let ke = 0.5 * element_masses[e][i] * v[dofs[i]].powi(2);
                    if i % 6 < 3 {
                        sample.kinetic[e / 10] += ke;
                        sample.momentum[e / 10][i % 6] += element_masses[e][i] * v[dofs[i]];
                    } else {
                        sample.rotation[e / 10] += ke;
                    }
                }
            }
            for (slot, e) in [4, 5, 14, 15].into_iter().enumerate() {
                let strain = form.element_strain(e, &q, 0.0, 0.0);
                sample.strains[slot][..3].copy_from_slice(&strain.membrane);
                sample.strains[slot][3..].copy_from_slice(&strain.curvature);
                let values = &mut sample.shells[slot];
                let qbar = ply.transformed_stiffness();
                for i in 0..3 {
                    values[i] = (0..3).map(|j| qbar[i][j] * strain.membrane[j]).sum::<f64>()
                        + viscous_stress[e][i];
                    values[3 + i] = (0..3)
                        .map(|j| abd.d[i][j] * strain.curvature[j])
                        .sum::<f64>()
                        / THICKNESS.powi(2);
                }
                let membrane_energy = 0.5
                    * 100.0
                    * (0..3)
                        .map(|i| {
                            (0..3)
                                .map(|j| strain.membrane[i] * abd.a[i][j] * strain.membrane[j])
                                .sum::<f64>()
                        })
                        .sum::<f64>();
                let shear_energy =
                    0.5 * 100.0 * shear * strain.shear.iter().map(|v| v * v).sum::<f64>();
                values[6] = membrane_energy + shear_energy + membrane_dissipated[e];
                values[7] = 0.5
                    * 100.0
                    * (0..3)
                        .map(|i| {
                            (0..3)
                                .map(|j| strain.curvature[i] * abd.d[i][j] * strain.curvature[j])
                                .sum::<f64>()
                        })
                        .sum::<f64>();
                values[8] = 1.0;
                // DEF ends with minimum/maximum equivalent plastic strains.
                values[9] = 0.0;
                values[10] = 0.0;
                values[11] = strain.membrane[0];
                values[12] = strain.membrane[1];
                values[13] = strain.curvature[0];
                values[14] = strain.curvature[1];
                for (layer, z) in [-0.91, 0.91].into_iter().enumerate() {
                    for i in 0..3 {
                        values[15 + 5 * layer + i] = (0..3)
                            .map(|j| qbar[i][j] * (strain.membrane[j] + z * strain.curvature[j]))
                            .sum();
                    }
                    // TH/SHEL SIG_n applies the ply-axis shear rotation. For this
                    // 90-degree layup both reported shears have the opposite sign
                    // from element SH1/SH2; thcoq.F rotates these separately from
                    // in-plane stress. The output-only SH1/SH2 probe confirms it.
                    values[18 + 5 * layer] = -(5.0 / 6.0) * 5466.0 * strain.shear[1];
                    values[19 + 5 * layer] = -(5.0 / 6.0) * 5466.0 * strain.shear[0];
                }
            }
            output.push(sample);
        }
        if step == steps {
            break;
        }
        let mut force = [0.0; N];
        let mut damp = [0.0; N];
        let mut membrane_force = [[0.0; 24]; 20];
        for (e, (dofs, k)) in local_stiffness.iter().enumerate() {
            let residual = form.element_residual(e, &q);
            if one_point {
                let corners = std::array::from_fn(|corner| {
                    let node = dofs[6 * corner] / 6;
                    [
                        points[node].x + q[6 * node],
                        points[node].y + q[6 * node + 1],
                        points[node].z + q[6 * node + 2],
                    ]
                });
                // The original deck explicitly selects /SHFRA/V4. Use its
                // convected frame for both hourglass and membrane viscosity.
                let geometry = sonium_fem::physics::solid::shell::crash::Q4CrashGeom::from_corners_convected_v4(
                    corners, THICKNESS,
                )
                .map_err(|e| e.to_string())?;
                let axes = [geometry.ex, geometry.ey, geometry.ez];
                let local_velocity = std::array::from_fn(|i| {
                    let block = 3 * (i / 3);
                    (0..3).map(|j| axes[i % 3][j] * v[dofs[block + j]]).sum()
                });
                // Original type-4 defaults: Hm=Hf=Hr=.01, HELAS=HVISC=.5,
                // HVLIN=0 (hm_read_prop11, radioss2, chvis3). MAT25 uses c1
                // and sqrt(nu12*nu21) as the effective hourglass elastic scales.
                let nu21 = 0.345 * 10581.0 / 131563.0;
                let young: f64 = 131563.0 / (1.0 - 0.345 * nu21);
                // A zero Dm on SH_SANDW selects 0.05 for LAW25. This
                // viscosity belongs to the membrane resultant and internal
                // work, independently of the finite DAMPING51 window.
                let viscosity = 2.0_f64.sqrt()
                    * 0.05
                    * (young / 0.00103).sqrt()
                    * geometry.area.sqrt()
                    * 0.00103;
                let rates: [f64; 3] = std::array::from_fn(|r| {
                    (0..8)
                        .map(|i| {
                            geometry.membrane_b[8 * r + i] * local_velocity[6 * (i / 2) + i % 2]
                        })
                        .sum()
                });
                viscous_stress[e] = [
                    viscosity * (rates[0] + 0.5 * rates[1]),
                    viscosity * (rates[1] + 0.5 * rates[0]),
                    viscosity * rates[2] / 3.0,
                ];
                for node in 0..4 {
                    let local_force: [f64; 2] = std::array::from_fn(|a| {
                        geometry.area
                            * THICKNESS
                            * (0..3)
                                .map(|r| {
                                    geometry.membrane_b[8 * r + 2 * node + a] * viscous_stress[e][r]
                                })
                                .sum::<f64>()
                    });
                    for a in 0..3 {
                        let i = 6 * node + a;
                        membrane_force[e][i] = (0..2).map(|j| axes[j][a] * local_force[j]).sum();
                        force[dofs[i]] -= membrane_force[e][i];
                    }
                }
                let nu = (0.345_f64 * nu21).sqrt();
                let shear_factor = (5.0 / 6.0) / (3.0 * (1.0 + nu));
                let gradient_scale = geometry.area.powi(2)
                    * (0..2)
                        .map(|i| {
                            geometry.membrane_b[2 * i].powi(2)
                                + geometry.membrane_b[8 + 2 * i + 1].powi(2)
                        })
                        .sum::<f64>();
                let km = 0.01 * 0.5 * 0.25 * young * THICKNESS;
                let kt =
                    0.01 * 0.5 * 0.25 * young * shear_factor * THICKNESS.powi(3) / gradient_scale;
                let cm = 0.01 * 0.5 * 25.0 * 0.00103 * THICKNESS * geometry.area.sqrt();
                let ct = 0.01 * 0.5 * 25.0 * 0.00103 * shear_factor.sqrt() * THICKNESS.powi(2);
                let cr = 0.01
                    * 0.5
                    * 25.0
                    * 0.00103
                    * (3.0_f64.sqrt() / 24.0)
                    * THICKNESS.powi(2)
                    * geometry.area;
                let response = hg_states[e].advance(
                    &geometry,
                    &local_velocity,
                    dt,
                    [km, km, kt],
                    [cm, cm, ct, cr, cr],
                );
                hg_stored[e] = response.stored_energy;
                hg_dissipated[e] += response.dissipated_increment;
                for i in 0..24 {
                    let block = 3 * (i / 3);
                    force[dofs[i]] -= (0..3)
                        .map(|j| axes[j][i % 3] * response.forces[block + j])
                        .sum::<f64>();
                }
            }

            for i in 0..24 {
                force[dofs[i]] -= residual[i];
                if rayleigh_diagnostic && time < 0.5 {
                    damp[dofs[i]] +=
                        DAMPING * (0..24).map(|j| k[24 * i + j] * v[dofs[j]]).sum::<f64>();
                }
            }
        }
        if !rayleigh_diagnostic && time <= 0.5 {
            // Original DAMPING51 uses raw acceleration differences with
            // beta_eff=min(beta,dt), for translations and rotations. This
            // timestep-dependent law is not a fixed Rayleigh beta*K model.
            // Each native run uses its own dt; reference timesteps are not inputs.
            let factor = DAMPING.min(dt) / dt;
            for i in 0..N {
                damp[i] = -factor * (force[i] - previous_force[i]);
                previous_force[i] = force[i];
            }
        }
        let old_velocity = v;
        for i in 0..N {
            if constrained(i) {
                q[i] = 0.0;
                v[i] = 0.0;
                continue;
            }
            let old = v[i];
            v[i] += dt * (force[i] - damp[i]) / mass[i];
            damping_work += dt * damp[i] * 0.5 * (old + v[i]);
            q[i] += dt * v[i];
        }
        for (e, (dofs, _)) in local_stiffness.iter().enumerate() {
            // Work of the actual explicit viscous force over the kick/drift
            // step. Contact projection is accounted separately below.
            membrane_dissipated[e] += dt
                * (0..24)
                    .map(|i| membrane_force[e][i] * 0.5 * (old_velocity[dofs[i]] + v[dofs[i]]))
                    .sum::<f64>();
        }
        let next = (step + 1) as f64 * dt;
        // Detect geometrically first; avoid expensive elastic-energy evaluations
        // when no contact needs positional projection.
        let mut projected = false;
        let before = q;
        for wall_id in 0..6 {
            let panel = wall_id / 3;
            let kind = wall_id % 3;
            let (x, z, radius) = match kind {
                0 => (50.0, 12.5 - 0.005 * next * next, 12.5),
                1 => (10.0, -5.0, 5.0),
                _ => (90.0, -5.0, 5.0),
            };
            let wall = RigidCylinder::new(
                [x, 0.0, z + 50.0 * panel as f64],
                [0.0, 1.0, 0.0],
                radius,
                [0.0, 0.0, if kind == 0 { -0.01 * next } else { 0.0 }],
                // All original RWALL cards set slidingflag=0. The stored 0.1
                // coefficient on the supports is inactive (rgwalc.F ITIED=0).
                0.0,
            );
            for node in 22 * panel..22 * (panel + 1) {
                let reference = &points[node];
                let mut p = [
                    reference.x + q[6 * node],
                    reference.y + q[6 * node + 1],
                    reference.z + q[6 * node + 2],
                ];
                if wall.gap(p) > 0.0 {
                    continue;
                }
                let mut velocity = [v[6 * node], v[6 * node + 1], v[6 * node + 2]];
                let response = wall.project(mass[6 * node], &mut p, &mut velocity);
                for i in 0..3 {
                    q[6 * node + i] += response.correction[i];
                    v[6 * node + i] = velocity[i];
                    impulse[wall_id][i] -= response.impulse[i];
                    projected |= response.correction[i] != 0.0;
                }
                wall_work += response.wall_work;
                contact_loss += response.dissipated;
            }
        }
        if projected {
            projection_energy += energy(&q) - energy(&before);
        }
        if !q.iter().chain(v.iter()).all(|x| x.is_finite()) {
            return Err("nonfinite shell dynamics".into());
        }
    }
    Ok(output)
}

impl Sample {
    /// Decode an original physical history from the independently solved state.
    ///
    /// External work currently exposes damping work; wall algorithmic work remains a
    /// diagnostic discrepancy, distinct from the physical `wall_work` field.
    pub fn channel(&self, name: &str) -> Option<f64> {
        if let Some(rest) = name.strip_prefix("Part_selection ") {
            let (id, component) = rest.split_once(" ~")?;
            let slot = match id {
                "5" => 0,
                "6" => 1,
                "15" => 2,
                "16" => 3,
                _ => return None,
            };
            let component = component.parse::<usize>().ok()?.checked_sub(1)?;
            return self.shells[slot].get(component).copied();
        }
        if let Some(rest) = name.strip_prefix("nodes ") {
            let (id, component) = rest.split_once(" ~")?;
            if id != "210" && id != "213" {
                return None;
            }
            return match component {
                "1" | "2" | "4" | "5" => Some(0.0),
                "3" => Some(-0.005 * self.time * self.time),
                "6" => Some(-0.01 * self.time),
                _ => None,
            };
        }
        if let Some(rest) = name.strip_prefix("1 ") {
            let (object, component) = rest.split_once(" ~")?;
            let id = match object {
                "1 rwc1" => 0,
                "2 rwg1" => 1,
                "3 rwd1" => 2,
                "4 rwc2" => 3,
                "5 rwg2" => 4,
                "6 rwd2" => 5,
                _ => return None,
            };
            let impulses = self.wall_impulse.get(id)?;
            return match component.parse::<usize>().ok()? {
                c @ 1..=3 => Some(impulses[c - 1]),
                4..=6 => Some(0.0),
                _ => None,
            };
        }
        for (prefix, panel) in [("SHL00001 ", 0), ("SHL00002 ", 1)] {
            if let Some(channel) = name.strip_prefix(prefix) {
                return match channel {
                    "MASS" => Some(2.0085),
                    "IE" => Some(self.internal[panel]),
                    "KE" => Some(self.kinetic[panel]),
                    "XMOM" => Some(self.momentum[panel][0]),
                    "YMOM" => Some(self.momentum[panel][1]),
                    "ZMOM" => Some(self.momentum[panel][2]),
                    "HE" => Some(self.hourglass[panel]),
                    "ERODED" | "HEAT" => Some(0.0),
                    _ => None,
                };
            }
        }
        match name {
            "HOURGLASS ENERGY" => Some(self.hourglass.iter().sum()),
            "MASS" => Some(4.017),
            "INTERNAL ENERGY" => Some(self.internal.iter().sum()),
            "KINETIC ENERGY" => Some(self.kinetic.iter().sum()),
            "ROTATION ENERGY" => Some(self.rotation.iter().sum()),
            "EXTERNAL WORK" => Some(-self.damping_work),
            "NO NAME" => Some(
                self.internal
                    .iter()
                    .chain(&self.kinetic)
                    .chain(&self.rotation)
                    .chain(&self.hourglass)
                    .sum::<f64>()
                    + self.damping_work,
            ),
            "X-MOMENTUM" => Some(self.momentum.iter().map(|m| m[0]).sum()),
            "Y-MOMENTUM" => Some(self.momentum.iter().map(|m| m[1]).sum()),
            "Z-MOMENTUM" => Some(self.momentum.iter().map(|m| m[2]).sum()),
            "ADDED MASS"
            | "PERCENTAGE ADDED MASS"
            | "CONTACT ENERGY"
            | "DAMPING CONTACT ENERGY"
            | "ELASTIC CONTACT ENERGY"
            | "FRICTIONAL CONTACT ENERGY"
            | "INLET ENERGY"
            | "INLET MASS"
            | "OUTLET ENERGY"
            | "OUTLET MASS"
            | "PLASTIC WORK"
            | "SPRING ENERGY" => Some(0.0),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_panels_conserve_translational_momentum_and_decode_original_histories() {
        let samples = solve(2e-5, 0.1, true, false).unwrap();
        assert!((samples.last().unwrap().time - END).abs() < 1e-12);
        for sample in &samples {
            let momentum: f64 = sample.momentum.iter().map(|v| v[2]).sum();
            let wall: f64 = sample.wall_impulse.iter().map(|v| v[2]).sum();
            // Internal shell and damping forces have zero resultant; there
            // are no prescribed panel Z DOFs. Wall impulses are the only
            // external source of Z momentum.
            assert!(
                (momentum + wall).abs() < 1e-10,
                "momentum {momentum}, wall {wall}"
            );
            assert!((sample.internal[0] - sample.internal[1]).abs() < 1e-11);
        }
        let golden: sonium_qa::rad::oc_golden::Golden = serde_json::from_str(include_str!(
            "../../goldens/miniqa/OPTIONS/damp/new_test_v11.json"
        ))
        .unwrap();
        let sample = samples.last().unwrap();
        let unsupported: Vec<_> = golden
            .channels
            .keys()
            .filter(|name| name.as_str() != "TIME STEP" && sample.channel(name).is_none())
            .map(String::as_str)
            .collect();
        assert!(
            unsupported.is_empty(),
            "missing physical channels: {unsupported:?}"
        );
        assert!(sample.channel("Part_selection 7 ~1").is_none());
        assert!(sample.channel("nodes 999 ~3").is_none());
        assert!(sample.channel("Part_selection 5 ~26").is_none());
    }
}
