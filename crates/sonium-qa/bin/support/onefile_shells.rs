//! Native full-mesh shell force assembly for the original onefile crash model.
//!
//! This supplies the internal force operation only. Contacts, rigid constraints,
//! integration, observation and full-deck parity remain driver responsibilities.

// Rust guideline compliant 2026-02-21
use super::{NodeFields, State, shell_hourglass};
use rayon::prelude::*;
use sonium_fem::mesh::Point;
use sonium_fem::physics::solid::shell::crash::{
    DefShell, ElasticShearHook, HourglassParams, Q4CrashGeom, ShellResultants, q4_crash_forces,
};
use sonium_fem::physics::solid::shell::{QuadShellElement, ShellSection};

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

// Original /SHFRA/V4 selects CNVEC3 ISHFRAM=2, not the default V5
// symmetric bisector. Use a*|b|^2 + b×(a×b) before normalization.
fn original_geometry(corners: [[f64; 3]; 4], section: ShellSection) -> Result<Q4CrashGeom, String> {
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let normalize = |v: [f64; 3]| -> Result<[f64; 3], String> {
        let length = dot(v, v).sqrt();
        if !length.is_finite() || length <= 0. {
            return Err("degenerate original V4 shell frame".into());
        }
        Ok(v.map(|x| x / length))
    };
    let a = std::array::from_fn(|d| corners[1][d] - corners[0][d] + corners[2][d] - corners[3][d]);
    let b = std::array::from_fn(|d| corners[2][d] - corners[1][d] + corners[3][d] - corners[0][d]);
    let normal = cross(a, b);
    let correction = cross(b, normal);
    let b_squared = dot(b, b);
    let ex = normalize(std::array::from_fn(|d| a[d] * b_squared + correction[d]))?;
    let ez = normalize(normal)?;
    let ey = normalize(cross(ez, ex))?;
    let points = corners.map(|p| Point::new_3d(p[0], p[1], p[2]));
    let mut quad = QuadShellElement::from_points_with_section(
        [0, 1, 2, 3],
        &points[0],
        &points[1],
        &points[2],
        &points[3],
        section,
    );
    quad.rotation = [
        ex[0], ey[0], ez[0], ex[1], ey[1], ez[1], ex[2], ey[2], ez[2],
    ];
    for (n, p) in corners.iter().enumerate() {
        let delta = std::array::from_fn(|d| p[d] - quad.origin[d]);
        quad.local_coords[n] = (dot(delta, ex), dot(delta, ey));
        quad.warp[n] = dot(delta, ez);
    }
    Q4CrashGeom::from_quad(&quad).map_err(|e| e.to_string())
}

// CDEFO3, IHBE<=1: correct membrane velocity differences for the preceding
// transverse motion. This copy is used only for strain and internal work;
// hourglass forces and actual nodal velocities retain the original values.
fn membrane_velocity(geom: &Q4CrashGeom, velocity: &[f64; 24], dt: f64) -> [f64; 24] {
    let mut corrected = *velocity;
    let vz13 = velocity[2] - velocity[14];
    let vz24 = velocity[8] - velocity[20];
    let px1 = geom.area * geom.membrane_b[0];
    let px2 = geom.area * geom.membrane_b[2];
    let py1 = geom.area * geom.membrane_b[9];
    let py2 = geom.area * geom.membrane_b[11];
    // Match the source's signed denominator floor (EM20).
    let floor = |x: f64| x.abs().max(1e-20).copysign(x);
    let a = 0.25 * dt * (vz13 - vz24).powi(2) / floor(py2 + py1);
    let b = 0.25 * dt * (vz13 + vz24).powi(2) / floor(px2 - px1);
    for (node, (dx, dy)) in [(-a, b), (a, b), (a, -b), (-a, -b)].into_iter().enumerate() {
        corrected[6 * node] += 0.5 * dx;
        corrected[6 * node + 1] += 0.5 * dy;
    }
    corrected
}

// Assemble current force divergence from committed physical resultants without
// advancing material state a second time. The no-hourglass core uses these same
// center membrane, bending and shear operators.
fn resultant_forces(g: &Q4CrashGeom, r: ShellResultants) -> [f64; 24] {
    let mut f = [0.; 24];
    for node in 0..4 {
        for row in 0..3 {
            f[node * 6] += g.area * g.membrane_b[row * 8 + node * 2] * r.membrane[row];
            f[node * 6 + 1] += g.area * g.membrane_b[row * 8 + node * 2 + 1] * r.membrane[row];
            for d in 0..3 {
                f[node * 6 + 2 + d] +=
                    g.area * g.bending_b[row * 12 + node * 3 + d] * r.bending[row];
            }
        }
        for row in 0..2 {
            for d in 0..3 {
                f[node * 6 + 2 + d] += g.area * g.shear_b[row * 12 + node * 3 + d] * r.shear[row];
            }
        }
    }
    f
}

impl State {
    /// Reports viscous hourglass work separately from elastic modal work.
    pub fn hourglass_viscous_work(&self) -> f64 {
        self.hourglass
            .iter()
            .map(shell_hourglass::Hourglass::viscous_work)
            .sum()
    }
    /// Advances shell material histories and assembles global restoring forces.
    ///
    /// Original card hourglass coefficients are applied separately from the
    /// core shell integration. All 768 elements participate, including nodes
    /// whose forces will subsequently be transferred to the rigid master.
    ///
    /// # Errors
    /// Rejects invalid time increments, geometry or nonfinite results. An error
    /// aborts the evolution; this mutating constitutive step is not retryable.
    pub fn shell_forces(&mut self, dt: f64) -> Result<NodeFields<6>, String> {
        if !dt.is_finite() || dt <= 0. {
            return Err("invalid onefile shell timestep".into());
        }
        let mut force: NodeFields<6> = self.model.nodes.keys().map(|&n| (n, [0.; 6])).collect();
        self.section_force.values_mut().for_each(|f| *f = [0.; 6]);
        let def = DefShell::explicit_defaults();
        // All three original property/material cards have these values.
        let thickness = 1.5;
        let density = 0.0079;
        let no_hg = HourglassParams {
            membrane_viscous: 0.,
            membrane_stiffness: 0.,
            bending_viscous: 0.,
            bending_stiffness: 0.,
            drilling: 0.,
            ..HourglassParams::default()
        };
        let use_midpoint = self.midpoint_material;
        let use_midpoint_hourglass = self.midpoint_hourglass_history;
        // Predict only the velocity-dependent damping force. Material and
        // elastic hourglass histories retain the actual completed drift.
        let damping_velocity: Option<NodeFields<6>> = self.centered_hourglass_damping.then(|| {
            self.velocity
                .iter()
                .map(|(&node, v)| {
                    (
                        node,
                        std::array::from_fn(|d| {
                            if self.model.fixed_dofs.contains(&(node, d)) {
                                0.
                            } else {
                                v[d] + 0.5 * dt * self.previous_acceleration[&node][d]
                            }
                        }),
                    )
                })
                .collect()
        });
        let State {
            model,
            layers,
            hourglass,
            previous,
            bending_energy,
            internal_energy,
            plastic_work,
            hourglass_work,
            hourglass_physical_work,
            materials,
            position,
            velocity,
            section_elements,
            section_force,
            ..
        } = self;
        let count = model.quads.len();
        if [
            layers.len(),
            hourglass.len(),
            previous.len(),
            bending_energy.len(),
            internal_energy.len(),
            plastic_work.len(),
            hourglass_work.len(),
            hourglass_physical_work.len(),
        ]
        .into_iter()
        .any(|len| len != count)
        {
            return Err("onefile shell state length mismatch".into());
        }
        // Each element owns its constitutive/hourglass state. Collect in mesh
        // order, then scatter serially so shared-node sums retain their exact
        // floating-point order. Batches of 64 amortize scheduling on this mesh.
        let responses: Vec<Result<[f64; 24], String>> = (
            &model.quads,
            layers,
            hourglass,
            previous,
            bending_energy,
            internal_energy,
            plastic_work,
            hourglass_work,
            hourglass_physical_work,
        )
            .into_par_iter()
            .with_min_len(64)
            .map(
                |(
                    q,
                    layers,
                    hourglass,
                    previous,
                    bending_energy,
                    internal_energy,
                    plastic_work,
                    hourglass_work,
                    hourglass_physical_work,
                )| {
                    let material = &materials[q.part - 1];
                    let g = original_geometry(
                        q.nodes.map(|n| position[&n]),
                        ShellSection::new(
                            material.youngs_modulus,
                            material.poisson_ratio,
                            thickness,
                            density,
                        ),
                    )?;
                    let axes = [g.ex, g.ey, g.ez];
                    let mut u = [0.; 24];
                    let mut v = [0.; 24];
                    let mut damping_v = [0.; 24];
                    for (slot, n) in q.nodes.iter().enumerate() {
                        let speed = velocity[n];
                        let displacement =
                            std::array::from_fn(|d| position[n][d] - model.nodes[n][d]);
                        for d in 0..3 {
                            u[6 * slot + d] = dot(axes[d], displacement);
                            v[6 * slot + d] = dot(axes[d], [speed[0], speed[1], speed[2]]);
                            v[6 * slot + 3 + d] = dot(axes[d], [speed[3], speed[4], speed[5]]);
                        }
                    }
                    let midpoint = if use_midpoint || use_midpoint_hourglass {
                        Some(original_geometry(
                            q.nodes.map(|n| {
                                std::array::from_fn(|d| {
                                    position[&n][d] - 0.5 * dt * velocity[&n][d]
                                })
                            }),
                            ShellSection::new(
                                material.youngs_modulus,
                                material.poisson_ratio,
                                thickness,
                                density,
                            ),
                        )?)
                    } else {
                        None
                    };
                    let integration = if use_midpoint {
                        midpoint.as_ref().unwrap_or(&g)
                    } else {
                        &g
                    };
                    let mut midpoint_velocity = v;
                    if let Some(midpoint) = &midpoint {
                        let axes = [midpoint.ex, midpoint.ey, midpoint.ez];
                        for (slot, n) in q.nodes.iter().enumerate() {
                            let speed = velocity[n];
                            for d in 0..3 {
                                midpoint_velocity[6 * slot + d] =
                                    dot(axes[d], [speed[0], speed[1], speed[2]]);
                                midpoint_velocity[6 * slot + 3 + d] =
                                    dot(axes[d], [speed[3], speed[4], speed[5]]);
                            }
                        }
                    }
                    let integration_velocity = if use_midpoint { midpoint_velocity } else { v };
                    let old_plastic: Vec<_> = layers
                        .states
                        .iter()
                        .map(|state| {
                            let s = state.stress;
                            let q =
                                (s[0] * s[0] + s[1] * s[1] - s[0] * s[1] + 3. * s[3] * s[3]).sqrt();
                            (state.equiv_plastic_strain, q)
                        })
                        .collect();
                    // Midpoint kinematics already account for the preceding transverse
                    // motion; applying CDEFO3's endpoint correction again would double it.
                    let strain_velocity = if use_midpoint {
                        integration_velocity
                    } else {
                        membrane_velocity(&g, &v, dt)
                    };
                    let out = q4_crash_forces(
                        integration,
                        layers,
                        material,
                        &def,
                        &u,
                        &strain_velocity,
                        dt,
                        &no_hg,
                        &ElasticShearHook::new(material.shear_modulus()),
                    )
                    .map_err(|e| e.to_string())?;
                    let material_force = if use_midpoint {
                        resultant_forces(&g, out.resultants)
                    } else {
                        out.forces
                    };
                    let factor = (5. / (18. * (1. + material.poisson_ratio))).sqrt();
                    let diagonal_norm = 0.25
                        * ((g.local[2].0 - g.local[0].0).powi(2)
                            + (g.local[2].1 - g.local[0].1).powi(2)
                            + (g.local[3].0 - g.local[1].0).powi(2)
                            + (g.local[3].1 - g.local[1].1).powi(2));
                    // Original Hm=Hf=.01, Hr=1e-5, HELAS=.5, HVLIN=0.
                    let km = 0.5 * material.youngs_modulus * 0.01 * thickness / 4.;
                    let kw =
                        0.5 * material.youngs_modulus * 0.01 * factor * factor * thickness.powi(3)
                            / (4. * diagonal_norm);
                    let qm = density * 100. * 0.5 * 0.01 * thickness * g.area.sqrt() / 4.;
                    let qw = density * 100. * 0.5 * 0.01 * thickness * thickness * factor / 4.;
                    let qr =
                        shell_hourglass::rotational_quadratic(density, 1e-5, thickness, g.area);
                    if let Some(predicted) = &damping_velocity {
                        for (slot, node) in q.nodes.iter().enumerate() {
                            for block in 0..2 {
                                let speed = std::array::from_fn(|d| predicted[node][3 * block + d]);
                                for d in 0..3 {
                                    damping_v[6 * slot + 3 * block + d] = dot(axes[d], speed);
                                }
                            }
                        }
                    }
                    let (hg, hourglass_increment_work) = if use_midpoint_hourglass {
                        let history_geometry = midpoint.as_ref().unwrap_or(&g);
                        let history_diagonal_norm = 0.25
                            * ((history_geometry.local[2].0 - history_geometry.local[0].0).powi(2)
                                + (history_geometry.local[2].1 - history_geometry.local[0].1)
                                    .powi(2)
                                + (history_geometry.local[3].0 - history_geometry.local[1].0)
                                    .powi(2)
                                + (history_geometry.local[3].1 - history_geometry.local[1].1)
                                    .powi(2));
                        let history_kw = 0.5
                            * material.youngs_modulus
                            * 0.01
                            * factor
                            * factor
                            * thickness.powi(3)
                            / (4. * history_diagonal_norm);
                        hourglass.advance_with_history(
                            &g,
                            &v,
                            dt,
                            shell_hourglass::ElasticStep {
                                geometry: history_geometry,
                                velocity: &midpoint_velocity,
                                stiffness: [km, km, history_kw],
                            },
                            [qm, qm, qw, qr, qr],
                            damping_velocity.as_ref().map(|_| &damping_v),
                        )
                    } else if damping_velocity.is_some() {
                        hourglass.advance_with_centered_damping(
                            &g,
                            &v,
                            &damping_v,
                            dt,
                            [km, km, kw],
                            [qm, qm, qw, qr, qr],
                        )
                    } else {
                        hourglass.advance_with_work(&g, &v, dt, [km, km, kw], [qm, qm, qw, qr, qr])
                    };
                    *hourglass_physical_work += hourglass_increment_work;
                    let mut membrane = [0.; 3];
                    let mut curvature = [0.; 3];
                    let mut shear = [0.; 2];
                    for node in 0..4 {
                        for row in 0..3 {
                            membrane[row] += integration.membrane_b[row * 8 + 2 * node]
                                * strain_velocity[6 * node]
                                + integration.membrane_b[row * 8 + 2 * node + 1]
                                    * strain_velocity[6 * node + 1];
                            for d in 0..3 {
                                curvature[row] += integration.bending_b[row * 12 + 3 * node + d]
                                    * strain_velocity[6 * node + 2 + d];
                            }
                        }
                        for (row, total) in shear.iter_mut().enumerate() {
                            for d in 0..3 {
                                *total += integration.shear_b[row * 12 + 3 * node + d]
                                    * strain_velocity[6 * node + 2 + d];
                            }
                        }
                    }
                    let old = *previous;
                    // THCOQ exports EINT(:,1)=membrane+shear, EINT(:,2)=bending.
                    // Preserve the existing total-energy arithmetic below.
                    *bending_energy += 0.5
                        * integration.area
                        * dt
                        * (0..3)
                            .map(|i| (old.bending[i] + out.resultants.bending[i]) * curvature[i])
                            .sum::<f64>();
                    *internal_energy += 0.5
                        * integration.area
                        * dt
                        * ((0..3)
                            .map(|i| {
                                (old.membrane[i] + out.resultants.membrane[i]) * membrane[i]
                                    + (old.bending[i] + out.resultants.bending[i]) * curvature[i]
                            })
                            .sum::<f64>()
                            + (0..2)
                                .map(|i| (old.shear[i] + out.resultants.shear[i]) * shear[i])
                                .sum::<f64>());
                    // MULAWC's reported WPLA uses trapezoidal equivalent stress, not
                    // the final-stress J2 dissipation returned by the generic kernel.
                    for ((state, point), (old_strain, old_q)) in
                        layers.states.iter().zip(&layers.points).zip(old_plastic)
                    {
                        let s = state.stress;
                        let q = (s[0] * s[0] + s[1] * s[1] - s[0] * s[1] + 3. * s[3] * s[3]).sqrt();
                        *plastic_work += 0.5
                            * (old_q + q)
                            * (state.equiv_plastic_strain - old_strain)
                            * point.weight
                            * layers.thickness_scale
                            * integration.area;
                    }
                    *hourglass_work +=
                        dt * hg.forces.iter().zip(v).map(|(f, v)| f * v).sum::<f64>();
                    *previous = out.resultants;
                    let mut element_forces = [0.; 24];
                    for slot in 0..4 {
                        for block in [0, 3] {
                            for d in 0..3 {
                                element_forces[6 * slot + block + d] = (0..3)
                                    .map(|a| {
                                        axes[a][d]
                                            * (material_force[6 * slot + block + a]
                                                + hg.forces[6 * slot + block + a])
                                    })
                                    .sum::<f64>();
                            }
                        }
                    }
                    Ok(element_forces)
                },
            )
            .collect();
        for (q, response) in model.quads.iter().zip(responses) {
            let element_forces = response?;
            for (slot, n) in q.nodes.iter().enumerate() {
                for block in [0, 3] {
                    for d in 0..3 {
                        let element_force = element_forces[6 * slot + block + d];
                        force.get_mut(n).unwrap()[block + d] -= element_force;
                        if section_elements.contains(&q.id)
                            && let Some(cut) = section_force.get_mut(n)
                        {
                            cut[block + d] += element_force;
                        }
                    }
                }
            }
        }
        if force
            .values()
            .flatten()
            .chain(&self.internal_energy)
            .chain(&self.plastic_work)
            .chain(&self.hourglass_work)
            .chain(&self.hourglass_physical_work)
            .any(|v| !v.is_finite())
        {
            return Err("nonfinite onefile shell response".into());
        }
        Ok(force)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn midpoint_hourglass_does_not_change_material_update_epoch_or_drift() {
        let mut baseline = State::original().unwrap();
        let mut midpoint = State::original().unwrap();
        midpoint.midpoint_hourglass_history = true;
        for state in [&mut baseline, &mut midpoint] {
            for (&node, x) in &state.model.nodes {
                if node <= 849 {
                    state.velocity.insert(
                        node,
                        [
                            0.002 * x[0],
                            -0.001 * x[1],
                            0.0001 * x[0] * x[1],
                            0.,
                            0.,
                            0.,
                        ],
                    );
                }
            }
            state.project_constraints().unwrap();
        }
        let old_positions = baseline.position.clone();
        let old_velocity = baseline.velocity.clone();
        let a = baseline.shell_forces(0.01).unwrap();
        let b = midpoint.shell_forces(0.01).unwrap();
        assert_ne!(
            a, b,
            "nonaffine control must exercise the changed HG history quadrature"
        );
        assert_eq!(baseline.position, old_positions);
        assert_eq!(midpoint.position, old_positions);
        assert_eq!(baseline.velocity, old_velocity);
        assert_eq!(midpoint.velocity, old_velocity);
        assert_eq!(baseline.internal_energy, midpoint.internal_energy);
        assert_eq!(baseline.bending_energy, midpoint.bending_energy);
        assert_eq!(baseline.plastic_work, midpoint.plastic_work);
        for (a, b) in baseline.layers.iter().zip(&midpoint.layers) {
            for (a, b) in a.states.iter().zip(&b.states) {
                assert_eq!(a.stress, b.stress);
                assert_eq!(a.equiv_plastic_strain, b.equiv_plastic_strain);
            }
        }
    }

    #[test]
    fn predicted_hourglass_velocity_preserves_translational_and_rotational_supports() {
        let mut baseline = State::original().unwrap();
        baseline.centered_hourglass_damping = true;
        let expected = baseline.shell_forces(0.1).unwrap();
        for rotational in [false, true] {
            let mut state = State::original().unwrap();
            state.centered_hourglass_damping = true;
            let (node, d) = *state
                .model
                .fixed_dofs
                .iter()
                .find(|(_, d)| (*d >= 3) == rotational)
                .unwrap();
            state.previous_acceleration.get_mut(&node).unwrap()[d] = 2.;
            let actual = state.shell_forces(0.1).unwrap();
            assert_eq!(actual, expected);
            assert!(state.velocity.values().flatten().any(|v| *v == 10.));
        }
    }

    #[test]
    fn parallel_shell_updates_preserve_material_history_and_shared_node_sums() {
        let run = |threads| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let mut state = State::original().unwrap();
            state.midpoint_material = true;
            for (&node, velocity) in state.velocity.iter_mut() {
                let x = state.position[&node];
                *velocity = [0.2 * x[0], 0.1 * x[1], -0.05 * x[2], 0.01, -0.02, 0.03];
            }
            let mut snapshots = Vec::new();
            for _ in 0..8 {
                let force = pool.install(|| state.shell_forces(0.005)).unwrap();
                let force: Vec<_> = force.iter().map(|(&id, &value)| (id, value)).collect();
                let material: Vec<_> = state
                    .layers
                    .iter()
                    .flat_map(|layers| &layers.states)
                    .map(|s| (s.stress, s.equiv_plastic_strain))
                    .collect();
                let energy = (
                    state.internal_energy.clone(),
                    state.bending_energy.clone(),
                    state.plastic_work.clone(),
                    state.hourglass_work.clone(),
                    state.hourglass_physical_work.clone(),
                );
                snapshots.push((force, material, energy, state.section_force.clone()));
            }
            assert!(state.plastic_work.iter().any(|work| *work > 0.));
            snapshots
        };
        assert_eq!(run(1), run(4));
    }

    #[test]
    fn missing_shell_state_cannot_silently_drop_an_original_element() {
        let mut state = State::original().unwrap();
        state.layers.pop();
        assert_eq!(
            state.shell_forces(1e-4).unwrap_err(),
            "onefile shell state length mismatch"
        );
    }

    #[test]
    fn original_v4_frame_uses_the_nonsymmetric_skew_formula() {
        let section = ShellSection::new(199355., 0.3, 1.5, 0.0079);
        let g = original_geometry(
            [[0., 0., 0.], [2., 0., 0.], [4., 2., 0.], [2., 2., 0.]],
            section,
        )
        .unwrap();
        let norm = 10_f64.sqrt();
        for (actual, expected) in g.ex.into_iter().zip([3. / norm, -1. / norm, 0.]) {
            assert!((actual - expected).abs() < 1e-14);
        }
        assert!(dot(g.ex, g.ey).abs() < 1e-14);
        assert_eq!(g.ez, [0., 0., 1.]);
        assert!((g.area - 4.).abs() < 1e-13);
    }

    #[test]
    fn transverse_affine_motion_has_source_membrane_correction() {
        let corners = [[-2., -3., 0.], [2., -3., 0.], [2., 3., 0.], [-2., 3., 0.]];
        let g = original_geometry(corners, ShellSection::new(199355., 0.3, 1.5, 0.0079)).unwrap();
        let mut v = [0.; 24];
        for (node, p) in corners.iter().enumerate() {
            v[6 * node + 2] = 2. * p[0] + 3. * p[1] + 7.;
            v[6 * node + 3] = 0.4;
        }
        for dt in [1e-4, 5e-5] {
            let corrected = membrane_velocity(&g, &v, dt);
            let rate: [f64; 3] = std::array::from_fn(|row| {
                (0..4)
                    .map(|n| {
                        g.membrane_b[row * 8 + 2 * n] * corrected[6 * n]
                            + g.membrane_b[row * 8 + 2 * n + 1] * corrected[6 * n + 1]
                    })
                    .sum()
            });
            for (actual, expected) in rate.into_iter().zip([-4. * dt, -9. * dt, 0.]) {
                assert!((actual - expected).abs() < 1e-14);
            }
            for n in 0..4 {
                assert_eq!(corrected[6 * n + 2..6 * n + 6], v[6 * n + 2..6 * n + 6]);
            }
        }
        for n in 0..4 {
            v[6 * n + 2] = 7.;
        }
        assert_eq!(membrane_velocity(&g, &v, 1e-4), v);
    }

    #[test]
    fn first_biaxial_yield_reports_trapezoidal_plastic_work() {
        let mut s = State::original().unwrap();
        for (&n, v) in s.velocity.iter_mut() {
            for d in 0..3 {
                v[d] = 0.2 * s.position[&n][d];
            }
        }
        s.shell_forces(0.01).unwrap();
        // Biaxial plane-stress strain .002 gives q_trial=E*.002/(1-nu).
        // Original explicit LAW2 projects to A=185.4 and dep=(q_trial-A)/E.
        // Initial q=0, so MULAWC's trapezoidal work is A*dep/2 per volume.
        let e = 199355.;
        let a = 185.4;
        let dep = (e * 0.002 / (1. - 0.3) - a) / e;
        let volume = s.model.shell_nodal_mass.values().sum::<f64>() / 0.0079;
        let expected = 0.5 * a * dep * volume;
        let actual = s.plastic_work.iter().sum::<f64>();
        assert!((actual - expected).abs() < 1e-10 * expected);
    }
    #[test]
    fn full_original_mesh_is_force_free_at_rest_and_under_uniform_translation() {
        let mut s = State::original().unwrap();
        assert!(
            s.shell_forces(1e-4)
                .unwrap()
                .values()
                .flatten()
                .all(|f| *f == 0.)
        );
        for v in s.velocity.values_mut() {
            *v = [0.3, -0.2, 0.1, 0., 0., 0.];
        }
        let f = s.shell_forces(1e-4).unwrap();
        assert!(f.values().flatten().all(|v| v.abs() < 1e-7));
    }
    #[test]
    fn midpoint_material_increment_matches_affine_completed_drift() {
        let mut s = State::original().unwrap();
        s.midpoint_material = true;
        let rate = 0.01;
        let dt = 0.01;
        let strain = rate * dt;
        for (&node, position) in s.position.iter_mut() {
            for d in 0..3 {
                position[d] = s.model.nodes[&node][d] * (1. + strain);
            }
        }
        for (&node, velocity) in s.velocity.iter_mut() {
            for d in 0..3 {
                velocity[d] = rate * s.model.nodes[&node][d];
            }
            for value in &mut velocity[3..] {
                *value = 0.;
            }
        }
        let force = s.shell_forces(dt).unwrap();
        for (element, quad) in s.model.quads.iter().enumerate() {
            let material = &s.materials[quad.part - 1];
            let expected = material.youngs_modulus / (1. - material.poisson_ratio) * strain
                / (1. + 0.5 * strain);
            for state in &s.layers[element].states {
                for axis in 0..2 {
                    assert!(
                        (state.stress[axis] - expected).abs() < 1e-8 * expected,
                        "{} vs {expected}",
                        state.stress[axis]
                    );
                }
            }
        }
        for axis in 0..3 {
            assert!(force.values().map(|f| f[axis]).sum::<f64>().abs() < 1e-7);
        }
    }

    #[test]
    fn full_mesh_affine_expansion_balances_force_and_elastic_work() {
        let mut s = State::original().unwrap();
        for (&n, v) in s.velocity.iter_mut() {
            for d in 0..3 {
                v[d] = 1e-4 * s.position[&n][d];
            }
        }
        let dt = 1e-4;
        let f = s.shell_forces(dt).unwrap();
        for d in 0..3 {
            assert!(f.values().map(|v| v[d]).sum::<f64>().abs() < 1e-7);
        }
        let work = -0.5
            * dt
            * f.iter()
                .map(|(n, f)| f.iter().zip(s.velocity[n]).map(|(f, v)| f * v).sum::<f64>())
                .sum::<f64>();
        let energy = s.internal_energy.iter().sum::<f64>();
        assert!(energy > 0.);
        assert!((energy - work).abs() < 1e-8 * energy);
    }
}
