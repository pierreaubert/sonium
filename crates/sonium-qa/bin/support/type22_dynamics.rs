//! Conservative evolution of the original moving TYPE22 fluid regions.
//!
//! The original transverse constraints leave only axial fluid transport. Every
//! original three-dimensional brick and each clipped piece retain their volume
//! and parent identity; small pieces join the adjacent master fluid cell.

// Rust guideline compliant 2026-02-21
use super::native::Model;

#[derive(Clone, Debug, serde::Serialize)]
pub struct Group {
    pub master: usize,
    pub region: usize,
    pub bounds: [f64; 2],
    pub area: f64,
    pub pieces: Vec<(usize, f64)>,
}

impl Group {
    fn volume(&self) -> f64 {
        self.area * (self.bounds[1] - self.bounds[0])
    }
}

/// Constructs the original majority-volume master cells and attached small pieces.
///
/// # Errors
/// Rejects disconnected pieces or unsupported original topology.
pub fn groups(model: &Model, time: f64) -> Result<Vec<Group>, String> {
    let pieces = model.cut_cells(time)?;
    let mut masters = Vec::new();
    for parent in &model.cells {
        let main = pieces
            .iter()
            .filter(|p| p.parent == parent.id)
            .max_by(|a, b| {
                // SINIT22 chooses outside polyhedron 9 if neither piece exceeds
                // half the original volume. Resolve geometric roundoff at that tie.
                if (a.volume - b.volume).abs() < 1e-10 {
                    (a.region != 1).cmp(&(b.region != 1))
                } else {
                    a.volume.total_cmp(&b.volume)
                }
            })
            .ok_or("missing original fluid brick")?;
        masters.push(Group {
            master: parent.id,
            region: main.region,
            bounds: [main.vertices[0][0], main.vertices[1][0]],
            area: main.area_vectors[1][0],
            pieces: vec![(parent.id, main.volume)],
        });
    }
    for piece in &pieces {
        if masters
            .iter()
            .any(|g| g.master == piece.parent && g.region == piece.region)
        {
            continue;
        }
        let lo = piece.vertices[0][0];
        let hi = piece.vertices[1][0];
        let group = masters
            .iter_mut()
            .find(|g| {
                g.region == piece.region
                    && ((g.bounds[1] - lo).abs() < 1e-10 || (g.bounds[0] - hi).abs() < 1e-10)
            })
            .ok_or("cut fluid piece has no adjacent master in its region")?;
        group.bounds[0] = group.bounds[0].min(lo);
        group.bounds[1] = group.bounds[1].max(hi);
        group.pieces.push((piece.parent, piece.volume));
    }
    masters.sort_by(|a, b| {
        a.region
            .cmp(&b.region)
            .then_with(|| a.bounds[0].total_cmp(&b.bounds[0]))
    });
    for group in &masters {
        if (group.pieces.iter().map(|p| p.1).sum::<f64>() - group.volume()).abs() > 1e-8 {
            return Err("cut-cell aggregation lost original volume".into());
        }
    }
    Ok(masters)
}

/// Extensive mass, three momentum components, and total fluid energy.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct State {
    pub mass: f64,
    pub momentum: [f64; 3],
    pub energy: f64,
}

impl State {
    fn zero() -> Self {
        Self {
            mass: 0.,
            momentum: [0.; 3],
            energy: 0.,
        }
    }
    fn add(&mut self, other: Self, factor: f64) {
        self.mass += factor * other.mass;
        for d in 0..3 {
            self.momentum[d] += factor * other.momentum[d];
        }
        self.energy += factor * other.energy;
    }
    fn kinetic(self) -> f64 {
        0.5 * self.momentum.iter().map(|v| v * v).sum::<f64>() / self.mass
    }
}

/// Remaps extensive quantities by exact three-dimensional overlap within each fluid region.
///
/// # Errors
/// Rejects mismatched partitions, lost volume, and invalid conserved states.
pub fn remap(old: &[Group], state: &[State], new: &[Group]) -> Result<Vec<State>, String> {
    if old.len() != state.len() {
        return Err("state/topology mismatch".into());
    }
    let mut result = vec![State::zero(); new.len()];
    for (source, q) in old.iter().zip(state) {
        let mut covered = 0.;
        for (target, value) in new.iter().zip(&mut result) {
            if source.region != target.region {
                continue;
            }
            let length = (source.bounds[1].min(target.bounds[1])
                - source.bounds[0].max(target.bounds[0]))
            .max(0.);
            let volume = source.area * length;
            covered += volume;
            value.add(*q, volume / source.volume());
        }
        if (covered - source.volume()).abs() > 1e-8 {
            return Err("remap failed to cover source fluid volume".into());
        }
    }
    if result.iter().any(|q| {
        !q.mass.is_finite()
            || q.mass <= 0.
            || !q.energy.is_finite()
            || !q.momentum.iter().all(|v| v.is_finite())
    }) {
        return Err("nonphysical remapped fluid state".into());
    }
    Ok(result)
}

#[derive(Debug, serde::Serialize)]
pub struct Sample {
    pub time: f64,
    pub groups: Vec<Group>,
    pub state: Vec<State>,
    pub internal: f64,
    pub kinetic: f64,
    pub fluid_kinetic: f64,
    pub external: f64,
    pub balance: f64,
    /// Original structural reaction-work observation, distinct from fluid boundary work.
    pub reported_external: f64,
    pub reported_balance: f64,
    pub interface_work_defect: f64,
    pub momentum: [f64; 3],
    pub region_mass: [f64; 3],
    pub total_mass: f64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub nodal_displacement: Vec<(usize, [f64; 3])>,
    pub nodal_velocity: Vec<(usize, [f64; 3])>,
}

impl Sample {
    /// Maps an original physical history without accepting unknown channel names.
    pub fn channel(&self, name: &str) -> Option<f64> {
        let global = match name {
            "INTERNAL ENERGY" => Some(self.internal),
            "KINETIC ENERGY" => Some(self.kinetic),
            "EXTERNAL WORK" => Some(self.reported_external),
            "NO NAME" => Some(self.reported_balance),
            "MASS" => Some(self.total_mass),
            "X-MOMENTUM" => Some(self.momentum[0]),
            "Y-MOMENTUM" => Some(self.momentum[1]),
            "Z-MOMENTUM" => Some(self.momentum[2]),
            "ADDED MASS"
            | "PERCENTAGE ADDED MASS"
            | "CONTACT ENERGY"
            | "DAMPING CONTACT ENERGY"
            | "ELASTIC CONTACT ENERGY"
            | "FRICTIONAL CONTACT ENERGY"
            | "HOURGLASS ENERGY"
            | "INLET ENERGY"
            | "INLET MASS"
            | "OUTLET ENERGY"
            | "OUTLET MASS"
            | "PLASTIC WORK"
            | "ROTATION ENERGY"
            | "SPRING ENERGY" => Some(0.),
            _ => None,
        };
        if global.is_some() {
            return global;
        }
        for part in ["Air_gauche", "Air", "Air_droite", "Surface", "isosurface"] {
            if let Some(field) = name.strip_prefix(&format!("{part} ")) {
                // Original shared fluid material group is reported under Air_gauche.
                // Rigid-body energy is global; its detached shell part reports zero.
                let fluid = part == "Air_gauche";
                return match field {
                    "IE" => Some(if fluid { self.internal } else { 0. }),
                    "KE" => Some(if fluid { self.fluid_kinetic } else { 0. }),
                    "MASS" => Some(if fluid {
                        self.region_mass.iter().sum()
                    } else {
                        0.
                    }),
                    "XMOM" | "YMOM" | "ZMOM" => {
                        let d = match field {
                            "XMOM" => 0,
                            "YMOM" => 1,
                            _ => 2,
                        };
                        Some(if fluid {
                            self.state.iter().map(|q| q.momentum[d]).sum()
                        } else {
                            0.
                        })
                    }
                    "ERODED" | "HE" | "HEAT" => Some(0.),
                    _ => None,
                };
            }
        }
        for id in [10, 20, 30, 40] {
            if let Some(field) = name.strip_prefix(&format!("bricks {id} bric{id} ~")) {
                let i = self.groups.iter().position(|g| g.master == id)?;
                let group = &self.groups[i];
                let q = self.state[i];
                return match field {
                    "1" => Some(1.),
                    // Hash-pinned original LAW6 has rho0=122, C0=100, C1=25.
                    "2" | "3" | "4" => {
                        Some(-(100. + 25. * (q.mass / group.volume() / 122. - 1.)).max(1e-20))
                    }
                    "5" | "6" | "7" | "10" | "11" => Some(0.),
                    "8" => Some((q.energy - q.kinetic()) / group.volume()),
                    "9" => Some(q.mass / group.volume()),
                    _ => None,
                };
            }
        }
        if let Some(field) = name.strip_prefix("node 1 ~") {
            return match field {
                "1" | "2" | "3" => Some(0.), // Original Eulerian mesh stays fixed.
                "4" | "5" | "6" => {
                    let d = match field {
                        "4" => 0,
                        "5" => 1,
                        _ => 2,
                    };
                    Some(self.nodal_velocity.iter().find(|(id, _)| *id == 1)?.1[d])
                }
                // Collocated FVM updates projected V, leaving the nodal A output zero.
                "7" | "8" | "9" => Some(0.),
                _ => None,
            };
        }
        None
    }
}

fn pressure(model: &Model, group: &Group, q: State) -> f64 {
    let mu = q.mass / group.volume() / model.fluid_density - 1.;
    let c = model.eos_coefficients;
    (c[0] + mu * (c[1] + mu * (c[2] + mu * c[3]))).max(model.minimum_pressure)
}

/// Integration boundaries resolve jumps from original geometry, without external observations.
fn event_boundaries(model: &Model, mesh: &[Group], speed: f64, maximum_dt: f64) -> Vec<f64> {
    let walls = [
        mesh.iter().rfind(|g| g.region == 0).unwrap().bounds[1],
        mesh.iter().rfind(|g| g.region == 1).unwrap().bounds[1],
    ];
    let mut times = Vec::new();
    // Resolve both one-sided limits of discontinuous master/vertex observations.
    let distance = maximum_dt / 1024.;
    for cell in &model.cells {
        let low = cell
            .nodes
            .iter()
            .map(|n| model.nodes[n][0])
            .fold(f64::INFINITY, f64::min);
        let high = cell
            .nodes
            .iter()
            .map(|n| model.nodes[n][0])
            .fold(f64::NEG_INFINITY, f64::max);
        for coordinate in [low, 0.5 * (low + high), high] {
            for wall in walls {
                let event = (coordinate - wall) / speed;
                for t in [event - distance, event, event + distance] {
                    if t > 0. && t < model.end {
                        times.push(t);
                    }
                }
            }
        }
    }
    times.sort_by(f64::total_cmp);
    times.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    times.push(model.end);
    times
}

/// Evolves all original fluid cells and imposed rigid geometry through the full duration.
///
/// # Errors
/// Rejects invalid steps, unsupported constitutive options, and nonphysical fluid states.
pub fn solve(model: &Model, requested_dt: f64, output: f64) -> Result<Vec<Sample>, String> {
    if !requested_dt.is_finite()
        || requested_dt <= 0.
        || !output.is_finite()
        || output < requested_dt
    {
        return Err("invalid native time controls".into());
    }
    if model.eos_coefficients[4..] != [0., 0.] {
        return Err("unsupported energy-dependent original EOS".into());
    }
    let steps = (model.end / requested_dt).ceil() as usize;
    if steps > 10_000_000 {
        return Err("native timestep exceeds step guard".into());
    }
    let maximum_dt = model.end / steps as f64;
    let mut mesh = groups(model, 0.)?;
    let mut state: Vec<_> = mesh
        .iter()
        .map(|g| State {
            mass: model.fluid_density * g.volume(),
            momentum: [0.; 3],
            energy: model.initial_energy_density * g.volume(),
        })
        .collect();
    let function = &model.imposed_displacement;
    let wall_speed = (function[1][1] - function[0][1]) / (function[1][0] - function[0][0]);
    let boundaries = event_boundaries(model, &mesh, wall_speed, maximum_dt);
    let shell_mass = model.shell_mass + model.rigid_added_mass;
    let mut work = 0.;
    let mut structural_work = 0.;
    let mut samples = Vec::new();
    let mut next_output = 0.;
    let mut time = 0.;
    let mut step = 0;
    loop {
        let snapshot = time + 1e-10 >= next_output || time == model.end;
        {
            let fluid_kinetic: f64 = state.iter().map(|q| q.kinetic()).sum();
            let internal = state.iter().map(|q| q.energy).sum::<f64>() - fluid_kinetic;
            let speed = if step == 0 { 0. } else { wall_speed };
            let rigid_kinetic = 0.5 * shell_mass * speed * speed;
            let kinetic = fluid_kinetic + rigid_kinetic;
            let external = work + rigid_kinetic;
            let mut momentum = [shell_mass * speed, 0., 0.];
            let mut region_mass = [0.; 3];
            for (g, q) in mesh.iter().zip(&state) {
                region_mass[g.region] += q.mass;
                for d in 0..3 {
                    momentum[d] += q.momentum[d];
                }
            }
            // ALEFVM_EXPAND_MOM2 distributes each master momentum to its eight
            // original nodes; ALEFVM_MAIN divides by assembled nodal fluid mass.
            // This is an output projection, not a fluid evolution constraint.
            let left_wall = mesh
                .iter()
                .rfind(|g| g.region == 0)
                .ok_or("missing left fluid region")?
                .bounds[1];
            let right_wall = mesh
                .iter()
                .rfind(|g| g.region == 1)
                .ok_or("missing enclosed fluid region")?
                .bounds[1];
            let nodal_velocity = model
                .nodes
                .keys()
                .filter(|&&n| snapshot || n == 1)
                .map(|&n| {
                    if n == model.rigid_main || model.rigid_secondary.contains(&n) {
                        return (n, [speed, 0., 0.]);
                    }
                    let mut mass = 0.;
                    let mut projected = [0.; 3];
                    for (group, q) in mesh.iter().zip(&state) {
                        let parent = model
                            .cells
                            .iter()
                            .find(|c| c.id == group.master)
                            .expect("admitted master brick");
                        if parent.nodes.contains(&n) {
                            // AMASS3 distributes a cut master's mass only to the
                            // original vertices belonging to its main polyhedron.
                            // Momentum output still uses all eight vertices.
                            let belongs = |id: &usize| {
                                let x = model.nodes[id][0];
                                // Original nodes on a shell belong to outside
                                // polyhedron 9, including zero-volume face cuts.
                                let region = if x <= left_wall {
                                    0
                                } else if x >= right_wall {
                                    2
                                } else {
                                    1
                                };
                                region == group.region
                            };
                            let count = parent.nodes.iter().filter(|id| belongs(id)).count();
                            if belongs(&n) && count > 0 {
                                mass += q.mass / count as f64;
                            }
                            for (component, value) in projected.iter_mut().zip(q.momentum) {
                                *component += value / 8.;
                            }
                        }
                    }
                    if mass > 0. {
                        for v in &mut projected {
                            *v /= mass;
                        }
                    }
                    if let Some(fixed) = model.fixed_translation.get(&n) {
                        for (v, fixed) in projected.iter_mut().zip(fixed) {
                            if *fixed {
                                *v = 0.;
                            }
                        }
                    }
                    (n, projected)
                })
                .collect();
            samples.push(Sample {
                time,
                groups: mesh.clone(),
                state: state.clone(),
                internal,
                kinetic,
                fluid_kinetic,
                external,
                balance: internal + kinetic - external,
                reported_external: structural_work + rigid_kinetic,
                reported_balance: internal + kinetic - structural_work - rigid_kinetic,
                interface_work_defect: structural_work - work,
                momentum,
                region_mass,
                total_mass: region_mass.iter().sum::<f64>() + shell_mass,
                nodal_velocity,
                nodal_displacement: model
                    .nodes
                    .keys()
                    .filter(|_| snapshot)
                    .map(|&n| {
                        (
                            n,
                            if n == model.rigid_main || model.rigid_secondary.contains(&n) {
                                [wall_speed * time, 0., 0.]
                            } else {
                                [0.; 3]
                            },
                        )
                    })
                    .collect(),
            });
            if snapshot {
                next_output += output;
            }
        }
        if time == model.end {
            break;
        }
        if step >= 10_000_000 {
            return Err("native integration exceeded step guard".into());
        }
        let next_boundary = boundaries[boundaries.partition_point(|t| *t <= time)];
        let next_time = (time + maximum_dt).min(next_boundary).min(model.end);
        let dt = next_time - time;
        if dt <= 0. || !dt.is_finite() {
            return Err("native integration stalled".into());
        }
        let p: Vec<_> = mesh
            .iter()
            .zip(&state)
            .map(|(g, q)| pressure(model, g, *q))
            .collect();
        let mut change = vec![State::zero(); mesh.len()];
        for i in 0..mesh.len() - 1 {
            let j = i + 1;
            if mesh[i].region != mesh[j].region {
                continue;
            }
            // inimom_fvm.F forces solver 5 for TYPE22, overriding requested solver 3.
            let sound = (model.eos_coefficients[1] / model.fluid_density).sqrt();
            let z1 = state[i].mass / mesh[i].volume() * sound;
            let z2 = state[j].mass / mesh[j].volume() * sound;
            let u1 = state[i].momentum[0] / state[i].mass;
            let u2 = state[j].momentum[0] / state[j].mass;
            let speed = (z1 * u1 + z2 * u2 + p[i] - p[j]) / (z1 + z2);
            let donor = if speed >= 0. { i } else { j };
            let mut flux = State::zero();
            flux.add(state[donor], speed * mesh[i].area / mesh[donor].volume());
            let theta = (u1.abs().min(u2.abs()) / sound).min(1.);
            let face_pressure = (z2 * p[i] + z1 * p[j] + theta * z1 * z2 * (u1 - u2)) / (z1 + z2);
            flux.momentum[0] += face_pressure * mesh[i].area;
            flux.energy += face_pressure * speed * mesh[i].area;
            change[i].add(flux, -dt);
            change[j].add(flux, dt);
        }
        // Fixed outer walls and both sides of each moving shell have no mass flux.
        let mut moved = mesh.clone();
        let fluid_velocity: Vec<_> = state.iter().map(|q| q.momentum[0] / q.mass).collect();
        for i in 0..mesh.len() {
            let left = i == 0 || mesh[i - 1].region != mesh[i].region;
            let right = i + 1 == mesh.len() || mesh[i + 1].region != mesh[i].region;
            for (boundary, side, sign) in [(left, 0, 1.), (right, 1, -1.)] {
                if !boundary {
                    continue;
                }
                let velocity =
                    if (mesh[i].region == 0 && side == 0) || (mesh[i].region == 2 && side == 1) {
                        0.
                    } else {
                        wall_speed
                    };
                let sound = (model.eos_coefficients[1] / model.fluid_density).sqrt();
                let fluid_speed = state[i].momentum[0] / state[i].mass;
                let impedance = state[i].mass / mesh[i].volume() * sound;
                let theta = (fluid_speed.abs() / sound).min(1.);
                let wall_pressure =
                    p[i] - sign * 0.5 * impedance * theta * (fluid_speed - velocity);
                if velocity != 0. {
                    let neighbor = if side == 0 { i - 1 } else { i + 1 };
                    let other_speed = fluid_velocity[neighbor];
                    // I22FOR3 uses full impedance and the average two-sided Mach
                    // number for structural reaction work. Fluid boundary forces
                    // above use half impedance and one-sided Mach. Keep their
                    // numerical work difference explicit; never feed it into the
                    // conservative fluid state or its physical work-balance check.
                    let reaction_theta =
                        (0.5 * (fluid_speed.abs() + other_speed.abs()) / sound).min(1.);
                    let reaction_pressure =
                        p[i] - sign * impedance * reaction_theta * (fluid_speed - velocity);
                    structural_work += sign * dt * mesh[i].area * reaction_pressure * velocity;
                }
                let impulse = sign * dt * mesh[i].area * wall_pressure;
                change[i].momentum[0] += impulse;
                change[i].energy += impulse * velocity;
                work += impulse * velocity;
                moved[i].bounds[side] += dt * velocity;
            }
            state[i].add(change[i], 1.);
        }
        let new = groups(model, next_time)?;
        state = remap(&moved, &state, &new)?;
        mesh = new;
        time = next_time;
        step += 1;
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::{State, groups, remap};
    use crate::native::Model;

    #[test]
    fn original_small_pieces_join_correct_fluid_region() {
        let m = Model::original().unwrap();
        let g = groups(&m, 0.).unwrap();
        assert_eq!(g.len(), 9);
        let pocket = g.iter().find(|g| g.region == 1).unwrap();
        assert_eq!(pocket.master, 30);
        assert_eq!(pocket.bounds, [25., 36.]);
        assert_eq!(pocket.pieces.len(), 2);
        assert_eq!(pocket.volume(), 1100.);
    }

    #[test]
    fn equal_volume_cuts_select_the_original_outside_polyhedron() {
        let model = Model::original().unwrap();
        for (time, master, region) in [(30., 20, 0), (40., 30, 2), (140., 20, 2)] {
            let mesh = groups(&model, time).unwrap();
            assert_eq!(
                mesh.iter().find(|g| g.master == master).unwrap().region,
                region
            );
            assert!((mesh.iter().map(|g| g.volume()).sum::<f64>() - 9000.).abs() < 1e-8);
        }
    }

    #[test]
    fn topology_change_preserves_extensive_quantities_and_region_separation() {
        let model = Model::original().unwrap();
        let mut old = groups(&model, 29.999).unwrap();
        let new = groups(&model, 30.001).unwrap();
        // Advance only the original moving boundaries before conservative projection.
        for region in 0..3 {
            let indices: Vec<_> = old
                .iter()
                .enumerate()
                .filter(|(_, g)| g.region == region)
                .map(|(i, _)| i)
                .collect();
            if region != 0 {
                old[indices[0]].bounds[0] -= 0.0002;
            }
            if region != 2 {
                old[*indices.last().unwrap()].bounds[1] -= 0.0002;
            }
        }
        let state: Vec<_> = old
            .iter()
            .map(|g| State {
                mass: (1. + g.region as f64) * g.volume(),
                momentum: [g.volume(), 2. * g.volume(), 3. * g.volume()],
                energy: 7. * g.volume(),
            })
            .collect();
        let mapped = remap(&old, &state, &new).unwrap();
        for region in 0..3 {
            let mut before = State::zero();
            let mut after = State::zero();
            for (g, q) in old.iter().zip(&state) {
                if g.region == region {
                    before.add(*q, 1.);
                }
            }
            for (g, q) in new.iter().zip(&mapped) {
                if g.region == region {
                    after.add(*q, 1.);
                }
            }
            assert!((before.mass - after.mass).abs() < 1e-8);
            assert!((before.energy - after.energy).abs() < 1e-8);
            for d in 0..3 {
                assert!((before.momentum[d] - after.momentum[d]).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn full_original_trajectory_preserves_material_mass_and_work() {
        let model = Model::original().unwrap();
        let samples = super::solve(&model, 0.2, 1.).unwrap();
        assert_eq!(samples.first().unwrap().time, 0.);
        assert_eq!(samples.last().unwrap().time, 500.);
        assert!(samples.len() > 2501);
        assert!(
            samples
                .windows(2)
                .all(|p| p[1].time > p[0].time && p[1].time - p[0].time <= 0.2 + 1e-12)
        );
        // The first wall starts at X=25 and crosses the X=22 cell midpoint at t=30.
        for time in [30. - 0.2 / 1024., 30., 30. + 0.2 / 1024.] {
            assert!(samples.iter().any(|s| (s.time - time).abs() < 1e-12));
        }
        assert!(samples[0].channel("unknown history").is_none());
        assert!(samples[0].channel("bricks 20 bric20 ~12").is_none());
        for sample in samples {
            assert!(sample.nodal_displacement.is_empty() || sample.nodal_displacement.len() == 71);
            for (actual, expected) in sample
                .region_mass
                .into_iter()
                .zip([829600., 134200., 134200.])
            {
                assert!((actual - expected).abs() < 1e-5);
            }
            assert!((sample.balance - 900000.).abs() < 1e-5);
            assert!(sample.state.iter().all(|q| q.mass > 0.));
            for (id, displacement) in sample.nodal_displacement {
                if model.rigid_secondary.contains(&id) || id == model.rigid_main {
                    assert!((displacement[0] + 0.1 * sample.time).abs() < 1e-12);
                } else {
                    assert_eq!(displacement, [0.; 3]);
                }
            }
        }
    }
}
