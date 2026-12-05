//! Original-mesh admission for the `INT_7/small_boule` ball impact.
//!
//! Parses the retained vendor starter deck (nodes, both shell parts,
//! boundary set, both TYPE7 interfaces, moving wall and imposed wall
//! velocity) and rejects any drift from the pinned fixture. The separate
//! nested timestep-deletion fixture has its own admission and short duration.
//! Every admitted case retains its original shell/contact degrees of freedom.

// Rust guideline compliant 2026-02-21

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

#[path = "small_boule_events.rs"]
pub mod events;

const STARTER: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/small_boule/original_starter.rad"
);
const STARTER_SHA: &str = "f80552da087d5e20c266a0f7b621cb9c81a4be58b58531947ab0d4fc3aada6ee";
const IGSTI_STARTER: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_7/igsti/small_boule_igsti/original_starter.rad"
);
const IGSTI_STARTER_SHA: &str = "61ede4f4de8896d75dbfba2314c250ca2bf7aaa3846519812032067a314e66e6";

/// Independently admitted original ball-impact fixtures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Case {
    /// Constant-gap default stiffness fixture.
    Original,
    /// Variable-gap fixture with main/secondary stiffness combinations.
    Igsti,
    /// Separate short impact with interface timestep deletion.
    Dtmin,
}

impl Case {
    /// Original case identity in the fixed miniqa scope.
    pub const fn key(self) -> &'static str {
        match self {
            Self::Original => "INTERF/INT_7/small_boule",
            Self::Igsti => "INTERF/INT_7/igsti/small_boule_igsti",
            Self::Dtmin => "INTERF/INT_7/igsti/small_boule_igsti/dtmin_02",
        }
    }

    /// Original engine duration for this fixture.
    pub const fn end(self) -> f64 {
        match self {
            Self::Dtmin => 0.0025,
            Self::Original | Self::Igsti => END,
        }
    }
}

/// Original run duration.
pub const END: f64 = 0.13;
/// Shell thickness of both `/PROP/TYPE1` cards.
pub const THICKNESS: f64 = 1.0;
/// Material density (g/mm^3 deck units divided by 1000 internally by Radioss).
pub const RHO: f64 = 0.0078;
/// Young's modulus of `/MAT/PLAS_JOHNS/1`.
pub const YOUNG: f64 = 200_000.0;
/// Poisson ratio of `/MAT/PLAS_JOHNS/1`.
pub const NU: f64 = 0.29;

/// One original shell element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shell {
    /// Vendor element id.
    pub id: usize,
    /// Corner node indices in file order.
    pub nodes: [usize; 4],
    /// Zero-based part (0 = ball, 1 = rear shell).
    pub part: usize,
}

/// One `/INTER/TYPE7` definition with original default controls.
#[derive(Clone, Debug, PartialEq)]
pub struct Interface {
    /// Secondary (slave) node indices.
    pub secondary: Vec<usize>,
    /// Master part (0 = ball, 1 = rear shell).
    pub master_part: usize,
    /// Source IGSTI stiffness-combination flag.
    pub stiffness_formulation: u8,
    /// IGAP=2 thickness scale; absent for the constant-gap fixture.
    pub gap_scale: Option<f64>,
    /// Explicit original gap, overriding the default starter calculation.
    pub minimum_gap: Option<f64>,
    /// Explicit master element indices; absent means the complete master part.
    pub master_shells: Option<Vec<usize>>,
    /// Unscaled contact closing-time limit that permanently removes a secondary.
    pub deletion_dt: Option<f64>,
}

/// The admitted original model.
#[derive(Clone, Debug)]
pub struct Model {
    /// Hash-pinned original fixture.
    pub case: Case,
    /// Node ids in file order.
    pub node_ids: Vec<usize>,
    /// Reference coordinates by node index.
    pub reference: Vec<[f64; 3]>,
    /// All shell elements, ball first.
    pub shells: Vec<Shell>,
    /// Fully fixed node indices (`/BCS/1` 111/111).
    pub fixed: Vec<usize>,
    /// Both TYPE7 interfaces in deck order.
    pub interfaces: [Interface; 2],
    /// Rigid-wall master node index (1148).
    pub wall_master: usize,
    /// Second wall point defining the plane normal.
    pub wall_point: [f64; 3],
    /// Wall-slave node indices (`/GRNOD/NODE/7`).
    pub wall_secondary: Vec<usize>,
    /// Imposed constant wall velocity (X and Y from `/IMPVEL`).
    pub wall_velocity: [f64; 3],
}

fn checksum(text: &str) -> String {
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

fn numbers<T: std::str::FromStr>(line: &str) -> Vec<T> {
    line.split_whitespace()
        .filter_map(|field| field.parse().ok())
        .collect()
}

fn interface_controls(starter: &str, id: usize) -> Result<(u8, Option<f64>), String> {
    let marker = format!("/INTER/TYPE7/{id}\n");
    let body = starter.split_once(&marker).ok_or("missing TYPE7 card")?.1;
    let rows: Vec<_> = body
        .lines()
        .take_while(|line| !line.starts_with('/'))
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect();
    if rows.len() != 7 {
        return Err("unexpected TYPE7 card layout".into());
    }
    let flags = numbers::<u8>(rows[1]);
    let scales = numbers::<f64>(rows[2]);
    let factors = numbers::<f64>(rows[4]);
    if flags.len() != 9
        || flags[2] > 5
        || ![0, 2].contains(&flags[4])
        || scales.len() != 3
        || factors.len() != 5
        || factors.iter().any(|v| *v != 0.)
    {
        return Err("unsupported small_boule TYPE7 control".into());
    }
    let scale = if flags[4] == 2 {
        if !scales[0].is_finite() || scales[0] <= 0. {
            return Err("invalid IGAP=2 scale".into());
        }
        Some(scales[0])
    } else {
        None
    };
    Ok((flags[2], scale))
}

/// Combine the main and secondary stiffnesses of admitted TYPE7 fixtures.
///
/// # Panics
/// Panics for a formulation outside the admission-checked range 0-5.
pub(super) fn pair_stiffness(formulation: u8, main: f64, secondary: f64) -> f64 {
    let secondary = secondary.abs();
    match formulation {
        // I7STI3 initializes the default nodal multiplier to one.
        0 | 1 => main,
        2 => 0.5 * (main + secondary),
        3 => main.max(secondary),
        4 => main.min(secondary),
        5 => main * secondary / (main + secondary).max(1e-30),
        _ => unreachable!("admission rejects unsupported IGSTI controls"),
    }
}

impl Model {
    /// Parse and validate the pinned original starter deck.
    ///
    /// # Errors
    ///
    /// Returns an error on hash drift, missing cards, malformed rows,
    /// or any count differing from the original fixture.
    pub fn original() -> Result<Self, String> {
        Self::for_case(Case::Original)
    }

    /// Parse and validate an admitted original fixture.
    ///
    /// # Errors
    /// Rejects fixture hash drift, unsupported controls, and topology changes.
    pub fn for_case(case: Case) -> Result<Self, String> {
        if case == Case::Dtmin {
            return dtmin::model();
        }
        let (starter, hash) = match case {
            Case::Original => (STARTER, STARTER_SHA),
            Case::Igsti => (IGSTI_STARTER, IGSTI_STARTER_SHA),
            Case::Dtmin => unreachable!("handled by separate original-model admission"),
        };
        if checksum(starter) != hash {
            return Err("small_boule starter identity mismatch".into());
        }
        let mut node_ids = Vec::new();
        let mut reference = Vec::new();
        let mut index: BTreeMap<usize, usize> = BTreeMap::new();
        let mut shells: Vec<Shell> = Vec::new();
        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut section = "";
        let mut part = usize::MAX;
        let mut group_id = 0usize;
        let mut wall_point = None;
        let mut wall_master_id = 0usize;
        for raw in starter.lines() {
            let line = raw.trim();
            if line.starts_with('/') {
                section = match line {
                    "/NODE" => "node",
                    "/SHELL/1" => "shell0",
                    "/SHELL/2" => "shell1",
                    _ if line.starts_with("/PART/") => {
                        part = line[6..].parse::<usize>().map_err(|e| e.to_string())? - 1;
                        "part"
                    }
                    _ if line.starts_with("/GRNOD/NODE/") => {
                        group_id = line[12..]
                            .parse()
                            .map_err(|e: std::num::ParseIntError| e.to_string())?;
                        "group"
                    }
                    _ if line.starts_with("/RWALL/PLANE/") => "wall",
                    _ => "other",
                };
                continue;
            }
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            match section {
                "node" => {
                    let fields: Vec<&str> = line.split_whitespace().collect();
                    if fields.len() != 4 {
                        return Err(format!("malformed /NODE row: {line}"));
                    }
                    let id: usize = fields[0]
                        .parse()
                        .map_err(|e: std::num::ParseIntError| e.to_string())?;
                    let xyz: [f64; 3] =
                        std::array::from_fn(|i| fields[1 + i].parse().unwrap_or(f64::NAN));
                    if !xyz.iter().all(|v| v.is_finite()) || index.contains_key(&id) {
                        return Err(format!("invalid or duplicate node {id}"));
                    }
                    index.insert(id, node_ids.len());
                    node_ids.push(id);
                    reference.push(xyz);
                }
                "shell0" | "shell1" => {
                    let fields: Vec<usize> = numbers(line);
                    if fields.len() != 5 {
                        return Err(format!("malformed /SHELL row: {line}"));
                    }
                    let nodes: [usize; 4] = std::array::from_fn(|i| {
                        index.get(&fields[1 + i]).copied().unwrap_or(usize::MAX)
                    });
                    if nodes.contains(&usize::MAX) || part > 1 {
                        return Err(format!("shell {} references an unknown node", fields[0]));
                    }
                    shells.push(Shell {
                        id: fields[0],
                        nodes,
                        part,
                    });
                }
                "group" => {
                    // Group title lines carry no leading integer run of ids
                    // on every token; node rows are pure integer lists.
                    let ids: Vec<usize> = numbers(line);
                    if !ids.is_empty()
                        && ids.len() == line.split_whitespace().count()
                        && ids.iter().all(|id| index.contains_key(id))
                    {
                        groups
                            .entry(group_id)
                            .or_default()
                            .extend(ids.iter().map(|id| index[id]));
                    }
                }
                "wall" => {
                    let values: Vec<f64> = numbers(line);
                    // The X_M1 Y_M1 Z_M1 row is the only three-float row
                    // with values (1, 1, 0) in this fixture.
                    if values.len() == 3 && wall_point.is_none() {
                        wall_point = Some([values[0], values[1], values[2]]);
                    }
                    let ints: Vec<usize> = numbers(line);
                    if line.contains("1148") && wall_master_id == 0 && ints.len() >= 3 {
                        wall_master_id = 1148;
                    }
                }
                _ => {}
            }
        }
        if node_ids.len() != 149 || shells.len() != 113 {
            return Err(format!(
                "unexpected small_boule counts: {} nodes, {} shells",
                node_ids.len(),
                shells.len()
            ));
        }
        let ball = shells.iter().filter(|s| s.part == 0).count();
        if ball != 32 {
            return Err("unexpected ball shell count".into());
        }
        let group = |id: usize| -> Result<Vec<usize>, String> {
            groups
                .get(&id)
                .cloned()
                .ok_or_else(|| format!("missing /GRNOD/NODE/{id}"))
        };
        let fixed = group(2)?;
        if fixed.len() != 100 {
            return Err("unexpected fixed-node count".into());
        }
        let first_controls = interface_controls(starter, 1)?;
        let second_controls = interface_controls(starter, 2)?;
        let interfaces = [
            Interface {
                secondary: group(3)?,
                master_part: 1,
                stiffness_formulation: first_controls.0,
                gap_scale: first_controls.1,
                minimum_gap: None,
                master_shells: None,
                deletion_dt: None,
            },
            Interface {
                secondary: group(5)?,
                master_part: 0,
                stiffness_formulation: second_controls.0,
                gap_scale: second_controls.1,
                minimum_gap: None,
                master_shells: None,
                deletion_dt: None,
            },
        ];
        if interfaces.iter().any(|i| i.secondary.len() != 40) {
            return Err("unexpected TYPE7 secondary count".into());
        }
        let wall_secondary = group(7)?;
        if wall_secondary.len() != 40 {
            return Err("unexpected wall secondary count".into());
        }
        let wall_master = *index.get(&1148).ok_or("missing wall master node 1148")?;
        Ok(Self {
            case,
            node_ids,
            reference,
            shells,
            fixed,
            interfaces,
            wall_master,
            wall_point: wall_point.ok_or("missing rigid-wall point")?,
            wall_secondary,
            // /IMPVEL 1/2 impose FUNCT/1 = 10 in Y and X on nodes
            // 1147/1148 for the whole run.
            wall_velocity: [10.0, 10.0, 0.0],
        })
    }

    /// Outward wall-plane unit normal from the master node to M1.
    #[must_use]
    pub fn wall_normal(&self) -> [f64; 3] {
        let origin = self.reference[self.wall_master];
        let delta = [
            self.wall_point[0] - origin[0],
            self.wall_point[1] - origin[1],
            self.wall_point[2] - origin[2],
        ];
        let norm = delta.iter().map(|v| v * v).sum::<f64>().sqrt();
        [delta[0] / norm, delta[1] / norm, delta[2] / norm]
    }
}

#[path = "small_boule_dtmin.rs"]
mod dtmin;

use sonium_fem::physics::solid::{
    contact::{gap_penalty::GapContactDamping, quad_gap::quad_gap_response},
    plasticity::{
        law_metals::{Law2, Law2Flow, Law2State, MaxRateEffect},
        update::StressUpdateModel,
    },
    shell::crash::{DefShell, LayerStates, Q4CrashGeom, ShellResultants, plane_stress_step},
};

#[path = "shell_law2.rs"]
mod shell_law2;
use shell_law2::ExplicitShellLaw2;

fn dot(x: [f64; 3], y: [f64; 3]) -> f64 {
    (0..3).map(|d| x[d] * y[d]).sum()
}
fn local(g: &Q4CrashGeom, x: [f64; 3]) -> [f64; 3] {
    [dot(g.ex, x), dot(g.ey, x), dot(g.ez, x)]
}
fn global(g: &Q4CrashGeom, x: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|d| g.ex[d] * x[0] + g.ey[d] * x[1] + g.ez[d] * x[2])
}
fn compensated_add(value: &mut f64, correction: &mut f64, increment: f64) {
    let adjusted = increment - *correction;
    let next = *value + adjusted;
    *correction = (next - *value) - adjusted;
    *value = next;
}

// CDEFO3's selected IHBE<=1 branch followed by CSTRA3's dt/area scaling,
// shared with the friction driver (see bin/support/friction.rs).
fn transverse_membrane_correction(g: &Q4CrashGeom, velocity: &[f64; 24], dt: f64) -> [f64; 3] {
    let px1 = g.area * g.membrane_b[0];
    let px2 = g.area * g.membrane_b[2];
    let py1 = g.area * g.membrane_b[9];
    let py2 = g.area * g.membrane_b[11];
    let v13 = velocity[2] - velocity[14];
    let v24 = velocity[8] - velocity[20];
    let bounded = |x: f64| x.abs().max(1e-20).copysign(x);
    let a = 0.25 * dt * (v13 - v24).powi(2) / bounded(py1 + py2);
    let b = 0.25 * dt * (v13 + v24).powi(2) / bounded(px2 - px1);
    [
        (px2 - px1) * a * dt / g.area,
        (py1 + py2) * b * dt / g.area,
        ((py2 - py1) * a + (px1 + px2) * b) * dt / g.area,
    ]
}

type Increments = ([f64; 3], [f64; 3], [f64; 2]);

#[derive(Clone, Copy)]
struct ContactHistory {
    secondary_force: [f64; 3],
    master_forces: [[f64; 3]; 4],
    energy: f64,
    energy_rate: f64,
}

fn contact_time_defects(
    previous: Option<&ContactHistory>,
    current: Option<&ContactHistory>,
    secondary_velocity: [f64; 3],
    master_velocity: [[f64; 3]; 4],
    dt: f64,
) -> (f64, f64) {
    let power = |history: Option<&ContactHistory>| {
        history.map_or(0., |h| {
            dot(h.secondary_force, secondary_velocity)
                + h.master_forces
                    .iter()
                    .zip(master_velocity)
                    .map(|(f, v)| dot(*f, v))
                    .sum::<f64>()
        })
    };
    // Backward potential-rate quadrature and endpoint force averaging are
    // independent local errors. Neither uses the global energy residual.
    let potential = current.map_or(0., |h| h.energy)
        - previous.map_or(0., |h| h.energy)
        - dt * current.map_or(0., |h| h.energy_rate);
    let force = 0.5 * dt * (power(previous) - power(current));
    (potential, force)
}

fn strain_increments(g: &Q4CrashGeom, velocity: &[f64; 24], dt: f64) -> Increments {
    let mut membrane = [0.; 3];
    let mut curvature = [0.; 3];
    let mut shear = [0.; 2];
    for node in 0..4 {
        for row in 0..3 {
            membrane[row] += dt
                * (g.membrane_b[8 * row + 2 * node] * velocity[6 * node]
                    + g.membrane_b[8 * row + 2 * node + 1] * velocity[6 * node + 1]);
            for d in 0..3 {
                curvature[row] +=
                    dt * g.bending_b[12 * row + 3 * node + d] * velocity[6 * node + 2 + d];
            }
        }
        for row in 0..2 {
            for d in 0..3 {
                shear[row] += dt * g.shear_b[12 * row + 3 * node + d] * velocity[6 * node + 2 + d];
            }
        }
    }
    (membrane, curvature, shear)
}

fn material_work_defects(
    area: f64,
    previous: &ShellResultants,
    current: &ShellResultants,
    increments: &Increments,
    old_frame_increments: &Increments,
    correction: &[f64; 3],
) -> (f64, f64) {
    let frame = 0.5
        * area
        * ((0..3)
            .map(|d| {
                previous.membrane[d] * (increments.0[d] - old_frame_increments.0[d])
                    + previous.bending[d] * (increments.1[d] - old_frame_increments.1[d])
            })
            .sum::<f64>()
            + (0..2)
                .map(|d| previous.shear[d] * (increments.2[d] - old_frame_increments.2[d]))
                .sum::<f64>());
    let finite_increment = 0.5
        * area
        * (0..3)
            .map(|d| (previous.membrane[d] + current.membrane[d]) * correction[d])
            .sum::<f64>();
    (frame, finite_increment)
}

/// One exported state of the full ball/rear-shell system.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Sample {
    /// Sample time.
    pub time: f64,
    /// Source global force-epoch momentum, distinct from part-history velocities.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub force_epoch_momentum: Option<[f64; 3]>,
    /// Source global force-epoch translational and rotational kinetic energies.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub force_epoch_kinetic: Option<[f64; 2]>,
    /// Nodal displacements from the reference by node index.
    pub displacement: Vec<[f64; 3]>,
    /// Nodal velocities (translation, rotation) by node index.
    pub velocity: Vec<[f64; 6]>,
    /// Internal energy by part.
    pub internal: [f64; 2],
    /// Hourglass energy by part.
    pub hourglass: [f64; 2],
    /// Mean elastic modal-force work plus positive viscous hourglass work.
    pub hourglass_physical_work: [f64; 2],
    /// Translational kinetic energy by part.
    pub kinetic: [f64; 2],
    /// Rotational kinetic energy by part.
    pub rotation: [f64; 2],
    /// Kinetic energy of the mean adjacent halfstep velocity, including rotation.
    pub centered_kinetic: [f64; 2],
    /// Adjacent-halfstep velocity cross product for the discrete work identity.
    pub cross_kinetic: [f64; 2],
    /// Nonnegative kinetic correction between mean and cross halfstep energies.
    pub kinetic_staggering_energy: [f64; 2],
    /// Trapezoidal constraint-reaction work along completed physical drifts.
    pub constraint_reaction_work: f64,
    /// Signed material work discrepancy from changing the convected frame.
    pub material_frame_work_defect: f64,
    /// Signed work of the finite-step CDEFO3 membrane correction.
    pub material_increment_work_defect: f64,
    /// Signed hourglass frame and viscous-force time interpolation work.
    pub hourglass_work_defect: f64,
    /// Signed local contact potential-rate quadrature error.
    pub contact_potential_quadrature_work_defect: f64,
    /// Signed contact-force time interpolation work.
    pub contact_force_time_work_defect: f64,
    /// Linear momentum by part.
    pub momentum: [[f64; 3]; 2],
    /// Accumulated plastic work (all shells).
    pub plastic_work: f64,
    /// Contact elastic potential at the sample time.
    pub contact_elastic: f64,
    /// Accumulated contact normal dissipation.
    pub contact_damping: f64,
    /// Accumulated signed geometric contact power defect.
    pub contact_geometric_work: f64,
    /// Accumulated signed interpolation contact power defect.
    pub contact_interpolation_work: f64,
    /// Accumulated kinetic-energy loss at the moving wall (signed).
    pub wall_loss: f64,
    /// Work of the assembled force on the imposed-velocity wall nodes.
    pub imposed_work: f64,
    /// Source `RGWALP` collision contribution to reported external work.
    pub reported_wall_external_work: f64,
    /// Accumulated wall impulse on the ball nodes.
    pub wall_impulse: [f64; 3],
    /// Cumulative normal impulse on secondary nodes, in original interface order.
    pub interface_normal_impulse: [[f64; 3]; 2],
    /// Active TYPE7 pair count per interface at this sample.
    pub active_pairs: [usize; 2],
    /// Sum of secondary force magnitudes per interface.
    pub pair_force_sum: [f64; 2],
    /// PREC-deactivated secondary count per interface.
    pub deactivated_count: [usize; 2],
}

impl Sample {
    fn balance(&self) -> f64 {
        self.internal.iter().sum::<f64>()
            + self.hourglass_physical_work.iter().sum::<f64>()
            + self.kinetic.iter().sum::<f64>()
            + self.rotation.iter().sum::<f64>()
            + self.contact_elastic
            + self.contact_damping
            + self.wall_loss
    }

    /// Vendor `NO NAME` total: summed energies minus external work.
    ///
    /// `RGWALP` books its collision convention into `EXTERNAL WORK`,
    /// separately from physical wall input, so the wall-driven total
    /// appears here almost in full. The
    /// TYPE7 normal-viscous loss is not booked into `ECONTD` for the
    /// `IVIS2=0` branch (see the FOAM429 observation mapping), hence
    /// the contact damping and wall terms of [`Sample::balance`]
    /// stay out of this total.
    fn vendor_total(&self) -> f64 {
        self.internal.iter().sum::<f64>()
            + self.hourglass.iter().sum::<f64>()
            + self.kinetic.iter().sum::<f64>()
            + self.rotation.iter().sum::<f64>()
            + self.contact_elastic
            - self.imposed_work
            - self.reported_wall_external_work
    }

    /// Original history channel value, or `None` for an unmapped name.
    ///
    /// `node_index` maps original node ids to sample rows.
    #[must_use]
    pub fn channel(&self, name: &str, model: &Model) -> Option<f64> {
        for (index, prefix) in [
            "Interfaces 1 BOULE1D00_interface_1 ~",
            "Interfaces 2 BOULE1D00_interface_2 ~",
        ]
        .iter()
        .enumerate()
        {
            if let Some(component) = name.strip_prefix(prefix) {
                let component = component.parse::<usize>().ok()?.checked_sub(1)?;
                // THKIN stores main-side normal/tangential impulses. The
                // admitted frictionless fixtures have zero tangential force.
                return match component {
                    0..=2 => Some(-self.interface_normal_impulse[index][component]),
                    3..=5 => Some(0.),
                    _ => None,
                };
            }
        }
        if let Some(rest) = name.strip_prefix("BOULE1V3D00_th_nodes ") {
            let (id, a) = rest.split_once(" ~")?;
            let id: usize = id.parse().ok()?;
            let n = model.node_ids.iter().position(|x| *x == id)?;
            let a = a.parse::<usize>().ok()?.checked_sub(1)?;
            if a >= 6 {
                return None;
            }
            return Some(if a < 3 {
                self.displacement[n][a]
            } else {
                self.velocity[n][a - 3]
            });
        }
        if let Some(rest) = name.strip_prefix("Rigid walls 1148 BOULED00_rigid_wall_1 ~") {
            return match rest {
                "1" => Some(-self.wall_impulse[0]),
                "2" => Some(-self.wall_impulse[1]),
                "3" => Some(-self.wall_impulse[2]),
                "4" | "5" | "6" => Some(0.),
                _ => None,
            };
        }
        for (prefix, part) in [("BOULE ", 0usize), ("COQUE ARRIERE ", 1usize)] {
            if let Some(field) = name.strip_prefix(prefix) {
                return match field {
                    "IE" => Some(self.internal[part]),
                    "KE" => Some(self.kinetic[part]),
                    "MASS" => Some(part_mass(model, part)),
                    "HE" => Some(self.hourglass[part]),
                    "XMOM" => Some(self.momentum[part][0]),
                    "YMOM" => Some(self.momentum[part][1]),
                    "ZMOM" => Some(self.momentum[part][2]),
                    "HEAT" | "ERODED" => Some(0.),
                    _ => None,
                };
            }
        }
        Some(match name {
            "MASS" => part_mass(model, 0) + part_mass(model, 1),
            "INTERNAL ENERGY" => self.internal.iter().sum(),
            "KINETIC ENERGY" => self
                .force_epoch_kinetic
                .map_or_else(|| self.kinetic.iter().sum(), |energy| energy[0]),
            "ROTATION ENERGY" => self
                .force_epoch_kinetic
                .map_or_else(|| self.rotation.iter().sum(), |energy| energy[1]),
            "HOURGLASS ENERGY" => self.hourglass.iter().sum(),
            // hist2.F emits ECONT for both contact fields; the
            // IVIS2=0 TYPE7 branch does not book its normal viscous
            // loss into ECONTD.
            "CONTACT ENERGY" | "ELASTIC CONTACT ENERGY" => self.contact_elastic,
            "DAMPING CONTACT ENERGY" => 0.,
            "EXTERNAL WORK" => self.imposed_work + self.reported_wall_external_work,
            "PLASTIC WORK" => self.plastic_work,
            "NO NAME" => self.vendor_total(),
            "X-MOMENTUM" => self.force_epoch_momentum.map_or_else(
                || self.momentum.iter().map(|m| m[0]).sum(),
                |momentum| momentum[0],
            ),
            "Y-MOMENTUM" => self.force_epoch_momentum.map_or_else(
                || self.momentum.iter().map(|m| m[1]).sum(),
                |momentum| momentum[1],
            ),
            "Z-MOMENTUM" => self.force_epoch_momentum.map_or_else(
                || self.momentum.iter().map(|m| m[2]).sum(),
                |momentum| momentum[2],
            ),
            "ADDED MASS"
            | "FRICTIONAL CONTACT ENERGY"
            | "INLET ENERGY"
            | "INLET MASS"
            | "OUTLET ENERGY"
            | "OUTLET MASS"
            | "PERCENTAGE ADDED MASS"
            | "SPRING ENERGY" => 0.,
            _ => return None,
        })
    }
}

/// Translational mass of one part from its shell areas.
///
/// # Panics
/// Panics if an admitted nested fixture is mutated to contain invalid shell geometry.
#[must_use]
pub fn part_mass(model: &Model, part: usize) -> f64 {
    model
        .shells
        .iter()
        .filter(|s| s.part == part)
        .map(|s| {
            let p = s.nodes.map(|n| model.reference[n]);
            if model.case == Case::Dtmin {
                // Initial part mass must use the same projected shell area
                // as the starter's nodal mass assembly, including warped quads.
                return RHO
                    * THICKNESS
                    * Q4CrashGeom::from_corners_convected_v4(p, THICKNESS)
                        .expect("admitted original shell geometry")
                        .area;
            }
            let tri = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
                let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                0.5 * (u[1] * v[2] - u[2] * v[1])
                    .hypot(u[2] * v[0] - u[0] * v[2])
                    .hypot(u[0] * v[1] - u[1] * v[0])
            };
            RHO * THICKNESS * (tri(p[0], p[1], p[2]) + tri(p[0], p[2], p[3]))
        })
        .sum()
}

/// Integrate the original impact at a fixed step.
///
/// Shells use the V4 convected frame with the friction driver's
/// source-selected strain correction and the deck's 0.01 hourglass
/// coefficients. The vendor-resolved formulation is Belytschko-Tsay
/// (Ishell=1) with NPT=3 surface/midplane samples and the
/// explicit plane-stress LAW2 projection (a=180, b=450, n=0.5,
/// cap 380, rate and thermal terms zero). TYPE7 pairs use a
/// brute-force closest-quad search with the source finite-gap
/// kernel; the wall is the moving frictionless plane through the
/// prescribed master node.
///
/// # Errors
///
/// Returns an error on invalid steps/intervals, admission failure,
/// degenerate geometry, or nonfinite state.
pub fn solve(dt: f64, output_interval: f64) -> Result<Vec<Sample>, String> {
    solve_with(Case::Original, dt, output_interval, true, true)
}

/// Integrate an admitted original fixture without changing its physical controls.
///
/// # Errors
/// Rejects invalid integration/output steps, fixture drift and nonfinite state.
pub fn solve_case(case: Case, dt: f64, output_interval: f64) -> Result<Vec<Sample>, String> {
    solve_with(case, dt, output_interval, true, true)
}

/// Integrate the original DTMIN fixture on independently chosen numerical epochs.
///
/// Every supplied epoch is observed. Material updates use the incoming drift
/// interval; velocity kicks span the adjacent half intervals.
///
/// # Errors
/// Rejects other fixtures, incomplete or unordered grids, nonfinite steps,
/// intervals above the admitted maximum, and invalid physical state.
pub fn solve_dtmin_epochs(epochs: &[f64]) -> Result<Vec<Sample>, String> {
    if epochs.len() < 2
        || epochs.len() > 10_000_001
        || epochs[0] != 0.
        || epochs.last().copied() != Some(Case::Dtmin.end())
        || epochs
            .windows(2)
            .any(|t| !t[0].is_finite() || !t[1].is_finite() || t[1] <= t[0] || t[1] - t[0] > 1e-4)
    {
        return Err("invalid original DTMIN integration epochs".into());
    }
    solve_epochs(Case::Dtmin, epochs[1], epochs[1], true, true, Some(epochs))
}

fn solve_with(
    case: Case,
    dt: f64,
    output_interval: f64,
    contact_enabled: bool,
    wall_enabled: bool,
) -> Result<Vec<Sample>, String> {
    solve_epochs(
        case,
        dt,
        output_interval,
        contact_enabled,
        wall_enabled,
        None,
    )
}

fn solve_epochs(
    case: Case,
    dt: f64,
    output_interval: f64,
    contact_enabled: bool,
    wall_enabled: bool,
    epochs: Option<&[f64]>,
) -> Result<Vec<Sample>, String> {
    let end = case.end();
    if epochs.is_none()
        && (!dt.is_finite()
            || !(1e-9..=1e-4).contains(&dt)
            || !output_interval.is_finite()
            || output_interval <= 0.
            || output_interval > end)
    {
        return Err("invalid step or output interval".into());
    }
    let steps = epochs.map_or_else(|| (end / dt).round() as usize, |t| t.len() - 1);
    let stride = if epochs.is_some() {
        1
    } else {
        (output_interval / dt).round() as usize
    };
    if epochs.is_none()
        && (steps == 0
            || (steps as f64 * dt - end).abs() > 1e-15
            || stride == 0
            || (stride as f64 * dt - output_interval).abs() > 1e-15)
    {
        return Err("step does not divide the output interval or duration".into());
    }
    let model = Model::for_case(case)?;
    let nn = model.node_ids.len();
    let def = DefShell::explicit_defaults();
    // /MAT/PLAS_JOHNS/1: c=0, EPS_DOT_0=0, m=0 and zero thermal data
    // leave the rate-independent Johnson-Cook branch capped at 380.
    let material = ExplicitShellLaw2 {
        law: Law2::new(
            YOUNG,
            NU,
            Law2Flow::JohnsonCook {
                a: 180.,
                b: 450.,
                n: 0.5,
                c: 0.,
            },
            0.,
            0.,
            0.,
            298.,
            0.,
            380.,
            MaxRateEffect::Scaled,
            1e30,
            0.,
            1e30,
        ),
        projection: true,
        shell_rate: None,
    };
    let mut mass = vec![[0.; 6]; nn];
    let mut nodal_stiffness = vec![0.; nn];
    let mut adjacent_shell_count = vec![0_u32; nn];
    let mut node_parts = vec![None; nn];
    // Ismstr=1 (both deck props): CDERI3 freezes the local geometry
    // (PX/PY, area, warp) at the first cycle; only the frame convects.
    let mut reference_geoms = Vec::with_capacity(model.shells.len());
    for shell in &model.shells {
        let corners = shell.nodes.map(|n| model.reference[n]);
        let g = Q4CrashGeom::from_corners_convected_v4(corners, THICKNESS)
            .map_err(|e| e.to_string())?;
        let lumped = g.lumped_masses(RHO);
        for (k, &node) in shell.nodes.iter().enumerate() {
            nodal_stiffness[node] += YOUNG * THICKNESS;
            adjacent_shell_count[node] += 1;
            node_parts[node] = Some(shell.part);
            for d in 0..6 {
                mass[node][d] += lumped[6 * k + d]
                    + if d >= 3 {
                        lumped[6 * k] * g.area / 9.
                    } else {
                        0.
                    };
            }
        }
        reference_geoms.push(g);
    }
    // ASSTIFI's pure-shell branch averages adjacent E*t values. There are
    // no solid, beam or spring contributions in either admitted fixture.
    for (stiffness, count) in nodal_stiffness.iter_mut().zip(adjacent_shell_count) {
        if count > 0 {
            *stiffness /= f64::from(count);
        }
    }
    let fixed: std::collections::BTreeSet<usize> = model.fixed.iter().copied().collect();
    let wall_nodes: Vec<usize> = [1147, 1148]
        .iter()
        .map(|id| {
            model
                .node_ids
                .iter()
                .position(|x| x == id)
                .ok_or("missing wall node")
        })
        .collect::<Result<_, _>>()?;
    let mut x: Vec<[f64; 3]> = model.reference.clone();
    let mut v = vec![[0.; 6]; nn];
    if case == Case::Dtmin {
        // Original /INIVEL/TRA/1 applies only to part 1, before cycle zero.
        for shell in model.shells.iter().filter(|shell| shell.part == 0) {
            for &node in &shell.nodes {
                v[node][0] = 1000.;
            }
        }
    }
    let mut x_correction = vec![[0.; 3]; nn];
    let mut v_correction = vec![[0.; 6]; nn];
    // LAYINI's ordinary-shell branch takes COQINI Z0/WF/WM, rather
    // than the Gauss table used by the composite-layer branch.
    // Retain its legacy single-precision moment-weight literals.
    // NPT=3 surface/midplane layers, previous-step
    // resultants for trapezoidal work, transverse shear stress, and
    // accumulated section work densities per shell.
    let mut layers: Vec<LayerStates<Law2State>> = (0..model.shells.len())
        .map(|_| {
            let mut layers = LayerStates::new_piecewise_linear(Law2State::new(298.), 3, THICKNESS)
                .map_err(|e| e.to_string())?;
            let moment_weight = f64::from(0.083_333_3_f32) * THICKNESS * THICKNESS;
            layers.points[0].moment_weight = -moment_weight;
            layers.points[2].moment_weight = moment_weight;
            Ok::<_, String>(layers)
        })
        .collect::<Result<_, _>>()?;
    let mut previous_resultants = vec![ShellResultants::default(); model.shells.len()];
    let mut previous_frames: Vec<_> = reference_geoms.iter().map(|g| [g.ex, g.ey, g.ez]).collect();
    let mut previous_modal_viscous = vec![[0.; 5]; model.shells.len()];
    let mut material_frame_work_defect = 0.;
    let mut material_increment_work_defect = 0.;
    let mut hourglass_work_defect = 0.;
    let mut previous_contact = BTreeMap::<(usize, usize, usize), ContactHistory>::new();
    let mut contact_potential_quadrature_work_defect = 0.;
    let mut contact_force_time_work_defect = 0.;
    let mut shear_stress = vec![[0.; 2]; model.shells.len()];
    // CHVIS3 elastic hourglass history forces (membrane x/y, warp z).
    let mut hg_history = vec![[0.; 3]; model.shells.len()];
    let mut internal = [0.; 2];
    let mut hourglass_energy = [0.; 2];
    let mut hourglass_physical_work = [0.; 2];
    let mut membrane_energy = vec![0.; model.shells.len()];
    let mut bending_energy = vec![0.; model.shells.len()];
    let mut plastic_work = 0.;
    let (mut contact_damping_work, mut contact_geometric_work, mut contact_interpolation_work) =
        (0., 0., 0.);
    let mut wall_loss = 0.;
    let mut imposed_work = 0.;
    let mut reported_wall_external_work = 0.;
    let mut wall_impulse = [0.; 3];
    let mut interface_normal_impulse = [[0.; 3]; 2];
    let mut previous_constraint_reaction = vec![[0.; 3]; nn];
    let mut constraint_reaction_work = 0.;
    // i7for3.F PREC deactivation: a secondary whose remaining gap
    // fraction (GAP-PENE)/GAP falls below PREC=1e-10 (double
    // precision) is permanently removed from that interface
    // (STFN=-|STFN|, zero force from that cycle on).
    let mut deactivated = vec![vec![false; nn]; model.interfaces.len()];
    let normal = model.wall_normal();
    let damping = GapContactDamping {
        normal_ratio: 0.05,
        quadratic_ratio: 0.4,
        tangential_ratio: 0.,
        friction: 0.,
    };
    // Both deck interfaces run with Igap=0 (constant gap) and no
    // explicit Gapmin, so the starter sets each interface gap to the
    // mean master thickness capped by half the minimum master-segment
    // edge length (i7sti3/I4GMX3). With unit thickness everywhere the
    // cap is active: 0.3605551275464 for the first interface and
    // 0.1464462770740 for the second in the vendor starter output.
    // Inacti resolves to 0, so initial penetrations carry no offset.
    let mut interface_gap = Vec::new();
    for interface in &model.interfaces {
        let mut min_edge = f64::INFINITY;
        for shell in model
            .shells
            .iter()
            .filter(|shell| shell.part == interface.master_part)
        {
            for k in 0..4 {
                let a = model.reference[shell.nodes[k]];
                let b = model.reference[shell.nodes[(k + 1) % 4]];
                let edge = dot(sub3(a, b), sub3(a, b)).sqrt();
                if edge > 0. {
                    min_edge = min_edge.min(edge);
                }
            }
        }
        let minimum_gap = THICKNESS.min(0.5 * min_edge);
        // IGAP=2 uses scaled half-thickness on each side and the starter's
        // minimum-gap floor. ITHK=0 keeps all admitted thicknesses constant.
        interface_gap.push(interface.minimum_gap.unwrap_or_else(|| {
            interface
                .gap_scale
                .map_or(minimum_gap, |scale| (scale * THICKNESS).max(minimum_gap))
        }));
    }
    if interface_gap
        .iter()
        .any(|gap| !gap.is_finite() || *gap <= 0.)
    {
        return Err("invalid starter-computed interface gap".into());
    }
    let master_shells: Vec<Vec<usize>> = model
        .interfaces
        .iter()
        .map(|interface| {
            interface.master_shells.clone().unwrap_or_else(|| {
                (0..model.shells.len())
                    .filter(|&si| model.shells[si].part == interface.master_part)
                    .collect()
            })
        })
        .collect();
    let mut master_bounds = vec![([0.; 3], 0.); model.shells.len()];
    let mut samples = Vec::new();
    for step in 0..=steps {
        let time = epochs.map_or(step as f64 * dt, |t| t[step]);
        // Keep the legacy constant-step path's operands unchanged. In a
        // variable grid, stress increments follow the completed drift while
        // a kick connects its incoming and outgoing half-step velocities.
        let dt = epochs.map_or(dt, |t| {
            if step == 0 {
                t[1] - t[0]
            } else {
                t[step] - t[step - 1]
            }
        });
        let drift_dt = epochs.map_or(dt, |t| {
            if step == steps {
                dt
            } else {
                t[step + 1] - t[step]
            }
        });
        let kick_dt = if epochs.is_none() {
            dt
        } else if step == 0 {
            0.5 * drift_dt
        } else {
            0.5 * (dt + drift_dt)
        };
        let mut force = vec![[0.; 6]; nn];
        // Wall master kinematics for this step's geometry.
        for &n in &wall_nodes {
            x[n] = std::array::from_fn(|d| model.reference[n][d] + model.wall_velocity[d] * time);
            v[n] = [
                model.wall_velocity[0],
                model.wall_velocity[1],
                model.wall_velocity[2],
                0.,
                0.,
                0.,
            ];
        }
        for (si, shell) in model.shells.iter().enumerate() {
            let corners = shell.nodes.map(|n| x[n]);
            // Frozen Ismstr=1 operators under the convected frame. Update only
            // the frame instead of rebuilding local operators discarded here.
            let mut g = reference_geoms[si].clone();
            g.convect_v4(corners).map_err(|e| e.to_string())?;
            let mut lv = [0.; 24];
            for (k, &node) in shell.nodes.iter().enumerate() {
                for block in 0..2 {
                    let values = std::array::from_fn(|d| v[node][3 * block + d]);
                    lv[6 * k + 3 * block..6 * k + 3 * block + 3]
                        .copy_from_slice(&local(&g, values));
                }
            }
            let mut membrane = [0.; 3];
            let mut curvature = [0.; 3];
            let mut shear_increment = [0.; 2];
            for k in 0..4 {
                for row in 0..3 {
                    membrane[row] += dt
                        * (g.membrane_b[8 * row + 2 * k] * lv[6 * k]
                            + g.membrane_b[8 * row + 2 * k + 1] * lv[6 * k + 1]);
                    for d in 0..3 {
                        curvature[row] +=
                            dt * g.bending_b[12 * row + 3 * k + d] * lv[6 * k + 2 + d];
                    }
                }
                for row in 0..2 {
                    for d in 0..3 {
                        shear_increment[row] +=
                            dt * g.shear_b[12 * row + 3 * k + d] * lv[6 * k + 2 + d];
                    }
                }
            }
            let correction = transverse_membrane_correction(&g, &lv, dt);
            let membrane_base = membrane;
            let mut previous_local_velocity = [0.; 24];
            for (k, &node) in shell.nodes.iter().enumerate() {
                for block in 0..2 {
                    for (axis, frame) in previous_frames[si].iter().enumerate() {
                        previous_local_velocity[6 * k + 3 * block + axis] =
                            (0..3).map(|d| frame[d] * v[node][3 * block + d]).sum();
                    }
                }
            }
            let (old_membrane, old_curvature, old_shear) =
                strain_increments(&g, &previous_local_velocity, dt);
            for d in 0..3 {
                membrane[d] += correction[d];
            }
            // Layerwise NPT=3 LAW2 update: plane-stress projection at
            // each surface/midplane sample, separate membrane/moment
            // weights for linear stress interpolation, transverse
            // shear elastic at the deck default 5/6 factor. Work
            // densities keep the trapezoidal resultant definitions
            // (shear folded into the membrane density).
            let previous = previous_resultants[si];
            let mut resultants = ShellResultants::default();
            let mut plastic_density = 0.;
            {
                let layer_set = &mut layers[si];
                for slot in 0..layer_set.states.len() {
                    let point = layer_set.points[slot];
                    let (update, _) = plane_stress_step(
                        &material,
                        &layer_set.states[slot],
                        &membrane,
                        &curvature,
                        point.z,
                        dt,
                        def.plasticity,
                    )
                    .map_err(|e| e.to_string())?;
                    material.commit(&mut layer_set.states[slot], &update);
                    resultants.membrane[0] += point.weight * update.stress[0];
                    resultants.membrane[1] += point.weight * update.stress[1];
                    resultants.membrane[2] += point.weight * update.stress[3];
                    resultants.bending[0] += point.moment_weight * update.stress[0];
                    resultants.bending[1] += point.moment_weight * update.stress[1];
                    resultants.bending[2] += point.moment_weight * update.stress[3];
                    let s = update.stress;
                    let q = (s[0] * s[0] + s[1] * s[1] - s[0] * s[1] + 3. * s[3] * s[3]).sqrt();
                    plastic_density +=
                        point.weight * q * update.delta_equiv_plastic_strain / THICKNESS;
                }
            }
            let shear_modulus = (5. / 6.) * YOUNG / (2. * (1. + NU));
            for d in 0..2 {
                shear_stress[si][d] += shear_modulus * shear_increment[d];
            }
            resultants.shear = shear_stress[si].map(|s| s * THICKNESS);
            // For the actual completed drift, material work uses B_current
            // while trapezoidal nodal-force work pairs the old stress with
            // B_previous. This analytic difference uses neither kinetic
            // energy nor a global balance residual.
            let (frame_defect, increment_defect) = material_work_defects(
                g.area,
                &previous,
                &resultants,
                &(membrane_base, curvature, shear_increment),
                &(old_membrane, old_curvature, old_shear),
                &correction,
            );
            material_frame_work_defect += frame_defect;
            material_increment_work_defect += increment_defect;
            let trap3 = |old: [f64; 3], new: [f64; 3], inc: [f64; 3]| {
                0.5 * (0..3).map(|d| (old[d] + new[d]) * inc[d]).sum::<f64>() / THICKNESS
            };
            let d_membrane_density = trap3(previous.membrane, resultants.membrane, membrane)
                + 0.5
                    * (0..2)
                        .map(|d| (previous.shear[d] + resultants.shear[d]) * shear_increment[d])
                        .sum::<f64>()
                    / THICKNESS;
            let d_bending_density = trap3(previous.bending, resultants.bending, curvature);
            previous_resultants[si] = resultants;
            let mut local_force = [0.; 24];
            for k in 0..4 {
                for row in 0..3 {
                    local_force[6 * k] +=
                        g.area * g.membrane_b[8 * row + 2 * k] * resultants.membrane[row];
                    local_force[6 * k + 1] +=
                        g.area * g.membrane_b[8 * row + 2 * k + 1] * resultants.membrane[row];
                    for d in 0..3 {
                        local_force[6 * k + 2 + d] +=
                            g.area * g.bending_b[12 * row + 3 * k + d] * resultants.bending[row];
                    }
                }
                for row in 0..2 {
                    for d in 0..3 {
                        local_force[6 * k + 2 + d] +=
                            g.area * g.shear_b[12 * row + 3 * k + d] * resultants.shear[row];
                    }
                }
            }
            // CHVIS3 hourglass control for Ishell=1/Ismstr=1: raw
            // alternating modes, quadratic viscosity (HVISC=1/2) and
            // elastic history forces (HELAS=1/2); the linear viscous
            // branch is off by engine default (HVLIN=0). Deck
            // hm=hf=hr=0.01, SHF=5/6.
            let gamma = [1., -1., 1., -1.];
            let shfpr3 = (5. / 6.) / (3. * (1. + NU));
            let r1 = 25. * RHO;
            let t2a = THICKNESS * THICKNESS * g.area;
            let h1q = r1 * (0.5 * 0.01) * THICKNESS * g.area.sqrt();
            let h2q = r1 * (0.5 * 0.01) * shfpr3.sqrt() * THICKNESS * THICKNESS;
            let h3q = 0.5 * 0.01 * r1 * 0.072169 * t2a;
            let hh1 = 0.01 * (YOUNG / 4.) * 0.5 * THICKNESS * dt;
            let px1 = 0.5 * (g.local[1].1 - g.local[3].1);
            let py1 = 0.5 * (g.local[3].0 - g.local[1].0);
            let px2 = 0.5 * (g.local[2].1 - g.local[0].1);
            let py2 = -0.5 * (g.local[2].0 - g.local[0].0);
            let bsum = px1 * px1 + py1 * py1 + px2 * px2 + py2 * py2;
            if !(bsum > 0.) {
                return Err("degenerate shell hourglass geometry".into());
            }
            let hh2 = 0.01 * (YOUNG / 4.) * 0.5 * shfpr3 * THICKNESS.powi(3) * dt / bsum;
            for d in 0..5 {
                let modal_v: f64 = (0..4).map(|k| gamma[k] * lv[6 * k + d]).sum();
                let old_elastic_force = if d < 3 { hg_history[si][d] } else { 0. };
                let modal_force = if d < 2 {
                    hg_history[si][d] += hh1 * modal_v;
                    hg_history[si][d] + h1q * modal_v.abs() * modal_v
                } else if d == 2 {
                    hg_history[si][2] += hh2 * modal_v;
                    hg_history[si][2] + h2q * modal_v.abs() * modal_v
                } else {
                    h3q * modal_v.abs() * modal_v
                };
                hourglass_energy[shell.part] += modal_force * modal_v * dt;
                let new_elastic_force = if d < 3 { hg_history[si][d] } else { 0. };
                // Keep CHVIS3's endpoint reporting above. Independent
                // modal work integrates the elastic force over its increment.
                let physical_force = modal_force - 0.5 * (new_elastic_force - old_elastic_force);
                hourglass_physical_work[shell.part] += physical_force * modal_v * dt;
                let previous_modal_v: f64 = (0..4)
                    .map(|k| gamma[k] * previous_local_velocity[6 * k + d])
                    .sum();
                let viscous_force = modal_force - new_elastic_force;
                hourglass_work_defect += 0.5
                    * dt
                    * ((old_elastic_force + viscous_force) * modal_v
                        - (old_elastic_force + previous_modal_viscous[si][d]) * previous_modal_v);
                previous_modal_viscous[si][d] = viscous_force;
                for k in 0..4 {
                    local_force[6 * k + d] += gamma[k] * modal_force;
                }
            }
            previous_frames[si] = [g.ex, g.ey, g.ez];
            let volume = g.area * THICKNESS;
            membrane_energy[si] += volume * d_membrane_density;
            bending_energy[si] += volume * d_bending_density;
            internal[shell.part] += volume * (d_membrane_density + d_bending_density);
            plastic_work += volume * plastic_density;
            for (k, &node) in shell.nodes.iter().enumerate() {
                for block in 0..2 {
                    let f = global(
                        &g,
                        std::array::from_fn(|d| local_force[6 * k + 3 * block + d]),
                    );
                    for d in 0..3 {
                        force[node][3 * block + d] -= f[d];
                    }
                }
            }
        }
        // Each master has the same bounds for every secondary at this epoch.
        // Retain the original arithmetic and candidate order; sharing these
        // bounds avoids repeating four distance evaluations per node/pair.
        if contact_enabled {
            for (shell, bounds) in model.shells.iter().zip(&mut master_bounds) {
                let center =
                    std::array::from_fn(|d| shell.nodes.iter().map(|&n| x[n][d]).sum::<f64>() / 4.);
                let reach = shell
                    .nodes
                    .iter()
                    .map(|&n| dot(sub3(x[n], center), sub3(x[n], center)).sqrt())
                    .fold(0., f64::max)
                    + THICKNESS;
                *bounds = (center, reach);
            }
        }
        // TYPE7 finite-gap contact: retain every eligible master quad.
        let mut contact_elastic = 0.;
        let mut step_damping = 0.;
        let mut step_geometric = 0.;
        let mut step_interpolation = 0.;
        let mut active_pairs = [0usize; 2];
        let mut pair_force_sum = [0f64; 2];
        let mut interface_normal_force = [[0.; 3]; 2];
        let mut current_contact = BTreeMap::new();
        for (ii, interface) in model.interfaces.iter().enumerate() {
            if !contact_enabled {
                continue;
            }
            for &secondary in &interface.secondary {
                if deactivated[ii][secondary] {
                    continue;
                }
                // Vendor TYPE7 applies every candidate pair inside the
                // gap, not only the deepest (mean possible impacts per
                // node is a search statistic, not a force selection).
                for &si in &master_shells[ii] {
                    let shell = &model.shells[si];
                    if shell.nodes.contains(&secondary) {
                        continue;
                    }
                    // No neighboring-segment exclusion: the vendor
                    // starter prints FLAGREMNODE: NOT CONSIDER
                    // NEIGHBORING for this deck (IPARI(63)=1), so the
                    // engine keeps every segment except the secondary's
                    // own (i7tri.F NN/=N1..N4). The earlier ring
                    // exclusion here had no vendor counterpart.
                    let (center, reach) = master_bounds[si];
                    if dot(sub3(x[secondary], center), sub3(x[secondary], center)).sqrt() > reach {
                        continue;
                    }
                    let gap = interface_gap[ii];
                    let evaluated = quad_gap_response(
                        shell.nodes.map(|n| x[n]),
                        shell.nodes.map(|n| std::array::from_fn(|d| v[n][d])),
                        x[secondary],
                        std::array::from_fn(|d| v[secondary][d]),
                        mass[secondary][0],
                        pair_stiffness(
                            interface.stiffness_formulation,
                            YOUNG * THICKNESS,
                            nodal_stiffness[secondary],
                        ),
                        gap,
                        damping,
                    );
                    // Complete gap closure is the vendor PREC removal
                    // event, not a solver failure (i7for3.F:936-970).
                    let evaluated = match evaluated {
                        Err(e)
                            if e.contains("complete gap closure")
                                || e.contains("exceeds finite-gap domain") =>
                        {
                            deactivated[ii][secondary] = true;
                            break;
                        }
                        other => other?,
                    };
                    if let Some(pair) = evaluated {
                        // I7FOR3 applies positive per-interface Dtmin before
                        // the global /DT/INTER/DEL setting, without scaling
                        // either removal threshold by the integration step.
                        if interface
                            .deletion_dt
                            .is_some_and(|limit| pair.kinematic_time_step <= limit)
                        {
                            deactivated[ii][secondary] = true;
                            // The source zeroes this candidate's STIF in the
                            // current batch; other candidates finish this epoch.
                            continue;
                        }
                        // PREC removal: zero force from this cycle on.
                        if (gap - pair.overlap) / gap < 1e-10 {
                            deactivated[ii][secondary] = true;
                            break;
                        }
                        active_pairs[ii] += 1;
                        for d in 0..3 {
                            interface_normal_force[ii][d] += pair.secondary_normal_force[d];
                        }
                        current_contact.insert(
                            (ii, secondary, si),
                            ContactHistory {
                                secondary_force: pair.secondary_force,
                                master_forces: pair.master_forces,
                                energy: pair.response.elastic.energy,
                                energy_rate: pair.elastic_energy_rate,
                            },
                        );
                        pair_force_sum[ii] +=
                            dot(pair.secondary_force, pair.secondary_force).sqrt();
                        contact_elastic += pair.response.elastic.energy;
                        step_damping += pair.response.normal_dissipation * dt;
                        step_geometric += pair.geometric_power_defect * dt;
                        step_interpolation += pair.interpolation_power_defect * dt;
                        for d in 0..3 {
                            force[secondary][d] += pair.secondary_force[d];
                            for (k, &node) in model.shells[si].nodes.iter().enumerate() {
                                force[node][d] += pair.master_forces[k][d];
                            }
                        }
                        if let Some(limit) = interface.deletion_dt {
                            // I7FOR3's later stiffness criterion includes the
                            // damping coefficient / DT12 and every nonrigid
                            // participating nodal mass. This deletion retains
                            // the current force; it removes the secondary from
                            // subsequent searches. Unlike the earlier closing-
                            // time removal, it must not discard this impulse.
                            let stiffness = pair.response.elastic.tangent
                                + pair.response.normal_damping_coefficient / dt;
                            let mut stable_dt = (2. * mass[secondary][0] / stiffness).sqrt();
                            for (k, &node) in shell.nodes.iter().enumerate() {
                                if mass[node][0] > 0. && pair.master_weights[k] > 0. {
                                    stable_dt = stable_dt.min(
                                        (2. * mass[node][0] / (pair.master_weights[k] * stiffness))
                                            .sqrt(),
                                    );
                                }
                            }
                            // Original /DT/INTER/DEL selects DTFAC1(10)=0.67.
                            if 0.67 * stable_dt <= limit {
                                deactivated[ii][secondary] = true;
                            }
                        }
                    }
                }
            }
        }
        contact_damping_work += step_damping;
        contact_geometric_work += step_geometric;
        contact_interpolation_work += step_interpolation;
        if step > 0 {
            let keys: std::collections::BTreeSet<_> = previous_contact
                .keys()
                .chain(current_contact.keys())
                .copied()
                .collect();
            for key @ (_, secondary, shell) in keys {
                let (potential, force) = contact_time_defects(
                    previous_contact.get(&key),
                    current_contact.get(&key),
                    std::array::from_fn(|d| v[secondary][d]),
                    model.shells[shell]
                        .nodes
                        .map(|n| std::array::from_fn(|d| v[n][d])),
                    dt,
                );
                contact_potential_quadrature_work_defect += potential;
                contact_force_time_work_defect += force;
            }
        }
        previous_contact = current_contact;

        if step % stride == 0 || step == steps {
            let mut sample = Sample {
                time,
                force_epoch_momentum: None,
                force_epoch_kinetic: None,
                displacement: (0..nn)
                    .map(|n| std::array::from_fn(|d| x[n][d] - model.reference[n][d]))
                    .collect(),
                velocity: v.clone(),
                internal,
                hourglass: hourglass_energy,
                hourglass_physical_work,
                kinetic: [0.; 2],
                rotation: [0.; 2],
                centered_kinetic: [0.; 2],
                cross_kinetic: [0.; 2],
                kinetic_staggering_energy: [0.; 2],
                constraint_reaction_work: 0.,
                material_frame_work_defect,
                material_increment_work_defect,
                hourglass_work_defect,
                contact_potential_quadrature_work_defect,
                contact_force_time_work_defect,
                momentum: [[0.; 3]; 2],
                plastic_work,
                contact_elastic,
                contact_damping: contact_damping_work,
                contact_geometric_work,
                contact_interpolation_work,
                wall_loss,
                imposed_work,
                reported_wall_external_work,
                wall_impulse,
                interface_normal_impulse,
                active_pairs,
                pair_force_sum,
                deactivated_count: std::array::from_fn(|ii| {
                    deactivated[ii].iter().filter(|d| **d).count()
                }),
            };
            if step == 0 {
                // The source's initial history precedes imposed-velocity
                // application. Keep the prescribed velocity in the solver;
                // only the initial observation uses the original rest state.
                for &node in &wall_nodes {
                    sample.velocity[node] = [0.; 6];
                }
            }
            // Count each node once, under its (unique) part.
            let mut seen = vec![false; nn];
            for shell in &model.shells {
                for &n in &shell.nodes {
                    if seen[n] {
                        continue;
                    }
                    seen[n] = true;
                    for d in 0..3 {
                        sample.kinetic[shell.part] += 0.5 * mass[n][d] * v[n][d] * v[n][d];
                        sample.momentum[shell.part][d] += mass[n][d] * v[n][d];
                        sample.rotation[shell.part] +=
                            0.5 * mass[n][3 + d] * v[n][3 + d] * v[n][3 + d];
                    }
                }
            }
            if case == Case::Dtmin {
                // HIST2 global momenta/energies observe the force epoch;
                // TH/PART retains incoming halfstep velocities. This matters
                // at the original one-cycle contact-deletion impulses.
                let mut momentum = [0.; 3];
                let mut kinetic = [0.; 2];
                for n in 0..nn {
                    if node_parts[n].is_none() {
                        continue;
                    }
                    for d in 0..6 {
                        if mass[n][d] <= 0. {
                            continue;
                        }
                        let centered = v[n][d]
                            + if fixed.contains(&n) {
                                0.
                            } else {
                                0.5 * dt * force[n][d] / mass[n][d]
                            };
                        kinetic[usize::from(d >= 3)] += 0.5 * mass[n][d] * centered * centered;
                        if d < 3 {
                            momentum[d] += mass[n][d] * centered;
                        }
                    }
                }
                sample.force_epoch_momentum = Some(momentum);
                sample.force_epoch_kinetic = Some(kinetic);
            }
            samples.push(sample);
        }
        // Velocity update (fixed and prescribed nodes excluded).
        let previous_velocity = v.clone();
        let mut constraint_reaction = vec![[0.; 3]; nn];
        let previous_wall_normal_velocity: Vec<f64> = model
            .wall_secondary
            .iter()
            .map(|&n| {
                dot(
                    sub3([v[n][0], v[n][1], v[n][2]], model.wall_velocity),
                    normal,
                )
            })
            .collect();
        for n in 0..nn {
            if fixed.contains(&n) || wall_nodes.contains(&n) {
                continue;
            }
            for d in 0..6 {
                if mass[n][d] > 0. {
                    let dv = kick_dt * force[n][d] / mass[n][d];
                    compensated_add(&mut v[n][d], &mut v_correction[n][d], dv);
                }
            }
        }
        // Moving frictionless plane wall, rgwalp.F ITIED=0 branch
        // (deck Slide=0, fric=0, Diameter=0): predictive candidate
        // test on the end-of-step velocity, DP=DP0+vn_rel*DT2 with
        // TOL=2*DT1*|vn_rel| (constant wall velocity makes the
        // VN-VNOLD term zero), then V := V - DV*n + DP0DT*n with
        // DP0DT=-min(DP0,0)/DT2 and no position reset - penetration
        // is recovered through the velocity over the next step.
        // Setting the normal velocity here also removes the normal
        // acceleration contribution, as A := A - DA*n does there.
        // Diameter=0 leaves the finite-plane test non-binding for
        // the centered ball, so the plane is treated as infinite.
        let wall_origin = std::array::from_fn(|d| {
            model.reference[model.wall_master][d] + model.wall_velocity[d] * time
        });
        let wall_secondary: &[usize] = if wall_enabled {
            &model.wall_secondary
        } else {
            &[]
        };
        for (wall_index, &n) in wall_secondary.iter().enumerate() {
            let dp0 = dot(sub3(x[n], wall_origin), normal);
            let vn_rel = dot(
                sub3([v[n][0], v[n][1], v[n][2]], model.wall_velocity),
                normal,
            );
            let dp = dp0 + vn_rel * drift_dt;
            let tol = 2. * kick_dt * vn_rel.abs();
            let candidate = if case == Case::Dtmin {
                // RGWAL0 dispatches /RWALL/PLANE to RGWALL, whose
                // untied branch rejects every opening node, even one
                // initially behind the plane. No RGWALP tolerance band.
                dp <= 0. && vn_rel <= 0.
            } else {
                dp <= 0. && dp0 > -tol && !(vn_rel > 0. && dp0 > 0.)
            };
            if candidate {
                let before = [v[n][0], v[n][1], v[n][2]];
                // Untied RGWALL projects normal velocity only; positional
                // penetration recovery belongs to the RGWALP branch.
                let dp0dt = if case == Case::Dtmin {
                    0.
                } else {
                    -dp0.min(0.) / drift_dt
                };
                // RGWALP: WFEXT += .5*DT1*TFXTN with FACT=1/DT12.
                // At constant dt this is -.5*m*DV_old*DVT. This is
                // source reporting, not the moving wall's physical work.
                reported_wall_external_work -=
                    0.5 * mass[n][0] * previous_wall_normal_velocity[wall_index] * (vn_rel - dp0dt);
                for d in 0..3 {
                    v[n][d] += (dp0dt - vn_rel) * normal[d];
                }
                v_correction[n][..3].fill(0.);
                for d in 0..3 {
                    constraint_reaction[n][d] = mass[n][d] * (v[n][d] - before[d]) / kick_dt;
                    wall_impulse[d] += mass[n][d] * (v[n][d] - before[d]);
                    wall_loss += 0.5 * mass[n][d] * (before[d] * before[d] - v[n][d] * v[n][d]);
                }
            }
        }
        if step > 0 {
            for n in 0..nn {
                for d in 0..3 {
                    constraint_reaction_work += 0.5
                        * dt
                        * previous_velocity[n][d]
                        * (previous_constraint_reaction[n][d] + constraint_reaction[n][d]);
                }
            }
        }
        previous_constraint_reaction = constraint_reaction;
        if step % stride == 0 || step == steps {
            let sample = samples.last_mut().ok_or("missing energy observation")?;
            sample.constraint_reaction_work = constraint_reaction_work;
            for (n, part) in node_parts.iter().enumerate() {
                if let Some(part) = part {
                    let (centered, cross, staggering) =
                        kinetic_epochs(&mass[n], &previous_velocity[n], &v[n]);
                    sample.centered_kinetic[*part] += centered;
                    sample.cross_kinetic[*part] += cross;
                    sample.kinetic_staggering_energy[*part] += staggering;
                }
            }
        }
        // The last kick is a diagnostic prediction only: no additional
        // drift, material increment or reported-history update follows it.
        if step == steps {
            break;
        }
        for (impulse, force) in interface_normal_impulse
            .iter_mut()
            .zip(interface_normal_force)
        {
            for d in 0..3 {
                impulse[d] += force[d] * kick_dt;
            }
        }
        // Drift.
        for n in 0..nn {
            if fixed.contains(&n) || wall_nodes.contains(&n) {
                continue;
            }
            for d in 0..3 {
                compensated_add(&mut x[n][d], &mut x_correction[n][d], drift_dt * v[n][d]);
            }
        }
        // Work of the assembled force through the imposed wall motion
        // over this completed step (vendor EXTERNAL WORK source).
        for &n in &wall_nodes {
            for d in 0..3 {
                imposed_work += force[n][d] * model.wall_velocity[d] * drift_dt;
            }
        }
        if !x
            .iter()
            .flatten()
            .chain(v.iter().flatten())
            .all(|a| a.is_finite())
        {
            return Err(format!("nonfinite small_boule dynamics at step {step}"));
        }
    }
    Ok(samples)
}

fn kinetic_epochs(mass: &[f64; 6], before: &[f64; 6], after: &[f64; 6]) -> (f64, f64, f64) {
    let mut centered = 0.;
    let mut cross = 0.;
    let mut staggering = 0.;
    for d in 0..6 {
        let velocity = 0.5 * (before[d] + after[d]);
        centered += 0.5 * mass[d] * velocity * velocity;
        cross += 0.5 * mass[d] * before[d] * after[d];
        staggering += 0.125 * mass[d] * (after[d] - before[d]).powi(2);
    }
    (centered, cross, staggering)
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtmin_epoch_grid_rejects_incomplete_or_invalid_time_coverage() {
        for grid in [
            vec![],
            vec![0.],
            vec![0., f64::NAN, Case::Dtmin.end()],
            vec![0., 2e-6, 1e-6, Case::Dtmin.end()],
            vec![0., Case::Dtmin.end()],
        ] {
            assert!(solve_dtmin_epochs(&grid).is_err());
        }
    }

    #[test]
    fn dtmin_uniform_epochs_preserve_the_fixed_step_solution() {
        let dt = 1.25e-7;
        let grid: Vec<_> = (0..=20_000).map(|i| i as f64 * dt).collect();
        let fixed = solve_case(Case::Dtmin, dt, dt).unwrap();
        let observed = solve_dtmin_epochs(&grid).unwrap();
        assert_eq!(fixed.len(), observed.len());
        let model = Model::for_case(Case::Dtmin).unwrap();
        let golden: serde_json::Value = serde_json::from_str(include_str!(
            "../../goldens/miniqa/INTERF/INT_7/igsti/small_boule_igsti/dtmin_02.json"
        ))
        .unwrap();
        for (a, b) in fixed.iter().zip(&observed) {
            assert_eq!(a.time, b.time);
            for name in golden["channels"]
                .as_object()
                .unwrap()
                .keys()
                .filter(|name| name.as_str() != "TIME STEP")
            {
                let x = a.channel(name, &model).unwrap();
                let y = b.channel(name, &model).unwrap();
                assert!((x - y).abs() <= 1e-8, "uniform epoch regression: {name}");
            }
        }
    }

    #[test]
    fn igsti_admission_preserves_original_geometry_and_reads_changed_controls() {
        let original = Model::original().unwrap();
        let igsti = Model::for_case(Case::Igsti).unwrap();
        assert_eq!(igsti.node_ids, original.node_ids);
        assert_eq!(igsti.reference, original.reference);
        assert_eq!(igsti.shells, original.shells);
        assert_eq!(igsti.fixed, original.fixed);
        assert_eq!(igsti.wall_secondary, original.wall_secondary);
        assert_eq!(igsti.wall_point, original.wall_point);
        assert_eq!(igsti.wall_velocity, original.wall_velocity);
        assert_ne!(igsti.case.key(), original.case.key());
        assert_eq!(igsti.interfaces[0].stiffness_formulation, 4);
        assert_eq!(igsti.interfaces[1].stiffness_formulation, 2);
        assert_eq!(igsti.interfaces[0].gap_scale, Some(0.36055513));
        assert_eq!(igsti.interfaces[1].gap_scale, Some(0.14644628));
        for (a, b) in igsti.interfaces.iter().zip(&original.interfaces) {
            assert_eq!(a.secondary, b.secondary);
            assert_eq!(a.master_part, b.master_part);
            assert_eq!(b.stiffness_formulation, 0);
            assert_eq!(b.gap_scale, None);
        }
    }

    #[test]
    fn igsti_combinations_distinguish_mean_extrema_and_harmonic_stiffness() {
        let values: Vec<_> = (0..=5)
            .map(|flag| pair_stiffness(flag, 100., -400.))
            .collect();
        // I7COR3 with default nodal multiplier one, then IGSTI2..5
        // combining positive main stiffness and absolute secondary stiffness.
        assert_eq!(values, vec![100., 100., 250., 400., 100., 80.]);
    }

    #[test]
    fn igsti_full_duration_maps_every_original_history() {
        let model = Model::for_case(Case::Igsti).unwrap();
        let samples = solve_case(Case::Igsti, 1e-5, 0.001).unwrap();
        assert_eq!(samples.last().unwrap().time, END);
        let golden: serde_json::Value = serde_json::from_str(include_str!(
            "../../goldens/miniqa/INTERF/INT_7/igsti/small_boule_igsti.json"
        ))
        .unwrap();
        let names = golden["channels"].as_object().unwrap();
        assert_eq!(names.len(), 77);
        for sample in &samples {
            for name in names.keys().filter(|name| name.as_str() != "TIME STEP") {
                assert!(
                    sample.channel(name, &model).is_some_and(f64::is_finite),
                    "{name}"
                );
            }
        }
        assert!(
            samples
                .last()
                .unwrap()
                .interface_normal_impulse
                .iter()
                .all(|i| i.iter().any(|v| v.abs() > 1e-6))
        );
    }

    #[test]
    fn conservative_contact_time_defect_is_third_order_and_pair_local() {
        let master = [
            [-10., 10., 0.],
            [10., 10., 0.],
            [10., -10., 0.],
            [-10., -10., 0.],
        ];
        let velocity = [0., 0., -0.01];
        let response = |time: f64| {
            let pair = quad_gap_response(
                master,
                [[0.; 3]; 4],
                [5., 1., 0.004 + time * velocity[2]],
                velocity,
                0.02,
                9.45e8,
                0.0045,
                GapContactDamping {
                    normal_ratio: 0.,
                    quadratic_ratio: 0.,
                    tangential_ratio: 0.,
                    friction: 0.,
                },
            )
            .unwrap()
            .unwrap();
            ContactHistory {
                secondary_force: pair.secondary_force,
                master_forces: pair.master_forces,
                energy: pair.response.elastic.energy,
                energy_rate: pair.elastic_energy_rate,
            }
        };
        let before = response(0.);
        let evaluate = |dt: f64| {
            let after = response(dt);
            let (potential, force) =
                contact_time_defects(Some(&before), Some(&after), velocity, [[0.; 3]; 4], dt);
            // For this single planar fan triangle the force is a gradient;
            // trapezoidal force work is its only finite-step energy defect.
            let actual = after.energy - before.energy
                + 0.5
                    * dt
                    * dot(
                        std::array::from_fn(|d| {
                            before.secondary_force[d] + after.secondary_force[d]
                        }),
                        velocity,
                    );
            assert!((potential + force - actual).abs() < 1e-12);
            actual
        };
        let coarse = evaluate(0.001);
        let fine = evaluate(0.0005);
        assert!(coarse.abs() > 1e-9);
        assert!((7.8..8.2).contains(&(coarse / fine)));
        assert_eq!(
            contact_time_defects(Some(&before), Some(&before), velocity, [[0.; 3]; 4], 0.),
            (0., 0.)
        );
    }

    #[test]
    fn material_frame_defect_matches_independent_global_virtual_work() {
        let corners = [[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]];
        let previous = Q4CrashGeom::from_corners_convected_v4(corners, 1.).unwrap();
        let angle: f64 = 0.2;
        let rotate = |p: [f64; 3]| {
            [
                angle.cos() * p[0] + angle.sin() * p[2],
                p[1],
                -angle.sin() * p[0] + angle.cos() * p[2],
            ]
        };
        let current = Q4CrashGeom::from_corners_convected_v4(corners.map(rotate), 1.).unwrap();
        let velocity: [[f64; 6]; 4] =
            std::array::from_fn(|n| std::array::from_fn(|d| ((n * 6 + d + 1) as f64).sin()));
        let old = ShellResultants {
            membrane: [10., 20., 3.],
            bending: [2., 1., 0.5],
            shear: [4., -2.],
        };
        let new = ShellResultants {
            membrane: [12., 18., 2.],
            bending: [3., 0.5, 0.1],
            shear: [5., -1.],
        };
        let dt = 0.01;
        let local_velocity = |g: &Q4CrashGeom| {
            let mut result = [0.; 24];
            for n in 0..4 {
                for block in 0..2 {
                    let v = local(g, std::array::from_fn(|d| velocity[n][3 * block + d]));
                    result[6 * n + 3 * block..6 * n + 3 * block + 3].copy_from_slice(&v);
                }
            }
            result
        };
        let lv = local_velocity(&current);
        let increments = strain_increments(&current, &lv, dt);
        let old_increments = strain_increments(&previous, &local_velocity(&previous), dt);
        let correction = transverse_membrane_correction(&current, &lv, dt);
        let (frame, finite) = material_work_defects(
            current.area,
            &old,
            &new,
            &increments,
            &old_increments,
            &correction,
        );
        let internal = 0.5
            * current.area
            * ((0..3)
                .map(|d| {
                    (old.membrane[d] + new.membrane[d]) * (increments.0[d] + correction[d])
                        + (old.bending[d] + new.bending[d]) * increments.1[d]
                })
                .sum::<f64>()
                + (0..2)
                    .map(|d| (old.shear[d] + new.shear[d]) * increments.2[d])
                    .sum::<f64>());
        let force_power = |g: &Q4CrashGeom, s: &ShellResultants| {
            let mut power = 0.;
            for (n, v) in velocity.iter().enumerate() {
                let mut force = [0.; 6];
                for row in 0..3 {
                    force[0] += g.area * g.membrane_b[8 * row + 2 * n] * s.membrane[row];
                    force[1] += g.area * g.membrane_b[8 * row + 2 * n + 1] * s.membrane[row];
                    for d in 0..3 {
                        force[d + 2] += g.area * g.bending_b[12 * row + 3 * n + d] * s.bending[row];
                    }
                }
                for row in 0..2 {
                    for d in 0..3 {
                        force[d + 2] += g.area * g.shear_b[12 * row + 3 * n + d] * s.shear[row];
                    }
                }
                for block in 0..2 {
                    let f = global(g, std::array::from_fn(|d| force[3 * block + d]));
                    power -= (0..3).map(|d| f[d] * v[3 * block + d]).sum::<f64>();
                }
            }
            power
        };
        assert!(frame.abs() > 1e-4 && finite.abs() > 1e-6);
        let force_work = 0.5 * dt * (force_power(&previous, &old) + force_power(&current, &new));
        assert!((internal + force_work - frame - finite).abs() < 1e-13);
        let unchanged =
            material_work_defects(current.area, &old, &new, &increments, &increments, &[0.; 3]);
        assert_eq!(unchanged, (0., 0.));
    }

    #[test]
    fn adjacent_halfstep_kinetic_energy_matches_discrete_oscillator_work() {
        let mass = [2., 0., 0., 0., 0., 0.];
        let stiffness = 3.;
        let dt = 0.02;
        let mut position = 1.;
        let mut velocity = 0.5 * dt * stiffness / mass[0];
        let initial = 0.5 * stiffness - 0.5 * mass[0] * velocity * velocity;
        for _ in 0..1000 {
            let next = velocity - dt * stiffness * position / mass[0];
            let (centered, cross, staggering) = kinetic_epochs(
                &mass,
                &[velocity, 0., 0., 0., 0., 0.],
                &[next, 0., 0., 0., 0., 0.],
            );
            assert!((cross + 0.5 * stiffness * position * position - initial).abs() < 1e-12);
            assert!((centered - cross - staggering).abs() < 1e-14);
            assert!((centered - cross - 0.125 * mass[0] * (next - velocity).powi(2)).abs() < 1e-14);
            position += dt * next;
            velocity = next;
        }
    }

    #[test]
    fn original_model_is_admitted_with_original_counts() {
        let model = Model::original().unwrap();
        assert_eq!(model.node_ids.len(), 149);
        assert_eq!(model.node_ids[0], 1000);
        assert_eq!(model.node_ids[148], 1148);
        assert_eq!(model.shells.len(), 113);
        assert_eq!(model.shells.iter().filter(|s| s.part == 0).count(), 32);
        assert_eq!(model.shells.iter().filter(|s| s.part == 1).count(), 81);
        assert_eq!(model.fixed.len(), 100);
        assert!(
            model
                .fixed
                .iter()
                .all(|&n| (1040..=1139).contains(&model.node_ids[n]))
        );
        assert_eq!(model.interfaces[0].master_part, 1);
        assert_eq!(model.interfaces[1].master_part, 0);
        assert!(
            model.interfaces.iter().all(|i| i.secondary.len() == 40
                && i.secondary.iter().all(|&n| model.node_ids[n] < 1040))
        );
        assert_eq!(model.wall_secondary.len(), 40);
        assert_eq!(model.node_ids[model.wall_master], 1148);
        let normal = model.wall_normal();
        assert!((normal.iter().map(|v| v * v).sum::<f64>() - 1.0).abs() < 1e-15);
        // Ball nodes lie on the positive side reached by the moving wall.
        let origin = model.reference[model.wall_master];
        for &n in &model.wall_secondary {
            let gap: f64 = (0..3)
                .map(|a| (model.reference[n][a] - origin[a]) * normal[a])
                .sum();
            assert!(gap > 0.03 && gap < 2.04, "{gap}");
        }
        assert!((part_mass(&model, 0) + part_mass(&model, 1) - 0.7315735).abs() < 1e-6);
    }

    #[test]
    fn trajectory_reaches_end_with_mapped_channels() {
        let model = Model::original().unwrap();
        let samples = solve(1e-5, 0.001).unwrap();
        assert_eq!(samples.len(), 131);
        assert_eq!(samples.last().unwrap().time, END);
        let last = samples.last().unwrap();
        for name in [
            "MASS",
            "BOULE IE",
            "COQUE ARRIERE KE",
            "BOULE1V3D00_th_nodes 1141 ~4",
            "Rigid walls 1148 BOULED00_rigid_wall_1 ~1",
            "NO NAME",
            "EXTERNAL WORK",
        ] {
            assert!(
                last.channel(name, &model).is_some_and(|v| v.is_finite()),
                "{name}"
            );
        }
        assert!(last.channel("unexpected", &model).is_none());
        // Both interfaces activate, and no secondary is PREC-removed
        // (the vendor coarse engine log shows zero DE-ACTIVATED
        // warnings for this deck).
        assert!(samples.iter().any(|s| s.active_pairs[0] > 0));
        assert!(samples.iter().any(|s| s.active_pairs[1] > 0));
        assert_eq!(last.deactivated_count, [0, 0]);
        // The moving wall must have delivered momentum to the ball.
        // The retained vendor pair ends at XMOM=1.434, YMOM=-0.136:
        // the ball rebounds in Y, so only the X sign is asserted here.
        assert!(last.momentum[0][0] > 0.);
        assert!(last.momentum[0][1].abs() < 1.);
        assert!(solve(f64::NAN, 0.001).is_err());
        assert!(solve(3e-6, 0.001).is_err());
    }
}
