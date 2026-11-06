//! Original-mesh admission for the `INT_7/small_boule` ball impact.
//!
//! Parses the retained vendor starter deck (nodes, both shell parts,
//! boundary set, both TYPE7 interfaces, moving wall and imposed wall
//! velocity) and rejects any drift from the pinned fixture. Dynamics
//! live in a companion module; this file owns only the model data.

// Rust guideline compliant 2026-02-21

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

const STARTER: &str =
    include_str!("../../goldens/miniqa-refined/INTERF/INT_7/small_boule/original_starter.rad");
const STARTER_SHA: &str = "f80552da087d5e20c266a0f7b621cb9c81a4be58b58531947ab0d4fc3aada6ee";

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
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Interface {
    /// Secondary (slave) node indices.
    pub secondary: Vec<usize>,
    /// Master part (0 = ball, 1 = rear shell).
    pub master_part: usize,
}

/// The admitted original model.
#[derive(Clone, Debug)]
pub struct Model {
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

impl Model {
    /// Parse and validate the pinned original starter deck.
    ///
    /// # Errors
    ///
    /// Returns an error on hash drift, missing cards, malformed rows,
    /// or any count differing from the original fixture.
    pub fn original() -> Result<Self, String> {
        if checksum(STARTER) != STARTER_SHA {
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
        for raw in STARTER.lines() {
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
        let interfaces = [
            Interface {
                secondary: group(3)?,
                master_part: 1,
            },
            Interface {
                secondary: group(5)?,
                master_part: 0,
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

/// One exported state of the full ball/rear-shell system.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Sample {
    /// Sample time.
    pub time: f64,
    /// Nodal displacements from the reference by node index.
    pub displacement: Vec<[f64; 3]>,
    /// Nodal velocities (translation, rotation) by node index.
    pub velocity: Vec<[f64; 6]>,
    /// Internal energy by part.
    pub internal: [f64; 2],
    /// Hourglass energy by part.
    pub hourglass: [f64; 2],
    /// Translational kinetic energy by part.
    pub kinetic: [f64; 2],
    /// Rotational kinetic energy by part.
    pub rotation: [f64; 2],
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
    /// Accumulated wall impulse on the ball nodes.
    pub wall_impulse: [f64; 3],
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
            + self.hourglass.iter().sum::<f64>()
            + self.kinetic.iter().sum::<f64>()
            + self.rotation.iter().sum::<f64>()
            + self.contact_elastic
            + self.contact_damping
            + self.wall_loss
    }

    /// Vendor `NO NAME` total: summed energies minus external work.
    ///
    /// `hist2.F` books the rigid-wall input outside `EXTERNAL WORK`,
    /// so the wall-driven total appears here almost in full. The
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
    }

    /// Original history channel value, or `None` for an unmapped name.
    ///
    /// `node_index` maps original node ids to sample rows.
    #[must_use]
    pub fn channel(&self, name: &str, model: &Model) -> Option<f64> {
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
            "KINETIC ENERGY" => self.kinetic.iter().sum(),
            "ROTATION ENERGY" => self.rotation.iter().sum(),
            "HOURGLASS ENERGY" => self.hourglass.iter().sum(),
            // hist2.F emits ECONT for both contact fields; the
            // IVIS2=0 TYPE7 branch does not book its normal viscous
            // loss into ECONTD.
            "CONTACT ENERGY" | "ELASTIC CONTACT ENERGY" => self.contact_elastic,
            "DAMPING CONTACT ENERGY" => 0.,
            "EXTERNAL WORK" => self.imposed_work,
            "PLASTIC WORK" => self.plastic_work,
            "NO NAME" => self.vendor_total(),
            "X-MOMENTUM" => self.momentum.iter().map(|m| m[0]).sum(),
            "Y-MOMENTUM" => self.momentum.iter().map(|m| m[1]).sum(),
            "Z-MOMENTUM" => self.momentum.iter().map(|m| m[2]).sum(),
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
#[must_use]
pub fn part_mass(model: &Model, part: usize) -> f64 {
    model
        .shells
        .iter()
        .filter(|s| s.part == part)
        .map(|s| {
            let p = s.nodes.map(|n| model.reference[n]);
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
/// (Ishell=1) with NPT=3 Gauss points through the thickness and the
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
    solve_with(dt, output_interval, true, true)
}

fn solve_with(
    dt: f64,
    output_interval: f64,
    contact_enabled: bool,
    wall_enabled: bool,
) -> Result<Vec<Sample>, String> {
    if !dt.is_finite()
        || !(1e-9..=1e-4).contains(&dt)
        || !output_interval.is_finite()
        || output_interval <= 0.
        || output_interval > END
    {
        return Err("invalid step or output interval".into());
    }
    let steps = (END / dt).round() as usize;
    let stride = (output_interval / dt).round() as usize;
    if steps == 0
        || (steps as f64 * dt - END).abs() > 1e-15
        || stride == 0
        || (stride as f64 * dt - output_interval).abs() > 1e-15
    {
        return Err("step does not divide the output interval or duration".into());
    }
    let model = Model::original()?;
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
    // Ismstr=1 (both deck props): CDERI3 freezes the local geometry
    // (PX/PY, area, warp) at the first cycle; only the frame convects.
    let mut reference_geoms = Vec::with_capacity(model.shells.len());
    for shell in &model.shells {
        let corners = shell.nodes.map(|n| model.reference[n]);
        let g = Q4CrashGeom::from_corners_convected_v4(corners, THICKNESS)
            .map_err(|e| e.to_string())?;
        let lumped = g.lumped_masses(RHO);
        for (k, &node) in shell.nodes.iter().enumerate() {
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
    let mut x_correction = vec![[0.; 3]; nn];
    let mut v_correction = vec![[0.; 6]; nn];
    // NPT=3 Gauss layers (vendor layini rule), previous-step
    // resultants for trapezoidal work, transverse shear stress, and
    // accumulated section work densities per shell.
    let mut layers: Vec<LayerStates<Law2State>> = (0..model.shells.len())
        .map(|_| LayerStates::new(Law2State::new(298.), 3, THICKNESS).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    let mut previous_resultants = vec![ShellResultants::default(); model.shells.len()];
    let mut shear_stress = vec![[0.; 2]; model.shells.len()];
    // CHVIS3 elastic hourglass history forces (membrane x/y, warp z).
    let mut hg_history = vec![[0.; 3]; model.shells.len()];
    let mut internal = [0.; 2];
    let mut hourglass_energy = [0.; 2];
    let mut membrane_energy = vec![0.; model.shells.len()];
    let mut bending_energy = vec![0.; model.shells.len()];
    let mut plastic_work = 0.;
    let (mut contact_damping_work, mut contact_geometric_work, mut contact_interpolation_work) =
        (0., 0., 0.);
    let mut wall_loss = 0.;
    let mut imposed_work = 0.;
    let mut wall_impulse = [0.; 3];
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
        interface_gap.push(THICKNESS.min(0.5 * min_edge));
    }
    if interface_gap
        .iter()
        .any(|gap| !gap.is_finite() || *gap <= 0.)
    {
        return Err("invalid starter-computed interface gap".into());
    }
    let mut samples = Vec::new();
    for step in 0..=steps {
        let time = step as f64 * dt;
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
            let current = Q4CrashGeom::from_corners_convected_v4(corners, THICKNESS)
                .map_err(|e| e.to_string())?;
            // Frozen Ismstr=1 operators under the convected frame.
            let mut g = reference_geoms[si].clone();
            g.origin = current.origin;
            g.ex = current.ex;
            g.ey = current.ey;
            g.ez = current.ez;
            let g = g;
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
            for d in 0..3 {
                membrane[d] += correction[d];
            }
            // Layerwise NPT=3 LAW2 update: plane-stress projection at
            // each Gauss point, resultants by quadrature, transverse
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
                for k in 0..4 {
                    local_force[6 * k + d] += gamma[k] * modal_force;
                }
            }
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
        // TYPE7 finite-gap contact: brute-force closest master quad.
        let mut contact_elastic = 0.;
        let mut step_damping = 0.;
        let mut step_geometric = 0.;
        let mut step_interpolation = 0.;
        let mut active_pairs = [0usize; 2];
        let mut pair_force_sum = [0f64; 2];
        for (ii, interface) in model.interfaces.iter().enumerate() {
            if !contact_enabled {
                continue;
            }
            let masters: Vec<usize> = (0..model.shells.len())
                .filter(|&si| model.shells[si].part == interface.master_part)
                .collect();
            for &secondary in &interface.secondary {
                if deactivated[ii][secondary] {
                    continue;
                }
                // Vendor TYPE7 applies every candidate pair inside the
                // gap, not only the deepest (mean possible impacts per
                // node is a search statistic, not a force selection).
                for &si in &masters {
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
                    let center = std::array::from_fn(|d| {
                        shell.nodes.iter().map(|&n| x[n][d]).sum::<f64>() / 4.
                    });
                    let reach = shell
                        .nodes
                        .iter()
                        .map(|&n| dot(sub3(x[n], center), sub3(x[n], center)).sqrt())
                        .fold(0., f64::max)
                        + THICKNESS;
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
                        YOUNG * THICKNESS,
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
                        // PREC removal: zero force from this cycle on.
                        if (gap - pair.overlap) / gap < 1e-10 {
                            deactivated[ii][secondary] = true;
                            break;
                        }
                        active_pairs[ii] += 1;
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
                    }
                }
            }
        }
        contact_damping_work += step_damping;
        contact_geometric_work += step_geometric;
        contact_interpolation_work += step_interpolation;

        if step % stride == 0 || step == steps {
            let mut sample = Sample {
                time,
                displacement: (0..nn)
                    .map(|n| std::array::from_fn(|d| x[n][d] - model.reference[n][d]))
                    .collect(),
                velocity: v.clone(),
                internal,
                hourglass: hourglass_energy,
                kinetic: [0.; 2],
                rotation: [0.; 2],
                momentum: [[0.; 3]; 2],
                plastic_work,
                contact_elastic,
                contact_damping: contact_damping_work,
                contact_geometric_work,
                contact_interpolation_work,
                wall_loss,
                imposed_work,
                wall_impulse,
                active_pairs,
                pair_force_sum,
                deactivated_count: std::array::from_fn(|ii| {
                    deactivated[ii].iter().filter(|d| **d).count()
                }),
            };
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
            samples.push(sample);
        }
        if step == steps {
            break;
        }
        // Velocity update (fixed and prescribed nodes excluded).
        for n in 0..nn {
            if fixed.contains(&n) || wall_nodes.contains(&n) {
                continue;
            }
            for d in 0..6 {
                if mass[n][d] > 0. {
                    let dv = dt * force[n][d] / mass[n][d];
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
        for &n in wall_secondary {
            let dp0 = dot(sub3(x[n], wall_origin), normal);
            let vn_rel = dot(
                sub3([v[n][0], v[n][1], v[n][2]], model.wall_velocity),
                normal,
            );
            let dp = dp0 + vn_rel * dt;
            let tol = 2. * dt * vn_rel.abs();
            if dp <= 0. && dp0 > -tol && !(vn_rel > 0. && dp0 > 0.) {
                let before = [v[n][0], v[n][1], v[n][2]];
                let dp0dt = -dp0.min(0.) / dt;
                for d in 0..3 {
                    v[n][d] += (dp0dt - vn_rel) * normal[d];
                }
                v_correction[n][..3].fill(0.);
                for d in 0..3 {
                    wall_impulse[d] += mass[n][d] * (v[n][d] - before[d]);
                    wall_loss += 0.5 * mass[n][d] * (before[d] * before[d] - v[n][d] * v[n][d]);
                }
            }
        }
        // Drift.
        for n in 0..nn {
            if fixed.contains(&n) || wall_nodes.contains(&n) {
                continue;
            }
            for d in 0..3 {
                compensated_add(&mut x[n][d], &mut x_correction[n][d], dt * v[n][d]);
            }
        }
        // Work of the assembled force through the imposed wall motion
        // over this completed step (vendor EXTERNAL WORK source).
        for &n in &wall_nodes {
            for d in 0..3 {
                imposed_work += force[n][d] * model.wall_velocity[d] * dt;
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

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[cfg(test)]
mod tests {
    use super::*;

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
