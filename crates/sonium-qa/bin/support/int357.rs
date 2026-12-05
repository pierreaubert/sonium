//! Full spatial dynamics for INTERF/int357 (TYPE3 + TYPE5 + TYPE7 + wall).
//!
//! The deck is the FRICT41 fixture triplicated into three dynamically
//! independent stacks of three Q4 shells: stack 1 connects its small and
//! big shells through a TYPE3 sliding interface (big shell nodes fixed),
//! stack 2 through TYPE5, stack 3 through TYPE7; every stack's third
//! shell is stopped by the shared Slide=2 plane rigid wall. Stacks share
//! no nodes, loads or contact state, so each stack is integrated as its
//! own 12-node trajectory and the histories are merged by summation
//! exactly as the vendor global/part ledgers do.
//!
//! The TYPE3/5 kernels are source ports of the vendor engine routines
//! `intvo3.F` (pass structure), `i3cst3.F` (area-ratio surface
//! coordinates), `i3dis3.F` (admission/clipping), `i3for3.F`/`i5for3.F`
//! (normal penalty: TYPE3 harmonic segment/nodal stiffness, TYPE5 half
//! segment stiffness) and `i3fri3.F` (`I3FRI3`/`I5FRI3` anchored Coulomb
//! friction with stiffness `EM01*STIF`, `EM01 = 0.1`). Segment stiffness
//! follows `i3sti3.F`: `STF = SLSFAC * thickness * E` with the starter
//! default `SLSFAC = 0.2`, nodal stiffness a quarter of the incident
//! segment value. The vendor frictional-energy ledger keeps the
//! `ECONVT` reset quirk of `i3fri3.F`: the trapezoidal increment is
//! reset per secondary inside the loop and accumulated once after it,
//! so only the last secondary of each pass contributes.

// Rust guideline compliant 2026-02-21

use sonium_fem::physics::solid::{
    contact::{gap_penalty::GapContactDamping, quad_gap::quad_gap_response},
    plasticity::{
        law_metals::{Law2, Law2Flow, Law2State, MaxRateEffect},
        update::StressUpdateModel,
    },
    shell::crash::{
        DefShell, HourglassParams, LayerStates, Q4CrashGeom, ShellResultants, plane_stress_step,
    },
};

#[path = "shell_law2.rs"]
mod shell_law2;
use shell_law2::ExplicitShellLaw2;

pub const END: f64 = 0.001;
const THICKNESS: f64 = 0.0045;
const E: f64 = 210000003000.;
const NU: f64 = 0.300000012;
const RHO: f64 = 8000.;
/// Coulomb coefficient of all three interfaces and of the rigid wall.
const FRICTION: f64 = 0.2;
/// Starter-default TYPE3/5 stiffness factor (`SLSFAC`, deck STFAC = 0).
const SLSFAC: f64 = 0.2;
/// Tangential stick stiffness fraction (`EM01` in `i3fri3.F`).
const STICK_FRACTION: f64 = 0.1;
/// Segment stiffness `SLSFAC * thickness * E` for every shell segment.
const STF_SEGMENT: f64 = SLSFAC * THICKNESS * E;
/// Nodal stiffness: one quarter of the single incident segment value.
const STFN_NODE: f64 = 0.25 * STF_SEGMENT;
const REFERENCE: [[f64; 3]; 12] = [
    [0., 0., 0.005],
    [0.05, 0., 0.005],
    [0.05, 0.05, 0.005],
    [0., 0.05, 0.005],
    [-10., 10., 0.],
    [10., 10., 0.],
    [10., -10., 0.],
    [-10., -10., 0.],
    [0., 0., 0.3],
    [0.05, 0., 0.3],
    [0.05, 0.05, 0.3],
    [0., 0.05, 0.3],
];

/// Deck /RWALL/PLANE/1 location (ZM): positive-side nodes start above it.
const WALL_Z: f64 = 0.2995;

/// Which interface connects the small and big shells of one stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackKind {
    /// TYPE3, big shell translations fixed by /BCS/1 (stack 1).
    Type3,
    /// TYPE5, big shell free (stack 2).
    Type5,
    /// TYPE7, big shell free (stack 3).
    Type7,
}

impl StackKind {
    /// Shell connectivities (small, big, top) in deck element order.
    /// Stacks 1-2 carry reversed (clockwise) shell connectivity; the
    /// starter segment lists confirm segments reuse this order verbatim.
    fn shells(self) -> [[usize; 4]; 3] {
        match self {
            StackKind::Type3 | StackKind::Type5 => [[0, 3, 2, 1], [4, 7, 6, 5], [8, 11, 10, 9]],
            StackKind::Type7 => [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]],
        }
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct StackSample {
    pub time: f64,
    pub displacement: [[f64; 3]; 12],
    pub velocity: [[f64; 6]; 12],
    pub internal: [f64; 3],
    pub hourglass: [f64; 3],
    pub plastic_work: f64,
    pub kinetic: [f64; 3],
    pub rotation: [f64; 3],
    pub momentum: [[f64; 3]; 3],
    pub max_plastic_strain: [f64; 3],
    pub shell_history: [[f64; 11]; 3],
    pub external_work: f64,
    pub contact_elastic: f64,
    pub contact_friction: f64,
    pub wall_loss: f64,
    /// Signed wall work in the vendor WFEXT ledger convention (rgwalp.F):
    /// the tied tangential stop is uncredited, unlike `wall_loss`.
    pub wall_work: f64,
    pub wall_impulse: [f64; 3],
    pub interface_normal_impulse: [f64; 3],
    pub interface_tangential_impulse: [f64; 3],
    /// Midpoint work of every contact force (audit ledger input).
    pub contact_work: f64,
    /// `KE+ROT+IE+HG + wall_loss - external_work - contact_work`.
    pub accounted_work_residual: f64,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Sample {
    pub time: f64,
    /// Per-stack nodal displacements (stacks in deck order 1..3).
    pub displacement: [[[f64; 3]; 12]; 3],
    /// Per-stack nodal velocities (stacks in deck order 1..3).
    pub velocity: [[[f64; 6]; 12]; 3],
    pub internal: [f64; 9],
    pub hourglass: [f64; 9],
    pub plastic_work: f64,
    pub kinetic: [f64; 9],
    pub rotation: [f64; 9],
    pub momentum: [[f64; 3]; 9],
    pub max_plastic_strain: [f64; 9],
    pub shell_history: [[f64; 11]; 9],
    pub external_work: f64,
    pub contact_elastic: f64,
    pub contact_friction: f64,
    pub wall_loss: f64,
    pub wall_work: f64,
    pub wall_impulse: [f64; 3],
    pub interface_normal_impulse: [[f64; 3]; 3],
    pub interface_tangential_impulse: [[f64; 3]; 3],
    pub contact_work: f64,
    pub accounted_work_residual: f64,
}

fn dot(x: [f64; 3], y: [f64; 3]) -> f64 {
    (0..3).map(|d| x[d] * y[d]).sum()
}
fn cross(x: [f64; 3], y: [f64; 3]) -> [f64; 3] {
    [
        x[1] * y[2] - x[2] * y[1],
        x[2] * y[0] - x[0] * y[2],
        x[0] * y[1] - x[1] * y[0],
    ]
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

// RGWALP admission for this stationary, positive-Z plane.
fn wall_contact_active(distance: f64, velocity: f64, dt: f64) -> bool {
    let predicted_distance = distance + velocity * dt;
    let tolerance = 2. * dt * velocity.abs();
    predicted_distance <= 0. && distance > -tolerance && !(velocity > 0. && distance > 0.)
}

// CDEFO3's selected IHBE<=1 branch followed by CSTRA3's dt/area scaling,
// as retained in the friction driver.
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

/// `I3CST3`: unit normal, half cross-sum area and area-ratio surface
/// coordinates of one secondary point against one quad segment.
/// Validated against the starter `I3PEN3` S/T table of this deck.
fn i3cst3(corners: [[f64; 3]; 4], xi: [f64; 3]) -> ([f64; 3], f64, f64, f64) {
    let center: [f64; 3] =
        std::array::from_fn(|d| 0.25 * (0..4).map(|k| corners[k][d]).sum::<f64>());
    let xx: [[f64; 3]; 4] =
        std::array::from_fn(|k| std::array::from_fn(|d| corners[k][d] - center[d]));
    let xv: [[f64; 3]; 4] = std::array::from_fn(|k| std::array::from_fn(|d| corners[k][d] - xi[d]));
    let xn: [[f64; 3]; 4] = std::array::from_fn(|k| cross(xx[k], xx[(k + 1) % 4]));
    let nsum: [f64; 3] = std::array::from_fn(|d| (0..4).map(|k| xn[k][d]).sum());
    let an = dot(nsum, nsum).sqrt().max(1e-20);
    let n: [f64; 3] = std::array::from_fn(|d| nsum[d] / an);
    let area = 0.5 * an;
    let a: [f64; 4] = std::array::from_fn(|k| dot(n, xn[k]));
    let b: [f64; 4] = std::array::from_fn(|k| dot(n, cross(xv[k], xv[(k + 1) % 4])));
    let (zz2, xx3) = (a[1] * b[3], b[1] * a[3]);
    let ssc = if zz2 + xx3 != 0. {
        (zz2 - xx3) / (zz2 + xx3)
    } else {
        0.
    };
    let ttc = if a[2] != 0. {
        let (zz2, xx3) = (b[0] * a[2], b[2] * a[0]);
        if zz2 + xx3 != 0. {
            (zz2 - xx3) / (zz2 + xx3)
        } else {
            0.
        }
    } else {
        (b[0] - a[0]) / a[0]
    };
    (n, area, ssc, ttc)
}

/// Bilinear weights of `I3DIS3` at clipped surface coordinates.
fn segment_weights(ssc: f64, ttc: f64) -> [f64; 4] {
    [
        0.25 * (1. - ttc) * (1. - ssc),
        0.25 * (1. - ttc) * (1. + ssc),
        0.25 * (1. + ttc) * (1. + ssc),
        0.25 * (1. + ttc) * (1. - ssc),
    ]
}

/// Per-secondary anchored-friction state (`CST`/`FRIC0`/`IRTLO`).
#[derive(Clone, Copy, Default)]
struct FrictionState {
    cst: [f64; 2],
    anchor_displacement: [f64; 3],
    fric0: [f64; 3],
    anchored: bool,
}

/// One secondary's normal-contact evaluation within a TYPE3/5 pass.
#[derive(Clone, Copy)]
struct SecondaryHit {
    xface: f64,
    fni: f64,
    stif: f64,
    normal: [f64; 3],
    weights: [f64; 4],
    projection: [f64; 3],
    ssc: f64,
    ttc: f64,
    force: [f64; 3],
}

/// Result of one TYPE3/5 pass: FSAV impulse rates (to be scaled by the
/// step in the update phase) and the last secondary's `ECONVT`.
struct PassImpulse {
    normal_rate: [f64; 3],
    tangential_rate: [f64; 3],
    econvt_last: f64,
}

/// One `intvo3.F` pass (`I3CST3`/`I3GAP3`/`I3DIS3` search degenerates to
/// the single segment of this fixture, `XFACE = 1` from `I3LOC3`).
#[allow(clippy::too_many_arguments)]
fn contact35_pass(
    x: &[[f64; 3]; 12],
    secondaries: [usize; 4],
    segment: [usize; 4],
    imast: f64,
    type5: bool,
    fixed_main_motion: Option<&[[f64; 3]; 12]>,
    state: &mut [FrictionState; 4],
    force: &mut [[f64; 6]; 12],
    contact_force: &mut [[f64; 3]; 12],
) -> PassImpulse {
    let corners: [[f64; 3]; 4] = std::array::from_fn(|k| x[segment[k]]);
    let mut hits: [SecondaryHit; 4] = std::array::from_fn(|_| SecondaryHit {
        xface: 0.,
        fni: 0.,
        stif: 0.,
        normal: [0.; 3],
        weights: [0.; 4],
        projection: [0.; 3],
        ssc: 0.,
        ttc: 0.,
        force: [0.; 3],
    });
    let mut any = false;
    for (i, &sec) in secondaries.iter().enumerate() {
        let (normal, _area, ssc0, ttc0) = i3cst3(corners, x[sec]);
        // I3GAP3 with GAP = 0: THK = 0, ALP = 0.05 (clamp bounds).
        let (mut ssc, mut ttc) = (ssc0, ttc0);
        let mut xface = 1.0_f64;
        if ssc.abs() > 1.05 || ttc.abs() > 1.05 {
            xface = 0.;
        } else {
            if ssc.abs() > 1. {
                ssc /= ssc.abs();
            }
            if ttc.abs() > 1. {
                ttc /= ttc.abs();
            }
        }
        let weights = segment_weights(ssc, ttc);
        let projection: [f64; 3] =
            std::array::from_fn(|d| (0..4).map(|k| weights[k] * corners[k][d]).sum());
        let ans_raw = dot(normal, std::array::from_fn(|d| x[sec][d] - projection[d]));
        // I3FOR3/I5FOR3 admission: ANS = min(0, ANS*XFACE - THK).
        let mut ans = (ans_raw * xface).min(0.);
        if ans == 0. {
            xface = 0.;
        }
        ans *= xface;
        let stif = if type5 {
            0.5 * STF_SEGMENT
        } else {
            STF_SEGMENT * STFN_NODE / (STF_SEGMENT + STFN_NODE).max(1e-20)
        };
        let fni = ans * stif;
        let force_v: [f64; 3] = std::array::from_fn(|d| normal[d] * fni);
        if xface != 0. {
            any = true;
        }
        hits[i] = SecondaryHit {
            xface,
            fni,
            stif,
            normal,
            weights,
            projection,
            ssc,
            ttc,
            force: force_v,
        };
    }
    let mut out = PassImpulse {
        normal_rate: [0.; 3],
        tangential_rate: [0.; 3],
        econvt_last: 0.,
    };
    for (i, &sec) in secondaries.iter().enumerate() {
        let hit = &hits[i];
        for d in 0..3 {
            force[sec][d] -= hit.force[d];
            contact_force[sec][d] -= hit.force[d];
            out.normal_rate[d] += hit.force[d] * imast;
            for k in 0..4 {
                force[segment[k]][d] += hit.force[d] * hit.weights[k];
                contact_force[segment[k]][d] += hit.force[d] * hit.weights[k];
            }
        }
    }
    if !any {
        return out;
    }
    // I3FRI3/I5FRI3 (Coulomb model, MFROT = 0, no filtering).
    for (i, &sec) in secondaries.iter().enumerate() {
        let hit = &hits[i];
        let st = &mut state[i];
        let mut friction_force = [0.; 3];
        let mut econvt = 0.;
        if hit.xface == 0. {
            st.anchored = false;
            st.fric0 = [0.; 3];
        } else if !st.anchored {
            st.anchored = true;
            st.cst = [hit.ssc, hit.ttc];
            if let Some(motion) = fixed_main_motion {
                st.anchor_displacement = motion[sec];
            }
        } else {
            let anchor_weights = segment_weights(st.cst[0], st.cst[1]);
            let anchor: [f64; 3] =
                std::array::from_fn(|d| (0..4).map(|k| anchor_weights[k] * corners[k][d]).sum());
            let slip: [f64; 3] = if let Some(motion) = fixed_main_motion.filter(|_| {
                hit.ssc.abs() < 1.
                    && hit.ttc.abs() < 1.
                    && st.cst[0].abs() < 1.
                    && st.cst[1].abs() < 1.
            }) {
                // On an interior fixed plane, anchor slip is exactly the
                // tangential component of the secondary's accumulated motion.
                // Subtracting projected global coordinates instead loses small
                // increments and creates artificial membrane strain under a
                // uniform translation. Keep the surface-coordinate form for
                // moving masters and for projections clipped at face edges.
                let change = std::array::from_fn(|d| motion[sec][d] - st.anchor_displacement[d]);
                let normal_change = dot(change, hit.normal);
                std::array::from_fn(|d| change[d] - normal_change * hit.normal[d])
            } else {
                std::array::from_fn(|d| hit.projection[d] - anchor[d])
            };
            econvt += 0.5 * dot(st.fric0, slip);
            let stf = STICK_FRACTION * hit.stif;
            let trial: [f64; 3] = std::array::from_fn(|d| st.fric0[d] + slip[d] * stf);
            let fti = dot(trial, trial).sqrt();
            let fnn = dot(trial, hit.normal);
            let tangent: [f64; 3] = std::array::from_fn(|d| trial[d] - hit.normal[d] * fnn);
            let tn = dot(tangent, tangent).sqrt();
            let direction: [f64; 3] = if tn != 0. {
                std::array::from_fn(|d| tangent[d] / tn)
            } else {
                let t2 = (hit.normal[0].powi(2) + hit.normal[1].powi(2)).sqrt();
                if t2 != 0. {
                    [hit.normal[1] / t2, -hit.normal[0] / t2, 0.]
                } else {
                    [1., 0., 0.]
                }
            };
            let fmax = -(FRICTION * hit.fni).min(0.);
            if fti > fmax {
                friction_force = std::array::from_fn(|d| direction[d] * fmax);
                st.fric0 = friction_force;
                st.cst = [hit.ssc, hit.ttc];
                if let Some(motion) = fixed_main_motion {
                    st.anchor_displacement = motion[sec];
                }
            } else {
                friction_force = std::array::from_fn(|d| direction[d] * fti);
            }
            econvt += 0.5 * dot(friction_force, slip);
        }
        if i == secondaries.len() - 1 {
            out.econvt_last = econvt;
        }
        for d in 0..3 {
            force[sec][d] -= friction_force[d];
            contact_force[sec][d] -= friction_force[d];
            out.tangential_rate[d] += friction_force[d] * imast;
            for k in 0..4 {
                force[segment[k]][d] += friction_force[d] * hit.weights[k];
                contact_force[segment[k]][d] += friction_force[d] * hit.weights[k];
            }
        }
    }
    out
}

/// Integrate one 12-node stack through the full duration.
///
/// # Errors
/// Rejects invalid steps, failed constitutive updates and nonfinite dynamics.
pub fn solve_stack(
    kind: StackKind,
    dt: f64,
    output_interval: f64,
) -> Result<Vec<StackSample>, String> {
    if !dt.is_finite() || dt <= 0. || !output_interval.is_finite() || output_interval < dt {
        return Err("invalid int357 integration intervals".into());
    }
    let steps = (END / dt).round() as usize;
    let stride = (output_interval / dt).round() as usize;
    if steps == 0
        || (steps as f64 * dt - END).abs() > 1e-13
        || (stride as f64 * dt - output_interval).abs() > 1e-13
    {
        return Err("int357 steps must divide duration and output interval".into());
    }
    let shells = kind.shells();
    let fixed_big = kind == StackKind::Type3;
    // Vendor-resolved LAW2 with the IPLA=0 radial projection at
    // NPT=3 Gauss points (linear hardening, rate/thermal terms off).
    let material = ExplicitShellLaw2 {
        law: Law2::new(
            E,
            NU,
            Law2Flow::JohnsonCook {
                a: 0.00295000011,
                b: 0.0054299999,
                n: 1.,
                c: 0.,
            },
            0.,
            0.,
            0.,
            298.,
            0.,
            0.00344999996,
            MaxRateEffect::Scaled,
            1e30,
            0.,
            1e30,
        ),
        projection: true,
        shell_rate: None,
    };
    let def = DefShell::explicit_defaults();
    let damping = GapContactDamping {
        normal_ratio: 0.05,
        quadratic_ratio: 0.4,
        tangential_ratio: 1.,
        friction: FRICTION,
    };
    let mut layers: Vec<LayerStates<Law2State>> = (0..3)
        .map(|_| LayerStates::new(Law2State::new(298.), 3, THICKNESS).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    let mut previous_resultants = [ShellResultants::default(); 3];
    let mut shear_stress = [[0.; 2]; 3];
    let mut shell_plastic = [0.0_f64; 3];
    let mut mass = [[0.; 6]; 12];
    for conn in shells.iter() {
        let g = Q4CrashGeom::from_corners_convected_v4(
            std::array::from_fn(|n| REFERENCE[conn[n]]),
            THICKNESS,
        )
        .map_err(|e| e.to_string())?;
        let m = g.lumped_masses(RHO);
        for n in 0..4 {
            for d in 0..6 {
                mass[conn[n]][d] = m[6 * n + d] + if d >= 3 { m[6 * n] * g.area / 9. } else { 0. };
            }
        }
    }
    let mut x = REFERENCE;
    let mut v = [[0.; 6]; 12];
    let mut x_correction = [[0.; 3]; 12];
    let mut displacement = [[0.; 3]; 12];
    let mut displacement_correction = [[0.; 3]; 12];
    let mut v_correction = [[0.; 6]; 12];
    let mut internal = [0.; 3];
    let mut membrane_energy = [0.; 3];
    let mut bending_energy = [0.; 3];
    let mut hourglass = [0.; 3];
    let mut plastic_work = 0.;
    let mut external_work = 0.;
    let mut contact_friction = 0.;
    let mut contact_work = 0.;
    let mut wall_loss = 0.;
    let mut wall_work = 0.;
    let mut wall_impulse = [0.; 3];
    let mut interface_normal_impulse = [0.; 3];
    let mut interface_tangential_impulse = [0.; 3];
    // TYPE3 keeps independent anchored-friction state per pass
    // (CSTS for small-on-big, CSTM for the reciprocal pass).
    let mut friction_state_a = [FrictionState::default(); 4];
    let mut friction_state_b = [FrictionState::default(); 4];
    let mut wall_contact_seen = false;
    let mut retain_after_wall = false;
    let mut samples = Vec::new();
    for step in 0..=steps {
        let time = step as f64 * dt;
        let mut force = [[0.; 6]; 12];
        let mut contact_force = [[0.; 3]; 12];
        for part in 0..3 {
            let conn = shells[part];
            let g = Q4CrashGeom::from_corners_convected_v4(
                std::array::from_fn(|n| x[conn[n]]),
                THICKNESS,
            )
            .map_err(|e| e.to_string())?;
            let mut lv = [0.; 24];
            let mut lu = [0.; 24];
            for n in 0..4 {
                for block in 0..2 {
                    let a = local(
                        &g,
                        std::array::from_fn(|d| {
                            v[conn[n]][3 * block + d] - if block == 0 { v[conn[0]][d] } else { 0. }
                        }),
                    );
                    lv[6 * n + 3 * block..6 * n + 3 * block + 3].copy_from_slice(&a);
                }
                lu[6 * n..6 * n + 3].copy_from_slice(&local(
                    &g,
                    std::array::from_fn(|d| x[conn[n]][d] - REFERENCE[conn[n]][d]),
                ));
            }
            let mut hg = HourglassParams::for_shell(
                def.formulation,
                RHO,
                (E / RHO).sqrt(),
                E / (2. * (1. + NU)),
                g.area,
                THICKNESS,
                g.char_length,
                false,
            )
            .map_err(|e| e.to_string())?;
            hg.membrane_viscous *= 1e-15 / 0.05;
            hg.bending_viscous *= 1e-15 / 0.05;
            hg.transverse_viscous *= 1e-15 / 0.05;
            hg.membrane_stiffness *= 1e-15 / 0.05;
            hg.bending_stiffness *= 1e-15 / 0.05;
            hg.transverse_stiffness *= 1e-15 / 0.05;
            let mut membrane = [0.; 3];
            let mut curvature = [0.; 3];
            let mut shear_increment = [0.; 2];
            for n in 0..4 {
                for row in 0..3 {
                    membrane[row] += dt
                        * (g.membrane_b[8 * row + 2 * n] * lv[6 * n]
                            + g.membrane_b[8 * row + 2 * n + 1] * lv[6 * n + 1]);
                    for d in 0..3 {
                        curvature[row] +=
                            dt * g.bending_b[12 * row + 3 * n + d] * lv[6 * n + 2 + d];
                    }
                }
                for row in 0..2 {
                    for d in 0..3 {
                        shear_increment[row] +=
                            dt * g.shear_b[12 * row + 3 * n + d] * lv[6 * n + 2 + d];
                    }
                }
            }
            let correction = transverse_membrane_correction(&g, &lv, dt);
            for d in 0..3 {
                membrane[d] += correction[d];
            }
            let previous = previous_resultants[part];
            let mut resultants = ShellResultants::default();
            let mut plastic_density = 0.;
            {
                let layer_set = &mut layers[part];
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
                    shell_plastic[part] =
                        shell_plastic[part].max(layer_set.states[slot].equiv_plastic_strain);
                }
            }
            let shear_modulus = (5. / 6.) * E / (2. * (1. + NU));
            for d in 0..2 {
                shear_stress[part][d] += shear_modulus * shear_increment[d];
            }
            resultants.shear = shear_stress[part].map(|s| s * THICKNESS);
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
            previous_resultants[part] = resultants;
            let mut local_force = [0.; 24];
            for n in 0..4 {
                for row in 0..3 {
                    local_force[6 * n] +=
                        g.area * g.membrane_b[8 * row + 2 * n] * resultants.membrane[row];
                    local_force[6 * n + 1] +=
                        g.area * g.membrane_b[8 * row + 2 * n + 1] * resultants.membrane[row];
                    for d in 0..3 {
                        local_force[6 * n + 2 + d] +=
                            g.area * g.bending_b[12 * row + 3 * n + d] * resultants.bending[row];
                    }
                }
                for row in 0..2 {
                    for d in 0..3 {
                        local_force[6 * n + 2 + d] +=
                            g.area * g.shear_b[12 * row + 3 * n + d] * resultants.shear[row];
                    }
                }
            }
            let gamma = g.hg_vector(def.formulation);
            for d in 0..5 {
                let viscous = if d < 2 {
                    hg.membrane_viscous
                } else if d == 2 {
                    hg.transverse_viscous
                } else {
                    hg.bending_viscous
                };
                let stiffness = if d < 2 {
                    hg.membrane_stiffness
                } else if d == 2 {
                    hg.transverse_stiffness
                } else {
                    hg.bending_stiffness
                };
                let modal_v: f64 = (0..4).map(|n| gamma[n] * lv[6 * n + d]).sum();
                let modal_u: f64 = (0..4).map(|n| gamma[n] * lu[6 * n + d]).sum();
                let modal_force = viscous * modal_v + stiffness * modal_u;
                hourglass[part] += modal_force * modal_v * dt;
                for n in 0..4 {
                    local_force[6 * n + d] += gamma[n] * modal_force;
                }
            }
            let volume = g.area * THICKNESS;
            membrane_energy[part] += volume * d_membrane_density;
            bending_energy[part] += volume * d_bending_density;
            internal[part] = membrane_energy[part] + bending_energy[part];
            plastic_work += volume * plastic_density;
            for n in 0..4 {
                for block in 0..2 {
                    let f = global(
                        &g,
                        std::array::from_fn(|d| local_force[6 * n + 3 * block + d]),
                    );
                    for d in 0..3 {
                        force[conn[n]][3 * block + d] -= f[d];
                    }
                }
            }
        }
        // Contact forces belong to the upcoming velocity update; impulses
        // and energy increments are accumulated after the snapshot, as in
        // the friction driver.
        let mut contact_elastic = 0.;
        let mut normal_impulse_rate = [0.; 3];
        let mut tangential_impulse_rate = [0.; 3];
        let mut friction_energy_increment = 0.;
        match kind {
            StackKind::Type7 => {
                for n in 0..4 {
                    if let Some(pair) = quad_gap_response(
                        std::array::from_fn(|i| x[4 + i]),
                        std::array::from_fn(|i| std::array::from_fn(|d| v[4 + i][d])),
                        x[n],
                        std::array::from_fn(|d| v[n][d]),
                        mass[n][0],
                        E * THICKNESS,
                        THICKNESS,
                        damping,
                    )? {
                        contact_elastic += pair.response.elastic.energy;
                        // The untied quadratic TYPE7 branch omits normal
                        // damping from the vendor ECONT ledger; only the
                        // friction dissipation enters contact_friction.
                        friction_energy_increment += pair.response.friction_dissipation * dt;
                        for d in 0..3 {
                            force[n][d] += pair.secondary_force[d];
                            contact_force[n][d] += pair.secondary_force[d];
                            normal_impulse_rate[d] -= pair.secondary_normal_force[d];
                            tangential_impulse_rate[d] -=
                                pair.secondary_force[d] - pair.secondary_normal_force[d];
                            for i in 0..4 {
                                force[4 + i][d] += pair.master_forces[i][d];
                                contact_force[4 + i][d] += pair.master_forces[i][d];
                            }
                        }
                    }
                }
            }
            StackKind::Type5 => {
                let out = contact35_pass(
                    &x,
                    [0, 1, 2, 3],
                    shells[1],
                    1.,
                    true,
                    None,
                    &mut friction_state_a,
                    &mut force,
                    &mut contact_force,
                );
                for d in 0..3 {
                    normal_impulse_rate[d] += out.normal_rate[d];
                    tangential_impulse_rate[d] += out.tangential_rate[d];
                }
                friction_energy_increment += out.econvt_last;
            }
            StackKind::Type3 => {
                let out_a = contact35_pass(
                    &x,
                    [0, 1, 2, 3],
                    shells[1],
                    1.,
                    false,
                    Some(&displacement),
                    &mut friction_state_a,
                    &mut force,
                    &mut contact_force,
                );
                let out_b = contact35_pass(
                    &x,
                    [4, 5, 6, 7],
                    shells[0],
                    -1.,
                    false,
                    None,
                    &mut friction_state_b,
                    &mut force,
                    &mut contact_force,
                );
                for d in 0..3 {
                    normal_impulse_rate[d] += out_a.normal_rate[d] + out_b.normal_rate[d];
                    tangential_impulse_rate[d] +=
                        out_a.tangential_rate[d] + out_b.tangential_rate[d];
                }
                friction_energy_increment += out_a.econvt_last + out_b.econvt_last;
            }
        }
        // Source leapfrog: the initial velocity is at t=0, so the first
        // kick advances only to dt/2. Subsequent kicks advance half-step
        // velocities by dt; applied loads are evaluated at the force epoch.
        let kick_dt = if step == 0 { 0.5 * dt } else { dt };
        let load = [time * 1e6, 0., -1000.];
        let retain_before_wall = !wall_contact_seen
            && (8..12).any(|n| {
                let mut predicted_velocity = v[n][2];
                let mut correction = v_correction[n][2];
                compensated_add(
                    &mut predicted_velocity,
                    &mut correction,
                    kick_dt * (force[n][2] + load[2]) / mass[n][2],
                );
                wall_contact_active(x[n][2] - WALL_Z, predicted_velocity, dt)
            });
        // Preserve the integration knots on both sides of the first wall
        // impulse. Uniform output alone can smear a velocity jump over a
        // whole print interval and masquerade as a trajectory error.
        if step % stride == 0 || step == steps || retain_before_wall || retain_after_wall {
            let mut kinetic = [0.; 3];
            let mut rotation = [0.; 3];
            let mut momentum = [[0.; 3]; 3];
            for n in 0..12 {
                for d in 0..6 {
                    if d < 3 {
                        kinetic[n / 4] += 0.5 * mass[n][d] * v[n][d] * v[n][d];
                        momentum[n / 4][d] += mass[n][d] * v[n][d];
                    } else {
                        rotation[n / 4] += 0.5 * mass[n][d] * v[n][d] * v[n][d];
                    }
                }
            }
            let stored: f64 = kinetic
                .iter()
                .chain(rotation.iter())
                .chain(internal.iter())
                .chain(hourglass.iter())
                .sum();
            samples.push(StackSample {
                time,
                displacement: std::array::from_fn(|n| {
                    std::array::from_fn(|d| x[n][d] - REFERENCE[n][d])
                }),
                velocity: v,
                internal,
                hourglass,
                plastic_work,
                kinetic,
                rotation,
                momentum,
                max_plastic_strain: shell_plastic,
                shell_history: std::array::from_fn(|p| {
                    let r = previous_resultants[p];
                    [
                        r.membrane[0] / THICKNESS,
                        r.membrane[1] / THICKNESS,
                        r.membrane[2] / THICKNESS,
                        r.bending[0] / (THICKNESS * THICKNESS),
                        r.bending[1] / (THICKNESS * THICKNESS),
                        r.bending[2] / (THICKNESS * THICKNESS),
                        membrane_energy[p],
                        bending_energy[p],
                        1.,
                        shell_plastic[p],
                        shell_plastic[p],
                    ]
                }),
                external_work,
                contact_elastic,
                contact_friction,
                wall_loss,
                wall_work,
                wall_impulse,
                interface_normal_impulse,
                interface_tangential_impulse,
                contact_work,
                accounted_work_residual: stored + wall_loss - external_work - contact_work,
            });
        }
        if step == steps {
            break;
        }
        contact_friction += friction_energy_increment;
        for d in 0..3 {
            interface_normal_impulse[d] += normal_impulse_rate[d] * dt;
            interface_tangential_impulse[d] += tangential_impulse_rate[d] * dt;
        }
        for n in 0..12 {
            let old = v[n];
            let mut kicked = [0.; 3];
            for d in 0..6 {
                if fixed_big && (4..8).contains(&n) && d < 3 {
                    v[n][d] = 0.;
                    continue;
                }
                let applied = if d < 3 && !(4..8).contains(&n) {
                    load[d]
                } else {
                    0.
                };
                compensated_add(
                    &mut v[n][d],
                    &mut v_correction[n][d],
                    kick_dt * (force[n][d] + applied) / mass[n][d],
                );
                external_work += applied * 0.5 * (old[d] + v[n][d]) * kick_dt;
                if d < 3 {
                    kicked[d] = v[n][d];
                }
            }
            for d in 0..3 {
                contact_work += contact_force[n][d] * 0.5 * (old[d] + kicked[d]) * kick_dt;
            }
            // Slide=2 plane wall (rgwalp.F), retained from the friction
            // driver including its WFEXT ledger convention in wall_work.
            if n >= 8 {
                let dp0 = x[n][2] - WALL_Z;
                let vn = v[n][2];
                if wall_contact_active(dp0, vn, dt) {
                    let before = v[n];
                    let recovery = if dp0 < 0. { -dp0 / dt } else { 0. };
                    let jn = (vn - recovery) * mass[n][2];
                    let jt = [mass[n][0] * v[n][0], mass[n][1] * v[n][1]];
                    wall_work += -0.5 * old[2] * jn;
                    let stick2 = jt[0] * jt[0] + jt[1] * jt[1];
                    let cone2 = FRICTION * FRICTION * jn * jn;
                    if stick2 <= cone2 {
                        v[n][0] = 0.;
                        v[n][1] = 0.;
                    } else {
                        let fcoe = FRICTION * (jn * jn / stick2.max(1e-20)).sqrt();
                        let applied = [fcoe * jt[0], fcoe * jt[1]];
                        wall_work += -(old[0] * applied[0] + old[1] * applied[1]);
                        v[n][0] -= applied[0] / mass[n][0];
                        v[n][1] -= applied[1] / mass[n][1];
                    }
                    v[n][2] = recovery;
                    v_correction[n][..3].fill(0.);
                    for d in 0..3 {
                        wall_impulse[d] += mass[n][d] * (v[n][d] - before[d]);
                        wall_loss += 0.5 * mass[n][d] * (before[d] * before[d] - v[n][d] * v[n][d]);
                    }
                }
            }
            for d in 0..3 {
                compensated_add(&mut x[n][d], &mut x_correction[n][d], dt * v[n][d]);
                compensated_add(
                    &mut displacement[n][d],
                    &mut displacement_correction[n][d],
                    dt * v[n][d],
                );
            }
        }
        wall_contact_seen |= retain_before_wall;
        retain_after_wall = retain_before_wall;
        if !x
            .iter()
            .flatten()
            .chain(v.iter().flatten())
            .all(|a| a.is_finite())
        {
            return Err(format!("nonfinite int357 dynamics at step {step}"));
        }
    }
    Ok(samples)
}

/// Integrate all three stacks (in parallel) and merge their samples.
///
/// # Errors
/// Propagates the first stack integration failure.
pub fn solve(dt: f64, output_interval: f64) -> Result<Vec<Sample>, String> {
    let (ab, c) = rayon::join(
        || {
            rayon::join(
                || solve_stack(StackKind::Type3, dt, output_interval),
                || solve_stack(StackKind::Type5, dt, output_interval),
            )
        },
        || solve_stack(StackKind::Type7, dt, output_interval),
    );
    let stacks = [ab.0?, ab.1?, c?];
    merge(&stacks)
}

fn merge(stacks: &[Vec<StackSample>; 3]) -> Result<Vec<Sample>, String> {
    let count = stacks[0].len();
    if stacks.iter().any(|s| s.len() != count) {
        return Err("stack sample counts diverged".into());
    }
    let mut merged = Vec::with_capacity(count);
    for i in 0..count {
        let time = stacks[0][i].time;
        if stacks.iter().any(|s| s[i].time != time) {
            return Err("stack sample times diverged".into());
        }
        let mut sample = Sample {
            time,
            displacement: [[[0.; 3]; 12]; 3],
            velocity: [[[0.; 6]; 12]; 3],
            internal: [0.; 9],
            hourglass: [0.; 9],
            plastic_work: 0.,
            kinetic: [0.; 9],
            rotation: [0.; 9],
            momentum: [[0.; 3]; 9],
            max_plastic_strain: [0.; 9],
            shell_history: [[0.; 11]; 9],
            external_work: 0.,
            contact_elastic: 0.,
            contact_friction: 0.,
            wall_loss: 0.,
            wall_work: 0.,
            wall_impulse: [0.; 3],
            interface_normal_impulse: [[0.; 3]; 3],
            interface_tangential_impulse: [[0.; 3]; 3],
            contact_work: 0.,
            accounted_work_residual: 0.,
        };
        for (s, stack) in stacks.iter().enumerate() {
            let src = &stack[i];
            for n in 0..12 {
                sample.displacement[s][n] = src.displacement[n];
                sample.velocity[s][n] = src.velocity[n];
            }
            for p in 0..3 {
                sample.internal[3 * s + p] = src.internal[p];
                sample.hourglass[3 * s + p] = src.hourglass[p];
                sample.kinetic[3 * s + p] = src.kinetic[p];
                sample.rotation[3 * s + p] = src.rotation[p];
                sample.momentum[3 * s + p] = src.momentum[p];
                sample.max_plastic_strain[3 * s + p] = src.max_plastic_strain[p];
                sample.shell_history[3 * s + p] = src.shell_history[p];
            }
            sample.plastic_work += src.plastic_work;
            sample.external_work += src.external_work;
            sample.contact_elastic += src.contact_elastic;
            sample.contact_friction += src.contact_friction;
            sample.wall_loss += src.wall_loss;
            sample.wall_work += src.wall_work;
            sample.contact_work += src.contact_work;
            sample.accounted_work_residual += src.accounted_work_residual;
            sample.interface_normal_impulse[s] = src.interface_normal_impulse;
            sample.interface_tangential_impulse[s] = src.interface_tangential_impulse;
            for d in 0..3 {
                sample.wall_impulse[d] += src.wall_impulse[d];
            }
        }
        merged.push(sample);
    }
    Ok(merged)
}

/// Maps merged samples onto the 334 physical TH histories of the deck.
///
/// Field conventions follow the friction driver: hist2.F global/part
/// blocks, THKIN interface impulses (force on the main side, with the
/// TYPE3 reciprocal pass carrying its `-1` IMAST sign), the rgwalp.F
/// wall ledger in `wall_work`, TYPE3/5 frictional energy under the
/// vendor last-secondary `ECONVT` convention and elastic contact energy
/// from the TYPE7 stack only. The deck's one unmapped reference
/// history is TIME STEP. Repeated part titles carry the harvest
/// ordinals `~1..~3` in TH file order (parts 1/4/7, 2/5/8, 3/6/9).
pub fn mapped_histories(samples: &[Sample]) -> std::collections::BTreeMap<String, Vec<f64>> {
    let mut native = std::collections::BTreeMap::new();
    const NODES: [(i32, usize); 18] = [
        (31, 0),
        (32, 1),
        (51, 4),
        (52, 5),
        (71, 8),
        (72, 9),
        (105, 12),
        (106, 13),
        (125, 16),
        (126, 17),
        (145, 20),
        (146, 21),
        (179, 24),
        (180, 25),
        (199, 28),
        (200, 29),
        (219, 32),
        (220, 33),
    ];
    for (id, node) in NODES {
        for d in 0..6 {
            native.insert(
                format!("FRICTD00_th_nodes {id} ~{}", d + 1),
                samples
                    .iter()
                    .map(|s| {
                        if d < 3 {
                            s.displacement[node / 12][node % 12][d]
                        } else {
                            s.velocity[node / 12][node % 12][d - 3]
                        }
                    })
                    .collect::<Vec<_>>(),
            );
        }
    }
    for (part, id) in [31, 51, 71, 102, 122, 142, 173, 193, 213]
        .into_iter()
        .enumerate()
    {
        for d in 0..11 {
            native.insert(
                format!("TH Shell selection {id} ~{}", d + 1),
                samples.iter().map(|s| s.shell_history[part][d]).collect(),
            );
        }
    }
    for part in 0..9 {
        let family = part % 3 + 1;
        let ordinal = part / 3 + 1;
        for field in [
            "IE", "KE", "XMOM", "YMOM", "ZMOM", "HE", "MASS", "HEAT", "ERODED",
        ] {
            native.insert(
                format!("Part number {family} {field} ~{ordinal}"),
                samples
                    .iter()
                    .map(|s| match field {
                        "IE" => s.internal[part],
                        "KE" => s.kinetic[part],
                        "XMOM" => s.momentum[part][0],
                        "YMOM" => s.momentum[part][1],
                        "ZMOM" => s.momentum[part][2],
                        "HE" => s.hourglass[part],
                        "MASS" => {
                            if part % 3 == 1 {
                                14400.
                            } else {
                                0.09
                            }
                        }
                        // No thermal coupling or erosion in this fixture.
                        "HEAT" | "ERODED" => 0.,
                        _ => unreachable!(),
                    })
                    .collect(),
            );
        }
    }
    for (stack, title) in [
        "interface_3 3 interface_3",
        "interface_5 6 interface_5",
        "interface_7 10 interface_7",
    ]
    .into_iter()
    .enumerate()
    {
        for d in 0..6 {
            native.insert(
                format!("{title} ~{}", d + 1),
                samples
                    .iter()
                    .map(|s| {
                        if d < 3 {
                            s.interface_normal_impulse[stack][d]
                        } else {
                            s.interface_tangential_impulse[stack][d - 3]
                        }
                    })
                    .collect(),
            );
        }
    }
    for d in 0..6 {
        native.insert(
            format!("Rigid walls 1 rwall ~{}", d + 1),
            samples
                .iter()
                .map(|s| match d {
                    2 => -s.wall_impulse[2],
                    3 => -s.wall_impulse[0],
                    4 => -s.wall_impulse[1],
                    _ => 0.,
                })
                .collect(),
        );
    }
    for field in [
        "EXTERNAL WORK",
        "CONTACT ENERGY",
        "ELASTIC CONTACT ENERGY",
        "FRICTIONAL CONTACT ENERGY",
        "DAMPING CONTACT ENERGY",
        "HOURGLASS ENERGY",
        "PLASTIC WORK",
        "NO NAME",
        "MASS",
        "ADDED MASS",
        "PERCENTAGE ADDED MASS",
        "INLET MASS",
        "OUTLET MASS",
        "INLET ENERGY",
        "OUTLET ENERGY",
        "SPRING ENERGY",
    ] {
        native.insert(
            field.to_owned(),
            samples
                .iter()
                .map(|s| match field {
                    "EXTERNAL WORK" => s.external_work + s.wall_work,
                    "CONTACT ENERGY" => s.contact_elastic + s.contact_friction,
                    "ELASTIC CONTACT ENERGY" => s.contact_elastic,
                    "FRICTIONAL CONTACT ENERGY" => s.contact_friction,
                    "DAMPING CONTACT ENERGY" => 0.,
                    "HOURGLASS ENERGY" => s.hourglass.iter().sum(),
                    "PLASTIC WORK" => s.plastic_work,
                    // hist2.F WA(23): IE + KE + ROT + contact + hourglass - WFEXT.
                    "NO NAME" => {
                        s.internal.iter().sum::<f64>()
                            + s.kinetic.iter().sum::<f64>()
                            + s.rotation.iter().sum::<f64>()
                            + s.contact_elastic
                            + s.contact_friction
                            + s.hourglass.iter().sum::<f64>()
                            - (s.external_work + s.wall_work)
                    }
                    "MASS" => 43200.54,
                    // No mass scaling, flux boundaries or spring elements.
                    _ => 0.,
                })
                .collect(),
        );
    }
    for field in [
        "INTERNAL ENERGY",
        "KINETIC ENERGY",
        "ROTATION ENERGY",
        "X-MOMENTUM",
        "Y-MOMENTUM",
        "Z-MOMENTUM",
    ] {
        native.insert(
            field.to_owned(),
            samples
                .iter()
                .map(|s| match field {
                    "INTERNAL ENERGY" => s.internal.iter().sum(),
                    "KINETIC ENERGY" => s.kinetic.iter().sum(),
                    "ROTATION ENERGY" => s.rotation.iter().sum(),
                    "X-MOMENTUM" => s.momentum.iter().map(|m| m[0]).sum(),
                    "Y-MOMENTUM" => s.momentum.iter().map(|m| m[1]).sum(),
                    _ => s.momentum.iter().map(|m| m[2]).sum(),
                })
                .collect(),
        );
    }
    native
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i3cst3_reproduces_the_starter_search_table() {
        // Starter I3PEN3 table for interface 3 (INT357_0000.out): main
        // segment (51, 54, 53, 52), S/T per secondary node.
        let segment = [
            [-10., 10., 0.],
            [-10., -10., 0.],
            [10., -10., 0.],
            [10., 10., 0.],
        ];
        let cases = [
            ([0., 0., 0.005], 0., 0.),
            ([0.05, 0., 0.005], 0., 5e-3),
            ([0.05, 0.05, 0.005], -5e-3, 5e-3),
            ([0., 0.05, 0.005], -5e-3, 0.),
        ];
        for (xi, s_expected, t_expected) in cases {
            let (n, area, ssc, ttc) = i3cst3(segment, xi);
            assert_eq!(n, [0., 0., 1.]);
            assert!((area - 400.).abs() < 1e-9);
            assert!((ssc - s_expected).abs() < 1e-15, "{ssc} != {s_expected}");
            assert!((ttc - t_expected).abs() < 1e-15, "{ttc} != {t_expected}");
            let h = segment_weights(ssc, ttc);
            let xp: [f64; 3] = std::array::from_fn(|d| (0..4).map(|k| h[k] * segment[k][d]).sum());
            assert!((xp[0] - xi[0]).abs() < 1e-12 && (xp[1] - xi[1]).abs() < 1e-12);
            assert_eq!(xp[2], 0.);
        }
    }

    #[test]
    fn type3_and_type5_normal_stiffnesses_match_i3sti3() {
        // STF = 0.2 * 0.0045 * E; TYPE3 harmonic with STFN = STF/4 is
        // STF/5, TYPE5 takes HALF*STF (i5for3.F).
        assert!((STF_SEGMENT - 189000002.7).abs() < 0.5);
        let mut x = REFERENCE;
        // Push secondary 0 one hundredth of a millimetre below the big
        // segment plane; the other secondaries stay separated.
        x[0][2] = -1e-5;
        for (type5, expected) in [(false, STF_SEGMENT / 5.), (true, 0.5 * STF_SEGMENT)] {
            let mut state = [FrictionState::default(); 4];
            let mut force = [[0.; 6]; 12];
            let mut contact_force = [[0.; 3]; 12];
            let out = contact35_pass(
                &x,
                [0, 1, 2, 3],
                [4, 7, 6, 5],
                1.,
                type5,
                None,
                &mut state,
                &mut force,
                &mut contact_force,
            );
            // Secondary receives +z restoring force STIF * penetration;
            // first impacted cycle anchors friction without force.
            assert!(
                (force[0][2] - expected * 1e-5).abs() < 1e-6,
                "{}",
                force[0][2]
            );
            assert_eq!(out.tangential_rate, [0.; 3]);
            assert!(state[0].anchored);
            assert_eq!(out.econvt_last, 0.);
            // Main-side impulse rate is the reaction force.
            assert!((out.normal_rate[2] + expected * 1e-5).abs() < 1e-6);
        }
    }

    #[test]
    fn anchored_friction_sticks_then_slides_at_the_coulomb_cap() {
        let mut x = REFERENCE;
        x[0][2] = -1e-4;
        let mut state = [FrictionState::default(); 4];
        let run = |x: &[[f64; 3]; 12], state: &mut [FrictionState; 4]| {
            let mut force = [[0.; 6]; 12];
            let mut contact_force = [[0.; 3]; 12];
            let out = contact35_pass(
                x,
                [0, 1, 2, 3],
                [4, 7, 6, 5],
                1.,
                true,
                None,
                state,
                &mut force,
                &mut contact_force,
            );
            (force, out)
        };
        // Cycle 1 anchors. Cycle 2 with a 1e-6 m tangential slip sticks:
        // trial force magnitude 0.1*STIF*slip along the slip direction.
        let _ = run(&x, &mut state);
        x[0][0] += 1e-6;
        let (force, _) = run(&x, &mut state);
        let stif5 = 0.5 * STF_SEGMENT;
        let stick = STICK_FRACTION * stif5 * 1e-6;
        assert!((force[0][0] + stick).abs() < 1e-6, "{}", force[0][0]);
        // A further 1e-3 m slip exceeds mu*|FN| and slides at the cap,
        // storing FRIC0 and re-anchoring.
        x[0][0] += 1e-3;
        let (force, _) = run(&x, &mut state);
        let cap = FRICTION * stif5 * 1e-4;
        assert!(
            (force[0][0] + cap).abs() < 1e-6,
            "{} vs {}",
            force[0][0],
            -cap
        );
        assert!((state[0].fric0[0] + cap).abs() < 1e-9 || (state[0].fric0[0] - cap).abs() < 1e-9);
        // Separation resets the anchored state (when the pass runs).
        x[0][2] = 0.005;
        x[1][2] = -1e-4;
        let _ = run(&x, &mut state);
        assert!(!state[0].anchored);
        assert_eq!(state[0].fric0, [0.; 3]);
    }

    #[test]
    fn fixed_plane_slip_preserves_translation_symmetry_and_relative_motion() {
        for origin in [[0.; 3], [10000., -30000., 100.]] {
            let mut x: [[f64; 3]; 12] =
                std::array::from_fn(|n| std::array::from_fn(|d| REFERENCE[n][d] + origin[d]));
            for point in &mut x[..4] {
                point[2] = origin[2] - 1e-4;
            }
            let mut motion = [[0.; 3]; 12];
            let mut state = [FrictionState::default(); 4];
            let run =
                |x: &[[f64; 3]; 12], motion: &[[f64; 3]; 12], state: &mut [FrictionState; 4]| {
                    let mut force = [[0.; 6]; 12];
                    contact35_pass(
                        x,
                        [0, 1, 2, 3],
                        [4, 7, 6, 5],
                        1.,
                        false,
                        Some(motion),
                        state,
                        &mut force,
                        &mut [[0.; 3]; 12],
                    );
                    force
                };
            run(&x, &motion, &mut state);
            for n in 0..4 {
                motion[n][0] = 1e-8;
                x[n][0] += motion[n][0];
            }
            let force = run(&x, &motion, &mut state);
            let expected = -STICK_FRACTION * (STF_SEGMENT / 5.) * 1e-8;
            for value in &force[..4] {
                assert_eq!(value, &force[0]);
                assert!((value[0] - expected).abs() < 1e-12);
            }
            // Independent motion remains free: doubling one secondary's slip
            // doubles its sticking force without changing the other nodes.
            motion[2][0] += 1e-8;
            x[2][0] += 1e-8;
            let force = run(&x, &motion, &mut state);
            assert!((force[2][0] - 2. * expected).abs() < 1e-12);
            for n in [0, 1, 3] {
                assert!((force[n][0] - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn output_retains_both_sides_of_the_first_wall_impulse() {
        let dt = 1e-7;
        let samples = solve(dt, 1e-6).unwrap();
        let impact_time = (2. * (REFERENCE[8][2] - WALL_Z) * 0.0225 / 1000.).sqrt();
        // The otherwise independent stacks share this identical, isolated
        // wall plate, so their event brackets must also merge consistently.
        for stack in 0..3 {
            let bracket = samples
                .windows(2)
                .find(|pair| {
                    pair[0].velocity[stack][8][2] < -1. && pair[1].velocity[stack][8][2] == 0.
                })
                .unwrap();
            assert!(bracket[1].time - bracket[0].time <= dt * (1. + 1e-9));
            assert!((bracket[1].time - impact_time).abs() <= dt * (1. + 1e-9));
        }
        assert!(samples.windows(2).all(|pair| pair[0].time < pair[1].time));
        assert!(samples.len() > 1001);
    }

    #[test]
    fn stacks_reproduce_free_flight_before_contact() {
        for kind in [StackKind::Type3, StackKind::Type5, StackKind::Type7] {
            let dt = 1e-7;
            let samples = solve_stack(kind, dt, 1e-6).unwrap();
            assert_eq!(samples.last().unwrap().time, END);
            let early = &samples[100];
            let t = early.time;
            // Closed-form leapfrog polynomials for F_x=C*t and constant F_z.
            // Stored velocities belong to t-dt/2; positions belong to t.
            let expected_vx = 1e6 * t * (t - dt) / (2. * 0.0225);
            let expected_vz = -1000. * (t - 0.5 * dt) / 0.0225;
            let expected_x = 1e6 * t * (t * t - dt * dt) / (6. * 0.0225);
            let expected_z = -1000. * t * t / (2. * 0.0225);
            assert_eq!(early.internal, [0.; 3]);
            for n in [0, 1, 2, 3, 8, 9, 10, 11] {
                assert!((early.velocity[n][0] / expected_vx - 1.).abs() < 1e-9);
                assert!((early.velocity[n][2] / expected_vz - 1.).abs() < 1e-9);
                assert!((early.displacement[n][0] / expected_x - 1.).abs() < 1e-9);
                assert!((early.displacement[n][2] / expected_z - 1.).abs() < 1e-9);
            }
            for n in 4..8 {
                assert_eq!(early.displacement[n], [0.; 3]);
            }
            assert!(solve_stack(kind, f64::NAN, 1e-6).is_err());
        }
        // The TYPE3 stack big shell stays fixed by /BCS/1 all along.
        let samples = solve_stack(StackKind::Type3, 1e-7, 1e-6).unwrap();
        for sample in &samples {
            for n in 4..8 {
                assert_eq!(sample.displacement[n], [0.; 3]);
                assert_eq!(&sample.velocity[n][..3], &[0.; 3]);
            }
            // Uniform nodal loading against the fixed plane is a rigid
            // translation of the free small shell, with no membrane strain.
            assert!(sample.shell_history[0][..3].iter().all(|s| s.abs() < 1e-8));
        }
        // Free big shells acquire the interface momentum instead.
        let samples = solve_stack(StackKind::Type5, 1e-7, 1e-6).unwrap();
        let last = samples.last().unwrap();
        assert!(last.momentum[1][2] < -1.);
        assert!(
            (last.momentum[1][2] - last.interface_normal_impulse[2]).abs() < 0.2,
            "{} vs {}",
            last.momentum[1][2],
            last.interface_normal_impulse[2]
        );
    }
}
