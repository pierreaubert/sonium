//! Phase-3 lane 3B G-leg (lane-owned): crash metal laws.
//!
//! Native-vs-harvested-golden comparison for LOIS/LOI{2,22,27,44,62,68}.
//! Offline: reads only `goldens/miniqa/**/*.json` plus the schema rules.
//! Exit 0 = PASS, exit 1 = FAIL with per-probe report on stdout.
//!
//! Probe design (single-point kinematic replay; no cross-lane runtimes):
//! deck geometry and material cards are transcribed at author time from
//! the vendor miniqa decks (reference-only), while every runtime input
//! comes from the harvested goldens. All replays run in deck units, so
//! no unit conversion enters any comparison.
//!
//! - L2a replays the LOI2 truss element: logarithmic strain from nodal
//!   DY over L0 = 200 drives the transcribed LAW2 (E = 210000, nu = 0,
//!   JC a = 20, b = 210, n = 1; deck SIG_MAX0/EPS_MAX = 0 means
//!   inactive). The replay drives rate-free (deck c = 1, ref = 20
//!   give factor 1 on this path). Compares axial stress (F/A), total
//!   internal energy, and plastic strain within golden tol or a 0.2%
//!   formulation band: the golden sags below its own F/A = a + b ep
//!   line increasingly (engine cycle integration), which no
//!   quasi-static replay reproduces point by point.
//! - L2b checks the beam/truss part-mass identity MASS(t) = rho A L(t)
//!   from nodal motion (rho = 8e-10, A = 400). L2c checks total mass
//!   and the energy ledger.
//! - L22a replays the LOI22 LAW22 brick uniaxially along the golden
//!   axial log path (lateral solve for free sides) with the
//!   transcribed card (E = 70000, JC 100/0/1, cap 100 fixed,
//!   Eps_dam = 0.1, Et = -2000, rupture 0.2). Compares SZ, energy
//!   density, PLAS, and lateral strain in golden-only regimes: ring
//!   mask (informational), pre-damage (golden tol), softening (bands:
//!   6.0 stress, 2.5% ep, 1% energy; softening amplifies onset
//!   seeds, gain 1 + |Et|/E_dam), freeze-transition (informational
//!   timing slop), frozen (bands: 1.0 stress, 0.5% ep, 1% energy).
//!   Energy rebases at each clean segment start so masked-burst work
//!   never leaks into judged increments. The LAW23 twin brick is a
//!   different material (outside lane scope) and is not replayed.
//! - L22b rebuilds the 5400 mass units from both brick volumes.
//!   L22c checks the energy ledger.
//! - L27a checks the part-IE sum against global internal energy.
//!   L27b checks mass conservation plus the ERODED verdicts. L27c/d
//!   drive both transcribed PLAS_BRIT cards uniaxially to their deck
//!   eps_f and require the native rupture latch (qualitative verdict
//!   consistency with the golden erosion; the poke kinematics that
//!   select which elements erode are not single-point replayable).
//! - L44a replays the LOI44 brick uniaxially along the golden axial log
//!   path (lateral solve for free sides) with the transcribed LAW44
//!   (E = 2.05e5, a = 180, b = 450, n = 0.5, chard = 1, sigmax = 300
//!   scaled, c = 400, p = 5, total rate) at the golden step times.
//!   Compares SZ, energy density, PLAS, and lateral strain. Stamps
//!   under the per-stamp oscillation mask (detrended golden residual
//!   above channel tol with live signal) are informational only;
//!   judged stamps must meet golden tol. L44b rebuilds the 7800 mass.
//!   L44c checks the ledger.
//! - L62a replays the LOI62 shear test: engineering shear from top DX
//!   over height 70 drives the transcribed LAW62 (nu = 0 fully
//!   compressible, two Ogden pairs, four Prony branches) at the golden
//!   step times. Compares rotation-invariant response (von Mises,
//!   pressure, energy density) at a documented 5%-of-peak formulation
//!   band: the deck runs total-Lagrange finite rotation (Ismstr = 10)
//!   beyond this lane's small-strain C1 scope, so raw components are
//!   not compared. Exact data checks cover OFF, PLAS = 0, TEMP = 0,
//!   and constant DENS. L62b rebuilds the mass. L62c checks the ledger.
//! - L68a checks the energy ledger, L68b mass constancy, L68c the
//!   impactor constant-velocity motion (DZ = t). LAW68 replay belongs
//!   to lane 3C (noted, not probed).
//!
//! Tolerance policy: series probes use each channel's own golden
//! abs/rel tolerance with the vendor near-zero skip (SCHEMA.md),
//! except L62a (formulation band above) and the ledgers. L2c/L22c/L44c
//! balance at 1% relative; L62c/L68a use a 5% band with worst/end
//! reported: the shear/impact work sums carry transient explicit
//! integration noise (1.05%/2.56% worst mid-test) while end-states
//! balance to 0.06%/0.93% with all other energy channels zero.

// Rust guideline compliant 2026-02-21

#[path = "../../sonium-fem/tests/crash_material_replays.rs"]
mod native;
use native::{
    LEDGER_LOOSE_REL, channel, channel_tol, load_golden, material_replays, time_grid, within_tol,
};
use std::path::PathBuf;
fn goldens_root() -> PathBuf {
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 1 {
        return PathBuf::from(&args[1]);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("goldens")
}

fn main() {
    let root = goldens_root();
    let (mut passed, mut total) = material_replays(&root);
    // LOI68 (L68a/b/c): ledger, mass, impactor motion. LAW68 material
    // replay belongs to lane 3C and is explicitly not probed here.
    total += 1;
    let loi68 = load_golden(&root, "LOIS/LOI68/cisaillement/test1/input_51");
    let time68 = time_grid(&loi68);
    let ext68 = channel(&loi68, "EXTERNAL WORK");
    let ie68g = channel(&loi68, "INTERNAL ENERGY");
    let ke68 = channel(&loi68, "KINETIC ENERGY");
    let he68 = channel(&loi68, "HOURGLASS ENERGY");
    let mut l68a = true;
    let mut w68 = 0.0f64;
    for i in 0..time68.len() {
        let sink = ie68g[i] + ke68[i] + he68[i];
        let dev = (ext68[i] - sink).abs() / ext68[i].abs().max(1.0);
        w68 = w68.max(dev);
        l68a = l68a && dev <= LEDGER_LOOSE_REL;
    }
    let end68 = (ext68[time68.len() - 1]
        - ie68g[time68.len() - 1]
        - ke68[time68.len() - 1]
        - he68[time68.len() - 1])
        .abs()
        / ext68[time68.len() - 1].abs().max(1.0);
    println!(
        "PROBE L68a ledger: worst {w68:.3e} end {end68:.3e} -> {}",
        if l68a { "PASS" } else { "FAIL" }
    );
    passed += usize::from(l68a);
    total += 1;
    let mass68 = channel(&loi68, "MASS");
    let (m68_abs, m68_rel) = channel_tol(&loi68, "MASS");
    let mut l68b = within_tol(0.0508186, mass68[0], m68_abs, m68_rel);
    for i in 0..time68.len() {
        l68b = l68b && within_tol(mass68[i], 0.0508186, m68_abs, m68_rel);
    }
    println!("PROBE L68b mass: -> {}", if l68b { "PASS" } else { "FAIL" });
    passed += usize::from(l68b);
    total += 1;
    let dz68 = channel(&loi68, "impacteur 15319 impacteur ~3");
    let vz68 = channel(&loi68, "impacteur 15319 impacteur ~6");
    let (z_abs, z_rel) = channel_tol(&loi68, "impacteur 15319 impacteur ~3");
    let (v_abs, v_rel) = channel_tol(&loi68, "impacteur 15319 impacteur ~6");
    let mut l68c = dz68.len() == time68.len();
    for i in 1..time68.len() {
        l68c = l68c
            && within_tol(dz68[i], time68[i], z_abs, z_rel)
            && within_tol(vz68[i], 1.0, v_abs, v_rel);
    }
    println!(
        "PROBE L68c impactor-motion: -> {}",
        if l68c { "PASS" } else { "FAIL" }
    );
    passed += usize::from(l68c);

    println!("G-leg qa-fem-crash-laws: {passed}/{total} probes passed");
    if passed == total {
        println!("G-LEG RESULT: PASS");
        println!("SUCCESS: qa-fem-crash-laws");
    } else {
        println!("G-LEG RESULT: FAIL");
        println!("FAILED: qa-fem-crash-laws");
        std::process::exit(1);
    }
}
