//! Phase 7 lane 7A leg: Taylor-bar impact with contact, plasticity, erosion.
//!
//! Native explicit Johnson-Cook Taylor-bar impact (steel bar at rest, rigid
//! wall rising at 227 m/s; 12x9 cylinder mesh; stop 4 us) on the production
//! H8 plastic path ([`hex_plastic_forces`](sonium_fem::physics::solid::nonlinear_solid::hex_plastic_forces))
//! with penalty wall contact and [`ErosionSet`](sonium_fem::physics::solid::fracture::ductile::ErosionSet)
//! erosion, compared against the vendor engine run of the same deck
//! (`decks/taylor_plastic`, `/MAT/LAW2` with matched Johnson-Cook inputs).
//!
//! Native checks (always run): full-stop stability, bounded energy drift,
//! impact-face yielding, and at least one eroded element. Engine checks
//! (run when `OPENCOURANT_EXE`, or legacy `RADISS_EXE`, is set): deck
//! probes plus native-vs-engine agreement on the wall-force plateau and
//! the impact-face travel. Without an engine the leg reports the native
//! verdict and scopes the skip explicitly. Exit 0 = leg PASS, exit 1 =
//! FAIL with a per-probe report on stdout.

// Rust guideline compliant 2026-02-21

#[path = "../../sonium-fem/tests/taylor_plastic_native.rs"]
mod native;
use native::*;
use sonium_qa::rad::{
    OpenCourantCase, RadElasticMaterial, RadExtendedCase, RadFunction, RadJohnsonCook, RadMaterial,
    RadMesh, RadNodeSet, RadPlasticMaterial, RadProbe, RadThRequest, RadWall, assert_probe_close,
    assert_probes_payload_eq, bric_channel, engine_exe, extended_probes_json, run_extended_case,
    write_extended_engine, write_extended_starter,
};
use std::path::PathBuf;

const NAME: &str = "taylor_plastic";
/// Engine stamp recorded in `probes.json`.
const ENGINE_STAMP: &str = "OpenCourant linux64_gf 2026-10-12 CommitID 33e68517";
/// Engine wall-force plateau expectation, harvested 2026-10-12.
///
/// Harvested regression bound: the engine run is deterministic, so 10%
/// is a pure tripwire with wide platform-noise margin (not a physics
/// gate; the physics comparison is the native cross-check below).
const PROBE_PLATEAU: f64 = -3.816457e4;
const PROBE_PLATEAU_ABS: f64 = 1.0e3;
const PROBE_PLATEAU_REL: f64 = 0.10;
/// Engine impact-face travel expectation, harvested 2026-10-12.
///
/// Harvested regression bound at 2%: the DZ channel is smooth and the
/// run deterministic, so this trips only on real deck/engine drift.
const PROBE_DZ: f64 = 6.594232e-4;
const PROBE_DZ_ABS: f64 = 1.0e-9;
const PROBE_DZ_REL: f64 = 0.02;
/// Engine impact-brick PLAS expectation, harvested 2026-10-12.
///
/// Harvested regression bound at 10% (same determinism argument as the
/// plateau; the plasticity cross-check is native max ep vs this value).
/// The brick ruptures past `EPS_max` late in the run while PLAS keeps
/// accumulating, so this value sits above the failure strain.
const PROBE_PLAS: f64 = 2.114712e-1;
const PROBE_PLAS_ABS: f64 = 0.02;
const PROBE_PLAS_REL: f64 = 0.10;
/// Native-vs-engine plateau agreement.
///
/// Measured 6% on the 12x9 mesh with the penalty-only probe; 15% holds
/// a 2.5x margin for platform noise in the contact transient.
const NATIVE_PLATEAU_REL: f64 = 0.15;
/// Native-vs-engine travel agreement.
///
/// Measured under 1% with persistent contact; 6% holds wide margin
/// while still catching contact loss (separation overshoots 10%+).
const NATIVE_DZ_REL: f64 = 0.06;
/// Native-vs-engine face crush agreement (loose order check).
///
/// Compares native max equivalent plastic strain against the engine
/// impact-brick PLAS. Measured 16% apart with both sides tripping
/// failure; 50% checks the order, not the digit, since native max ep
/// freezes at the erosion threshold while engine PLAS accumulates on.
const NATIVE_PLAS_REL: f64 = 0.50;

/// Builds the Taylor-plastic engine case on the real `sonium_qa::rad` API.
///
/// Same frame and mesh as the native leg (bar at rest, rigid wall rising
/// at the impact speed; 1-based port of [`cylinder_mesh`]) with the matched
/// `/MAT/LAW2` Johnson-Cook steel and `EPS_max = FAIL_EP` erosion.
fn taylor_plastic_case() -> RadExtendedCase {
    let (nodes, bricks, face_set, face_center, impact_brick) = cylinder_mesh(NZ, N);
    // 1-based deck numbering over the identical port.
    let deck_nodes = nodes;
    let deck_bricks: Vec<[usize; 8]> = bricks
        .iter()
        .map(|brick| brick.map(|node| node + 1))
        .collect();
    let mut mesh = RadMesh {
        nodes: deck_nodes,
        bricks: deck_bricks,
    };
    let deck_face_center = face_center + 1;
    let deck_impact_brick = impact_brick + 1;
    let stop = TSTOP;
    // Secondary group covers the whole bar (mushrooming spreads contact past
    // the initial face); the driver node is appended after so it stays out
    // of the contact group.
    let bar_nodes: Vec<usize> = (1..=mesh.num_nodes()).collect();
    let anvil_point = [0.0, 0.0, 0.0];
    let driver = mesh.add_node(anvil_point);
    let base = OpenCourantCase {
        name: NAME.to_string(),
        title: "sonium_qa rad taylor bar johnson-cook plastic impact".to_string(),
        mesh,
        material: RadElasticMaterial {
            youngs_modulus_pa: YOUNGS,
            poisson_ratio: POISSON,
            density_kg_per_m3: DENSITY,
        },
        node_sets: vec![
            RadNodeSet {
                name: "impact face".to_string(),
                nodes: face_set.iter().map(|node| node + 1).collect(),
            },
            RadNodeSet {
                name: "bar".to_string(),
                nodes: bar_nodes,
            },
        ],
        bcs: Vec::new(),
        functions: vec![RadFunction {
            name: "constant wall velocity".to_string(),
            points: vec![(0.0, 1.0), (stop, 1.0)],
        }],
        cloads: Vec::new(),
        walls: vec![RadWall {
            name: "rising anvil".to_string(),
            normal: [0.0, 0.0, 1.0],
            point_m: anvil_point,
            friction: 0.0,
            velocity_m_per_s: Some([0.0, 0.0, VELOCITY]),
            driver_node: Some(driver),
            secondary_set: Some(1),
            search_distance_m: 0.0,
        }],
        th_nodes: vec![deck_face_center],
        probes: vec![
            RadProbe {
                label: "anvil FNZ plateau".to_string(),
                channel: "FNZ/RWALL/1".to_string(),
                expected: PROBE_PLATEAU,
                abs_tol: PROBE_PLATEAU_ABS,
                rel_tol: PROBE_PLATEAU_REL,
            },
            RadProbe {
                label: "impact face DZ".to_string(),
                channel: format!("DZ/{deck_face_center}"),
                expected: PROBE_DZ,
                abs_tol: PROBE_DZ_ABS,
                rel_tol: PROBE_DZ_REL,
            },
            RadProbe {
                label: "impact brick PLAS".to_string(),
                channel: bric_channel("PLAS", deck_impact_brick),
                expected: PROBE_PLAS,
                abs_tol: PROBE_PLAS_ABS,
                rel_tol: PROBE_PLAS_REL,
            },
        ],
        stop_time_s: stop,
        th_period_s: 1.0e-7,
        anim_period_s: 1.0e-6,
    };
    let mut extended = RadExtendedCase::wrap_elastic(base);
    extended.material = RadMaterial::Plastic(RadPlasticMaterial::JohnsonCook(RadJohnsonCook {
        youngs_modulus_pa: YOUNGS,
        poisson_ratio: POISSON,
        density_kg_per_m3: DENSITY,
        yield_pa: JC_A,
        hardening_pa: JC_B,
        hardening_exp: JC_N,
        rate_coeff: JC_C,
        ref_strain_rate: JC_REF_RATE,
        fail_plastic_strain: FAIL_EP,
        max_stress_pa: JC_MAX_STRESS,
    }));
    extended.th_brick = RadThRequest::brick_stress(vec![deck_impact_brick]);
    extended
}

fn decks_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("decks/taylor_plastic")
}

fn main() {
    if let Err(error) = run_leg() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

fn run_leg() -> Result<(), String> {
    let (native, mut failed) = checked_native()?;
    // Deck leg: the checked-in trio must match the rad writer.
    let case = taylor_plastic_case();
    case.validate()
        .map_err(|error| format!("taylor_plastic case invalid: {error}"))?;
    let dir = decks_dir();
    let starter_path = dir.join("taylor_plastic_0000.rad");
    let engine_path = dir.join("taylor_plastic_0001.rad");
    let probes_path = dir.join("probes.json");
    let starter = write_extended_starter(&case);
    let engine = write_extended_engine(&case);
    if std::env::var("REGEN_DECKS").as_deref() == Ok("1") {
        std::fs::create_dir_all(&dir).map_err(|error| format!("mkdir decks: {error}"))?;
        std::fs::write(&starter_path, &starter)
            .map_err(|error| format!("write starter: {error}"))?;
        std::fs::write(&engine_path, &engine).map_err(|error| format!("write engine: {error}"))?;
        std::fs::write(&probes_path, extended_probes_json(&case, ENGINE_STAMP))
            .map_err(|error| format!("write probes: {error}"))?;
        println!("regenerated decks for taylor_plastic");
        return Ok(());
    }
    let checked_starter = std::fs::read_to_string(&starter_path).unwrap_or_default();
    let checked_engine = std::fs::read_to_string(&engine_path).unwrap_or_default();
    let checked_probes = std::fs::read_to_string(&probes_path).unwrap_or_default();
    assert_eq!(
        checked_starter, starter,
        "taylor_plastic_0000.rad drifted from the rad writer"
    );
    assert_eq!(
        checked_engine, engine,
        "taylor_plastic_0001.rad drifted from the rad writer"
    );
    assert_probes_payload_eq(
        &checked_probes,
        &extended_probes_json(&case, ENGINE_STAMP),
        "probes.json drifted from the rad writer",
    );
    // Native and deck meshes share one port: the 1-based deck face center
    // must resolve to the same node the native leg tracked.
    let (_, _, _, face_center, _) = cylinder_mesh(NZ, N);
    let deck_face_center: usize = case.base.probes[1]
        .channel
        .strip_prefix("DZ/")
        .and_then(|id| id.parse::<usize>().ok())
        .ok_or_else(|| "probe 1 channel is not DZ/<node>".to_string())?;
    if face_center + 1 != deck_face_center {
        return Err(format!(
            "mesh port drifted: native face center 0-based {face_center}, deck probes DZ/{deck_face_center}"
        ));
    }

    let Some(exe) = engine_exe() else {
        println!("engine comparison skipped: set OPENCOURANT_EXE (or legacy RADISS_EXE)");
        if failed {
            println!("FAILED: qa-fem-explicit-taylor-plastic");
            return Err("FAIL: qa-fem-explicit-taylor-plastic".to_string());
        }
        println!("PASS: qa-fem-explicit-taylor-plastic (native only; engine comparison skipped)");
        println!(
            "SUCCESS: qa-fem-explicit-taylor-plastic (native only; engine comparison skipped)"
        );
        return Ok(());
    };

    // Run in a scratch dir so engine artifacts never pollute the repo.
    let work =
        std::env::temp_dir().join(format!("sonium_rad_taylor_plastic_{}", std::process::id()));
    std::fs::create_dir_all(&work).map_err(|error| format!("mkdir scratch: {error}"))?;
    std::fs::write(work.join("taylor_plastic_0000.rad"), &starter)
        .map_err(|error| format!("write scratch starter: {error}"))?;
    std::fs::write(work.join("taylor_plastic_0001.rad"), &engine)
        .map_err(|error| format!("write scratch engine: {error}"))?;
    let output = run_extended_case(&work, &exe, &case).map_err(|error| {
        let _ = std::fs::remove_dir_all(&work);
        format!("rad taylor_plastic run failed: {error}")
    })?;
    println!("engine: {}", output.engine);

    // Engine probes: plateau averages over the window, DZ/PLAS read final.
    let plateau = output
        .history
        .channel(&case.base.probes[0].channel)
        .and_then(|values| {
            let times = &output.history.times;
            let mut sum = 0.0;
            let mut count = 0usize;
            for (time, value) in times.iter().zip(values.iter()) {
                if *time >= PLATEAU_START {
                    sum += *value;
                    count += 1;
                }
            }
            if count == 0 {
                return Err(sonium_qa::rad::RadError::Parse(format!(
                    "channel {} has no plateau samples",
                    case.base.probes[0].channel
                )));
            }
            Ok(sum / count as f64)
        });
    let dz = output.history.final_value(&case.base.probes[1].channel);
    let plas = output.history.final_value(&case.base.probes[2].channel);
    std::fs::remove_dir_all(&work).ok();
    let (engine_plateau, engine_dz, engine_plas) = match (plateau, dz, plas) {
        (Ok(plateau), Ok(dz), Ok(plas)) => (plateau, dz, plas),
        (Err(error), _, _) | (_, Err(error), _) | (_, _, Err(error)) => {
            println!("FAIL: engine probe unreadable: {error}");
            println!("FAILED: qa-fem-explicit-taylor-plastic");
            return Err("FAIL: qa-fem-explicit-taylor-plastic".to_string());
        }
    };
    for (probe, actual) in [
        (&case.base.probes[0], engine_plateau),
        (&case.base.probes[1], engine_dz),
        (&case.base.probes[2], engine_plas),
    ] {
        println!(
            "probe {} [{}]: engine actual {actual:.6e}, expected {:.6e}",
            probe.label, probe.channel, probe.expected
        );
        if let Err(error) = assert_probe_close(
            actual,
            probe.expected,
            probe.abs_tol,
            probe.rel_tol,
            &probe.label,
        ) {
            println!("FAIL: {error}");
            failed = true;
        }
    }
    if engine_plas < MIN_FACE_EP {
        println!("FAIL: engine impact brick never yielded (PLAS {engine_plas:.3e})");
        failed = true;
    }

    // Native-vs-engine cross-check on the shared probes.
    println!(
        "cross-check plateau: native {:.6e} N vs engine {engine_plateau:.6e} N",
        native.plateau
    );
    if let Err(error) = assert_probe_close(
        native.plateau,
        engine_plateau,
        PROBE_PLATEAU_ABS,
        NATIVE_PLATEAU_REL,
        "native-vs-engine plateau",
    ) {
        println!("FAIL: {error}");
        failed = true;
    }
    println!(
        "cross-check face DZ: native {:.6e} m vs engine {engine_dz:.6e} m",
        native.face_dz
    );
    if let Err(error) = assert_probe_close(
        native.face_dz,
        engine_dz,
        PROBE_DZ_ABS,
        NATIVE_DZ_REL,
        "native-vs-engine face DZ",
    ) {
        println!("FAIL: {error}");
        failed = true;
    }
    println!(
        "cross-check face crush: native max ep {:.6e} vs engine PLAS {engine_plas:.6e}",
        native.max_ep
    );
    if let Err(error) = assert_probe_close(
        native.max_ep,
        engine_plas,
        PROBE_PLAS_ABS,
        NATIVE_PLAS_REL,
        "native-vs-engine face crush",
    ) {
        println!("FAIL: {error}");
        failed = true;
    }

    if failed {
        println!("FAILED: qa-fem-explicit-taylor-plastic");
        return Err("FAIL: qa-fem-explicit-taylor-plastic".to_string());
    }
    println!("PASS: qa-fem-explicit-taylor-plastic");
    println!("SUCCESS: qa-fem-explicit-taylor-plastic");
    Ok(())
}
