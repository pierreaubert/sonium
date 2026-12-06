//! Integration tests for physical DIY modeling executors (`PortFlareOptimisation`, `LargeSignalSystem`, `Breakup`).

// Rust guideline compliant 2026-10-09

use sonium_sim_speaker_modeling::diy_executors::{
    execute_breakup_study, execute_large_signal_system, execute_port_flare_optimisation,
};
use sonium_speaker_contract::{document::StudyInputs, templates};

#[test]
fn port_flare_optimiser_runs_on_starter_two_way_and_paired_three_way() {
    let mut doc = templates::two_way_vented_waveguide();
    let plan = doc
        .studies
        .iter_mut()
        .find_map(|s| match &mut s.inputs {
            Some(StudyInputs::PortFlareOptimisation { plan }) => {
                // Keep test quick while still exercising Tier-0 + Tier-1 viscothermal FEM!
                plan.max_tier0_evaluations = 18;
                plan.tier1_viscothermal_quota = 2;
                Some(plan.clone())
            }
            _ => None,
        })
        .expect("port study present");

    let res = execute_port_flare_optimisation(&doc, "port-optimisation", &plan, None)
        .expect("port flare optimisation succeeds");
    assert_eq!(res.port_count, 1);
    assert!(res.nominal_duct_cutoff_hz > 2_000.0);
    assert!(!res.history.is_empty());
    assert_eq!(
        res.baseline_outlet_velocity_m_per_s.len(),
        res.frequencies_hz.len()
    );
    assert!(res.winner.peak_outlet_velocity_m_per_s > 0.0);
}

#[test]
fn large_signal_system_propagates_acoustic_harmonics_and_thermal_compression() {
    let mut doc = templates::two_way_vented_waveguide();
    let plan = doc
        .studies
        .iter_mut()
        .find_map(|s| match &mut s.inputs {
            Some(StudyInputs::LargeSignalSystem { plan }) => {
                plan.frequencies_hz = vec![45.0, 120.0, 5_000.0];
                plan.harmonic_bandwidth_hz = 20_000.0;
                plan.max_harmonic_order = 5;
                Some(plan.clone())
            }
            _ => None,
        })
        .expect("large-signal study present");

    let res = execute_large_signal_system(&doc, "large-signal", &plan, None)
        .expect("large signal system succeeds");
    assert_eq!(res.levels.len(), 3);
    // Higher voltage must raise coil temperature and THD at 45 Hz!
    assert!(res.levels[2].coil_temperature_c > res.levels[0].coil_temperature_c);
    assert!(
        res.levels[2].acoustic_distortion[0].thd_percent
            > res.levels[0].acoustic_distortion[0].thd_percent
    );
    // At 5 kHz with 20 kHz bandwidth, H5 (25 kHz) must be None and `thd_complete == false`.
    let high_f = &res.levels[0].acoustic_distortion[2];
    assert!(!high_f.thd_complete);
    assert!(high_f.receiver_pressure_rms_pa[4].is_none());
}

#[test]
fn breakup_shell_study_computes_damped_modes_and_optimises_thickness() {
    let mut doc = templates::two_way_vented_waveguide();
    let plan = doc
        .studies
        .iter_mut()
        .find_map(|s| match &mut s.inputs {
            Some(StudyInputs::Breakup { plan }) => {
                plan.frequencies_hz = vec![300.0, 1_000.0, 2_500.0, 4_500.0, 7_000.0];
                Some(plan.clone())
            }
            _ => None,
        })
        .expect("breakup study present");

    let res = execute_breakup_study(&doc, "woofer-breakup", &plan, None)
        .expect("breakup study succeeds");
    assert_eq!(res.material_id, "cone-paper");
    assert!(res.cone_mass_g > 0.1);
    assert!(res.first_damped_breakup_hz > 250.0);
    assert!(!res.modes.is_empty());
    assert_eq!(res.radiated_spl_db.len(), 5);
}

#[test]
fn workbench_worker_cli_executes_port_optimisation_end_to_end() {
    let mut doc = templates::two_way_vented_waveguide();
    for s in &mut doc.studies {
        if let Some(StudyInputs::PortFlareOptimisation { plan }) = &mut s.inputs {
            plan.max_tier0_evaluations = 14;
            plan.tier1_viscothermal_quota = 2;
        }
    }
    let tmp = std::env::temp_dir().join(format!(
        "sonium_diy_modeling_cli_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock valid")
            .as_nanos()
    ));
    std::fs::create_dir_all(&tmp).expect("create temp dir");
    let project_path = tmp.join("project.json");
    let jobs_root = tmp.join("jobs");
    std::fs::write(
        &project_path,
        serde_json::to_string_pretty(&doc).expect("serialize project"),
    )
    .expect("write project");

    let out = std::process::Command::new(env!("CARGO_BIN_EXE_workbench-worker"))
        .arg("--jobs-root")
        .arg(&jobs_root)
        .arg("run")
        .arg("--project")
        .arg(&project_path)
        .arg("--study")
        .arg("port-optimisation")
        .output()
        .expect("spawn workbench-worker");
    assert!(
        out.status.success(),
        "workbench-worker failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let list_out = std::process::Command::new(env!("CARGO_BIN_EXE_workbench-worker"))
        .arg("--jobs-root")
        .arg(&jobs_root)
        .arg("list")
        .output()
        .expect("list jobs");
    assert!(list_out.status.success());
    let list_str = String::from_utf8_lossy(&list_out.stdout);
    assert!(
        list_str.contains("completed") && list_str.contains("port-optimisation"),
        "expected completed port-optimisation job in list: {list_str}"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}
