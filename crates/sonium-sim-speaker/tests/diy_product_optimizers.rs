//! Integration tests for physical DIY loudspeaker product optimizers.

// Rust guideline compliant 2026-10-09

use sonium_sim_speaker::diy_product_optimizers::{
    execute_cabinet_vibroacoustic_optimisation, execute_coupled_crossover_optimisation,
    execute_waveguide_baffle_optimisation,
};
use sonium_speaker_contract::diy_campaigns::{ActiveFilterFamily, ActiveWaySpec, CrossoverSearchMode};
use sonium_speaker_contract::document::StudyInputs;
use sonium_speaker_contract::templates::two_way_vented_waveguide;

#[test]
fn coupled_crossover_optimiser_runs_passive_rlc_e24_and_active_dsp_with_bem_replay() {
    let mut doc = two_way_vented_waveguide();
    for s in &mut doc.studies {
        if let Some(StudyInputs::PassiveSystem { drive, .. }) = &mut s.inputs {
            drive.start_hz = 80.0;
            drive.end_hz = 1_600.0;
            drive.points = 8;
        }
    }
    let mut plan = doc
        .studies
        .iter()
        .find_map(|s| match &s.inputs {
            Some(StudyInputs::CoupledCrossoverOptimisation { plan }) => Some(plan.clone()),
            _ => None,
        })
        .expect("template includes crossover-optimisation");
    plan.max_evaluations = 14;
    plan.target_band_hz = [80.0, 1_600.0];

    let res = execute_coupled_crossover_optimisation(&doc, "crossover-optimisation", &plan, None)
        .expect("passive RLC coupled crossover optimization succeeds");

    assert_eq!(res.optimized_parameters.len(), 4);
    assert!(res.optimized_circuit.is_some());
    assert!(res.finalist.objective_db <= res.baseline.objective_db + 1e-6);
    assert!(res.finalist.min_impedance_ohm > 2.5);
    assert!(
        res.independent_bem_replay_max_rel_err < 1e-6,
        "independent BEM replay must match synthesized Spinorama: got {}",
        res.independent_bem_replay_max_rel_err
    );
    assert_eq!(res.frequencies_hz.len(), 8);
    assert_eq!(res.finalist.on_axis_db.len(), 8);
    assert_eq!(res.finalist.group_delay_ms.len(), 8);

    // Also test Active DSP LR4 co-optimization on the same 3D multiport BEM basis.
    let mut active_plan = plan;
    active_plan.search_mode = CrossoverSearchMode::ActiveDsp {
        ways: vec![
            ActiveWaySpec {
                driver_id: "midwoofer".to_owned(),
                highpass_hz_bounds: None,
                lowpass_hz_bounds: Some([300.0, 1_400.0]),
                family: ActiveFilterFamily::LinkwitzRiley4,
                gain_db_bounds: [-3.0, 3.0],
                delay_ms_bounds: [0.0, 1.5],
                invert_polarity: false,
            },
            ActiveWaySpec {
                driver_id: "tweeter".to_owned(),
                highpass_hz_bounds: Some([300.0, 1_400.0]),
                lowpass_hz_bounds: None,
                family: ActiveFilterFamily::LinkwitzRiley4,
                gain_db_bounds: [-6.0, 3.0],
                delay_ms_bounds: [0.0, 1.5],
                invert_polarity: false,
            },
        ],
    };
    active_plan.max_evaluations = 12;
    let active_res = execute_coupled_crossover_optimisation(
        &doc,
        "crossover-optimisation",
        &active_plan,
        None,
    )
    .expect("active DSP crossover optimization succeeds");
    assert!(active_res.optimized_parameters.contains_key("tweeter.highpass_hz"));
    assert!(active_res.independent_bem_replay_max_rel_err < 1e-6);
}

#[test]
fn waveguide_baffle_optimiser_runs_stage1_p2_fem_and_stage2_cabinet_bem_gate() {
    let doc = two_way_vented_waveguide();
    let mut plan = doc
        .studies
        .iter()
        .find_map(|s| match &s.inputs {
            Some(StudyInputs::WaveguideBaffleOptimisation { plan }) => Some(plan.clone()),
            _ => None,
        })
        .expect("template includes waveguide-optimisation");
    plan.stage1_frequencies_hz = vec![2_000.0, 4_000.0, 8_000.0, 14_000.0];
    plan.max_stage1_evaluations = 8;
    plan.stage2_cabinet_frequencies_hz = vec![800.0, 1_100.0];

    let res = execute_waveguide_baffle_optimisation(&doc, "waveguide-optimisation", &plan, None)
        .expect("two-stage waveguide optimization succeeds");

    assert!(!res.convergence_history.is_empty());
    assert_eq!(res.winner_beamwidth_deg.len(), 4);
    assert_eq!(res.stage2_cabinet_on_axis_db.len(), 2);
    assert!(res.mesh_gate_on_axis_diff_db.is_finite());
    assert!(res.mesh_gate_60deg_diff_db.is_finite());
}

#[test]
fn cabinet_vibroacoustic_optimiser_reduces_panel_accel_and_computes_csd() {
    let doc = two_way_vented_waveguide();
    let plan = doc
        .studies
        .iter()
        .find_map(|s| match &s.inputs {
            Some(StudyInputs::CabinetVibroacoustic { plan }) => Some(plan.clone()),
            _ => None,
        })
        .expect("template includes cabinet-bracing");

    let res = execute_cabinet_vibroacoustic_optimisation(&doc, "cabinet-bracing", &plan, None)
        .expect("cabinet bracing + standing-wave + CSD optimization succeeds");

    assert!(res.winner.volume_loss_fraction <= plan.max_volume_loss_fraction);
    assert!(
        res.peak_vibration_reduction_db > 0.0,
        "braced/thickened winner ({:.2} dB) must reduce rear-panel acceleration below unbraced baseline ({:.2} dB)",
        res.winner.peak_panel_accel_db,
        res.baseline.peak_panel_accel_db
    );
    assert!(
        res.winner.csd_slices.len() >= 2,
        "expected multiple CSD waterfall time slices"
    );
    assert_eq!(res.winner.csd_slices[0].1.len(), res.frequencies_hz.len());
}

#[test]
fn speaker_product_worker_cli_previews_and_runs_diy_studies_end_to_end() {
    use sonium_speaker_contract::geometry_preview::GeometryPreview;
    use sonium_speaker_contract::templates::{
        three_way_flared_port_floorstander, two_way_sealed_monitor,
    };

    let tmp = std::env::temp_dir().join(format!(
        "sonium_diy_product_cli_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock valid")
            .as_nanos()
    ));
    std::fs::create_dir_all(&tmp).expect("create temp dir");
    let jobs_root = tmp.join("jobs");

    for (idx, (doc, study_id)) in [
        (two_way_vented_waveguide(), "crossover-optimisation"),
        (two_way_sealed_monitor(), "waveguide-optimisation"),
        (three_way_flared_port_floorstander(), "crossover-optimisation"),
    ]
    .into_iter()
    .enumerate()
    {
        let p = tmp.join(format!("starter_{idx}.json"));
        std::fs::write(&p, serde_json::to_string_pretty(&doc).expect("serialize"))
            .expect("write starter");
        let preview_out = std::process::Command::new(env!("CARGO_BIN_EXE_speaker-product-worker"))
            .arg("--jobs-root")
            .arg(&jobs_root)
            .arg("preview")
            .arg("--project")
            .arg(&p)
            .arg("--study")
            .arg(study_id)
            .output()
            .expect("spawn speaker-product-worker preview");
        assert!(
            preview_out.status.success(),
            "preview failed for starter {idx}: stderr={}",
            String::from_utf8_lossy(&preview_out.stderr)
        );
        let preview: GeometryPreview =
            serde_json::from_slice(&preview_out.stdout).expect("valid GeometryPreview JSON");
        preview.inspect().expect("GeometryPreview passes inspection");
        assert!(!preview.geometry.triangles.is_empty());
    }

    let project_path = tmp.join("starter_0.json");
    let run_out = std::process::Command::new(env!("CARGO_BIN_EXE_speaker-product-worker"))
        .arg("--jobs-root")
        .arg(&jobs_root)
        .arg("run")
        .arg("--project")
        .arg(&project_path)
        .arg("--study")
        .arg("cabinet-bracing")
        .output()
        .expect("spawn speaker-product-worker run");
    assert!(
        run_out.status.success(),
        "speaker-product-worker run failed: stdout={} stderr={}",
        String::from_utf8_lossy(&run_out.stdout),
        String::from_utf8_lossy(&run_out.stderr)
    );
    let list_out = std::process::Command::new(env!("CARGO_BIN_EXE_speaker-product-worker"))
        .arg("--jobs-root")
        .arg(&jobs_root)
        .arg("list")
        .output()
        .expect("list jobs");
    assert!(list_out.status.success());
    let list_str = String::from_utf8_lossy(&list_out.stdout);
    assert!(
        list_str.contains("completed") && list_str.contains("cabinet-bracing"),
        "expected completed cabinet-bracing job in list: {list_str}"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}
