//! Workbench adapter checks against actual network states and original studies.

// Rust guideline compliant 2026-10-09
use sonium_sim_speaker_modeling::{driver_lab, dual_coil};
use sonium_speaker_contract::lab::ResultData;

fn project() -> sonium_speaker_contract::lab::Project {
    sonium_speaker_contract::driver_lab::workbench_catalog().project(3)
}

#[test]
fn lab_envelope_retains_both_wirings_complete_states_and_honest_provenance() {
    let project = project();
    let result = driver_lab::execute(&project).unwrap();
    result.validate().unwrap();
    assert_eq!(result.project, project);
    assert_eq!(result.frames.len(), 8);
    assert_eq!(result.curves.len(), 7);
    assert!(result.provenance.contains("ASSUMED"));
    assert!(result.provenance.contains("not predicted cooling"));
    let assembly: dual_coil::DualCoilAssembly =
        serde_json::from_value(result.diagnostics["assembly"].clone()).unwrap();
    for (index, sample) in result.diagnostics["samples"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let selected: dual_coil::Response =
            serde_json::from_value(sample["selected"].clone()).unwrap();
        let opposite: dual_coil::Response =
            serde_json::from_value(sample["opposite_wiring"].clone()).unwrap();
        assert!(selected.velocity_m_per_s.norm() > 0.0);
        assert_eq!(opposite.velocity_m_per_s.norm(), 0.0);
        assert!(opposite.coil_joule_power_w.iter().all(|p| *p > 0.0));
        assert_eq!(
            result.curves[0].series[0].values[index],
            selected.velocity_m_per_s.norm()
        );
        assert_eq!(
            result.curves[2].series[2].values[index],
            opposite.coil_joule_power_w[0]
        );
        assert!(
            result.surfaces[0].scalar_frames[index]
                .iter()
                .all(|v| *v == selected.displacement_m.norm())
        );
        let expected = assembly
            .solve(
                selected.frequency_hz,
                selected.terminal_voltage_v,
                serde_json::from_value(sample["external_mechanical_impedance"].clone()).unwrap(),
                dual_coil::Connection::Series(dual_coil::Polarity::Forward),
            )
            .unwrap();
        assert_eq!(selected, expected);
    }
    let encoded = serde_json::to_string(&result).unwrap();
    serde_json::from_str::<ResultData>(&encoded)
        .unwrap()
        .validate()
        .unwrap();
}

#[test]
fn hot_parallel_currents_differ_and_transaction_inputs_change_the_physics() {
    let mut p = project();
    p.parameters.insert("connection".into(), "parallel".into());
    p.parameters
        .insert("coil2_temperature".into(), "160".into());
    let hot = driver_lab::execute(&p).unwrap();
    for sample in hot.diagnostics["samples"].as_array().unwrap() {
        let state: dual_coil::Response =
            serde_json::from_value(sample["selected"].clone()).unwrap();
        assert!((state.coil_current_a[0].norm() - state.coil_current_a[1].norm()).abs() > 1e-6);
        assert!(state.power_balance_residual_w.abs() < 1e-10);
    }
    p.parameters.insert("polarity".into(), "reversed".into());
    let reversed = driver_lab::execute(&p).unwrap();
    for (before, after) in hot.diagnostics["samples"]
        .as_array()
        .unwrap()
        .iter()
        .zip(reversed.diagnostics["samples"].as_array().unwrap())
    {
        assert_eq!(before["opposite_wiring"], after["selected"]);
        assert_eq!(before["selected"], after["opposite_wiring"]);
    }
    for index in 0..3 {
        driver_lab::execute(&sonium_speaker_contract::driver_lab::catalog().project(index))
            .unwrap()
            .validate()
            .unwrap();
    }
}
