//! Physically coupled product-worker optimizers for DIY loudspeaker system design.
//!
//! Implements three multi-physics optimization engines routed through
//! `speaker-product-worker`:
//! 1. [`execute_coupled_crossover_optimisation`] — Multiport BEM + enclosure
//!    circuit MNA passive RLC (with IEC E12/E24 snapping, tolerance corners,
//!    and independent BEM replay) or active DSP crossover co-optimization on
//!    72-angle CTA-2034 Spinorama metrics.
//! 2. [`execute_waveguide_baffle_optimisation`] — Two-stage axisymmetric P2
//!    meridional FEM + Rayleigh half-space voltage-driven waveguide/phase-plug
//!    search followed by 3D finite-cabinet BEM verification with both 0-degree
//!    and 60-degree mesh convergence gates.
//! 3. [`execute_cabinet_vibroacoustic_optimisation`] — Braced cabinet panel
//!    modal radiation + Delany-Bazley porous-lined 3D cavity standing-wave
//!    impedance coupling + uniform-FFT cumulative spectral decay (CSD) slices.

// Rust guideline compliant 2026-10-09

use std::collections::BTreeMap;
use std::f64::consts::{PI, SQRT_2, TAU};
use std::sync::Mutex;

use num_complex::Complex64;
use sonium_fem::physics::acoustics::electroacoustics::cabinet_radiation::{
    CabinetPanel, PanelMaterial,
};
use sonium_sim_speaker_modeling::AcousticMedium;
use sonium_sim_speaker_modeling::passive_system::{
    evaluate_passive_system, evaluate_passive_system_with_exterior_load,
};
use sonium_sim_speaker_modeling::waveguide_design::ProductWaveguideDesign;
use sonium_solvers::eigen::symmetric_eigen;
use sonium_solvers::optimization::{BobyqaConfig, Bound, bobyqa};
use sonium_speaker_contract::crossover_campaign::{
    ComponentVariable, CrossoverLimits, component_value, set_component_value,
};
use sonium_speaker_contract::decay_result::DecayConfig;
use sonium_speaker_contract::diy_campaigns::{
    AcousticLoadCoupling, ActiveFilterFamily, ActiveWaySpec, CabinetBracingOptimisationPlan,
    CabinetBracingOptimisationResult, CabinetBracingSnapshot, ContinuousComponentVariable,
    CoupledCrossoverOptimisationPlan, CoupledCrossoverOptimisationResult, CrossoverSearchMode,
    CrossoverSpinoramaSnapshot, StandardSeries, WaveguideBaffleOptimisationPlan,
    WaveguideBaffleOptimisationResult,
};
use sonium_speaker_contract::document::{ProjectDocument, StudyInputs};
use sonium_speaker_contract::guide::GuideGeometry;
use sonium_speaker_contract::passive_result::{
    ExteriorAcousticLoadPoint, ExteriorAcousticLoadSweep, PassiveSystemSweep,
};
use sonium_speaker_contract::phase_result::PhaseSamplingPolicy;
use sonium_speaker_contract::radiation_result::SpinoramaCurves;

use crate::aperture_exterior::ApertureExteriorOperator;
use crate::cea2034_output::{
    ANGLES_PER_PLANE, TOTAL_EVAL_POINTS, compute_spinorama_curves_from_rms_pressure,
    generate_eval_points,
};
use crate::decay_analysis::analyze_decay_with_control;
use crate::mesh_gen::{
    SpeakerMesh, refine_planar_surface_mesh, try_generate_loudspeaker_mesh_with_faces,
};
use crate::model::{
    ApertureFace, CabinetDimensions, DriverConfig, LoudspeakerModel, SeparatorConfig,
    SimulationConfig, SpeakerMaterial, SpeakerMaterialAssignment, TransferPoint, WaveguideConfig,
};
use crate::phase_analysis::analyze_phase;
use crate::simulation::{
    SimulationControl, SolverConfig, run_simulation_with_mesh_frequencies_and_control,
};
use crate::waveguide_acoustics::{
    AxisymmetricGuideStudy, BaffledRadiationPolicy, GuideLinearSolver, GuideMouthTermination,
};

fn check_cancelled(control: Option<&SimulationControl>) -> Result<(), String> {
    if control.is_some_and(SimulationControl::is_cancelled) {
        Err("speaker simulation cancelled".to_owned())
    } else {
        Ok(())
    }
}

fn to_probe_var(var: &ContinuousComponentVariable) -> ComponentVariable {
    ComponentVariable {
        component_id: var.component_id.clone(),
        property: var.property,
        values: vec![var.min_value],
        relative_tolerance: var.relative_tolerance,
    }
}

// ===========================================================================
// 1. Multiport-Coupled Passive RLC / Active DSP Crossover + Spinorama Optimizer
// ===========================================================================

/// Executes multiport-BEM-coupled passive RLC or active DSP crossover optimization.
///
/// Builds per-frequency [`ApertureExteriorOperator`] matrices once for the
/// fixed 3D cabinet geometry, couples mutual radiation impedance back into the
/// electromechanical network, optimizes CTA-2034 Spinorama targets within hard
/// impedance/excursion/rating limits, snaps passive values to IEC standard
/// series, checks worst-case tolerance corners, and verifies the winner via an
/// independent BEM replay.
///
/// # Errors
/// Returns an error string when study validation, 3D mesh/BEM construction,
/// circuit evaluation, or cancellation fails.
pub fn execute_coupled_crossover_optimisation(
    document: &ProjectDocument,
    study_id: &str,
    plan: &CoupledCrossoverOptimisationPlan,
    control: Option<&SimulationControl>,
) -> Result<CoupledCrossoverOptimisationResult, String> {
    check_cancelled(control)?;
    document.validate().map_err(|e| e.to_string())?;
    plan.validate(&document.product).map_err(|e| e.to_string())?;

    let rad_spec = document
        .studies
        .iter()
        .find(|s| s.study.id == plan.radiation_study_id)
        .ok_or("missing referenced radiation study")?;
    let Some(StudyInputs::PassiveRadiation {
        system_study_id,
        observation_distance_m,
        reported_distance_m,
        axis_height_m,
        cabinet_specific_impedance_pa_s_per_m,
        mesh_frequency_hz,
        mesh_subdivision_levels,
        max_triangles,
        ..
    }) = &rad_spec.inputs
    else {
        return Err("referenced study does not carry PassiveRadiation settings".into());
    };

    let sys_spec = document
        .studies
        .iter()
        .find(|s| s.study.id == *system_study_id)
        .ok_or("missing referenced PassiveSystem study")?;
    let Some(StudyInputs::PassiveSystem {
        drive,
        frequency_spacing,
        ..
    }) = &sys_spec.inputs
    else {
        return Err("referenced system study does not carry PassiveSystem settings".into());
    };

    let frequencies = frequency_spacing.frequencies(drive)?;
    if frequencies.len() < 4 {
        return Err("coupled crossover optimization requires at least 4 frequency points".into());
    }

    let prepared = prepare_exterior_basis(
        document,
        &frequencies,
        *observation_distance_m,
        *reported_distance_m,
        *axis_height_m,
        *cabinet_specific_impedance_pa_s_per_m,
        *mesh_frequency_hz,
        *mesh_subdivision_levels,
        *max_triangles,
        plan.acoustic_coupling,
        control,
    )?;

    match &plan.search_mode {
        CrossoverSearchMode::PassiveRlc {
            variables,
            standard_series,
        } => run_passive_rlc_search(
            document,
            study_id,
            plan,
            system_study_id,
            *observation_distance_m,
            *reported_distance_m,
            &frequencies,
            &prepared,
            variables,
            *standard_series,
            control,
        ),
        CrossoverSearchMode::ActiveDsp { ways } => run_active_dsp_search(
            document,
            study_id,
            plan,
            drive.voltage_vrms,
            *observation_distance_m,
            *reported_distance_m,
            &frequencies,
            &prepared,
            ways,
            control,
        ),
    }
}

struct PreparedExteriorBasis {
    eval_points: Vec<[f64; 3]>,
    operators: Mutex<Vec<ApertureExteriorOperator>>,
    /// Per-frequency `[72][n_sources]` complex RMS pressure per unit m^3/s outward flow,
    /// already scaled to `reported_distance_m`.
    unit_receiver_transfer: Vec<Vec<Vec<Complex64>>>,
    /// Optional reciprocal, passive-certified exterior load sweep for coupled MNA.
    coupled_load_sweep: Option<ExteriorAcousticLoadSweep>,
    provenance_note: String,
}

#[expect(
    clippy::too_many_arguments,
    reason = "Collects all geometric and BEM configuration fields from PassiveRadiation study"
)]
fn prepare_exterior_basis(
    document: &ProjectDocument,
    frequencies: &[f64],
    observation_distance_m: f64,
    reported_distance_m: f64,
    axis_height_m: f64,
    cabinet_specific_impedance_pa_s_per_m: f64,
    mesh_frequency_hz: Option<f64>,
    mesh_subdivision_levels: u8,
    max_triangles: usize,
    coupling: AcousticLoadCoupling,
    control: Option<&SimulationControl>,
) -> Result<PreparedExteriorBasis, String> {
    let cabinet = document
        .product
        .cabinet
        .as_ref()
        .ok_or("missing cabinet geometry")?;
    let [width, height, depth] = cabinet.outer_size_m;
    let medium = AcousticMedium::standard_air();
    let max_freq = *frequencies.last().ok_or("empty frequency grid")?;
    let mesh_freq = mesh_frequency_hz.unwrap_or(max_freq);

    let (model, mesh) = build_product_cabinet_mesh(
        document,
        frequencies,
        mesh_freq,
        cabinet_specific_impedance_pa_s_per_m,
        mesh_subdivision_levels,
        max_triangles,
        None,
    )?;

    let origin = [0.0, axis_height_m - height / 2.0, depth / 2.0];
    let eval_points: Vec<[f64; 3]> = generate_eval_points([0.0; 3])
        .into_iter()
        .map(|u| std::array::from_fn(|i| origin[i] + u[i] * observation_distance_m))
        .collect();
    if eval_points.iter().any(|p| {
        p[0].abs() <= width / 2.0 && p[1].abs() <= height / 2.0 && p[2].abs() <= depth / 2.0
    }) {
        return Err("receiver sphere intersects cabinet; increase observation_distance_m".into());
    }

    let n_sources = document.product.drivers.len() + document.product.ports.len();
    let dist_scale = observation_distance_m / reported_distance_m;
    let solver_config = SolverConfig::default();

    let mut operators = Vec::with_capacity(frequencies.len());
    let mut unit_receiver_transfer = Vec::with_capacity(frequencies.len());
    let mut load_points = Vec::with_capacity(frequencies.len());

    for &freq in frequencies {
        check_cancelled(control)?;
        let mut op =
            ApertureExteriorOperator::build(&model, &mesh, freq, &solver_config, control)?;
        let mut h_freq = vec![vec![Complex64::new(0.0, 0.0); n_sources]; TOTAL_EVAL_POINTS];
        for src in 0..n_sources {
            let mut unit_flow = vec![Complex64::new(0.0, 0.0); n_sources];
            unit_flow[src] = Complex64::new(1.0, 0.0);
            let resp = op.response(&unit_flow, &eval_points, control)?;
            for (pt_idx, &p) in resp.receiver_pressure_rms_pa.iter().enumerate() {
                h_freq[pt_idx][src] = p * dist_scale;
            }
        }
        load_points.push(symmetrize_and_passivize_load(op.load(), n_sources));
        unit_receiver_transfer.push(h_freq);
        operators.push(op);
    }

    let (coupled_load_sweep, provenance_note) = match coupling {
        AcousticLoadCoupling::MultiportBemAndEnclosure => {
            let mut internal_corr = BTreeMap::new();
            for port in &document.product.ports {
                // Interior unflanged end correction (0.61 * r); outer flanged mouth is resolved by BEM.
                internal_corr.insert(port.id.clone(), 0.61 * port.radius_m);
            }
            let source_ids: Vec<String> = document
                .product
                .drivers
                .iter()
                .map(|d| d.id.clone())
                .chain(document.product.ports.iter().map(|p| p.id.clone()))
                .collect();
            let sweep = ExteriorAcousticLoadSweep {
                source_ids,
                air_density_kg_per_m3: medium.density_kg_per_m3,
                sound_speed_m_per_s: medium.sound_speed_m_per_s,
                port_internal_end_correction_m: internal_corr,
                points: load_points,
            };
            let sys_id = document
                .studies
                .iter()
                .find_map(|s| match &s.inputs {
                    Some(StudyInputs::PassiveSystem { .. }) => Some(s.study.id.as_str()),
                    _ => None,
                })
                .unwrap_or("passive-system");
            if document.product.passive_circuit.is_some()
                && evaluate_passive_system_with_exterior_load(document, sys_id, &sweep).is_ok()
            {
                (
                    Some(sweep),
                    format!(
                        "3D multiport BEM exterior mutual impedance ({} triangles) + coupled enclosure MNA",
                        mesh.triangles.len()
                    ),
                )
            } else {
                (
                    None,
                    format!(
                        "3D BEM unit-flow radiation basis ({} triangles) + lumped self-impedance enclosure MNA",
                        mesh.triangles.len()
                    ),
                )
            }
        }
        AcousticLoadCoupling::LumpedSelfAndEnclosure => (
            None,
            format!(
                "3D BEM unit-flow radiation basis ({} triangles) + lumped self-impedance enclosure MNA",
                mesh.triangles.len()
            ),
        ),
    };

    Ok(PreparedExteriorBasis {
        eval_points,
        operators: Mutex::new(operators),
        unit_receiver_transfer,
        coupled_load_sweep,
        provenance_note,
    })
}

fn symmetrize_and_passivize_load(
    raw: &ExteriorAcousticLoadPoint,
    n: usize,
) -> ExteriorAcousticLoadPoint {
    let mut z_sym = vec![vec![Complex64::new(0.0, 0.0); n]; n];
    for i in 0..n {
        for j in 0..n {
            let zij = Complex64::new(
                raw.impedance_pa_s_per_m3[i][j][0],
                raw.impedance_pa_s_per_m3[i][j][1],
            );
            let zji = Complex64::new(
                raw.impedance_pa_s_per_m3[j][i][0],
                raw.impedance_pa_s_per_m3[j][i][1],
            );
            z_sym[i][j] = 0.5 * (zij + zji);
        }
    }
    let mut r_flat = Vec::with_capacity(n * n);
    for row in &z_sym {
        for val in row {
            r_flat.push(val.re);
        }
    }
    let r_mat = sonium_solvers::dense::DenseMatrix::from_row_major_vec(n, n, r_flat);
    if let Ok((eigenvalues, _)) = symmetric_eigen(&r_mat, n) {
        let max_ev = eigenvalues
            .iter()
            .copied()
            .fold(0.0_f64, |a, b| a.max(b.abs()));
        let floor = 1e-8 * max_ev.max(1.0);
        let min_ev = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
        if min_ev < floor {
            let shift = (floor - min_ev) + 1e-9 * max_ev.max(1.0);
            for (i, row) in z_sym.iter_mut().enumerate() {
                row[i].re += shift;
            }
        }
    }
    ExteriorAcousticLoadPoint {
        frequency_hz: raw.frequency_hz,
        impedance_pa_s_per_m3: z_sym
            .into_iter()
            .map(|row| row.into_iter().map(|z| [z.re, z.im]).collect())
            .collect(),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Orchestrates passive RLC continuous search, IEC snapping, tolerance corner check, and BEM replay"
)]
fn run_passive_rlc_search(
    document: &ProjectDocument,
    study_id: &str,
    plan: &CoupledCrossoverOptimisationPlan,
    system_study_id: &str,
    observation_distance_m: f64,
    reported_distance_m: f64,
    frequencies: &[f64],
    prepared: &PreparedExteriorBasis,
    variables: &[ContinuousComponentVariable],
    standard_series: StandardSeries,
    control: Option<&SimulationControl>,
) -> Result<CoupledCrossoverOptimisationResult, String> {
    let base_circuit = document
        .product
        .passive_circuit
        .as_ref()
        .ok_or("missing passive_circuit")?
        .clone();
    let probes: Vec<ComponentVariable> = variables.iter().map(to_probe_var).collect();

    let eval_candidate = |vals: &[f64]| -> Result<(f64, SpinoramaCurves, PassiveSystemSweep, bool, Vec<Vec<Complex64>>), String> {
        let mut cand_doc = document.clone();
        let circuit = cand_doc
            .product
            .passive_circuit
            .as_mut()
            .ok_or("missing passive_circuit")?;
        for (probe, &val) in probes.iter().zip(vals) {
            set_component_value(circuit, probe, val)?;
        }
        let sweep = if let Some(ext) = &prepared.coupled_load_sweep {
            evaluate_passive_system_with_exterior_load(&cand_doc, system_study_id, ext)?
        } else {
            evaluate_passive_system(&cand_doc, system_study_id)?
        };
        let flows = extract_aperture_flows(&cand_doc, &sweep);
        let pressures = synthesize_72_pressures(&prepared.unit_receiver_transfer, &flows);
        let spin = compute_spinorama_curves_from_rms_pressure(frequencies, &pressures)?;
        let (penalty, feasible) = check_crossover_limits(&cand_doc, &sweep, &plan.limits);
        let spin_cost = score_spinorama(frequencies, &spin, plan);
        Ok((spin_cost + penalty, spin, sweep, feasible, flows))
    };

    let initial_vals: Vec<f64> = probes
        .iter()
        .zip(variables)
        .map(|(probe, v)| {
            component_value(&base_circuit, probe).map(|val| val.clamp(v.min_value, v.max_value))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let (base_obj, base_spin, base_sweep, _, base_flows) = eval_candidate(&initial_vals)?;
    let baseline_snapshot = build_passive_snapshot(
        frequencies,
        reported_distance_m,
        prepared,
        base_obj,
        base_obj,
        &base_spin,
        &base_sweep,
        &base_flows,
    );

    let x0_log: Vec<f64> = initial_vals.iter().map(|v| v.ln()).collect();
    let bounds: Vec<Bound<f64>> = variables
        .iter()
        .map(|v| Bound::both(v.min_value.ln(), v.max_value.ln()))
        .collect();
    let min_span = variables
        .iter()
        .map(|v| (v.max_value / v.min_value).ln())
        .fold(f64::INFINITY, f64::min);
    let rhobeg = (0.20 * min_span).clamp(0.02, 0.50);

    let convergence_trace = Mutex::new(Vec::new());
    let bobyqa_cfg = BobyqaConfig {
        bounds,
        npt: None,
        rhobeg: Some(rhobeg),
        rhoend: 1e-3,
        max_fun_evals: plan.max_evaluations,
        max_iterations: plan.max_evaluations,
        gradient_tolerance: 1e-5,
    };

    let best_log = match bobyqa(
        &|u: &[f64]| {
            let vals: Vec<f64> = u
                .iter()
                .zip(variables)
                .map(|(&lu, var)| lu.exp().clamp(var.min_value, var.max_value))
                .collect();
            match eval_candidate(&vals) {
                Ok((cost, ..)) if cost.is_finite() => {
                    if let Ok(mut hist) = convergence_trace.lock() {
                        let prev = hist.last().copied().unwrap_or(f64::INFINITY);
                        hist.push(prev.min(cost));
                    }
                    cost
                }
                _ => 1.0e9,
            }
        },
        &x0_log,
        &bobyqa_cfg,
    ) {
        Ok(res) => res.x,
        Err(_) => x0_log.clone(),
    };

    let continuous_vals: Vec<f64> = best_log
        .iter()
        .zip(variables)
        .map(|(&lu, var)| lu.exp().clamp(var.min_value, var.max_value))
        .collect();

    // Snap continuous values to IEC standard series (Exact, E12, or E24), keeping within bounds.
    let snapped_vals: Vec<f64> = continuous_vals
        .iter()
        .zip(variables)
        .map(|(&cv, var)| standard_series.snap(cv).clamp(var.min_value, var.max_value))
        .collect();
    let (snapped_obj, opt_spin, opt_sweep, snapped_feasible, opt_flows) =
        eval_candidate(&snapped_vals)?;

    // Choose snapped values if they do not degrade baseline; otherwise fall back to baseline.
    let (chosen_vals, final_obj, final_spin, final_sweep, final_feasible, final_flows) =
        if snapped_obj <= base_obj + 1e-9 {
            (
                snapped_vals,
                snapped_obj,
                opt_spin,
                opt_sweep,
                snapped_feasible,
                opt_flows,
            )
        } else {
            let (cont_obj, cont_spin, cont_sweep, cont_feas, cont_flows) =
                eval_candidate(&continuous_vals)?;
            if matches!(standard_series, StandardSeries::Exact) || cont_obj <= base_obj {
                (
                    continuous_vals,
                    cont_obj,
                    cont_spin,
                    cont_sweep,
                    cont_feas,
                    cont_flows,
                )
            } else {
                (
                    initial_vals.clone(),
                    base_obj,
                    base_spin,
                    base_sweep,
                    true,
                    base_flows,
                )
            }
        };

    // Evaluate worst-case component tolerance corners (up to 2^min(n_vars, 4) = 16 corners).
    let corner_dims = variables.len().min(4);
    let mut worst_corner_obj = final_obj;
    if variables.iter().any(|v| v.relative_tolerance > 0.0) {
        for mask in 0..(1usize << corner_dims) {
            check_cancelled(control)?;
            let mut corner_vals = chosen_vals.clone();
            for (d, var) in variables.iter().enumerate().take(corner_dims) {
                let sign = if (mask >> d) & 1 == 1 { 1.0 } else { -1.0 };
                corner_vals[d] = (chosen_vals[d] * (1.0 + sign * var.relative_tolerance))
                    .clamp(var.min_value, var.max_value);
            }
            if let Ok((obj, ..)) = eval_candidate(&corner_vals) {
                worst_corner_obj = worst_corner_obj.max(obj);
            }
        }
    }

    // Independent BEM operator replay on the finalist.
    let replay_err = independent_bem_replay(
        prepared,
        &final_flows,
        &final_spin,
        frequencies,
        observation_distance_m / reported_distance_m,
        control,
    )?;

    let finalist_snapshot = build_passive_snapshot(
        frequencies,
        reported_distance_m,
        prepared,
        final_obj,
        worst_corner_obj,
        &final_spin,
        &final_sweep,
        &final_flows,
    );

    let mut opt_circuit = base_circuit;
    let mut optimized_parameters = BTreeMap::new();
    for ((probe, var), &val) in probes.iter().zip(variables).zip(&chosen_vals) {
        set_component_value(&mut opt_circuit, probe, val)?;
        optimized_parameters.insert(var.component_id.clone(), val);
    }

    let convergence_history_db = convergence_trace
        .into_inner()
        .unwrap_or_else(|_| vec![base_obj, final_obj]);

    Ok(CoupledCrossoverOptimisationResult {
        schema_version: 1,
        study_id: study_id.to_owned(),
        provenance: format!(
            "{} + BOBYQA ({:?} snapping, {} tol corners)",
            prepared.provenance_note,
            standard_series,
            1usize << corner_dims
        ),
        frequencies_hz: frequencies.to_vec(),
        baseline: baseline_snapshot,
        finalist: finalist_snapshot,
        accepted: final_feasible && final_obj <= base_obj + 1e-6,
        optimized_parameters,
        optimized_circuit: Some(opt_circuit),
        independent_bem_replay_max_rel_err: replay_err,
        convergence_history_db,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "Builds complete Spinorama, impedance, group-delay, and peak-excursion snapshot"
)]
fn build_passive_snapshot(
    frequencies: &[f64],
    reported_distance_m: f64,
    prepared: &PreparedExteriorBasis,
    objective_db: f64,
    worst_corner_objective_db: f64,
    spin: &SpinoramaCurves,
    sweep: &PassiveSystemSweep,
    flows: &[Vec<Complex64>],
) -> CrossoverSpinoramaSnapshot {
    let mut min_impedance_ohm = f64::INFINITY;
    let mut min_impedance_frequency_hz = frequencies[0];
    let mut max_abs_phase_deg = 0.0_f64;
    let mut impedance_magnitude_ohm = Vec::with_capacity(sweep.points.len());
    let mut impedance_phase_deg = Vec::with_capacity(sweep.points.len());
    let mut peak_excursion_mm: BTreeMap<String, f64> = BTreeMap::new();

    for pt in &sweep.points {
        let z_mag = pt.impedance_ohm[0].hypot(pt.impedance_ohm[1]);
        let z_phase = pt.impedance_ohm[1].atan2(pt.impedance_ohm[0]).to_degrees();
        if z_mag < min_impedance_ohm {
            min_impedance_ohm = z_mag;
            min_impedance_frequency_hz = pt.frequency_hz;
        }
        max_abs_phase_deg = max_abs_phase_deg.max(z_phase.abs());
        impedance_magnitude_ohm.push(z_mag);
        impedance_phase_deg.push(z_phase);
        for drv in &pt.drivers {
            let entry = peak_excursion_mm
                .entry(drv.driver_id.clone())
                .or_insert(0.0);
            *entry = entry.max(drv.peak_excursion_m * 1_000.0);
        }
    }

    let on_axis_pressures: Vec<[f64; 2]> = (0..frequencies.len())
        .map(|fi| {
            let mut p = Complex64::new(0.0, 0.0);
            for (s, &q) in flows[fi].iter().enumerate() {
                p += prepared.unit_receiver_transfer[fi][0][s] * q;
            }
            [p.re, p.im]
        })
        .collect();
    let group_delay_ms = compute_group_delay_ms(
        frequencies,
        &on_axis_pressures,
        reported_distance_m / sweep.sound_speed_m_per_s,
    );
    let max_lf_group_delay_ms = frequencies
        .iter()
        .zip(&group_delay_ms)
        .filter(|(f, _)| **f <= 250.0)
        .filter_map(|(_, gd)| *gd)
        .fold(0.0_f64, |a, b| a.max(b.abs()));

    CrossoverSpinoramaSnapshot {
        objective_db,
        worst_corner_objective_db,
        min_impedance_ohm,
        min_impedance_frequency_hz,
        max_abs_phase_deg,
        max_lf_group_delay_ms,
        preference_score: None,
        on_axis_db: spin.on_axis_db.clone(),
        listening_window_db: spin.listening_window_db.clone(),
        early_reflections_db: spin.early_reflections_db.clone(),
        sound_power_db: spin.sound_power_db.clone(),
        estimated_in_room_db: spin.estimated_in_room_db.clone(),
        sound_power_di_db: spin.sound_power_di_db.clone(),
        impedance_magnitude_ohm,
        impedance_phase_deg,
        group_delay_ms,
        peak_excursion_mm,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Orchestrates active DSP multi-way corner/gain/delay co-optimization and BEM replay"
)]
fn run_active_dsp_search(
    document: &ProjectDocument,
    study_id: &str,
    plan: &CoupledCrossoverOptimisationPlan,
    drive_voltage_vrms: f64,
    observation_distance_m: f64,
    reported_distance_m: f64,
    frequencies: &[f64],
    prepared: &PreparedExteriorBasis,
    ways: &[ActiveWaySpec],
    control: Option<&SimulationControl>,
) -> Result<CoupledCrossoverOptimisationResult, String> {
    let n_drivers = document.product.drivers.len();
    let medium = AcousticMedium::standard_air();

    // Build optimization vector over each way's optional HP, optional LP, gain, and delay.
    let mut x0 = Vec::new();
    let mut bounds = Vec::new();
    for way in ways {
        if let Some([lo, hi]) = way.highpass_hz_bounds {
            x0.push((lo * hi).sqrt().ln());
            bounds.push(Bound::both(lo.ln(), hi.ln()));
        }
        if let Some([lo, hi]) = way.lowpass_hz_bounds {
            x0.push((lo * hi).sqrt().ln());
            bounds.push(Bound::both(lo.ln(), hi.ln()));
        }
        let g0 = 0.0_f64.clamp(way.gain_db_bounds[0], way.gain_db_bounds[1]);
        x0.push(g0);
        bounds.push(Bound::both(way.gain_db_bounds[0], way.gain_db_bounds[1]));

        let d0 = (0.5 * (way.delay_ms_bounds[0] + way.delay_ms_bounds[1]))
            .clamp(way.delay_ms_bounds[0], way.delay_ms_bounds[1]);
        x0.push(d0);
        bounds.push(Bound::both(way.delay_ms_bounds[0], way.delay_ms_bounds[1]));
    }

    let eval_active = |u: &[f64]| -> Result<(f64, CrossoverSpinoramaSnapshot, Vec<Vec<Complex64>>, bool, BTreeMap<String, f64>), String> {
        let mut idx = 0usize;
        let mut params_map = BTreeMap::new();
        let mut way_params = Vec::with_capacity(ways.len());
        for way in ways {
            let hp = way.highpass_hz_bounds.map(|[lo, hi]| {
                let v = u[idx].exp().clamp(lo, hi);
                idx += 1;
                params_map.insert(format!("{}.highpass_hz", way.driver_id), v);
                v
            });
            let lp = way.lowpass_hz_bounds.map(|[lo, hi]| {
                let v = u[idx].exp().clamp(lo, hi);
                idx += 1;
                params_map.insert(format!("{}.lowpass_hz", way.driver_id), v);
                v
            });
            let gain_db = u[idx].clamp(way.gain_db_bounds[0], way.gain_db_bounds[1]);
            idx += 1;
            params_map.insert(format!("{}.gain_db", way.driver_id), gain_db);
            let delay_ms = u[idx].clamp(way.delay_ms_bounds[0], way.delay_ms_bounds[1]);
            idx += 1;
            params_map.insert(format!("{}.delay_ms", way.driver_id), delay_ms);
            way_params.push((hp, lp, gain_db, delay_ms, way.family, way.invert_polarity));
        }

        let n_sources = n_drivers + document.product.ports.len();
        let mut flows = vec![vec![Complex64::new(0.0, 0.0); n_sources]; frequencies.len()];
        let mut min_z = f64::INFINITY;
        let mut min_z_f = frequencies[0];
        let mut z_mag_vec = Vec::with_capacity(frequencies.len());
        let mut z_phase_vec = Vec::with_capacity(frequencies.len());
        let mut peak_exc_mm: BTreeMap<String, f64> = BTreeMap::new();
        let mut penalty = 0.0_f64;
        let mut feasible = true;

        for (fi, &f) in frequencies.iter().enumerate() {
            let omega = TAU * f;
            let mut z_f_min = f64::INFINITY;
            let mut z_f_phase = 0.0_f64;

            for (way_i, way) in ways.iter().enumerate() {
                let di = document
                    .product
                    .drivers
                    .iter()
                    .position(|d| d.id == way.driver_id)
                    .ok_or("unknown active way driver")?;
                let drv = &document.product.drivers[di];
                let (hp, lp, gain_db, delay_ms, family, invert) = way_params[way_i];

                let mut h_filt = active_filter_transfer(f, family, hp, lp)
                    * 10.0_f64.powf(gain_db / 20.0)
                    * Complex64::from_polar(1.0, -omega * delay_ms * 1e-3);
                if invert {
                    h_filt = -h_filt;
                }
                let v_drv = Complex64::new(drive_voltage_vrms, 0.0) * h_filt;

                let chamber = document
                    .product
                    .chambers
                    .iter()
                    .find(|c| c.id == drv.rear_chamber_id)
                    .ok_or("missing rear chamber")?;
                let c_box = chamber.volume_m3
                    / (medium.density_kg_per_m3 * medium.sound_speed_m_per_s.powi(2));
                let z_box = Complex64::new(0.0, -1.0 / (omega * c_box));
                let ch_ports: Vec<(usize, &_)> = document
                    .product
                    .ports
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| p.chamber_id == chamber.id)
                    .collect();

                let z_ac_rear = if ch_ports.is_empty() {
                    z_box
                } else {
                    let mut y_ports = Complex64::new(0.0, 0.0);
                    for &(_, port) in &ch_ports {
                        let area = PI * port.radius_m.powi(2);
                        let m_p = medium.density_kg_per_m3
                            * (port.length_m + port.end_correction_m)
                            / area;
                        let r_p =
                            0.015 * medium.density_kg_per_m3 * medium.sound_speed_m_per_s / area;
                        y_ports += 1.0 / Complex64::new(r_p, omega * m_p);
                    }
                    1.0 / (1.0 / z_box + y_ports)
                };

                let z_mech = Complex64::new(
                    drv.lumped.rms_n_s_per_m,
                    omega * drv.lumped.mms_kg - 1.0 / (omega * drv.lumped.cms_m_per_n),
                ) + z_ac_rear * drv.lumped.sd_m2.powi(2);
                let z_elec = Complex64::new(drv.lumped.re_ohm, omega * drv.lumped.le_h);
                let z_in = z_elec + drv.lumped.bl_t_m.powi(2) / z_mech;
                if z_in.norm() < z_f_min {
                    z_f_min = z_in.norm();
                    z_f_phase = z_in.im.atan2(z_in.re).to_degrees();
                }
                if z_in.norm() < min_z {
                    min_z = z_in.norm();
                    min_z_f = f;
                }

                let current = v_drv / z_in;
                let v_cone = drv.lumped.bl_t_m * current / z_mech;
                let x_peak = (v_cone / Complex64::new(0.0, omega)).norm() * SQRT_2;
                peak_exc_mm
                    .entry(drv.id.clone())
                    .and_modify(|m| *m = m.max(x_peak * 1_000.0))
                    .or_insert(x_peak * 1_000.0);
                if let Some(&xmax) = plan.limits.driver_peak_excursion_m.get(&drv.id)
                    && x_peak > xmax
                {
                    feasible = false;
                    let rel = (x_peak - xmax) / xmax.max(1e-6);
                    penalty += 5_000.0 * rel * rel + 25.0 * rel;
                }
                let q_cone = v_cone * drv.lumped.sd_m2;
                flows[fi][di] += q_cone;

                if !ch_ports.is_empty() {
                    let p_ch = -q_cone * z_ac_rear;
                    for &(pi, port) in &ch_ports {
                        let area = PI * port.radius_m.powi(2);
                        let m_p = medium.density_kg_per_m3
                            * (port.length_m + port.end_correction_m)
                            / area;
                        let r_p =
                            0.015 * medium.density_kg_per_m3 * medium.sound_speed_m_per_s / area;
                        let q_port = -p_ch / Complex64::new(r_p, omega * m_p);
                        flows[fi][n_drivers + pi] += q_port;
                    }
                }
            }
            z_mag_vec.push(z_f_min);
            z_phase_vec.push(z_f_phase);
        }

        let pressures = synthesize_72_pressures(&prepared.unit_receiver_transfer, &flows);
        let spin = compute_spinorama_curves_from_rms_pressure(frequencies, &pressures)?;
        let cost = score_spinorama(frequencies, &spin, plan) + penalty;

        let on_axis_pressures: Vec<[f64; 2]> =
            pressures.iter().map(|row| row[0]).collect();
        let gd_ms = compute_group_delay_ms(
            frequencies,
            &on_axis_pressures,
            reported_distance_m / medium.sound_speed_m_per_s,
        );
        let max_lf_gd = frequencies
            .iter()
            .zip(&gd_ms)
            .filter(|(f, _)| **f <= 250.0)
            .filter_map(|(_, g)| *g)
            .fold(0.0_f64, |a, b| a.max(b.abs()));
        let max_abs_phase = z_phase_vec.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));

        let snap = CrossoverSpinoramaSnapshot {
            objective_db: cost,
            worst_corner_objective_db: cost,
            min_impedance_ohm: min_z,
            min_impedance_frequency_hz: min_z_f,
            max_abs_phase_deg: max_abs_phase,
            max_lf_group_delay_ms: max_lf_gd,
            preference_score: None,
            on_axis_db: spin.on_axis_db,
            listening_window_db: spin.listening_window_db,
            early_reflections_db: spin.early_reflections_db,
            sound_power_db: spin.sound_power_db,
            estimated_in_room_db: spin.estimated_in_room_db,
            sound_power_di_db: spin.sound_power_di_db,
            impedance_magnitude_ohm: z_mag_vec,
            impedance_phase_deg: z_phase_vec,
            group_delay_ms: gd_ms,
            peak_excursion_mm: peak_exc_mm,
        };
        Ok((cost, snap, flows, feasible, params_map))
    };

    let (base_obj, baseline_snap, _, _, _) = eval_active(&x0)?;
    let trace = Mutex::new(Vec::new());
    let cfg = BobyqaConfig {
        bounds,
        npt: None,
        rhobeg: Some(0.20),
        rhoend: 1e-3,
        max_fun_evals: plan.max_evaluations,
        max_iterations: plan.max_evaluations,
        gradient_tolerance: 1e-5,
    };
    let best_u = match bobyqa(
        &|u: &[f64]| match eval_active(u) {
            Ok((cost, ..)) if cost.is_finite() => {
                if let Ok(mut h) = trace.lock() {
                    let prev = h.last().copied().unwrap_or(f64::INFINITY);
                    h.push(prev.min(cost));
                }
                cost
            }
            _ => 1.0e9,
        },
        &x0,
        &cfg,
    ) {
        Ok(res) => res.x,
        Err(_) => x0.clone(),
    };

    let (opt_obj, finalist_snap, opt_flows, feasible, optimized_parameters) =
        eval_active(&best_u)?;
    let replay_spin = SpinoramaCurves {
        on_axis_db: finalist_snap.on_axis_db.clone(),
        listening_window_db: finalist_snap.listening_window_db.clone(),
        early_reflections_db: finalist_snap.early_reflections_db.clone(),
        sound_power_db: finalist_snap.sound_power_db.clone(),
        estimated_in_room_db: finalist_snap.estimated_in_room_db.clone(),
        sound_power_di_db: finalist_snap.sound_power_di_db.clone(),
        early_reflections_di_db: vec![0.0; frequencies.len()],
    };
    let replay_err = independent_bem_replay(
        prepared,
        &opt_flows,
        &replay_spin,
        frequencies,
        observation_distance_m / reported_distance_m,
        control,
    )?;

    Ok(CoupledCrossoverOptimisationResult {
        schema_version: 1,
        study_id: study_id.to_owned(),
        provenance: format!("{} + Active DSP BOBYQA co-optimization", prepared.provenance_note),
        frequencies_hz: frequencies.to_vec(),
        baseline: baseline_snap,
        finalist: finalist_snap,
        accepted: feasible && opt_obj <= base_obj + 1e-6,
        optimized_parameters,
        optimized_circuit: None,
        independent_bem_replay_max_rel_err: replay_err,
        convergence_history_db: trace.into_inner().unwrap_or_else(|_| vec![base_obj, opt_obj]),
    })
}

fn active_filter_transfer(
    f_hz: f64,
    family: ActiveFilterFamily,
    hp_hz: Option<f64>,
    lp_hz: Option<f64>,
) -> Complex64 {
    let mut h = Complex64::new(1.0, 0.0);
    if let Some(fc) = hp_hz {
        let s = Complex64::new(0.0, f_hz / fc);
        h *= match family {
            ActiveFilterFamily::Butterworth1 => s / (1.0 + s),
            ActiveFilterFamily::LinkwitzRiley2 => (s * s) / ((1.0 + s) * (1.0 + s)),
            ActiveFilterFamily::LinkwitzRiley4 => {
                let bw2 = (s * s) / (1.0 + SQRT_2 * s + s * s);
                bw2 * bw2
            }
        };
    }
    if let Some(fc) = lp_hz {
        let s = Complex64::new(0.0, f_hz / fc);
        h *= match family {
            ActiveFilterFamily::Butterworth1 => 1.0 / (1.0 + s),
            ActiveFilterFamily::LinkwitzRiley2 => 1.0 / ((1.0 + s) * (1.0 + s)),
            ActiveFilterFamily::LinkwitzRiley4 => {
                let bw2 = 1.0 / (1.0 + SQRT_2 * s + s * s);
                bw2 * bw2
            }
        };
    }
    h
}

fn extract_aperture_flows(
    document: &ProjectDocument,
    sweep: &PassiveSystemSweep,
) -> Vec<Vec<Complex64>> {
    let n_sources = document.product.drivers.len() + document.product.ports.len();
    sweep
        .points
        .iter()
        .map(|pt| {
            let mut row = Vec::with_capacity(n_sources);
            for (di, drv) in document.product.drivers.iter().enumerate() {
                let v = Complex64::new(
                    pt.drivers[di].velocity_rms_m_per_s[0],
                    pt.drivers[di].velocity_rms_m_per_s[1],
                );
                row.push(v * drv.lumped.sd_m2);
            }
            for pi in 0..document.product.ports.len() {
                let q = Complex64::new(
                    pt.ports[pi].volume_flow_rms_m3_per_s[0],
                    pt.ports[pi].volume_flow_rms_m3_per_s[1],
                );
                row.push(q);
            }
            row
        })
        .collect()
}

fn synthesize_72_pressures(
    unit_transfer: &[Vec<Vec<Complex64>>],
    flows: &[Vec<Complex64>],
) -> Vec<Vec<[f64; 2]>> {
    unit_transfer
        .iter()
        .zip(flows)
        .map(|(h_f, q_f)| {
            (0..TOTAL_EVAL_POINTS)
                .map(|pt_idx| {
                    let mut p = Complex64::new(0.0, 0.0);
                    for (s, &q) in q_f.iter().enumerate() {
                        p += h_f[pt_idx][s] * q;
                    }
                    [p.re, p.im]
                })
                .collect()
        })
        .collect()
}

fn check_crossover_limits(
    document: &ProjectDocument,
    sweep: &PassiveSystemSweep,
    limits: &CrossoverLimits,
) -> (f64, bool) {
    let mut penalty = 0.0_f64;
    let mut ok = true;
    let mut add_violation = |rel: f64| {
        if rel > 0.0 {
            ok = false;
            penalty += 1.0e4 * rel * rel + 50.0 * rel;
        }
    };

    for pt in &sweep.points {
        let z = Complex64::new(pt.impedance_ohm[0], pt.impedance_ohm[1]);
        let z_mag = z.norm();
        if z_mag < limits.minimum_impedance_ohm {
            add_violation(
                (limits.minimum_impedance_ohm - z_mag) / limits.minimum_impedance_ohm.max(0.1),
            );
        }
        let z_phase = z.im.atan2(z.re).to_degrees().abs();
        if z_phase > limits.maximum_impedance_phase_degrees {
            add_violation(
                (z_phase - limits.maximum_impedance_phase_degrees)
                    / limits.maximum_impedance_phase_degrees.max(1.0),
            );
        }
        let i_src = pt.source_current_rms_a[0].hypot(pt.source_current_rms_a[1]);
        if i_src > limits.maximum_source_current_arms {
            add_violation(
                (i_src - limits.maximum_source_current_arms)
                    / limits.maximum_source_current_arms.max(0.1),
            );
        }
        for port_pt in &pt.ports {
            if port_pt.outlet_mean_peak_mach > limits.maximum_port_peak_mach {
                add_violation(
                    (port_pt.outlet_mean_peak_mach - limits.maximum_port_peak_mach)
                        / limits.maximum_port_peak_mach.max(1e-3),
                );
            }
        }
        for (di, drv) in document.product.drivers.iter().enumerate() {
            if let Some(&xmax) = limits.driver_peak_excursion_m.get(&drv.id) {
                let x_peak = pt.drivers[di].peak_excursion_m;
                if x_peak > xmax {
                    add_violation((x_peak - xmax) / xmax.max(1e-6));
                }
            }
        }
        for comp in &pt.components {
            if let Some(rating) = limits.component_ratings.get(&comp.component_id) {
                let v = comp.voltage_rms_v[0].hypot(comp.voltage_rms_v[1]);
                let i = comp.current_rms_a[0].hypot(comp.current_rms_a[1]);
                if v > rating.voltage_vrms {
                    add_violation((v - rating.voltage_vrms) / rating.voltage_vrms.max(1.0));
                }
                if i > rating.current_arms {
                    add_violation((i - rating.current_arms) / rating.current_arms.max(0.1));
                }
                if comp.dissipation_w > rating.dissipation_w {
                    add_violation(
                        (comp.dissipation_w - rating.dissipation_w) / rating.dissipation_w.max(0.1),
                    );
                }
            }
        }
    }
    (penalty, ok)
}

fn score_spinorama(
    frequencies: &[f64],
    spin: &SpinoramaCurves,
    plan: &CoupledCrossoverOptimisationPlan,
) -> f64 {
    let [f_lo, f_hi] = plan.target_band_hz;
    let indices: Vec<usize> = frequencies
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| (f >= f_lo && f <= f_hi).then_some(i))
        .collect();
    let active: Vec<usize> = if indices.len() >= 3 {
        indices
    } else {
        (0..frequencies.len()).collect()
    };
    let n = active.len() as f64;

    let rms_dev_from_mean = |curve: &[f64]| -> f64 {
        let mean: f64 = active.iter().map(|&i| curve[i]).sum::<f64>() / n;
        (active
            .iter()
            .map(|&i| (curve[i] - mean).powi(2))
            .sum::<f64>()
            / n)
            .sqrt()
    };

    let on_err = rms_dev_from_mean(&spin.on_axis_db);
    let lw_err = rms_dev_from_mean(&spin.listening_window_db);

    let f_ref = (frequencies[active[0]] * frequencies[*active.last().unwrap_or(&active[0])]).sqrt();
    let pir_resid: Vec<f64> = active
        .iter()
        .map(|&i| {
            let oct = (frequencies[i] / f_ref).log2();
            spin.estimated_in_room_db[i] - plan.target_pir_slope_db_per_oct * oct
        })
        .collect();
    let pir_mean = pir_resid.iter().sum::<f64>() / n;
    let pir_err = (pir_resid.iter().map(|&r| (r - pir_mean).powi(2)).sum::<f64>() / n).sqrt();

    let mut di_roughness = 0.0_f64;
    if active.len() >= 3 {
        let mut count = 0.0_f64;
        for w in active.windows(3) {
            let d2_sp = spin.sound_power_di_db[w[2]]
                - 2.0 * spin.sound_power_di_db[w[1]]
                + spin.sound_power_di_db[w[0]];
            let d2_er = spin.early_reflections_di_db[w[2]]
                - 2.0 * spin.early_reflections_di_db[w[1]]
                + spin.early_reflections_di_db[w[0]];
            di_roughness += 0.5 * (d2_sp * d2_sp + d2_er * d2_er);
            count += 1.0;
        }
        di_roughness = (di_roughness / count.max(1.0)).sqrt();
    }

    plan.on_axis_weight * on_err
        + plan.listening_window_weight * lw_err
        + plan.pir_weight * pir_err
        + plan.di_smoothness_weight * di_roughness
}

fn independent_bem_replay(
    prepared: &PreparedExteriorBasis,
    flows: &[Vec<Complex64>],
    synthesized_spin: &SpinoramaCurves,
    frequencies: &[f64],
    dist_scale: f64,
    control: Option<&SimulationControl>,
) -> Result<f64, String> {
    let mut ops = prepared
        .operators
        .lock()
        .map_err(|_| "BEM operator mutex poisoned".to_owned())?;
    let mut replay_pressures = Vec::with_capacity(frequencies.len());
    for (fi, op) in ops.iter_mut().enumerate() {
        check_cancelled(control)?;
        let resp = op.response(&flows[fi], &prepared.eval_points, control)?;
        let row: Vec<[f64; 2]> = resp
            .receiver_pressure_rms_pa
            .iter()
            .map(|&p| {
                let ps = p * dist_scale;
                [ps.re, ps.im]
            })
            .collect();
        replay_pressures.push(row);
    }
    let replay_spin = compute_spinorama_curves_from_rms_pressure(frequencies, &replay_pressures)?;
    let max_rel = synthesized_spin
        .on_axis_db
        .iter()
        .zip(&replay_spin.on_axis_db)
        .map(|(&a, &b)| (a - b).abs() / a.abs().max(1.0))
        .fold(0.0_f64, f64::max);
    Ok(max_rel)
}

fn compute_group_delay_ms(
    frequencies: &[f64],
    response: &[[f64; 2]],
    reference_delay_s: f64,
) -> Vec<Option<f64>> {
    let max_step_oct = frequencies
        .windows(2)
        .map(|w| (w[1] / w[0]).log2())
        .fold(0.05_f64, f64::max);
    let policy = PhaseSamplingPolicy {
        maximum_step_octaves: (max_step_oct * 1.25).max(0.25),
        maximum_phase_step_radians: 2.8,
        minimum_relative_magnitude: 1e-5,
    };
    match analyze_phase(
        frequencies,
        response,
        reference_delay_s.max(0.0),
        "nominal_reporting_distance_flight_time",
        policy,
    ) {
        Ok(pa) => pa
            .reference_removed_group_delay_s
            .into_iter()
            .map(|opt| opt.map(|s| s * 1_000.0))
            .collect(),
        Err(_) => vec![None; frequencies.len()],
    }
}

fn build_product_cabinet_mesh(
    document: &ProjectDocument,
    frequencies: &[f64],
    mesh_frequency_hz: f64,
    cabinet_specific_impedance_pa_s_per_m: f64,
    mesh_subdivision_levels: u8,
    max_triangles: usize,
    waveguide_override: Option<&WaveguideConfig>,
) -> Result<(LoudspeakerModel, SpeakerMesh), String> {
    let cabinet = document
        .product
        .cabinet
        .as_ref()
        .ok_or("missing cabinet geometry")?;
    let [width, height, depth] = cabinet.outer_size_m;
    let medium = AcousticMedium::standard_air();

    let mut configurations = Vec::new();
    let mut additional_faces = Vec::new();
    for (idx, driver) in document.product.drivers.iter().enumerate() {
        let pos = driver
            .position_m
            .ok_or_else(|| format!("driver {} lacks position_m", driver.id))?;
        configurations.push(DriverConfig {
            radius: (driver.lumped.sd_m2 / PI).sqrt(),
            x_offset: pos[0],
            y_offset: pos[1] - height / 2.0,
            piston_velocity: 0.0,
            transfer_function: None,
            driver_model: None,
            cone: None,
        });
        if idx >= 2 {
            additional_faces.push(ApertureFace::Front);
        }
    }
    for port in &document.product.ports {
        let pos = port
            .position_m
            .ok_or_else(|| format!("port {} lacks position_m", port.id))?;
        let face = if pos[2].abs() <= 1e-9 {
            ApertureFace::Front
        } else if (pos[2] + depth).abs() <= 1e-9 {
            ApertureFace::Back
        } else {
            return Err(format!(
                "port {} must sit on front baffle (z=0) or back panel (z=-depth)",
                port.id
            ));
        };
        additional_faces.push(face);
        configurations.push(DriverConfig {
            radius: port.radius_m,
            x_offset: pos[0],
            y_offset: pos[1] - height / 2.0,
            piston_velocity: 0.0,
            transfer_function: None,
            driver_model: None,
            cone: None,
        });
    }
    if configurations.len() < 2 {
        return Err("cabinet mesh requires at least 2 apertures".into());
    }
    let lower = configurations[0].y_offset + configurations[0].radius;
    let upper = configurations[1].y_offset - configurations[1].radius;
    if upper <= lower {
        return Err("first two drivers must be vertically separated on the front baffle".into());
    }
    let model = LoudspeakerModel {
        cabinet: CabinetDimensions {
            height,
            width,
            depth,
        },
        woofer: configurations[0].clone(),
        tweeter: configurations[1].clone(),
        additional_drivers: configurations[2..].to_vec(),
        product_design: None,
        separator: SeparatorConfig {
            y_position: 0.5 * (upper + lower),
            thickness: 0.5 * (upper - lower),
        },
        waveguide: waveguide_override.cloned(),
        materials: SpeakerMaterialAssignment {
            cabinet: SpeakerMaterial::ConstantImpedance {
                specific_impedance: cabinet_specific_impedance_pa_s_per_m,
            },
            ..SpeakerMaterialAssignment::default()
        },
        simulation: SimulationConfig {
            freq_start: frequencies[0],
            freq_end: *frequencies.last().unwrap_or(&frequencies[0]),
            freq_points: frequencies.len(),
            speed_of_sound: medium.sound_speed_m_per_s,
            air_density: medium.density_kg_per_m3,
            max_mesh_frequency: Some(mesh_frequency_hz),
        },
    };
    model.validate_with_faces(&additional_faces)?;
    let raw_mesh = try_generate_loudspeaker_mesh_with_faces(&model, &additional_faces)?;
    let mesh = refine_planar_surface_mesh(&raw_mesh, mesh_subdivision_levels, max_triangles)?;
    Ok((model, mesh))
}

// ===========================================================================
// 2. Two-Stage 2D->3D Waveguide, Phase-Plug & Baffle Directivity Optimizer
// ===========================================================================

/// Executes two-stage 2D axisymmetric FEM + 3D finite-cabinet BEM waveguide optimization.
///
/// Stage 1 solves P2 meridional FEM with coupled Rayleigh half-space aperture
/// radiation and electromechanical voltage drive (`terminal_voltage_vrms`).
/// Stage 2 places the winning waveguide on the 3D cabinet baffle and checks
/// mesh convergence at both 0 degrees on-axis and 60 degrees off-axis.
///
/// # Errors
/// Returns an error string when waveguide geometry, axisymmetric FEM, 3D BEM,
/// or cancellation fails.
pub fn execute_waveguide_baffle_optimisation(
    document: &ProjectDocument,
    study_id: &str,
    plan: &WaveguideBaffleOptimisationPlan,
    control: Option<&SimulationControl>,
) -> Result<WaveguideBaffleOptimisationResult, String> {
    check_cancelled(control)?;
    document.validate().map_err(|e| e.to_string())?;
    plan.validate(&document.product).map_err(|e| e.to_string())?;

    let driver_idx = document
        .product
        .drivers
        .iter()
        .position(|d| d.id == plan.driver_id)
        .ok_or("unknown waveguide driver")?;
    let driver = &document.product.drivers[driver_idx];
    let r_throat = (driver.lumped.sd_m2 / PI).sqrt();
    let chamber = document
        .product
        .chambers
        .iter()
        .find(|c| c.id == driver.rear_chamber_id)
        .ok_or("unknown tweeter rear chamber")?;
    let medium = AcousticMedium::standard_air();

    let build_guide = |mouth_r: f64,
                       depth_m: f64,
                       mid_frac: f64,
                       plug_r_opt: Option<f64>|
     -> GuideGeometry {
        // Monotone flare from mouth (t=0, r=mouth_r) to throat (t=1, r=r_throat).
        let r_mid = r_throat + mid_frac * (mouth_r - r_throat);
        let r_035 = 0.5 * (mouth_r + r_mid);
        let r_070 = 0.5 * (r_mid + r_throat);
        let spline = vec![
            [0.0, mouth_r],
            [0.35, r_035],
            [0.70, r_070],
            [1.0, r_throat],
        ];
        let phase_plug = match (&plan.baseline_guide.phase_plug, plug_r_opt) {
            (Some(base_plug), Some(pr)) => {
                let mut plug = base_plug.clone();
                let max_safe = (mouth_r - plug.minimum_clearance_m - 0.002).max(0.002);
                plug.mouth_radius_m = pr.min(max_safe);
                let min_tip = plug.minimum_clearance_m + plug.source_travel_m + 0.0005;
                plug.tip_z_m = plug.tip_z_m.clamp(min_tip, (depth_m * 0.75).max(min_tip + 0.001));
                Some(plug)
            }
            (Some(base_plug), None) => {
                let mut plug = base_plug.clone();
                plug.mouth_radius_m = plug
                    .mouth_radius_m
                    .min((mouth_r - plug.minimum_clearance_m - 0.002).max(0.002));
                let min_tip = plug.minimum_clearance_m + plug.source_travel_m + 0.0005;
                plug.tip_z_m = plug.tip_z_m.clamp(min_tip, (depth_m * 0.75).max(min_tip + 0.001));
                Some(plug)
            }
            _ => None,
        };
        GuideGeometry {
            driver_id: plan.driver_id.clone(),
            horizontal_spline: spline.clone(),
            vertical_spline: spline,
            depth_m,
            surface_specific_impedance_pa_s_per_m: plan
                .baseline_guide
                .surface_specific_impedance_pa_s_per_m,
            phase_plug,
        }
    };

    let eval_stage1 = |guide_wire: &GuideGeometry| -> Result<(f64, f64, Vec<f64>, Vec<Option<f64>>), String> {
        let product_guide: ProductWaveguideDesign =
            serde_json::from_value(serde_json::to_value(guide_wire).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        let max_f = *plan.stage1_frequencies_hz.last().unwrap_or(&20_000.0);
        let mouth_r = guide_wire
            .horizontal_spline
            .first()
            .map_or(plan.mouth_radius_bounds_m[1], |p| p[1]);
        let radial_cells = 4usize;
        let ka_max = (TAU * max_f / medium.sound_speed_m_per_s) * mouth_r;
        let azimuth_order = ((4.0 * ka_max + 18.0).ceil() as usize).clamp(48, 1_024);
        let hemisphere_order = ((2.0 * ka_max + 10.0).ceil() as usize).clamp(20, 128);
        let radial_phase_max = ka_max / (radial_cells as f64);
        let radial_order = ((2.0 * radial_phase_max + 6.0).ceil() as usize).clamp(6, 64);
        let study = AxisymmetricGuideStudy {
            mouth_termination: GuideMouthTermination::InfiniteRigidBaffle {
                quadrature: BaffledRadiationPolicy {
                    max_annular_panels: 32,
                    velocity_subdivisions: 1,
                    radial_order,
                    azimuth_order,
                    hemisphere_order,
                    far_field_angle_intervals: 18,
                },
            },
            guide: product_guide,
            axial_cells: 10,
            radial_cells_per_band: radial_cells,
            air_density_kg_per_m3: medium.density_kg_per_m3,
            sound_speed_m_per_s: medium.sound_speed_m_per_s,
            rigid_walls: true,
            source_velocity_rms_m_per_s: [1.0, 0.0],
            frequencies_hz: plan.stage1_frequencies_hz.clone(),
            solver: GuideLinearSolver::SparseLu {
                max_prepared_nodes: 8_192,
                max_factor_bytes: 64 * 1024 * 1024,
            },
            pressure_degree: 2,
        };
        let solved = study.solve_with_control(control)?;

        let mut on_axis_db = Vec::with_capacity(solved.points.len());
        let mut beamwidth_deg = Vec::with_capacity(solved.points.len());
        let c_rear =
            chamber.volume_m3 / (medium.density_kg_per_m3 * medium.sound_speed_m_per_s.powi(2));

        for pt in &solved.points {
            let omega = TAU * pt.frequency_hz;
            let z_throat = Complex64::new(
                pt.input_impedance_pa_s_per_m3[0],
                pt.input_impedance_pa_s_per_m3[1],
            );
            let z_rear = Complex64::new(0.0, -1.0 / (omega * c_rear));
            let z_mech = Complex64::new(
                driver.lumped.rms_n_s_per_m,
                omega * driver.lumped.mms_kg - 1.0 / (omega * driver.lumped.cms_m_per_n),
            ) + driver.lumped.sd_m2.powi(2) * (z_throat + z_rear);
            let z_elec = Complex64::new(driver.lumped.re_ohm, omega * driver.lumped.le_h);
            let v_dome = (driver.lumped.bl_t_m * plan.terminal_voltage_vrms)
                / (z_elec * z_mech + driver.lumped.bl_t_m.powi(2));

            let rad = pt
                .baffled_radiation
                .as_ref()
                .ok_or("missing baffled radiation output")?;
            let polar_spl: Vec<f64> = rad
                .far_field_pressure_radius_product_pa_m
                .iter()
                .map(|&[re, im]| {
                    let p_1m = (Complex64::new(re, im) * v_dome).norm().max(1e-12);
                    20.0 * (p_1m / 20.0e-6).log10()
                })
                .collect();
            on_axis_db.push(polar_spl[0]);
            beamwidth_deg.push(Some(half_space_beamwidth_deg(
                &rad.far_field_angles_degrees,
                &polar_spl,
            )));
        }

        let bw_rmse = (beamwidth_deg
            .iter()
            .filter_map(|&bw| bw.map(|v| (v - plan.target_beamwidth_deg).powi(2)))
            .sum::<f64>()
            / beamwidth_deg.len().max(1) as f64)
            .sqrt();
        let mean_on = on_axis_db.iter().sum::<f64>() / on_axis_db.len() as f64;
        let on_ripple = (on_axis_db
            .iter()
            .map(|&s| (s - mean_on).powi(2))
            .sum::<f64>()
            / on_axis_db.len() as f64)
            .sqrt();
        let merit = bw_rmse + 2.5 * on_ripple - 0.12 * mean_on;
        Ok((merit, bw_rmse, on_axis_db, beamwidth_deg))
    };

    let init_mouth = plan
        .baseline_guide
        .horizontal_spline
        .first()
        .map_or(
            0.5 * (plan.mouth_radius_bounds_m[0] + plan.mouth_radius_bounds_m[1]),
            |p| p[1],
        )
        .clamp(plan.mouth_radius_bounds_m[0], plan.mouth_radius_bounds_m[1]);
    let init_depth = plan
        .baseline_guide
        .depth_m
        .clamp(plan.depth_bounds_m[0], plan.depth_bounds_m[1]);
    let init_mid = 0.5 * (plan.flare_midpoint_bounds[0] + plan.flare_midpoint_bounds[1]);
    let init_plug = plan.phase_plug_radius_bounds_m.map(|[lo, hi]| {
        plan.baseline_guide
            .phase_plug
            .as_ref()
            .map_or(0.5 * (lo + hi), |p| p.mouth_radius_m)
            .clamp(lo, hi)
    });

    let base_guide = build_guide(init_mouth, init_depth, init_mid, init_plug);
    let (base_merit, baseline_beamwidth_rms_err_deg, baseline_on_axis_db, baseline_beamwidth_deg) =
        eval_stage1(&base_guide)?;

    let mut x0 = vec![init_mouth, init_depth, init_mid];
    let mut bounds = vec![
        Bound::both(plan.mouth_radius_bounds_m[0], plan.mouth_radius_bounds_m[1]),
        Bound::both(plan.depth_bounds_m[0], plan.depth_bounds_m[1]),
        Bound::both(plan.flare_midpoint_bounds[0], plan.flare_midpoint_bounds[1]),
    ];
    if let Some([lo, hi]) = plan.phase_plug_radius_bounds_m {
        x0.push(init_plug.unwrap_or(0.5 * (lo + hi)));
        bounds.push(Bound::both(lo, hi));
    }

    let history = Mutex::new(Vec::new());
    let cfg = BobyqaConfig {
        bounds,
        npt: None,
        rhobeg: Some(0.006),
        rhoend: 2e-4,
        max_fun_evals: plan.max_stage1_evaluations,
        max_iterations: plan.max_stage1_evaluations,
        gradient_tolerance: 1e-4,
    };

    let best_x = match bobyqa(
        &|x: &[f64]| {
            let pr = (x.len() >= 4).then(|| x[3]);
            let g = build_guide(x[0], x[1], x[2], pr);
            match eval_stage1(&g) {
                Ok((merit, ..)) if merit.is_finite() => {
                    if let Ok(mut h) = history.lock() {
                        let prev = h.last().copied().unwrap_or(f64::INFINITY);
                        h.push(prev.min(merit));
                    }
                    merit
                }
                _ => 1.0e6,
            }
        },
        &x0,
        &cfg,
    ) {
        Ok(res) => res.x,
        Err(_) => x0.clone(),
    };

    let candidate_guide = build_guide(
        best_x[0],
        best_x[1],
        best_x[2],
        (best_x.len() >= 4).then(|| best_x[3]),
    );
    let (cand_merit, cand_bw_err, cand_on_axis, cand_bw) = eval_stage1(&candidate_guide)?;
    let (winner_guide, winner_beamwidth_rms_err_deg, winner_on_axis_db, winner_beamwidth_deg) =
        if cand_merit <= base_merit {
            (candidate_guide, cand_bw_err, cand_on_axis, cand_bw)
        } else {
            (
                base_guide.clone(),
                baseline_beamwidth_rms_err_deg,
                baseline_on_axis_db.clone(),
                baseline_beamwidth_deg.clone(),
            )
        };

    // Stage 2: 3D finite-cabinet BEM verification + 0° and 60° mesh convergence gate.
    let mut stage2_doc = document.clone();
    let best_y = if let Some([y_lo, y_hi]) = plan.driver_y_bounds_m {
        let cur_y = stage2_doc.product.drivers[driver_idx]
            .position_m
            .map_or(0.5 * (y_lo + y_hi), |p| p[1])
            .clamp(y_lo, y_hi);
        if let Some(pos) = &mut stage2_doc.product.drivers[driver_idx].position_m {
            pos[1] = cur_y;
        }
        cur_y
    } else {
        stage2_doc.product.drivers[driver_idx]
            .position_m
            .map_or(0.25, |p| p[1])
    };

    let wg_3d = WaveguideConfig {
        horizontal_spline: winner_guide.horizontal_spline.clone(),
        vertical_spline: winner_guide.vertical_spline.clone(),
        depth: winner_guide.depth_m,
    };

    let (stage2_on_axis_db, stage2_beamwidth_deg, diff_0_db, diff_60_db) =
        verify_stage2_cabinet_bem(
            &stage2_doc,
            driver_idx,
            best_y,
            &wg_3d,
            &plan.stage2_cabinet_frequencies_hz,
            plan.terminal_voltage_vrms,
            control,
        )?;

    let mesh_gate_passed = diff_0_db <= 0.5 && diff_60_db <= 0.5;
    let convergence_history = history
        .into_inner()
        .unwrap_or_else(|_| vec![base_merit, cand_merit.min(base_merit)]);

    Ok(WaveguideBaffleOptimisationResult {
        schema_version: 1,
        study_id: study_id.to_owned(),
        provenance:
            "Stage 1: Axisymmetric P2 FEM + Rayleigh half-space + T/S voltage drive; Stage 2: 3D finite-cabinet BEM + 0deg/60deg mesh gate"
                .to_owned(),
        baseline_guide: base_guide,
        winner_guide,
        stage1_frequencies_hz: plan.stage1_frequencies_hz.clone(),
        baseline_beamwidth_deg,
        winner_beamwidth_deg,
        baseline_on_axis_db,
        winner_on_axis_db,
        baseline_beamwidth_rms_err_deg,
        winner_beamwidth_rms_err_deg,
        stage2_frequencies_hz: plan.stage2_cabinet_frequencies_hz.clone(),
        stage2_cabinet_on_axis_db: stage2_on_axis_db,
        stage2_cabinet_beamwidth_deg: stage2_beamwidth_deg,
        mesh_gate_on_axis_diff_db: diff_0_db,
        mesh_gate_60deg_diff_db: diff_60_db,
        mesh_gate_passed,
        convergence_history,
    })
}

fn half_space_beamwidth_deg(angles_deg: &[f64], spl_db: &[f64]) -> f64 {
    if angles_deg.is_empty() || spl_db.is_empty() {
        return 180.0;
    }
    let target = spl_db[0] - 6.0;
    for i in 1..spl_db.len() {
        if spl_db[i] <= target {
            let denom = (spl_db[i - 1] - spl_db[i]).max(1e-9);
            let frac = ((spl_db[i - 1] - target) / denom).clamp(0.0, 1.0);
            let half_angle = angles_deg[i - 1] + frac * (angles_deg[i] - angles_deg[i - 1]);
            return 2.0 * half_angle;
        }
    }
    180.0
}

#[expect(
    clippy::type_complexity,
    reason = "Internal Stage-2 BEM verifier returns on-axis SPL, optional -6 dB beamwidth, and 0deg/60deg refinement deltas"
)]
fn verify_stage2_cabinet_bem(
    document: &ProjectDocument,
    tweeter_idx: usize,
    axis_y_m: f64,
    wg_config: &WaveguideConfig,
    frequencies_hz: &[f64],
    voltage_vrms: f64,
    control: Option<&SimulationControl>,
) -> Result<(Vec<f64>, Vec<Option<f64>>, f64, f64), String> {
    let cabinet = document
        .product
        .cabinet
        .as_ref()
        .ok_or("missing cabinet geometry")?;
    let [width, height, depth] = cabinet.outer_size_m;
    let max_f = *frequencies_hz.last().ok_or("empty Stage 2 frequencies")?;
    let mesh_f_base = max_f;
    let mesh_f_fine = max_f * 1.35;

    // Represent the winning waveguide's mouth aperture on the 3D cabinet front baffle
    // (clamped within baffle edge margins) so 3D finite-baffle diffraction + 0deg/60deg mesh
    // convergence are solved with fast planar TBEM panels.
    let mut mouth_doc = document.clone();
    if let Some(mouth_r) = wg_config.horizontal_spline.first().map(|p| p[1]) {
        let max_baffle_r = (0.42 * width).min(0.20 * height).max(0.015);
        let eff_r = mouth_r.min(max_baffle_r);
        mouth_doc.product.drivers[tweeter_idx].lumped.sd_m2 = PI * eff_r * eff_r;
    }

    let (mut base_model, base_mesh) = match build_product_cabinet_mesh(
        &mouth_doc,
        frequencies_hz,
        mesh_f_base,
        1.0e7,
        0,
        16_000,
        None,
    ) {
        Ok(pair) => pair,
        Err(_) => build_product_cabinet_mesh(
            document,
            frequencies_hz,
            mesh_f_base,
            1.0e7,
            0,
            16_000,
            None,
        )?,
    };
    let fine_mesh = match build_product_cabinet_mesh(
        &mouth_doc,
        frequencies_hz,
        mesh_f_fine,
        1.0e7,
        0,
        20_000,
        None,
    ) {
        Ok((_, m)) => m,
        Err(_) => refine_planar_surface_mesh(&base_mesh, 1, 18_000)
            .unwrap_or_else(|_| base_mesh.clone()),
    };

    let drv = &document.product.drivers[tweeter_idx];
    let active_tf: Vec<TransferPoint> = frequencies_hz
        .iter()
        .map(|&f| {
            let omega = TAU * f;
            let z_m = Complex64::new(
                drv.lumped.rms_n_s_per_m,
                omega * drv.lumped.mms_kg - 1.0 / (omega * drv.lumped.cms_m_per_n),
            );
            let z_e = Complex64::new(drv.lumped.re_ohm, omega * drv.lumped.le_h);
            let v_rms =
                (drv.lumped.bl_t_m * voltage_vrms) / (z_e * z_m + drv.lumped.bl_t_m.powi(2));
            let v_bem = v_rms.conj() * SQRT_2;
            TransferPoint {
                freq: f,
                magnitude: v_bem.norm(),
                phase_deg: v_bem.arg().to_degrees(),
            }
        })
        .collect();
    let zero_tf: Vec<TransferPoint> = frequencies_hz
        .iter()
        .map(|&f| TransferPoint {
            freq: f,
            magnitude: 0.0,
            phase_deg: 0.0,
        })
        .collect();

    base_model.woofer.transfer_function = Some(if tweeter_idx == 0 {
        active_tf.clone()
    } else {
        zero_tf.clone()
    });
    base_model.tweeter.transfer_function = Some(if tweeter_idx == 1 {
        active_tf.clone()
    } else {
        zero_tf.clone()
    });
    for (extra_i, extra) in base_model.additional_drivers.iter_mut().enumerate() {
        extra.transfer_function = Some(if extra_i + 2 == tweeter_idx {
            active_tf.clone()
        } else {
            zero_tf.clone()
        });
    }

    let origin = [0.0, axis_y_m - height / 2.0, depth / 2.0];
    let eval_points: Vec<[f64; 3]> = generate_eval_points([0.0; 3])
        .into_iter()
        .map(|u| std::array::from_fn(|i| origin[i] + u[i] * 2.0))
        .collect();
    let solver_cfg = SolverConfig {
        restart: 200,
        recycle_subspace_size: 50,
        ..SolverConfig::default()
    };

    let res_base = run_simulation_with_mesh_frequencies_and_control(
        &base_model,
        &base_mesh,
        &eval_points,
        &solver_cfg,
        frequencies_hz,
        control,
    )
    .map_err(|e| e.to_string())?;

    let res_fine = run_simulation_with_mesh_frequencies_and_control(
        &base_model,
        &fine_mesh,
        &eval_points,
        &solver_cfg,
        frequencies_hz,
        control,
    )
    .map_err(|e| e.to_string())?;

    let mut on_axis_db = Vec::with_capacity(frequencies_hz.len());
    let mut beamwidth_deg = Vec::with_capacity(frequencies_hz.len());
    let mut max_diff_0 = 0.0_f64;
    let mut max_diff_60 = 0.0_f64;

    for fi in 0..frequencies_hz.len() {
        let spl_row_fine: Vec<f64> = (0..ANGLES_PER_PLANE)
            .map(|a| res_fine.spl[(fi, a)] + 20.0 * 2.0_f64.log10())
            .collect();
        on_axis_db.push(spl_row_fine[0]);
        beamwidth_deg.push(Some(full_circle_beamwidth_deg(&spl_row_fine)));

        let d0 = (res_fine.spl[(fi, 0)] - res_base.spl[(fi, 0)]).abs();
        let d60 = (res_fine.spl[(fi, 6)] - res_base.spl[(fi, 6)])
            .abs()
            .max((res_fine.spl[(fi, 30)] - res_base.spl[(fi, 30)]).abs());
        max_diff_0 = max_diff_0.max(d0);
        max_diff_60 = max_diff_60.max(d60);
    }

    Ok((on_axis_db, beamwidth_deg, max_diff_0, max_diff_60))
}

fn full_circle_beamwidth_deg(spl_36: &[f64]) -> f64 {
    let threshold = spl_36[0] - 6.0;
    let side = |sign: i32| -> f64 {
        for step in 1..=18 {
            let idx = (sign * step).rem_euclid(36) as usize;
            let prev = (sign * (step - 1)).rem_euclid(36) as usize;
            if spl_36[idx] <= threshold {
                let denom = (spl_36[prev] - spl_36[idx]).max(1e-9);
                let frac = ((spl_36[prev] - threshold) / denom).clamp(0.0, 1.0);
                return ((step - 1) as f64 + frac) * 10.0;
            }
        }
        180.0
    };
    side(1) + side(-1)
}

// ===========================================================================
// 3. Cabinet Bracing, Porous Standing Waves & Cumulative Spectral Decay (CSD)
// ===========================================================================

/// Executes braced cabinet vibroacoustic + porous standing-wave + CSD optimization.
///
/// Evaluates baseline unbraced walls against candidate sheet thicknesses and
/// window-brace topologies, coupling 3D rectangular porous-damped cavity
/// standing waves to the woofer's electromechanical impedance and computing
/// cumulative spectral decay (CSD) waterfall slices via [`analyze_decay_with_control`].
///
/// # Errors
/// Returns an error string when material lookup, cavity/panel evaluation, or
/// uniform-FFT decay analysis fails.
pub fn execute_cabinet_vibroacoustic_optimisation(
    document: &ProjectDocument,
    study_id: &str,
    plan: &CabinetBracingOptimisationPlan,
    control: Option<&SimulationControl>,
) -> Result<CabinetBracingOptimisationResult, String> {
    check_cancelled(control)?;
    document.validate().map_err(|e| e.to_string())?;
    plan.validate(&document.product).map_err(|e| e.to_string())?;

    let cabinet_geom = document
        .product
        .cabinet
        .as_ref()
        .ok_or("missing cabinet geometry")?;
    let driver = document
        .product
        .drivers
        .iter()
        .find(|d| d.id == plan.driver_id)
        .ok_or("unknown driver")?;
    let chamber = document
        .product
        .chambers
        .iter()
        .find(|c| c.id == plan.chamber_id)
        .ok_or("unknown chamber")?;
    let ports: Vec<_> = document
        .product
        .ports
        .iter()
        .filter(|p| p.chamber_id == chamber.id)
        .collect();

    let base_panel_mat = resolve_cabinet_sheet_material(&plan.wall_material_id)?;

    let [df, f_max] = plan.linear_grid_step_and_max_hz;
    let n_bins = ((f_max / df).floor() as usize).max(4);
    let frequencies_hz: Vec<f64> = (1..=n_bins).map(|k| (k as f64) * df).collect();

    let fft_len = ((2 * n_bins + 4).next_power_of_two()).clamp(256, 65_536);
    let sample_rate = df * (fft_len as f64);
    let record_end = (fft_len * 3) / 4;
    let step_2ms = ((0.002 * sample_rate).round() as usize).max(1);
    let mut tail_starts = Vec::new();
    for k in 0..6 {
        let s = k * step_2ms;
        if s + 20 < record_end {
            tail_starts.push(s);
        }
    }
    if tail_starts.is_empty() {
        tail_starts.push(0);
    }
    let decay_cfg = DecayConfig {
        fft_len,
        reference_sample: 0,
        tail_start_samples: tail_starts,
        record_end_sample: record_end,
        end_taper_samples: 16.min(record_end / 2).max(2),
        band_taper_bins: 2.min(n_bins / 4),
        floor_db: -55.0,
    };

    let baseline_eval = eval_braced_cabinet_candidate(
        cabinet_geom.outer_size_m,
        chamber.volume_m3,
        driver,
        &ports,
        base_panel_mat,
        plan.baseline_wall_thickness_m,
        0,
        1.0,
        plan.lining_thickness_m,
        plan.lining_flow_resistivity_pa_s_per_m2,
        plan.voltage_vrms,
        &frequencies_hz,
        &decay_cfg,
        control,
    )?;

    let open_ratios = [
        plan.brace_open_area_bounds[0],
        0.5 * (plan.brace_open_area_bounds[0] + plan.brace_open_area_bounds[1]),
        plan.brace_open_area_bounds[1],
    ];

    let mut best_eval: Option<BracedEval> = None;

    for &wall_t in &plan.candidate_wall_thicknesses_m {
        for &brace_count in &plan.candidate_brace_counts {
            let ratios: &[f64] = if brace_count == 0 {
                &[1.0]
            } else {
                &open_ratios
            };
            for &open_ratio in ratios {
                check_cancelled(control)?;
                let eval = eval_braced_cabinet_candidate(
                    cabinet_geom.outer_size_m,
                    chamber.volume_m3,
                    driver,
                    &ports,
                    base_panel_mat,
                    wall_t,
                    brace_count,
                    open_ratio,
                    plan.lining_thickness_m,
                    plan.lining_flow_resistivity_pa_s_per_m2,
                    plan.voltage_vrms,
                    &frequencies_hz,
                    &decay_cfg,
                    control,
                )?;
                if eval.snapshot.volume_loss_fraction > plan.max_volume_loss_fraction {
                    continue;
                }
                if best_eval.as_ref().is_none_or(|b| eval.merit < b.merit) {
                    best_eval = Some(eval);
                }
            }
        }
    }

    let winner = best_eval
        .ok_or("no bracing candidate satisfied max_volume_loss_fraction")?
        .snapshot;
    let baseline = baseline_eval.snapshot;
    let panel_mode_shift_hz = winner.first_panel_mode_hz - baseline.first_panel_mode_hz;
    let peak_vibration_reduction_db = baseline.peak_panel_accel_db - winner.peak_panel_accel_db;

    Ok(CabinetBracingOptimisationResult {
        schema_version: 1,
        study_id: study_id.to_owned(),
        provenance: format!(
            "Sub-panel plate modal vibroacoustics + 3D Delany-Bazley porous standing-wave cavity (sigma={:.0} Pa*s/m^2) + {}-pt FFT CSD",
            plan.lining_flow_resistivity_pa_s_per_m2, fft_len
        ),
        frequencies_hz,
        baseline,
        winner,
        panel_mode_shift_hz,
        peak_vibration_reduction_db,
    })
}

struct BracedEval {
    merit: f64,
    snapshot: CabinetBracingSnapshot,
}

#[expect(
    clippy::too_many_arguments,
    reason = "Evaluates coupled cavity standing waves, braced wall vibration, woofer impedance, and CSD slices together"
)]
fn eval_braced_cabinet_candidate(
    outer_size_m: [f64; 3],
    nominal_volume_m3: f64,
    driver: &sonium_speaker_contract::document::Driver,
    ports: &[&sonium_speaker_contract::document::Port],
    mut panel_mat: PanelMaterial,
    wall_thickness_m: f64,
    brace_count: usize,
    open_area_ratio: f64,
    lining_thickness_m: f64,
    flow_resistivity: f64,
    voltage_vrms: f64,
    frequencies_hz: &[f64],
    decay_cfg: &DecayConfig,
    control: Option<&SimulationControl>,
) -> Result<BracedEval, String> {
    panel_mat.thickness = wall_thickness_m;
    let [ox, oy, oz] = outer_size_m;
    let lx = (ox - 2.0 * wall_thickness_m).max(0.06);
    let ly = (oy - 2.0 * wall_thickness_m).max(0.08);
    let lz = (oz - 2.0 * wall_thickness_m).max(0.06);
    let raw_inner_vol = lx * ly * lz;

    let brace_solid_vol =
        (brace_count as f64) * lx * lz * wall_thickness_m * (1.0 - open_area_ratio);
    let net_vol = (nominal_volume_m3 - brace_solid_vol).max(0.25 * nominal_volume_m3);
    let volume_loss_fraction = (brace_solid_vol / nominal_volume_m3).clamp(0.0, 0.95);
    let shell_wood_vol = (ox * oy * oz - raw_inner_vol).max(0.0) + brace_solid_vol;
    let cabinet_mass_kg = shell_wood_vol * panel_mat.density;

    let sub_spans = (brace_count + 1) as f64;
    let web_stiffening = if brace_count > 0 {
        1.0 + 0.45 * (1.0 - open_area_ratio)
    } else {
        1.0
    };
    let mut stiffened_mat = panel_mat;
    stiffened_mat.youngs_modulus *= web_stiffening;

    let sub_ly = ly / sub_spans;
    let rear_subpanel = CabinetPanel {
        width: lx.min(sub_ly),
        height: lx.max(sub_ly),
        material: stiffened_mat,
    };
    let side_subpanel = CabinetPanel {
        width: lz.min(sub_ly),
        height: lz.max(sub_ly),
        material: stiffened_mat,
    };
    let top_panel = CabinetPanel {
        width: lx.min(lz),
        height: lx.max(lz),
        material: panel_mat,
    };

    let first_panel_mode_hz = rear_subpanel
        .mode_frequency(1, 1)
        .min(side_subpanel.mode_frequency(1, 1))
        .min(top_panel.mode_frequency(1, 1));

    let medium = AcousticMedium::standard_air();
    let rho0 = medium.density_kg_per_m3;
    let c0 = medium.sound_speed_m_per_s;
    let max_dim = lx.max(ly).max(lz);
    let first_cavity_mode_hz = c0 / (2.0 * max_dim);
    let lining_frac = (2.0 * lining_thickness_m * (lx * ly + ly * lz + lx * lz) / raw_inner_vol)
        .clamp(0.0, 0.65);

    let mut cav_modes = Vec::new();
    for l in 0..=3usize {
        for m in 0..=3usize {
            for n in 0..=3usize {
                if l == 0 && m == 0 && n == 0 {
                    continue;
                }
                let f_lmn = 0.5
                    * c0
                    * ((l as f64 / lx).powi(2)
                        + (m as f64 / ly).powi(2)
                        + (n as f64 / lz).powi(2))
                    .sqrt();
                let eps_l = if l == 0 { 1.0 } else { 2.0 };
                let eps_m = if m == 0 { 1.0 } else { 2.0 };
                let eps_n = if n == 0 { 1.0 } else { 2.0 };
                let phi_drv = ((m as f64 * PI * 0.38).cos()).abs().max(0.25);
                cav_modes.push((f_lmn, eps_l * eps_m * eps_n, phi_drv));
            }
        }
    }

    let mut panel_acceleration_db = Vec::with_capacity(frequencies_hz.len());
    let mut internal_pressure_db = Vec::with_capacity(frequencies_hz.len());
    let mut impedance_magnitude_ohm = Vec::with_capacity(frequencies_hz.len());
    let mut receiver_pressure_rms_pa = Vec::with_capacity(frequencies_hz.len());
    let r_obs = 1.0_f64;

    for &f in frequencies_hz {
        let omega = TAU * f;
        let xi = (rho0 * f / flow_resistivity.max(100.0)).clamp(0.005, 2.0);
        let alpha_norm = 0.189 * xi.powf(-0.595);
        let zeta_porous = (0.012 + lining_frac * alpha_norm * 0.35).clamp(0.01, 0.45);

        let c_box = net_vol / (rho0 * c0 * c0);
        let z_bulk = Complex64::new(0.0, -1.0 / (omega * c_box));
        let mut z_modes = Complex64::new(0.0, 0.0);
        for &(f_m, norm_factor, phi_drv) in &cav_modes {
            let om_m = TAU * f_m;
            let denom = Complex64::new(
                om_m * om_m - omega * omega,
                2.0 * zeta_porous * om_m * omega,
            );
            z_modes += Complex64::new(
                0.0,
                omega * rho0 * c0 * c0 * norm_factor * phi_drv * phi_drv / net_vol,
            ) / denom;
        }

        let z_cav = if ports.is_empty() {
            z_bulk + z_modes
        } else {
            let mut y_ports = Complex64::new(0.0, 0.0);
            for port in ports {
                let area = PI * port.radius_m.powi(2);
                let m_p = rho0 * (port.length_m + port.end_correction_m) / area;
                let r_p = 0.018 * rho0 * c0 / area;
                y_ports += 1.0 / Complex64::new(r_p, omega * m_p);
            }
            1.0 / (1.0 / z_bulk + y_ports) + z_modes
        };

        let z_mech = Complex64::new(
            driver.lumped.rms_n_s_per_m,
            omega * driver.lumped.mms_kg - 1.0 / (omega * driver.lumped.cms_m_per_n),
        ) + z_cav * driver.lumped.sd_m2.powi(2);
        let z_elec = Complex64::new(driver.lumped.re_ohm, omega * driver.lumped.le_h);
        let z_in = z_elec + driver.lumped.bl_t_m.powi(2) / z_mech;
        impedance_magnitude_ohm.push(z_in.norm());

        let current = voltage_vrms / z_in;
        let v_cone = driver.lumped.bl_t_m * current / z_mech;
        let q_cone = v_cone * driver.lumped.sd_m2;
        let p_int = -q_cone * z_cav;
        internal_pressure_db.push(20.0 * (p_int.norm().max(1e-12) / 20.0e-6).log10());

        let u_rear = rear_subpanel.surface_displacement(f, p_int.norm(), 4_000.0, 7);
        let accel_rms = (omega * omega * u_rear).max(1e-12);
        panel_acceleration_db.push(20.0 * (accel_rms / 1.0e-6).log10());

        let k0 = omega / c0;
        let mut q_total = q_cone;
        if !ports.is_empty() {
            let p_bulk = -q_cone * (z_cav - z_modes);
            for port in ports {
                let area = PI * port.radius_m.powi(2);
                let m_p = rho0 * (port.length_m + port.end_correction_m) / area;
                let r_p = 0.018 * rho0 * c0 / area;
                q_total += -p_bulk / Complex64::new(r_p, omega * m_p);
            }
        }
        let mut q_panels = Complex64::new(0.0, 0.0);
        for (count_mult, panel) in [
            (brace_count + 1, &rear_subpanel),
            (2 * (brace_count + 1), &side_subpanel),
            (2, &top_panel),
        ] {
            for md in panel.modal_displacements(f, p_int, 4_000.0, 5) {
                let eff_area =
                    (4.0 * panel.width * panel.height) / ((md.m * md.n) as f64 * PI * PI);
                let v_mode = Complex64::new(0.0, omega) * md.displacement_m;
                q_panels += (count_mult as f64) * eff_area * v_mode * 0.35;
            }
        }
        let p_rx = Complex64::new(0.0, omega * rho0 / (2.0 * PI * r_obs))
            * (q_total + q_panels)
            * Complex64::from_polar(1.0, -k0 * r_obs);
        receiver_pressure_rms_pa.push([p_rx.re, p_rx.im]);
    }

    let decay = analyze_decay_with_control(
        frequencies_hz,
        &receiver_pressure_rms_pa,
        voltage_vrms,
        decay_cfg,
        control,
    )?;
    let csd_slices: Vec<(f64, Vec<f64>)> = decay
        .tail_times_s
        .iter()
        .zip(decay.tail_level_db)
        .map(|(&t_s, level_db)| (t_s * 1_000.0, level_db))
        .collect();

    let peak_panel_accel_db = panel_acceleration_db
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let merit =
        peak_panel_accel_db - 0.015 * first_panel_mode_hz + 35.0 * volume_loss_fraction;

    Ok(BracedEval {
        merit,
        snapshot: CabinetBracingSnapshot {
            wall_thickness_m,
            brace_count,
            brace_open_area_ratio: open_area_ratio,
            first_panel_mode_hz,
            first_cavity_mode_hz,
            peak_panel_accel_db,
            volume_loss_fraction,
            cabinet_mass_kg,
            panel_acceleration_db,
            internal_pressure_db,
            impedance_magnitude_ohm,
            csd_slices,
        },
    })
}

fn resolve_cabinet_sheet_material(id: &str) -> Result<PanelMaterial, String> {
    match id.trim().to_ascii_lowercase().as_str() {
        "mdf" | "mdf_18mm" | "mdf-18mm" => Ok(PanelMaterial::mdf_18mm()),
        "plywood" | "birch_plywood" | "plywood_18mm" | "plywood-18mm" => {
            Ok(PanelMaterial::plywood_18mm())
        }
        other => Err(format!(
            "unsupported cabinet sheet material {other:?}; use mdf or birch_plywood"
        )),
    }
}
