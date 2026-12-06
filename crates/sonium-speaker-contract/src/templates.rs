//! Canonical version-two DIY loudspeaker starter templates.
//!
//! Provides complete, self-contained [`ProjectDocument`] starter designs for
//! 2-way vented waveguide bookshelves, 2-way sealed monitors, and 3-way
//! paired-flared-port floorstanders with contour switches. Every study in
//! every template carries typed, validated [`StudyInputs`] with zero
//! proprietary hardware claims.

// Rust guideline compliant 2026-10-09

use std::collections::BTreeMap;

use crate::circuit::{
    CircuitElement, DriverTerminals, ElementLaw, PassiveCircuit, SwitchControl, SwitchPosition,
    SwitchSetting,
};
use crate::crossover_campaign::{ComponentProperty, ComponentRating, CrossoverLimits};
use crate::diy_campaigns::{
    AcousticLoadCoupling, BreakupStudyPlan, CabinetBracingOptimisationPlan,
    ContinuousComponentVariable, CoupledCrossoverOptimisationPlan, CrossoverSearchMode,
    DriverNonlinearThermalSpec, LargeSignalSystemPlan, PortFlareOptimisationPlan,
    PortOptimizerEngine, StandardSeries, WaveguideBaffleOptimisationPlan,
};
use crate::document::{
    CabinetGeometry, Chamber, Driver, PROJECT_SCHEMA_VERSION, Port, ProjectDocument,
    SpeakerProduct, StudyInputs, StudySpec,
};
use crate::frequency_grid::FrequencySpacing;
use crate::guide::{GuideGeometry, PhasePlug};
use crate::legacy::{UiDrive, UiDriver};
use crate::motor_field::{
    Bounds, Definition as MotorDefinition, Domain, Geometry as MotorGeometry, MaterialModel,
    Region, Resolution, SolverConfig as MotorSolverConfig, Study as MotorStudy, Winding,
    WindingDirection,
};
use crate::{FidelityLabel, WorkbenchStudy, WorkbenchStudyKind};

/// Metadata descriptor for a starter template in the Workbench picker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiyTemplateEntry {
    /// Stable template slug (`two-way-vented`, `two-way-sealed`, `three-way-floorstander`).
    pub id: &'static str,
    /// User-facing title.
    pub title: &'static str,
    /// Brief summary of drivers, enclosure alignment, and included optimization campaigns.
    pub summary: &'static str,
}

/// Lists all built-in DIY starter templates in recommended order.
#[must_use]
pub fn catalog() -> &'static [DiyTemplateEntry] {
    &[
        DiyTemplateEntry {
            id: "two-way-vented",
            title: "DIY 2-Way Vented Waveguide Bookshelf (6.5\" + 1\")",
            summary: "18 L bass-reflex MDF bookshelf with flared port, constant-directivity tweeter waveguide, 2 kHz passive RLC crossover, and all 5 physical optimization campaigns ready to run.",
        },
        DiyTemplateEntry {
            id: "two-way-sealed",
            title: "DIY 2-Way Sealed Compact Monitor (5.25\" + 1\")",
            summary: "10 L acoustic-suspension nearfield monitor with active/passive crossover co-optimization, waveguide directivity tuning, cabinet bracing, and large-signal THD check.",
        },
        DiyTemplateEntry {
            id: "three-way-floorstander",
            title: "DIY 3-Way Paired-Port Floorstander (12\" + 5\" + 1\")",
            summary: "68 L 3-way bass-reflex tower with isolated midrange chamber, paired flared front ports, phase-plug waveguide, and LF/HF contour switches.",
        },
    ]
}

/// Builds a starter [`ProjectDocument`] by template slug.
///
/// Returns `None` when `id` is unknown.
#[must_use]
pub fn by_id(id: &str) -> Option<ProjectDocument> {
    match id {
        "two-way-vented" => Some(two_way_vented_waveguide()),
        "two-way-sealed" => Some(two_way_sealed_monitor()),
        "three-way-floorstander" => Some(three_way_flared_port_floorstander()),
        _ => None,
    }
}

fn log_frequencies(start_hz: f64, end_hz: f64, points: usize) -> Vec<f64> {
    let ratio = (end_hz / start_hz).powf(1.0 / (points.saturating_sub(1).max(1)) as f64);
    (0..points)
        .map(|i| start_hz * ratio.powi(i as i32))
        .collect()
}

fn default_rating() -> ComponentRating {
    ComponentRating {
        voltage_vrms: 100.0,
        current_arms: 15.0,
        dissipation_w: 50.0,
    }
}

fn default_woofer_motor(driver_id: &str) -> MotorDefinition {
    MotorDefinition {
        id: format!("{driver_id}-motor"),
        driver_id: Some(driver_id.to_owned()),
        provenance: "Generic DIY ferrite overhung motor geometry for magnetostatic/shorting-ring FEA.".to_owned(),
        geometry: MotorGeometry {
            regions: vec![
                Region {
                    name: "central pole".to_owned(),
                    bounds: Bounds {
                        radius_m: [0.0, 0.018],
                        axial_m: [-0.018, 0.018],
                    },
                    relative_permeability: 1000.0,
                    remanence_rz_t: [0.0, 0.0],
                },
                Region {
                    name: "back plate".to_owned(),
                    bounds: Bounds {
                        radius_m: [0.018, 0.055],
                        axial_m: [-0.018, -0.010],
                    },
                    relative_permeability: 1000.0,
                    remanence_rz_t: [0.0, 0.0],
                },
                Region {
                    name: "ferrite magnet".to_owned(),
                    bounds: Bounds {
                        radius_m: [0.024, 0.055],
                        axial_m: [-0.010, 0.008],
                    },
                    relative_permeability: 1.05,
                    remanence_rz_t: [0.0, 1.15],
                },
                Region {
                    name: "top plate".to_owned(),
                    bounds: Bounds {
                        radius_m: [0.0205, 0.055],
                        axial_m: [0.008, 0.016],
                    },
                    relative_permeability: 1000.0,
                    remanence_rz_t: [0.0, 0.0],
                },
            ],
            windings: vec![
                Winding {
                    bounds: Bounds {
                        radius_m: [0.0185, 0.0198],
                        axial_m: [0.004, 0.018],
                    },
                    turns: 76,
                    orientation: WindingDirection::Forward,
                },
                Winding {
                    bounds: Bounds {
                        radius_m: [0.0199, 0.0203],
                        axial_m: [0.008, 0.016],
                    },
                    turns: 1,
                    orientation: WindingDirection::Reversed,
                },
            ],
        },
        materials: Vec::new(),
    }
}

/// Default startup project: 6.5" + 1" DIY 2-Way Vented Waveguide Bookshelf.
#[must_use]
pub fn two_way_vented_waveguide() -> ProjectDocument {
    let circuit = PassiveCircuit {
        source_nodes: [1, 0],
        elements: vec![
            // Woofer 2nd-order low-pass (L1 series, C1 shunt with damping R_d)
            CircuitElement {
                id: "L1_wf".to_owned(),
                nodes: [1, 2],
                law: ElementLaw::Inductor {
                    inductance_h: 0.0015,
                    resistance_ohm: 0.28,
                },
            },
            CircuitElement {
                id: "C1_wf".to_owned(),
                nodes: [2, 0],
                law: ElementLaw::Capacitor {
                    capacitance_f: 0.000_010,
                    resistance_ohm: 0.08,
                },
            },
            // Tweeter 2nd-order high-pass + L-pad attenuator (C2 series, L2 shunt, R_pad1/R_pad2)
            CircuitElement {
                id: "C2_tw".to_owned(),
                nodes: [1, 3],
                law: ElementLaw::Capacitor {
                    capacitance_f: 0.000_005_6,
                    resistance_ohm: 0.05,
                },
            },
            CircuitElement {
                id: "L2_tw".to_owned(),
                nodes: [3, 0],
                law: ElementLaw::Inductor {
                    inductance_h: 0.000_39,
                    resistance_ohm: 0.18,
                },
            },
            CircuitElement {
                id: "R_pad_series".to_owned(),
                nodes: [3, 4],
                law: ElementLaw::Resistor {
                    resistance_ohm: 2.2,
                },
            },
            CircuitElement {
                id: "R_pad_shunt".to_owned(),
                nodes: [4, 0],
                law: ElementLaw::Resistor {
                    resistance_ohm: 12.0,
                },
            },
        ],
        drivers: vec![
            DriverTerminals {
                driver_id: "midwoofer".to_owned(),
                nodes: [2, 0],
            },
            DriverTerminals {
                driver_id: "tweeter".to_owned(),
                nodes: [4, 0],
            },
        ],
        controls: Vec::new(),
    };

    let mut component_ratings = BTreeMap::new();
    for el in &circuit.elements {
        component_ratings.insert(el.id.clone(), default_rating());
    }
    let mut driver_peak_excursion_m = BTreeMap::new();
    driver_peak_excursion_m.insert("midwoofer".to_owned(), 0.0065);
    driver_peak_excursion_m.insert("tweeter".to_owned(), 0.0012);

    let tweeter_throat_r = (0.000_62_f64 / std::f64::consts::PI).sqrt();
    let baseline_guide = GuideGeometry {
        driver_id: "tweeter".to_owned(),
        horizontal_spline: vec![
            [0.0, 0.054],
            [0.35, 0.038],
            [0.70, 0.022],
            [1.0, tweeter_throat_r],
        ],
        vertical_spline: vec![
            [0.0, 0.054],
            [0.35, 0.038],
            [0.70, 0.022],
            [1.0, tweeter_throat_r],
        ],
        depth_m: 0.024,
        surface_specific_impedance_pa_s_per_m: 1.0e7,
        phase_plug: Some(PhasePlug {
            tip_z_m: 0.004,
            mouth_radius_m: 0.008,
            exponential_growth: 1.4,
            minimum_clearance_m: 0.0025,
            source_travel_m: 0.0008,
            annular_ring: None,
        }),
    };

    let drive = UiDrive {
        voltage_vrms: 2.83,
        start_hz: 35.0,
        end_hz: 3_200.0,
        points: 25,
    };

    ProjectDocument {
        schema_version: PROJECT_SCHEMA_VERSION,
        name: "DIY 2-Way Vented Waveguide Bookshelf".to_owned(),
        product: SpeakerProduct {
            motors: vec![default_woofer_motor("midwoofer")],
            passive_circuit: Some(circuit),
            cabinet: Some(CabinetGeometry {
                outer_size_m: [0.210, 0.380, 0.280],
                wall_thickness_m: Some(0.018),
            }),
            drivers: vec![
                Driver {
                    id: "midwoofer".to_owned(),
                    position_m: Some([0.0, 0.145, 0.0]),
                    rear_interface_position_m: Some([0.0, 0.145, -0.018]),
                    normal: [0.0, 0.0, 1.0],
                    lumped: UiDriver {
                        re_ohm: 5.6,
                        le_h: 0.000_42,
                        bl_t_m: 6.8,
                        mms_kg: 0.0145,
                        cms_m_per_n: 0.000_82,
                        rms_n_s_per_m: 0.78,
                        sd_m2: 0.0133,
                        xmax_m: 0.0065,
                    },
                    rear_chamber_id: "main-box".to_owned(),
                },
                Driver {
                    id: "tweeter".to_owned(),
                    position_m: Some([0.0, 0.295, 0.0]),
                    rear_interface_position_m: Some([0.0, 0.295, -0.018]),
                    normal: [0.0, 0.0, 1.0],
                    lumped: UiDriver {
                        re_ohm: 4.8,
                        le_h: 0.000_035,
                        bl_t_m: 2.9,
                        mms_kg: 0.000_32,
                        cms_m_per_n: 0.000_095,
                        rms_n_s_per_m: 0.22,
                        sd_m2: 0.000_62,
                        xmax_m: 0.0012,
                    },
                    rear_chamber_id: "tweeter-cup".to_owned(),
                },
            ],
            chambers: vec![
                Chamber {
                    id: "main-box".to_owned(),
                    volume_m3: 0.018,
                    geometry: None,
                },
                Chamber {
                    id: "tweeter-cup".to_owned(),
                    volume_m3: 0.000_18,
                    geometry: None,
                },
            ],
            ports: vec![Port {
                id: "front-port".to_owned(),
                chamber_id: "main-box".to_owned(),
                position_m: Some([0.0, 0.052, 0.0]),
                radius_m: 0.025,
                length_m: 0.165,
                end_correction_m: 0.036,
                wall_thickness_m: Some(0.003),
            }],
        },
        studies: vec![
            StudySpec {
                study: WorkbenchStudy {
                    id: "passive-system".to_owned(),
                    kind: WorkbenchStudyKind::EnclosureSystem,
                    fidelity: FidelityLabel::Lumped,
                    enabled: true,
                },
                inputs: Some(StudyInputs::PassiveSystem {
                    drive,
                    frequency_spacing: FrequencySpacing::Logarithmic,
                    switch_states: Vec::new(),
                }),
            },
            StudySpec {
                study: WorkbenchStudy {
                    id: "product-radiation".to_owned(),
                    kind: WorkbenchStudyKind::ProductRadiation,
                    fidelity: FidelityLabel::Distributed,
                    enabled: true,
                },
                inputs: Some(StudyInputs::PassiveRadiation {
                    crossover_campaign: None,
                    all_switch_states: true,
                    decay: None,
                    system_study_id: "passive-system".to_owned(),
                    observation_distance_m: 2.0,
                    reported_distance_m: 1.0,
                    axis_height_m: 0.295,
                    cabinet_specific_impedance_pa_s_per_m: 1.0e7,
                    mesh_frequency_hz: None,
                    mesh_subdivision_levels: 0,
                    max_triangles: 18_000,
                    source_contributions: true,
                }),
            },
            StudySpec {
                study: WorkbenchStudy {
                    id: "port-optimisation".to_owned(),
                    kind: WorkbenchStudyKind::PortOptimisation,
                    fidelity: FidelityLabel::Reduced,
                    enabled: true,
                },
                inputs: Some(StudyInputs::PortFlareOptimisation {
                    plan: PortFlareOptimisationPlan {
                        driver_id: "midwoofer".to_owned(),
                        chamber_id: "main-box".to_owned(),
                        port_ids: vec!["front-port".to_owned()],
                        n_control_points: 5,
                        throat_min_radius_ratio: 0.72,
                        flare_max_radius_m: 0.042,
                        length_range_m: Some([0.120, 0.220]),
                        target_tuning_hz: 45.0,
                        tuning_tolerance_hz: 2.0,
                        min_airflow_ratio: 0.95,
                        max_compression_db: 1.2,
                        high_drive_voltage_vrms: 11.3,
                        max_tier0_evaluations: 48,
                        tier1_viscothermal_quota: 6,
                        tier2_nonlinear_quota: 0,
                        engine: PortOptimizerEngine::Auto,
                    },
                }),
            },
            StudySpec {
                study: WorkbenchStudy {
                    id: "waveguide-optimisation".to_owned(),
                    kind: WorkbenchStudyKind::Optimise,
                    fidelity: FidelityLabel::Distributed,
                    enabled: true,
                },
                inputs: Some(StudyInputs::WaveguideBaffleOptimisation {
                    plan: WaveguideBaffleOptimisationPlan {
                        driver_id: "tweeter".to_owned(),
                        baseline_guide,
                        mouth_radius_bounds_m: [0.040, 0.068],
                        depth_bounds_m: [0.016, 0.034],
                        flare_midpoint_bounds: [0.30, 0.72],
                        phase_plug_radius_bounds_m: Some([0.005, 0.011]),
                        driver_y_bounds_m: Some([0.275, 0.315]),
                        target_beamwidth_deg: 110.0,
                        beamwidth_tolerance_deg: 12.0,
                        terminal_voltage_vrms: 2.83,
                        stage1_frequencies_hz: log_frequencies(1_800.0, 18_000.0, 12),
                        max_stage1_evaluations: 18,
                        stage2_cabinet_frequencies_hz: vec![1_500.0, 2_200.0, 3_500.0],
                    },
                }),
            },
            StudySpec {
                study: WorkbenchStudy {
                    id: "crossover-optimisation".to_owned(),
                    kind: WorkbenchStudyKind::Optimise,
                    fidelity: FidelityLabel::Distributed,
                    enabled: true,
                },
                inputs: Some(StudyInputs::CoupledCrossoverOptimisation {
                    plan: CoupledCrossoverOptimisationPlan {
                        radiation_study_id: "product-radiation".to_owned(),
                        acoustic_coupling: AcousticLoadCoupling::MultiportBemAndEnclosure,
                        search_mode: CrossoverSearchMode::PassiveRlc {
                            variables: vec![
                                ContinuousComponentVariable {
                                    component_id: "L1_wf".to_owned(),
                                    property: ComponentProperty::InductanceH,
                                    min_value: 0.0008,
                                    max_value: 0.0030,
                                    relative_tolerance: 0.05,
                                },
                                ContinuousComponentVariable {
                                    component_id: "C1_wf".to_owned(),
                                    property: ComponentProperty::CapacitanceF,
                                    min_value: 0.000_004_7,
                                    max_value: 0.000_022,
                                    relative_tolerance: 0.05,
                                },
                                ContinuousComponentVariable {
                                    component_id: "C2_tw".to_owned(),
                                    property: ComponentProperty::CapacitanceF,
                                    min_value: 0.000_003_3,
                                    max_value: 0.000_012,
                                    relative_tolerance: 0.05,
                                },
                                ContinuousComponentVariable {
                                    component_id: "R_pad_series".to_owned(),
                                    property: ComponentProperty::ResistanceOhm,
                                    min_value: 0.8,
                                    max_value: 5.6,
                                    relative_tolerance: 0.02,
                                },
                            ],
                            standard_series: StandardSeries::E24,
                        },
                        on_axis_weight: 1.0,
                        listening_window_weight: 1.2,
                        pir_weight: 1.0,
                        di_smoothness_weight: 0.5,
                        target_pir_slope_db_per_oct: -0.9,
                        target_band_hz: [80.0, 3_200.0],
                        limits: CrossoverLimits {
                            minimum_impedance_ohm: 3.5,
                            maximum_impedance_phase_degrees: 50.0,
                            maximum_source_current_arms: 4.0,
                            maximum_port_peak_mach: 0.048,
                            driver_peak_excursion_m,
                            component_ratings,
                        },
                        max_evaluations: 40,
                    },
                }),
            },
            StudySpec {
                study: WorkbenchStudy {
                    id: "cabinet-bracing".to_owned(),
                    kind: WorkbenchStudyKind::Optimise,
                    fidelity: FidelityLabel::Reduced,
                    enabled: true,
                },
                inputs: Some(StudyInputs::CabinetVibroacoustic {
                    plan: CabinetBracingOptimisationPlan {
                        driver_id: "midwoofer".to_owned(),
                        chamber_id: "main-box".to_owned(),
                        wall_material_id: "mdf".to_owned(),
                        baseline_wall_thickness_m: 0.015,
                        candidate_wall_thicknesses_m: vec![0.015, 0.018, 0.022],
                        candidate_brace_counts: vec![0, 1, 2],
                        brace_open_area_bounds: [0.45, 0.72],
                        lining_thickness_m: 0.025,
                        lining_flow_resistivity_pa_s_per_m2: 8_000.0,
                        linear_grid_step_and_max_hz: [10.0, 800.0],
                        voltage_vrms: 2.83,
                        max_volume_loss_fraction: 0.14,
                    },
                }),
            },
            StudySpec {
                study: WorkbenchStudy {
                    id: "large-signal".to_owned(),
                    kind: WorkbenchStudyKind::LargeSignal,
                    fidelity: FidelityLabel::Lumped,
                    enabled: true,
                },
                inputs: Some(StudyInputs::LargeSignalSystem {
                    plan: LargeSignalSystemPlan {
                        driver_id: "midwoofer".to_owned(),
                        system_study_id: Some("passive-system".to_owned()),
                        baseline_voltage_vrms: 0.90,
                        test_voltages_vrms: vec![2.83, 8.95, 16.0],
                        frequencies_hz: log_frequencies(30.0, 2_000.0, 24),
                        harmonic_bandwidth_hz: 20_000.0,
                        max_harmonic_order: 5,
                        observation_distance_m: 1.0,
                        nonlinear_thermal: DriverNonlinearThermalSpec::default(),
                    },
                }),
            },
            StudySpec {
                study: WorkbenchStudy {
                    id: "woofer-breakup".to_owned(),
                    kind: WorkbenchStudyKind::Breakup,
                    fidelity: FidelityLabel::Distributed,
                    enabled: true,
                },
                inputs: Some(StudyInputs::Breakup {
                    plan: BreakupStudyPlan {
                        driver_id: "midwoofer".to_owned(),
                        material_id: "cone_paper".to_owned(),
                        inner_radius_m: 0.019,
                        outer_radius_m: 0.066,
                        cone_depth_m: 0.024,
                        thickness_m: 0.000_55,
                        surround_width_m: 0.011,
                        target_crossover_hz: 2_000.0,
                        frequencies_hz: log_frequencies(200.0, 8_000.0, 36),
                        optimize_thickness_range_m: Some([0.000_40, 0.000_90]),
                    },
                }),
            },
            StudySpec {
                study: WorkbenchStudy {
                    id: "woofer-motor".to_owned(),
                    kind: WorkbenchStudyKind::Motor,
                    fidelity: FidelityLabel::Distributed,
                    enabled: true,
                },
                inputs: Some(StudyInputs::MotorField {
                    study: MotorStudy {
                        motor_id: "midwoofer-motor".to_owned(),
                        material_model: MaterialModel::RegionPermeability,
                        bias_current_a: [0.0, 0.0],
                        domain: Domain {
                            outer_radius_m: 0.10,
                            axial_domain_m: [-0.06, 0.06],
                        },
                        resolution: Resolution {
                            maximum_cell_size_m: 0.004,
                            subdivisions_per_strip: 3,
                            maximum_nodes: 60_000,
                            quadrature_order: 4,
                            maximum_quadrature_states: 2_000_000,
                        },
                        config: MotorSolverConfig {
                            continuation_steps: 4,
                            maximum_iterations: 40,
                            maximum_backtracks: 12,
                            exterior_grading_length_m: Some(0.01),
                            bias_initialization_subdivisions: Some(2),
                        },
                    },
                }),
            },
        ],
        imports: Vec::new(),
    }
}

/// Starter template: 5.25" + 1" DIY 2-Way Sealed Compact Studio Monitor.
#[must_use]
pub fn two_way_sealed_monitor() -> ProjectDocument {
    let mut doc = two_way_vented_waveguide();
    doc.name = "DIY 2-Way Sealed Compact Monitor".to_owned();
    doc.product.cabinet = Some(CabinetGeometry {
        outer_size_m: [0.185, 0.310, 0.235],
        wall_thickness_m: Some(0.018),
    });
    doc.product.chambers[0].volume_m3 = 0.010;
    doc.product.ports.clear();
    doc.product.drivers[0].position_m = Some([0.0, 0.115, 0.0]);
    doc.product.drivers[0].rear_interface_position_m = Some([0.0, 0.115, -0.018]);
    doc.product.drivers[0].lumped.sd_m2 = 0.0092;
    doc.product.drivers[0].lumped.mms_kg = 0.0098;
    doc.product.drivers[1].position_m = Some([0.0, 0.240, 0.0]);
    doc.product.drivers[1].rear_interface_position_m = Some([0.0, 0.240, -0.018]);
    doc.studies
        .retain(|s| !matches!(s.inputs, Some(StudyInputs::PortFlareOptimisation { .. })));
    for spec in &mut doc.studies {
        if let Some(StudyInputs::PassiveRadiation { axis_height_m, .. }) = &mut spec.inputs {
            *axis_height_m = 0.240;
        }
        if let Some(StudyInputs::WaveguideBaffleOptimisation { plan }) = &mut spec.inputs {
            plan.driver_y_bounds_m = Some([0.220, 0.265]);
        }
    }
    doc
}

/// Starter template: 12" + 5" + 1" DIY 3-Way Paired-Flared-Port Floorstander with Contour Switches.
#[must_use]
pub fn three_way_flared_port_floorstander() -> ProjectDocument {
    let circuit = PassiveCircuit {
        source_nodes: [1, 0],
        elements: vec![
            // Woofer low-pass (~320 Hz)
            CircuitElement {
                id: "L_wf".to_owned(),
                nodes: [1, 2],
                law: ElementLaw::Inductor {
                    inductance_h: 0.0039,
                    resistance_ohm: 0.22,
                },
            },
            CircuitElement {
                id: "C_wf_shunt".to_owned(),
                nodes: [2, 0],
                law: ElementLaw::Capacitor {
                    capacitance_f: 0.000_068,
                    resistance_ohm: 0.05,
                },
            },
            // Midrange band-pass (320 Hz .. 2.0 kHz)
            CircuitElement {
                id: "C_mid_hp".to_owned(),
                nodes: [1, 4],
                law: ElementLaw::Capacitor {
                    capacitance_f: 0.000_047,
                    resistance_ohm: 0.05,
                },
            },
            CircuitElement {
                id: "L_mid_lp".to_owned(),
                nodes: [4, 5],
                law: ElementLaw::Inductor {
                    inductance_h: 0.000_56,
                    resistance_ohm: 0.16,
                },
            },
            CircuitElement {
                id: "R_mid_pad".to_owned(),
                nodes: [5, 6],
                law: ElementLaw::Resistor {
                    resistance_ohm: 1.8,
                },
            },
            // Tweeter high-pass (~2.0 kHz)
            CircuitElement {
                id: "C_tw_hp".to_owned(),
                nodes: [1, 7],
                law: ElementLaw::Capacitor {
                    capacitance_f: 0.000_005_6,
                    resistance_ohm: 0.05,
                },
            },
            CircuitElement {
                id: "L_tw_shunt".to_owned(),
                nodes: [7, 0],
                law: ElementLaw::Inductor {
                    inductance_h: 0.000_39,
                    resistance_ohm: 0.18,
                },
            },
        ],
        drivers: vec![
            DriverTerminals {
                driver_id: "woofer".to_owned(),
                nodes: [3, 0],
            },
            DriverTerminals {
                driver_id: "midrange".to_owned(),
                nodes: [6, 0],
            },
            DriverTerminals {
                driver_id: "tweeter".to_owned(),
                nodes: [8, 0],
            },
        ],
        controls: vec![
            // LF series-capacitor-assisted vs unassisted alignment switch
            SwitchControl {
                id: "lf_contour".to_owned(),
                positions: vec![
                    SwitchPosition {
                        id: "neutral".to_owned(),
                        elements: vec![CircuitElement {
                            id: "C_lf_assist_0".to_owned(),
                            nodes: [2, 3],
                            law: ElementLaw::Capacitor {
                                capacitance_f: 0.000_680,
                                resistance_ohm: 0.03,
                            },
                        }],
                    },
                    SwitchPosition {
                        id: "plus_2db".to_owned(),
                        elements: vec![CircuitElement {
                            id: "W_lf_bypass".to_owned(),
                            nodes: [2, 3],
                            law: ElementLaw::Wire,
                        }],
                    },
                ],
            },
            // HF contour trim switch
            SwitchControl {
                id: "hf_tilt".to_owned(),
                positions: vec![
                    SwitchPosition {
                        id: "minus_2db".to_owned(),
                        elements: vec![CircuitElement {
                            id: "R_hf_m2".to_owned(),
                            nodes: [7, 8],
                            law: ElementLaw::Resistor {
                                resistance_ohm: 3.3,
                            },
                        }],
                    },
                    SwitchPosition {
                        id: "neutral".to_owned(),
                        elements: vec![CircuitElement {
                            id: "R_hf_0".to_owned(),
                            nodes: [7, 8],
                            law: ElementLaw::Resistor {
                                resistance_ohm: 1.8,
                            },
                        }],
                    },
                    SwitchPosition {
                        id: "plus_2db".to_owned(),
                        elements: vec![CircuitElement {
                            id: "R_hf_p2".to_owned(),
                            nodes: [7, 8],
                            law: ElementLaw::Resistor {
                                resistance_ohm: 0.68,
                            },
                        }],
                    },
                ],
            },
        ],
    };

    let mut component_ratings = BTreeMap::new();
    for el in crate::crossover_campaign::components(&circuit) {
        component_ratings.insert(el.id.clone(), default_rating());
    }
    let mut driver_peak_excursion_m = BTreeMap::new();
    driver_peak_excursion_m.insert("woofer".to_owned(), 0.011);
    driver_peak_excursion_m.insert("midrange".to_owned(), 0.0045);
    driver_peak_excursion_m.insert("tweeter".to_owned(), 0.0012);

    let drive = UiDrive {
        voltage_vrms: 2.83,
        start_hz: 28.0,
        end_hz: 1_900.0,
        points: 25,
    };

    ProjectDocument {
        schema_version: PROJECT_SCHEMA_VERSION,
        name: "DIY 3-Way Paired-Port Floorstander".to_owned(),
        product: SpeakerProduct {
            motors: vec![default_woofer_motor("woofer")],
            passive_circuit: Some(circuit),
            cabinet: Some(CabinetGeometry {
                outer_size_m: [0.360, 0.880, 0.340],
                wall_thickness_m: Some(0.025),
            }),
            drivers: vec![
                Driver {
                    id: "woofer".to_owned(),
                    position_m: Some([0.0, 0.310, 0.0]),
                    rear_interface_position_m: Some([0.0, 0.310, -0.025]),
                    normal: [0.0, 0.0, 1.0],
                    lumped: UiDriver {
                        re_ohm: 3.4,
                        le_h: 0.000_68,
                        bl_t_m: 12.4,
                        mms_kg: 0.068,
                        cms_m_per_n: 0.000_38,
                        rms_n_s_per_m: 1.95,
                        sd_m2: 0.0510,
                        xmax_m: 0.011,
                    },
                    rear_chamber_id: "woofer-chamber".to_owned(),
                },
                Driver {
                    id: "midrange".to_owned(),
                    position_m: Some([-0.065, 0.625, 0.0]),
                    rear_interface_position_m: Some([-0.065, 0.625, -0.025]),
                    normal: [0.0, 0.0, 1.0],
                    lumped: UiDriver {
                        re_ohm: 5.8,
                        le_h: 0.000_22,
                        bl_t_m: 5.9,
                        mms_kg: 0.0078,
                        cms_m_per_n: 0.000_54,
                        rms_n_s_per_m: 0.62,
                        sd_m2: 0.0085,
                        xmax_m: 0.0045,
                    },
                    rear_chamber_id: "midrange-subchamber".to_owned(),
                },
                Driver {
                    id: "tweeter".to_owned(),
                    position_m: Some([0.055, 0.745, 0.0]),
                    rear_interface_position_m: Some([0.055, 0.745, -0.025]),
                    normal: [0.0, 0.0, 1.0],
                    lumped: UiDriver {
                        re_ohm: 4.6,
                        le_h: 0.000_03,
                        bl_t_m: 3.1,
                        mms_kg: 0.000_30,
                        cms_m_per_n: 0.000_09,
                        rms_n_s_per_m: 0.20,
                        sd_m2: 0.000_62,
                        xmax_m: 0.0012,
                    },
                    rear_chamber_id: "tweeter-cup".to_owned(),
                },
            ],
            chambers: vec![
                Chamber {
                    id: "woofer-chamber".to_owned(),
                    volume_m3: 0.068,
                    geometry: None,
                },
                Chamber {
                    id: "midrange-subchamber".to_owned(),
                    volume_m3: 0.0045,
                    geometry: None,
                },
                Chamber {
                    id: "tweeter-cup".to_owned(),
                    volume_m3: 0.000_18,
                    geometry: None,
                },
            ],
            ports: vec![
                Port {
                    id: "port-left".to_owned(),
                    chamber_id: "woofer-chamber".to_owned(),
                    position_m: Some([-0.085, 0.090, 0.0]),
                    radius_m: 0.032,
                    length_m: 0.210,
                    end_correction_m: 0.046,
                    wall_thickness_m: Some(0.004),
                },
                Port {
                    id: "port-right".to_owned(),
                    chamber_id: "woofer-chamber".to_owned(),
                    position_m: Some([0.085, 0.090, 0.0]),
                    radius_m: 0.032,
                    length_m: 0.210,
                    end_correction_m: 0.046,
                    wall_thickness_m: Some(0.004),
                },
            ],
        },
        studies: vec![
            StudySpec {
                study: WorkbenchStudy {
                    id: "passive-system".to_owned(),
                    kind: WorkbenchStudyKind::EnclosureSystem,
                    fidelity: FidelityLabel::Lumped,
                    enabled: true,
                },
                inputs: Some(StudyInputs::PassiveSystem {
                    drive,
                    frequency_spacing: FrequencySpacing::Logarithmic,
                    switch_states: vec![
                        SwitchSetting {
                            control_id: "lf_contour".to_owned(),
                            position_id: "neutral".to_owned(),
                        },
                        SwitchSetting {
                            control_id: "hf_tilt".to_owned(),
                            position_id: "neutral".to_owned(),
                        },
                    ],
                }),
            },
            StudySpec {
                study: WorkbenchStudy {
                    id: "product-radiation".to_owned(),
                    kind: WorkbenchStudyKind::ProductRadiation,
                    fidelity: FidelityLabel::Distributed,
                    enabled: true,
                },
                inputs: Some(StudyInputs::PassiveRadiation {
                    crossover_campaign: None,
                    all_switch_states: true,
                    decay: None,
                    system_study_id: "passive-system".to_owned(),
                    observation_distance_m: 2.0,
                    reported_distance_m: 1.0,
                    axis_height_m: 0.745,
                    cabinet_specific_impedance_pa_s_per_m: 1.0e7,
                    mesh_frequency_hz: None,
                    mesh_subdivision_levels: 0,
                    max_triangles: 20_000,
                    source_contributions: true,
                }),
            },
            StudySpec {
                study: WorkbenchStudy {
                    id: "paired-port-optimisation".to_owned(),
                    kind: WorkbenchStudyKind::PortOptimisation,
                    fidelity: FidelityLabel::Reduced,
                    enabled: true,
                },
                inputs: Some(StudyInputs::PortFlareOptimisation {
                    plan: PortFlareOptimisationPlan {
                        driver_id: "woofer".to_owned(),
                        chamber_id: "woofer-chamber".to_owned(),
                        port_ids: vec!["port-left".to_owned(), "port-right".to_owned()],
                        n_control_points: 6,
                        throat_min_radius_ratio: 0.75,
                        flare_max_radius_m: 0.064,
                        length_range_m: Some([0.160, 0.270]),
                        target_tuning_hz: 32.0,
                        tuning_tolerance_hz: 1.5,
                        min_airflow_ratio: 0.95,
                        max_compression_db: 1.0,
                        high_drive_voltage_vrms: 14.2,
                        max_tier0_evaluations: 60,
                        tier1_viscothermal_quota: 8,
                        tier2_nonlinear_quota: 0,
                        engine: PortOptimizerEngine::Auto,
                    },
                }),
            },
            StudySpec {
                study: WorkbenchStudy {
                    id: "crossover-optimisation".to_owned(),
                    kind: WorkbenchStudyKind::Optimise,
                    fidelity: FidelityLabel::Distributed,
                    enabled: true,
                },
                inputs: Some(StudyInputs::CoupledCrossoverOptimisation {
                    plan: CoupledCrossoverOptimisationPlan {
                        radiation_study_id: "product-radiation".to_owned(),
                        acoustic_coupling: AcousticLoadCoupling::MultiportBemAndEnclosure,
                        search_mode: CrossoverSearchMode::PassiveRlc {
                            variables: vec![
                                ContinuousComponentVariable {
                                    component_id: "L_wf".to_owned(),
                                    property: ComponentProperty::InductanceH,
                                    min_value: 0.0022,
                                    max_value: 0.0068,
                                    relative_tolerance: 0.05,
                                },
                                ContinuousComponentVariable {
                                    component_id: "C_mid_hp".to_owned(),
                                    property: ComponentProperty::CapacitanceF,
                                    min_value: 0.000_022,
                                    max_value: 0.000_082,
                                    relative_tolerance: 0.05,
                                },
                                ContinuousComponentVariable {
                                    component_id: "L_mid_lp".to_owned(),
                                    property: ComponentProperty::InductanceH,
                                    min_value: 0.000_33,
                                    max_value: 0.001_2,
                                    relative_tolerance: 0.05,
                                },
                                ContinuousComponentVariable {
                                    component_id: "C_tw_hp".to_owned(),
                                    property: ComponentProperty::CapacitanceF,
                                    min_value: 0.000_003_3,
                                    max_value: 0.000_010,
                                    relative_tolerance: 0.05,
                                },
                            ],
                            standard_series: StandardSeries::E24,
                        },
                        on_axis_weight: 1.0,
                        listening_window_weight: 1.2,
                        pir_weight: 1.0,
                        di_smoothness_weight: 0.6,
                        target_pir_slope_db_per_oct: -0.9,
                        target_band_hz: [50.0, 1_900.0],
                        limits: CrossoverLimits {
                            minimum_impedance_ohm: 3.0,
                            maximum_impedance_phase_degrees: 50.0,
                            maximum_source_current_arms: 6.0,
                            maximum_port_peak_mach: 0.048,
                            driver_peak_excursion_m,
                            component_ratings,
                        },
                        max_evaluations: 40,
                    },
                }),
            },
            StudySpec {
                study: WorkbenchStudy {
                    id: "cabinet-bracing".to_owned(),
                    kind: WorkbenchStudyKind::Optimise,
                    fidelity: FidelityLabel::Reduced,
                    enabled: true,
                },
                inputs: Some(StudyInputs::CabinetVibroacoustic {
                    plan: CabinetBracingOptimisationPlan {
                        driver_id: "woofer".to_owned(),
                        chamber_id: "woofer-chamber".to_owned(),
                        wall_material_id: "mdf".to_owned(),
                        baseline_wall_thickness_m: 0.019,
                        candidate_wall_thicknesses_m: vec![0.019, 0.025],
                        candidate_brace_counts: vec![0, 2, 3],
                        brace_open_area_bounds: [0.45, 0.70],
                        lining_thickness_m: 0.035,
                        lining_flow_resistivity_pa_s_per_m2: 9_000.0,
                        linear_grid_step_and_max_hz: [5.0, 600.0],
                        voltage_vrms: 2.83,
                        max_volume_loss_fraction: 0.15,
                    },
                }),
            },
            StudySpec {
                study: WorkbenchStudy {
                    id: "large-signal".to_owned(),
                    kind: WorkbenchStudyKind::LargeSignal,
                    fidelity: FidelityLabel::Lumped,
                    enabled: true,
                },
                inputs: Some(StudyInputs::LargeSignalSystem {
                    plan: LargeSignalSystemPlan {
                        driver_id: "woofer".to_owned(),
                        system_study_id: Some("passive-system".to_owned()),
                        baseline_voltage_vrms: 0.90,
                        test_voltages_vrms: vec![2.83, 8.95, 17.9],
                        frequencies_hz: log_frequencies(25.0, 1_500.0, 24),
                        harmonic_bandwidth_hz: 20_000.0,
                        max_harmonic_order: 5,
                        observation_distance_m: 1.0,
                        nonlinear_thermal: DriverNonlinearThermalSpec::default(),
                    },
                }),
            },
        ],
        imports: Vec::new(),
    }
}
