//! Showcase mini-app for the `sonium-fem` rotating-machine solver.
//!
//! This crate demonstrates how the planar `A_z` motor stack is
//! driven end to end on the GEO_30MM 12-slot/14-pole machine (the
//! cross-section and material cards exported from
//! eMotres/Motor_Ai_Simulation, see `data/geo30mm.json`): native
//! sliding-band meshing, d-axis calibration from a no-load sweep,
//! current-drive operating points with terminal-work torque,
//! Bertotti/measured-surface iron loss and DC copper loss, a
//! gamma sweep / MTPA search, a steady thermal check on the same
//! mesh, and a centrifugal rotor-stress check with limit speed.
//!
//! It is a showcase, not a product: the geometry is the one pinned
//! machine, and the knobs are operating-point quantities (current,
//! gamma, speed, stack length, turns). Numbers produced here are
//! the same code paths the `sonium-fem` pins tests validate against
//! the Python reference (torque within ~0.5 % on this machine).

// Rust guideline compliant 2026-02-21

use serde_json::Value;
use sonium_fem::basis::PolynomialDegree;
use sonium_fem::physics::electromagnetics::rotating_machine::{
    AzLinearBackend, AzMaterial, AzSolveConfig, BertottiCoefficients, CopperLoss, CopperLossInput,
    DrivePoint, MARKER_AIR, MARKER_COIL_BASE, MARKER_MAGNET_BASE, MARKER_ROTOR, MARKER_SHAFT,
    MARKER_STATOR, MeasuredLossSurface, MechMaterial, MotorMaterials, MotorMesh, MotorMeshOptions,
    MotorPolygons, Phase, RegionHeat, RegionPolygon, RobinSurface, RotorStressProblem,
    RotorStressSolver, SlotWinding, SteelLoss, ThermalProblem, TransientConfig, TransientResult,
    Winding, build_motor_mesh, calibrate_daxis_deg, copper_loss_dc, element_centroids_m,
    heat_sources_from_regions, laminated_bh_curve, marker_mean_temperature_c,
    run_current_drive_transient, solve_steady_thermal, step_voltage_series,
};

const MM: f64 = 1.0e-3;
const GEO30MM_JSON: &str = include_str!("../data/geo30mm.json");

/// The pinned GEO_30MM design (cross-section, winding, materials).
#[derive(Debug, Clone)]
pub struct MotorDesign {
    polygons: MotorPolygons,
    winding: Winding,
    materials: MotorMaterials,
    /// Stack length in metres.
    pub stack_length_m: f64,
    /// Rotor outer radius in metres.
    pub rotor_outer_m: f64,
    /// Stator bore radius in metres.
    pub stator_inner_m: f64,
    /// Stator outer radius in metres.
    pub stator_outer_m: f64,
    /// Number of slots.
    pub num_slots: usize,
    /// Wires per slot of the reference winding.
    pub wires_per_slot: f64,
    nominal_wire_area_m2: f64,
    copper_area_m2: f64,
    tooth_width_m: f64,
    bundle_width_m: f64,
}

/// One current-drive operating point.
#[derive(Debug, Clone, Copy)]
pub struct OperatingPoint {
    /// Terminal phase current in A rms.
    pub i_phase_rms_a: f64,
    /// Current angle from the q axis in electrical degrees
    /// (0 = pure q-axis / MTPA reference of the pinned cases).
    pub gamma_deg: f64,
    /// Rotor speed in rpm.
    pub rpm: f64,
    /// Coil temperature in °C (copper resistivity).
    pub coil_temp_c: f64,
}

impl Default for OperatingPoint {
    fn default() -> Self {
        // The pinned p2_load corner.
        Self {
            i_phase_rms_a: 60.0,
            gamma_deg: 0.0,
            rpm: 15_000.0,
            coil_temp_c: 120.0,
        }
    }
}

/// Solver fidelity knobs for the showcase runs.
#[derive(Debug, Clone, Copy)]
pub struct SimOptions {
    /// Frames per electrical period (at least eight and a divisor of
    /// the ring pitches per period; 12 matches the pinned cases).
    pub steps_per_period: usize,
}

impl Default for SimOptions {
    fn default() -> Self {
        Self {
            steps_per_period: 12,
        }
    }
}

/// Headline numbers of one operating point.
#[derive(Debug, Clone)]
pub struct MotorReport {
    /// Operating point solved.
    pub point: OperatingPoint,
    /// Calibrated d-axis offset in electrical degrees.
    pub daxis_deg: f64,
    /// Signed mean electromagnetic torque in N m (terminal-work estimator).
    pub torque_nm: f64,
    /// Arkkio torque ripple in percent of mean.
    pub torque_ripple_pct: f64,
    /// Total iron loss in watts.
    pub iron_loss_w: f64,
    /// DC copper loss in watts (no AC proximity term).
    pub copper_loss_w: f64,
    /// Peak phase terminal voltage in volts (step-voltage identity).
    pub v_peak_v: f64,
    /// Signed shaft power in watts, positive when delivered to the shaft.
    pub shaft_power_w: f64,
    /// Estimated signed terminal input power, including iron and DC copper losses.
    pub electrical_input_w: f64,
    /// Delivered power divided by input power in the active direction, in percent.
    ///
    /// Returns zero when no useful output is delivered. Only the indicated
    /// iron and DC copper losses are included.
    pub efficiency_pct: f64,
    /// Full field sweep, with frames ordered by increasing mechanical angle.
    pub transient: TransientResult,
}

/// Thermal check outcome at one operating point.
#[derive(Debug, Clone)]
pub struct ThermalReport {
    /// Mean coil temperature in °C.
    pub coil_mean_c: f64,
    /// Mean magnet temperature in °C.
    pub magnet_mean_c: f64,
    /// Mean stator temperature in °C.
    pub stator_mean_c: f64,
    /// Heat leaving through the housing film in watts.
    pub housing_heat_w: f64,
    /// Budget closure error in watts.
    pub heat_residual_w: f64,
}

/// Rotor mechanical check outcome.
#[derive(Debug, Clone)]
pub struct MechReport {
    /// Minimum safety factor at the solved speed.
    pub safety_factor_min: f64,
    /// Marker carrying the minimum safety factor.
    pub limiting_marker: i32,
    /// Estimated speed where SF reaches 1, when found.
    pub limit_speed_rpm: Option<f64>,
    /// Largest radial growth at speed, in metres.
    pub max_radial_growth_m: f64,
}

fn ring(value: &Value, length_unit_m: f64) -> Vec<(f64, f64)> {
    value
        .as_array()
        .expect("ring array")
        .iter()
        .map(|point| {
            let pair = point.as_array().expect("point pair");
            (
                pair[0].as_f64().expect("x") * length_unit_m,
                pair[1].as_f64().expect("y") * length_unit_m,
            )
        })
        .collect()
}

fn polygon(value: &Value, length_unit_m: f64) -> RegionPolygon {
    RegionPolygon {
        marker: 0,
        exterior: ring(&value["exterior"], length_unit_m),
        holes: value["interiors"]
            .as_array()
            .expect("interiors")
            .iter()
            .map(|points| ring(points, length_unit_m))
            .collect(),
    }
}

fn ring_area(points: &[(f64, f64)]) -> f64 {
    points
        .iter()
        .zip(points.iter().cycle().skip(1))
        .map(|(&(x0, y0), &(x1, y1))| x0 * y1 - x1 * y0)
        .sum::<f64>()
        .abs()
        * 0.5
}

impl MotorDesign {
    /// The pinned GEO_30MM machine.
    ///
    /// # Errors
    ///
    /// Returns [`MotorSimError`] if the embedded data does not parse
    /// into valid materials (not expected for the shipped file).
    pub fn geo30mm() -> Result<Self, MotorSimError> {
        let data: Value =
            serde_json::from_str(GEO30MM_JSON).map_err(|e| MotorSimError::Data(e.to_string()))?;
        Self::from_geometry(&data, MM)
    }

    fn from_geometry(data: &Value, length_unit_m: f64) -> Result<Self, MotorSimError> {
        let geo = &data["geo"];
        let polys = &data["polygons_mm"];
        let polygons = MotorPolygons {
            stator: polygon(&polys["stator"][0], length_unit_m),
            rotor: polygon(&polys["rotor"][0], length_unit_m),
            shaft: polygon(&polys["shaft"][0], length_unit_m),
            magnets: polys["magnets"]
                .as_array()
                .expect("magnets")
                .iter()
                .map(|m| polygon(&m["polygon"][0], length_unit_m))
                .collect(),
            coils: polys["coils"]
                .as_array()
                .expect("coils")
                .iter()
                .map(|c| {
                    (
                        c["slot"].as_u64().expect("slot") as usize,
                        polygon(&c["polygon"][0], length_unit_m),
                    )
                })
                .collect(),
            mid_gap_radius_m: data["derived"]["mid_gap_radius_mm"]
                .as_f64()
                .expect("mid gap")
                * length_unit_m,
            outer_radius_m: data["derived"]["outer_boundary_radius_mm"]
                .as_f64()
                .expect("outer radius")
                * length_unit_m,
        };
        let layout: Vec<SlotWinding> = data["winding_layout"]
            .as_array()
            .expect("layout")
            .iter()
            .map(|entry| {
                let pair = entry.as_array().expect("layout entry");
                SlotWinding {
                    phase: match pair[0].as_str().expect("phase") {
                        "A" => Phase::A,
                        "B" => Phase::B,
                        _ => Phase::C,
                    },
                    direction: i8::try_from(pair[1].as_i64().expect("direction"))
                        .expect("direction in i8"),
                }
            })
            .collect();
        let num_slots = layout.len();
        let turns_per_slot = geo["num_wires_per_slot"].as_f64().expect("wires per slot");
        let winding = Winding {
            layout,
            turns_per_slot,
            n_parallel: geo["wire_parallel"]
                .as_f64()
                .expect("winding parallel paths"),
            pole_pairs: data["derived"]["num_poles"].as_u64().expect("pole count") as usize / 2,
        };
        let steel = &data["materials"]["steel_B15AHV950M"];
        let hb: Vec<(f64, f64)> = steel["bh_curve"]
            .as_array()
            .expect("bh curve")
            .iter()
            .map(|p| {
                let pair = p.as_array().expect("bh point");
                (pair[0].as_f64().expect("H"), pair[1].as_f64().expect("B"))
            })
            .collect();
        let kf = steel["stacking_factor"].as_f64().expect("stacking factor");
        let bertotti = BertottiCoefficients {
            kh: steel["core_loss_kh"].as_f64().expect("kh"),
            kc: steel["core_loss_kc"].as_f64().expect("kc"),
            ke: steel["core_loss_ke"].as_f64().expect("ke"),
        };
        let mut frequencies = Vec::new();
        let mut tables = Vec::new();
        for (key, curve) in steel["core_loss_curves"].as_object().expect("loss curves") {
            frequencies.push(
                key.trim_end_matches("Hz")
                    .parse::<f64>()
                    .map_err(|e| MotorSimError::Data(e.to_string()))?,
            );
            tables.push(
                curve
                    .as_array()
                    .expect("loss curve")
                    .iter()
                    .map(|p| {
                        let pair = p.as_array().expect("loss point");
                        (pair[0].as_f64().expect("B"), pair[1].as_f64().expect("p"))
                    })
                    .collect::<Vec<_>>(),
            );
        }
        let surface = MeasuredLossSurface::new(
            &frequencies,
            &tables,
            steel["density"].as_f64().expect("density"),
            steel["core_loss_curve_unit"].as_str() == Some("w_per_kg"),
            bertotti,
        )
        .map_err(|e| MotorSimError::Data(e.to_string()))?;
        let magnet = &data["materials"]["magnet_F45SH_120C"];
        let materials = MotorMaterials {
            steel: AzMaterial::nonlinear(
                laminated_bh_curve(&hb, kf).map_err(|e| MotorSimError::Data(e.to_string()))?,
            ),
            steel_loss: SteelLoss {
                bertotti,
                stacking_factor: kf,
                surface: Some(surface),
            },
            magnet_br_t: magnet["Br"].as_f64().expect("Br"),
            magnet_mu_rec: magnet["mu_rec"].as_f64().expect("mu_rec"),
            magnet_polarity: polys["magnets"]
                .as_array()
                .expect("magnets")
                .iter()
                .map(|m| m["polarity"].as_f64().expect("polarity"))
                .collect(),
            magnet_sigma_s_per_m: magnet["sigma"].as_f64().expect("magnet sigma"),
            shaft_mu_r: data["materials"]["conductor_Aluminium_6061"]["mu_r"]
                .as_f64()
                .unwrap_or(1.0),
            shaft_sigma_s_per_m: data["constants"]["SIGMA_SHAFT"]
                .as_f64()
                .expect("shaft sigma"),
        };
        let copper_area_m2 = polygons
            .coils
            .iter()
            .map(|(_, coil)| {
                ring_area(&coil.exterior)
                    - coil.holes.iter().map(|hole| ring_area(hole)).sum::<f64>()
            })
            .sum();
        let bundle_width_m = geo["wire_width"].as_f64().expect("wire width") * length_unit_m;
        let wire_height_m = geo["wire_height"].as_f64().expect("wire height") * length_unit_m;
        Ok(Self {
            polygons,
            winding,
            materials,
            stack_length_m: data["derived"]["stack_length_mm"].as_f64().expect("stack")
                * length_unit_m,
            rotor_outer_m: data["derived"]["rotor_outer_radius_mm"]
                .as_f64()
                .expect("rotor outer")
                * length_unit_m,
            stator_inner_m: data["derived"]["stator_inner_radius_mm"]
                .as_f64()
                .expect("stator inner")
                * length_unit_m,
            stator_outer_m: data["derived"]["stator_outer_radius_mm"]
                .as_f64()
                .expect("stator outer")
                * length_unit_m,
            num_slots,
            wires_per_slot: turns_per_slot,
            nominal_wire_area_m2: bundle_width_m * wire_height_m,
            copper_area_m2,
            tooth_width_m: geo["tooth_width"].as_f64().expect("tooth width") * length_unit_m,
            bundle_width_m,
        })
    }

    fn copper_loss(&self, point: OperatingPoint) -> CopperLoss {
        copper_loss_dc(&CopperLossInput {
            num_slots: self.num_slots,
            conductors_per_slot: self.wires_per_slot,
            nominal_wire_area_m2: self.nominal_wire_area_m2,
            measured_copper_area_m2: Some(self.copper_area_m2),
            stack_length_m: self.stack_length_m,
            n_parallel: self.winding.n_parallel,
            i_phase_rms_a: point.i_phase_rms_a,
            coil_temp_c: point.coil_temp_c,
            end_factor: 0.0,
            tooth_width_m: self.tooth_width_m,
            bundle_width_m: self.bundle_width_m,
        })
    }

    /// Marker list of every coil wire region (per-wire markers).
    fn coil_markers(&self, motor: &MotorMesh) -> Vec<i32> {
        (0..motor.coil_slot_of_wire.len())
            .map(|wire| MARKER_COIL_BASE + wire as i32)
            .collect()
    }

    /// Marker list of every magnet region.
    fn magnet_markers(&self) -> Vec<i32> {
        (0..self.materials.magnet_polarity.len())
            .map(|index| MARKER_MAGNET_BASE + index as i32)
            .collect()
    }
}

/// A reusable simulator: owns the promoted sliding-band mesh and
/// the calibrated d-axis, so sweeps do not remesh or recalibrate.
pub struct MotorSimulator {
    design: MotorDesign,
    options: SimOptions,
    motor: MotorMesh,
    daxis_deg: Option<f64>,
    linear_backend: AzLinearBackend,
    inexact_newton: bool,
}

impl MotorSimulator {
    /// Builds the native mesh and promotes it to P2.
    ///
    /// # Errors
    ///
    /// Returns [`MotorSimError`] on a meshing failure.
    pub fn new(design: MotorDesign, options: SimOptions) -> Result<Self, MotorSimError> {
        Self::with_mesh_options(design, options, MotorMeshOptions::default())
    }

    /// Builds a P2 simulator using the requested spatial mesh controls.
    ///
    /// Temporal sampling remains controlled by `options`.
    ///
    /// # Errors
    ///
    /// Returns [`MotorSimError`] if meshing or quadratic promotion fails.
    pub fn with_mesh_options(
        design: MotorDesign,
        options: SimOptions,
        mesh_options: MotorMeshOptions,
    ) -> Result<Self, MotorSimError> {
        if options.steps_per_period == 0 {
            return Err(MotorSimError::Design(
                "steps_per_period must be positive".to_string(),
            ));
        }
        if !design.stack_length_m.is_finite() || design.stack_length_m <= 0.0 {
            return Err(MotorSimError::Design(
                "stack_length_m must be finite and positive".to_string(),
            ));
        }
        if !design.rotor_outer_m.is_finite()
            || design.rotor_outer_m <= 0.0
            || !design.stator_inner_m.is_finite()
            || design.stator_inner_m <= design.rotor_outer_m
            || !design.stator_outer_m.is_finite()
            || design.stator_outer_m <= design.stator_inner_m
        {
            return Err(MotorSimError::Design(
                "radii must satisfy 0 < rotor_outer_m < stator_inner_m < stator_outer_m"
                    .to_string(),
            ));
        }
        if !design.wires_per_slot.is_finite() || design.wires_per_slot <= 0.0 {
            return Err(MotorSimError::Design(
                "wires_per_slot must be finite and positive".to_string(),
            ));
        }
        if mesh_options.n_ring == 0
            || mesh_options.n_outer == 0
            || !mesh_options.gap_size_m.is_finite()
            || mesh_options.gap_size_m <= 0.0
            || !mesh_options.iron_size_m.is_finite()
            || mesh_options.iron_size_m <= 0.0
            || !mesh_options.outer_size_m.is_finite()
            || mesh_options.outer_size_m <= 0.0
        {
            return Err(MotorSimError::Design(
                "mesh options must have positive ring counts and finite positive element sizes"
                    .to_string(),
            ));
        }
        let mut motor = build_motor_mesh(&design.polygons, &mesh_options)
            .map_err(|e| MotorSimError::Design(e.to_string()))?;
        motor
            .promote_p2(1.0e-7)
            .map_err(|e| MotorSimError::Design(e.to_string()))?;
        Ok(Self {
            design,
            options,
            motor,
            daxis_deg: None,
            linear_backend: AzLinearBackend::DirectSparse,
            inexact_newton: false,
        })
    }

    /// Returns the sliding-band mesh at its current rotor position.
    ///
    /// Clone this mesh and use [`MotorMesh::set_rotor_shift`] to reconstruct
    /// a reported frame's geometry without changing the simulator state.
    /// Convert its mechanical angle to pitches using [`MotorMesh::shift_angle_deg`].
    pub fn motor_mesh(&self) -> &MotorMesh {
        &self.motor
    }

    /// Select the linear backend for calibration and operating-point solves.
    ///
    /// Changing the backend invalidates the cached d-axis calibration. CUDA
    /// execution requires the `sonium-fem/cuda` feature and fails on unavailable
    /// hardware or unsupported solver settings instead of falling back to CPU.
    pub fn set_linear_backend(&mut self, backend: AzLinearBackend) {
        if self.linear_backend != backend {
            self.linear_backend = backend;
            self.daxis_deg = None;
        }
    }

    /// Select adaptive inner accuracy for iterative Newton solves.
    ///
    /// The outer Newton convergence tolerances remain unchanged. Iterative
    /// backends use residual-based forcing and trust-region safeguards; the
    /// sparse direct backend ignores this setting. Changing it invalidates
    /// the cached d-axis calibration.
    pub fn set_inexact_newton(&mut self, enabled: bool) {
        if self.inexact_newton != enabled {
            self.inexact_newton = enabled;
            self.daxis_deg = None;
        }
    }

    fn transient_config(&self) -> TransientConfig {
        TransientConfig {
            steps_per_period: self.options.steps_per_period,
            stack_length_m: self.design.stack_length_m,
            rotor_outer_m: self.design.rotor_outer_m,
            stator_inner_m: self.design.stator_inner_m,
            solve: AzSolveConfig {
                continuation_steps: 1,
                backend: self.linear_backend,
                inexact_newton: self.inexact_newton,
                ..AzSolveConfig::default()
            },
            demag: None,
        }
    }

    /// Calibrated d-axis offset, from a no-load sweep on first use.
    ///
    /// # Errors
    ///
    /// Propagates transient failures.
    pub fn daxis_deg(&mut self) -> Result<f64, MotorSimError> {
        if let Some(daxis) = self.daxis_deg {
            return Ok(daxis);
        }
        let config = self.transient_config();
        let noload = run_current_drive_transient(
            &mut self.motor,
            PolynomialDegree::P2,
            &self.design.winding,
            &self.design.materials,
            &DrivePoint {
                i_phase_rms_a: 0.0,
                gamma_deg: 0.0,
                daxis_deg: 0.0,
                rpm: 15_000.0,
                coil_temp_c: 120.0,
            },
            &config,
        )?;
        let angles: Vec<f64> = noload.frames.iter().map(|f| f.rotor_angle_deg).collect();
        let psi_a: Vec<f64> = noload.frames.iter().map(|f| f.psi_wb_turn[0]).collect();
        let daxis = calibrate_daxis_deg(&angles, &psi_a, self.design.winding.pole_pairs)
            .map_err(|e| MotorSimError::Design(e.to_string()))?;
        self.daxis_deg = Some(daxis);
        Ok(daxis)
    }

    /// Solves one operating point.
    ///
    /// # Errors
    ///
    /// Propagates transient and post-processing failures.
    pub fn simulate(&mut self, point: OperatingPoint) -> Result<MotorReport, MotorSimError> {
        if !point.i_phase_rms_a.is_finite() || point.i_phase_rms_a < 0.0 {
            return Err(MotorSimError::Design(
                "i_phase_rms_a must be finite and non-negative".to_string(),
            ));
        }
        if !point.gamma_deg.is_finite()
            || !point.rpm.is_finite()
            || !point.coil_temp_c.is_finite()
        {
            return Err(MotorSimError::Design(
                "operating point gamma_deg, rpm, and coil_temp_c must be finite".to_string(),
            ));
        }
        let daxis_deg = self.daxis_deg()?;
        let config = self.transient_config();
        let transient = run_current_drive_transient(
            &mut self.motor,
            PolynomialDegree::P2,
            &self.design.winding,
            &self.design.materials,
            &DrivePoint {
                i_phase_rms_a: point.i_phase_rms_a,
                gamma_deg: point.gamma_deg,
                daxis_deg,
                // The quasi-static field sweep is parameterized by increasing
                // angle; iron loss uses the magnitude of rotation frequency.
                rpm: point.rpm.abs(),
                coil_temp_c: point.coil_temp_c,
            },
            &config,
        )?;
        let iron_loss_w = transient.stator_iron_loss.total_w + transient.rotor_iron_loss.total_w;
        let copper = self.design.copper_loss(point);
        let torque_nm = transient.torque_terminal_work_mean_nm;
        let omega_mech = point.rpm * 2.0 * std::f64::consts::PI / 60.0;
        let (shaft_power_w, electrical_input_w, efficiency_pct) =
            power_balance(torque_nm, omega_mech, iron_loss_w + copper.power_w);
        // Reverse the angular sampling order when time runs along decreasing angle.
        let v_peak_v = if transient.frames.len() > 1 && omega_mech != 0.0 {
            let dt = (transient.frames[1].rotor_angle_deg - transient.frames[0].rotor_angle_deg)
                .to_radians()
                / omega_mech.abs();
            let dts = vec![dt; transient.frames.len()];
            let mut peak = 0.0f64;
            for phase in 0..3 {
                let mut psi: Vec<f64> = transient
                    .frames
                    .iter()
                    .map(|f| f.psi_wb_turn[phase])
                    .collect();
                let mut cur: Vec<f64> = transient
                    .frames
                    .iter()
                    .map(|f| f.currents_a[phase] * self.design.winding.n_parallel)
                    .collect();
                if omega_mech < 0.0 {
                    psi.reverse();
                    cur.reverse();
                }
                let (voltages, _) = step_voltage_series(&psi, &cur, copper.r_phase_ohm, &dts, None)
                    .map_err(|e| MotorSimError::Design(e.to_string()))?;
                peak = peak.max(voltages.iter().map(|v| v.abs()).fold(0.0, f64::max));
            }
            peak
        } else {
            0.0
        };
        Ok(MotorReport {
            point,
            daxis_deg,
            torque_nm,
            torque_ripple_pct: transient.torque_arkkio_metrics.ripple_pct,
            iron_loss_w,
            copper_loss_w: copper.power_w,
            v_peak_v,
            shaft_power_w,
            electrical_input_w,
            efficiency_pct,
            transient,
        })
    }

    /// Solves a list of gamma values at one operating point.
    ///
    /// # Errors
    ///
    /// Propagates the first failing solve.
    pub fn sweep_gamma(
        &mut self,
        point: OperatingPoint,
        gammas_deg: &[f64],
    ) -> Result<Vec<MotorReport>, MotorSimError> {
        gammas_deg
            .iter()
            .map(|&gamma_deg| self.simulate(OperatingPoint { gamma_deg, ..point }))
            .collect()
    }

    /// Golden-section search for the gamma of maximum torque.
    ///
    /// # Errors
    ///
    /// Propagates solve failures.
    pub fn max_torque_gamma(
        &mut self,
        point: OperatingPoint,
        lo_deg: f64,
        hi_deg: f64,
        iterations: usize,
    ) -> Result<MotorReport, MotorSimError> {
        if !lo_deg.is_finite() || !hi_deg.is_finite() || lo_deg > hi_deg {
            return Err(MotorSimError::Design(
                "gamma search bracket must be finite with lo_deg <= hi_deg".to_string(),
            ));
        }
        let inv_phi = (5.0f64.sqrt() - 1.0) / 2.0;
        let (mut a, mut b) = (lo_deg, hi_deg);
        let mut c = b - inv_phi * (b - a);
        let mut d = a + inv_phi * (b - a);
        let mut report_c = self.simulate(OperatingPoint {
            gamma_deg: c,
            ..point
        })?;
        let mut report_d = self.simulate(OperatingPoint {
            gamma_deg: d,
            ..point
        })?;
        for _ in 0..iterations {
            if report_c.torque_nm < report_d.torque_nm {
                a = c;
                c = d;
                report_c = report_d;
                d = a + inv_phi * (b - a);
                report_d = self.simulate(OperatingPoint {
                    gamma_deg: d,
                    ..point
                })?;
            } else {
                b = d;
                d = c;
                report_d = report_c;
                c = b - inv_phi * (b - a);
                report_c = self.simulate(OperatingPoint {
                    gamma_deg: c,
                    ..point
                })?;
            }
        }
        Ok(if report_c.torque_nm >= report_d.torque_nm {
            report_c
        } else {
            report_d
        })
    }

    /// Steady thermal check: region losses mapped onto the mesh,
    /// housing film at the stator outer diameter, shaft bore film.
    ///
    /// Conductivities are showcase values (lamination in-plane,
    /// copper, NdFeB, aluminium shaft, effective gap air); they are
    /// parameters of this check, not fitted data.
    ///
    /// # Errors
    ///
    /// Propagates thermal-solve failures.
    pub fn thermal_check(
        &self,
        report: &MotorReport,
        housing_h_w_per_m2k: f64,
        t_ambient_c: f64,
    ) -> Result<ThermalReport, MotorSimError> {
        if !housing_h_w_per_m2k.is_finite() || housing_h_w_per_m2k <= 0.0 {
            return Err(MotorSimError::Design(
                "housing_h_w_per_m2k must be finite and positive".to_string(),
            ));
        }
        if !t_ambient_c.is_finite() {
            return Err(MotorSimError::Design(
                "t_ambient_c must be finite".to_string(),
            ));
        }
        let mesh = &self.motor.mesh;
        let centroids = element_centroids_m(mesh);
        let (mut k_t, mut keep) = (Vec::with_capacity(mesh.num_elements()), Vec::new());
        for (index, element) in mesh.elements.iter().enumerate() {
            let radius = centroids[index][0].hypot(centroids[index][1]);
            // Drop the far-field air beyond the stator; keep gap and
            // slot air as low-conductivity solid.
            keep.push(!(element.marker == MARKER_AIR && radius > self.design.stator_outer_m));
            k_t.push(match element.marker {
                MARKER_STATOR | MARKER_ROTOR => 25.0,
                MARKER_SHAFT => 167.0,
                MARKER_AIR => 0.09,
                m if m >= MARKER_MAGNET_BASE => 7.6,
                _ => 385.0,
            });
        }
        let q = heat_sources_from_regions(
            mesh,
            &[
                RegionHeat {
                    markers: vec![MARKER_STATOR],
                    watts: report.transient.stator_iron_loss.total_w,
                },
                RegionHeat {
                    markers: vec![MARKER_ROTOR],
                    watts: report.transient.rotor_iron_loss.total_w,
                },
                RegionHeat {
                    markers: self.design.coil_markers(&self.motor),
                    watts: report.copper_loss_w,
                },
            ],
            self.design.stack_length_m,
        );
        let problem = ThermalProblem {
            k_tangential_w_per_mk: k_t,
            k_radial_w_per_mk: None,
            heat_source_w_per_m3: q,
            drop_markers: Vec::new(),
            element_keep: keep,
            surfaces: vec![
                RobinSurface {
                    name: "housing".to_string(),
                    radius_m: self.design.stator_outer_m,
                    radius_tol_m: 5.0e-5,
                    h_w_per_m2k: housing_h_w_per_m2k,
                    t_sink_c: t_ambient_c,
                },
                RobinSurface {
                    name: "shaft_bore".to_string(),
                    radius_m: mesh
                        .nodes
                        .iter()
                        .map(|node| node.x.hypot(node.y))
                        .fold(f64::INFINITY, f64::min),
                    radius_tol_m: 5.0e-5,
                    h_w_per_m2k: housing_h_w_per_m2k,
                    t_sink_c: t_ambient_c,
                },
            ],
            volume_sinks: Vec::new(),
            stack_length_m: self.design.stack_length_m,
        };
        let result = solve_steady_thermal(mesh, &problem)?;
        let mean = |markers: &[i32]| -> f64 {
            let (sum, n) = markers
                .iter()
                .filter_map(|&m| marker_mean_temperature_c(mesh, &result.temperature_c, m))
                .fold((0.0, 0usize), |(sum, n), t| (sum + t, n + 1));
            sum / n.max(1) as f64
        };
        Ok(ThermalReport {
            coil_mean_c: mean(&self.design.coil_markers(&self.motor)),
            magnet_mean_c: mean(&self.design.magnet_markers()),
            stator_mean_c: mean(&[MARKER_STATOR]),
            housing_heat_w: result
                .surfaces
                .first()
                .map_or(0.0, |surface| surface.heat_removed_w),
            heat_residual_w: result.heat_residual_w,
        })
    }

    /// Centrifugal rotor-stress check at `rpm` with uniform
    /// temperature rise `delta_t_k` over the rotor assembly.
    ///
    /// # Errors
    ///
    /// Propagates mechanical-solve failures.
    pub fn mech_check(&self, rpm: f64, delta_t_k: f64) -> Result<MechReport, MotorSimError> {
        if !rpm.is_finite() || !delta_t_k.is_finite() {
            return Err(MotorSimError::Design(
                "rpm and delta_t_k must be finite".to_string(),
            ));
        }
        let steel = MechMaterial::Isotropic {
            youngs_modulus_pa: 200.0e9,
            poisson_ratio: 0.30,
            density_kg_per_m3: 7_650.0,
            thermal_expansion_per_k: 12.0e-6,
            yield_pa: 400.0e6,
        };
        let magnet = MechMaterial::Isotropic {
            youngs_modulus_pa: 160.0e9,
            poisson_ratio: 0.28,
            density_kg_per_m3: 7_500.0,
            thermal_expansion_per_k: 5.0e-6,
            yield_pa: 80.0e6,
        };
        let shaft = MechMaterial::Isotropic {
            youngs_modulus_pa: 69.0e9,
            poisson_ratio: 0.33,
            density_kg_per_m3: 2_700.0,
            thermal_expansion_per_k: 23.0e-6,
            yield_pa: 276.0e6,
        };
        let mut materials: std::collections::BTreeMap<i32, MechMaterial> =
            [(MARKER_ROTOR, steel), (MARKER_SHAFT, shaft)]
                .into_iter()
                .collect();
        for marker in self.design.magnet_markers() {
            materials.insert(marker, magnet);
        }
        let mut drop: Vec<i32> = vec![MARKER_STATOR, MARKER_AIR];
        drop.extend(self.design.coil_markers(&self.motor));
        let problem = RotorStressProblem {
            materials,
            drop_markers: drop,
            delta_t_k: vec![delta_t_k; self.motor.mesh.num_elements()],
        };
        let solver = RotorStressSolver::new(&self.motor.mesh, &problem)?;
        let omega = rpm * 2.0 * std::f64::consts::PI / 60.0;
        let result = solver.solve(omega)?;
        let limiting_marker = result
            .safety_factor_by_marker
            .iter()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(0, |entry| entry.0);
        Ok(MechReport {
            safety_factor_min: result.safety_factor_min,
            limiting_marker,
            limit_speed_rpm: solver.limit_speed_rpm(rpm)?,
            max_radial_growth_m: result.max_radial_growth_m,
        })
    }
}

/// Returns signed shaft and terminal powers with conversion efficiency.
fn power_balance(torque_nm: f64, omega_rad_s: f64, losses_w: f64) -> (f64, f64, f64) {
    let shaft_w = torque_nm * omega_rad_s;
    let terminal_w = shaft_w + losses_w;
    let efficiency_pct = if shaft_w > 0.0 && terminal_w > 0.0 {
        100.0 * shaft_w / terminal_w
    } else if terminal_w < 0.0 && shaft_w < 0.0 {
        100.0 * terminal_w / shaft_w
    } else {
        0.0
    };
    (shaft_w, terminal_w, efficiency_pct)
}

/// Failure of a showcase motor simulation.
#[derive(Debug, thiserror::Error)]
pub enum MotorSimError {
    /// Embedded design data did not parse or validate.
    #[error("invalid motor design data: {0}")]
    Data(String),
    /// Design construction failed.
    #[error("motor design failure: {0}")]
    Design(String),
    /// A transient solve failed.
    #[error(transparent)]
    Transient(#[from] sonium_fem::physics::electromagnetics::rotating_machine::TransientError),
    /// The thermal check failed.
    #[error(transparent)]
    Thermal(#[from] sonium_fem::physics::electromagnetics::rotating_machine::ThermalError),
    /// The mechanical check failed.
    #[error(transparent)]
    Mech(#[from] sonium_fem::physics::electromagnetics::rotating_machine::MechError),
}

#[cfg(test)]
mod tests {
    use super::*;

    // Retain the fixture's field names while representing its linear geometry in SI.
    fn metre_geometry() -> MotorDesign {
        fn scale_polygon(polygon: &mut Value) {
            let convert = |ring: &mut Value| {
                for pair in ring.as_array_mut().unwrap() {
                    for coordinate in pair.as_array_mut().unwrap() {
                        *coordinate = Value::from(coordinate.as_f64().unwrap() * MM);
                    }
                }
            };
            convert(&mut polygon["exterior"]);
            for hole in polygon["interiors"].as_array_mut().unwrap() {
                convert(hole);
            }
        }

        let mut data: Value = serde_json::from_str(GEO30MM_JSON).unwrap();
        for field in ["wire_width", "wire_height", "tooth_width"] {
            let value = &mut data["geo"][field];
            *value = Value::from(value.as_f64().unwrap() * MM);
        }
        for (key, value) in data["derived"].as_object_mut().unwrap() {
            if key.ends_with("_mm") {
                *value = Value::from(value.as_f64().unwrap() * MM);
            }
        }
        let polygons = &mut data["polygons_mm"];
        for field in ["stator", "rotor", "shaft"] {
            scale_polygon(&mut polygons[field][0]);
        }
        for field in ["magnets", "coils"] {
            for entry in polygons[field].as_array_mut().unwrap() {
                scale_polygon(&mut entry["polygon"][0]);
            }
        }
        MotorDesign::from_geometry(&data, 1.0).unwrap()
    }

    #[test]
    fn coil_loss_geometry_is_invariant_under_unit_conversion() {
        let mm = MotorDesign::geo30mm().unwrap();
        let si = metre_geometry();
        let point = OperatingPoint::default();
        assert!((mm.copper_area_m2 - 72.0e-6).abs() < 1e-15);
        assert_eq!(si.copper_loss(point), mm.copper_loss(point));
        assert_eq!(si.polygons.coils, mm.polygons.coils);

        let mut larger = mm.clone();
        larger.copper_area_m2 *= 2.0;
        assert!(
            (larger.copper_loss(point).power_w * 2.0 - mm.copper_loss(point).power_w).abs() < 1e-12
        );
    }

    #[test]
    fn shaft_and_electrical_powers_close_in_each_quadrant() {
        for (torque, speed, shaft, electrical) in [
            (1.0, 100.0, 100.0, 110.0),
            (-1.0, -100.0, 100.0, 110.0),
            (-1.0, 100.0, -100.0, -90.0),
            (1.0, -100.0, -100.0, -90.0),
            (1.0, 0.0, 0.0, 10.0),
            (-1.0, 5.0, -5.0, 5.0),
        ] {
            let flow = power_balance(torque, speed, 10.0);
            assert_eq!((flow.0, flow.1), (shaft, electrical));
            let efficiency = match (shaft, electrical) {
                (100.0, _) => 100.0 / 1.1,
                (-100.0, _) => 90.0,
                _ => 0.0,
            };
            assert!((flow.2 - efficiency).abs() < 1e-12);
        }
    }

    fn coarse_evidence_mesh() -> MotorMeshOptions {
        MotorMeshOptions {
            n_ring: 420,
            n_outer: 90,
            gap_size_m: 1.6e-4,
            iron_size_m: 1.5e-3,
            outer_size_m: 3.0e-3,
            ..MotorMeshOptions::default()
        }
    }

    #[test]
    #[ignore = "full motor field experiment with opposite torque"]
    fn motor_power_ledger_preserves_direction() {
        let point = OperatingPoint::default();
        let design = MotorDesign::geo30mm().unwrap();
        let mesh = coarse_evidence_mesh();
        let mut coarse = MotorSimulator::with_mesh_options(
            design.clone(),
            SimOptions {
                steps_per_period: 10,
            },
            mesh,
        )
        .unwrap();
        let mut signatures = Vec::new();
        for gamma_deg in [0.0, 180.0] {
            let point = OperatingPoint { gamma_deg, ..point };
            let original = coarse.simulate(point).unwrap();
            assert_eq!(
                original.torque_nm,
                original.transient.torque_terminal_work_mean_nm
            );
            let power_inferred =
                original.electrical_input_w - original.iron_loss_w - original.copper_loss_w;
            assert!((power_inferred - original.shaft_power_w).abs() < 1e-10);
            let expected_efficiency = if original.shaft_power_w > 0.0 {
                100.0 * original.shaft_power_w / original.electrical_input_w
            } else {
                100.0 * original.electrical_input_w.min(0.0) / original.shaft_power_w
            };
            assert!((original.efficiency_pct - expected_efficiency).abs() < 1e-10);
            assert!((0.0..=100.0).contains(&original.efficiency_pct));
            assert!(original.torque_nm.abs() > 0.005);
            let flux_torque = original.transient.torque_flux_linkage_mean_nm;
            let arkkio_torque = original.transient.torque_arkkio_nm.iter().sum::<f64>()
                / original.transient.torque_arkkio_nm.len() as f64;
            eprintln!(
                "gamma_deg={gamma_deg} flux_torque_nm={flux_torque} arkkio_torque_nm={arkkio_torque}"
            );
            let frames = &original.transient.frames;
            let omega = point.rpm * std::f64::consts::TAU / 60.0;
            let dt = (frames[1].rotor_angle_deg - frames[0].rotor_angle_deg).to_radians() / omega;
            let resistance = coarse.design.copper_loss(point).r_phase_ohm;
            let mut midpoint_terminal = 0.0;
            let mut midpoint_copper = 0.0;
            for phase in 0..3 {
                let linkage = frames
                    .iter()
                    .map(|frame| frame.psi_wb_turn[phase])
                    .collect::<Vec<_>>();
                let current = frames
                    .iter()
                    .map(|frame| frame.currents_a[phase] * coarse.design.winding.n_parallel)
                    .collect::<Vec<_>>();
                let (voltage, current) = step_voltage_series(
                    &linkage,
                    &current,
                    resistance,
                    &vec![dt; frames.len()],
                    None,
                )
                .unwrap();
                for (voltage, current) in voltage.into_iter().zip(current) {
                    midpoint_terminal += voltage * current / frames.len() as f64;
                    midpoint_copper += resistance * current * current / frames.len() as f64;
                }
            }
            assert!((midpoint_terminal - midpoint_copper - omega * flux_torque).abs() < 1e-8);
            eprintln!(
                "gamma_deg={gamma_deg} period_average_terminal_w={midpoint_terminal} period_average_copper_w={midpoint_copper}"
            );
            signatures.push([original.shaft_power_w, flux_torque, arkkio_torque]);
            eprintln!(
                "gamma_deg={gamma_deg} torque_nm={} shaft_power_w={} electrical_input_w={} iron_loss_w={} copper_loss_w={} ripple_pct={} v_peak_v={}",
                original.torque_nm,
                original.shaft_power_w,
                original.electrical_input_w,
                original.iron_loss_w,
                original.copper_loss_w,
                original.torque_ripple_pct,
                original.v_peak_v,
            );
        }

        for (label, (forward, reverse)) in ["shaft power", "flux-linkage torque", "Arkkio torque"]
            .into_iter()
            .zip(signatures[0].into_iter().zip(signatures[1]))
        {
            assert!(
                forward * reverse < 0.0,
                "{label} must reverse with current angle"
            );
        }
    }

    #[test]
    #[ignore = "full motor field experiment with spatial and temporal refinement"]
    fn motor_ripple_and_voltage_refinement() {
        let design = MotorDesign::geo30mm().unwrap();
        let mesh = coarse_evidence_mesh();
        let point = OperatingPoint::default();
        let mut coarse = MotorSimulator::with_mesh_options(
            design.clone(),
            SimOptions {
                steps_per_period: 12,
            },
            mesh,
        )
        .unwrap();
        let baseline = coarse.simulate(point).unwrap();
        let controls = MotorMeshOptions {
            n_ring: mesh.n_ring * 2,
            n_outer: mesh.n_outer * 2,
            gap_size_m: mesh.gap_size_m * 0.5,
            iron_size_m: mesh.iron_size_m * 0.5,
            outer_size_m: mesh.outer_size_m * 0.5,
            ..mesh
        };
        let mut refined = MotorSimulator::with_mesh_options(
            design,
            SimOptions {
                steps_per_period: 24,
            },
            controls,
        )
        .unwrap();
        let result = refined.simulate(point).unwrap();
        assert_eq!(result.transient.frames.len(), 24);
        for (label, initial, refined) in [
            ("mean torque (N m)", baseline.torque_nm, result.torque_nm),
            (
                "torque ripple (%)",
                baseline.torque_ripple_pct,
                result.torque_ripple_pct,
            ),
            ("peak phase voltage (V)", baseline.v_peak_v, result.v_peak_v),
        ] {
            assert!(initial.is_finite() && refined.is_finite());
            eprintln!(
                "{label} coarse={initial:.9e} refined={refined:.9e} change={:.9e}",
                refined - initial
            );
        }
    }

    #[test]
    fn custom_mesh_controls_refine_the_motor_and_preserve_the_step_plan() {
        let design = MotorDesign::geo30mm().unwrap();
        let coarse = MotorSimulator::new(design.clone(), SimOptions::default()).unwrap();
        let mut controls = MotorMeshOptions::default();
        controls.n_ring *= 2;
        controls.n_outer *= 2;
        controls.gap_size_m *= 0.5;
        controls.iron_size_m *= 0.5;
        controls.outer_size_m *= 0.5;
        let refined =
            MotorSimulator::with_mesh_options(design, SimOptions::default(), controls).unwrap();
        assert_eq!(
            refined.options.steps_per_period,
            coarse.options.steps_per_period
        );
        assert_eq!(
            refined.motor.ring_nodes.len(),
            2 * coarse.motor.ring_nodes.len()
        );
        assert!(refined.motor.mesh.num_nodes() > coarse.motor.mesh.num_nodes());
    }

    #[test]
    fn geo30mm_loads_and_meshes() {
        let design = MotorDesign::geo30mm().expect("design loads");
        assert_eq!(design.num_slots, 12);
        assert_eq!(design.winding.pole_pairs, 7);
        assert!((design.stack_length_m - 0.010).abs() < 1.0e-12);
        let simulator = MotorSimulator::new(design, SimOptions::default()).expect("mesh builds");
        assert_eq!(simulator.motor.ring_nodes.len() % 2, 0, "P2 ring doubled");
        assert!(simulator.motor.mesh.num_elements() > 10_000);
    }

    #[test]
    fn mech_check_reports_a_safety_factor() {
        let design = MotorDesign::geo30mm().expect("design loads");
        let simulator = MotorSimulator::new(design, SimOptions::default()).expect("mesh builds");
        // Pure centrifugal load on a 9 mm rotor at 15000 rpm is a
        // sub-MPa stress state; the check must clear SF 1 by far.
        let mech = simulator.mech_check(15_000.0, 0.0).expect("mech check");
        assert!(
            mech.safety_factor_min > 1.0,
            "rotor should be safe at 15000 rpm, SF {}",
            mech.safety_factor_min
        );
        assert!(mech.max_radial_growth_m > 0.0);
        // The bonded model's thermal mismatch (magnet alpha below
        // iron's) loads the magnets in tension at temperature; the
        // reference models pocket contact instead, so here it is
        // only asserted to degrade the factor, not to clear it.
        let hot = simulator
            .mech_check(15_000.0, 80.0)
            .expect("hot mech check");
        assert!(
            hot.safety_factor_min < mech.safety_factor_min,
            "thermal mismatch should degrade SF: {} vs {}",
            hot.safety_factor_min,
            mech.safety_factor_min
        );
    }
}
