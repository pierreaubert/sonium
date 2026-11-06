//! Couple resolved linear guide loads to cold small-signal driver networks.
//!
//! The source remains a rigid planar piston. Its area must equal the driver's
//! effective piston area: no implicit compression chamber or area transformer
//! is introduced. Both the guide and modeling APIs use RMS `exp(+iωt)` phasors.
//! Consequently this boundary needs no conjugation (unlike the BEM boundary).
//!
//! The prescribed-velocity solution supplies the acoustic input impedance.
//! Loading the existing driver network determines a frequency-dependent complex
//! velocity. Linear superposition then scales every saved acoustic field by
//! that velocity divided by the basis velocity; no new acoustic solve occurs.
//! This does not qualify the basis mesh, termination, driver data, or geometry.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use serde::Serialize;
use sha2::{Digest, Sha256};
use sonium_sim_speaker_modeling::{
    SpeakerDriverStudy,
    driver_model::{DriveTransferPoint, DriverModel},
};
use sonium_speaker_contract::guide::{GuidePoint, GuideRun};
use std::{backtrace::Backtrace, fmt};

// Area matching is a numerical identity check, not a manufacturing tolerance.
const AREA_RELATIVE_LIMIT: f64 = 1e-10;
// Match the basis solver's RMS-work gate; network equations use a tighter gate.
const POWER_RELATIVE_LIMIT: f64 = 1e-8;
const EQUATION_RELATIVE_LIMIT: f64 = 1e-10;

/// Invalid coupling inputs or a failed network/field consistency check.
#[derive(Debug)]
pub struct Error {
    message: String,
    backtrace: Backtrace,
}
impl Error {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            backtrace: Backtrace::capture(),
        }
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)?;
        if self.backtrace.status() == std::backtrace::BacktraceStatus::Captured {
            write!(f, "\n{}", self.backtrace)?;
        }
        Ok(())
    }
}
impl std::error::Error for Error {}

use sonium_speaker_contract::guide_driver::{Archive, DriveOverride};
#[doc(inline)]
pub use sonium_speaker_contract::guide_driver::{Point, Response};

// Match existing portable guide readers and bound imported model tables separately.
const MAX_BASIS_BYTES: usize = 64 * 1024 * 1024;
const MAX_DRIVER_BYTES: usize = 16 * 1024 * 1024;

fn raw_digest(raw: &str) -> String {
    format!("{:x}", Sha256::digest(raw.as_bytes()))
}

fn parse_inputs(basis: &str, driver: &str) -> Result<(GuideRun, DriverModel), Error> {
    if basis.len() > MAX_BASIS_BYTES || driver.len() > MAX_DRIVER_BYTES {
        return Err(Error::new("Driven guide inputs exceed their byte limits"));
    }
    Ok((
        serde_json::from_str(basis).map_err(|e| Error::new(e.to_string()))?,
        serde_json::from_str(driver).map_err(|e| Error::new(e.to_string()))?,
    ))
}

fn apply_gain(model: &DriverModel, frequencies: &[f64], gain: f64) -> Result<DriverModel, Error> {
    if !gain.is_finite() || gain < 0. {
        return Err(Error::new("Voltage gain must be finite and nonnegative"));
    }
    let mut model = model.clone();
    if model.drive_transfer.is_empty() {
        model.drive_transfer = frequencies
            .iter()
            .map(|&frequency_hz| DriveTransferPoint {
                frequency_hz,
                real: gain,
                imag: 0.,
            })
            .collect();
    } else {
        for p in &mut model.drive_transfer {
            p.real *= gain;
            p.imag *= gain;
        }
    }
    model.validate().map_err(|e| Error::new(e.to_string()))?;
    Ok(model)
}

/// Create a self-contained loaded-guide archive from exact original inputs.
///
/// Voltage gain multiplies the model's complex drive transfer. The original
/// reference voltage, cached velocity table and crossover phase stay consistent.
///
/// # Errors
/// Rejects oversized/invalid inputs, invalid gain, and all coupling admission failures.
pub fn archive(
    basis_json: String,
    source_driver_json: String,
    gain: f64,
) -> Result<Archive, Error> {
    let (basis, source) = parse_inputs(&basis_json, &source_driver_json)?;
    let (driver_json, drive_override) = if gain == 1. {
        (source_driver_json, None)
    } else {
        let model = apply_gain(&source, &basis.result.study.frequencies_hz, gain)?;
        (
            serde_json::to_string_pretty(&model).map_err(|e| Error::new(e.to_string()))?,
            Some(DriveOverride {
                driver_raw_sha256: raw_digest(&source_driver_json),
                driver_json: source_driver_json,
                voltage_gain: gain,
            }),
        )
    };
    let (_, driver) = parse_inputs(&basis_json, &driver_json)?;
    let response = solve(&basis, &driver)?;
    Ok(Archive {schema_version:1,basis_raw_sha256:raw_digest(&basis_json),driver_raw_sha256:raw_digest(&driver_json),
        basis_json,driver_json,assumed_driver_study:None,drive_override,response,
        scope:"Cold planar-piston driver feedback by linear reuse of the retained guide basis; zero new acoustic solves. Imported model parameters require separate numerical and physical qualification.".into()})
}

/// Verify exact archive bindings, driver derivation and every loaded field.
///
/// # Errors
/// Rejects unknown versions, oversized inputs, changed hashes/gain/study derivation,
/// invalid models, and any response differing from full product reconstruction.
pub fn verify_archive(archive: &Archive) -> Result<(), Error> {
    if archive.schema_version != 1
        || archive.basis_raw_sha256 != raw_digest(&archive.basis_json)
        || archive.driver_raw_sha256 != raw_digest(&archive.driver_json)
    {
        return Err(Error::new(
            "Driven guide archive version or original input hash mismatch",
        ));
    }
    let (basis, driver) = parse_inputs(&archive.basis_json, &archive.driver_json)?;
    let source = if let Some(overridden) = &archive.drive_override {
        if overridden.driver_json.len() > MAX_DRIVER_BYTES
            || overridden.driver_raw_sha256 != raw_digest(&overridden.driver_json)
        {
            return Err(Error::new("Original imported driver bytes or hash invalid"));
        }
        let source: DriverModel =
            serde_json::from_str(&overridden.driver_json).map_err(|e| Error::new(e.to_string()))?;
        source.validate().map_err(|e| Error::new(e.to_string()))?;
        if apply_gain(
            &source,
            &basis.result.study.frequencies_hz,
            overridden.voltage_gain,
        )? != driver
        {
            return Err(Error::new(
                "Declared voltage gain and actual driver model disagree",
            ));
        }
        source
    } else {
        driver.clone()
    };
    if let Some(study) = &archive.assumed_driver_study {
        let study: SpeakerDriverStudy =
            serde_json::from_value(study.clone()).map_err(|e| Error::new(e.to_string()))?;
        if DriverModel::from_study(&study).map_err(|e| Error::new(e.to_string()))? != source {
            return Err(Error::new(
                "Assumed driver study and original model disagree",
            ));
        }
    }
    verify(&archive.response, &basis, &driver)
}

/// Execute a saved driver/guide study without rerunning its acoustic source.
///
/// The canonical snapshot owns its source cohort, original model and gain.
/// Reported progress counts algebraic frequency states, not new PDE solves.
///
/// # Errors
/// Rejects snapshot/study mismatch, cancellation, changed source qualification,
/// invalid driver inputs and any network or work gate failure.
pub fn execute_study(
    document: &sonium_speaker_contract::document::ProjectDocument,
    study_id: &str,
    snapshot: &str,
    control: Option<&crate::simulation::SimulationControl>,
) -> Result<sonium_speaker_contract::guide_driver::Run, Error> {
    use sonium_speaker_contract::document::{ProjectDocument, StudyInputs};
    document.validate().map_err(|e| Error::new(e.to_string()))?;
    let captured = ProjectDocument::decode(snapshot).map_err(|e| Error::new(e.to_string()))?;
    if captured != *document {
        return Err(Error::new(
            "Saved driver/guide snapshot differs from the execution document",
        ));
    }
    let Some(StudyInputs::GuideDriver { request }) = document
        .studies
        .iter()
        .find(|s| s.study.id == study_id && s.study.enabled)
        .and_then(|s| s.inputs.as_ref())
    else {
        return Err(Error::new("Enabled saved driver/guide study missing"));
    };
    if let Some(c) = control {
        c.check().map_err(|e| Error::new(e.to_string()))?;
    }
    request.source.validate().map_err(Error::new)?;
    if let Some(c) = control {
        c.check().map_err(|e| Error::new(e.to_string()))?;
    }
    let archive = archive(
        request.source.result_json.clone(),
        request.driver_json.clone(),
        request.voltage_gain,
    )?;
    if let Some(c) = control {
        c.check().map_err(|e| Error::new(e.to_string()))?;
        for p in &archive.response.points {
            c.complete_frequency(p.acoustic.frequency_hz);
        }
    }
    let run = sonium_speaker_contract::guide_driver::Run {
        schema_version: 1,
        study_id: study_id.into(),
        input_snapshot_json: snapshot.into(),
        input_snapshot_sha256: raw_digest(snapshot),
        canonical_document_sha256: digest(document)?,
        archive,
    };
    verify_run(&run)?;
    // Match the native job result reader; never publish an unreadable completed result.
    if serde_json::to_vec_pretty(&run)
        .map_err(|e| Error::new(e.to_string()))?
        .len()
        .saturating_add(1)
        > 128 * 1024 * 1024
    {
        return Err(Error::new(
            "Canonical driver/guide result exceeds the 128 MiB native result limit",
        ));
    }
    if let Some(c) = control {
        c.check().map_err(|e| Error::new(e.to_string()))?;
    }
    Ok(run)
}

/// Verify a saved study's source cohort, snapshot and loaded network completely.
///
/// # Errors
/// Rejects altered canonical inputs, source evidence, driver derivation or fields.
pub fn verify_run(run: &sonium_speaker_contract::guide_driver::Run) -> Result<(), Error> {
    run.validate_bindings().map_err(Error::new)?;
    verify_archive(&run.archive)
}

/// Reconstruct every reported value using the original guide and driver.
///
/// No PDE solve is repeated.
///
/// # Errors
/// Rejects invalid inputs, altered states, bindings, or assumptions.
pub fn verify(response: &Response, basis: &GuideRun, driver: &DriverModel) -> Result<(), Error> {
    if *response != solve(basis, driver)? {
        return Err(Error::new(
            "Driven guide report differs from its reconstructed inputs",
        ));
    }
    Ok(())
}

/// Load a cold driver network with a validated resolved guide.
///
/// The driver's reference voltage and complex drive transfer set the applied
/// voltage. The driver model must exclude the front radiation load from its
/// intrinsic mechanical impedance; its cached velocity table is never used.
/// Zero drive is supported and produces zero fields/powers with finite impedance.
///
/// # Errors
/// Rejects invalid artifacts/models, unequal piston areas, uncovered frequency
/// tables or bias displacement, attached thermal/nonlinear laws, nonpassive
/// network coefficients, inconsistent source work, nonfinite scaled fields,
/// and failed network or power checks. No model table is extrapolated/clamped.
pub fn solve(basis: &GuideRun, driver: &DriverModel) -> Result<Response, Error> {
    basis.validate().map_err(Error::new)?;
    driver.validate().map_err(|e| Error::new(e.to_string()))?;
    if driver.thermal_compression_spec.is_some()
        || driver.thermal_network.is_some()
        || driver.nonlinear_motor.is_some()
        || driver.nonlinear_operating_domain_evidence.is_some()
    {
        return Err(Error::new(
            "Guide coupling supports cold small-signal models only",
        ));
    }
    let area = basis.result.source_area_m2;
    let sd = driver.thiele_small.effective_piston_area_m2;
    if (sd - area).abs() > AREA_RELATIVE_LIMIT * sd.max(area) {
        return Err(Error::new(
            "Driver effective piston area must equal the resolved guide source area",
        ));
    }
    if driver
        .bl_curve
        .first()
        .is_none_or(|p| p.displacement_m > 0.)
        || driver.bl_curve.last().is_none_or(|p| p.displacement_m < 0.)
    {
        return Err(Error::new("Driver BL table must cover zero displacement"));
    }
    for &frequency in &basis.result.study.frequencies_hz {
        for (name, first, last) in [
            (
                "inductance",
                driver.inductance_curve.first().map(|p| p.frequency_hz),
                driver.inductance_curve.last().map(|p| p.frequency_hz),
            ),
            (
                "intrinsic mechanical impedance",
                driver
                    .intrinsic_mechanical_impedance
                    .first()
                    .map(|p| p.frequency_hz),
                driver
                    .intrinsic_mechanical_impedance
                    .last()
                    .map(|p| p.frequency_hz),
            ),
        ] {
            if first.is_none_or(|f| frequency < f) || last.is_none_or(|f| frequency > f) {
                return Err(Error::new(format!(
                    "Driver {name} table does not cover {frequency} Hz"
                )));
            }
        }
        if !driver.drive_transfer.is_empty()
            && (driver
                .drive_transfer
                .first()
                .is_none_or(|p| frequency < p.frequency_hz)
                || driver
                    .drive_transfer
                    .last()
                    .is_none_or(|p| frequency > p.frequency_hz))
        {
            return Err(Error::new(format!(
                "Driver drive-transfer table does not cover {frequency} Hz"
            )));
        }
    }
    let basis_velocity = complex(basis.result.study.source_velocity_rms_m_per_s);
    let mut points = Vec::with_capacity(basis.result.points.len());
    for point in &basis.result.points {
        let frequency = point.frequency_hz;
        let load = complex(point.input_impedance_pa_s_per_m3) * area * area;
        let basis_work = load.re * basis_velocity.norm_sqr();
        if load.re <= 0.
            || !finite(load)
            || !basis_work.is_finite()
            || relative(basis_work, point.source_power_w) > POWER_RELATIVE_LIMIT
        {
            return Err(Error::new(format!(
                "Guide input impedance and source RMS work disagree at {frequency} Hz"
            )));
        }
        let network = driver
            .network_parameters_at(frequency)
            .map_err(|e| Error::new(e.to_string()))?;
        let coil = network.coil_impedance_ohm;
        let intrinsic = network.intrinsic_mechanical_impedance;
        let bl = network.force_factor_tm;
        if !finite(coil)
            || !finite(intrinsic)
            || !bl.is_finite()
            || coil.re <= 0.
            || intrinsic.re < 0.
        {
            return Err(Error::new("Driver network must be finite and passive"));
        }
        let (velocity, electrical) = driver
            .response_with_radiation_impedance(frequency, load)
            .map_err(|e| Error::new(e.to_string()))?;
        let voltage = driver.reference_voltage_rms_v * driver.drive_transfer_at(frequency);
        let current = voltage / electrical;
        let scale = velocity / basis_velocity;
        let flow = velocity * area;
        if [velocity, electrical, voltage, current, scale, flow]
            .iter()
            .any(|&z| !finite(z))
        {
            return Err(Error::new("Nonfinite loaded driver response"));
        }
        let voltage_residual = (voltage - coil * current - bl * velocity).norm()
            / (voltage.norm() + (coil * current).norm() + (bl * velocity).norm())
                .max(f64::MIN_POSITIVE);
        let force_residual = (bl * current - (intrinsic + load) * velocity).norm()
            / ((bl * current).norm() + (intrinsic * velocity).norm() + (load * velocity).norm())
                .max(f64::MIN_POSITIVE);
        let electrical_power = (voltage * current.conj()).re;
        let coil_power = coil.re * current.norm_sqr();
        let intrinsic_power = intrinsic.re * velocity.norm_sqr();
        let mut acoustic = point.clone();
        scale_fields(&mut acoustic, scale)?;
        let closure = relative(
            electrical_power,
            coil_power + intrinsic_power + acoustic.source_power_w,
        );
        if [electrical_power, coil_power, intrinsic_power]
            .iter()
            .any(|p| !p.is_finite() || *p < 0.)
            || !voltage_residual.is_finite()
            || voltage_residual > EQUATION_RELATIVE_LIMIT
            || !force_residual.is_finite()
            || force_residual > EQUATION_RELATIVE_LIMIT
            || !closure.is_finite()
            || closure > POWER_RELATIVE_LIMIT
        {
            return Err(Error::new(format!(
                "Loaded driver equation or RMS-power gate failed at {frequency} Hz"
            )));
        }
        points.push(Point {
            terminal_voltage_rms_v: pair(voltage),
            current_rms_a: pair(current),
            velocity_rms_m_per_s: pair(velocity),
            source_volume_flow_rms_m3_per_s: pair(flow),
            field_scale: pair(scale),
            coil_impedance_ohm: pair(coil),
            force_factor_tm: bl,
            intrinsic_mechanical_impedance_n_s_per_m: pair(intrinsic),
            guide_mechanical_impedance_n_s_per_m: pair(load),
            electrical_impedance_ohm: pair(electrical),
            electrical_power_w: electrical_power,
            coil_power_w: coil_power,
            intrinsic_mechanical_power_w: intrinsic_power,
            voltage_relative_residual: voltage_residual,
            force_relative_residual: force_residual,
            relative_power_closure: closure,
            acoustic,
        });
    }
    let mut assumptions = basis.result.assumptions.clone();
    assumptions.push("Basis assumptions above describe the original prescribed-source solve. This response adds cold small-signal planar rigid-piston load feedback via Sd^2*Zguide and the existing DriverModel; cached unloaded velocity is not used. RMS exp(+i*omega*t) on both sides; no conjugation or peak-amplitude half factor.".into());
    assumptions.push("Identical piston/source area only; no compression chamber or implicit area transformer. Intrinsic driver impedance must exclude front radiation; retained rear loads remain included. Frequency tables cover every requested state, with existing interpolation inside the table domain.".into());
    assumptions.push("Dimensional fields/powers are linearly scaled from the retained acoustic basis; no new acoustic solve or independent finalist validation. Basis mesh, velocity, quadrature and frequency qualification remain separate. No distributed dome/breakup, thermal compression, nonlinear response, finite cabinet, measurement agreement or L150 parameter identification is established.".into());
    Ok(Response {
        schema_version: 1,
        basis_sha256: digest(basis)?,
        driver_sha256: digest(driver)?,
        study_id: basis.study_id.clone(),
        source_area_m2: area,
        basis_velocity_rms_m_per_s: pair(basis_velocity),
        points,
        assumptions,
    })
}

fn digest(value: &impl Serialize) -> Result<String, Error> {
    let bytes = serde_json::to_vec(value).map_err(|e| Error::new(e.to_string()))?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}
fn complex(value: [f64; 2]) -> Complex64 {
    Complex64::new(value[0], value[1])
}
fn pair(value: Complex64) -> [f64; 2] {
    [value.re, value.im]
}
fn finite(value: Complex64) -> bool {
    value.re.is_finite() && value.im.is_finite()
}
fn relative(a: f64, b: f64) -> f64 {
    // Scale before subtracting to keep finite extreme values from overflowing.
    let scale = a.abs().max(b.abs());
    if scale == 0. {
        0.
    } else {
        (a / scale - b / scale).abs()
    }
}
fn scale_fields(point: &mut GuidePoint, scale: Complex64) -> Result<(), Error> {
    let power_scale = scale.norm_sqr();
    if !power_scale.is_finite() {
        return Err(Error::new("Nonfinite field power scale"));
    }
    let mut fields = vec![&mut point.pressure_rms_pa];
    let mut powers = vec![
        &mut point.source_power_w,
        &mut point.mouth_power_w,
        &mut point.wall_power_w,
    ];
    if let Some(radiation) = &mut point.baffled_radiation {
        fields.extend([
            &mut radiation.velocity_rms_m_per_s,
            &mut radiation.average_pressure_rms_pa,
            &mut radiation.far_field_pressure_radius_product_pa_m,
        ]);
        powers.extend([
            &mut radiation.radiation_power_w,
            &mut radiation.far_field_power_w,
        ]);
    }
    for values in fields {
        for value in values {
            let scaled = complex(*value) * scale;
            if !finite(scaled) {
                return Err(Error::new("Nonfinite scaled acoustic field"));
            }
            *value = pair(scaled);
        }
    }
    for power in powers {
        *power *= power_scale;
        if !power.is_finite() {
            return Err(Error::new("Nonfinite scaled acoustic power"));
        }
    }
    Ok(())
}
