//! Reconstruct driver-loaded geometry objectives at a common terminal voltage.
//!
//! Each candidate supplies its own resolved acoustic load. Original velocity-normalized
//! scores stay intact. Loaded fields are reconstructed one case at a time and only
//! sampled network/objective values are added to the portable original-artifact archive.

// Rust guideline compliant 2026-10-09

use sha2::{Digest, Sha256};
use sonium_sim_speaker_modeling::driver_model::DriverModel;
use sonium_speaker_contract::{
    document::StudyInputs,
    guide::GuideRun,
    guide_design::{DesignPlan, ScoreSample, score},
    guide_design_archive::DesignArchive,
    guide_directivity::{GuideBeamwidth, GuideDirectivity},
    guide_voltage::{Case, Report, Sample},
};

/// Compare same-control frequency archives with complete loaded-objective reconstruction.
///
/// Source and fixed-voltage scores remain separate. No accepted design or
/// numerical/physical qualification follows from a stable sampled order.
///
/// # Errors
/// Rejects incompatible/tampered originals, changed grids/controls/drive and
/// loaded scores differing from full per-candidate product reconstruction.
pub fn compare_frequencies(
    coarse: &DesignArchive,
    fine: &DesignArchive,
) -> Result<sonium_speaker_contract::guide_design_frequency::Comparison, String> {
    use sonium_speaker_contract::guide_design_frequency::{assess_originals, score_changes};
    for archive in [coarse, fine] {
        if archive.plan.drive.is_some() {
            verify(archive)?;
        } else {
            archive.validate()?;
        }
    }
    let mut comparison = assess_originals(coarse, fine)?;
    if coarse.plan.drive.is_some() {
        let old = coarse
            .voltage
            .as_ref()
            .ok_or("Coarse loaded report missing")?;
        let new = fine.voltage.as_ref().ok_or("Fine loaded report missing")?;
        let old_scores = old
            .cases
            .iter()
            .map(|c| c.scores.clone())
            .collect::<Vec<_>>();
        let new_scores = new
            .cases
            .iter()
            .map(|c| c.scores.clone())
            .collect::<Vec<_>>();
        if let Some(tolerance) = &mut comparison.tolerance {
            tolerance.voltage = sonium_speaker_contract::guide_design_frequency::group_changes(
                &coarse.plan,
                &fine.plan,
                &old_scores,
                &new_scores,
            )?;
        }
        comparison.voltage = Some(score_changes(&old_scores, &new_scores)?);
    }
    Ok(comparison)
}

/// Validate the frozen driver and derive the explicitly overridden terminal drive.
///
/// Original external drive transfer is bypassed, not applied twice. Cached original
/// velocities are unused by the cold loaded solve. Candidate source-area matching and
/// source-work checks remain enforced by the actual coupling for every result.
///
/// # Errors
/// Rejects missing/changed drive inputs, unsupported cold model or uncovered tables.
pub fn effective_driver(plan: &DesignPlan) -> Result<DriverModel, String> {
    plan.document()?;
    let drive = plan
        .drive
        .as_ref()
        .ok_or("Fixed terminal voltage was not frozen in this design plan")?;
    drive.validate()?;
    let mut model: DriverModel =
        serde_json::from_str(&drive.driver_json).map_err(|e| e.to_string())?;
    model.validate().map_err(|e| e.to_string())?;
    if model.thermal_compression_spec.is_some()
        || model.thermal_network.is_some()
        || model.nonlinear_motor.is_some()
        || model.nonlinear_operating_domain_evidence.is_some()
    {
        return Err("Fixed-voltage guide objectives support cold small-signal models only".into());
    }
    if model.bl_curve.first().is_none_or(|p| p.displacement_m > 0.)
        || model.bl_curve.last().is_none_or(|p| p.displacement_m < 0.)
    {
        return Err("Driver BL table must cover zero displacement".into());
    }
    let Some(StudyInputs::ResolvedGuide { study }) = plan
        .baseline
        .studies
        .iter()
        .find(|s| s.study.id == plan.study_id)
        .and_then(|s| s.inputs.as_ref())
    else {
        return Err("Frozen source study missing".into());
    };
    for f in &study.frequencies_hz {
        for (name, lo, hi) in [
            (
                "inductance",
                model.inductance_curve.first().map(|p| p.frequency_hz),
                model.inductance_curve.last().map(|p| p.frequency_hz),
            ),
            (
                "intrinsic mechanical impedance",
                model
                    .intrinsic_mechanical_impedance
                    .first()
                    .map(|p| p.frequency_hz),
                model
                    .intrinsic_mechanical_impedance
                    .last()
                    .map(|p| p.frequency_hz),
            ),
        ] {
            if lo.is_none_or(|lo| *f < lo) || hi.is_none_or(|hi| *f > hi) {
                return Err(format!("Driver {name} table does not cover {f} Hz"));
            }
        }
    }
    model.reference_voltage_rms_v = drive.terminal_voltage_rms_v;
    model.drive_transfer.clear();
    model.validate().map_err(|e| e.to_string())?;
    Ok(model)
}

/// Complete a frozen source archive with actual per-candidate voltage objectives.
///
/// # Errors
/// Rejects incomplete/changed originals, an existing loaded report, incompatible
/// driver/source physics or any failed network/work/objective gate.
pub fn complete(mut archive: DesignArchive) -> Result<DesignArchive, String> {
    if archive.voltage.is_some() {
        return Err("Loaded design report already exists; verify it without replacement".into());
    }
    archive.validate_originals()?;
    let model = effective_driver(&archive.plan)?;
    let drive = archive.plan.drive.as_ref().ok_or("Fixed drive missing")?;
    let original: DriverModel =
        serde_json::from_str(&drive.driver_json).map_err(|e| e.to_string())?;
    let effective_driver_json = serde_json::to_string_pretty(&model).map_err(|e| e.to_string())?;
    let mut cases: Vec<Case> = vec![];
    let [lo, hi] = archive.plan.target.frequency_band_hz;
    for (i, artifact) in archive.cases.iter().enumerate() {
        let basis: GuideRun =
            serde_json::from_str(&artifact.result_json).map_err(|e| e.to_string())?;
        let loaded = crate::guide_driver::solve(&basis, &model).map_err(|e| e.to_string())?;
        let angles = &loaded
            .points
            .first()
            .and_then(|p| p.acoustic.baffled_radiation.as_ref())
            .ok_or("Loaded radiation missing")?
            .far_field_angles_degrees;
        let coefficients = loaded
            .points
            .iter()
            .map(|p| {
                p.acoustic
                    .baffled_radiation
                    .as_ref()
                    .map(|r| r.far_field_pressure_radius_product_pa_m.clone())
                    .ok_or("Loaded coefficients missing")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let polar = GuideDirectivity::from_samples(
            &basis.result.study.frequencies_hz,
            angles,
            &coefficients,
        )?;
        let mut samples = vec![];
        for ((point, polar), row) in loaded.points.iter().zip(polar.points).zip(coefficients) {
            let f = point.acoustic.frequency_hz;
            let axis = *row.first().ok_or("On-axis coefficient missing")?;
            let scale = axis[0].abs().max(axis[1].abs());
            let level = (scale > 0.).then(|| {
                20. * (scale.log10() + (axis[0] / scale).hypot(axis[1] / scale).log10()
                    - (2e-5_f64).log10())
            });
            samples.push(Sample {
                frequency_hz: f,
                in_objective_band: f >= lo && f <= hi,
                terminal_voltage_rms_v: point.terminal_voltage_rms_v,
                current_rms_a: point.current_rms_a,
                velocity_rms_m_per_s: point.velocity_rms_m_per_s,
                input_impedance_ohm: point.electrical_impedance_ohm,
                on_axis_coefficient_pa_m: axis,
                coefficient_level_db_re_20upa_m: level,
                beamwidth: polar.beamwidth,
                peak_relative_db: polar.peak_relative_db,
                extra_regions: polar.additional_above_threshold_regions,
                electrical_power_w: point.electrical_power_w,
                guide_power_w: point.acoustic.source_power_w,
                voltage_relative_residual: point.voltage_relative_residual,
                force_relative_residual: point.force_relative_residual,
                full_power_relative_defect: point.relative_power_closure,
            });
        }
        let baseline = if i == 0 {
            samples
                .iter()
                .filter(|p| p.in_objective_band)
                .map(|p| p.coefficient_level_db_re_20upa_m)
                .collect::<Vec<_>>()
        } else {
            cases[0]
                .samples
                .iter()
                .filter(|p| p.in_objective_band)
                .map(|p| p.coefficient_level_db_re_20upa_m)
                .collect()
        };
        let scoring = samples
            .iter()
            .filter(|p| p.in_objective_band)
            .map(|p| ScoreSample {
                frequency_hz: p.frequency_hz,
                width_degrees: match p.beamwidth {
                    GuideBeamwidth::Crossing { full_degrees, .. } => Some(full_degrees),
                    _ => None,
                },
                level_db: p.coefficient_level_db_re_20upa_m,
                peak_relative_db: p.peak_relative_db,
                extra_regions: p.extra_regions,
            })
            .collect::<Vec<_>>();
        cases.push(Case {
            study_id: basis.study_id,
            mouth_radius_m: archive.plan.mouth_radii_m[i],
            scores: score(&archive.plan.target, &scoring, &baseline)?,
            samples,
        });
    }
    let radius_tolerance = sonium_speaker_contract::guide_design_tolerance::assess(
        &archive.plan,
        &cases.iter().map(|c| c.scores.clone()).collect::<Vec<_>>(),
    )?;
    archive.voltage=Some(Report {radius_tolerance,schema_version:1,plan_sha256:archive.plan.fingerprint()?,effective_driver_sha256:format!("{:x}",Sha256::digest(effective_driver_json.as_bytes())),effective_driver_json,original_drive_transfer_bypassed:!original.drive_transfer.is_empty(),cases,scope:"Same declared positive RMS terminal voltage at every frequency/candidate; original external drive transfer bypassed, original cached velocities unused. Each cold matched-area planar piston loads its own resolved guide input impedance. Coefficient levels are asymptotic Pa m RMS, not finite-range SPL. Sampled objectives do not qualify source shape, mesh/velocity/frequency/angle/quadrature, dome/finite cabinet or measured agreement. No accepted design and no additional acoustic solves during this reconstruction.".into()});
    Ok(archive)
}

/// Reconstruct original evidence, effective drive and all loaded objective values.
///
/// # Errors
/// Rejects absent/changed loaded reports or any source/model/network inconsistency.
pub fn verify(archive: &DesignArchive) -> Result<(), String> {
    let expected = archive
        .voltage
        .as_ref()
        .ok_or("Loaded voltage objective report missing")?;
    let mut originals = archive.clone();
    originals.voltage = None;
    let actual = complete(originals)?;
    if actual.voltage.as_ref() != Some(expected) {
        return Err("Fixed-voltage design report differs from full product reconstruction".into());
    }
    Ok(())
}
