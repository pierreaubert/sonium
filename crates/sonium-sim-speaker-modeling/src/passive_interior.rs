//! Validation of complete, lossless rear-fluid acoustic handoffs.

// Rust guideline compliant 2026-02-21

use crate::AcousticMedium;
use num_complex::Complex64;
use sonium_speaker_contract::{
    document::ProjectDocument,
    frequency_grid::FrequencySpacing,
    legacy::UiDrive,
    passive_result::{InteriorAcousticLoadSweep, passive_product_sha256},
};
use std::collections::BTreeSet;

pub(crate) fn validate(
    document: &ProjectDocument,
    drive: &UiDrive,
    spacing: FrequencySpacing,
    load: &InteriorAcousticLoadSweep,
) -> Result<(), String> {
    let ids: Vec<_> = document
        .product
        .drivers
        .iter()
        .map(|d| d.id.clone())
        .chain(document.product.ports.iter().map(|p| p.id.clone()))
        .collect();
    let chambers: Vec<_> = document
        .product
        .drivers
        .iter()
        .map(|d| d.rear_chamber_id.clone())
        .chain(document.product.ports.iter().map(|p| p.chamber_id.clone()))
        .collect();
    let n = ids.len();
    if load.product_sha256 != passive_product_sha256(&document.product)?
        || load.source_ids != ids
        || load.source_chamber_ids != chambers
        || load.interface_areas_m2.len() != n
        || load
            .interface_areas_m2
            .iter()
            .any(|a| !a.is_finite() || *a <= 0.0)
    {
        return Err(
            "interior load product, source/chamber order or interface areas do not match".into(),
        );
    }
    let chamber_ids: BTreeSet<_> = document
        .product
        .chambers
        .iter()
        .map(|c| c.id.as_str())
        .collect();
    if load
        .chamber_geometry_fingerprints
        .keys()
        .map(String::as_str)
        .collect::<BTreeSet<_>>()
        != chamber_ids
        || load
            .chamber_fluid_volumes_m3
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>()
            != chamber_ids
        || load
            .chamber_geometry_fingerprints
            .values()
            .any(String::is_empty)
        || load
            .chamber_fluid_volumes_m3
            .values()
            .any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Err(
            "interior load requires every chamber mesh fingerprint and positive fluid volume"
                .into(),
        );
    }
    let medium = AcousticMedium::standard_air();
    if [
        (load.air_density_kg_per_m3, medium.density_kg_per_m3),
        (load.sound_speed_m_per_s, medium.sound_speed_m_per_s),
    ]
    .into_iter()
    .any(|(a, b)| !a.is_finite() || (a - b).abs() > 1e-12 * b)
    {
        return Err("interior load medium must match the network".into());
    }
    let frequencies = spacing.frequencies(drive)?;
    if load.points.len() != frequencies.len() {
        return Err("interior load must cover the exact network frequency grid".into());
    }
    for (point, f) in load.points.iter().zip(frequencies) {
        if !point.frequency_hz.is_finite() || (point.frequency_hz - f).abs() > 1e-12 * f {
            return Err("interior load frequency does not match the selected study".into());
        }
        let matrix = &point.impedance_pa_s_per_m3;
        if let Some(reference) = &point.reference_mobility {
            if !matrix.is_empty() || !point.chamber_mean_pressure_per_flow.is_empty() {
                return Err("reference mobility cannot also declare a bare impedance map".into());
            }
            reference.validate(&chambers)?;
            let means = &reference.chamber_mean_pressure_per_effort;
            if means.keys().map(String::as_str).collect::<BTreeSet<_>>() != chamber_ids {
                return Err("reference mobility requires every chamber mean-pressure map".into());
            }
            for (id, row) in means {
                if row.len() != n || row.iter().flatten().any(|v| !v.is_finite()) {
                    return Err("invalid reference mean-pressure map".into());
                }
                let coefficient = Complex64::new(
                    0.,
                    medium.density_kg_per_m3 * medium.sound_speed_m_per_s.powi(2)
                        / (std::f64::consts::TAU * f * load.chamber_fluid_volumes_m3[id]),
                );
                if !coefficient.is_finite() {
                    return Err("reference volume continuity scale overflow".into());
                }
                for (j, supplied) in row.iter().enumerate() {
                    let flows: Vec<_> = (0..n)
                        .filter(|&i| chambers[i] == *id)
                        .map(|i| {
                            let z = reference.outward_mobility_m3_per_pa_s[i][j];
                            Complex64::new(z[0], z[1])
                        })
                        .collect();
                    let expected = coefficient * flows.iter().copied().sum::<Complex64>();
                    let scale = coefficient.norm()
                        * (flows.iter().map(|v| v.norm()).sum::<f64>()
                            + 1. / reference.resistance_pa_s_per_m3[j]);
                    if !scale.is_finite()
                        || (Complex64::new(supplied[0], supplied[1]) - expected).norm()
                            > 1e-8 * scale
                    {
                        return Err(format!(
                            "reference volume-average continuity failed for {id} at {f} Hz"
                        ));
                    }
                }
            }
            continue;
        }
        if matrix.len() != n
            || matrix.iter().any(|r| r.len() != n)
            || matrix.iter().flatten().flatten().any(|v| !v.is_finite())
        {
            return Err("interior load matrix dimensions or finite values are invalid".into());
        }
        let scale = matrix
            .iter()
            .flatten()
            .map(|z| z[0].hypot(z[1]))
            .fold(0.0_f64, f64::max)
            .max(1e-30);
        let z = |i: usize, j: usize| Complex64::new(matrix[i][j][0], matrix[i][j][1]);
        // A known lossless map is skew-Hermitian. Use the full complex scale
        // only for this lossless identity, never for exterior resistance PSD.
        // The 1e-8 gate matches the raw FEM reciprocity/residual contract.
        for i in 0..n {
            for j in 0..n {
                if (z(i, j) - z(j, i)).norm() > 1e-8 * scale
                    || (z(i, j) + z(j, i).conj()).norm() > 1e-8 * scale
                {
                    return Err(format!(
                        "interior load is not reciprocal and lossless at {f} Hz"
                    ));
                }
                if chambers[i] != chambers[j] && z(i, j) != Complex64::new(0.0, 0.0) {
                    return Err("interior load couples disconnected chambers".into());
                }
            }
        }
        if point
            .chamber_mean_pressure_per_flow
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>()
            != chamber_ids
        {
            return Err("interior load requires every chamber volume-average pressure map".into());
        }
        for (id, row) in &point.chamber_mean_pressure_per_flow {
            if row.len() != n || row.iter().flatten().any(|v| !v.is_finite()) {
                return Err("invalid interior volume-average pressure map".into());
            }
            let expected = Complex64::new(
                0.0,
                -medium.density_kg_per_m3 * medium.sound_speed_m_per_s.powi(2)
                    / (std::f64::consts::TAU * f * load.chamber_fluid_volumes_m3[id]),
            );
            if !expected.is_finite() || !expected.norm().is_finite() || expected.norm() <= 0.0 {
                return Err("interior volume-average compliance overflows or underflows".into());
            }
            for (j, supplied) in row.iter().enumerate() {
                let target = if chambers[j] == *id {
                    expected
                } else {
                    Complex64::new(0.0, 0.0)
                };
                if (Complex64::new(supplied[0], supplied[1]) - target).norm()
                    > 1e-8 * expected.norm()
                {
                    return Err(format!(
                        "interior volume-average continuity failed for {id} at {f} Hz"
                    ));
                }
            }
        }
    }
    Ok(())
}
