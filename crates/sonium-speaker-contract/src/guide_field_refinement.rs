//! Common physical probes and cut-power changes over validated saved guide ladders.
//!
//! These diagnostics introduce no accuracy threshold or physical qualification.

// Rust guideline compliant 2026-10-09

use crate::{
    guide::GuideRun,
    guide_field::{GuideField, GuideSectionFlux},
    guide_report::{GuideAxisEvidence, assess_discretization},
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Geometry-only probe lattice; saved points, not these dimensions, define a comparison.
pub const PROBE_GRID: [usize; 2] = [12, 24];
/// Interior cut fractions avoid the regular guide mesh's vertex planes.
pub const CUT_FRACTIONS: [f64; 4] = [
    0.1732050807568877,
    0.3819660112501051,
    0.6180339887498949,
    0.8267949192431123,
];

/// Retained recovered-field summaries at one saved frequency and resolution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldLevelPoint {
    pub frequency_hz: f64,
    /// Equally weighted probe RMS norms [complex velocity, active intensity, reactive intensity].
    /// Units are respectively m/s, W/m² and W/m²; neither volume integrals nor error bounds.
    pub probe_rms_norms: [f64; 3],
    pub source_power_w: f64,
    pub axial_cuts: Vec<GuideSectionFlux>,
}

/// Original level identity and derived summaries; the original result remains authoritative.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldLevel {
    pub study_id: String,
    pub pressure_nodes: usize,
    pub annular_panels: usize,
    pub points: Vec<FieldLevelPoint>,
}

/// Symmetric relative changes at one common saved frequency.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldChanges {
    pub frequency_hz: f64,
    /// Norm of probe differences divided by the larger level norm, separately per quantity.
    /// Order is [complex velocity, active intensity, reactive intensity]. Both-zero gives zero.
    pub probe_relative_changes: [f64; 3],
    /// Complex power change divided by the larger magnitude, separately at each fixed cut.
    pub axial_cut_relative_changes: Vec<f64>,
}

/// A validated independent ladder with raw per-level powers and successive changes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldLadder {
    pub levels: Vec<FieldLevel>,
    pub successive_changes: [Vec<FieldChanges>; 2],
}

/// Recovered diagnostics or an explicit reason a saved independent ladder is unavailable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldAxisEvidence {
    pub comparison: Option<FieldLadder>,
    pub unavailable_reason: Option<String>,
}

/// Reproducible common-probe comparison, without newly assigned convergence criteria.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuideFieldRefinement {
    pub schema_version: u32,
    pub probe_grid: [usize; 2],
    pub candidate_extent_rmin_rmax_zmin_zmax_m: [f64; 4],
    /// Accepted lattice points strictly inside every participating saved fluid mesh.
    pub probes_rz_m: Vec<[f64; 2]>,
    /// Every excluded candidate is retained: outside or on an ambiguous element face.
    pub excluded_probes_rz_m: Vec<[f64; 2]>,
    pub axial_cuts_m: Vec<f64>,
    pub pressure: FieldAxisEvidence,
    pub velocity: FieldAxisEvidence,
    pub scope: String,
}

fn axis_ids(axis: &GuideAxisEvidence) -> Result<Vec<String>, String> {
    axis.assessment
        .as_ref()
        .map(|a| a.study_ids.clone())
        .ok_or_else(|| {
            axis.unassessed_reason
                .clone()
                .unwrap_or_else(|| "Saved ladder is unassessed".into())
        })
}

fn symmetric(diff: f64, a: f64, b: f64) -> Result<f64, String> {
    let denominator = a.max(b);
    let value = if denominator == 0. {
        0.
    } else {
        diff / denominator
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err("Recovered field comparison is not representable".into())
    }
}

type Values = [[f64; 4]; 3];
fn values(s: &crate::guide_field::GuideFieldSample) -> Values {
    [
        [
            s.velocity_rms_m_per_s[0][0],
            s.velocity_rms_m_per_s[0][1],
            s.velocity_rms_m_per_s[1][0],
            s.velocity_rms_m_per_s[1][1],
        ],
        [
            s.complex_intensity_w_per_m2[0][0],
            s.complex_intensity_w_per_m2[1][0],
            0.,
            0.,
        ],
        [
            s.complex_intensity_w_per_m2[0][1],
            s.complex_intensity_w_per_m2[1][1],
            0.,
            0.,
        ],
    ]
}
fn norms(samples: &[Values]) -> [f64; 3] {
    std::array::from_fn(|q| samples.iter().flat_map(|s| s[q]).fold(0_f64, f64::hypot))
}

fn ladder(
    ids: &[String],
    runs: &BTreeMap<String, &GuideRun>,
    probes: &[[f64; 2]],
    cuts: &[f64],
) -> Result<FieldLadder, String> {
    let mut levels = vec![];
    let mut all_samples = vec![];
    for id in ids {
        let run = runs.get(id).ok_or("Missing recovered-field ladder level")?;
        let first = GuideField::from_run(run, 0)?;
        let locations = probes
            .iter()
            .map(|&p| {
                first.locate_strict(p)?.ok_or_else(|| {
                    "Common probe is outside a ladder mesh or on an element face".into()
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut points = vec![];
        let mut frames = vec![];
        for (index, point) in run.result.points.iter().enumerate() {
            let field = GuideField::new(
                &run.result.mesh,
                &point.pressure_rms_pa,
                run.result.study.pressure_degree,
                point.frequency_hz,
                run.result.study.air_density_kg_per_m3,
            )?;
            let samples = locations
                .iter()
                .map(|&(e, b)| field.sample(e, b).map(|s| values(&s)))
                .collect::<Result<Vec<_>, _>>()?;
            let scale = (probes.len() as f64).sqrt();
            let probe_rms_norms = norms(&samples).map(|v| v / scale);
            if probe_rms_norms.iter().any(|v| !v.is_finite()) {
                return Err("Recovered probe norm is not representable".into());
            }
            let axial_cuts = cuts
                .iter()
                .map(|&z| field.axial_power(z))
                .collect::<Result<Vec<_>, _>>()?;
            points.push(FieldLevelPoint {
                frequency_hz: point.frequency_hz,
                probe_rms_norms,
                source_power_w: point.source_power_w,
                axial_cuts,
            });
            frames.push(samples);
            if index > 0 && points[index - 1].frequency_hz >= point.frequency_hz {
                return Err("Saved frequencies must increase".into());
            }
        }
        levels.push(FieldLevel {
            study_id: id.clone(),
            pressure_nodes: run.result.mesh.nodes.len(),
            annular_panels: run.result.points[0]
                .baffled_radiation
                .as_ref()
                .ok_or("Missing original aperture")?
                .annuli_m
                .len(),
            points,
        });
        all_samples.push(frames);
    }
    let mut successive_changes = [vec![], vec![]];
    for step in 0..2 {
        if levels[step].points.len() != levels[step + 1].points.len() {
            return Err("Recovered-field frequency grids differ".into());
        }
        for (fi, (a, b)) in levels[step]
            .points
            .iter()
            .zip(&levels[step + 1].points)
            .enumerate()
        {
            if a.frequency_hz != b.frequency_hz {
                return Err("Recovered-field frequencies differ".into());
            }
            let sa = &all_samples[step][fi];
            let sb = &all_samples[step + 1][fi];
            let na = norms(sa);
            let nb = norms(sb);
            let diff = sa
                .iter()
                .zip(sb)
                .map(|(a, b)| std::array::from_fn(|q| std::array::from_fn(|c| a[q][c] - b[q][c])))
                .collect::<Vec<Values>>();
            let nd = norms(&diff);
            let mut probe_relative_changes = [0.; 3];
            for q in 0..3 {
                probe_relative_changes[q] = symmetric(nd[q], na[q], nb[q])?;
            }
            let axial_cut_relative_changes = a
                .axial_cuts
                .iter()
                .zip(&b.axial_cuts)
                .map(|(a, b)| {
                    let a = a.complex_positive_z_w;
                    let b = b.complex_positive_z_w;
                    symmetric(
                        (a[0] - b[0]).hypot(a[1] - b[1]),
                        a[0].hypot(a[1]),
                        b[0].hypot(b[1]),
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            successive_changes[step].push(FieldChanges {
                frequency_hz: a.frequency_hz,
                probe_relative_changes,
                axial_cut_relative_changes,
            });
        }
    }
    Ok(FieldLadder {
        levels,
        successive_changes,
    })
}

/// Compares recovered fields on the original independently validated saved ladders.
///
/// A fixed 12×24 bounding-box lattice uses non-midpoint irrational offsets to
/// reduce mesh-face coincidences. Points outside any participating mesh or on
/// a face are explicitly excluded; retained points are identical for all levels
/// and frequencies. Norms are equally weighted probe samples, not volume norms.
/// No pass/fail tolerance, physical error bound or accuracy qualification is added.
///
/// # Errors
/// Rejects invalid originals, ambiguous level identities, overlapping elements,
/// empty common probe domains and nonfinite diagnostics. Missing/invalid ladders
/// remain unavailable independently rather than assigning fabricated comparisons.
pub fn assess_recovered_fields(
    current: &GuideRun,
    others: &[GuideRun],
) -> Result<GuideFieldRefinement, String> {
    current.validate()?;
    let original = assess_discretization(current, others);
    let ids = [axis_ids(&original.pressure), axis_ids(&original.velocity)];
    let mut runs = BTreeMap::new();
    runs.insert(current.study_id.clone(), current);
    for id in ids.iter().filter_map(|a| a.as_ref().ok()).flatten() {
        if id == &current.study_id {
            continue;
        }
        let matches = others
            .iter()
            .filter(|r| &r.study_id == id)
            .collect::<Vec<_>>();
        if matches.len() != 1 {
            return Err("Ambiguous recovered-field level identity".into());
        }
        runs.insert(id.clone(), matches[0]);
    }
    let fields = runs
        .values()
        .map(|run| GuideField::from_run(run, 0))
        .collect::<Result<Vec<_>, _>>()?;
    let n = &current.result.mesh.nodes;
    let extent = [
        n.iter().map(|p| p.x).fold(f64::INFINITY, f64::min),
        n.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max),
        n.iter().map(|p| p.y).fold(f64::INFINITY, f64::min),
        n.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max),
    ];
    let mut probes = vec![];
    let mut excluded = vec![];
    for z in 0..PROBE_GRID[1] {
        for r in 0..PROBE_GRID[0] {
            let point = [
                extent[0]
                    + (r as f64 + CUT_FRACTIONS[1]) * (extent[1] - extent[0])
                        / PROBE_GRID[0] as f64,
                extent[2]
                    + (z as f64 + CUT_FRACTIONS[2]) * (extent[3] - extent[2])
                        / PROBE_GRID[1] as f64,
            ];
            let mut inside = true;
            for field in &fields {
                inside &= field.locate_strict(point)?.is_some();
            }
            if inside {
                probes.push(point)
            } else {
                excluded.push(point)
            }
        }
    }
    if probes.is_empty() {
        return Err("Recovered-field common probe domain is empty".into());
    }
    let cuts = CUT_FRACTIONS
        .map(|f| extent[2] + f * (extent[3] - extent[2]))
        .to_vec();
    let evidence = |ids: &Result<Vec<String>, String>| match ids
        .as_ref()
        .map_err(Clone::clone)
        .and_then(|ids| ladder(ids, &runs, &probes, &cuts))
    {
        Ok(comparison) => FieldAxisEvidence {
            comparison: Some(comparison),
            unavailable_reason: None,
        },
        Err(reason) => FieldAxisEvidence {
            comparison: None,
            unavailable_reason: Some(reason),
        },
    };
    let pressure = evidence(&ids[0]);
    let velocity = evidence(&ids[1]);
    Ok(GuideFieldRefinement{schema_version:1,probe_grid:PROBE_GRID,candidate_extent_rmin_rmax_zmin_zmax_m:extent,probes_rz_m:probes,excluded_probes_rz_m:excluded,axial_cuts_m:cuts,pressure,velocity,scope:"Recovered RMS exp(+i omega t) velocity and active/reactive intensity at common physical probes; original fixed-pressure and fixed-velocity ladder validation. Norms use equal probe weights, not volume integration. Signed axial powers retain 2*pi*r integration. Excluded points, gaps between saved frequencies, near-boundary/tip coverage and probe-density sensitivity remain limitations. No new convergence threshold, joint criterion, absolute error bound or physical qualification.".into()})
}
