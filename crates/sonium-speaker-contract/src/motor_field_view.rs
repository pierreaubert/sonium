//! Bounded meridional samples reconstructed from original axisymmetric P1 potentials.
//!
//! This portable postprocessor is shared by workers and offline readers. It uses
//! Br=-dAθ/dz, Bz=dAθ/dr+Aθ/r and linked flux Φ=2πrAθ. No solver, material law or
//! gradient averaging is introduced. Samples lie at display-cell centers away
//! from the axis. At shared element faces the lowest element ID supplies the
//! one-sided gradient. Display sampling/flux interpolation are not convergence
//! criteria, and sampled maxima are not certified continuous peaks.

// Rust guideline compliant 2026-10-09

use crate::motor_field::{Bounds, Definition, ResultData, Study};
use serde::{Deserialize, Serialize};
use sha2::Digest;
use std::io::{BufReader, Read, Seek, SeekFrom};

/// Fixed display sampling budget; independent of scientific mesh refinement.
pub const SHAPE: [usize; 2] = [128, 96];
const FORMAT: &str = "sonium-motor-field-samples-v1";

/// One operating-state field, in row-major increasing-z/increasing-r order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Field {
    /// Br/Bz in T for bias, or T/A for either unit-current derivative.
    pub b_rz: Vec<[f64; 2]>,
    /// Linked meridional flux2πrAθ, in Wb or Wb/A respectively.
    pub flux: Vec<f64>,
}

/// Source-bound display samples; original scientific arrays remain separate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Samples {
    /// Stable reconstruction discriminator.
    pub format: String,
    /// SHA-256 of the exact original extraction JSON.
    pub original_field_sha256: String,
    /// Number of radial and axial display cells.
    pub shape: [usize; 2],
    /// Local physical display extent including bounded fringe air.
    pub bounds: Bounds,
    /// Original containing triangle for each display sample.
    pub element_ids: Vec<usize>,
    /// Original material/winding marker at each selected triangle.
    pub material_markers: Vec<i32>,
    /// Samples on an original face; gradient chosen from lowest element ID.
    pub one_sided_face_samples: usize,
    /// Bias, derivative about bias for winding1, then winding2.
    pub fields: [Field; 3],
}

#[derive(Deserialize)]
struct Bias {
    potential_atheta_tm: Vec<f64>,
}
#[derive(Deserialize)]
struct Increment {
    potential_atheta_tm_per_a: Vec<f64>,
}
#[derive(Deserialize)]
struct Original {
    positions_rz_m: Vec<[f64; 2]>,
    triangles: Vec<[usize; 3]>,
    element_markers: Vec<i32>,
    bias: Bias,
    unit_current: [Increment; 2],
}

impl Samples {
    /// Check bounded sample shape, finiteness and original-artifact identity.
    ///
    /// This checks representation only; [`from_result`] also reconstructs every
    /// sample from original potentials before accepting a saved display cache.
    ///
    /// # Errors
    /// Rejects malformed dimensions, nonfinite samples or a mismatched digest.
    pub fn validate(&self, digest: &str) -> Result<(), String> {
        let count = SHAPE[0] * SHAPE[1];
        if self.format != FORMAT
            || self.original_field_sha256 != digest
            || self.shape != SHAPE
            || self.element_ids.len() != count
            || self.material_markers.len() != count
            || self.one_sided_face_samples > count
            || !self
                .bounds
                .radius_m
                .iter()
                .chain(&self.bounds.axial_m)
                .all(|x| x.is_finite())
            || self.bounds.radius_m[0] < 0.
            || self.bounds.radius_m[1] <= self.bounds.radius_m[0]
            || self.bounds.axial_m[1] <= self.bounds.axial_m[0]
            || self.fields.iter().any(|f| {
                f.b_rz.len() != count
                    || f.flux.len() != count
                    || f.b_rz
                        .iter()
                        .flatten()
                        .chain(&f.flux)
                        .any(|v| !v.is_finite())
            })
        {
            return Err("Invalid motor field display samples or source identity".into());
        }
        Ok(())
    }
}

/// Reconstruct bounded samples from original fields without a solver or renderer.
///
/// The supported mesh is a complete rectangular tensor-product grid split into
/// two complementary P1 triangles per cell, as produced by the motor executor.
/// Physical source bounds plus15% fringe define the display extent, clipped to
/// the original numerical domain. Original fields are never simplified/replaced.
///
/// # Errors
/// Rejects invalid sources, unsupported/corrupt topology or nonfinite fields.
pub fn from_fields(
    motor: &Definition,
    study: &Study,
    digest: &str,
    positions: &[[f64; 2]],
    triangles: &[[usize; 3]],
    markers: &[i32],
    potentials: [&[f64]; 3],
) -> Result<Samples, String> {
    let estimate = study.estimate(motor).map_err(|e| e.to_string())?;
    if markers.len() != triangles.len()
        || markers.iter().any(|m| {
            !(*m == 0
                || (1..=motor.geometry.regions.len() as i32).contains(m)
                || (1001..=1000 + motor.geometry.windings.len() as i32).contains(m))
        })
        || positions.len() != estimate.nodes
        || triangles.len() != estimate.triangles
        || potentials
            .iter()
            .any(|a| a.len() != positions.len() || a.iter().any(|x| !x.is_finite()))
        || positions.iter().flatten().any(|v| !v.is_finite())
    {
        return Err("Original motor field dimensions or values are invalid".into());
    }
    let mut radial: Vec<_> = positions.iter().map(|p| p[0]).collect();
    let mut axial: Vec<_> = positions.iter().map(|p| p[1]).collect();
    for axis in [&mut radial, &mut axial] {
        axis.sort_by(f64::total_cmp);
        axis.dedup_by(|a, b| a == b);
    }
    let nr = radial.len();
    let nz = axial.len();
    if nr < 2
        || nz < 2
        || nr.saturating_mul(nz) != positions.len()
        || radial[0] != 0.
        || radial[nr - 1] != study.domain.outer_radius_m
        || axial[0] != study.domain.axial_domain_m[0]
        || axial[nz - 1] != study.domain.axial_domain_m[1]
    {
        return Err("Motor display requires the original complete structured grid/domain".into());
    }
    let mut occupancy = vec![false; positions.len()];
    let mut coordinates = Vec::with_capacity(positions.len());
    for p in positions {
        let r = radial
            .binary_search_by(|v| v.total_cmp(&p[0]))
            .map_err(|_| "Invalid radial node")?;
        let z = axial
            .binary_search_by(|v| v.total_cmp(&p[1]))
            .map_err(|_| "Invalid axial node")?;
        if occupancy[z * nr + r] {
            return Err("Duplicate motor field node".into());
        }
        occupancy[z * nr + r] = true;
        coordinates.push([r, z]);
    }
    let mut cells = vec![[usize::MAX; 2]; (nr - 1) * (nz - 1)];
    for (id, t) in triangles.iter().enumerate() {
        if t.iter().any(|i| *i >= positions.len()) {
            return Err("Motor triangle references missing node".into());
        }
        let c = t.map(|i| coordinates[i]);
        let r0 = c.iter().map(|c| c[0]).min().unwrap_or(0);
        let z0 = c.iter().map(|c| c[1]).min().unwrap_or(0);
        if c.iter().map(|c| c[0]).max() != Some(r0 + 1)
            || c.iter().map(|c| c[1]).max() != Some(z0 + 1)
            || t[0] == t[1]
            || t[1] == t[2]
            || t[0] == t[2]
        {
            return Err("Unsupported or degenerate motor display triangle".into());
        }
        let pair = &mut cells[z0 * (nr - 1) + r0];
        if pair[0] == usize::MAX {
            pair[0] = id;
        } else if pair[1] == usize::MAX {
            pair[1] = id;
        } else {
            return Err("Overlapping motor cell triangles".into());
        }
    }
    for pair in &cells {
        if pair[1] == usize::MAX {
            return Err("Missing motor cell triangles".into());
        }
        let a = triangles[pair[0]];
        let b = triangles[pair[1]];
        let shared: Vec<_> = a.into_iter().filter(|i| b.contains(i)).collect();
        if shared.len() != 2
            || coordinates[shared[0]][0].abs_diff(coordinates[shared[1]][0]) != 1
            || coordinates[shared[0]][1].abs_diff(coordinates[shared[1]][1]) != 1
        {
            return Err("Motor cell triangles are not complementary halves".into());
        }
    }
    let bounds = display_bounds(motor, study);
    let count = SHAPE[0] * SHAPE[1];
    let mut view = Samples {
        format: FORMAT.into(),
        original_field_sha256: digest.into(),
        shape: SHAPE,
        bounds,
        element_ids: Vec::with_capacity(count),
        material_markers: Vec::with_capacity(count),
        one_sided_face_samples: 0,
        fields: std::array::from_fn(|_| Field {
            b_rz: Vec::with_capacity(count),
            flux: Vec::with_capacity(count),
        }),
    };
    for z in 0..SHAPE[1] {
        for r in 0..SHAPE[0] {
            let p = sample_point(bounds, r, z);
            let ir = radial
                .partition_point(|v| *v <= p[0])
                .saturating_sub(1)
                .min(nr - 2);
            let iz = axial
                .partition_point(|v| *v <= p[1])
                .saturating_sub(1)
                .min(nz - 2);
            let mut selected = None;
            // A probe on a Cartesian face belongs to an adjacent cell too.
            // Include the bounded neighborhood before choosing the lowest ID;
            // choosing only the upper/right coordinate cell gives a different
            // one-sided gradient and contradicts the declared face convention.
            let mut candidates = [usize::MAX; 18];
            let mut count = 0;
            for j in iz.saturating_sub(1)..=(iz + 1).min(nz - 2) {
                for i in ir.saturating_sub(1)..=(ir + 1).min(nr - 2) {
                    for id in cells[j * (nr - 1) + i] {
                        candidates[count] = id;
                        count += 1;
                    }
                }
            }
            candidates[..count].sort_unstable();
            for &id in &candidates[..count] {
                let t = triangles[id];
                let q = t.map(|i| positions[i]);
                let e1 = [q[1][0] - q[0][0], q[1][1] - q[0][1]];
                let e2 = [q[2][0] - q[0][0], q[2][1] - q[0][1]];
                let det = e1[0] * e2[1] - e1[1] * e2[0];
                if det == 0. || !det.is_finite() {
                    return Err("Degenerate motor field basis".into());
                }
                let d = [p[0] - q[0][0], p[1] - q[0][1]];
                let u = (d[0] * e2[1] - d[1] * e2[0]) / det;
                let v = (e1[0] * d[1] - e1[1] * d[0]) / det;
                let w = [1. - u - v, u, v];
                // Containment tolerance handles roundoff at faces; it is not a field/error gate.
                if w.iter().all(|w| *w >= -1e-10 && *w <= 1. + 1e-10) {
                    selected = Some((id, t, w, e1, e2, det));
                    break;
                }
            }
            let (id, t, w, e1, e2, det) =
                selected.ok_or("Display sample outside both original motor triangles")?;
            view.element_ids.push(id);
            view.material_markers.push(markers[id]);
            if w.iter().any(|v| v.abs() <= 1e-10) {
                view.one_sided_face_samples += 1;
            }
            for (state, a) in potentials.iter().enumerate() {
                let value = w.iter().zip(t).map(|(w, i)| w * a[i]).sum::<f64>();
                let ar = ((a[t[1]] - a[t[0]]) * e2[1] - (a[t[2]] - a[t[0]]) * e1[1]) / det;
                let az = ((a[t[2]] - a[t[0]]) * e1[0] - (a[t[1]] - a[t[0]]) * e2[0]) / det;
                view.fields[state].b_rz.push([-az, ar + value / p[0]]);
                view.fields[state]
                    .flux
                    .push(std::f64::consts::TAU * p[0] * value);
            }
        }
    }
    view.validate(digest)?;
    Ok(view)
}

fn display_bounds(motor: &Definition, study: &Study) -> Bounds {
    let all = motor
        .geometry
        .regions
        .iter()
        .map(|r| r.bounds)
        .chain(motor.geometry.windings.iter().map(|w| w.bounds));
    let (mut rmax, mut zmin, mut zmax) = (0_f64, f64::INFINITY, f64::NEG_INFINITY);
    for b in all {
        rmax = rmax.max(b.radius_m[1]);
        zmin = zmin.min(b.axial_m[0]);
        zmax = zmax.max(b.axial_m[1]);
    }
    let fringe = (zmax - zmin) * 0.15;
    Bounds {
        radius_m: [0., (rmax * 1.15).min(study.domain.outer_radius_m)],
        axial_m: [
            (zmin - fringe).max(study.domain.axial_domain_m[0]),
            (zmax + fringe).min(study.domain.axial_domain_m[1]),
        ],
    }
}

/// Return the exact local coordinates of one display-cell-center sample.
pub fn sample_point(bounds: Bounds, r: usize, z: usize) -> [f64; 2] {
    [
        bounds.radius_m[0]
            + (r as f64 + 0.5) * (bounds.radius_m[1] - bounds.radius_m[0]) / SHAPE[0] as f64,
        bounds.axial_m[0]
            + (z as f64 + 0.5) * (bounds.axial_m[1] - bounds.axial_m[0]) / SHAPE[1] as f64,
    ]
}

/// Reconstruct saved samples and reject a cache inconsistent with original potentials.
///
/// Old results without a cache use the same portable postprocessor. This is
/// deterministic display preparation, not a new magnetic solve or qualification.
///
/// # Errors
/// Rejects invalid original bindings/topology, nonfinite fields and changed caches.
pub fn from_result(result: &ResultData) -> Result<Samples, String> {
    result.validate_binding().map_err(|e| e.to_string())?;
    let original: Original = serde_json::from_str(&result.field_json).map_err(|e| {
        format!(
            "Invalid original motor arrays at line {}, column {} ({:?})",
            e.line(),
            e.column(),
            e.classify()
        )
    })?;
    reconstruct(
        &result.motor,
        &result.study,
        &result.field_sha256,
        result.field_view.as_ref(),
        original,
    )
}

/// Reconstruct external originals and verify their saved display cache.
///
/// Source/scalar bindings are validated before decoding fine nodal arrays. The
/// same reader is rewound for reconstruction; both passes verify the complete
/// original length and digest, including skipped coarse arrays. No complete JSON
/// string is allocated. Fine mesh arrays still require memory proportional to the
/// source mesh; hosts must admit that cost and run this work off their UI thread.
/// The provider receives only a validated object digest. No filesystem or solver
/// access occurs here, and display reconstruction grants no acceptance label.
///
/// # Errors
/// Rejects invalid metadata before opening the provider, then refuses read/seek
/// failures, changed originals, invalid topology or inconsistent display caches.
pub fn from_artifact<R: Read + Seek>(
    artifact: &crate::motor_field_artifact::Artifact,
    provider: impl FnOnce(&str) -> Result<R, String>,
) -> Result<Samples, String> {
    use crate::motor_field_artifact::{DigestReader, IO_CHUNK_BYTES};
    artifact.validate_header()?;
    let mut reader = provider(&artifact.metadata.field_sha256)?;
    reader.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    artifact.validate_with(|_| Ok(&mut reader))?;
    reader.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    let mut checked = DigestReader::new(reader.take(artifact.field_bytes + 1));
    let original: Original =
        serde_json::from_reader(BufReader::with_capacity(IO_CHUNK_BYTES, &mut checked))
            .map_err(|e| format!("Invalid external motor arrays: {e}"))?;
    if checked.bytes != artifact.field_bytes
        || format!("{:x}", checked.digest.finalize()) != artifact.metadata.field_sha256
    {
        return Err("Original motor field changed during display reconstruction".into());
    }
    let metadata = &artifact.metadata;
    reconstruct(
        &metadata.motor,
        &metadata.study,
        &metadata.field_sha256,
        metadata.field_view.as_ref(),
        original,
    )
}

fn reconstruct(
    motor: &Definition,
    study: &Study,
    digest: &str,
    saved: Option<&Samples>,
    original: Original,
) -> Result<Samples, String> {
    let computed = from_fields(
        motor,
        study,
        digest,
        &original.positions_rz_m,
        &original.triangles,
        &original.element_markers,
        [
            &original.bias.potential_atheta_tm,
            &original.unit_current[0].potential_atheta_tm_per_a,
            &original.unit_current[1].potential_atheta_tm_per_a,
        ],
    )?;
    if let Some(saved) = saved {
        saved.validate(digest)?;
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1e-20);
        if saved.bounds != computed.bounds
            || saved.element_ids != computed.element_ids
            || saved.material_markers != computed.material_markers
            || saved.one_sided_face_samples != computed.one_sided_face_samples
            || saved.fields.iter().zip(&computed.fields).any(|(a, b)| {
                a.b_rz
                    .iter()
                    .flatten()
                    .chain(&a.flux)
                    .zip(b.b_rz.iter().flatten().chain(&b.flux))
                    .any(|(a, b)| !close(*a, *b))
            })
        {
            return Err("Saved motor display cache disagrees with original potentials".into());
        }
    }
    Ok(computed)
}

/// Display-only flux isolines from the sampled piecewise-linear interpolant.
#[derive(Debug)]
pub struct Contours {
    /// Signed, equally spaced linked-flux levels in Wb or Wb/A.
    pub levels: Vec<f64>,
    /// Local-r/z straight segments; no field-line tracing or particle paths.
    pub segments: Vec<[[f64; 2]; 2]>,
}

/// Original producer-reported material range at bias assembly quadrature points.
///
/// These are retained diagnostics, not continuous extrema or independent material
/// qualification. Their units are teslas; incremental T/A fields are separate.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuadratureRange {
    /// Source material region name.
    pub region: String,
    /// Largest bias magnitude reported at the producer's assembly quadrature points.
    pub sampled_maximum_b_t: f64,
    /// Supplied B–H table's final B coordinate, without an inferred calibrated range.
    pub supplied_maximum_b_t: f64,
}

fn reported_ranges(result: &ResultData) -> Result<Vec<QuadratureRange>, String> {
    #[derive(Deserialize)]
    struct Reported {
        #[serde(default)]
        material_ranges: Vec<QuadratureRange>,
    }
    // Partial decoding skips large nodal arrays without allocating them again.
    let reported: Reported = serde_json::from_str(&result.field_json).map_err(|e| {
        format!(
            "Original quadrature report cannot be decoded at line {}, column {} ({:?})",
            e.line(),
            e.column(),
            e.classify()
        )
    })?;
    check_ranges(&result.motor, &result.study, reported.material_ranges)
}

fn check_ranges(
    motor: &Definition,
    study: &Study,
    ranges: Vec<QuadratureRange>,
) -> Result<Vec<QuadratureRange>, String> {
    if ranges.is_empty() {
        return Ok(ranges);
    }
    if study.material_model != crate::motor_field::MaterialModel::DeclaredBhCurves
        || ranges.len() > motor.materials.len()
    {
        return Err("Original quadrature ranges disagree with active material overrides".into());
    }
    for (index, range) in ranges.iter().enumerate() {
        let source = motor
            .materials
            .iter()
            .find(|m| m.region == range.region)
            .ok_or("Original quadrature range references an undeclared material")?;
        let endpoint = source
            .bh_points_t_a_per_m
            .last()
            .ok_or("Original quadrature range has no supplied source table")?
            .0;
        if ranges[..index].iter().any(|r| r.region == range.region)
            || !range.sampled_maximum_b_t.is_finite()
            || range.sampled_maximum_b_t < 0.
            || range.sampled_maximum_b_t > range.supplied_maximum_b_t
            || range.supplied_maximum_b_t != endpoint
        {
            return Err("Original quadrature range is duplicate, invalid or inconsistent with its source table".into());
        }
    }
    Ok(ranges)
}

/// Prepared original-field samples and bounded flux drawing data.
#[derive(Debug)]
pub struct Inspection {
    /// Reconstructed original-potential samples, including cache consistency checks.
    pub samples: Samples,
    /// Per-state isolines or explicit display-complexity failure.
    pub contours: [Result<Contours, String>; 3],
    /// Original bias assembly samples, or explicit missing/invalid report status.
    /// An empty successful vector means unreported, never a zero maximum.
    pub reported_quadrature: Result<Vec<QuadratureRange>, String>,
}

/// Prepare all field states and isolines outside the native event loop.
///
/// # Errors
/// Rejects original-field/cache inconsistencies. Contour-only failures remain
/// separate so scientific samples and raw artifact export stay available.
pub fn prepare(result: &ResultData) -> Result<Inspection, String> {
    let samples = from_result(result)?;
    let contours = std::array::from_fn(|state| contours(&samples, state));
    let reported_quadrature = reported_ranges(result);
    Ok(Inspection {
        samples,
        contours,
        reported_quadrature,
    })
}

/// Prepare external field samples, contours and original material-range reports.
///
/// Runs the same source, byte, topology and cache checks as [`from_artifact`]. A
/// separate bounded pass reads producer material diagnostics without retaining
/// nodal arrays again. Hosts must admit source-mesh memory and run this off-thread.
///
/// # Errors
/// Rejects original/cache inconsistencies. Range-only or contour-only failures
/// remain explicit in the returned inspection instead of hiding valid samples.
pub fn prepare_artifact<R: Read + Seek>(
    artifact: &crate::motor_field_artifact::Artifact,
    provider: impl FnOnce(&str) -> Result<R, String>,
) -> Result<Inspection, String> {
    artifact.validate_header()?;
    let mut reader = provider(&artifact.metadata.field_sha256)?;
    let samples = from_artifact(artifact, |_| Ok(&mut reader))?;
    let contours = std::array::from_fn(|state| contours(&samples, state));
    let reported_quadrature = (|| {
        use crate::motor_field_artifact::{DigestReader, IO_CHUNK_BYTES};
        #[derive(Deserialize)]
        struct Reported {
            #[serde(default)]
            material_ranges: Vec<QuadratureRange>,
        }
        reader.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
        let mut checked = DigestReader::new(reader.take(artifact.field_bytes + 1));
        let reported: Reported =
            serde_json::from_reader(BufReader::with_capacity(IO_CHUNK_BYTES, &mut checked))
                .map_err(|_| "Original quadrature report cannot be decoded".to_string())?;
        if checked.bytes != artifact.field_bytes
            || format!("{:x}", checked.digest.finalize()) != artifact.metadata.field_sha256
        {
            return Err("Original field changed during quadrature-report reading".into());
        }
        check_ranges(
            &artifact.metadata.motor,
            &artifact.metadata.study,
            reported.material_ranges,
        )
    })();
    Ok(Inspection {
        samples,
        contours,
        reported_quadrature,
    })
}

/// Build bounded flux isolines without smoothing across original element faces.
///
/// Each rectangular sample cell is split on a fixed diagonal. Segment endpoints
/// linearly interpolate sampled2πrAθ; curved P1-flux contours and unsampled field
/// extrema are not exactly represented. This is a display approximation only.
///
/// # Errors
/// Rejects malformed samples, unavailable states or excessive contour complexity.
pub fn contours(view: &Samples, state: usize) -> Result<Contours, String> {
    view.validate(&view.original_field_sha256)?;
    let field = view
        .fields
        .get(state)
        .ok_or("Motor field state unavailable")?;
    let maximum = field.flux.iter().map(|v| v.abs()).fold(0_f64, f64::max);
    let mut output = Contours {
        levels: Vec::new(),
        segments: Vec::new(),
    };
    if maximum == 0. {
        return Ok(output);
    }
    // Nineteen signed interior levels make interpolation/spacing explicit.
    output.levels = (1..20).map(|i| maximum * (-1. + i as f64 / 10.)).collect();
    let nr = SHAPE[0];
    for z in 0..SHAPE[1] - 1 {
        for r in 0..nr - 1 {
            let ids = [
                z * nr + r,
                z * nr + r + 1,
                (z + 1) * nr + r + 1,
                (z + 1) * nr + r,
            ];
            for t in [[ids[0], ids[1], ids[2]], [ids[0], ids[2], ids[3]]] {
                for level in &output.levels {
                    let mut crossings = Vec::with_capacity(2);
                    for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                        let (fa, fb) = (field.flux[a], field.flux[b]);
                        if (fa < *level && fb >= *level) || (fb < *level && fa >= *level) {
                            let p = sample_point(view.bounds, a % nr, a / nr);
                            let q = sample_point(view.bounds, b % nr, b / nr);
                            let u = (*level - fa) / (fb - fa);
                            crossings.push([p[0] + u * (q[0] - p[0]), p[1] + u * (q[1] - p[1])]);
                        }
                    }
                    if crossings.len() == 2 && crossings[0] != crossings[1] {
                        // Bound rendering work even for corrupted/oscillatory archived fields.
                        if output.segments.len() >= 100_000 {
                            return Err("Motor flux display exceeds100000 segment budget".into());
                        }
                        output.segments.push([crossings[0], crossings[1]]);
                    }
                }
            }
        }
    }
    Ok(output)
}
