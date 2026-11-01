//! Common Loudspeaker Format (CLF) text export and parsing.
//!
//! CLF is the CLF Group's directivity-balloon exchange format consumed
//! by room-acoustics tools (EASE, ODEON, CATT via the CLF reader). This
//! module writes the TAB-delimited authoring text (CT1/CT2) from a
//! finished BEM simulation and parses it back strictly; the secure
//! binary distribution files (CF1/CF2) are produced from this text by
//! the official CLF Editor and are out of scope for a pure-Rust writer.
//! The EASE GLL/GDF balloon containers are proprietary binaries with no
//! open writer specification, so CLF text — the documented authoring
//! input those ecosystems ingest — is the interchange surface here.
//!
//! Data model. CLF1 carries 8 octave bands on a 10 degree balloon
//! (36 azimuth arcs x 19 polar samples); CLF2 carries 24 third-octave
//! bands on a 5 degree balloon (72 x 37). The polar angle is measured
//! from the loudspeaker front axis (0 = on-axis, 180 = rear); the
//! azimuth arc angle rotates about that axis, starting at the top
//! vertical arc and increasing towards the speaker's right side. In
//! Sonium's speaker frame (`x` right, `y` up, `z` forward) the balloon
//! direction for azimuth `psi` and polar `rho` is therefore
//!
//! ```text
//! d = (sin(rho) sin(psi), sin(rho) cos(psi), cos(rho))
//! ```
//!
//! which matches the CLF cabinet frame (`+X` on-axis, `+Z` top,
//! `+Y = Z x X`). This mapping is also recorded verbatim in the
//! sidecar manifest written by [`write_clf_artifact`].
//!
//! Levels are absolute SPL in dB re 20 uPa at the measurement radius
//! for the simulated drive (`<BALLOON-REF> <absolute>`). Each band
//! level is the energy (mean-square) average of the simulated
//! frequencies assigned to that band; a band containing no simulated
//! frequency is an error, never an extrapolation. Because a BEM solve
//! is not a 1 W / 2.83 V sensitivity rating, `<SENSITIVITY>` is left
//! empty and the drive is described in `<MEASUREMENT-NOTE>` instead of
//! inventing a rating the simulation never established.

// Rust guideline compliant 2026-02-21

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sonium_xem::constants::REFERENCE_PRESSURE;

use crate::directivity_export::export_complex_directivity;
use crate::simulation::{ExecutionProfile, SimulationProvenance, SimulationResult};

/// Octave band centres written by CLF1, in Hz.
pub const CLF1_BANDS_HZ: [f64; 8] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0];

/// Third-octave band centres written by CLF2, in Hz.
pub const CLF2_BANDS_HZ: [f64; 24] = [
    100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0,
    2000.0, 2500.0, 3150.0, 4000.0, 5000.0, 6300.0, 8000.0, 10000.0, 12500.0, 16000.0, 20000.0,
];

/// Balloon levels are floored this many dB below the band axial level.
///
/// Exact interference nulls would otherwise write unbounded negative
/// levels into a format whose readers expect a plausible dynamic
/// range; the floor is disclosed here and in the sidecar manifest
/// instead of being hidden in the data.
pub const CLF_FLOOR_BELOW_AXIAL_DB: f64 = 120.0;

const CLF_MANIFEST_SCHEMA_VERSION: u32 = 1;
const SIDE_PLACEHOLDER: &str = "#";

/// Which CLF text variant to write.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClfType {
    /// Octave bands, 10 degree balloon.
    Clf1,
    /// Third-octave bands, 5 degree balloon.
    Clf2,
}

impl ClfType {
    /// Standard band centres for this variant, in Hz.
    #[must_use]
    pub fn bands_hz(self) -> &'static [f64] {
        match self {
            Self::Clf1 => &CLF1_BANDS_HZ,
            Self::Clf2 => &CLF2_BANDS_HZ,
        }
    }

    /// Balloon angular step in degrees.
    #[must_use]
    pub fn step_deg(self) -> f64 {
        match self {
            Self::Clf1 => 10.0,
            Self::Clf2 => 5.0,
        }
    }

    /// Azimuth arc count for a full-sphere balloon (rows per band).
    #[must_use]
    pub fn azimuth_count(self) -> usize {
        match self {
            Self::Clf1 => 36,
            Self::Clf2 => 72,
        }
    }

    /// Polar sample count from front to rear (columns per row).
    #[must_use]
    pub fn polar_count(self) -> usize {
        match self {
            Self::Clf1 => 19,
            Self::Clf2 => 37,
        }
    }

    /// Half-width of one band in octaves.
    fn band_half_width_octaves(self) -> f64 {
        match self {
            Self::Clf1 => 0.5,
            Self::Clf2 => 1.0 / 6.0,
        }
    }

    fn open_tag(self) -> &'static str {
        match self {
            Self::Clf1 => "<CLF1>",
            Self::Clf2 => "<CLF2>",
        }
    }

    fn close_tag(self) -> &'static str {
        match self {
            Self::Clf1 => "<CLF1END>",
            Self::Clf2 => "<CLF2END>",
        }
    }
}

/// CLF `<TYPE>` loudspeaker classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClfSpeakerType {
    /// Passive loudspeaker.
    Passive,
    /// Active loudspeaker.
    Active,
    /// Powered loudspeaker.
    Powered,
}

impl ClfSpeakerType {
    fn tag(self) -> &'static str {
        match self {
            Self::Passive => "<passive>",
            Self::Active => "<active>",
            Self::Powered => "<powered>",
        }
    }
}

/// Header metadata written into the CLF text file.
///
/// Optional string fields left as `None` are written as the `#`
/// placeholder the reference writers emit for absent data. Strings
/// must not contain TAB, CR, LF, `<`, or `>`: those would corrupt the
/// TAB-delimited tag grammar and are rejected, not escaped.
#[derive(Debug, Clone, PartialEq)]
pub struct ClfMetadata {
    /// Speaker model name (`<MODELNAME>`). Required, non-empty.
    pub model_name: String,
    /// Manufacturer name (`<MANUFACTURER>`).
    pub manufacturer: Option<String>,
    /// Product description (`<DESCRIPTION>`).
    pub description: Option<String>,
    /// Website (`<WEB-SITE>`).
    pub website: Option<String>,
    /// Cabinet weight in kilograms (`<WEIGHT>`).
    pub weight_kg: Option<f64>,
    /// Measurement contact (`<MEASUREMENT-CONTACT>`).
    pub measurement_contact: Option<String>,
    /// Measurement date, formatted `YYYY-MMM-DD` (e.g. `2026-OCT-31`).
    pub measurement_date: Option<String>,
    /// Extra measurement note; the simulation provenance sentence is
    /// appended automatically.
    pub measurement_note: Option<String>,
    /// Measurement environment description.
    pub measurement_environment: Option<String>,
    /// Loudspeaker classification (`<TYPE>`).
    pub speaker_type: ClfSpeakerType,
    /// Nominal impedance in ohms (`<IMPEDANCE>`). Written as `0`
    /// (unknown) when absent; never guessed from the simulation.
    pub nominal_impedance_ohm: Option<f64>,
}

impl ClfMetadata {
    fn validate(&self) -> Result<(), ClfError> {
        fn check_field(name: &str, value: &str) -> Result<(), ClfError> {
            if value
                .chars()
                .any(|c| matches!(c, '\t' | '\r' | '\n' | '<' | '>'))
            {
                return Err(ClfError::InvalidMetadata(format!(
                    "{name} contains a character the CLF tag grammar forbids"
                )));
            }
            Ok(())
        }
        if self.model_name.trim().is_empty() {
            return Err(ClfError::InvalidMetadata(
                "model name must not be empty".to_owned(),
            ));
        }
        check_field("model name", &self.model_name)?;
        for (name, value) in [
            ("manufacturer", &self.manufacturer),
            ("description", &self.description),
            ("website", &self.website),
            ("measurement contact", &self.measurement_contact),
            ("measurement note", &self.measurement_note),
            ("measurement environment", &self.measurement_environment),
        ] {
            if let Some(value) = value {
                check_field(name, value)?;
            }
        }
        if let Some(date) = &self.measurement_date {
            check_field("measurement date", date)?;
            validate_measurement_date(date)?;
        }
        if let Some(weight) = self.weight_kg
            && (!weight.is_finite() || weight < 0.0)
        {
            return Err(ClfError::InvalidMetadata(format!(
                "weight must be finite and non-negative, got {weight}"
            )));
        }
        if let Some(impedance) = self.nominal_impedance_ohm
            && (!impedance.is_finite() || impedance <= 0.0)
        {
            return Err(ClfError::InvalidMetadata(format!(
                "nominal impedance must be finite and positive, got {impedance}"
            )));
        }
        Ok(())
    }
}

fn validate_measurement_date(date: &str) -> Result<(), ClfError> {
    const MONTHS: [&str; 12] = [
        "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
    ];
    let parts: Vec<&str> = date.split('-').collect();
    let valid = parts.len() == 3
        && parts[0].len() == 4
        && parts[0].chars().all(|c| c.is_ascii_digit())
        && MONTHS.contains(&parts[1])
        && parts[2]
            .parse::<u32>()
            .is_ok_and(|day| (1..=31).contains(&day));
    if valid {
        Ok(())
    } else {
        Err(ClfError::InvalidMetadata(format!(
            "measurement date must be formatted YYYY-MMM-DD, got {date:?}"
        )))
    }
}

/// Controls for CLF export.
#[derive(Debug, Clone, PartialEq)]
pub struct ClfExportOptions {
    /// CLF variant to write.
    pub clf_type: ClfType,
    /// Restrict emitted bands to centres inside `[min_hz, max_hz]`
    /// (inclusive). `None` emits every standard band, which requires
    /// the simulation to cover all of them.
    pub band_range_hz: Option<(f64, f64)>,
    /// Header metadata.
    pub metadata: ClfMetadata,
}

/// Errors returned by CLF export and parsing.
#[derive(Debug)]
pub enum ClfError {
    /// Header metadata failed validation.
    InvalidMetadata(String),
    /// The simulation result or evaluation grid cannot support export.
    Directivity(String),
    /// A requested CLF band contains no simulated frequency.
    BandWithoutSimulation {
        /// Band centre frequency in Hz.
        band_hz: f64,
    },
    /// The evaluation grid is coarser than the CLF balloon step.
    GridTooCoarse {
        /// Largest angular gap in the source grid, in degrees.
        max_gap_deg: f64,
        /// Angular step the CLF variant requires, in degrees.
        step_deg: f64,
    },
    /// CLF text failed strict parsing.
    Parse(String),
    /// Writing an artifact file failed.
    Io(std::io::Error),
}

impl fmt::Display for ClfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMetadata(message) => write!(f, "invalid CLF metadata: {message}"),
            Self::Directivity(message) => write!(f, "CLF directivity export failed: {message}"),
            Self::BandWithoutSimulation { band_hz } => write!(
                f,
                "CLF band at {band_hz} Hz contains no simulated frequency; \
                 widen the simulation frequency grid or restrict band_range_hz"
            ),
            Self::GridTooCoarse {
                max_gap_deg,
                step_deg,
            } => write!(
                f,
                "directivity grid angular gap {max_gap_deg:.3} deg exceeds the CLF balloon \
                 step {step_deg:.3} deg; rerun with a finer spherical evaluation grid"
            ),
            Self::Parse(message) => write!(f, "invalid CLF text: {message}"),
            Self::Io(error) => write!(f, "writing CLF artifact failed: {error}"),
        }
    }
}

impl std::error::Error for ClfError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<std::io::Error> for ClfError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

/// One parsed or exported CLF frequency band.
#[derive(Debug, Clone, PartialEq)]
pub struct ClfBand {
    /// Band centre frequency in Hz.
    pub frequency_hz: f64,
    /// Balloon levels in dB, indexed `[azimuth][polar]`.
    pub levels_db: Vec<Vec<f64>>,
}

/// A parsed CLF text file.
#[derive(Debug, Clone, PartialEq)]
pub struct ClfFile {
    /// CLF variant declared by the opening tag.
    pub clf_type: ClfType,
    /// Header `(tag, value)` pairs in file order, tags without brackets.
    pub header: Vec<(String, String)>,
    /// Frequency bands in file order.
    pub bands: Vec<ClfBand>,
    /// Parsed `<AXIAL-SPECTRUM>` values, when present and non-empty.
    pub axial_spectrum_db: Option<Vec<f64>>,
    /// Parsed `<SENSITIVITY>` values, when present and non-empty.
    pub sensitivity_db: Option<Vec<f64>>,
}

impl ClfFile {
    /// Returns the first header value for `tag` (without brackets).
    #[must_use]
    pub fn header_value(&self, tag: &str) -> Option<&str> {
        self.header
            .iter()
            .find(|(name, _)| name == tag)
            .map(|(_, value)| value.as_str())
    }
}

/// Sidecar manifest for a written CLF artifact.
///
/// The CLF text format has no provenance fields, so everything needed
/// to audit the balloon (band assignment, angle convention, solver
/// provenance, content hash) travels in this JSON sidecar, following
/// the CEA-2034 manifest pattern in [`crate::cea2034_output`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClfArtifactManifest {
    /// Manifest schema version.
    pub schema_version: u32,
    /// CLF variant written.
    pub clf_type: ClfType,
    /// Emitted band centres in Hz, in file order.
    pub bands_hz: Vec<f64>,
    /// Simulated frequencies energy-averaged into each emitted band.
    pub band_simulation_frequencies_hz: Vec<Vec<f64>>,
    /// Balloon angular step in degrees.
    pub angular_step_deg: f64,
    /// Azimuth arc count per band.
    pub azimuth_count: usize,
    /// Polar sample count per arc.
    pub polar_count: usize,
    /// Measurement sphere radius the levels refer to, in metres.
    pub measurement_distance_m: f64,
    /// Acoustic origin the balloon was evaluated about, in metres.
    pub origin_m: [f64; 3],
    /// Verbatim angle-convention statement (see module docs).
    pub angle_convention: String,
    /// Balloon level floor below the band axial level, in dB.
    pub floor_below_axial_db: f64,
    /// `solved` for a golden-profile solve, `reduced` for preview.
    pub model_fidelity: String,
    /// Solver provenance of the underlying simulation, verbatim.
    pub provenance: SimulationProvenance,
    /// SHA-256 of the CLF text bytes, lowercase hex.
    pub clf_sha256: String,
}

/// Paths written by [`write_clf_artifact`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClfArtifactPaths {
    /// The CLF text (`.tab`) file.
    pub clf: PathBuf,
    /// The JSON sidecar manifest.
    pub manifest: PathBuf,
}

struct BandLevels {
    frequency_hz: f64,
    sim_frequencies_hz: Vec<f64>,
    axial_spl_db: f64,
    levels_db: Vec<Vec<f64>>,
}

struct ExportData {
    bands: Vec<BandLevels>,
    measurement_distance_m: f64,
}

fn build_export_data(
    result: &SimulationResult,
    eval_points: &[[f64; 3]],
    origin: [f64; 3],
    options: &ClfExportOptions,
) -> Result<ExportData, ClfError> {
    options.metadata.validate()?;
    let grid = export_complex_directivity(result, eval_points, origin)
        .map_err(|error| ClfError::Directivity(error.to_string()))?;

    // Full-sphere coverage: polar axis must reach both poles and the
    // azimuth axis must wrap without a gap larger than the CLF step.
    let vertical = grid.vertical_angles();
    if vertical.first().is_none_or(|&v| v.abs() > 1.0e-9)
        || vertical.last().is_none_or(|&v| (v - 180.0).abs() > 1.0e-9)
    {
        return Err(ClfError::Directivity(
            "CLF export requires a full-sphere directivity grid whose vertical axis \
             includes both poles (0 and 180 degrees)"
                .to_owned(),
        ));
    }
    let step_deg = options.clf_type.step_deg();
    let max_gap = max_axis_gap(grid.horizontal_angles(), true).max(max_axis_gap(vertical, false));
    if max_gap > step_deg + 1.0e-9 {
        return Err(ClfError::GridTooCoarse {
            max_gap_deg: max_gap,
            step_deg,
        });
    }

    // Absolute on-axis pressure per frequency from the evaluation point
    // on the +z axis; the grid export above already proved it exists.
    let mut on_axis: Option<(usize, f64)> = None;
    for (index, point) in eval_points.iter().enumerate() {
        let d = [
            point[0] - origin[0],
            point[1] - origin[1],
            point[2] - origin[2],
        ];
        let radius = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if radius > 0.0 && d[2] / radius >= 1.0 - 1.0e-12 {
            on_axis = Some((index, radius));
            break;
        }
    }
    let Some((on_axis_point, measurement_distance_m)) = on_axis else {
        return Err(ClfError::Directivity(
            "no evaluation point lies on the acoustic axis (+z)".to_owned(),
        ));
    };

    if let Some((min_hz, max_hz)) = options.band_range_hz
        && (!min_hz.is_finite() || !max_hz.is_finite() || min_hz <= 0.0 || max_hz < min_hz)
    {
        return Err(ClfError::InvalidMetadata(format!(
            "band range must be finite with 0 < min <= max, got ({min_hz}, {max_hz})"
        )));
    }
    let selected: Vec<f64> = options
        .clf_type
        .bands_hz()
        .iter()
        .copied()
        .filter(|&band| match options.band_range_hz {
            Some((min_hz, max_hz)) => band >= min_hz && band <= max_hz,
            None => true,
        })
        .collect();
    if selected.is_empty() {
        return Err(ClfError::InvalidMetadata(
            "band range selects no standard CLF band".to_owned(),
        ));
    }

    // Assign every simulated frequency to its nearest selected band
    // when inside that band's half-width; ties go to the lower band
    // because bands are scanned in ascending order with strict <.
    let half_width = options.clf_type.band_half_width_octaves();
    let mut band_freq_indices: Vec<Vec<usize>> = vec![Vec::new(); selected.len()];
    for (fi, &frequency) in result.frequencies.iter().enumerate() {
        let mut best: Option<(usize, f64)> = None;
        for (band_index, &band_hz) in selected.iter().enumerate() {
            let distance = (frequency / band_hz).log2().abs();
            if distance <= half_width * (1.0 + 1.0e-12)
                && best.is_none_or(|(_, current)| distance < current)
            {
                best = Some((band_index, distance));
            }
        }
        if let Some((band_index, _)) = best {
            band_freq_indices[band_index].push(fi);
        }
    }
    for (band_index, &band_hz) in selected.iter().enumerate() {
        if band_freq_indices[band_index].is_empty() {
            return Err(ClfError::BandWithoutSimulation { band_hz });
        }
    }

    let azimuth_count = options.clf_type.azimuth_count();
    let polar_count = options.clf_type.polar_count();
    // Balloon directions as grid angles (theta from +y, phi atan2(z,x)).
    let mut directions: Vec<(f64, f64)> = Vec::with_capacity(azimuth_count * polar_count);
    for azimuth_index in 0..azimuth_count {
        let psi = (azimuth_index as f64 * step_deg).to_radians();
        for polar_index in 0..polar_count {
            let rho = (polar_index as f64 * step_deg).to_radians();
            let (sin_rho, cos_rho) = rho.sin_cos();
            let (sin_psi, cos_psi) = psi.sin_cos();
            let dir = [sin_rho * sin_psi, sin_rho * cos_psi, cos_rho];
            let theta = dir[1].clamp(-1.0, 1.0).acos();
            let phi = dir[2].atan2(dir[0]).rem_euclid(std::f64::consts::TAU);
            directions.push((theta, phi));
        }
    }

    let ref_pressure_sq = REFERENCE_PRESSURE * REFERENCE_PRESSURE;
    let mut bands = Vec::with_capacity(selected.len());
    for (band_index, &band_hz) in selected.iter().enumerate() {
        let freq_indices = &band_freq_indices[band_index];
        // Axial band level from the absolute on-axis pressures.
        let axial_energy: f64 = freq_indices
            .iter()
            .map(|&fi| result.complex_pressure[[fi, on_axis_point]].norm_sqr())
            .sum::<f64>()
            / freq_indices.len() as f64;
        if !axial_energy.is_finite() || axial_energy <= 0.0 {
            return Err(ClfError::Directivity(format!(
                "on-axis pressure energy in the {band_hz} Hz band is zero or non-finite"
            )));
        }
        let axial_spl_db = 10.0 * ((axial_energy / 2.0) / ref_pressure_sq).log10();
        let floor_db = axial_spl_db - CLF_FLOOR_BELOW_AXIAL_DB;

        let mut levels_db = Vec::with_capacity(azimuth_count);
        for azimuth_index in 0..azimuth_count {
            let mut row = Vec::with_capacity(polar_count);
            for polar_index in 0..polar_count {
                let (theta, phi) = directions[azimuth_index * polar_count + polar_index];
                let mut energy = 0.0f64;
                for &fi in freq_indices {
                    let pattern = grid
                        .try_interpolate(theta, phi, result.frequencies[fi])
                        .map_err(|error| ClfError::Directivity(error.to_string()))?;
                    energy += pattern.norm_sqr()
                        * result.complex_pressure[[fi, on_axis_point]].norm_sqr();
                }
                energy /= freq_indices.len() as f64;
                let level = if energy > 0.0 {
                    10.0 * ((energy / 2.0) / ref_pressure_sq).log10()
                } else {
                    floor_db
                };
                row.push(level.max(floor_db));
            }
            levels_db.push(row);
        }
        bands.push(BandLevels {
            frequency_hz: band_hz,
            sim_frequencies_hz: freq_indices
                .iter()
                .map(|&fi| result.frequencies[fi])
                .collect(),
            axial_spl_db,
            levels_db,
        });
    }

    Ok(ExportData {
        bands,
        measurement_distance_m,
    })
}

fn max_axis_gap(axis: &[f64], circular: bool) -> f64 {
    let mut max_gap = 0.0f64;
    for pair in axis.windows(2) {
        max_gap = max_gap.max(pair[1] - pair[0]);
    }
    if circular && let (Some(&first), Some(&last)) = (axis.first(), axis.last()) {
        max_gap = max_gap.max(first + 360.0 - last);
    }
    max_gap
}

fn render_clf_text(
    data: &ExportData,
    result: &SimulationResult,
    options: &ClfExportOptions,
) -> String {
    let metadata = &options.metadata;
    let mut out = String::new();
    let mut line = |text: &str| {
        out.push_str(text);
        out.push('\n');
    };
    fn optional(value: &Option<String>) -> &str {
        value.as_deref().unwrap_or(SIDE_PLACEHOLDER)
    }
    let min_band = data.bands.first().map_or(0.0, |band| band.frequency_hz);
    let max_band = data.bands.last().map_or(0.0, |band| band.frequency_hz);

    line(options.clf_type.open_tag());
    line("<VERSION>\t1");
    line(&format!("<MODELNAME>\t{}", metadata.model_name));
    line(&format!("<INFOFILE>\t{SIDE_PLACEHOLDER}"));
    line(&format!(
        "<MANUFACTURER>\t{}",
        optional(&metadata.manufacturer)
    ));
    line(&format!("<WEB-SITE>\t{}", optional(&metadata.website)));
    line(&format!(
        "<DESCRIPTION>\t{}",
        optional(&metadata.description)
    ));
    line(&format!("<COLORS>\t{SIDE_PLACEHOLDER}"));
    line(&format!("<MOUNTING>\t{SIDE_PLACEHOLDER}"));
    line(&format!(
        "<WEIGHT>\t{:.1}",
        metadata.weight_kg.unwrap_or(0.0)
    ));
    line(&format!("<MINBAND>\t{min_band:.0}"));
    line(&format!("<MAXBAND>\t{max_band:.0}"));
    line(&format!(
        "<MEASUREMENT-CONTACT>\t{}",
        optional(&metadata.measurement_contact)
    ));
    line(&format!("<MEASUREMENT-EMAIL>\t{SIDE_PLACEHOLDER}"));
    line(&format!(
        "<MEASUREMENT-DATE>\t{}",
        optional(&metadata.measurement_date)
    ));
    let provenance_note = format!(
        "Sonium BEM simulation (model_fidelity={}); absolute SPL at {:.4} m for the \
         simulated drive; not a measured sensitivity rating",
        model_fidelity(&result.provenance),
        data.measurement_distance_m
    );
    let note = match &metadata.measurement_note {
        Some(note) => format!("{note} | {provenance_note}"),
        None => provenance_note,
    };
    line(&format!("<MEASUREMENT-NOTE>\t{note}"));
    line(&format!(
        "<MEASUREMENT-ENVIRONMENT>\t{}",
        optional(&metadata.measurement_environment)
    ));
    line(&format!(
        "<MEASUREMENT-DISTANCE>\t{:.4}",
        data.measurement_distance_m
    ));
    line("<MEASUREMENT-INPUTVOLTAGE>\t0");
    line(&format!("<TYPE>\t{}", metadata.speaker_type.tag()));
    // No sensitivity rating is claimed for a simulated drive.
    line("<SENSITIVITY>\t");
    line(&format!("<SENSITIVITY-INFO>\t{SIDE_PLACEHOLDER}"));
    line(&format!(
        "<IMPEDANCE>\t{:.0}",
        metadata.nominal_impedance_ohm.unwrap_or(0.0)
    ));
    line(&format!("<IMPEDANCE-INFO>\t{SIDE_PLACEHOLDER}"));
    line("<TOTMAXINPUT>\t0\t0");
    line("<RADIATION>\t<fullsphere>");
    let axial: Vec<String> = data
        .bands
        .iter()
        .map(|band| format!("{:.2}", band.axial_spl_db))
        .collect();
    line(&format!("<AXIAL-SPECTRUM>\t{}", axial.join("\t")));
    line(&format!(
        "<AXIAL-SPECTRUM-INFO>\tat {:.4} m",
        data.measurement_distance_m
    ));
    line("<BALLOON-SYMMETRY>\t<none>");
    line("<BALLOON-ARC-ORDER>\t<default>");
    line("<BALLOON-REF>\t<absolute>\t<SIGN>\t<actual>");

    for band in &data.bands {
        line(&format!("<BAND>\t{:.0}", band.frequency_hz));
        for row in &band.levels_db {
            let values: Vec<String> = row.iter().map(|level| format!("{level:.2}")).collect();
            line(&values.join("\t"));
        }
    }

    line("<CABINET-SYSTEM>");
    line(options.clf_type.close_tag());
    out
}

fn model_fidelity(provenance: &SimulationProvenance) -> &'static str {
    match provenance.execution_profile {
        ExecutionProfile::Golden => "solved",
        ExecutionProfile::Preview => "reduced",
    }
}

/// Exports a simulation as CLF authoring text.
///
/// `eval_points` must be the full-sphere set the simulation ran with
/// (see [`crate::directivity_export::spherical_eval_points`]) and
/// `origin` the acoustic origin those points surround.
///
/// # Errors
///
/// Returns [`ClfError`] for invalid metadata, a directivity grid that
/// is not a full sphere at CLF resolution, or a CLF band containing no
/// simulated frequency.
pub fn export_clf_text(
    result: &SimulationResult,
    eval_points: &[[f64; 3]],
    origin: [f64; 3],
    options: &ClfExportOptions,
) -> Result<String, ClfError> {
    let data = build_export_data(result, eval_points, origin, options)?;
    Ok(render_clf_text(&data, result, options))
}

/// Writes a CLF text file plus its JSON sidecar manifest.
///
/// Files are `{file_stem}.tab` and `{file_stem}.clf-manifest.json`
/// inside `output_dir` (created when missing).
///
/// # Errors
///
/// Returns [`ClfError`] when export fails or a file cannot be written.
pub fn write_clf_artifact(
    output_dir: &Path,
    file_stem: &str,
    result: &SimulationResult,
    eval_points: &[[f64; 3]],
    origin: [f64; 3],
    options: &ClfExportOptions,
) -> Result<ClfArtifactPaths, ClfError> {
    if file_stem.trim().is_empty()
        || file_stem
            .chars()
            .any(|c| matches!(c, '/' | '\\' | '\t' | '\r' | '\n'))
    {
        return Err(ClfError::InvalidMetadata(format!(
            "CLF file stem must be a plain file name, got {file_stem:?}"
        )));
    }
    let data = build_export_data(result, eval_points, origin, options)?;
    let text = render_clf_text(&data, result, options);
    let digest = Sha256::digest(text.as_bytes());
    let manifest = ClfArtifactManifest {
        schema_version: CLF_MANIFEST_SCHEMA_VERSION,
        clf_type: options.clf_type,
        bands_hz: data.bands.iter().map(|band| band.frequency_hz).collect(),
        band_simulation_frequencies_hz: data
            .bands
            .iter()
            .map(|band| band.sim_frequencies_hz.clone())
            .collect(),
        angular_step_deg: options.clf_type.step_deg(),
        azimuth_count: options.clf_type.azimuth_count(),
        polar_count: options.clf_type.polar_count(),
        measurement_distance_m: data.measurement_distance_m,
        origin_m: origin,
        angle_convention:
            "polar angle from the front (+z speaker) axis, 0=on-axis; azimuth arc about that \
             axis from the top (+y) towards the right (+x); direction = \
             (sin(polar)sin(azimuth), sin(polar)cos(azimuth), cos(polar)) in the speaker frame"
                .to_owned(),
        floor_below_axial_db: CLF_FLOOR_BELOW_AXIAL_DB,
        model_fidelity: model_fidelity(&result.provenance).to_owned(),
        provenance: result.provenance.clone(),
        clf_sha256: digest.iter().map(|byte| format!("{byte:02x}")).collect(),
    };
    fs::create_dir_all(output_dir)?;
    let clf_path = output_dir.join(format!("{file_stem}.tab"));
    let manifest_path = output_dir.join(format!("{file_stem}.clf-manifest.json"));
    fs::write(&clf_path, text)?;
    let manifest_json = serde_json::to_string_pretty(&manifest).map_err(|error| {
        ClfError::Io(std::io::Error::other(format!(
            "serialize CLF manifest: {error}"
        )))
    })?;
    fs::write(&manifest_path, manifest_json)?;
    Ok(ClfArtifactPaths {
        clf: clf_path,
        manifest: manifest_path,
    })
}

/// Parses CLF authoring text strictly.
///
/// The grammar enforced here is the documented CLF text structure:
/// opening `<CLF1>`/`<CLF2>` tag, TAB-separated header tags, one
/// `<BAND>` block per standard band centre with exactly
/// `azimuth_count` rows of `polar_count` finite levels, and the
/// matching `<CLF1END>`/`<CLF2END>` terminator as the last non-empty
/// line. Anything else is rejected with the offending line number.
///
/// # Errors
///
/// Returns [`ClfError::Parse`] for any structural or numeric violation.
pub fn parse_clf_text(text: &str) -> Result<ClfFile, ClfError> {
    let parse_err =
        |line: usize, message: String| ClfError::Parse(format!("line {line}: {message}"));
    let lines: Vec<&str> = text.lines().collect();
    let mut cursor = 0usize;

    // Opening tag: first non-empty line.
    while cursor < lines.len() && lines[cursor].trim().is_empty() {
        cursor += 1;
    }
    let Some(first) = lines.get(cursor).map(|line| line.trim()) else {
        return Err(ClfError::Parse("empty CLF text".to_owned()));
    };
    let clf_type = match first {
        "<CLF1>" => ClfType::Clf1,
        "<CLF2>" => ClfType::Clf2,
        other => {
            return Err(parse_err(
                cursor + 1,
                format!("expected <CLF1> or <CLF2>, got {other:?}"),
            ));
        }
    };
    cursor += 1;

    let mut header: Vec<(String, String)> = Vec::new();
    let mut bands: Vec<ClfBand> = Vec::new();
    let mut terminated = false;
    while cursor < lines.len() {
        let raw = lines[cursor];
        let line_no = cursor + 1;
        cursor += 1;
        let line = raw.trim_end_matches('\r');
        if line.trim().is_empty() {
            continue;
        }
        if line.trim() == clf_type.close_tag() {
            terminated = true;
            // Only blank lines may follow the terminator.
            if lines[cursor..].iter().any(|rest| !rest.trim().is_empty()) {
                return Err(parse_err(
                    line_no + 1,
                    "content after the CLF terminator".to_owned(),
                ));
            }
            break;
        }
        let Some(rest) = line.strip_prefix('<') else {
            return Err(parse_err(
                line_no,
                "expected a <TAG> line outside band data".to_owned(),
            ));
        };
        let Some(close) = rest.find('>') else {
            return Err(parse_err(line_no, "unterminated <TAG>".to_owned()));
        };
        let tag = &rest[..close];
        let after = &rest[close + 1..];
        let value = if after.is_empty() {
            ""
        } else if let Some(value) = after.strip_prefix('\t') {
            value
        } else {
            return Err(parse_err(
                line_no,
                format!("<{tag}> must be followed by TAB or end of line"),
            ));
        };
        if tag == "BAND" {
            let frequency_hz: f64 = value
                .trim()
                .parse()
                .map_err(|_| parse_err(line_no, format!("bad <BAND> frequency {value:?}")))?;
            if !clf_type
                .bands_hz()
                .iter()
                .any(|&standard| (standard - frequency_hz).abs() < 0.5)
            {
                return Err(parse_err(
                    line_no,
                    format!("{frequency_hz} Hz is not a standard band centre for this CLF type"),
                ));
            }
            if bands
                .last()
                .is_some_and(|band: &ClfBand| frequency_hz <= band.frequency_hz)
            {
                return Err(parse_err(
                    line_no,
                    "band frequencies must be strictly ascending".to_owned(),
                ));
            }
            let mut levels_db = Vec::with_capacity(clf_type.azimuth_count());
            for _ in 0..clf_type.azimuth_count() {
                let Some(row_line) = lines.get(cursor) else {
                    return Err(parse_err(
                        cursor + 1,
                        "file ends inside a <BAND> block".to_owned(),
                    ));
                };
                let row_no = cursor + 1;
                cursor += 1;
                let fields: Vec<&str> = row_line.trim_end_matches('\r').split('\t').collect();
                if fields.len() != clf_type.polar_count() {
                    return Err(parse_err(
                        row_no,
                        format!(
                            "balloon row has {} values, expected {}",
                            fields.len(),
                            clf_type.polar_count()
                        ),
                    ));
                }
                let mut row = Vec::with_capacity(fields.len());
                for field in fields {
                    let level: f64 = field
                        .trim()
                        .parse()
                        .map_err(|_| parse_err(row_no, format!("bad balloon level {field:?}")))?;
                    if !level.is_finite() {
                        return Err(parse_err(row_no, "balloon level is not finite".to_owned()));
                    }
                    row.push(level);
                }
                levels_db.push(row);
            }
            bands.push(ClfBand {
                frequency_hz,
                levels_db,
            });
        } else if bands.is_empty() {
            header.push((tag.to_owned(), value.to_owned()));
        }
        // Footer tags after the bands (e.g. <CABINET-SYSTEM>) are
        // accepted but not retained.
    }
    if !terminated {
        return Err(ClfError::Parse(format!(
            "missing {} terminator",
            clf_type.close_tag()
        )));
    }
    if bands.is_empty() {
        return Err(ClfError::Parse("no <BAND> blocks".to_owned()));
    }

    let numeric_header = |tag: &str| -> Result<Option<Vec<f64>>, ClfError> {
        let Some((_, value)) = header.iter().find(|(name, _)| name == tag) else {
            return Ok(None);
        };
        if value.trim().is_empty() {
            return Ok(None);
        }
        let mut values = Vec::new();
        for field in value.split('\t') {
            let parsed: f64 = field
                .trim()
                .parse()
                .map_err(|_| ClfError::Parse(format!("<{tag}> value {field:?} is not a number")))?;
            if !parsed.is_finite() {
                return Err(ClfError::Parse(format!("<{tag}> value is not finite")));
            }
            values.push(parsed);
        }
        Ok(Some(values))
    };

    Ok(ClfFile {
        clf_type,
        bands,
        axial_spectrum_db: numeric_header("AXIAL-SPECTRUM")?,
        sensitivity_db: numeric_header("SENSITIVITY")?,
        header,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::directivity_export::spherical_eval_points;
    use num_complex::Complex64;
    use sonium_compute::HostMatrix;

    const ORIGIN: [f64; 3] = [0.0, 0.0, 0.14];

    fn metadata() -> ClfMetadata {
        ClfMetadata {
            model_name: "Sonium Test Two-Way".to_owned(),
            manufacturer: Some("Sonium".to_owned()),
            description: None,
            website: None,
            weight_kg: Some(6.5),
            measurement_contact: None,
            measurement_date: Some("2026-OCT-31".to_owned()),
            measurement_note: None,
            measurement_environment: Some("simulated free field".to_owned()),
            speaker_type: ClfSpeakerType::Passive,
            nominal_impedance_ohm: Some(8.0),
        }
    }

    fn clf1_subset_options() -> ClfExportOptions {
        ClfExportOptions {
            clf_type: ClfType::Clf1,
            band_range_hz: Some((250.0, 1000.0)),
            metadata: metadata(),
        }
    }

    /// Synthetic result whose pressure amplitude is
    /// `amplitudes[fi] * (0.5 + 0.5 * dir_z)` at every point: unity on
    /// axis, half at the sides, and an exact null at the rear.
    #[expect(
        deprecated,
        reason = "fixture must populate every SimulationResult field, including legacy ones"
    )]
    fn synthetic_result(
        frequencies: Vec<f64>,
        amplitudes: Vec<f64>,
        points: &[[f64; 3]],
    ) -> SimulationResult {
        let n_freqs = frequencies.len();
        let n_points = points.len();
        let mut complex_pressure = HostMatrix::zeros(n_freqs, n_points);
        for fi in 0..n_freqs {
            for pi in 0..n_points {
                let dir_z = points[pi][2] - ORIGIN[2];
                complex_pressure[[fi, pi]] =
                    Complex64::new(amplitudes[fi] * (0.5 + 0.5 * dir_z), 0.0);
            }
        }
        SimulationResult {
            frequencies,
            spl: HostMatrix::zeros(n_freqs, n_points),
            phase: HostMatrix::zeros(n_freqs, n_points),
            complex_pressure,
            woofer_electrical_impedance_ohm: vec![None; n_freqs],
            tweeter_electrical_impedance_ohm: vec![None; n_freqs],
            driver_electrical_impedances_ohm: vec![vec![None; 2]; n_freqs],
            radiation_matrices: vec![None; n_freqs],
            radiation_matrix_diagnostics: vec![None; n_freqs],
            thermal_driver_states: vec![[None, None]; n_freqs],
            driver_thermal_states: vec![vec![None; 2]; n_freqs],
            power_ledgers: vec![None; n_freqs],
            product_reference_sweep: None,
            structural_responses: Vec::new(),
            driver_velocities_bem: vec![vec![]; n_freqs],
            exact_residual_evaluations: 0,
            provenance: Default::default(),
        }
    }

    fn grid_points(step_deg: f64) -> Vec<[f64; 3]> {
        let n_horizontal = (360.0 / step_deg) as usize;
        let n_vertical = (180.0 / step_deg) as usize + 1;
        let horizontal: Vec<f64> = (0..n_horizontal).map(|i| i as f64 * step_deg).collect();
        let vertical: Vec<f64> = (0..n_vertical).map(|i| i as f64 * step_deg).collect();
        spherical_eval_points(ORIGIN, 1.0, &horizontal, &vertical)
    }

    fn band_fixture() -> (SimulationResult, Vec<[f64; 3]>) {
        // 200 and 300 Hz fall in the 250 Hz octave band, 900 Hz in the
        // 1000 Hz band; no frequency reaches the 500 Hz band between
        // them, which the roundtrip test first asserts is an error.
        let points = grid_points(10.0);
        let result = synthetic_result(vec![200.0, 300.0, 900.0], vec![1.0, 2.0, 4.0], &points);
        (result, points)
    }

    fn expected_spl_db(peak_energy_mean: f64) -> f64 {
        10.0 * ((peak_energy_mean / 2.0) / (REFERENCE_PRESSURE * REFERENCE_PRESSURE)).log10()
    }

    #[test]
    fn roundtrip_preserves_bands_levels_and_axial_spectrum() {
        let (result, points) = band_fixture();
        let options = ClfExportOptions {
            band_range_hz: Some((250.0, 1000.0)),
            ..clf1_subset_options()
        };
        // The 500 Hz band has no simulated frequency: excluding it via
        // the range is not possible (it lies between 250 and 1000), so
        // export must fail closed rather than fabricate the band.
        assert!(matches!(
            export_clf_text(&result, &points, ORIGIN, &options),
            Err(ClfError::BandWithoutSimulation { band_hz: 500.0 })
        ));

        // Add a 500 Hz sample and export for real.
        let result = synthetic_result(
            vec![200.0, 300.0, 500.0, 900.0],
            vec![1.0, 2.0, 3.0, 4.0],
            &points,
        );
        let text = export_clf_text(&result, &points, ORIGIN, &options).expect("CLF export");
        let parsed = parse_clf_text(&text).expect("CLF parse");
        assert_eq!(parsed.clf_type, ClfType::Clf1);
        assert_eq!(
            parsed.header_value("MODELNAME"),
            Some("Sonium Test Two-Way")
        );
        assert_eq!(parsed.header_value("RADIATION"), Some("<fullsphere>"));
        assert_eq!(parsed.bands.len(), 3);
        assert_eq!(parsed.bands[0].frequency_hz, 250.0);
        assert_eq!(parsed.bands[2].frequency_hz, 1000.0);
        for band in &parsed.bands {
            assert_eq!(band.levels_db.len(), 36);
            assert!(band.levels_db.iter().all(|row| row.len() == 19));
        }
        // Band axial levels: 250 Hz averages amplitudes 1 and 2
        // (energies 1 and 4), 500 Hz has 3, 1000 Hz has 4.
        let axial = parsed.axial_spectrum_db.expect("axial spectrum");
        let expected = [
            expected_spl_db(2.5),
            expected_spl_db(9.0),
            expected_spl_db(16.0),
        ];
        for (value, want) in axial.iter().zip(expected) {
            assert!((value - want).abs() < 0.011, "axial {value} vs {want}");
        }
        // Front column equals the axial level on every arc; the rear
        // null sits exactly at the disclosed floor; the side sample
        // (polar 90) is 20*log10(0.5) below axial.
        for (band_index, band) in parsed.bands.iter().enumerate() {
            for row in &band.levels_db {
                assert!(
                    (row[0] - axial[band_index]).abs() < 0.011,
                    "front {} vs axial {}",
                    row[0],
                    axial[band_index]
                );
                assert!(
                    (row[18] - (axial[band_index] - CLF_FLOOR_BELOW_AXIAL_DB)).abs() < 0.011,
                    "rear {} vs floor",
                    row[18]
                );
            }
            // Azimuth 0, polar 90 is the top direction.
            let side = band.levels_db[0][9];
            assert!(
                (side - (axial[band_index] + 20.0 * 0.5f64.log10())).abs() < 0.05,
                "side {side}"
            );
        }
        assert!(parsed.sensitivity_db.is_none());
    }

    #[test]
    fn clf2_roundtrip_uses_third_octave_5_degree_grid() {
        let points = grid_points(5.0);
        // 390 Hz lands in the 400 Hz third-octave band, 510 Hz in 500.
        let result = synthetic_result(vec![390.0, 510.0], vec![1.0, 1.0], &points);
        let options = ClfExportOptions {
            clf_type: ClfType::Clf2,
            band_range_hz: Some((400.0, 500.0)),
            metadata: metadata(),
        };
        let text = export_clf_text(&result, &points, ORIGIN, &options).expect("CLF2 export");
        assert!(text.starts_with("<CLF2>\n"));
        let parsed = parse_clf_text(&text).expect("CLF2 parse");
        assert_eq!(parsed.clf_type, ClfType::Clf2);
        let freqs: Vec<f64> = parsed.bands.iter().map(|band| band.frequency_hz).collect();
        assert_eq!(freqs, vec![400.0, 500.0]);
        for band in &parsed.bands {
            assert_eq!(band.levels_db.len(), 72);
            assert!(band.levels_db.iter().all(|row| row.len() == 37));
        }
    }

    #[test]
    fn coarse_grid_is_rejected_for_clf1() {
        let points = grid_points(45.0);
        let result = synthetic_result(vec![500.0], vec![1.0], &points);
        assert!(matches!(
            export_clf_text(&result, &points, ORIGIN, &clf1_subset_options()),
            Err(ClfError::GridTooCoarse { .. })
        ));
    }

    #[test]
    fn invalid_metadata_is_rejected() {
        let (result, points) = band_fixture();
        let mut options = clf1_subset_options();
        options.metadata.model_name = "Bad\tName".to_owned();
        assert!(matches!(
            export_clf_text(&result, &points, ORIGIN, &options),
            Err(ClfError::InvalidMetadata(_))
        ));
        let mut options = clf1_subset_options();
        options.metadata.measurement_date = Some("31/10/2026".to_owned());
        assert!(matches!(
            export_clf_text(&result, &points, ORIGIN, &options),
            Err(ClfError::InvalidMetadata(_))
        ));
    }

    #[test]
    fn parser_rejects_structural_damage() {
        let points = grid_points(10.0);
        let result = synthetic_result(vec![250.0, 500.0, 1000.0], vec![1.0, 1.0, 1.0], &points);
        let text =
            export_clf_text(&result, &points, ORIGIN, &clf1_subset_options()).expect("export");

        // Missing terminator.
        let truncated = text.replace("<CLF1END>\n", "");
        assert!(matches!(
            parse_clf_text(&truncated),
            Err(ClfError::Parse(_))
        ));
        // Non-standard band centre.
        let wrong_band = text.replace("<BAND>\t250", "<BAND>\t260");
        assert!(matches!(
            parse_clf_text(&wrong_band),
            Err(ClfError::Parse(_))
        ));
        // A dropped balloon value breaks the row width.
        let mut lines: Vec<&str> = text.lines().collect();
        let band_row = lines
            .iter()
            .position(|line| line.starts_with("<BAND>"))
            .expect("band line")
            + 1;
        let damaged: String = lines
            .iter()
            .enumerate()
            .map(|(index, line)| {
                if index == band_row {
                    line.split('\t').take(18).collect::<Vec<_>>().join("\t")
                } else {
                    (*line).to_owned()
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        lines.clear();
        assert!(matches!(parse_clf_text(&damaged), Err(ClfError::Parse(_))));
    }

    #[test]
    fn write_artifact_emits_text_and_manifest() {
        let points = grid_points(10.0);
        let result = synthetic_result(vec![250.0, 500.0, 1000.0], vec![1.0, 1.0, 1.0], &points);
        let dir = tempfile::tempdir().expect("tempdir");
        let paths = write_clf_artifact(
            dir.path(),
            "test-two-way",
            &result,
            &points,
            ORIGIN,
            &clf1_subset_options(),
        )
        .expect("write artifact");
        let text = fs::read_to_string(&paths.clf).expect("read clf");
        parse_clf_text(&text).expect("written CLF parses");
        let manifest: ClfArtifactManifest =
            serde_json::from_str(&fs::read_to_string(&paths.manifest).expect("read manifest"))
                .expect("manifest parses");
        assert_eq!(manifest.bands_hz, vec![250.0, 500.0, 1000.0]);
        assert_eq!(manifest.band_simulation_frequencies_hz.len(), 3);
        assert_eq!(manifest.clf_sha256.len(), 64);
        let digest = Sha256::digest(text.as_bytes());
        let expected: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(manifest.clf_sha256, expected);
    }
}
