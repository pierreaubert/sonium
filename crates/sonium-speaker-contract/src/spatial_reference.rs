//! Typed observations from an explicit whole-speaker spatial reference companion.

// Rust guideline compliant 2026-10-09

use crate::studio_whole::{File, RadiationDiagnostic};
use serde::{Deserialize, Serialize};

/// Two reciprocal coupling models using the same solid and resolved fluid blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Motion {
    DistributedP1,
    DistributedP2,
    FaceAverage,
}
impl Motion {
    /// Stable artifact stem; neither model denotes a convergence certificate.
    pub fn stem(self) -> &'static str {
        match self {
            Self::DistributedP1 => "spatial-p1",
            Self::DistributedP2 => "spatial-p2",
            Self::FaceAverage => "spatial-face-mean",
        }
    }
}

/// Actual solved reference observables; complex work is [real, imaginary] RMS watts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Point {
    /// Certified bounds on the retained interpolant; not a PDE-error certificate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuous_peak: Option<crate::field_peak::Bounds>,
    pub frequency_hz: f64,
    pub motion: Motion,
    pub fluid_dofs: usize,
    pub solid_dofs: usize,
    pub current_rms_a: [f64; 2],
    pub original_block_residuals: [f64; 3],
    pub structural_work_w: [f64; 2],
    pub acoustic_work_w: [f64; 2],
    pub electrical_input_w: f64,
    pub electrical_loss_w: f64,
    pub solid_loss_w: f64,
    pub acoustic_input_w: f64,
    pub weak_input_w: f64,
    pub port_loss_w: f64,
    pub cavity_loss_w: f64,
    pub far_field_pressure_rms_pa: [f64; 2],
    pub radiation: RadiationDiagnostic,
    pub equations_file: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operating: Option<crate::spatial_operating::Operating>,
}
impl Point {
    /// Difference between the two original complex interface-work reductions.
    pub fn interface_difference_w(&self) -> f64 {
        (self.structural_work_w[0] - self.acoustic_work_w[0])
            .hypot(self.structural_work_w[1] - self.acoustic_work_w[1])
    }
    /// Original electrical input minus copper, solid and acoustic active work.
    pub fn electrical_residual_w(&self) -> f64 {
        self.electrical_input_w - self.electrical_loss_w - self.solid_loss_w - self.acoustic_input_w
    }
    /// Original acoustic active work minus port, wall and radiation reaction work.
    pub fn acoustic_residual_w(&self) -> f64 {
        self.acoustic_input_w
            - self.port_loss_w
            - self.cavity_loss_w
            - self.radiation.reaction_power_w
    }
}

/// Unqualified companion observations; physical validation is never inferred from closure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Report {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<crate::spatial_source::Source>,
    pub schema_version: u32,
    pub voltage_rms_v: f64,
    pub qualification: String,
    pub acoustic_mesh_sha256: String,
    pub source_config: String,
    pub acoustic_config: String,
    pub points: Vec<Point>,
}
impl Report {
    /// Validate original ordering, finite data, ledgers and complete reference artifacts.
    ///
    /// # Errors
    /// Rejects model substitution, promoted qualification, changed derived radiation
    /// flags, failed algebraic/work checks and missing original equation/field files.
    /// Radiation criterion failures remain valid observations and stay visible.
    pub fn validate(
        &self,
        frequencies: &[f64],
        voltage: f64,
        files: &[File],
    ) -> Result<(), String> {
        if frequencies.is_empty()
            || !voltage.is_finite()
            || voltage <= 0.
            || !matches!(self.schema_version, 1..=4)
            || self.voltage_rms_v != voltage
            || self.qualification != "unqualified"
            || self.acoustic_mesh_sha256.len() != 64
            || !self
                .acoustic_mesh_sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            || self.source_config.is_empty()
            || self.acoustic_config.is_empty()
            || self.points.len() != 2 * frequencies.len()
        {
            return Err("Invalid spatial reference identity".into());
        }
        let present = |name: &str| files.iter().any(|f| f.name == name);
        match (&self.source, self.schema_version) {
            (Some(source), 4) => source.validate(files)?,
            (None, 1..=3) => {}
            _ => return Err("Consistent source ownership requires spatial schema four".into()),
        }
        for (index, point) in self.points.iter().enumerate() {
            let motion = if index % 2 == 0 {
                if self.source.as_ref().is_some_and(|s| s.degree == 2) {
                    Motion::DistributedP2
                } else {
                    Motion::DistributedP1
                }
            } else {
                Motion::FaceAverage
            };
            if point.frequency_hz != frequencies[index / 2]
                || point.motion != motion
                || point.fluid_dofs == 0
                || point.solid_dofs == 0
                || point.solid_dofs % 2 != 0
                || point
                    .fluid_dofs
                    .checked_add(point.solid_dofs)
                    .and_then(|v| v.checked_add(1))
                    .is_none_or(|v| v > 50_000)
                || point.equations_file
                    != format!("{}-equations-{:04}.json", motion.stem(), index / 2)
                || !present(&point.equations_file)
            {
                return Err("Spatial reference case or equation artifact differs".into());
            }
            match (&point.operating, self.schema_version) {
                (Some(operating), 3 | 4) => {
                    operating.validate(voltage, point.current_rms_a, point.solid_dofs / 2)?
                }
                (None, 1 | 2) => {}
                _ => {
                    return Err(
                        "Spatial operating fields require schema 3; rerun old references".into(),
                    );
                }
            }
            match (&point.continuous_peak, &self.source) {
                (Some(bounds), Some(source))
                    if bounds.degree == source.degree
                        && bounds.original_cells == source.cells
                        && bounds.policy == crate::field_peak::Policy::default()
                        && point.solid_dofs == 2 * source.interpolation_nodes =>
                {
                    bounds.assess_limit(f64::MAX).map_err(|e| e.to_string())?;
                }
                (None, None) => {}
                _ => {
                    return Err(
                        "Continuous peak metadata differs from original source ownership".into(),
                    );
                }
            }
            let scalars = [
                point.electrical_input_w,
                point.electrical_loss_w,
                point.solid_loss_w,
                point.acoustic_input_w,
                point.weak_input_w,
                point.port_loss_w,
                point.cavity_loss_w,
            ];
            if scalars
                .iter()
                .chain(&point.current_rms_a)
                .chain(&point.original_block_residuals)
                .chain(&point.structural_work_w)
                .chain(&point.acoustic_work_w)
                .chain(&point.far_field_pressure_rms_pa)
                .any(|v| !v.is_finite())
                || point
                    .original_block_residuals
                    .iter()
                    .any(|v| *v < 0. || *v > 1e-10)
                || point.interface_difference_w()
                    > 1e-13 + 1e-10 * point.structural_work_w[0].hypot(point.structural_work_w[1])
                || (point.acoustic_input_w - point.structural_work_w[0]).abs() > 1e-13
                || (point.weak_input_w - point.acoustic_input_w).abs()
                    > 1e-13 + 1e-9 * point.acoustic_input_w.abs()
                || point.electrical_residual_w().abs()
                    > 1e-13 + 1e-10 * point.electrical_input_w.abs()
                || point.acoustic_residual_w().abs() > 1e-13 + 1e-9 * point.acoustic_input_w.abs()
            {
                return Err("Invalid spatial original-equation/work/power diagnostics".into());
            }
            point.radiation.validate([
                point.acoustic_input_w,
                point.port_loss_w,
                point.cavity_loss_w,
                point.radiation.reaction_power_w,
            ])?;
            for domain in ["solid", "acoustic"] {
                let stem = format!("{}-{domain}", motion.stem());
                for name in [
                    format!("{stem}.pvd"),
                    format!("{stem}_{:04}.vtu", index / 2),
                    format!("{stem}_{:04}.vtu.json", index / 2),
                ] {
                    if !present(&name) {
                        return Err(format!("Missing spatial original field: {name}"));
                    }
                }
            }
        }
        Ok(())
    }
}
