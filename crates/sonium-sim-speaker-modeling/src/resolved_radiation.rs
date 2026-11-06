//! Outgoing radiation traces for the resolved speaker's physical/PML interface.
//!
//! This model-level postprocessor uses geometric edge normals and RMS
//! `exp(+i omega t)` phasors. The exterior representation with a normal pointing
//! from physical fluid into the PML is `p dG/dn - G dp/dn`, with
//! `G=exp(-ikr)/(4 pi r)`. It does not alter the assembled FEM system.

// Rust guideline compliant 2026-10-09

use crate::resolved_acoustics::{
    ACOUSTIC_PML, PHYSICAL_EXTERIOR, ResolvedAcousticModel, ResolvedAcousticSolution,
};
use num_complex::Complex64;
use sonium_fem::assembly::assemble_bilinear;
use sonium_fem::basis::PolynomialDegree;
use sonium_fem::mesh::Mesh;
use sonium_fem::physics::acoustics::pressure::resolved::AxisymmetricPmlHelmholtzForm;
use sonium_fem::spaces::H1Space;
use sonium_speaker_contract::studio_whole::RadiationDiagnostic;
use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

/// Invalid radiation geometry, fields, or receiver parameters.
#[derive(Debug, thiserror::Error)]
#[error("Invalid resolved radiation trace: {0}")]
pub struct RadiationTraceError(&'static str);

#[derive(Debug)]
struct Sample {
    radius: f64,
    axial: f64,
    normal: [f64; 2],
    pressure: Complex64,
    derivative: Complex64,
    area_weight: f64,
}

#[derive(Debug)]
struct WeakFlux {
    radius: f64,
    axial: f64,
    pressure: Complex64,
    reaction: Complex64,
}

/// Physical-side P1 Cauchy data on a closed axisymmetric radiation surface.
#[derive(Debug)]
pub struct ExteriorRadiationTrace {
    samples: Vec<Sample>,
    bounds_rzz: [f64; 3],
    boundary_nodes: Vec<usize>,
    weak_flux: Option<Vec<WeakFlux>>,
}

impl ExteriorRadiationTrace {
    /// Recover a radiation trace from conforming physical/PML triangular cells.
    ///
    /// Normals are perpendicular to the edge; the physical centroid determines
    /// only their sign. Centroid-to-centroid directions are not surface normals
    /// on skewed or differently sized triangles.
    ///
    /// # Errors
    /// Rejects mismatched/nonfinite fields, invalid triangles, nonmanifold or
    /// open interfaces, negative radii and an absent physical/PML interface.
    pub fn build(
        mesh: &Mesh,
        pressure: &[Complex64],
        physical_marker: i32,
        pml_marker: i32,
    ) -> Result<Self, RadiationTraceError> {
        if physical_marker == pml_marker
            || pressure.len() != mesh.nodes.len()
            || pressure
                .iter()
                .any(|p| !p.re.is_finite() || !p.im.is_finite())
            || mesh
                .nodes
                .iter()
                .any(|p| !p.x.is_finite() || !p.y.is_finite() || p.x < 0.)
        {
            return Err(RadiationTraceError("markers, coordinates or fields"));
        }
        let mut owners: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        for (index, element) in mesh.elements.iter().enumerate() {
            if element.marker != physical_marker && element.marker != pml_marker {
                continue;
            }
            let nodes = element.vertices();
            if nodes.len() != 3 || nodes.iter().any(|n| *n >= mesh.nodes.len()) {
                return Err(RadiationTraceError("expected valid triangular cells"));
            }
            for (a, b) in [
                (nodes[0], nodes[1]),
                (nodes[1], nodes[2]),
                (nodes[2], nodes[0]),
            ] {
                owners.entry((a.min(b), a.max(b))).or_default().push(index);
            }
        }
        let mut samples = Vec::new();
        let mut degrees: BTreeMap<usize, usize> = BTreeMap::new();
        let mut bounds_rzz = [0_f64, f64::INFINITY, f64::NEG_INFINITY];
        for ((a, b), elements) in owners {
            if elements.len() > 2 {
                return Err(RadiationTraceError("nonmanifold cell adjacency"));
            }
            if elements.len() != 2 {
                continue;
            }
            let physical = elements
                .iter()
                .find(|i| mesh.elements[**i].marker == physical_marker);
            if physical.is_none()
                || !elements
                    .iter()
                    .any(|i| mesh.elements[*i].marker == pml_marker)
            {
                continue;
            }
            let nodes =
                mesh.elements[*physical.ok_or(RadiationTraceError("physical owner"))?].vertices();
            let p = [
                &mesh.nodes[nodes[0]],
                &mesh.nodes[nodes[1]],
                &mesh.nodes[nodes[2]],
            ];
            let twice_area =
                (p[1].x - p[0].x) * (p[2].y - p[0].y) - (p[2].x - p[0].x) * (p[1].y - p[0].y);
            if !twice_area.is_finite() || twice_area == 0. {
                return Err(RadiationTraceError("degenerate physical cell"));
            }
            let gradients = [
                [
                    (p[1].y - p[2].y) / twice_area,
                    (p[2].x - p[1].x) / twice_area,
                ],
                [
                    (p[2].y - p[0].y) / twice_area,
                    (p[0].x - p[2].x) / twice_area,
                ],
                [
                    (p[0].y - p[1].y) / twice_area,
                    (p[1].x - p[0].x) / twice_area,
                ],
            ];
            let gradient = [
                (0..3)
                    .map(|i| pressure[nodes[i]] * gradients[i][0])
                    .sum::<Complex64>(),
                (0..3)
                    .map(|i| pressure[nodes[i]] * gradients[i][1])
                    .sum::<Complex64>(),
            ];
            let start = &mesh.nodes[a];
            let end = &mesh.nodes[b];
            let length = (end.x - start.x).hypot(end.y - start.y);
            if length == 0. || !length.is_finite() {
                return Err(RadiationTraceError("degenerate surface edge"));
            }
            let mut normal = [(end.y - start.y) / length, -(end.x - start.x) / length];
            let centroid = [
                (p[0].x + p[1].x + p[2].x) / 3.,
                (p[0].y + p[1].y + p[2].y) / 3.,
            ];
            let outward = [
                (start.x + end.x) / 2. - centroid[0],
                (start.y + end.y) / 2. - centroid[1],
            ];
            if normal[0] * outward[0] + normal[1] * outward[1] < 0. {
                normal = [-normal[0], -normal[1]];
            }
            for node in [a, b] {
                *degrees.entry(node).or_default() += 1;
                bounds_rzz[0] = bounds_rzz[0].max(mesh.nodes[node].x);
                bounds_rzz[1] = bounds_rzz[1].min(mesh.nodes[node].y);
                bounds_rzz[2] = bounds_rzz[2].max(mesh.nodes[node].y);
            }
            // Two-point Gauss is exact for the P1 pressure times linear radius.
            // Green-function factors add a separately convergence-tested error.
            for xi in [-1. / 3_f64.sqrt(), 1. / 3_f64.sqrt()] {
                let n = [(1. - xi) / 2., (1. + xi) / 2.];
                let radius = n[0] * start.x + n[1] * end.x;
                samples.push(Sample {
                    radius,
                    axial: n[0] * start.y + n[1] * end.y,
                    normal,
                    pressure: n[0] * pressure[a] + n[1] * pressure[b],
                    derivative: gradient[0] * normal[0] + gradient[1] * normal[1],
                    area_weight: TAU * radius * length / 2.,
                });
            }
        }
        if samples.is_empty()
            || degrees
                .iter()
                .any(|(node, degree)| *degree != 2 && !(mesh.nodes[*node].x == 0. && *degree == 1))
        {
            return Err(RadiationTraceError("absent or open radiation surface"));
        }
        Ok(Self {
            samples,
            bounds_rzz,
            boundary_nodes: degrees.into_keys().collect(),
            weak_flux: None,
        })
    }

    /// Recover boundary flux from the physical-domain Galerkin reaction.
    ///
    /// Reuses the native unstretched Helmholtz assembler on physical exterior
    /// cells. Interface rows of `(K-k^2 M)p` are the integrated normal derivative.
    /// This avoids differentiating a discontinuous P1 pressure field at a face.
    /// Its acoustic work is the discrete reaction work, while outgoing pressure
    /// remains an independent Green representation. No solution is altered.
    ///
    /// # Errors
    /// Rejects invalid geometry/fields as in `build`, invalid wavenumber, or
    /// nonfinite physical-domain reactions.
    pub fn build_variational(
        mesh: &Mesh,
        pressure: &[Complex64],
        wavenumber: f64,
        physical_marker: i32,
        pml_marker: i32,
    ) -> Result<Self, RadiationTraceError> {
        if !wavenumber.is_finite() || wavenumber <= 0. {
            return Err(RadiationTraceError("wavenumber"));
        }
        let mut trace = Self::build(mesh, pressure, physical_marker, pml_marker)?;
        let mut physical_domain = mesh.clone();
        physical_domain
            .elements
            .retain(|element| element.marker == physical_marker);
        physical_domain.boundaries.clear();
        let space = H1Space::new(PolynomialDegree::P1);
        let form = AxisymmetricPmlHelmholtzForm::new(Complex64::new(wavenumber, 0.), Vec::new());
        // Order four integrates the P1 axisymmetric mass (degree three) exactly.
        let action = assemble_bilinear(&form, &space, &space, &physical_domain, 4)
            .to_csr()
            .matvec(pressure);
        let mut flux = Vec::with_capacity(trace.boundary_nodes.len());
        for node in &trace.boundary_nodes {
            let reaction = action[*node];
            if !reaction.re.is_finite() || !reaction.im.is_finite() {
                return Err(RadiationTraceError("nonfinite physical reaction"));
            }
            flux.push(WeakFlux {
                radius: mesh.nodes[*node].x,
                axial: mesh.nodes[*node].y,
                pressure: pressure[*node],
                reaction,
            });
        }
        trace.weak_flux = Some(flux);
        Ok(trace)
    }

    /// Evaluate outgoing complex pressure outside the trace's bounding cylinder.
    ///
    /// # Errors
    /// Rejects nonpositive/nonfinite wavenumber, fewer than eight ring samples,
    /// nonfinite receivers, receivers inside the bounding cylinder, or overflow.
    pub fn pressure_at(
        &self,
        wavenumber: f64,
        observation: [f64; 3],
        azimuthal_samples: usize,
    ) -> Result<Complex64, RadiationTraceError> {
        if !wavenumber.is_finite()
            || wavenumber <= 0.
            || azimuthal_samples < 8
            || observation.iter().any(|v| !v.is_finite())
            || (observation[0].hypot(observation[1]) <= self.bounds_rzz[0]
                && observation[2] >= self.bounds_rzz[1]
                && observation[2] <= self.bounds_rzz[2])
        {
            return Err(RadiationTraceError(
                "wavenumber, quadrature or exterior receiver",
            ));
        }
        let mut result = Complex64::default();
        for sample in &self.samples {
            for index in 0..azimuthal_samples {
                let phi = TAU * (index as f64 + 0.5) / azimuthal_samples as f64;
                let (sin, cos) = phi.sin_cos();
                let delta = [
                    sample.radius * cos - observation[0],
                    sample.radius * sin - observation[1],
                    sample.axial - observation[2],
                ];
                let distance = delta[0].hypot(delta[1]).hypot(delta[2]);
                let normal_projection = (delta[0] * sample.normal[0] * cos
                    + delta[1] * sample.normal[0] * sin
                    + delta[2] * sample.normal[1])
                    / distance;
                let green =
                    Complex64::from_polar(1. / (4. * PI * distance), -wavenumber * distance);
                let derivative =
                    Complex64::new(-1. / distance, -wavenumber) * green * normal_projection;
                let normal_term = if self.weak_flux.is_some() {
                    Complex64::default()
                } else {
                    green * sample.derivative
                };
                result += (sample.pressure * derivative - normal_term) * sample.area_weight
                    / azimuthal_samples as f64;
            }
        }
        if let Some(flux) = &self.weak_flux {
            for node in flux {
                for index in 0..azimuthal_samples {
                    let phi = TAU * (index as f64 + 0.5) / azimuthal_samples as f64;
                    let (sin, cos) = phi.sin_cos();
                    let distance = (node.radius * cos - observation[0])
                        .hypot(node.radius * sin - observation[1])
                        .hypot(node.axial - observation[2]);
                    let green =
                        Complex64::from_polar(1. / (4. * PI * distance), -wavenumber * distance);
                    result -= green * node.reaction / azimuthal_samples as f64;
                }
            }
        }
        if !result.re.is_finite() || !result.im.is_finite() {
            return Err(RadiationTraceError("nonfinite outgoing pressure"));
        }
        Ok(result)
    }

    /// Integrate physical-side active RMS flux using the geometric normal.
    ///
    /// Direct traces integrate P1 gradients; variational traces use the native
    /// physical-domain reaction. Both require independent solution refinement.
    ///
    /// # Errors
    /// Rejects nonpositive/nonfinite angular frequency or density and overflow.
    pub fn normal_work_w(&self, omega: f64, density: f64) -> Result<f64, RadiationTraceError> {
        if !omega.is_finite() || omega <= 0. || !density.is_finite() || density <= 0. {
            return Err(RadiationTraceError("frequency or density"));
        }
        let work = if let Some(flux) = &self.weak_flux {
            flux.iter()
                .map(|node| {
                    (node.pressure * (Complex64::I * node.reaction / (omega * density)).conj()).re
                })
                .sum::<f64>()
        } else {
            self.samples
                .iter()
                .map(|sample| {
                    let velocity = Complex64::I * sample.derivative / (omega * density);
                    (sample.pressure * velocity.conj()).re * sample.area_weight
                })
                .sum::<f64>()
        };
        if !work.is_finite() {
            return Err(RadiationTraceError("nonfinite flux"));
        }
        Ok(work)
    }

    /// Integrate far-field RMS pressure power on an axisymmetric receiver sphere.
    ///
    /// Uses midpoint quadrature in cos(theta). The caller must verify far-field
    /// distance, angular/ring convergence and physical mesh convergence.
    ///
    /// # Errors
    /// Rejects invalid medium, radius, fewer than eight polar samples, and any
    /// invalid pressure evaluation. This is not a near-field intensity formula.
    pub fn far_field_sphere_power_w(
        &self,
        wavenumber: f64,
        density: f64,
        sound_speed: f64,
        radius: f64,
        polar_samples: usize,
        azimuthal_samples: usize,
    ) -> Result<f64, RadiationTraceError> {
        if !density.is_finite()
            || density <= 0.
            || !sound_speed.is_finite()
            || sound_speed <= 0.
            || !radius.is_finite()
            || radius <= 0.
            || polar_samples < 8
        {
            return Err(RadiationTraceError("medium, radius or polar quadrature"));
        }
        let mut sum = 0.;
        for index in 0..polar_samples {
            let mu = -1. + 2. * (index as f64 + 0.5) / polar_samples as f64;
            sum += self
                .pressure_at(
                    wavenumber,
                    [radius * (1. - mu * mu).sqrt(), 0., radius * mu],
                    azimuthal_samples,
                )?
                .norm_sqr();
        }
        let power =
            4. * PI * radius * radius * sum / polar_samples as f64 / (density * sound_speed);
        if !power.is_finite() {
            return Err(RadiationTraceError("nonfinite sphere power"));
        }
        Ok(power)
    }
}

/// Compare a resolved state's signed work with independent outgoing radiation.
///
/// Uses the same 32/64 polar and 48 azimuthal quadratures as the whole-speaker
/// report, at radius at least 10 m and kR at least 20. A passing comparison is
/// not a mesh-convergence or hardware certificate.
///
/// # Errors
/// Rejects invalid frequency, fields, geometry, medium or nonfinite diagnostics.
pub fn diagnose(
    model: &ResolvedAcousticModel,
    point: &ResolvedAcousticSolution,
) -> Result<RadiationDiagnostic, RadiationTraceError> {
    let k = TAU * point.frequency_hz / model.config.fluid.speed_of_sound;
    let trace = ExteriorRadiationTrace::build_variational(
        &model.mesh,
        &point.pressure_rms_pa,
        k,
        PHYSICAL_EXTERIOR,
        ACOUSTIC_PML,
    )?;
    let radius = 10_f64.max(20. / k);
    let power = |angles| {
        trace.far_field_sphere_power_w(
            k,
            model.config.fluid.density,
            model.config.fluid.speed_of_sound,
            radius,
            angles,
            48,
        )
    };
    RadiationDiagnostic::evaluate(
        radius,
        power(32)?,
        power(64)?,
        trace.normal_work_w(TAU * point.frequency_hz, model.config.fluid.density)?,
        [
            point.driver_input_power_w,
            point.port_thermal_loss_w,
            point.cavity_wall_loss_w,
            point.radiated_power_w,
        ],
    )
    .map_err(|_| RadiationTraceError("invalid outgoing diagnostic inputs"))
}
