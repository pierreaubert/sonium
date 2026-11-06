//! Coupled axisymmetric Rayleigh aperture in an infinite rigid planar baffle.
//!
//! The unknown normal velocity is constant on each annular mouth segment.
//! Pressure continuity is tested against the same annuli, with full P1/P2
//! pressure traces. Static elliptic kernels use Duffy maps and analytic
//! subtraction of their first two logarithmic terms; no singularity is softened.

// Rust guideline compliant 2026-10-09

use super::MOUTH;
use crate::simulation::SimulationControl;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use sonium_fem::{mesh::Mesh, quadrature::gauss_legendre_1d};
use sonium_sim_speaker_modeling::{AcousticMedium, baffled_piston_directivity};
use sonium_solvers::{
    dense::DenseMatrix,
    direct::{LuFactorization, lu_factorize},
    eigen::symmetric_eigen,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    f64::consts::{PI, TAU},
};

// Independent bounds on the dense aperture operator and per-frequency cubature.
const MAX_PANELS: usize = 128;
const MAX_KERNEL_EVALUATIONS: usize = 256_000_000;
const MAX_INVERSE_CONDITION: f64 = 1e10;
const ALGEBRAIC_TOLERANCE: f64 = 1e-9;
const RADIATION_POWER_TOLERANCE: f64 = 1e-6;

/// Explicit cubature and capacity for the infinite-baffle aperture operator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BaffledRadiationPolicy {
    /// Annular P0 normal-velocity capacity, between one and 128.
    pub max_annular_panels: usize,
    /// P0 velocity panels per existing mouth edge, one to four; not cubature order.
    ///
    /// One preserves the original trace partition and serialized study identity.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub velocity_subdivisions: usize,
    /// Radial Gauss order, between four and 64, including singular Duffy rules.
    pub radial_order: usize,
    /// Midpoint samples over the symmetric azimuthal half-circle, between 32 and 1024.
    pub azimuth_order: usize,
    /// Gauss order in cos(theta), between 16 and 128; a doubled rule checks power.
    pub hemisphere_order: usize,
    /// Equal intervals over 0..90 degrees for saved far-field coefficients, one to 720.
    pub far_field_angle_intervals: usize,
}
fn one() -> usize {
    1
}
fn is_one(value: &usize) -> bool {
    *value == 1
}

impl BaffledRadiationPolicy {
    pub(super) fn validate(&self) -> Result<(), String> {
        if !(1..=MAX_PANELS).contains(&self.max_annular_panels)
            || !(1..=4).contains(&self.velocity_subdivisions)
            || !(4..=64).contains(&self.radial_order)
            || !(32..=1024).contains(&self.azimuth_order)
            || !(16..=128).contains(&self.hemisphere_order)
            || !(1..=720).contains(&self.far_field_angle_intervals)
        {
            return Err("Invalid infinite-baffle aperture policy: <=128 annuli, velocity subdivisions 1..4, radial 4..64, azimuth 32..1024, hemisphere 16..128, angles 1..720".into());
        }
        Ok(())
    }
}

/// Retained aperture load, velocity, constitutive checks and half-space far field.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BaffledRadiationPoint {
    /// Exact radial velocity-panel boundaries, in meters.
    pub annuli_m: Vec<[f64; 2]>,
    /// Integral r dr per panel; physical area is 2*pi times this value.
    pub panel_weights_m2: Vec<f64>,
    /// Solved constant normal velocity per annulus, complex m/s RMS.
    pub velocity_rms_m_per_s: Vec<[f64; 2]>,
    /// FEM trace-average pressure per annulus, complex pascals RMS.
    pub average_pressure_rms_pa: Vec<[f64; 2]>,
    /// Reciprocal load E for a=sqrt(weight)*velocity, in Pa s/m.
    pub normalized_impedance_pa_s_per_m: Vec<Vec<[f64; 2]>>,
    /// Norm-infinity product ||E||*||E^-1||, not a singular-value condition number.
    pub inverse_condition_estimate: f64,
    /// Independently recomputed inverse identity defect.
    pub inverse_relative_residual: f64,
    /// Relative defect in E*a=H^T*p using the original aperture matrix.
    pub pressure_velocity_relative_residual: f64,
    /// Least eigenvalue of the real symmetric radiation resistance, in Pa s/m.
    pub minimum_resistance_eigenvalue: f64,
    /// Largest absolute resistance eigenvalue, used to scale passivity roundoff.
    pub resistance_spectral_scale: f64,
    /// RMS power from the aperture load, in watts, with no peak-amplitude half factor.
    pub radiation_power_w: f64,
    /// Independently integrated asymptotic hemispherical acoustic power, in watts.
    pub far_field_power_w: f64,
    /// Relative aperture/far-field power disagreement.
    pub relative_radiation_power_difference: f64,
    /// Relative change between base and doubled hemisphere integration orders.
    pub hemisphere_refinement_relative_change: f64,
    /// Saved polar angles from the mouth normal, in degrees, over the radiating hemisphere.
    pub far_field_angles_degrees: Vec<f64>,
    /// Range-factored outgoing coefficient lim R*p(R,theta)*exp(+ikR), complex Pa m RMS.
    pub far_field_pressure_radius_product_pa_m: Vec<[f64; 2]>,
    /// Actual dynamic kernel samples evaluated for this frequency.
    pub kernel_evaluations: usize,
    /// Actual dense aperture matrix numeric payload, excluding workspaces and process RSS.
    pub aperture_matrix_payload_bytes: usize,
}

pub(super) struct Aperture {
    policy: BaffledRadiationPolicy,
    intervals: Vec<[f64; 2]>,
    weights: Vec<f64>,
    coupling: DenseMatrix<f64>,
    node_ids: Vec<usize>,
    quadrature: Vec<(f64, f64)>,
    azimuth_sine_squared: Vec<f64>,
    static_kernel: DenseMatrix<f64>,
    distance_kernel: DenseMatrix<f64>,
    kernel_evaluations: usize,
}

pub(super) struct Frequency<'a> {
    aperture: &'a Aperture,
    omega_rho: f64,
    wave: f64,
    medium: AcousticMedium,
    matrix: DenseMatrix<Complex64>,
    factor: LuFactorization<Complex64>,
    entries: Vec<(usize, usize, Complex64)>,
    condition: f64,
    inverse_residual: f64,
    minimum_resistance: f64,
    resistance_scale: f64,
}

fn check(control: Option<&SimulationControl>) -> Result<(), String> {
    control.map_or(Ok(()), |c| c.check().map_err(|e| e.to_string()))
}
fn gauss(order: usize) -> Vec<(f64, f64)> {
    gauss_legendre_1d(order)
        .iter()
        .map(|p| ((p.xi() + 1.) / 2., p.weight / 2.))
        .collect()
}

// K(k)=pi/(2 AGM(1,k')); k'=|r-s|/(r+s) avoids 1-k^2 cancellation.
fn static_ring_integrals(r: f64, s: f64) -> (f64, f64) {
    let modulus_squared = 4. * r * s / (r + s).powi(2);
    let mut a = 1.;
    let mut b = (r - s).abs() / (r + s);
    let mut sum = 0.5 * modulus_squared;
    let mut power = 1.;
    for _ in 0..32 {
        let difference = (a - b) / 2.;
        sum += power * difference * difference;
        power *= 2.;
        let next = (a + b) / 2.;
        b = (a * b).sqrt();
        a = next;
        if (a - b).abs() < 4. * f64::EPSILON * a {
            break;
        }
    }
    let first = PI / (2. * a);
    let second = first * (1. - sum);
    // Complete elliptic integrals give both angular integrals exactly:
    // integral 1/D=4*K/(r+s), integral D=4*(r+s)*E.
    (4. * first / (r + s), 4. * (r + s) * second)
}

// Returns radial samples with r*r' and the radial Jacobian already included.
// Static logarithmic subtraction is separate from the nonsingular dynamic remainder.
fn samples(
    a: [f64; 2],
    b: [f64; 2],
    quad: &[(f64, f64)],
    same: bool,
) -> (Vec<(f64, f64, f64)>, f64) {
    let l = a[1] - a[0];
    let m = b[1] - b[0];
    let adjacent = !same && a[1] == b[0];
    let mut result = Vec::with_capacity(quad.len() * quad.len() * if adjacent { 2 } else { 1 });
    let mut subtraction = 0.;
    for &(u, wu) in quad {
        for &(v, wv) in quad {
            let w = wu * wv;
            if same {
                let r = a[0] + l * u;
                let s = a[0] + l * u * v;
                result.push((r, s, 2. * l * l * u * r * s * w));
                subtraction +=
                    w * (4. * l * l * u * r - 2. * l.powi(3) * u * u * (1. - v)) * (-(-v).ln_1p());
            } else if adjacent {
                for (r, s) in [
                    (a[1] - l * u, b[0] + m * u * v),
                    (a[1] - l * u * v, b[0] + m * u),
                ] {
                    result.push((r, s, l * m * u * r * s * w));
                }
                subtraction +=
                    w * (4. * a[1] * l * m * u + l * m * (m - l) * (1. + v) * u * u) * (-u.ln());
            } else {
                let r = a[0] + l * u;
                let s = b[0] + m * v;
                result.push((r, s, l * m * r * s * w));
            }
        }
    }
    let analytic = if same {
        2. * a[0] * l * l + 7. * l.powi(3) / 6.
    } else if adjacent {
        a[1] * l * m + l * m * (m - l) / 6.
    } else {
        0.
    };
    (result, analytic - subtraction)
}

pub(super) fn prepare(
    mesh: &Mesh,
    degree: usize,
    policy: &BaffledRadiationPolicy,
    control: Option<&SimulationControl>,
) -> Result<Aperture, String> {
    policy.validate()?;
    check(control)?;
    let mut edges: Vec<_> = mesh
        .boundaries
        .iter()
        .filter(|e| e.marker == MOUTH)
        .collect();
    let m = edges
        .len()
        .checked_mul(policy.velocity_subdivisions)
        .ok_or("Aperture panel count overflow")?;
    if m == 0 || m > policy.max_annular_panels {
        return Err(format!(
            "Infinite-baffle mouth has {m} annuli; declared limit {}, rejected before dense aperture allocation",
            policy.max_annular_panels
        ));
    }
    let radial_samples = (m * (m + 1) / 2 + m.saturating_sub(1))
        .checked_mul(policy.radial_order.pow(2))
        .and_then(|v| v.checked_mul(policy.azimuth_order))
        .ok_or("Aperture cubature work overflow")?;
    if radial_samples > MAX_KERNEL_EVALUATIONS {
        return Err("Infinite-baffle cubature exceeds the 256-million kernel samples per frequency admission bound".into());
    }
    edges.sort_by(|a, b| {
        mesh.nodes[a.nodes[0]]
            .x
            .min(mesh.nodes[a.nodes[1]].x)
            .total_cmp(&mesh.nodes[b.nodes[0]].x.min(mesh.nodes[b.nodes[1]].x))
    });
    let node_ids: Vec<_> = edges
        .iter()
        .flat_map(|e| e.nodes.iter().copied())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let local: BTreeMap<_, _> = node_ids
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();
    let mut coupling = DenseMatrix::<f64>::zeros(node_ids.len(), m);
    let mut intervals = Vec::new();
    let mut weights = Vec::new();
    let z = mesh.nodes[node_ids[0]].y;
    for e in &edges {
        if e.nodes.len() != degree + 1 {
            return Err("Infinite-baffle trace degree mismatch".into());
        }
        let a = mesh.nodes[e.nodes[0]].x;
        let b = mesh.nodes[e.nodes[1]].x;
        if a == b || a.min(b) < 0. || e.nodes.iter().any(|&i| (mesh.nodes[i].y - z).abs() > 1e-12) {
            return Err("Infinite-baffle aperture must be planar, radial and nondegenerate".into());
        }
        if degree == 2 && (mesh.nodes[e.nodes[2]].x - (a + b) / 2.).abs() > 1e-12 * (a - b).abs() {
            return Err("Infinite-baffle P2 trace must remain affine".into());
        }
        let count = policy.velocity_subdivisions;
        let lo = a.min(b);
        let hi = a.max(b);
        // Shared endpoints are formed once, including exact original edge nodes.
        let cuts: Vec<_> = (0..=count)
            .map(|i| {
                if i == 0 {
                    lo
                } else if i == count {
                    hi
                } else {
                    lo + (hi - lo) * i as f64 / count as f64
                }
            })
            .collect();
        for panel in cuts.windows(2) {
            let patch = intervals.len();
            let area = if count == 1 {
                (b * b - a * a).abs() / 2.
            } else {
                (panel[1] * panel[1] - panel[0] * panel[0]) / 2.
            };
            weights.push(area);
            intervals.push([panel[0], panel[1]]);
            let ta = (panel[0] - a) / (b - a);
            let tb = (panel[1] - a) / (b - a);
            for (u, w) in gauss(3) {
                // Preserve the original integration arithmetic/order at the default.
                let t = if count == 1 { u } else { ta + (tb - ta) * u };
                let length = if count == 1 {
                    (b - a).abs()
                } else {
                    panel[1] - panel[0]
                };
                let shape = if degree == 1 {
                    vec![1. - t, t]
                } else {
                    vec![
                        (1. - t) * (1. - 2. * t),
                        t * (2. * t - 1.),
                        4. * t * (1. - t),
                    ]
                };
                for (i, &id) in e.nodes.iter().enumerate() {
                    coupling[[local[&id], patch]] +=
                        length * w * (a * (1. - t) + b * t) * shape[i] / area.sqrt();
                }
            }
        }
    }

    if intervals.windows(2).any(|w| w[0][1] != w[1][0]) {
        return Err(
            "Infinite-baffle aperture must be one connected circular or annular opening".into(),
        );
    }
    let quadrature = gauss(policy.radial_order);
    let mut static_kernel = DenseMatrix::<f64>::zeros(m, m);
    let mut distance_kernel = DenseMatrix::<f64>::zeros(m, m);
    for i in 0..m {
        check(control)?;
        for j in i..m {
            let (sample, correction) = samples(intervals[i], intervals[j], &quadrature, i == j);
            let integrals: Vec<_> = sample
                .iter()
                .map(|&(r, s, w)| {
                    let (inverse, distance) = static_ring_integrals(r, s);
                    (w * inverse, w * distance)
                })
                .collect();
            let value = correction + integrals.iter().map(|x| x.0).sum::<f64>();
            let distance = integrals.iter().map(|x| x.1).sum::<f64>();
            distance_kernel[[i, j]] = distance;
            distance_kernel[[j, i]] = distance;
            static_kernel[[i, j]] = value;
            static_kernel[[j, i]] = value;
        }
    }
    let azimuth_sine_squared = (0..policy.azimuth_order)
        .map(|i| {
            ((i as f64 + 0.5) * PI / (2. * policy.azimuth_order as f64))
                .sin()
                .powi(2)
        })
        .collect();
    Ok(Aperture {
        policy: policy.clone(),
        intervals,
        weights,
        coupling,
        node_ids,
        quadrature,
        azimuth_sine_squared,
        static_kernel,
        distance_kernel,
        kernel_evaluations: radial_samples,
    })
}

impl Aperture {
    pub(super) fn factor(
        &self,
        frequency: f64,
        rho: f64,
        c: f64,
        control: Option<&SimulationControl>,
    ) -> Result<Frequency<'_>, String> {
        let wave = TAU * frequency / c;
        let omega_rho = TAU * frequency * rho;
        let m = self.intervals.len();
        let n = self.node_ids.len();
        let ka = wave * self.intervals[m - 1][1];
        let radial_phase = wave
            * self
                .intervals
                .iter()
                .map(|p| p[1] - p[0])
                .fold(0_f64, f64::max);
        // Explicit spectral admission prevents accepting a grossly aliased kernel or far-power integral.
        if (self.policy.azimuth_order as f64) < 4. * ka + 16.
            || (self.policy.hemisphere_order as f64) < 2. * ka + 8.
            || (self.policy.radial_order as f64) < 2. * radial_phase + 4.
        {
            return Err("Infinite-baffle frequency exceeds the declared azimuth, radial or hemisphere quadrature envelope".into());
        }
        let mut matrix = DenseMatrix::<Complex64>::zeros(m, m);
        for i in 0..m {
            check(control)?;
            for j in i..m {
                let (samples, _) = samples(
                    self.intervals[i],
                    self.intervals[j],
                    &self.quadrature,
                    i == j,
                );
                let mut dynamic = Complex64::new(0., 0.);
                for (r, s, w) in samples {
                    for &sin2 in &self.azimuth_sine_squared {
                        let distance = ((r - s).powi(2) + 4. * r * s * sin2).sqrt();
                        let x = wave * distance;
                        let (sin, cos) = x.sin_cos();
                        let real = if x.abs() < 1e-2 {
                            x.powi(4) / distance * (1. / 24. - x * x / 720. + x.powi(4) / 40320.)
                        } else {
                            (cos - 1. + 0.5 * x * x) / distance
                        };
                        dynamic += w * Complex64::new(real, -sin / distance);
                    }
                }
                dynamic *= TAU / self.policy.azimuth_order as f64;
                dynamic.re -= 0.5 * wave * wave * self.distance_kernel[[i, j]];
                let value = Complex64::new(0., omega_rho / TAU)
                    * (dynamic + self.static_kernel[[i, j]])
                    / (self.weights[i] * self.weights[j]).sqrt();
                if !value.re.is_finite() || !value.im.is_finite() {
                    return Err("Nonfinite infinite-baffle load".into());
                }
                matrix[[i, j]] = value;
                matrix[[j, i]] = value;
            }
        }
        let mut resistance = DenseMatrix::<f64>::zeros(m, m);
        for i in 0..m {
            for j in 0..m {
                resistance[[i, j]] = matrix[[i, j]].re;
            }
        }
        let (eigenvalues, _) = symmetric_eigen(&resistance, m).map_err(|e| e.to_string())?;
        let minimum_resistance = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
        let resistance_scale = eigenvalues.iter().map(|v| v.abs()).fold(0_f64, f64::max);
        if minimum_resistance < -1e-10 * resistance_scale || resistance_scale <= 0. {
            return Err("Infinite-baffle radiation resistance failed passivity gate".into());
        }
        let factor = lu_factorize(&matrix).map_err(|e| e.to_string())?;
        let mut inverse = DenseMatrix::<Complex64>::zeros(m, m);
        for j in 0..m {
            let mut unit = vec![Complex64::new(0., 0.); m];
            unit[j] = Complex64::new(1., 0.);
            let column = factor.solve(&unit).map_err(|e| e.to_string())?;
            for i in 0..m {
                inverse[[i, j]] = column[i];
            }
        }
        let norm = |a: &DenseMatrix<Complex64>| {
            (0..m)
                .map(|i| (0..m).map(|j| a[[i, j]].norm()).sum::<f64>())
                .fold(0_f64, f64::max)
        };
        let condition = norm(&matrix) * norm(&inverse);
        let mut defect = 0.;
        for i in 0..m {
            for j in 0..m {
                let actual = (0..m)
                    .map(|l| matrix[[i, l]] * inverse[[l, j]])
                    .sum::<Complex64>();
                defect += (actual - Complex64::new(if i == j { 1. } else { 0. }, 0.)).norm_sqr();
            }
        }
        let inverse_residual = (defect / m as f64).sqrt();
        if !condition.is_finite()
            || condition > MAX_INVERSE_CONDITION
            || !inverse_residual.is_finite()
            || inverse_residual > ALGEBRAIC_TOLERANCE
        {
            return Err("Infinite-baffle inverse condition or identity gate failed".into());
        }
        let mut flux_map = DenseMatrix::<Complex64>::zeros(m, n);
        for j in 0..n {
            let rhs: Vec<_> = (0..m)
                .map(|i| Complex64::new(self.coupling[[j, i]], 0.))
                .collect();
            let a = factor.solve(&rhs).map_err(|e| e.to_string())?;
            for i in 0..m {
                flux_map[[i, j]] = a[i];
            }
        }
        let mut entries = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                let value = Complex64::new(0., omega_rho)
                    * (0..m)
                        .map(|l| self.coupling[[i, l]] * flux_map[[l, j]])
                        .sum::<Complex64>();
                entries.push((self.node_ids[i], self.node_ids[j], value));
            }
        }
        let medium = AcousticMedium {
            density_kg_per_m3: rho,
            sound_speed_m_per_s: c,
            ..AcousticMedium::standard_air()
        };
        Ok(Frequency {
            aperture: self,
            omega_rho,
            wave,
            medium,
            matrix,
            factor,
            entries,
            condition,
            inverse_residual,
            minimum_resistance,
            resistance_scale,
        })
    }
}

impl Frequency<'_> {
    pub(super) fn entries(&self) -> &[(usize, usize, Complex64)] {
        &self.entries
    }
    fn coefficient(&self, velocities: &[Complex64], angle: f64) -> Result<Complex64, String> {
        let frequency = self.wave * self.medium.sound_speed_m_per_s / TAU;
        let mut value = Complex64::new(0., 0.);
        for (i, &[a, b]) in self.aperture.intervals.iter().enumerate() {
            let outer = b * b / 2.
                * baffled_piston_directivity(b, frequency, angle, self.medium)
                    .map_err(|e| e.to_string())?;
            let inner = if a == 0. {
                0.
            } else {
                a * a / 2.
                    * baffled_piston_directivity(a, frequency, angle, self.medium)
                        .map_err(|e| e.to_string())?
            };
            value += velocities[i] * (outer - inner);
        }
        Ok(Complex64::new(0., self.omega_rho) * value)
    }
    fn far_power(&self, velocities: &[Complex64], order: usize) -> Result<f64, String> {
        let mut power = 0.;
        for (cos_theta, weight) in gauss(order) {
            power += weight
                * self
                    .coefficient(velocities, cos_theta.acos().to_degrees())?
                    .norm_sqr();
        }
        Ok(TAU * power / (self.medium.density_kg_per_m3 * self.medium.sound_speed_m_per_s))
    }
    pub(super) fn evaluate(
        &self,
        p: &[Complex64],
    ) -> Result<(Vec<(usize, Complex64)>, BaffledRadiationPoint), String> {
        let aperture = self.aperture;
        let m = aperture.intervals.len();
        let n = aperture.node_ids.len();
        let projected: Vec<_> = (0..m)
            .map(|j| {
                (0..n)
                    .map(|i| aperture.coupling[[i, j]] * p[aperture.node_ids[i]])
                    .sum::<Complex64>()
            })
            .collect();
        let a = self.factor.solve(&projected).map_err(|e| e.to_string())?;
        let actual: Vec<_> = (0..m)
            .map(|i| {
                (0..m)
                    .map(|j| self.matrix[[i, j]] * a[j])
                    .sum::<Complex64>()
            })
            .collect();
        let numerator = actual
            .iter()
            .zip(&projected)
            .map(|(x, y)| (*x - *y).norm_sqr())
            .sum::<f64>()
            .sqrt();
        let denominator = actual.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt()
            + projected
                .iter()
                .map(Complex64::norm_sqr)
                .sum::<f64>()
                .sqrt();
        let pressure_velocity_relative_residual = numerator / denominator;
        let radiation_power = TAU
            * a.iter()
                .zip(&actual)
                .map(|(x, y)| (x.conj() * y).re)
                .sum::<f64>();
        let velocities: Vec<_> = a
            .iter()
            .zip(&aperture.weights)
            .map(|(v, w)| *v / w.sqrt())
            .collect();
        let base_power = self.far_power(&velocities, aperture.policy.hemisphere_order)?;
        let far_power = self.far_power(&velocities, 2 * aperture.policy.hemisphere_order)?;
        let relative_difference =
            (radiation_power - far_power).abs() / far_power.max(radiation_power.abs());
        let refinement = (far_power - base_power).abs() / far_power;
        if !pressure_velocity_relative_residual.is_finite()
            || pressure_velocity_relative_residual > ALGEBRAIC_TOLERANCE
            || radiation_power <= 0.
            || !relative_difference.is_finite()
            || relative_difference > RADIATION_POWER_TOLERANCE
            || !refinement.is_finite()
            || refinement > RADIATION_POWER_TOLERANCE
        {
            return Err("Infinite-baffle pressure/velocity, aperture/far-power or angular refinement gate failed".into());
        }
        let applied = (0..n)
            .map(|i| {
                (
                    aperture.node_ids[i],
                    Complex64::new(0., self.omega_rho)
                        * (0..m)
                            .map(|j| aperture.coupling[[i, j]] * a[j])
                            .sum::<Complex64>(),
                )
            })
            .collect();
        let angles: Vec<_> = (0..=aperture.policy.far_field_angle_intervals)
            .map(|i| 90. * i as f64 / aperture.policy.far_field_angle_intervals as f64)
            .collect();
        let far: Vec<_> = angles
            .iter()
            .map(|&theta| self.coefficient(&velocities, theta).map(|v| [v.re, v.im]))
            .collect::<Result<_, _>>()?;
        let point = BaffledRadiationPoint {
            annuli_m: aperture.intervals.clone(),
            panel_weights_m2: aperture.weights.clone(),
            velocity_rms_m_per_s: velocities.iter().map(|v| [v.re, v.im]).collect(),
            average_pressure_rms_pa: projected
                .iter()
                .zip(&aperture.weights)
                .map(|(v, w)| [v.re / w.sqrt(), v.im / w.sqrt()])
                .collect(),
            normalized_impedance_pa_s_per_m: (0..m)
                .map(|i| {
                    (0..m)
                        .map(|j| {
                            let v = self.matrix[[i, j]];
                            [v.re, v.im]
                        })
                        .collect()
                })
                .collect(),
            inverse_condition_estimate: self.condition,
            inverse_relative_residual: self.inverse_residual,
            pressure_velocity_relative_residual,
            minimum_resistance_eigenvalue: self.minimum_resistance,
            resistance_spectral_scale: self.resistance_scale,
            radiation_power_w: radiation_power,
            far_field_power_w: far_power,
            relative_radiation_power_difference: relative_difference,
            hemisphere_refinement_relative_change: refinement,
            far_field_angles_degrees: angles,
            far_field_pressure_radius_product_pa_m: far,
            kernel_evaluations: aperture.kernel_evaluations,
            aperture_matrix_payload_bytes: m * m * std::mem::size_of::<Complex64>(),
        };
        Ok((applied, point))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sonium_fem::mesh::{BoundaryType, Point};

    fn aperture(panels: usize, order: usize) -> Aperture {
        let mut mesh = Mesh::new(2);
        for i in 0..=panels {
            mesh.add_node(Point::new_2d(0.01 * i as f64 / panels as f64, 0.));
        }
        for i in 0..panels {
            mesh.add_boundary(vec![i, i + 1], BoundaryType::Neumann, MOUTH, 0, 0);
        }
        prepare(
            &mesh,
            1,
            &BaffledRadiationPolicy {
                max_annular_panels: 128,
                velocity_subdivisions: 1,
                radial_order: order,
                azimuth_order: 256,
                hemisphere_order: 64,
                far_field_angle_intervals: 90,
            },
            None,
        )
        .unwrap()
    }

    #[test]
    fn static_self_integral_uses_log_subtraction_and_converges_to_disk_limit() {
        let exact = 8. * 0.01_f64.powi(3) / 3.;
        let mut previous = f64::INFINITY;
        for order in [4, 8, 12, 24] {
            let a = aperture(1, order);
            let error = (a.static_kernel[[0, 0]] / exact - 1.).abs();
            assert!(error < previous);
            previous = error;
        }
        assert!(previous < 2e-10);
    }

    #[test]
    fn full_piston_impedance_matches_independent_bessel_struve_values_and_rms_far_power() {
        // Independent SciPy J1/H1 evaluation of R=1-J1(2ka)/ka, X=H1(2ka)/ka.
        let a = aperture(1, 64);
        for (ka, real, imag) in [
            (0.1, 0.004991673607639635, 0.0846565411445937),
            (1., 0.4232751922431266, 0.6467637282835622),
            (4., 0.9413409132865214, 0.12202901153035528),
            (12., 1.0128365054319268, 0.05756493136112128),
            (20., 0.9936980840981208, 0.031561170735588215),
        ] {
            let frequency = ka * 343. / (TAU * 0.01);
            let f = a.factor(frequency, 1.21, 343., None).unwrap();
            let normalized = f.matrix[[0, 0]] / (1.21 * 343.);
            assert!(
                (normalized - Complex64::new(real, imag)).norm() < 2e-5,
                "ka={ka}, {normalized}"
            );
            let p = vec![f.matrix[[0, 0]]; 2];
            let (_, point) = f.evaluate(&p).unwrap();
            assert!((point.velocity_rms_m_per_s[0][0] - 1.).abs() < 1e-12);
            assert!(point.velocity_rms_m_per_s[0][1].abs() < 1e-12);
            assert!(
                (point.radiation_power_w / (PI * 0.01_f64.powi(2) * 1.21 * 343. * real) - 1.).abs()
                    < 1e-9
            );
            assert!(point.relative_radiation_power_difference < 1e-8);
            let on_axis = Complex64::new(
                point.far_field_pressure_radius_product_pa_m[0][0],
                point.far_field_pressure_radius_product_pa_m[0][1],
            );
            assert!(
                (on_axis / Complex64::new(0., TAU * frequency * 1.21 * 0.01_f64.powi(2) / 2.)
                    - Complex64::new(1., 0.))
                .norm()
                    < 1e-12
            );
        }
    }

    #[test]
    fn annular_partition_keeps_reciprocity_constant_trace_and_uniform_piston_limit() {
        let a = aperture(8, 24);
        let single = aperture(1, 64);
        let frequency = 4. * 343. / (TAU * 0.01);
        let f = a.factor(frequency, 1.21, 343., None).unwrap();
        let reference = single.factor(frequency, 1.21, 343., None).unwrap();
        let mut impedance = Complex64::new(0., 0.);
        for i in 0..8 {
            let constant = (0..a.node_ids.len())
                .map(|j| a.coupling[[j, i]])
                .sum::<f64>();
            assert!((constant / a.weights[i].sqrt() - 1.).abs() < 1e-12);
            for j in 0..8 {
                assert_eq!(f.matrix[[i, j]], f.matrix[[j, i]]);
                impedance += (a.weights[i] * a.weights[j]).sqrt() * f.matrix[[i, j]];
            }
        }
        impedance /= a.weights.iter().sum::<f64>();
        assert!((impedance - reference.matrix[[0, 0]]).norm() / (1.21 * 343.) < 2e-5);
        assert!(f.minimum_resistance >= -1e-10 * f.resistance_scale);
        assert!(f.condition < 1e10 && f.inverse_residual < 1e-9);
    }

    #[test]
    fn aperture_rejects_capacity_and_underresolved_frequency_without_fallback() {
        let mut a = aperture(2, 8);
        a.policy.azimuth_order = 32;
        assert!(a.factor(22000., 1.21, 343., None).is_err());
        a.policy.azimuth_order = 256;
        a.policy.max_annular_panels = 0;
        assert!(a.policy.validate().is_err());
    }

    #[test]
    fn subdivided_p1_p2_moments_integrate_polynomials_with_either_edge_orientation() {
        for degree in [1, 2] {
            for reversed in [false, true] {
                let mut mesh = Mesh::new(2);
                for r in [0.003, 0.009, 0.006] {
                    mesh.add_node(Point::new_2d(r, 0.));
                }
                let mut ids = if reversed { vec![1, 0] } else { vec![0, 1] };
                if degree == 2 {
                    ids.push(2);
                }
                mesh.add_boundary(ids, BoundaryType::Neumann, MOUTH, 0, 0);
                for subdivisions in [1, 2, 4] {
                    let mut policy = aperture(1, 8).policy;
                    policy.velocity_subdivisions = subdivisions;
                    let a = prepare(&mesh, degree, &policy, None).unwrap();
                    assert_eq!(a.intervals.len(), subdivisions);
                    let primitive = |r: f64| {
                        r * r / 2.
                            + 2. * r.powi(3) / 3.
                            + if degree == 2 { 3. * r.powi(4) / 4. } else { 0. }
                    };
                    for (j, &[lo, hi]) in a.intervals.iter().enumerate() {
                        let integral: f64 = a
                            .node_ids
                            .iter()
                            .enumerate()
                            .map(|(i, &id)| {
                                let r = mesh.nodes[id].x;
                                let p = 1. + 2. * r + if degree == 2 { 3. * r * r } else { 0. };
                                a.coupling[[i, j]] * a.weights[j].sqrt() * p
                            })
                            .sum();
                        let exact = primitive(hi) - primitive(lo);
                        assert!(
                            (integral - exact).abs() < 1e-14 * exact.abs(),
                            "degree={degree}, reversed={reversed}, subdivisions={subdivisions}"
                        );
                    }
                }
                let mut policy = aperture(1, 8).policy;
                policy.max_annular_panels = 1;
                policy.velocity_subdivisions = 2;
                assert!(
                    prepare(&mesh, degree, &policy, None)
                        .err()
                        .unwrap()
                        .contains("before dense aperture allocation")
                );
            }
        }
    }
}
