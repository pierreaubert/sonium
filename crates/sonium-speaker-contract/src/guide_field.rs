//! Affine P1/P2 fluid velocity and complex intensity from retained RMS pressure.
//!
//! For homogeneous, stationary, inviscid fluid with exp(+i omega t), Euler's
//! equation gives v = i grad(p)/(rho omega). Complex intensity is p conj(v)
//! for RMS phasors, without a peak-amplitude half factor. Its real part is
//! cycle-mean energy transport; its imaginary part is reactive intensity.
//! Gradients are element-local and need not be continuous across FEM faces.

// Rust guideline compliant 2026-10-09

use crate::guide::{GuideMesh, GuideRun};
use serde::{Deserialize, Serialize};

/// One exact polynomial sample in original meridional SI coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuideFieldSample {
    pub element_index: usize,
    pub barycentric: [f64; 3],
    /// Radius and axial coordinate, in meters.
    pub position_rz_m: [f64; 2],
    /// Complex RMS pressure, [real, imaginary], in pascals.
    pub pressure_rms_pa: [f64; 2],
    /// Complex pressure gradient [radial, axial][real, imaginary], in Pa/m.
    pub pressure_gradient_pa_per_m: [[f64; 2]; 2],
    /// Complex particle velocity [radial, axial][real, imaginary], in m/s RMS.
    pub velocity_rms_m_per_s: [[f64; 2]; 2],
    /// Complex intensity [radial, axial][active, reactive], in W/m².
    pub complex_intensity_w_per_m2: [[f64; 2]; 2],
}

/// Complex gradient-recovered power across an internal axial cut, normal +z.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuideSectionFlux {
    pub axial_m: f64,
    /// [Active, reactive] watts, including the physical 2*pi*r surface measure.
    pub complex_positive_z_w: [f64; 2],
    pub intersected_elements: usize,
}

/// Validated borrowing evaluator; no mesh, pressure arrays or results are copied.
#[derive(Debug)]
pub struct GuideField<'a> {
    mesh: &'a GuideMesh,
    pressure: &'a [[f64; 2]],
    rho_omega: f64,
}

pub(crate) fn validate_mesh(mesh: &GuideMesh, degree: usize) -> Result<(), String> {
    let n = mesh.nodes.len();
    if !matches!(degree, 1 | 2)
        || !(3..=65536).contains(&n)
        || mesh.elements.is_empty()
        || mesh.elements.len() > 131072
        || mesh
            .nodes
            .iter()
            .any(|p| !p.x.is_finite() || !p.y.is_finite() || p.x < 0. || p.z != 0.)
    {
        return Err("Invalid affine guide field mesh or coordinates".into());
    }
    for e in &mesh.elements {
        if e.nodes.len() != if degree == 1 { 3 } else { 6 } || e.nodes.iter().any(|&i| i >= n) {
            return Err("Invalid guide pressure element connectivity".into());
        }
        let [a, b, c] = [
            &mesh.nodes[e.nodes[0]],
            &mesh.nodes[e.nodes[1]],
            &mesh.nodes[e.nodes[2]],
        ];
        let det = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        if !det.is_finite() || det <= 0. {
            return Err("Guide fluid triangles must have positive finite orientation".into());
        }
        if degree == 2 {
            for (mid, a, b) in [(3, 0, 1), (4, 1, 2), (5, 2, 0)] {
                let (m, a, b) = (
                    &mesh.nodes[e.nodes[mid]],
                    &mesh.nodes[e.nodes[a]],
                    &mesh.nodes[e.nodes[b]],
                );
                if (m.x - (a.x + b.x) / 2.).hypot(m.y - (a.y + b.y) / 2.)
                    > 1e-12 * (a.x - b.x).hypot(a.y - b.y)
                {
                    return Err("Guide P2 pressure mesh must remain affine".into());
                }
            }
        }
    }
    Ok(())
}

impl<'a> GuideField<'a> {
    /// Locates a strictly interior physical point without choosing a face trace.
    ///
    /// Returns `None` outside the mesh or within 64 machine epsilons in
    /// barycentric coordinates of an element face. Internal faces are excluded
    /// because pressure gradients need not agree on their two sides.
    ///
    /// # Errors
    /// Rejects nonfinite coordinates and overlapping element interiors.
    pub fn locate_strict(
        &self,
        position_rz_m: [f64; 2],
    ) -> Result<Option<(usize, [f64; 3])>, String> {
        let [r, z] = position_rz_m;
        if !r.is_finite() || !z.is_finite() {
            return Err("Guide probe coordinates must be finite".into());
        }
        let mut found = None;
        let mut on_face = false;
        let tolerance = 64. * f64::EPSILON;
        for (index, e) in self.mesh.elements.iter().enumerate() {
            let [a, b, c] = [
                &self.mesh.nodes[e.nodes[0]],
                &self.mesh.nodes[e.nodes[1]],
                &self.mesh.nodes[e.nodes[2]],
            ];
            if r < a.x.min(b.x).min(c.x)
                || r > a.x.max(b.x).max(c.x)
                || z < a.y.min(b.y).min(c.y)
                || z > a.y.max(b.y).max(c.y)
            {
                continue;
            }
            let det = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
            let xi = ((r - a.x) * (c.y - a.y) - (z - a.y) * (c.x - a.x)) / det;
            let eta = ((z - a.y) * (b.x - a.x) - (r - a.x) * (b.y - a.y)) / det;
            let bary = [1. - xi - eta, xi, eta];
            if bary.iter().all(|&v| v >= -tolerance && v <= 1. + tolerance) {
                if bary.iter().any(|&v| v <= tolerance) {
                    on_face = true;
                } else if found.replace((index, bary)).is_some() {
                    return Err("Guide probe lies in overlapping fluid elements".into());
                }
            }
        }
        Ok(if on_face { None } else { found })
    }

    /// Integrates internal axial power from the original element pressure polynomials.
    ///
    /// Three Gauss points exactly integrate the P2 quartic pressure/velocity/radius
    /// product along each cut segment. This recovered gradient flux is not the
    /// solver's weak boundary work or independently solved aperture P0 work.
    ///
    /// # Errors
    /// Rejects exterior/empty cuts, cuts coincident with mesh vertex planes,
    /// invalid samples and nonfinite integrals. Choose a strictly interior cut
    /// away from vertex planes to avoid ambiguous one-sided gradient traces.
    pub fn axial_power(&self, axial_m: f64) -> Result<GuideSectionFlux, String> {
        if !axial_m.is_finite() || self.mesh.nodes.iter().any(|p| p.y == axial_m) {
            return Err("Choose an internal axial cut away from mesh vertex planes".into());
        }
        let mut power = [0.; 2];
        let mut intersected_elements = 0;
        let abscissa = (3_f64 / 5.).sqrt();
        for (element, e) in self.mesh.elements.iter().enumerate() {
            let t = [
                &self.mesh.nodes[e.nodes[0]],
                &self.mesh.nodes[e.nodes[1]],
                &self.mesh.nodes[e.nodes[2]],
            ];
            let mut intersections = Vec::with_capacity(2);
            for (a, b) in [(0, 1), (1, 2), (2, 0)] {
                let (a, b) = (t[a], t[b]);
                if a.y.min(b.y) < axial_m && axial_m < a.y.max(b.y) {
                    intersections.push(a.x + (axial_m - a.y) * (b.x - a.x) / (b.y - a.y));
                }
            }
            if intersections.len() != 2 {
                continue;
            }
            intersected_elements += 1;
            let lo = intersections[0].min(intersections[1]);
            let hi = intersections[0].max(intersections[1]);
            let det = (t[1].x - t[0].x) * (t[2].y - t[0].y) - (t[2].x - t[0].x) * (t[1].y - t[0].y);
            for (q, w) in [(-abscissa, 5. / 9.), (0., 8. / 9.), (abscissa, 5. / 9.)] {
                let radius = (lo + hi) / 2. + (hi - lo) * q / 2.;
                let xi = ((radius - t[0].x) * (t[2].y - t[0].y)
                    - (axial_m - t[0].y) * (t[2].x - t[0].x))
                    / det;
                let eta = ((axial_m - t[0].y) * (t[1].x - t[0].x)
                    - (radius - t[0].x) * (t[1].y - t[0].y))
                    / det;
                let sample = self.sample(element, [1. - xi - eta, xi, eta])?;
                for (component, total) in power.iter_mut().enumerate() {
                    *total += std::f64::consts::TAU
                        * radius
                        * sample.complex_intensity_w_per_m2[1][component]
                        * w
                        * (hi - lo)
                        / 2.;
                }
            }
        }
        if intersected_elements == 0 || power.iter().any(|v| !v.is_finite()) {
            return Err("Internal axial cut is empty or its power is not representable".into());
        }
        Ok(GuideSectionFlux {
            axial_m,
            complex_positive_z_w: power,
            intersected_elements,
        })
    }

    /// Validates raw pressure on one original affine fluid mesh.
    ///
    /// This constructor also supports analytical/manufactured field verification;
    /// it does not establish that the supplied pressure solves Helmholtz's equation.
    ///
    /// # Errors
    /// Rejects malformed geometry/connectivity, nonfinite pressure or invalid medium/frequency.
    pub fn new(
        mesh: &'a GuideMesh,
        pressure: &'a [[f64; 2]],
        degree: usize,
        frequency_hz: f64,
        density_kg_per_m3: f64,
    ) -> Result<Self, String> {
        validate_mesh(mesh, degree)?;
        let rho_omega = density_kg_per_m3 * std::f64::consts::TAU * frequency_hz;
        if pressure.len() != mesh.nodes.len()
            || pressure.iter().flatten().any(|p| !p.is_finite())
            || !frequency_hz.is_finite()
            || frequency_hz <= 0.
            || !density_kg_per_m3.is_finite()
            || density_kg_per_m3 <= 0.
            || !rho_omega.is_finite()
            || rho_omega <= 0.
        {
            return Err("Invalid guide field pressure, frequency or density".into());
        }
        Ok(Self {
            mesh,
            pressure,
            rho_omega,
        })
    }

    /// Binds one saved frequency after validating the complete original guide result.
    ///
    /// # Errors
    /// Rejects invalid original artifacts or an unavailable frequency index.
    pub fn from_run(run: &'a GuideRun, index: usize) -> Result<Self, String> {
        run.validate()?;
        let r = &run.result;
        let point = r
            .points
            .get(index)
            .ok_or("Guide field frequency index out of bounds")?;
        Self::new(
            &r.mesh,
            &point.pressure_rms_pa,
            r.study.pressure_degree,
            point.frequency_hz,
            r.study.air_density_kg_per_m3,
        )
    }

    /// Evaluates pressure, gradient, velocity and intensity at an element-local point.
    ///
    /// P2 midpoint order is edges 01, 12, 20. No nodal averaging, smoothing,
    /// plane-wave impedance approximation or interpolation across solids is used.
    ///
    /// # Errors
    /// Rejects unavailable elements, exterior barycentric points and nonfinite derived values.
    pub fn sample(
        &self,
        element_index: usize,
        barycentric: [f64; 3],
    ) -> Result<GuideFieldSample, String> {
        let e = self
            .mesh
            .elements
            .get(element_index)
            .ok_or("Guide field element index out of bounds")?;
        // Permit only floating-point summation roundoff at legitimate reference points.
        if barycentric
            .iter()
            .any(|v| !v.is_finite() || *v < 0. || *v > 1.)
            || (barycentric.iter().sum::<f64>() - 1.).abs() > 64. * f64::EPSILON
        {
            return Err(
                "Guide field barycentric coordinates must be inside the fluid triangle".into(),
            );
        }
        let [a, b, c] = [
            &self.mesh.nodes[e.nodes[0]],
            &self.mesh.nodes[e.nodes[1]],
            &self.mesh.nodes[e.nodes[2]],
        ];
        let det = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        let gradients = [
            [(b.y - c.y) / det, (c.x - b.x) / det],
            [(c.y - a.y) / det, (a.x - c.x) / det],
            [(a.y - b.y) / det, (b.x - a.x) / det],
        ];
        let mut shape = [0.; 6];
        let mut derivative = [[0.; 2]; 6];
        for i in 0..3 {
            if e.nodes.len() == 3 {
                shape[i] = barycentric[i];
                derivative[i] = gradients[i];
            } else {
                shape[i] = barycentric[i] * (2. * barycentric[i] - 1.);
                derivative[i] = gradients[i].map(|g| (4. * barycentric[i] - 1.) * g);
            }
        }
        if e.nodes.len() == 6 {
            for (i, a, b) in [(3, 0, 1), (4, 1, 2), (5, 2, 0)] {
                shape[i] = 4. * barycentric[a] * barycentric[b];
                for axis in 0..2 {
                    derivative[i][axis] = 4.
                        * (barycentric[a] * gradients[b][axis]
                            + barycentric[b] * gradients[a][axis]);
                }
            }
        }
        let mut pressure_rms_pa = [0.; 2];
        let mut pressure_gradient_pa_per_m = [[0.; 2]; 2];
        for (i, &node) in e.nodes.iter().enumerate() {
            for component in 0..2 {
                pressure_rms_pa[component] += shape[i] * self.pressure[node][component];
                for axis in 0..2 {
                    pressure_gradient_pa_per_m[axis][component] +=
                        derivative[i][axis] * self.pressure[node][component];
                }
            }
        }
        let velocity_rms_m_per_s =
            pressure_gradient_pa_per_m.map(|g| [-g[1] / self.rho_omega, g[0] / self.rho_omega]);
        let complex_intensity_w_per_m2 = velocity_rms_m_per_s.map(|v| {
            [
                pressure_rms_pa[0] * v[0] + pressure_rms_pa[1] * v[1],
                pressure_rms_pa[1] * v[0] - pressure_rms_pa[0] * v[1],
            ]
        });
        let position_rz_m = [
            barycentric[0] * a.x + barycentric[1] * b.x + barycentric[2] * c.x,
            barycentric[0] * a.y + barycentric[1] * b.y + barycentric[2] * c.y,
        ];
        if position_rz_m
            .iter()
            .chain(pressure_rms_pa.iter())
            .chain(pressure_gradient_pa_per_m.iter().flatten())
            .chain(velocity_rms_m_per_s.iter().flatten())
            .chain(complex_intensity_w_per_m2.iter().flatten())
            .any(|v| !v.is_finite())
        {
            return Err("Nonfinite derived guide field".into());
        }
        Ok(GuideFieldSample {
            element_index,
            barycentric,
            position_rz_m,
            pressure_rms_pa,
            pressure_gradient_pa_per_m,
            velocity_rms_m_per_s,
            complex_intensity_w_per_m2,
        })
    }
}
