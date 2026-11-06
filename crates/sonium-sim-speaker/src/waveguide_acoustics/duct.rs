//! Transverse FEM modes for a uniform rigid continuation of the guide mouth.

// Rust guideline compliant 2026-10-09

use super::{GuideDuctModes, MOUTH};
use num_complex::Complex64;
use sonium_fem::mesh::Mesh;
use sonium_solvers::{dense::DenseMatrix, eigen::symmetric_eigen};
use std::collections::{BTreeMap, BTreeSet};

// Keep all dense transverse operators bounded, independently of the volume mesh.
pub(super) const MAX_TRANSVERSE_DOFS: usize = 256;
// Normalized algebraic checks, independent of volume-solve acceptance.
const MODE_TOLERANCE: f64 = 1e-9;

pub(super) fn prepare(mesh: &Mesh, degree: usize, limit: usize) -> Result<GuideDuctModes, String> {
    if !(2..=MAX_TRANSVERSE_DOFS).contains(&limit) {
        return Err("Uniform duct continuation requires a transverse DOF budget in 2..256".into());
    }
    let edges: Vec<_> = mesh
        .boundaries
        .iter()
        .filter(|e| e.marker == MOUTH)
        .collect();
    let nodes: BTreeSet<_> = edges.iter().flat_map(|e| e.nodes.iter().copied()).collect();
    let n = nodes.len();
    if n < 2 || n > limit {
        return Err(format!(
            "Uniform duct continuation requires {n} transverse DOFs; declared limit {limit}, rejected before dense transverse allocation"
        ));
    }
    let node_indices: Vec<_> = nodes.into_iter().collect();
    let local: BTreeMap<_, _> = node_indices
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();
    let mut intervals = Vec::new();
    let z = mesh.nodes[node_indices[0]].y;
    for e in &edges {
        if e.nodes.len() != degree + 1 {
            return Err("Uniform duct mouth has incompatible trace degree".into());
        }
        let a = mesh.nodes[e.nodes[0]];
        let b = mesh.nodes[e.nodes[1]];
        if e.nodes
            .iter()
            .any(|&id| (mesh.nodes[id].y - z).abs() > 1e-12)
            || a.x == b.x
            || a.x.min(b.x) < 0.
            || (degree == 2
                && (mesh.nodes[e.nodes[2]].x - (a.x + b.x) / 2.).abs() > 1e-12 * (a.x - b.x).abs())
        {
            return Err("Uniform duct continuation requires an affine planar radial mouth".into());
        }
        intervals.push([a.x.min(b.x), a.x.max(b.x)]);
    }
    intervals.sort_by(|a, b| a[0].total_cmp(&b[0]));
    if intervals
        .windows(2)
        .any(|w| (w[0][1] - w[1][0]).abs() > 1e-12)
    {
        return Err("Uniform duct continuation requires one connected radial interval".into());
    }
    let mut mass = DenseMatrix::<f64>::zeros(n, n);
    let mut stiffness = DenseMatrix::<f64>::zeros(n, n);
    // Three-point Gauss is exact through degree five, including r*P2*P2.
    let offset = (3_f64 / 5.).sqrt();
    for edge in edges {
        let a = mesh.nodes[edge.nodes[0]].x;
        let b = mesh.nodes[edge.nodes[1]].x;
        for (t, w) in [
            ((1. - offset) / 2., 5. / 18.),
            (0.5, 4. / 9.),
            ((1. + offset) / 2., 5. / 18.),
        ] {
            let (shape, derivative) = if degree == 1 {
                (vec![1. - t, t], vec![-1., 1.])
            } else {
                (
                    vec![
                        (1. - t) * (1. - 2. * t),
                        t * (2. * t - 1.),
                        4. * t * (1. - t),
                    ],
                    vec![4. * t - 3., 4. * t - 1., 4. - 8. * t],
                )
            };
            let weighted_radius = (b - a).abs() * w * (a * (1. - t) + b * t);
            for (i, &gi) in edge.nodes.iter().enumerate() {
                for (j, &gj) in edge.nodes.iter().enumerate() {
                    mass[[local[&gi], local[&gj]]] += weighted_radius * shape[i] * shape[j];
                    stiffness[[local[&gi], local[&gj]]] +=
                        weighted_radius * derivative[i] * derivative[j] / (b - a).powi(2);
                }
            }
        }
    }
    // Symmetric whitening preserves the generalized self-adjoint problem K phi=lambda M phi.
    let (mu, q) = symmetric_eigen(&mass, n).map_err(|e| e.to_string())?;
    if mu.iter().any(|x| !x.is_finite() || *x <= 0.) {
        return Err("Uniform duct transverse mass is not positive definite".into());
    }
    let mut whitening = DenseMatrix::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            for l in 0..n {
                whitening[[i, j]] += q[[i, l]] * q[[j, l]] / mu[l].sqrt();
            }
        }
    }
    let multiply = |a: &DenseMatrix<f64>, b: &DenseMatrix<f64>| {
        let mut c = DenseMatrix::<f64>::zeros(n, n);
        for i in 0..n {
            for l in 0..n {
                for j in 0..n {
                    c[[i, j]] += a[[i, l]] * b[[l, j]];
                }
            }
        }
        c
    };
    let mut reduced = multiply(&whitening, &multiply(&stiffness, &whitening));
    for i in 0..n {
        for j in 0..i {
            let avg = (reduced[[i, j]] + reduced[[j, i]]) / 2.;
            reduced[[i, j]] = avg;
            reduced[[j, i]] = avg;
        }
    }
    let (lambda, eigenvectors) = symmetric_eigen(&reduced, n).map_err(|e| e.to_string())?;
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&a, &b| lambda[a].total_cmp(&lambda[b]));
    let spectral_scale = lambda.iter().map(|x| x.abs()).fold(0_f64, f64::max);
    if spectral_scale <= 0.
        || lambda[order[0]].abs() > MODE_TOLERANCE * spectral_scale
        || order.iter().skip(1).any(|&i| lambda[i] <= 0.)
    {
        return Err(
            "Uniform rigid duct spectrum must have one constant mode and positive higher modes"
                .into(),
        );
    }
    let mut shapes = Vec::new();
    let mut duals = Vec::new();
    let mut values = Vec::new();
    for (mode, &idx) in order.iter().enumerate() {
        let phi: Vec<_> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| whitening[[i, j]] * eigenvectors[[j, idx]])
                    .sum::<f64>()
            })
            .collect();
        let dual: Vec<_> = (0..n)
            .map(|i| (0..n).map(|j| mass[[i, j]] * phi[j]).sum::<f64>())
            .collect();
        values.push(if mode == 0 { 0. } else { lambda[idx] });
        shapes.push(phi);
        duals.push(dual);
    }
    let stiffness_norm = stiffness
        .as_slice()
        .iter()
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt();
    let mut residual = 0_f64;
    let mut orthogonality = 0_f64;
    for a in 0..n {
        let numerator = (0..n)
            .map(|i| {
                let kphi = (0..n)
                    .map(|j| stiffness[[i, j]] * shapes[a][j])
                    .sum::<f64>();
                (kphi - values[a] * duals[a][i]).powi(2)
            })
            .sum::<f64>()
            .sqrt();
        let denominator = stiffness_norm * shapes[a].iter().map(|x| x * x).sum::<f64>().sqrt()
            + values[a] * duals[a].iter().map(|x| x * x).sum::<f64>().sqrt();
        residual = residual.max(numerator / denominator);
        for (b, dual) in duals.iter().enumerate() {
            let inner = (0..n).map(|i| shapes[a][i] * dual[i]).sum::<f64>();
            orthogonality = orthogonality.max((inner - if a == b { 1. } else { 0. }).abs());
        }
    }
    if !residual.is_finite()
        || !orthogonality.is_finite()
        || residual > MODE_TOLERANCE
        || orthogonality > MODE_TOLERANCE
    {
        return Err(
            "Uniform duct transverse eigenpair residual or mass orthogonality gate failed".into(),
        );
    }
    Ok(GuideDuctModes {
        node_indices,
        radial_bounds_m: [intervals[0][0], intervals.last().unwrap()[1]],
        transverse_wavenumber_squared_per_m2: values,
        pressure_shapes: shapes,
        mass_weighted_shapes: duals,
        maximum_eigenpair_residual: residual,
        maximum_mass_orthogonality_defect: orthogonality,
    })
}

// For exp(+i omega t), outgoing exp(-i beta z) has beta>=0 or beta=-i*kappa.
// The weak boundary coefficient is i*beta: imaginary for propagation, real positive for decay.
fn coefficient(wave: f64, lambda: f64) -> Complex64 {
    if wave * wave >= lambda {
        Complex64::new(0., (wave * wave - lambda).sqrt())
    } else {
        Complex64::new((lambda - wave * wave).sqrt(), 0.)
    }
}

impl GuideDuctModes {
    pub(super) fn entries(&self, wave: f64) -> Vec<(usize, usize, Complex64)> {
        let n = self.node_indices.len();
        let mut entries = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                let value = self
                    .transverse_wavenumber_squared_per_m2
                    .iter()
                    .enumerate()
                    .map(|(m, &lambda)| {
                        coefficient(wave, lambda)
                            * self.mass_weighted_shapes[m][i]
                            * self.mass_weighted_shapes[m][j]
                    })
                    .sum();
                entries.push((self.node_indices[i], self.node_indices[j], value));
            }
        }
        entries
    }
    pub(super) fn apply(&self, wave: f64, p: &[Complex64], out: &mut [Complex64]) {
        for (m, &lambda) in self.transverse_wavenumber_squared_per_m2.iter().enumerate() {
            let amplitude = self
                .node_indices
                .iter()
                .enumerate()
                .map(|(i, &id)| self.mass_weighted_shapes[m][i] * p[id])
                .sum::<Complex64>();
            for (i, &id) in self.node_indices.iter().enumerate() {
                out[id] += coefficient(wave, lambda) * amplitude * self.mass_weighted_shapes[m][i];
            }
        }
    }
    pub(super) fn power(&self, wave: f64, omega_rho: f64, p: &[Complex64]) -> f64 {
        std::f64::consts::TAU
            * self
                .transverse_wavenumber_squared_per_m2
                .iter()
                .enumerate()
                .map(|(m, &lambda)| {
                    let amplitude = self
                        .node_indices
                        .iter()
                        .enumerate()
                        .map(|(i, &id)| self.mass_weighted_shapes[m][i] * p[id])
                        .sum::<Complex64>();
                    coefficient(wave, lambda).im / omega_rho * amplitude.norm_sqr()
                })
                .sum::<f64>()
    }
}
