//! Restricted directional interpolation of full separated Helmholtz panel blocks.
//!
//! Uses the phase-factored tensor Chebyshev construction of Borm (2017), §2,
//! https://arxiv.org/abs/1510.07087, including analytic normal basis derivatives.
//! This standalone CPU diagnostic adds no production accelerator or policy.
// Rust guideline compliant 2026-02-21
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sonium_bem::core::integration::{regular_integration_fixed_order, triangle_quadrature};
use sonium_bem::core::types::{ElementType, PhysicsParams};
use sonium_solvers::dense::DenseMatrix;
use std::f64::consts::PI;
use std::hint::black_box;
use std::time::Instant;

type Point = [f64; 3];
type Output = [Vec<C>; 6];
const CHANNELS: [&str; 6] = ["G", "dny", "dnx", "dnxdny", "H+betaE", "G+betaHt"];
const BUDGET: f64 = 1e-3;
const HALF: f64 = 0.25;
const QUAD: usize = 7;

fn dot(a: Point, b: Point) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}
fn sub(a: Point, b: Point) -> Point {
    std::array::from_fn(|j| a[j] - b[j])
}
fn add(a: Point, b: Point) -> Point {
    std::array::from_fn(|j| a[j] + b[j])
}
fn scale(a: Point, s: f64) -> Point {
    a.map(|x| x * s)
}
fn norm(a: Point) -> f64 {
    dot(a, a).sqrt()
}
fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}
fn relative(a: &[C], b: &[C]) -> f64 {
    let numerator = a
        .iter()
        .zip(b)
        .fold(0.0_f64, |v, (x, y)| v.hypot((*x - *y).norm()));
    numerator / a.iter().fold(0.0_f64, |v, z| v.hypot(z.norm())).max(1e-300)
}
#[derive(Clone)]
struct Panel {
    vertices: [Point; 3],
    center: Point,
    normal: Point,
}
struct Sample {
    point: Point,
    weight: f64,
}
fn patch(side: usize, center: Point, angle: f64) -> Vec<Panel> {
    let (s, c) = angle.sin_cos();
    let u = [-s, c, 0.];
    let v = [0., 0., 1.];
    let vertex = |i, j| {
        add(
            center,
            add(
                scale(u, HALF * (2. * i as f64 / side as f64 - 1.)),
                scale(v, HALF * (2. * j as f64 / side as f64 - 1.)),
            ),
        )
    };
    let mut panels = Vec::new();
    for i in 0..side {
        for j in 0..side {
            let p = [
                vertex(i, j),
                vertex(i + 1, j),
                vertex(i + 1, j + 1),
                vertex(i, j + 1),
            ];
            for indices in [[0, 1, 2], [0, 2, 3]] {
                let vertices = indices.map(|k| p[k]);
                panels.push(Panel {
                    center: scale(add(add(vertices[0], vertices[1]), vertices[2]), 1. / 3.),
                    vertices,
                    normal: [c, s, 0.],
                });
            }
        }
    }
    panels
}
fn quadrature(panel: &Panel, order: usize) -> Vec<Sample> {
    let a = sub(panel.vertices[1], panel.vertices[0]);
    let b = sub(panel.vertices[2], panel.vertices[0]);
    let cross = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let jacobian = norm(cross);
    triangle_quadrature(order)
        .into_iter()
        .map(|(x, y, w)| Sample {
            point: add(panel.vertices[0], add(scale(a, x), scale(b, y))),
            weight: w * jacobian,
        })
        .collect()
}
fn kernel(x: Point, y: Point, nx: Point, ny: Point, k: f64) -> [C; 4] {
    let delta = sub(x, y);
    let r = norm(delta);
    let a = dot(nx, delta) / r;
    let b = dot(ny, delta) / r;
    let g = C::from_polar(1. / (4. * PI * r), k * r);
    let f = C::new(-1. / r, k);
    [
        g,
        -g * f * b,
        g * f * a,
        g * C::new(
            (k * k - 3. / (r * r)) * a * b + dot(nx, ny) / (r * r),
            k / r * (3. * a * b - dot(nx, ny)),
        ),
    ]
}
fn combined([g, h, ht, e]: [Vec<C>; 4], beta: C) -> Output {
    let pressure = h.iter().zip(&e).map(|(a, b)| a + beta * b).collect();
    let velocity = g.iter().zip(&ht).map(|(a, b)| a + beta * b).collect();
    [g, h, ht, e, pressure, velocity]
}
struct Direct {
    n: usize,
    channels: [Vec<C>; 4],
    beta: C,
}
impl Direct {
    fn new(targets: &[Panel], sources: &[Panel], samples: &[Vec<Sample>], k: f64, beta: C) -> Self {
        let n = targets.len();
        let mut channels = std::array::from_fn(|_| vec![C::default(); n * n]);
        for (i, x) in targets.iter().enumerate() {
            for (j, y) in sources.iter().enumerate() {
                for sample in &samples[j] {
                    let values = kernel(x.center, sample.point, x.normal, y.normal, k);
                    for c in 0..4 {
                        channels[c][i * n + j] += values[c] * sample.weight;
                    }
                }
            }
        }
        Self { n, channels, beta }
    }
    fn apply(&self, x: &[C]) -> Output {
        let mut y: [Vec<C>; 4] = std::array::from_fn(|_| vec![C::default(); self.n]);
        for i in 0..self.n {
            for (j, xj) in x.iter().enumerate() {
                for (c, yc) in y.iter_mut().enumerate() {
                    yc[i] += self.channels[c][i * self.n + j] * xj;
                }
            }
        }
        combined(y, self.beta)
    }
}
struct Chebyshev {
    nodes: Vec<f64>,
    weights: Vec<f64>,
}
impl Chebyshev {
    fn new(q: usize) -> Self {
        Self {
            nodes: (0..q)
                .map(|j| (PI * j as f64 / (q - 1) as f64).cos())
                .collect(),
            weights: (0..q)
                .map(|j| {
                    let w = if j == 0 || j + 1 == q { 0.5 } else { 1. };
                    if j % 2 == 0 { w } else { -w }
                })
                .collect(),
        }
    }
    fn evaluate(&self, t: f64) -> (Vec<f64>, Vec<f64>) {
        let q = self.nodes.len();
        let mut l = vec![0.; q];
        let mut derivative = vec![0.; q];
        if let Some(i) = self.nodes.iter().position(|x| (x - t).abs() < 1e-13) {
            l[i] = 1.;
            for (j, d) in derivative.iter_mut().enumerate() {
                if i != j {
                    *d = self.weights[j] / self.weights[i] / (self.nodes[i] - self.nodes[j]);
                }
            }
            derivative[i] = -derivative.iter().sum::<f64>();
            return (l, derivative);
        }
        let ratios = self
            .nodes
            .iter()
            .zip(&self.weights)
            .map(|(x, w)| w / (t - x))
            .collect::<Vec<_>>();
        let sum = ratios.iter().sum::<f64>();
        let sum2 = ratios
            .iter()
            .zip(&self.nodes)
            .map(|(v, x)| v / (t - x))
            .sum::<f64>();
        for j in 0..q {
            l[j] = ratios[j] / sum;
            derivative[j] = l[j] * (sum2 / sum - 1. / (t - self.nodes[j]));
        }
        (l, derivative)
    }
    fn basis(
        &self,
        point: Point,
        center: Point,
        normal: Point,
        direction: Point,
        k: f64,
    ) -> (Vec<C>, Vec<C>) {
        let coordinates = sub(point, center);
        let q = self.nodes.len();
        let axis: [(Vec<f64>, Vec<f64>); 3] =
            std::array::from_fn(|j| self.evaluate(coordinates[j] / HALF));
        let phase = C::from_polar(1., k * dot(direction, coordinates));
        let phase_derivative = C::new(0., k * dot(direction, normal));
        let mut values = Vec::with_capacity(q * q * q);
        let mut derivatives = Vec::with_capacity(q * q * q);
        for i in 0..q {
            for j in 0..q {
                for l in 0..q {
                    let indices = [i, j, l];
                    let value = (0..3).map(|a| axis[a].0[indices[a]]).product::<f64>();
                    let derivative = (0..3)
                        .map(|a| {
                            normal[a] / HALF
                                * axis[a].1[indices[a]]
                                * (0..3)
                                    .filter(|&b| b != a)
                                    .map(|b| axis[b].0[indices[b]])
                                    .product::<f64>()
                        })
                        .sum::<f64>();
                    values.push(phase * value);
                    derivatives.push(phase * (derivative + phase_derivative * value));
                }
            }
        }
        (values, derivatives)
    }
    fn points(&self, center: Point) -> Vec<Point> {
        let mut p = Vec::new();
        for &x in &self.nodes {
            for &y in &self.nodes {
                for &z in &self.nodes {
                    p.push(add(center, scale([x, y, z], HALF)));
                }
            }
        }
        p
    }
    fn certify(&self) -> Result<(), String> {
        for t in [0.137, self.nodes[0], self.nodes[1]] {
            let (l, d) = self.evaluate(t);
            if (l.iter().sum::<f64>() - 1.).abs() > 1e-11
                || d.iter().sum::<f64>().abs() > 1e-10
                || (d.iter().zip(&self.nodes).map(|(a, b)| a * b).sum::<f64>() - 1.).abs() > 1e-10
            {
                return Err("Chebyshev constant/linear derivative invariant failed".into());
            }
        }
        Ok(())
    }
}
struct Interpolation {
    n: usize,
    m: usize,
    target: Vec<C>,
    target_derivative: Vec<C>,
    source: Vec<C>,
    source_derivative: Vec<C>,
    coupling: Vec<C>,
    beta: C,
}
impl Interpolation {
    #[allow(clippy::too_many_arguments)]
    fn new(
        targets: &[Panel],
        sources: &[Panel],
        samples: &[Vec<Sample>],
        centers: [Point; 2],
        direction: Point,
        k: f64,
        beta: C,
        q: usize,
    ) -> Result<Self, String> {
        let cheb = Chebyshev::new(q);
        cheb.certify()?;
        let n = targets.len();
        let m = q * q * q;
        let mut plan = Self {
            n,
            m,
            target: Vec::with_capacity(n * m),
            target_derivative: Vec::with_capacity(n * m),
            source: vec![C::default(); n * m],
            source_derivative: vec![C::default(); n * m],
            coupling: Vec::with_capacity(m * m),
            beta,
        };
        for panel in targets {
            let (v, d) = cheb.basis(panel.center, centers[0], panel.normal, direction, k);
            plan.target.extend(v);
            plan.target_derivative.extend(d);
        }
        for (j, panel) in sources.iter().enumerate() {
            for sample in &samples[j] {
                let (v, d) = cheb.basis(sample.point, centers[1], panel.normal, direction, -k);
                for a in 0..m {
                    plan.source[j * m + a] += sample.weight * v[a];
                    plan.source_derivative[j * m + a] += sample.weight * d[a];
                }
            }
        }
        for x in cheb.points(centers[0]) {
            for y in cheb.points(centers[1]) {
                let phase = -k * dot(direction, sub(sub(x, centers[0]), sub(y, centers[1])));
                plan.coupling
                    .push(kernel(x, y, [0.; 3], [0.; 3], k)[0] * C::from_polar(1., phase));
            }
        }
        Ok(plan)
    }
    fn apply(&self, x: &[C]) -> Output {
        let mut projection = vec![C::default(); self.m];
        let mut projection_derivative = vec![C::default(); self.m];
        for ((source, derivative), xj) in self
            .source
            .chunks_exact(self.m)
            .zip(self.source_derivative.chunks_exact(self.m))
            .zip(x)
        {
            for (((p, dp), s), ds) in projection
                .iter_mut()
                .zip(&mut projection_derivative)
                .zip(source)
                .zip(derivative)
            {
                *p += s * xj;
                *dp += ds * xj;
            }
        }
        let mut local = vec![C::default(); self.m];
        let mut local_derivative = vec![C::default(); self.m];
        for ((row, value), derivative) in self
            .coupling
            .chunks_exact(self.m)
            .zip(&mut local)
            .zip(&mut local_derivative)
        {
            for ((coefficient, p), dp) in row.iter().zip(&projection).zip(&projection_derivative) {
                *value += coefficient * p;
                *derivative += coefficient * dp;
            }
        }
        let [mut g, mut h, mut ht, mut e]: [Vec<C>; 4] =
            std::array::from_fn(|_| vec![C::default(); self.n]);
        for (i, (values, derivatives)) in self
            .target
            .chunks_exact(self.m)
            .zip(self.target_derivative.chunks_exact(self.m))
            .enumerate()
        {
            for ((v, d), (l, dl)) in values
                .iter()
                .zip(derivatives)
                .zip(local.iter().zip(&local_derivative))
            {
                g[i] += v * l;
                h[i] += v * dl;
                ht[i] += d * l;
                e[i] += d * dl;
            }
        }
        combined([g, h, ht, e], self.beta)
    }
    fn bytes(&self) -> usize {
        (self.target.len()
            + self.target_derivative.len()
            + self.source.len()
            + self.source_derivative.len()
            + self.coupling.len())
            * size_of::<C>()
    }
}
fn inputs(n: usize) -> Vec<Vec<C>> {
    let mut rows = vec![
        vec![C::new(1., 0.); n],
        (0..n).map(|j| C::new(f64::from(j == n / 3), 0.)).collect(),
        (0..n).map(|j| C::from_polar(1., j as f64 * 0.27)).collect(),
    ];
    for seed in [17_u64, 41, 103] {
        let mut state = seed;
        rows.push(
            (0..n)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let a = (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5;
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    C::new(a, (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5)
                })
                .collect(),
        );
    }
    rows
}
fn audit_reference(
    targets: &[Panel],
    sources: &[Panel],
    physics: &PhysicsParams,
    direct: &Direct,
) -> Result<Value, String> {
    let n = targets.len();
    let mut parity: [Vec<C>; 4] = std::array::from_fn(|_| Vec::new());
    let mut expected = parity.clone();
    let mut refined = parity.clone();
    for (i, j) in [(0, n - 1), (n / 3, n / 2), (n - 1, 0), (n / 2, n / 3)] {
        let panel = &sources[j];
        let coords = DenseMatrix::from_row_major_vec(
            3,
            3,
            panel.vertices.iter().flatten().copied().collect(),
        );
        for (order, out) in [(QUAD, &mut expected), (10, &mut refined)] {
            let r = regular_integration_fixed_order(
                &targets[i].center,
                &targets[i].normal,
                &coords,
                ElementType::Tri3,
                physics,
                order,
            );
            let channels = [
                r.g_integral,
                r.dg_dn_integral,
                r.dg_dnx_integral,
                r.d2g_dnxdny_integral,
            ];
            for c in 0..4 {
                out[c].push(channels[c]);
            }
        }
        for (c, row) in parity.iter_mut().enumerate() {
            row.push(direct.channels[c][i * n + j]);
        }
    }
    let errors = (0..4)
        .map(|c| relative(&expected[c], &parity[c]))
        .collect::<Vec<_>>();
    let convergence = (0..4)
        .map(|c| relative(&refined[c], &expected[c]))
        .collect::<Vec<_>>();
    if errors.iter().any(|v| !v.is_finite() || *v > 1e-10)
        || convergence.iter().any(|v| !v.is_finite() || *v > 1e-8)
    {
        return Err(format!(
            "independent production/refinement audit failed: {errors:?}, {convergence:?}"
        ));
    }
    Ok(
        json!({"production_kernel_parity":errors,"quadrature7_to10_change":convergence,"sampled_panel_pairs":4,"scope":"independent production regular integration at sampled pairs; full reference uses explicit four-channel analytic kernel at order7"}),
    )
}
fn run() -> Result<Value, String> {
    let side = std::env::args()
        .nth(1)
        .map_or(Ok(16), |s| s.parse::<usize>())
        .map_err(|e| e.to_string())?;
    if !(4..=16).contains(&side) {
        return Err("side must be4..16 (bounded diagnostic)".into());
    }
    let mut rows = Vec::new();
    for (name, k, distance, rotation, offset) in [
        ("low", 1., 4., 0., 0.),
        ("high", 40., 40., 0., 0.),
        ("high_rotated", 40., 40., 0.4, 0.),
        ("high_direction_offset", 40., 40., 0.4, 0.01),
        ("nonparabolic", 200., 4., 0., 0.),
    ] {
        let (s, c) = f64::sin_cos(rotation);
        let exact_direction = [c, s, 0.];
        let centers = [
            scale(exact_direction, distance / 2.),
            scale(exact_direction, -distance / 2.),
        ];
        let targets = patch(side, centers[0], rotation);
        let sources = patch(side, centers[1], rotation);
        let n = targets.len();
        let physics = PhysicsParams::new(k * 343. / (2. * PI), 343., 1.21, false);
        let phase_k = physics.harmonic_factor * physics.wave_number;
        let beta = physics.burton_miller_beta();
        let start = Instant::now();
        let samples = sources
            .iter()
            .map(|p| quadrature(p, QUAD))
            .collect::<Vec<_>>();
        let direct = Direct::new(&targets, &sources, &samples, phase_k, beta);
        let direct_setup = ms(start);
        let audit = audit_reference(&targets, &sources, &physics, &direct)?;
        let vectors = inputs(n);
        let references = vectors.iter().map(|x| direct.apply(x)).collect::<Vec<_>>();
        let mut hash = Sha256::new();
        for p in targets.iter().chain(&sources) {
            for x in p.vertices.iter().flatten() {
                hash.update(x.to_le_bytes());
            }
        }
        let geometry_hash = format!("{:x}", hash.finalize());
        let diameter = 2. * HALF * 3.0_f64.sqrt();
        let box_gap = norm(sub(centers[0], centers[1]).map(|v| (v.abs() - 2. * HALF).max(0.)));
        let parabolic = k * diameter * diameter / box_gap;
        for q in [4, 6, 8] {
            for directional in [false, true] {
                let direction = if directional {
                    let (s, c) = f64::sin_cos(rotation + offset);
                    [c, s, 0.]
                } else {
                    [0.; 3]
                };
                let direction_condition = if directional {
                    k * diameter * norm(sub(direction, exact_direction))
                } else {
                    k * diameter
                };
                let admitted =
                    distance > 3. * diameter && parabolic <= 1. && direction_condition <= 1.;
                let start = Instant::now();
                let plan = Interpolation::new(
                    &targets, &sources, &samples, centers, direction, phase_k, beta, q,
                )?;
                let setup = ms(start);
                let mut errors = Vec::new();
                let mut maximum = 0.0_f64;
                for (probe, x) in vectors.iter().enumerate() {
                    let got = plan.apply(x);
                    let channel = (0..6)
                        .map(|c| relative(&references[probe][c], &got[c]))
                        .collect::<Vec<_>>();
                    for &e in &channel {
                        if !e.is_finite() {
                            return Err("nonfinite prototype error".into());
                        }
                        maximum = maximum.max(e);
                    }
                    errors.push(json!({"probe":probe,"relative_errors":channel}));
                }
                for _ in 0..3 {
                    black_box(direct.apply(&vectors[5]));
                    black_box(plan.apply(&vectors[5]));
                }
                let mut timing = Vec::new();
                for round in 0..3 {
                    for pair in 0..10 {
                        let mut baseline = 0.;
                        let mut candidate = 0.;
                        for candidate_first in if (round + pair) % 2 == 0 {
                            [false, true]
                        } else {
                            [true, false]
                        } {
                            let start = Instant::now();
                            if candidate_first {
                                black_box(plan.apply(&vectors[5]));
                                candidate = ms(start);
                            } else {
                                black_box(direct.apply(&vectors[5]));
                                baseline = ms(start);
                            }
                        }
                        timing.push(json!({"round":round,"pair":pair,"baseline_ms":baseline,"candidate_ms":candidate}));
                    }
                }
                let dense_bytes = 4 * n * n * size_of::<C>();
                let retained = plan.bytes();
                let selected = admitted && maximum <= BUDGET && retained < dense_bytes;
                rows.push(json!({"case":name,"N_target":n,"N_source":n,"k":k,"rotation":rotation,"direction_offset":offset,"directional":directional,"q":q,"tensor_nodes":q*q*q,"geometry_hash":geometry_hash,"box_half_width":HALF,"box_diameter":diameter,"box_gap":box_gap,"distance":distance,"parabolic_k_diameter2_over_gap":parabolic,"direction_k_diameter_error":direction_condition,"admitted":admitted,"kernel_channels":CHANNELS,"errors":errors,"maximum_error":maximum,"error_budget":BUDGET,"direct_quadrature_audit":audit,"direct_setup_ms":direct_setup,"prototype_setup_ms":setup,"dense_four_channel_bytes":dense_bytes,"prototype_retained_bytes":retained,"checked_selected_interpolation":selected,"checked_retained_bytes":if selected{retained}else{dense_bytes},"checked_action_error":if selected{maximum}else{0.},"checked_dense_fallback":!selected,"construction_live_lower_bound_bytes":dense_bytes+retained+samples.iter().map(|v|v.len()*size_of::<Sample>()).sum::<usize>(),"construction_memory_reason":"lower bound includes full reference+prepared bases/coupling+quadrature samples; actual process peak below; tensor/basis temporary allocation included in setup, not claimed absent","timing_scope":"complete CPU diagnostic six-channel block action including temporary allocation; three interleaved rounds x10pairs; no GPU/production solve promotion","samples":timing,"basis":"phase times tensor Lagrange polynomial; normal derivative includes derivative polynomial and phase product rule; integrated source basis","coupling":"full Helmholtz G at tensor nodes with plane-wave factors removed; shared by G/dny/dnx/mixed; no ACA or truncation of angular directions"}));
                eprintln!(
                    "{name} directional={directional} q={q} admitted={admitted} error={maximum:e} selected={selected}"
                );
            }
        }
    }
    let peak = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines().find_map(|l| {
                l.strip_prefix("VmHWM:")
                    .and_then(|v| v.split_whitespace().next())
                    .and_then(|v| v.parse::<usize>().ok())
                    .map(|v| v * 1024)
            })
        });
    Ok(
        json!({"schema":"sonium.cuda2-bem.b3-directional-interpolation/v1","source":"Borm2017arXiv1510.07087section2equations3-5; own analytic differentiated basis extension","scope":"restricted separated constant-panel blocks, integrated Helmholtz G and all normal derivative channels plus production beta combinations; no nested transfers/complete boundary solve or physical field promotion","precision":"complex64","source_quadrature_order":QUAD,"peak_host_rss_bytes":peak,"peak_scope":"whole diagnostic process includes reference matrices and rejected candidate construction","rows":rows,"decision":"conditional go restricted interpolation primitive only when admitted, accurate and storage-beneficial; no-go production directional accelerator until complete pair partition, hierarchical transfers, fullsolve/field, and construction scalability are validated"}),
    )
}
fn main() {
    match run() {
        Ok(v) => println!("{}", serde_json::to_string_pretty(&v).unwrap()),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1)
        }
    }
}
