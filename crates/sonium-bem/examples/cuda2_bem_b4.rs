//! Bounded BEM preconditioner and sparse near-field setup measurements.
//!
//! Run with `extraction`, `preconditioners`, or `cuda` and an output JSONL path.
//! Each row carries raw samples; failed numerical gates remain explicit.

// Rust guideline compliant 2026-02-21
use num_complex::Complex64;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use sonium_bem::core::assembly::mlfmm::{build_cluster_tree, build_mlfmm_system_stabilized};
use sonium_bem::core::assembly::nearfield_sparse::{
    try_mlfmm_near_field_csr, try_mlfmm_near_field_csr_for_preconditioner,
    try_slfmm_near_field_csr, try_slfmm_near_field_csr_for_preconditioner,
};
use sonium_bem::core::assembly::operators::{assemble_hypersingular, assemble_single_layer};
use sonium_bem::core::assembly::slfmm::{NearFieldBlock, SlfmmSystem};
use sonium_bem::core::assembly::surface_mass::DualMassPreconditioner;
use sonium_bem::core::incident::IncidentField;
use sonium_bem::core::mesh::{generators::generate_icosphere_mesh, refine_from_elements};
use sonium_bem::core::solver::DiagonalPreconditioner;
use sonium_bem::core::types::{BoundaryCondition, Mesh, PhysicsParams};
use sonium_bem::core::{
    AssemblyMethod, BemProblem, BemSolver, BoundaryConditionType, SolverMethod,
};
use sonium_solvers::CsrMatrix;
use sonium_solvers::dense::DenseMatrix;
use sonium_solvers::iterative::{
    FgmresConfig, GmresConfig, fgmres_preconditioned, gmres_preconditioned,
};
use sonium_solvers::preconditioners::{
    AdditiveSchwarzPreconditioner, HiluPreconditioner, IluPreconditioner, IlutConfig,
    IlutPreconditioner,
};
use sonium_solvers::traits::{IdentityPreconditioner, LinearOperator, Preconditioner};
use std::sync::Mutex;

struct Counter<T>(Mutex<T>);
impl<T: Copy> Counter<T> {
    fn new(value: T) -> Self {
        Self(Mutex::new(value))
    }
    fn get(&self) -> T {
        *self.0.lock().unwrap()
    }
    fn set(&self, value: T) {
        *self.0.lock().unwrap() = value;
    }
}
use std::fs::File;
use std::io::Write;
use std::time::Instant;

fn norm(x: &[Complex64]) -> f64 {
    x.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt()
}

fn relative(x: &[Complex64], y: &[Complex64]) -> f64 {
    norm(&x.iter().zip(y).map(|(a, b)| a - b).collect::<Vec<_>>()) / norm(y).max(f64::MIN_POSITIVE)
}

fn emit(file: &mut File, mut value: Value) -> anyhow::Result<()> {
    value["source_revision"] = json!(option_env!("SONIUM_B4_SOURCE_REV"));
    serde_json::to_writer(&mut *file, &value)?;
    file.write_all(b"\n")?;
    file.flush()?;
    eprintln!("{}", value["case"]);
    Ok(())
}

fn geometry_hash(mesh: &Mesh) -> String {
    let mut hash = Sha256::new();
    for node in &mesh.nodes {
        for coordinate in node {
            hash.update(coordinate.to_le_bytes());
        }
    }
    for element in &mesh.elements {
        for node in &element.connectivity {
            hash.update(node.to_le_bytes());
        }
    }
    format!("{:x}", hash.finalize())
}

fn mesh(subdivision: usize) -> Mesh {
    let mut mesh = generate_icosphere_mesh(1.0, subdivision);
    for (index, element) in mesh.elements.iter_mut().enumerate() {
        element.boundary_condition = BoundaryCondition::Velocity(vec![Complex64::default()]);
        element.dof_addresses = vec![index];
    }
    mesh
}

fn ellipsoid(mesh: &mut Mesh) {
    let scale = [1.0, 0.65, 1.4];
    for node in &mut mesh.nodes {
        for axis in 0..3 {
            node[axis] *= scale[axis];
        }
    }
    for element in &mut mesh.elements {
        let a = mesh.nodes[element.connectivity[0]];
        let b = mesh.nodes[element.connectivity[1]];
        let c = mesh.nodes[element.connectivity[2]];
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cross = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let length = cross.iter().map(|x| x * x).sum::<f64>().sqrt();
        element.area = 0.5 * length;
        for axis in 0..3 {
            element.center[axis] = (a[axis] + b[axis] + c[axis]) / 3.0;
            element.normal[axis] = cross[axis] / length;
        }
        element.node_normals.clear();
    }
}

fn kh_summary(mesh: &Mesh, physics: &PhysicsParams) -> Value {
    let mut kh: Vec<f64> = mesh
        .elements
        .iter()
        .map(|element| {
            let mut h = 0.0_f64;
            for a in 0..3 {
                for b in a + 1..3 {
                    let x = mesh.nodes[element.connectivity[a]];
                    let y = mesh.nodes[element.connectivity[b]];
                    h = h.max(
                        (0..3)
                            .map(|axis| (x[axis] - y[axis]).powi(2))
                            .sum::<f64>()
                            .sqrt(),
                    );
                }
            }
            h * physics.wave_number
        })
        .collect();
    kh.sort_by(f64::total_cmp);
    json!({"definition":"k times longest straight triangle edge","min":kh[0],"median":kh[kh.len()/2],"max":kh[kh.len()-1]})
}

fn target_distances(mesh: &Mesh, points: &[[f64; 3]]) -> Value {
    let dot = |x: [f64; 3], y: [f64; 3]| (0..3).map(|i| x[i] * y[i]).sum::<f64>();
    let sub = |x: [f64; 3], y: [f64; 3]| [x[0] - y[0], x[1] - y[1], x[2] - y[2]];
    let mut ratios = Vec::new();
    for &p in points {
        let mut closest = (f64::INFINITY, 1.0);
        for element in &mesh.elements {
            let a = mesh.nodes[element.connectivity[0]];
            let b = mesh.nodes[element.connectivity[1]];
            let c = mesh.nodes[element.connectivity[2]];
            let u = sub(b, a);
            let v = sub(c, a);
            let w = sub(p, a);
            let uu = dot(u, u);
            let uv = dot(u, v);
            let vv = dot(v, v);
            let wu = dot(w, u);
            let wv = dot(w, v);
            let determinant = uu * vv - uv * uv;
            let alpha = (vv * wu - uv * wv) / determinant;
            let beta = (uu * wv - uv * wu) / determinant;
            let distance = if alpha >= 0.0 && beta >= 0.0 && alpha + beta <= 1.0 {
                dot(w, element.normal).abs()
            } else {
                [(a, b), (b, c), (c, a)]
                    .into_iter()
                    .map(|(a, b)| {
                        let edge = sub(b, a);
                        let delta = sub(p, a);
                        let t = (dot(delta, edge) / dot(edge, edge)).clamp(0.0, 1.0);
                        dot(
                            sub(delta, [t * edge[0], t * edge[1], t * edge[2]]),
                            sub(delta, [t * edge[0], t * edge[1], t * edge[2]]),
                        )
                        .sqrt()
                    })
                    .fold(f64::INFINITY, f64::min)
            };
            let edge = sub(c, b);
            let h = uu.max(vv).max(dot(edge, edge)).sqrt();
            if distance < closest.0 {
                closest = (distance, h);
            }
        }
        ratios.push(closest.0 / closest.1);
    }
    json!({"definition":"Euclidean distance to nearest flat triangle divided by its longest edge","d_over_h":ratios,"points":points})
}

fn physics(kd: f64) -> PhysicsParams {
    PhysicsParams::new(
        kd * 343.0 / (4.0 * std::f64::consts::PI),
        343.0,
        1.21,
        false,
    )
}

fn csr_equal(a: &CsrMatrix<Complex64>, b: &CsrMatrix<Complex64>) {
    assert_eq!(a.row_ptrs, b.row_ptrs);
    assert_eq!(a.col_indices, b.col_indices);
    assert_eq!(a.values.len(), b.values.len());
    for (a, b) in a.values.iter().zip(&b.values) {
        assert_eq!(a.re.to_bits(), b.re.to_bits());
        assert_eq!(a.im.to_bits(), b.im.to_bits());
    }
}

fn measure_extraction(
    mut baseline: impl FnMut() -> CsrMatrix<Complex64>,
    mut candidate: impl FnMut() -> CsrMatrix<Complex64>,
) -> (Vec<f64>, Vec<f64>, usize) {
    let reference = baseline();
    csr_equal(&reference, &candidate());
    let nnz = reference.values.len();
    let mut old = Vec::new();
    let mut new = Vec::new();
    let samples_per_round = std::env::var("SONIUM_B4_SAMPLES_PER_ROUND")
        .ok()
        .and_then(|x| x.parse::<usize>().ok())
        .unwrap_or(10);
    for round in 0..3 {
        for sample in 0..samples_per_round {
            for arm in 0..2 {
                let candidate_arm = (round + sample + arm) % 2 == 1;
                let start = Instant::now();
                let value = if candidate_arm {
                    candidate()
                } else {
                    baseline()
                };
                let ms = start.elapsed().as_secs_f64() * 1e3;
                csr_equal(&reference, &value);
                if candidate_arm {
                    new.push(ms);
                } else {
                    old.push(ms);
                }
                std::hint::black_box(value);
            }
        }
    }
    (old, new, nnz)
}

fn synthetic(n: usize) -> SlfmmSystem {
    let width = 40;
    let clusters: Vec<Vec<usize>> = (0..n)
        .collect::<Vec<_>>()
        .chunks(width)
        .map(<[_]>::to_vec)
        .collect();
    let blocks = clusters
        .iter()
        .enumerate()
        .map(|(index, dofs)| NearFieldBlock {
            source_cluster: index,
            field_cluster: index,
            coefficients: DenseMatrix::from_fn(dofs.len(), dofs.len(), |row, col| {
                if row == col {
                    Complex64::new(4.0, 0.2)
                } else {
                    Complex64::new(0.03 / (1 + row.abs_diff(col)) as f64, 0.001)
                }
            }),
        })
        .collect();
    SlfmmSystem {
        near_matrix: blocks,
        t_matrices: vec![],
        t_vector: vec![],
        d_matrices: vec![],
        s_matrices: vec![],
        rhs: vec![],
        num_dofs: n,
        num_sphere_points: 0,
        num_expansion_terms: 0,
        num_clusters: clusters.len(),
        cluster_dof_indices: clusters,
    }
}

fn extraction(output: &mut File) -> anyhow::Result<()> {
    let guarded = std::env::var_os("SONIUM_B4_GUARDED").is_some();
    let limit = std::env::var("SONIUM_B4_MAX_N")
        .ok()
        .and_then(|x| x.parse::<usize>().ok())
        .unwrap_or(usize::MAX);
    for n in [320, 1280, 5120, 20_000]
        .into_iter()
        .filter(|&n| n <= limit)
    {
        let system = synthetic(n);
        let (old, new, nnz) = measure_extraction(
            || CsrMatrix::from_dense(&system.try_extract_near_field_matrix().unwrap(), 1e-15),
            || {
                if guarded {
                    try_slfmm_near_field_csr_for_preconditioner(&system, 1e-15).unwrap()
                } else {
                    try_slfmm_near_field_csr(&system, 1e-15).unwrap()
                }
            },
        );
        emit(
            output,
            json!({"task":"B4", "candidate_policy":if guarded {"guarded"} else {"always sparse"}, "case":format!("synthetic-blocks-{n}"), "geometry_hash":null,
            "geometry_hash_reason":"synthetic extraction stress; not an acoustic operator", "backend":"CPU", "N":n,
            "near_entries":nnz, "dense_intermediate_bytes":16usize*n*n, "csr_payload_bytes":24*nnz+8*(n+1),
            "baseline_ms":old,"candidate_ms":new,"bitwise_equal":true,"rounds":3,"samples_per_round":old.len()/3,
            "decision":"extraction-only; no acoustic performance claim"}),
        )?;
    }
    for (geometry, subdivision, kd) in [
        ("sphere", 1, 1.0),
        ("sphere", 2, 1.0),
        ("sphere", 2, 10.0),
        ("sphere", 3, 10.0),
        ("ellipsoid", 3, 10.0),
        ("sphere", 3, 1.0),
        ("sphere", 4, 10.0),
    ] {
        let mut mesh = mesh(subdivision);
        if geometry == "ellipsoid" {
            ellipsoid(&mut mesh);
        }
        if mesh.elements.len() > limit {
            continue;
        }
        let params = physics(if geometry == "ellipsoid" {
            kd / 1.4
        } else {
            kd
        });
        let start = Instant::now();
        let system = build_mlfmm_system_stabilized(
            &mesh.elements,
            &mesh.nodes,
            build_cluster_tree(&mesh.elements, 20, &params),
            &params,
            1.0,
            1.0,
        );
        let assembly_ms = start.elapsed().as_secs_f64() * 1e3;
        let (old, new, nnz) = measure_extraction(
            || CsrMatrix::from_dense(&system.try_extract_near_field_matrix().unwrap(), 1e-15),
            || {
                if guarded {
                    try_mlfmm_near_field_csr_for_preconditioner(&system, 1e-15).unwrap()
                } else {
                    try_mlfmm_near_field_csr(&system, 1e-15).unwrap()
                }
            },
        );
        emit(
            output,
            json!({"task":"B4","candidate_policy":if guarded {"guarded"} else {"always sparse"},"case":format!("mlfmm-{geometry}-{}-kd{kd}",system.num_dofs),
            "geometry_hash":geometry_hash(&mesh),"kh_summary":kh_summary(&mesh,&params),"backend":"CPU","N":system.num_dofs,"kD":kd,
            "assembly_ms":assembly_ms,"near_entries":nnz,"far_translations":system.d_matrices.iter().map(Vec::len).sum::<usize>(),
            "dense_intermediate_bytes":16usize*system.num_dofs*system.num_dofs,
            "csr_payload_bytes":24*nnz+8*(system.num_dofs+1),"baseline_ms":old,"candidate_ms":new,
            "bitwise_equal":true,"rounds":3,"samples_per_round":old.len()/3}),
        )?;
    }
    Ok(())
}

struct CountOperator<'a> {
    inner: &'a dyn LinearOperator<Complex64>,
    calls: Counter<usize>,
    seconds: Counter<f64>,
}
impl LinearOperator<Complex64> for CountOperator<'_> {
    fn num_rows(&self) -> usize {
        self.inner.num_rows()
    }
    fn num_cols(&self) -> usize {
        self.inner.num_cols()
    }
    fn apply_into(&self, x: &[Complex64], y: &mut [Complex64]) {
        let start = Instant::now();
        self.inner.apply_into(x, y);
        self.calls.set(self.calls.get() + 1);
        self.seconds
            .set(self.seconds.get() + start.elapsed().as_secs_f64());
    }
    fn apply_transpose_into(&self, x: &[Complex64], y: &mut [Complex64]) {
        self.inner.apply_transpose_into(x, y);
    }
}

struct CountPreconditioner<'a> {
    inner: Box<dyn Preconditioner<Complex64> + 'a>,
    diagnostics: Value,
    calls: Counter<usize>,
    seconds: Counter<f64>,
}
impl Preconditioner<Complex64> for CountPreconditioner<'_> {
    fn apply(&self, x: &[Complex64]) -> Vec<Complex64> {
        let start = Instant::now();
        let result = self.inner.apply(x);
        self.calls.set(self.calls.get() + 1);
        self.seconds
            .set(self.seconds.get() + start.elapsed().as_secs_f64());
        result
    }
}

struct Calderon {
    inv_mass: Vec<f64>,
    matrix: DenseMatrix<Complex64>,
}
impl Preconditioner<Complex64> for Calderon {
    fn apply(&self, x: &[Complex64]) -> Vec<Complex64> {
        let scaled: Vec<_> = x.iter().zip(&self.inv_mass).map(|(x, m)| x * m).collect();
        self.matrix
            .matvec(&scaled)
            .iter()
            .zip(&self.inv_mass)
            .map(|(x, m)| x * m)
            .collect()
    }
}

struct Dual<'a>(DualMassPreconditioner<'a>);
impl Preconditioner<Complex64> for Dual<'_> {
    fn apply(&self, x: &[Complex64]) -> Vec<Complex64> {
        let real = self.0.apply(&x.iter().map(|x| x.re).collect::<Vec<_>>());
        let imag = self.0.apply(&x.iter().map(|x| x.im).collect::<Vec<_>>());
        real.into_iter()
            .zip(imag)
            .map(|(r, i)| Complex64::new(r, i))
            .collect()
    }
}

struct Matrix<'a>(&'a DenseMatrix<Complex64>);
impl LinearOperator<Complex64> for Matrix<'_> {
    fn num_rows(&self) -> usize {
        self.0.nrows()
    }
    fn num_cols(&self) -> usize {
        self.0.ncols()
    }
    fn apply_into(&self, x: &[Complex64], y: &mut [Complex64]) {
        y.copy_from_slice(&self.0.matvec(x));
    }
    fn apply_transpose_into(&self, x: &[Complex64], y: &mut [Complex64]) {
        for (column, output) in y.iter_mut().enumerate() {
            *output = x
                .iter()
                .enumerate()
                .map(|(row, x)| self.0[[row, column]] * x)
                .sum();
        }
    }
}

fn preconditioners(output: &mut File) -> anyhow::Result<()> {
    let physical_rhs = std::env::var_os("SONIUM_B4_PHYSICAL_RHS").is_some();
    let quick = std::env::var_os("SONIUM_B4_QUICK").is_some();
    let fill_study = std::env::var_os("SONIUM_B4_FILL_ONLY").is_some();
    let selected = std::env::var("SONIUM_B4_CASE").ok();
    for (geometry, subdivision, kd) in [
        ("sphere", 1, 1.0),
        ("sphere", 2, 1.0),
        ("sphere", 2, 10.0),
        ("ellipsoid", 2, 1.0),
        ("ellipsoid", 2, 10.0),
    ] {
        let case = format!(
            "{geometry}-{}-kd{kd}",
            20usize * 4usize.pow(subdivision as u32)
        );
        if selected.as_ref().is_some_and(|selected| selected != &case) {
            continue;
        }
        let mut mesh = mesh(subdivision);
        if geometry == "ellipsoid" {
            ellipsoid(&mut mesh);
        }
        let params = physics(if geometry == "ellipsoid" {
            kd / 1.4
        } else {
            kd
        });
        let problem = BemProblem {
            mesh: mesh.clone(),
            physics: params.clone(),
            incident_field: IncidentField::plane_wave_z(),
            bc_type: BoundaryConditionType::Rigid,
            use_burton_miller: true,
        };
        let reference = BemSolver::default()
            .with_solver_method(SolverMethod::Direct)
            .with_assembly_method(AssemblyMethod::Tbem)
            .solve(&problem)?;
        let prepared = &reference.elements;
        let start = Instant::now();
        let beta_scale = if physical_rhs {
            PhysicsParams::optimal_beta_scale(params.wave_number)
        } else {
            1.0
        };
        let assembled = sonium_bem::core::assembly::tbem::build_tbem_system_stabilized(
            prepared,
            &mesh.nodes,
            &params,
            1.0,
            beta_scale,
        );
        let rhs = if physical_rhs {
            let centers: Vec<_> = prepared.iter().map(|e| e.center).collect();
            let normals: Vec<_> = prepared.iter().map(|e| e.normal).collect();
            let incident = problem.incident_field.compute_rhs_with_beta(
                &centers,
                &normals,
                &params,
                params.burton_miller_beta_scaled(beta_scale),
            );
            assembled
                .rhs
                .iter()
                .zip(incident)
                .map(|(a, b)| a + b)
                .collect()
        } else {
            assembled.matrix.matvec(&reference.surface_pressure)
        };
        let dense = assembled.matrix;
        let assembly_ms = start.elapsed().as_secs_f64() * 1e3;
        let n = dense.nrows();
        let start = Instant::now();
        let system = build_mlfmm_system_stabilized(
            prepared,
            &mesh.nodes,
            build_cluster_tree(prepared, 20, &params),
            &params,
            1.0,
            beta_scale,
        );
        let hierarchy_ms = start.elapsed().as_secs_f64() * 1e3;
        let start = Instant::now();
        let near = try_mlfmm_near_field_csr(&system, 1e-15)?;
        let extraction_ms = start.elapsed().as_secs_f64() * 1e3;
        let start = Instant::now();
        let radius = if geometry == "ellipsoid" {
            1.05_f64
        } else {
            0.75_f64
        };
        let geometric_near = if fill_study {
            let mut rows = vec![0];
            let mut cols = Vec::new();
            let mut values = Vec::new();
            for row in 0..n {
                for offset in near.row_ptrs[row]..near.row_ptrs[row + 1] {
                    let col = near.col_indices[offset];
                    let distance2 = (0..3)
                        .map(|axis| {
                            (prepared[row].center[axis] - prepared[col].center[axis]).powi(2)
                        })
                        .sum::<f64>();
                    if row == col || distance2 <= radius * radius {
                        cols.push(col);
                        values.push(near.values[offset]);
                    }
                }
                rows.push(values.len());
            }
            Some(CsrMatrix::try_from_raw_parts(n, n, rows, cols, values)?)
        } else {
            None
        };
        let graph_ms = start.elapsed().as_secs_f64() * 1e3;
        let refined = refine_from_elements(prepared, &mesh.nodes);
        let mass: Vec<_> = prepared.iter().map(|e| e.area).collect();
        let diagonal: Vec<_> = (0..n).map(|i| dense[[i, i]]).collect();
        let receiver_points = [[0.0, 0.0, 2.0], [2.0, 0.0, 0.0], [0.5, -2.0, 0.25]];
        let mut states = Vec::new();
        let names = if fill_study {
            vec![
                "identity",
                "geometric-ilu0",
                "geometric-ilut-drop1e-2-fill1",
                "geometric-ilut-drop1e-2-fill4",
                "geometric-ilut-drop1e-4-fill1",
                "geometric-ilut-drop1e-4-fill4",
            ]
        } else {
            vec![
                "identity",
                "jacobi",
                "mass-lumped",
                "calderon-v",
                "calderon-w",
                "dual-mass-gmres",
                "dual-mass-fgmres",
                "near-hilu",
                "schwarz-overlap0",
                "schwarz-overlap1",
            ]
        };
        for name in names {
            let start = Instant::now();
            let mut diagnostics = Value::Null;
            let inner: Box<dyn Preconditioner<Complex64> + '_> = match name {
                "identity" => Box::new(IdentityPreconditioner),
                "jacobi" => Box::new(DiagonalPreconditioner::from_diagonal(diagonal.clone())),
                "mass-lumped" => Box::new(DiagonalPreconditioner::from_diagonal(
                    mass.iter()
                        .map(|x| Complex64::new(*x, 0.0))
                        .collect::<Vec<_>>(),
                )),
                "calderon-v" | "calderon-w" => Box::new(Calderon {
                    inv_mass: mass.iter().map(|m| 1.0 / m).collect(),
                    matrix: if name == "calderon-v" {
                        assemble_single_layer(prepared, &mesh.nodes, &params)
                    } else {
                        assemble_hypersingular(prepared, &mesh.nodes, &params)
                    },
                }),
                "dual-mass-gmres" | "dual-mass-fgmres" => {
                    Box::new(Dual(DualMassPreconditioner::new(&refined)))
                }
                "near-hilu" => Box::new(HiluPreconditioner::try_from_csr(&near)?),
                "schwarz-overlap0" | "schwarz-overlap1" => {
                    Box::new(AdditiveSchwarzPreconditioner::try_from_csr_partitions(
                        &near,
                        &system.leaf_dof_indices,
                        usize::from(name.ends_with('1')),
                    )?)
                }
                "geometric-ilu0" => Box::new(IluPreconditioner::try_from_csr(
                    geometric_near.as_ref().unwrap(),
                )?),
                _ if name.starts_with("geometric-ilut") => {
                    let drop = if name.contains("drop1e-2") {
                        1e-2
                    } else {
                        1e-4
                    };
                    let fill = if name.ends_with("fill1") { 1 } else { 4 };
                    let factor = IlutPreconditioner::try_from_csr_with_config(
                        geometric_near.as_ref().unwrap(),
                        &IlutConfig::new(drop, fill, 1e-12),
                    )?;
                    let d = factor.diagnostics();
                    diagnostics = json!({"drop_tolerance":drop,"fill_factor":fill,"factor_nonzeros":d.total_nonzeros,"estimated_storage_bytes":d.estimated_storage_bytes,"regularized_pivots":d.regularized_pivots,"non_finite_entries":d.non_finite_entries});
                    Box::new(factor)
                }
                _ => unreachable!(),
            };
            let setup_ms = start.elapsed().as_secs_f64() * 1e3;
            let p = CountPreconditioner {
                inner,
                diagnostics,
                calls: Counter::new(0),
                seconds: Counter::new(0.0),
            };
            states.push((name, setup_ms, p, Vec::new()));
        }
        let matrix = Matrix(&dense);
        let op = CountOperator {
            inner: &matrix,
            calls: Counter::new(0),
            seconds: Counter::new(0.0),
        };
        for round in 0..if quick { 1 } else { 3 } {
            for sample in 0..if quick { 1 } else { 10 } {
                // Rotate and reverse arms so every preconditioner shares each
                // measurement round with identity, resetting to zero each time.
                for arm in 0..states.len() {
                    let index = if (round + sample) % 2 == 0 {
                        (arm + sample) % states.len()
                    } else {
                        (states.len() - 1 - arm + sample) % states.len()
                    };
                    let (name, setup_ms, p, samples) = &mut states[index];
                    let name = *name;
                    let setup_ms = *setup_ms;
                    let p = &*p;
                    p.calls.set(0);
                    p.seconds.set(0.0);
                    op.calls.set(0);
                    op.seconds.set(0.0);
                    let start = Instant::now();
                    let (x, iterations, converged) = if name == "dual-mass-fgmres" {
                        let solution = fgmres_preconditioned(
                            &op,
                            p,
                            &rhs,
                            None,
                            &FgmresConfig {
                                max_iterations: 400,
                                restart: 60,
                                tolerance: 1e-8,
                                ..FgmresConfig::<f64>::default()
                            },
                        );
                        (solution.x, solution.iterations, solution.converged)
                    } else {
                        let solution = gmres_preconditioned(
                            &op,
                            p,
                            &rhs,
                            &GmresConfig {
                                max_iterations: 400,
                                restart: 60,
                                tolerance: 1e-8,
                                ..GmresConfig::<f64>::default()
                            },
                        );
                        (solution.x, solution.iterations, solution.converged)
                    };
                    let solve_ms = start.elapsed().as_secs_f64() * 1e3;
                    let start = Instant::now();
                    let independent_residual = relative(&dense.matvec(&x), &rhs);
                    let certification_ms = start.elapsed().as_secs_f64() * 1e3;
                    let mut actual = reference.clone();
                    actual.surface_pressure = x;
                    let field_error = receiver_points
                        .iter()
                        .map(|point| {
                            let exact = reference.evaluate_pressure(point);
                            (actual.evaluate_pressure(point) - exact).norm() / exact.norm().max(1.0)
                        })
                        .fold(0.0, f64::max);
                    samples.push(json!({"round":round,"sample":sample,"solve_ms":solve_ms,"certification_ms":certification_ms,"total_ms":setup_ms+solve_ms+certification_ms+assembly_ms+if name=="near-hilu"||name.starts_with("schwarz")||name.starts_with("geometric-") {hierarchy_ms+extraction_ms+graph_ms} else {0.0},"iterations":iterations,"converged":converged,"independent_residual":independent_residual,"field_error_vs_direct":field_error,"operator_calls":op.calls.get(),"operator_ms":op.seconds.get()*1e3,"preconditioner_calls":p.calls.get(),"preconditioner_ms":p.seconds.get()*1e3,"passed":converged&&independent_residual<=1e-8&&field_error<=1e-2}));
                }
            }
        }
        for (name, setup_ms, p, samples) in states {
            emit(
                output,
                json!({"task":"B4","case":format!("{geometry}-{n}-kd{kd}-{name}"),"geometry_hash":geometry_hash(&mesh),"kh_summary":kh_summary(&mesh,&params),"receiver_points":receiver_points,"target_distance_summary":target_distances(&mesh,&receiver_points),"geometry":geometry,"backend":"CPU","physical_rhs":physical_rhs,"beta_scale":beta_scale,"N":n,"kD":kd,"preconditioner":name,"geometric_near_entries":geometric_near.as_ref().map(|m|m.values.len()),"geometric_radius":if fill_study {Some(radius)} else {None},"factor_diagnostics":p.diagnostics,"formulation":"rigid Burton-Miller constant Tri3 e^-iwt outgoing e^ikr; global sign canceled", "arithmetic_mode":"c64 no fast math", "solver_tolerance":1e-8,"setup_ms":setup_ms,"assembly_ms":assembly_ms,"hierarchy_ms":hierarchy_ms,"extraction_ms":extraction_ms,"near_entries":near.values.len(),"far_translations":system.d_matrices.iter().map(Vec::len).sum::<usize>(),"dense_auxiliary_bytes":if name.starts_with("calderon") {16*n*n} else {0},"outer_operator":"full exact dense TBEM for matched preconditioner isolation","interleaved":true,"total_scope":"dense assembly + preconditioner setup (including hierarchy and extraction for near preconditioners) + solve + independent residual certification; field excluded","samples":samples}),
            )?;
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda(output: &mut File) -> anyhow::Result<()> {
    use sonium_bem::core::bem_solver::CudaHMatrixPreconditioner;
    use sonium_compute::{Backend, CudaBackend, MemoryPool, MemoryPoolConfig};
    use sonium_solvers::iterative::DeviceInitialGuess;
    let backend = CudaBackend::new_default()?;
    let pool = MemoryPool::new(backend, MemoryPoolConfig::default())?;
    for (subdivision, kd) in [(1, 1.0), (2, 1.0), (2, 10.0)] {
        let mesh = mesh(subdivision);
        let params = physics(kd);
        let n = mesh.elements.len();
        let problem = BemProblem {
            mesh: mesh.clone(),
            physics: params,
            incident_field: IncidentField::plane_wave_z(),
            bc_type: BoundaryConditionType::Rigid,
            use_burton_miller: true,
        };
        let reference = BemSolver::default().solve(&problem)?;
        let solver = BemSolver {
            assembly_method: AssemblyMethod::Hmatrix,
            solver_method: SolverMethod::Gmres,
            tolerance: 1e-8,
            max_iterations: 400,
            gmres_restart: 60,
            hmatrix_aca_tolerance: 1e-7,
            compressed_exact_residual_dof_limit: 2000,
            compressed_exact_residual_tolerance: 1e-3,
            ..BemSolver::default()
        };
        let start = Instant::now();
        let mut jacobi =
            solver.prepare_cuda_hmatrix(&problem, &pool, CudaHMatrixPreconditioner::Jacobi)?;
        let jacobi_setup = start.elapsed().as_secs_f64() * 1e3;
        let start = Instant::now();
        let mut block = solver.prepare_cuda_hmatrix(
            &problem,
            &pool,
            CudaHMatrixPreconditioner::ClusterBlockJacobi,
        )?;
        let block_setup = start.elapsed().as_secs_f64() * 1e3;
        jacobi.solve_incident(&problem.incident_field, DeviceInitialGuess::Zero)?;
        block.solve_incident(&problem.incident_field, DeviceInitialGuess::Zero)?;
        let mut samples = Vec::new();
        for round in 0..3 {
            for sample in 0..10 {
                for arm in 0..2 {
                    let is_block = (round + sample + arm) % 2 == 1;
                    let session = if is_block { &mut block } else { &mut jacobi };
                    let stats = pool.backend().begin_runtime_stats();
                    let start = Instant::now();
                    let report = session
                        .solve_incident(&problem.incident_field, DeviceInitialGuess::Zero)?;
                    let solve_ms = start.elapsed().as_secs_f64() * 1e3;
                    let stats = pool.backend().runtime_stats_since(stats);
                    let actual = session.download_solution()?;
                    let surface_error =
                        relative(&actual.surface_pressure, &reference.surface_pressure);
                    let field_error = [[0.0, 0.0, 2.0], [2.0, 0.0, 0.0]]
                        .iter()
                        .map(|point| {
                            let expected = reference.evaluate_pressure(point);
                            (actual.evaluate_pressure(point) - expected).norm()
                                / expected.norm().max(1.0)
                        })
                        .fold(0.0, f64::max);
                    assert!(
                        report.compressed_relative_residual <= 1e-8
                            && report.exact_relative_residual.is_some_and(|r| r <= 1e-3)
                            && field_error <= 1e-2
                    );
                    samples.push(json!({"round":round,"sample":sample,"arm":if is_block {"cluster-block-jacobi"} else {"jacobi"},"solve_ms":solve_ms,"iterations":report.iterations,"represented_residual":report.compressed_relative_residual,"independent_residual":report.exact_relative_residual,"surface_error_vs_direct":surface_error,"field_error_vs_direct":field_error,"runtime_stats":format!("{stats:?}")}));
                }
            }
        }
        pool.backend().synchronize()?;
        emit(
            output,
            json!({"task":"B4","case":format!("cuda-hmatrix-sphere-{n}-kd{kd}"),"geometry_hash":geometry_hash(&mesh),"kh_summary":kh_summary(&mesh,&problem.physics),"receiver_points":[[0.0,0.0,2.0],[2.0,0.0,0.0]],"target_distance_summary":target_distances(&mesh,&[[0.0,0.0,2.0],[2.0,0.0,0.0]]),"backend":"CUDA native","N":n,"kD":kd,"jacobi_setup_ms":jacobi_setup,"block_setup_ms":block_setup,"low_rank_blocks":block.low_rank_blocks(),"samples":samples}),
        )?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn local_factor_reference(output: &mut File) -> anyhow::Result<()> {
    use sonium_compute::{Backend, CudaBackend, MemoryPool, MemoryPoolConfig, Transpose};
    let mesh = mesh(2);
    let params = physics(1.0);
    let system = build_mlfmm_system_stabilized(
        &mesh.elements,
        &mesh.nodes,
        build_cluster_tree(&mesh.elements, 64, &params),
        &params,
        1.0,
        1.0,
    );
    let block = system
        .near_matrix
        .iter()
        .filter(|b| b.source_cluster == b.field_cluster)
        .max_by_key(|b| b.coefficients.nrows())
        .unwrap();
    let matrix = &block.coefficients;
    let n = matrix.nrows();
    let cpu = sonium_solvers::lu_factorize(matrix)?;
    let pool = MemoryPool::new(CudaBackend::new_default()?, MemoryPoolConfig::default())?;
    let backend = pool.backend();
    let packed: Vec<_> = (0..n)
        .flat_map(|column| (0..n).map(move |row| matrix[[row, column]]))
        .collect();
    let gpu = backend.dense_lu_c64_from_column_major(n, &packed)?;
    for nrhs in [1, 4, 16] {
        for transpose in [false, true] {
            let exact: Vec<_> = (0..n * nrhs)
                .map(|i| Complex64::new((i as f64 * 0.13).sin(), (i as f64 * 0.17).cos()))
                .collect();
            let rhs: Vec<_> = (0..nrhs)
                .flat_map(|column| {
                    let x = &exact[column * n..(column + 1) * n];
                    (0..n).map(move |row| {
                        (0..n)
                            .map(|col| {
                                if transpose {
                                    matrix[[col, row]].conj() * x[col]
                                } else {
                                    matrix[[row, col]] * x[col]
                                }
                            })
                            .sum::<Complex64>()
                    })
                })
                .collect();
            let mut host = vec![Complex64::default(); n * nrhs];
            for column in 0..nrhs {
                if transpose {
                    cpu.solve_conj_transpose_into(
                        &rhs[column * n..(column + 1) * n],
                        &mut host[column * n..(column + 1) * n],
                    )?;
                } else {
                    cpu.solve_into(
                        &rhs[column * n..(column + 1) * n],
                        &mut host[column * n..(column + 1) * n],
                    )?;
                }
            }
            let mut input = pool.try_alloc(n * nrhs)?;
            let mut result = pool.try_alloc(n * nrhs)?;
            backend.try_copy_h2d(&rhs, input.raw_mut())?;
            backend.dense_lu_c64_solve_block(
                &gpu,
                input.raw(),
                result.raw_mut(),
                if transpose {
                    Transpose::ConjTrans
                } else {
                    Transpose::NoTrans
                },
                nrhs,
            )?;
            let mut actual = vec![Complex64::default(); n * nrhs];
            backend.try_copy_d2h(result.raw(), &mut actual)?;
            let gpu_error = relative(&actual, &exact);
            let cpu_error = relative(&host, &exact);
            anyhow::ensure!(
                gpu_error < 1e-12 && cpu_error < 1e-12,
                "local factor reference mismatch {gpu_error} {cpu_error}"
            );
            emit(
                output,
                json!({"task":"B4","case":format!("actual-near-selfblock-{n}-rhs{nrhs}-hermitian{transpose}"),"geometry_hash":geometry_hash(&mesh),"N":n,"global_N":system.num_dofs,"backend":"cuSOLVER retained c64 vs host LU","nrhs":nrhs,"action":if transpose {"Hermitian"} else {"forward"},"gpu_solution_error":gpu_error,"cpu_solution_error":cpu_error,"timing":null,"timing_reason":"Unrelated main GPU process4090559 remains live; correctness-only comparator, no timing or profiling run","decision":"numerically admitted local factor comparator; no new preconditioner dispatch"}),
            )?;
        }
    }
    Ok(())
}

fn formulation_study(output: &mut File) -> anyhow::Result<()> {
    let angles = [0.3_f64, 1.0, 2.0, 2.8];
    let receivers: Vec<_> = angles
        .iter()
        .map(|theta| [3.0 * theta.sin(), 0.0, 3.0 * theta.cos()])
        .collect();
    for subdivision in [2, 3] {
        for ka in [3.0, std::f64::consts::PI, 3.3] {
            let mesh = mesh(subdivision);
            let params = physics(2.0 * ka);
            let n = mesh.elements.len();
            let incident = IncidentField::plane_wave_z();
            let problem = BemProblem {
                mesh: mesh.clone(),
                physics: params.clone(),
                incident_field: incident.clone(),
                bc_type: BoundaryConditionType::Rigid,
                use_burton_miller: true,
            };
            let mut metadata = BemSolver::default()
                .with_solver_method(SolverMethod::Direct)
                .solve(&problem)?;
            let centers: Vec<_> = metadata.elements.iter().map(|e| e.center).collect();
            let normals: Vec<_> = metadata.elements.iter().map(|e| e.normal).collect();
            let exact = sonium_wave::analytical::sphere_scattering_3d(
                params.wave_number,
                1.0,
                60,
                vec![3.0],
                angles.to_vec(),
            )
            .pressure;
            let incoming = incident.evaluate_pressure(&receivers, &params);
            let exact_scattered: Vec<_> = exact.iter().zip(&incoming).map(|(a, b)| a - b).collect();
            let scales = if std::env::var_os("SONIUM_B4_PRODUCTION_SCALE_ONLY").is_some() {
                vec![PhysicsParams::optimal_beta_scale(ka)]
            } else {
                vec![0.0, 0.5, 1.0, 2.0]
            };
            for scale in scales {
                let start = Instant::now();
                let system = sonium_bem::core::assembly::tbem::build_tbem_system_stabilized(
                    &metadata.elements,
                    &mesh.nodes,
                    &params,
                    1.0,
                    scale,
                );
                let beta = params.burton_miller_beta_scaled(scale);
                let incident_rhs =
                    incident.compute_rhs_with_beta(&centers, &normals, &params, beta);
                let rhs: Vec<_> = system
                    .rhs
                    .iter()
                    .zip(incident_rhs)
                    .map(|(a, b)| a + b)
                    .collect();
                let diagonal = (0..n).map(|i| system.matrix[[i, i]]).collect();
                let preconditioner = DiagonalPreconditioner::from_diagonal(diagonal);
                let setup_ms = start.elapsed().as_secs_f64() * 1e3;
                let start = Instant::now();
                let result = gmres_preconditioned(
                    &Matrix(&system.matrix),
                    &preconditioner,
                    &rhs,
                    &GmresConfig {
                        max_iterations: 400,
                        restart: 80,
                        tolerance: 1e-8,
                        ..GmresConfig::<f64>::default()
                    },
                );
                let solve_ms = start.elapsed().as_secs_f64() * 1e3;
                let true_residual = relative(&system.matrix.matvec(&result.x), &rhs);
                metadata.surface_pressure = result.x;
                let values: Vec<_> = receivers
                    .iter()
                    .map(|p| metadata.evaluate_pressure(p))
                    .collect();
                let actual_scattered: Vec<_> =
                    values.iter().zip(&incoming).map(|(a, b)| a - b).collect();
                let total_relative = relative(&values, &exact);
                let scattered_relative = relative(&actual_scattered, &exact_scattered);
                let absolute = values
                    .iter()
                    .zip(&exact)
                    .map(|(a, b)| (a - b).norm())
                    .fold(0.0, f64::max);
                let phase_floor = 0.1;
                let phase = values
                    .iter()
                    .zip(&exact)
                    .filter(|(_, reference)| reference.norm() >= phase_floor)
                    .map(|(a, b)| (a / b).arg().abs())
                    .fold(0.0, f64::max);
                emit(
                    output,
                    json!({"task":"B4","case":format!("formulation-sphere-{n}-ka{ka}-scale{scale}"),"geometry_hash":geometry_hash(&mesh),"N":n,"kD":2.0*ka,"ka_radius":ka,"backend":"CPU","dtype":"c64","basis":"constant discontinuous","geometry_order":1,"beta_scale":scale,"beta":[beta.re,beta.im],"kh_summary":kh_summary(&mesh,&params),"target_distance_summary":target_distances(&mesh,&receivers),"setup_ms":setup_ms,"solve_ms":solve_ms,"iterations":result.iterations,"converged":result.converged,"true_residual":true_residual,"mie_total_field_relative_error":total_relative,"mie_scattered_field_relative_error":scattered_relative,"mie_absolute_error_pa":absolute,"phase_error_rad":phase,"phase_amplitude_floor_pa":phase_floor,"solver_tolerance":1e-8,"physical_target":1e-2,"passed_physical_target":result.converged&&true_residual<=1e-8&&total_relative<=1e-2&&scattered_relative<=1e-2&&absolute<=1e-2,"timing_eligible_for_promotion":false,"timing_scope":"single diagnostic assembly/preconditioner/solve observation; no statistical speed claim","reference":"independent rigid-sphere Mie series,60terms, radius1, c343,rho1.21, peak plane-wave amplitude1, exp(-iwt)/outgoing exp(ikr)","resonance_interpretation":"exterior formulation parameter window aroundka=pi; no physical interior-resonance suppression or exact finite-mesh pole claim"}),
                )?;
            }
        }
    }
    Ok(())
}

fn interior_study(output: &mut File) -> anyhow::Result<()> {
    use sonium_bem::core::postprocess::pressure::compute_scattered_field_checked;
    use sonium_bem::core::types::BasisOrder;
    let pole = 4.493409457909064_f64;
    let j0 = |x: f64| {
        if x.abs() < 1e-8 {
            1.0 - x * x / 6.0
        } else {
            x.sin() / x
        }
    };
    let j0p = |x: f64| {
        if x.abs() < 1e-8 {
            -x / 3.0
        } else {
            (x * x.cos() - x.sin()) / (x * x)
        }
    };
    let points = [[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 0.0, 0.7]];
    let drive = Complex64::new(-1e-3, 0.0);
    for subdivision in [1, 2, 3] {
        for ka in [0.5, 4.4, pole, 4.6] {
            for loss in [0.0, 0.02, 0.1, 1.0] {
                if loss == 1.0 && ka != 0.5 {
                    continue;
                }
                let mut mesh = mesh(subdivision);
                let n = mesh.elements.len();
                let params = PhysicsParams::new(
                    ka * 343.0 / (2.0 * std::f64::consts::PI),
                    343.0,
                    1.21,
                    true,
                );
                params.validate()?;
                let admittance =
                    Complex64::new(loss / (params.density * params.speed_of_sound), 0.0);
                for element in &mut mesh.elements {
                    element.boundary_condition = BoundaryCondition::VelocityWithAdmittance {
                        velocity: vec![drive],
                        admittance,
                    };
                }
                let pressure_scale = Complex64::new(0.0, params.pressure_factor);
                let denominator =
                    Complex64::new(ka * j0p(ka), 0.0) - pressure_scale * admittance * j0(ka);
                let nonunique = loss == 0.0 && (ka - pole).abs() < 1e-10;
                let reference = (!nonunique).then(|| pressure_scale * drive / denominator);
                let start = Instant::now();
                let system = sonium_bem::core::assembly::tbem::build_tbem_system_stabilized(
                    &mesh.elements,
                    &mesh.nodes,
                    &params,
                    1.0,
                    1.0,
                );
                let diagonal = (0..n).map(|i| system.matrix[[i, i]]).collect();
                let preconditioner = DiagonalPreconditioner::from_diagonal(diagonal);
                let setup_ms = start.elapsed().as_secs_f64() * 1e3;
                let start = Instant::now();
                let result = gmres_preconditioned(
                    &Matrix(&system.matrix),
                    &preconditioner,
                    &system.rhs,
                    &GmresConfig {
                        max_iterations: 400,
                        restart: 80,
                        tolerance: 1e-8,
                        ..GmresConfig::<f64>::default()
                    },
                );
                let solve_ms = start.elapsed().as_secs_f64() * 1e3;
                let true_residual = relative(&system.matrix.matvec(&result.x), &system.rhs);
                let actual = compute_scattered_field_checked(
                    &points,
                    &mesh.elements,
                    &mesh.nodes,
                    &result.x,
                    None,
                    &params,
                    BasisOrder::Constant,
                )?;
                let reference_values = reference.map(|c| {
                    points
                        .iter()
                        .map(|point| c * j0(ka * point.iter().map(|x| x * x).sum::<f64>().sqrt()))
                        .collect::<Vec<_>>()
                });
                let field_error = reference_values.as_ref().map(|r| relative(&actual, r));
                let absolute_error = reference_values.as_ref().map(|r| {
                    actual
                        .iter()
                        .zip(r)
                        .map(|(a, b)| (a - b).norm())
                        .fold(0.0, f64::max)
                });
                let mean_wall = result.x.iter().copied().sum::<Complex64>() / n as f64;
                let wall_reference = reference.map(|c| c * j0(ka));
                let wall_error = wall_reference
                    .map(|p| (mean_wall - p).norm() / p.norm().max(f64::MIN_POSITIVE));
                let absorbed = 0.5
                    * admittance.re
                    * mesh
                        .elements
                        .iter()
                        .zip(&result.x)
                        .map(|(e, p)| e.area * p.norm_sqr())
                        .sum::<f64>();
                let injected = -0.5
                    * mesh
                        .elements
                        .iter()
                        .zip(&result.x)
                        .map(|(e, p)| e.area * (*p * drive.conj()).re)
                        .sum::<f64>();
                let energy_scale = 0.5
                    * params.density
                    * params.speed_of_sound
                    * drive.norm_sqr()
                    * mesh.elements.iter().map(|e| e.area).sum::<f64>();
                let energy_error = (absorbed - injected).abs()
                    / (absorbed.abs() + injected.abs()).max(energy_scale);
                let analytic_trace_error = if let Some(c) = reference {
                    let trace: Vec<_> = mesh
                        .elements
                        .iter()
                        .map(|e| c * j0(ka * e.center.iter().map(|x| x * x).sum::<f64>().sqrt()))
                        .collect();
                    let velocity: Vec<_> = mesh
                        .elements
                        .iter()
                        .map(|e| {
                            let r = e.center.iter().map(|x| x * x).sum::<f64>().sqrt();
                            let normal_projection = e
                                .center
                                .iter()
                                .zip(e.normal)
                                .map(|(x, n)| x * n)
                                .sum::<f64>()
                                / r;
                            c * ka * j0p(ka * r) * normal_projection / pressure_scale
                        })
                        .collect();
                    let field = compute_scattered_field_checked(
                        &points,
                        &mesh.elements,
                        &mesh.nodes,
                        &trace,
                        Some(&velocity),
                        &params,
                        BasisOrder::Constant,
                    )?;
                    Some(relative(&field, reference_values.as_ref().unwrap()))
                } else {
                    None
                };
                let passed = !nonunique
                    && result.converged
                    && true_residual <= 1e-8
                    && wall_error.is_some_and(|e| e <= 1e-2)
                    && field_error.is_some_and(|e| e <= 1e-2)
                    && energy_error <= 1e-2;
                emit(
                    output,
                    json!({"task":"B4","case":format!("interior-robin-sphere-{n}-ka{ka}-loss{loss}"),"geometry_hash":geometry_hash(&mesh),"N":n,"kD":2.0*ka,"backend":"CPU","dtype":"c64","basis":"constant discontinuous","geometry_order":1,"domain":"interior tau=-1","entrypoint":"low-level constant Tri3 TBEM plus checked CPU Cauchy field","normal":"outward from enclosed acoustic domain","bc":"v_n=drive+Yp","drive_m_per_s":[drive.re,drive.im],"normalized_admittance":loss,"admittance":admittance.re,"burton_miller_beta":[params.burton_miller_beta_scaled(1.0).re,params.burton_miller_beta_scaled(1.0).im],"kh_summary":kh_summary(&mesh,&params),"target_distance_summary":target_distances(&mesh,&points),"setup_ms":setup_ms,"solve_ms":solve_ms,"iterations":result.iterations,"converged":result.converged,"true_residual":true_residual,"mean_wall_pressure_pa":[mean_wall.re,mean_wall.im],"analytic_wall_pressure_pa":wall_reference.map(|p|[p.re,p.im]),"wall_pressure_relative_error":wall_error,"interior_field_relative_error":field_error,"interior_field_absolute_error_pa":absolute_error,"analytic_trace_field_relative_error":analytic_trace_error,"absorbed_power_w":absorbed,"injected_power_w":injected,"energy_balance_relative_error":energy_error,"energy_scale_w":energy_scale,"continuum_undamped_nonunique":nonunique,"passed_physical_target":passed,"physical_target":1e-2,"solver_tolerance":1e-8,"reference":"radial Robin cavity: C=i*omega*rho*drive/[k*j0prime(kR)-i*omega*rho*Y*j0(kR)], p(r)=C*j0(kr)","pole_interpretation":if nonunique {"No unique forced steady-state continuum solution at undamped Neumann radial pole; finite mesh response is not a certificate that the physical pole disappeared"} else {"Fixed passive wall admittance sets physical damping; compare to the same Robin problem, no pole suppression by changing formulation"},"timing_eligible_for_promotion":false}),
                )?;
            }
        }
    }
    Ok(())
}

fn extraction_memory(output: &mut File, baseline: bool) -> anyhow::Result<()> {
    let n = 20_000;
    let system = synthetic(n);
    let matrix = if baseline {
        CsrMatrix::from_dense(&system.try_extract_near_field_matrix()?, 1e-15)
    } else {
        try_slfmm_near_field_csr(&system, 1e-15)?
    };
    let checksum = matrix.values.iter().map(|x| x.re + x.im).sum::<f64>();
    emit(
        output,
        json!({"case":if baseline {"memory-baseline"} else {"memory-candidate"},"N":n,"nnz":matrix.values.len(),"checksum":checksum,"dense_intermediate_bytes":if baseline {16usize*n*n} else {0},"vm_status":std::fs::read_to_string("/proc/self/status")?}),
    )?;
    std::hint::black_box(matrix);
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    anyhow::ensure!(
        args.len() == 3,
        "usage: cuda2_bem_b4 extraction|preconditioners|cuda OUTPUT.jsonl"
    );
    let mut output = File::create(&args[2])?;
    match args[1].as_str() {
        "extraction" => extraction(&mut output),
        "memory-baseline" => extraction_memory(&mut output, true),
        "memory-candidate" => extraction_memory(&mut output, false),
        "preconditioners" => preconditioners(&mut output),
        "formulation-study" => formulation_study(&mut output),
        "interior-study" => interior_study(&mut output),
        #[cfg(feature = "cuda")]
        "cuda" => cuda(&mut output),
        #[cfg(feature = "cuda")]
        "local-factor-reference" => local_factor_reference(&mut output),
        _ => anyhow::bail!("unknown mode or CUDA feature missing"),
    }
}
