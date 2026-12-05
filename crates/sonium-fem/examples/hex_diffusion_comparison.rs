//! Matched Q1–Q6 CSR and sum-factorized solves of unit-cube Poisson diffusion.
//!
//! Run each arm in its own process to measure peak RSS. Both arms use the
//! same basis, Gauss rule, homogeneous boundary data, RHS, and Q1 refined AMG.

use std::{
    f64::consts::PI,
    hint::black_box,
    sync::atomic::{AtomicU64, Ordering::Relaxed},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use num_complex::Complex64;
use sonium_compute::{Transpose, fem_hex::HexPartialC64};
use sonium_fem::quadrature::gauss_legendre_1d;
use sonium_solvers::{
    AmgConfig, AmgPreconditioner, CgConfig, CsrMatrix, LinearOperator, Preconditioner, try_pcg,
};

const RESIDUAL_LIMIT: f64 = 1e-10;
const ACTION_REPETITIONS: usize = 20;
const MAX_ITERATIONS: usize = 2_000;

struct Grid {
    cells: usize,
    order: usize,
}

impl Grid {
    fn width(&self) -> usize {
        self.cells * self.order + 1
    }

    fn dofs(&self) -> usize {
        self.width().pow(3)
    }

    fn elements(&self) -> impl Iterator<Item = [usize; 3]> + use<> {
        let cells = self.cells;
        (0..cells.pow(3)).map(move |element| unflatten(element, cells))
    }

    fn global(&self, element: [usize; 3], local: usize) -> usize {
        let local = unflatten(local, self.order + 1);
        let [x, y, z] = std::array::from_fn(|axis| element[axis] * self.order + local[axis]);
        x + self.width() * (y + self.width() * z)
    }

    fn constrained(&self, index: usize) -> bool {
        let width = self.width();
        unflatten(index, width)
            .iter()
            .any(|&i| i == 0 || i == width - 1)
    }

    fn cell_widths(&self) -> Vec<f64> {
        vec![1.0 / self.cells as f64; self.cells]
    }
}

fn unflatten(index: usize, width: usize) -> [usize; 3] {
    [
        index % width,
        index / width % width,
        index / (width * width),
    ]
}

struct Basis {
    weights: Vec<f64>,
    points: Vec<f64>,
    values: Vec<f64>,
    derivatives: Vec<f64>,
}

fn lobatto_nodes(order: usize) -> Vec<f64> {
    // Interior points are the zeros of the degree-p Legendre derivative.
    let interior = match order {
        1 => vec![],
        2 => vec![0.0],
        3 => vec![-1.0 / 5.0_f64.sqrt(), 1.0 / 5.0_f64.sqrt()],
        4 => vec![-(3.0_f64 / 7.0).sqrt(), 0.0, (3.0_f64 / 7.0).sqrt()],
        5 => {
            let a = ((7.0 + 2.0 * 7.0_f64.sqrt()) / 21.0).sqrt();
            let b = ((7.0 - 2.0 * 7.0_f64.sqrt()) / 21.0).sqrt();
            vec![-a, -b, b, a]
        }
        6 => {
            let a = ((15.0 + 2.0 * 15.0_f64.sqrt()) / 33.0).sqrt();
            let b = ((15.0 - 2.0 * 15.0_f64.sqrt()) / 33.0).sqrt();
            vec![-a, -b, 0.0, b, a]
        }
        _ => unreachable!("benchmark degrees are restricted to 1–6"),
    };
    std::iter::once(0.0)
        .chain(interior.into_iter().map(|x| 0.5 * (x + 1.0)))
        .chain(std::iter::once(1.0))
        .collect()
}

fn basis(order: usize, quadrature: usize) -> Basis {
    let nodes = lobatto_nodes(order);
    let node = |i: usize| nodes[i];
    let value_factor = |x: f64, i, j| (x - node(j)) / (node(i) - node(j));
    let mut table = Basis {
        weights: Vec::with_capacity(quadrature),
        points: Vec::with_capacity(quadrature),
        values: Vec::with_capacity(quadrature * (order + 1)),
        derivatives: Vec::with_capacity(quadrature * (order + 1)),
    };
    for point in gauss_legendre_1d(quadrature) {
        let x = 0.5 * (1.0 + point.xi());
        table.weights.push(0.5 * point.weight);
        table.points.push(x);
        for i in 0..=order {
            table.values.push(
                (0..=order)
                    .filter(|&j| j != i)
                    .map(|j| value_factor(x, i, j))
                    .product(),
            );
            table.derivatives.push(
                (0..=order)
                    .filter(|&k| k != i)
                    .map(|k| {
                        (0..=order)
                            .filter(|&j| j != i && j != k)
                            .map(|j| value_factor(x, i, j))
                            .product::<f64>()
                            / (node(i) - node(k))
                    })
                    .sum(),
            );
        }
    }
    table
}

struct Entry {
    column: usize,
    mass: f64,
    stiffness: f64,
}

fn axis_matrices(grid: &Grid, basis: &Basis, cell_widths: &[f64]) -> Vec<Vec<Entry>> {
    let n = grid.order + 1;
    let width = grid.width();
    let mut mass = vec![0.0; width * width];
    let mut stiffness = vec![0.0; width * width];
    for i in 0..n {
        for j in 0..n {
            let m: f64 = basis
                .weights
                .iter()
                .enumerate()
                .map(|(q, &w)| w * basis.values[q * n + i] * basis.values[q * n + j])
                .sum();
            let k: f64 = basis
                .weights
                .iter()
                .enumerate()
                .map(|(q, &w)| w * basis.derivatives[q * n + i] * basis.derivatives[q * n + j])
                .sum();
            for (element, &h) in cell_widths.iter().enumerate() {
                let offset = element * grid.order;
                let entry = (offset + i) * width + offset + j;
                mass[entry] += h * m;
                stiffness[entry] += k / h;
            }
        }
    }
    (0..width)
        .map(|row| {
            // Boundary columns are eliminated symmetrically in all three axes.
            (1..width - 1)
                .filter_map(|column| {
                    let i = row * width + column;
                    (mass[i] != 0.0 || stiffness[i] != 0.0).then_some(Entry {
                        column,
                        mass: mass[i],
                        stiffness: stiffness[i],
                    })
                })
                .collect()
        })
        .collect()
}

fn each_stiffness_entry(grid: &Grid, axis: &[Vec<Entry>], mut emit: impl FnMut(usize, usize, f64)) {
    let width = grid.width();
    for row in 0..grid.dofs() {
        if grid.constrained(row) {
            emit(row, row, 1.0);
            continue;
        }
        let [i, j, k] = unflatten(row, width);
        for z in &axis[k] {
            for y in &axis[j] {
                for x in &axis[i] {
                    let column = x.column + width * (y.column + width * z.column);
                    let value = x.stiffness * y.mass * z.mass
                        + x.mass * y.stiffness * z.mass
                        + x.mass * y.mass * z.stiffness;
                    if value != 0.0 {
                        emit(row, column, value);
                    }
                }
            }
        }
    }
}

fn assembled(grid: &Grid, axis: &[Vec<Entry>]) -> Result<CsrMatrix<Complex64>> {
    let dofs = grid.dofs();
    let mut row_ptrs = vec![0; dofs + 1];
    let mut columns = Vec::new();
    let mut values = Vec::new();
    each_stiffness_entry(grid, axis, |row, col, value| {
        row_ptrs[row + 1] += 1;
        columns.push(col);
        values.push(Complex64::from(value));
    });
    for i in 0..dofs {
        row_ptrs[i + 1] += row_ptrs[i];
    }
    Ok(CsrMatrix::try_from_raw_parts(
        dofs, dofs, row_ptrs, columns, values,
    )?)
}

fn refined_matrix(grid: &Grid) -> Result<CsrMatrix<Complex64>> {
    let fine = Grid {
        cells: grid.cells * grid.order,
        order: 1,
    };
    let nodes = lobatto_nodes(grid.order);
    let widths: Vec<_> = nodes
        .windows(2)
        .map(|edge| (edge[1] - edge[0]) / grid.cells as f64)
        .collect();
    assembled(
        &fine,
        &axis_matrices(&fine, &basis(1, 2), &widths.repeat(grid.cells)),
    )
}

fn partial(grid: &Grid, basis: Basis) -> Result<HexPartialC64> {
    let n = grid.order + 1;
    let q = basis.weights.len();
    let nodes = grid
        .elements()
        .flat_map(|element| (0..n.pow(3)).map(move |local| grid.global(element, local) as u32))
        .collect();
    let h = 1.0 / grid.cells as f64;
    let cell: Vec<_> = (0..q.pow(3))
        .map(|index| {
            let weighted_metric = unflatten(index, q)
                .iter()
                .map(|&axis| basis.weights[axis])
                .product::<f64>()
                * h;
            let d = Complex64::from(weighted_metric);
            let zero = Complex64::ZERO;
            [zero, d, d, d, zero, zero, zero]
        })
        .collect();
    let data = grid.elements().flat_map(|_| cell.iter().copied()).collect();
    let boundary = (0..grid.dofs())
        .filter(|&i| grid.constrained(i))
        .collect::<Vec<_>>();
    Ok(HexPartialC64::try_new(
        grid.dofs(),
        n,
        q,
        nodes,
        basis.values,
        basis.derivatives,
        data,
    )?
    .try_with_dirichlet(&boundary)?)
}

impl LinearOperator<Complex64> for PartialOperator {
    fn num_rows(&self) -> usize {
        self.0.dimension()
    }
    fn num_cols(&self) -> usize {
        self.0.dimension()
    }
    fn apply_into(&self, x: &[Complex64], y: &mut [Complex64]) {
        self.0
            .apply(x, y, Transpose::NoTrans)
            .expect("matching solver dimensions");
    }
    fn apply_transpose_into(&self, x: &[Complex64], y: &mut [Complex64]) {
        self.apply_into(x, y);
    }
}

struct PartialOperator(HexPartialC64);

struct TimedOp<'a> {
    inner: &'a dyn LinearOperator<Complex64>,
    ns: AtomicU64,
}

impl LinearOperator<Complex64> for TimedOp<'_> {
    fn num_rows(&self) -> usize {
        self.inner.num_rows()
    }
    fn num_cols(&self) -> usize {
        self.inner.num_cols()
    }
    fn apply_into(&self, x: &[Complex64], y: &mut [Complex64]) {
        let t0 = Instant::now();
        self.inner.apply_into(x, y);
        self.ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    }
    fn apply_transpose_into(&self, x: &[Complex64], y: &mut [Complex64]) {
        self.inner.apply_transpose_into(x, y);
    }
}

struct TimedPrecond<'a> {
    inner: &'a AmgPreconditioner<Complex64>,
    ns: AtomicU64,
}

impl Preconditioner<Complex64> for TimedPrecond<'_> {
    fn apply_into(&self, x: &[Complex64], y: &mut [Complex64]) {
        let t0 = Instant::now();
        self.inner.apply_into(x, y);
        self.ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    }
}

fn poisson_load(grid: &Grid, basis: &Basis) -> Vec<Complex64> {
    let n = grid.order + 1;
    let h = 1.0 / grid.cells as f64;
    let mut axis = vec![0.0; grid.width()];
    for element in 0..grid.cells {
        for (q, (&point, &weight)) in basis.points.iter().zip(&basis.weights).enumerate() {
            let weighted_source = h * weight * (PI * h * (element as f64 + point)).sin();
            for local in 0..n {
                axis[element * grid.order + local] += weighted_source * basis.values[q * n + local];
            }
        }
    }
    (0..grid.dofs())
        .map(|i| {
            if grid.constrained(i) {
                return Complex64::ZERO;
            }
            let [x, y, z] = unflatten(i, grid.width());
            Complex64::from(3.0 * PI.powi(2) * axis[x] * axis[y] * axis[z])
        })
        .collect()
}

fn field_error(grid: &Grid, solution: &[Complex64]) -> f64 {
    let n = grid.order + 1;
    let q = 2 * n;
    let integration = basis(grid.order, q);
    let h = 1.0 / grid.cells as f64;
    let local_nodes: Vec<_> = (0..n.pow(3)).map(|i| unflatten(i, n)).collect();
    let mut squared_error = 0.0;
    for element in grid.elements() {
        let values: Vec<_> = (0..n.pow(3))
            .map(|i| solution[grid.global(element, i)])
            .collect();
        for point in 0..q.pow(3) {
            let indices = unflatten(point, q);
            let u: Complex64 = local_nodes
                .iter()
                .zip(&values)
                .map(|(xyz, value)| {
                    value
                        * (0..3)
                            .map(|d| integration.values[indices[d] * n + xyz[d]])
                            .product::<f64>()
                })
                .sum();
            let exact = (0..3)
                .map(|d| (PI * h * (element[d] as f64 + integration.points[indices[d]])).sin())
                .product::<f64>();
            let weight = indices
                .iter()
                .map(|&i| h * integration.weights[i])
                .product::<f64>();
            squared_error += weight * (u - exact).norm_sqr();
        }
    }
    // The exact squared L2 norm of the product of three sine functions is 1/8.
    (8.0 * squared_error).sqrt()
}

fn benchmark(arm: &str, grid: Grid) -> Result<()> {
    let setup = Instant::now();
    let q = grid.order + 1;
    let trial_basis = basis(grid.order, q);
    let rhs = poisson_load(&grid, &trial_basis);
    let common_s = setup.elapsed().as_secs_f64();

    let start = Instant::now();
    let operator: Box<dyn LinearOperator<Complex64>> = match arm {
        "csr" => Box::new(assembled(
            &grid,
            &axis_matrices(&grid, &trial_basis, &grid.cell_widths()),
        )?),
        "partial" => Box::new(PartialOperator(partial(&grid, trial_basis)?)),
        _ => anyhow::bail!("operator must be csr or partial"),
    };
    let assembly_s = start.elapsed().as_secs_f64();

    let start = Instant::now();
    let lor = refined_matrix(&grid)?;
    let amg = AmgPreconditioner::try_from_csr(&lor, AmgConfig::for_backend_pcg())?;
    drop(lor);
    let preconditioner_s = start.elapsed().as_secs_f64();

    let timed_op = TimedOp {
        inner: operator.as_ref(),
        ns: AtomicU64::new(0),
    };
    let timed_amg = TimedPrecond {
        inner: &amg,
        ns: AtomicU64::new(0),
    };
    let start = Instant::now();
    #[cfg(feature = "amg-profiling")]
    let (result, coarse_profile) = sonium_solvers::profile_amg_coarse(|| {
        try_pcg(
            &timed_op,
            &timed_amg,
            &rhs,
            &CgConfig {
                tolerance: RESIDUAL_LIMIT,
                max_iterations: MAX_ITERATIONS,
                print_interval: 0,
            },
        )
    });
    #[cfg(not(feature = "amg-profiling"))]
    let result = try_pcg(
        &timed_op,
        &timed_amg,
        &rhs,
        &CgConfig {
            tolerance: RESIDUAL_LIMIT,
            max_iterations: MAX_ITERATIONS,
            print_interval: 0,
        },
    );
    let result = result?;
    let solve_s = start.elapsed().as_secs_f64();
    let operator_apply_s = Duration::from_nanos(timed_op.ns.load(Relaxed)).as_secs_f64();
    let preconditioner_apply_s = Duration::from_nanos(timed_amg.ns.load(Relaxed)).as_secs_f64();
    #[cfg(feature = "amg-profiling")]
    let coarse_solve_s: Option<f64> = Some(coarse_profile.elapsed.as_secs_f64());
    #[cfg(not(feature = "amg-profiling"))]
    let coarse_solve_s: Option<f64> = None;
    let krylov_other_s = (solve_s - operator_apply_s - preconditioner_apply_s).max(0.0);
    ensure!(
        result.converged,
        "PCG stopped at residual {}",
        result.residual
    );

    let mut output = vec![Complex64::ZERO; grid.dofs()];
    let start = Instant::now();
    for _ in 0..ACTION_REPETITIONS {
        operator.apply_into(black_box(&result.x), black_box(&mut output));
    }
    let action_s = start.elapsed().as_secs_f64() / ACTION_REPETITIONS as f64;

    output.copy_from_slice(&rhs);
    let audit_axis = axis_matrices(&grid, &basis(grid.order, q), &grid.cell_widths());
    each_stiffness_entry(&grid, &audit_axis, |row, col, value| {
        output[row] -= value * result.x[col]
    });
    let squared_norm = |values: &[Complex64]| values.iter().map(Complex64::norm_sqr).sum::<f64>();
    let residual = (squared_norm(&output) / squared_norm(&rhs)).sqrt();
    ensure!(
        residual <= RESIDUAL_LIMIT,
        "assembled reference residual {residual} exceeded the common tolerance"
    );
    let relative_l2 = field_error(&grid, &result.x);
    ensure!(
        relative_l2.is_finite(),
        "non-finite error against analytical field"
    );

    println!(
        "{}",
        serde_json::json!({
            "arm": arm,
            "elements_per_axis": grid.cells,
            "degree": grid.order,
            "quadrature_per_axis": q,
            "dofs": grid.dofs(),
            "free_dofs": (grid.width() - 2).pow(3),
            "iterations": result.iterations,
            "residual": residual,
            "field_relative_l2": relative_l2,
            "common_s": common_s,
            "assembly_s": assembly_s,
            "preconditioner_s": preconditioner_s,
            "solve_s": solve_s,
            "operator_apply_s": operator_apply_s,
            "preconditioner_apply_s": preconditioner_apply_s,
            "coarse_solve_s": coarse_solve_s,
            "krylov_other_s": krylov_other_s,
            "action_ns_per_dof": action_s * 1e9 / grid.dofs() as f64,
        })
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [arm, order, cells] = args.as_slice() else {
        anyhow::bail!(
            "usage: hex_diffusion_comparison <csr|partial> <degree 1–6> <cells per axis>"
        );
    };
    let order = order.parse::<usize>().context("parse polynomial degree")?;
    let cells = cells.parse::<usize>().context("parse cells per axis")?;
    ensure!(
        (1..=6).contains(&order) && (2..=48).contains(&cells),
        "degree must be 1–6 and cells per axis 2–48"
    );
    benchmark(arm, Grid { cells, order })
}
