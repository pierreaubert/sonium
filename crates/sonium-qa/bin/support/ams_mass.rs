//! Sparse nonlocal AMS shell mass assembly and constrained acceleration solves.
//!
//! Implements the four-corner DMELC branch of SMS_BUILD_MAT_2, including
//! native-node selection and inactive material/element filtering. Scalar
//! coupling is repeated for three translational axes; rotational mass remains
//! separate. Case-specific mass increments, contact couplings, rigid ties, and
//! source PCG stopping rules still belong to the full AMS integration driver.

// Rust guideline compliant 2026-10-09
use serde::Deserialize;
use sonium_solvers::{
    iterative::{CgConfig, try_pcg},
    preconditioners::DiagonalPreconditioner,
    sparse::CsrMatrix,
};
use std::collections::BTreeMap;

type Fields = BTreeMap<i64, [f64; 3]>;

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct Quad {
    pub(crate) nodes: [i64; 4],
    pub(crate) increment: f64,
    pub(crate) enabled: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct Coupling {
    pub(crate) nodes: [i64; 2],
    pub(crate) increment: f64,
}

#[derive(Debug, Clone)]
pub(crate) struct Mass {
    rows: BTreeMap<i64, BTreeMap<i64, f64>>,
    indexed: Indexed,
}

/// Immutable compact traversal of the same checked, ordered physical rows.
#[derive(Debug, Clone)]
struct Indexed {
    ids: Vec<i64>,
    offsets: Vec<usize>,
    columns: Vec<usize>,
    values: Vec<f64>,
    diagonal: Vec<f64>,
}
impl Indexed {
    fn from_rows(rows: &BTreeMap<i64, BTreeMap<i64, f64>>) -> Self {
        let ids: Vec<_> = rows.keys().copied().collect();
        let indices: BTreeMap<_, _> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        let capacity = rows.values().map(BTreeMap::len).sum();
        let mut offsets = Vec::with_capacity(ids.len() + 1);
        let mut columns = Vec::with_capacity(capacity);
        let mut values = Vec::with_capacity(capacity);
        let mut diagonal = Vec::with_capacity(ids.len());
        offsets.push(0);
        for (&id, row) in rows {
            diagonal.push(row[&id]);
            for (&column, &value) in row {
                columns.push(indices[&column]);
                values.push(value);
            }
            offsets.push(values.len());
        }
        Self {
            ids,
            offsets,
            columns,
            values,
            diagonal,
        }
    }
}

#[derive(Debug)]
pub(crate) struct Solution {
    pub(crate) acceleration: Fields,
    pub(crate) reaction: Fields,
    pub(crate) relative_free_residual: f64,
    pub(crate) iterations: usize,
}

impl Mass {
    /// Assembles physical nodal mass plus source four-corner AMS increments.
    ///
    /// Each selected pair receives -THIRD*HALF*DMELC. The diagonal is the
    /// physical mass minus all off-diagonal entries, preserving rigid motion.
    /// This is nonlocal inertia; replacing it by its diagonal changes dynamics.
    ///
    /// # Errors
    /// Rejects inconsistent node fields, invalid masses/increments, or overflow.
    pub(crate) fn from_quads(
        physical: &BTreeMap<i64, f64>,
        native: &BTreeMap<i64, bool>,
        quads: &[Quad],
    ) -> Result<Self, String> {
        Self::from_quads_and_couplings(physical, native, quads, &[])
    }

    /// Adds symmetric positive contact inertia to the shell mass operator.
    ///
    /// Couplings are undirected; each is supplied once. Their diagonal
    /// contributions follow SMS_BUILD_DIAG's negative off-diagonal row sum.
    /// Runtime contact detection and coefficient evolution are caller-owned.
    ///
    /// # Errors
    /// Rejects invalid shell data, unknown/identical endpoints, or invalid weights.
    pub(crate) fn from_quads_and_couplings(
        physical: &BTreeMap<i64, f64>,
        native: &BTreeMap<i64, bool>,
        quads: &[Quad],
        couplings: &[Coupling],
    ) -> Result<Self, String> {
        if physical.is_empty()
            || physical.keys().ne(native.keys())
            || physical.values().any(|&m| !m.is_finite() || m <= 0.)
        {
            return Err("invalid AMS physical masses/native selection".into());
        }
        let mut rows: BTreeMap<i64, BTreeMap<i64, f64>> =
            physical.keys().map(|&id| (id, BTreeMap::new())).collect();
        for quad in quads {
            if !quad.increment.is_finite()
                || quad.increment < 0.
                || quad.nodes.iter().any(|n| !physical.contains_key(n))
            {
                return Err("invalid AMS shell increment/connectivity".into());
            }
            let half = if quad.enabled {
                0.5 * quad.increment
            } else {
                0.
            };
            let off = -(1. / 3.) * half;
            // Zero entries are removed below. Avoid allocating their row
            // structure while retaining validation and nonzero addition order.
            if off == 0. {
                continue;
            }
            for &i in &quad.nodes {
                for &j in &quad.nodes {
                    if i != j && (native[&i] || native[&j]) {
                        *rows
                            .get_mut(&i)
                            .ok_or("unknown AMS row")?
                            .entry(j)
                            .or_default() += off;
                    }
                }
            }
        }
        for coupling in couplings {
            let [i, j] = coupling.nodes;
            if i == j
                || !physical.contains_key(&i)
                || !physical.contains_key(&j)
                || !coupling.increment.is_finite()
                || coupling.increment < 0.
            {
                return Err("invalid AMS contact inertia coupling".into());
            }
            if coupling.increment == 0. {
                continue;
            }
            *rows
                .get_mut(&i)
                .ok_or("unknown AMS endpoint")?
                .entry(j)
                .or_default() -= coupling.increment;
            *rows
                .get_mut(&j)
                .ok_or("unknown AMS endpoint")?
                .entry(i)
                .or_default() -= coupling.increment;
        }
        for (&id, row) in &mut rows {
            row.retain(|_, value| *value != 0.);
            // SMS_BUILD_DIAG subtracts the row entries before adding MS.
            let mut diagonal = 0.;
            for value in row.values() {
                diagonal -= value;
            }
            diagonal += physical[&id];
            row.insert(id, diagonal);
            if row.values().any(|v| !v.is_finite()) {
                return Err("overflowing AMS mass assembly".into());
            }
        }
        let indexed = Indexed::from_rows(&rows);
        Ok(Self { rows, indexed })
    }

    /// Returns immutable assembled rows for source-matrix inspection.
    pub(crate) fn rows(&self) -> &BTreeMap<i64, BTreeMap<i64, f64>> {
        &self.rows
    }

    /// Applies the coupled mass matrix to three-component nodal fields.
    ///
    /// # Errors
    /// Rejects missing or nonfinite fields and overflowing products.
    pub(crate) fn apply(&self, x: &Fields) -> Result<Fields, String> {
        if self.rows.keys().ne(x.keys()) || x.values().flatten().any(|v| !v.is_finite()) {
            return Err("invalid AMS vector field".into());
        }
        // Input keys have the identical checked order as the immutable index.
        let input: Vec<_> = x.values().copied().collect();
        let mut y = Fields::new();
        for (i, &id) in self.indexed.ids.iter().enumerate() {
            let mut value = input[i].map(|v| self.indexed.diagonal[i] * v);
            // SMS_MAV_LT starts with the diagonal, then visits off-diagonals.
            for entry in self.indexed.offsets[i]..self.indexed.offsets[i + 1] {
                let j = self.indexed.columns[entry];
                if j != i {
                    let a = self.indexed.values[entry];
                    for (result, v) in value.iter_mut().zip(input[j]) {
                        *result += a * v;
                    }
                }
            }
            if value.iter().any(|v| !v.is_finite()) {
                return Err("overflowing AMS matrix product".into());
            }
            y.insert(id, value);
        }
        Ok(y)
    }

    /// Solves coupled translational accelerations with per-axis prescribed values.
    ///
    /// Symmetric elimination retains off-diagonal inertia in free-node forcing.
    /// All axes share one Jacobi-PCG solve. The independent free residual is
    /// checked against the original matrix; constrained reactions remain explicit.
    ///
    /// # Errors
    /// Rejects invalid fields/constraints/tolerance or a nonconverged solve.
    pub(crate) fn solve(
        &self,
        force: &Fields,
        prescribed: &BTreeMap<i64, [Option<f64>; 3]>,
        tolerance: f64,
    ) -> Result<Solution, String> {
        if self.rows.keys().ne(force.keys())
            || force.values().flatten().any(|v| !v.is_finite())
            || prescribed.iter().any(|(n, v)| {
                !self.rows.contains_key(n) || v.iter().flatten().any(|a| !a.is_finite())
            })
            || !tolerance.is_finite()
            || tolerance <= 0.
            || tolerance >= 1.
        {
            return Err("invalid AMS solve input".into());
        }
        let fixed: Vec<_> = self
            .indexed
            .ids
            .iter()
            .map(|n| prescribed.get(n).copied().unwrap_or([None; 3]))
            .collect();
        let force_values: Vec<_> = force.values().copied().collect();
        let dimension = 3 * self.rows.len();
        let mut rhs = vec![0.; dimension];
        // Both node maps are ordered, so each eliminated row already has
        // unique ascending column indices. Preserve those exact values/order
        // directly instead of sorting/coalescing triplets at every force epoch.
        let capacity = 3 * self.indexed.values.len();
        let mut row_ptrs = Vec::with_capacity(dimension + 1);
        let mut columns = Vec::with_capacity(capacity);
        let mut values = Vec::with_capacity(capacity);
        row_ptrs.push(0);
        for row in 0..self.indexed.ids.len() {
            for axis in 0..3 {
                let i = 3 * row + axis;
                if let Some(a) = fixed[row][axis] {
                    rhs[i] = a;
                    columns.push(i);
                    values.push(1.);
                } else {
                    rhs[i] = force_values[row][axis];
                    for entry in self.indexed.offsets[row]..self.indexed.offsets[row + 1] {
                        let m = self.indexed.columns[entry];
                        let mass = self.indexed.values[entry];
                        if let Some(a) = fixed[m][axis] {
                            rhs[i] -= mass * a;
                        } else {
                            columns.push(3 * m + axis);
                            values.push(mass);
                        }
                    }
                }
                row_ptrs.push(values.len());
            }
        }
        let matrix = CsrMatrix::try_from_raw_parts(dimension, dimension, row_ptrs, columns, values)
            .map_err(|e| e.to_string())?;
        let preconditioner =
            DiagonalPreconditioner::try_from_csr(&matrix).map_err(|e| e.to_string())?;
        let solution = try_pcg(
            &matrix,
            &preconditioner,
            &rhs,
            &CgConfig {
                max_iterations: dimension.max(1),
                tolerance,
                print_interval: 0,
            },
        )
        .map_err(|e| e.to_string())?;
        if !solution.converged {
            return Err(format!(
                "AMS coupled solve did not converge: status {:?},residual {},estimated {},iterations {}",
                solution.status,
                solution.residual,
                solution.estimated_residual,
                solution.iterations
            ));
        }
        let acceleration: Fields = self
            .indexed
            .ids
            .iter()
            .enumerate()
            .map(|(i, &n)| {
                (
                    n,
                    std::array::from_fn(|axis| fixed[i][axis].unwrap_or(solution.x[3 * i + axis])),
                )
            })
            .collect();
        let mut reaction = self.apply(&acceleration)?;
        let mut residual = 0_f64;
        let mut scale = 0_f64;
        for (i, value) in reaction.values_mut().enumerate() {
            for (axis, r) in value.iter_mut().enumerate() {
                *r -= force_values[i][axis];
                if fixed[i][axis].is_none() {
                    residual = residual.hypot(*r);
                    scale = scale.hypot(rhs[3 * i + axis]);
                }
            }
        }
        let relative_free_residual = residual / scale.max(f64::MIN_POSITIVE);
        if !relative_free_residual.is_finite() || relative_free_residual > 10. * tolerance {
            return Err("AMS independently checked free residual failed".into());
        }
        Ok(Solution {
            acceleration,
            reaction,
            relative_free_residual,
            iterations: solution.iterations,
        })
    }
}
