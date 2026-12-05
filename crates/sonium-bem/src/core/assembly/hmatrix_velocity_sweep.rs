//! Frequency-independent quadrature moments for constant-panel exterior velocity operators.
use super::{
    HMatrix, LowRankFactors, build_velocity_cross_template, compute_matrix_entry,
    decode_dof_proxy_group,
};
use crate::core::types::{BoundaryCondition, Cluster, Element, ElementType, PhysicsParams};
use num_complex::Complex64;
use rayon::prelude::*;
use sonium_solvers::dense::DenseMatrix;
use sonium_solvers::direct::lu_factorize;

const MOMENTS: usize = 9;
struct PanelRule {
    points: Vec<([f64; 3], f64)>,
    near_distance: f64,
}
const EXTERIOR_TBEM_SIGN: f64 = 1.0;

// For s = i k and a real wall admittance, s A(s) is the integral of
// exp(s r) times a quadratic in s. Remove the centroid phase before
// expanding, so the power-series argument is bounded by the panel radius.
fn panel_moments(
    source: &Element,
    field: &Element,
    rule: &PanelRule,
    distance: f64,
    physics: &PhysicsParams,
    beta_scale: f64,
) -> [f64; MOMENTS] {
    let mut result = [0.0; MOMENTS];
    let admittance = field.boundary_condition.admittance().unwrap_or_default();
    let impedance = admittance.re * physics.speed_of_sound * physics.density;
    let dot = |x: [f64; 3], y: [f64; 3]| x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
    let normal_dot = dot(source.normal, field.normal);
    for &(point, weight) in &rule.points {
        let delta = std::array::from_fn(|a| point[a] - source.center[a]);
        let r = dot(delta, delta).sqrt();
        let inv_r = r.recip();
        let ny = dot(delta, field.normal) * inv_r;
        let nx = -dot(delta, source.normal) * inv_r;
        let mixed = 3.0 * nx * ny + normal_dot;
        let p0 = -beta_scale * mixed * inv_r * inv_r;
        let p1 = (-ny + beta_scale * mixed - impedance * beta_scale * nx) * inv_r;
        let p2 = ny - beta_scale * nx * ny - impedance + impedance * beta_scale * nx;
        let mut m = weight * inv_r * EXTERIOR_TBEM_SIGN / (4.0 * std::f64::consts::PI);
        let mut previous = 0.0;
        let mut previous2 = 0.0;
        for (i, coefficient) in result.iter_mut().enumerate() {
            *coefficient += p0 * m + p1 * previous + p2 * previous2;
            previous2 = previous;
            previous = m;
            m *= (r - distance) / (i + 1) as f64;
        }
    }
    result
}

struct SampledTile {
    samples: Vec<[f64; MOMENTS]>,
    distances: Vec<f64>,
    near_entries: Vec<(usize, usize, usize)>,
}

impl SampledTile {
    fn new(
        rows: &[usize],
        columns: &[usize],
        elements: &[Element],
        rules: &[PanelRule],
        physics: &PhysicsParams,
        beta_scale: f64,
    ) -> Self {
        let mut distances = Vec::with_capacity(rows.len() * columns.len());
        let mut near_entries = Vec::new();
        let mut samples = Vec::with_capacity(rows.len() * columns.len());
        for &row in rows {
            for &col in columns {
                let distance = elements[row]
                    .center
                    .iter()
                    .zip(elements[col].center)
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let offset = distances.len();
                let near = distance < rules[col].near_distance;
                if near {
                    near_entries.push((offset, row, col));
                }
                distances.push(distance);
                samples.push(if near {
                    [0.0; MOMENTS]
                } else {
                    panel_moments(
                        &elements[row],
                        &elements[col],
                        &rules[col],
                        distance,
                        physics,
                        beta_scale,
                    )
                });
            }
        }
        Self {
            samples,
            distances,
            near_entries,
        }
    }

    fn evaluate(
        &self,
        out: &mut [Complex64],
        physics: &PhysicsParams,
        exact_entry: &impl Fn(usize, usize) -> Complex64,
    ) {
        let w = physics.harmonic_factor * physics.wave_number;
        let x = -w * w;
        for ((out, moments), distance) in out.iter_mut().zip(&self.samples).zip(&self.distances) {
            let [a, b, c, d, e, f, g, h, i] = *moments;
            let even = (((i * x + g) * x + e) * x + c) * x + a;
            let odd = ((h * x + f) * x + d) * x + b;
            *out = Complex64::from_polar(1.0, w * distance) * Complex64::new(odd, -even / w);
        }
        for &(offset, row, column) in &self.near_entries {
            out[offset] = exact_entry(row, column);
        }
    }
}

/// Select independent rows of a skinny ACA factor by partial-pivoted elimination.
fn selected_rows(factor: &DenseMatrix<Complex64>) -> Option<Vec<usize>> {
    let mut work = factor.clone();
    let mut permutation: Vec<_> = (0..factor.nrows()).collect();
    for column in 0..factor.ncols() {
        let best = (column..work.nrows()).max_by(|&i, &j| {
            work[[permutation[i], column]]
                .norm_sqr()
                .total_cmp(&work[[permutation[j], column]].norm_sqr())
        })?;
        permutation.swap(column, best);
        let pivot = permutation[column];
        let magnitude = work[[pivot, column]].norm();
        if !magnitude.is_finite() || magnitude == 0.0 {
            return None;
        }
        for &row in &permutation[column + 1..] {
            let scale = work[[row, column]] / work[[pivot, column]];
            for j in column + 1..work.ncols() {
                let correction = scale * work[[pivot, j]];
                work[[row, j]] -= correction;
            }
        }
    }
    permutation.truncate(factor.ncols());
    Some(permutation)
}

/// Why the geometry or budget could not support a reusable exterior operator.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum SweepPreparationError {
    /// Invalid dimensions, numerical parameters or cluster geometry.
    #[error("invalid geometry, clusters, or acoustic parameters")]
    InvalidInput,
    /// The panel does not meet the prescribed-velocity Tri3 contract.
    #[error("panel {index} has unsupported geometry, DOFs, or boundary conditions")]
    UnsupportedPanel {
        /// Index in the supplied element array.
        index: usize,
    },
    /// Maximum wavenumber times the panel radius exceeds the supported range.
    #[error("panel {index} has k*r={kr}, above 0.5")]
    PanelSize {
        /// Index in the supplied element array.
        index: usize,
        /// Dimensionless acoustic radius at the top of the band.
        kr: f64,
    },
    /// The requested allocation exceeds the caller’s budget.
    #[error("template needs {required} bytes with a budget of {budget}")]
    MemoryBudget {
        /// Estimated storage in bytes.
        required: usize,
        /// Caller-supplied byte limit.
        budget: usize,
    },
    /// Storage size arithmetic overflowed.
    #[error("template storage exceeds the addressable range")]
    SizeOverflow,
    /// The sampled cross has insufficient independent pivots.
    #[error("cross interpolation could not select independent rows and columns")]
    CrossInterpolation,
}

/// Reusable integrated H-matrix for a band of exterior prescribed-velocity solves.
///
/// Surface geometry and real, frequency-independent wall admittances are fixed.
/// Self and neighbouring panels use the ordinary stabilized TBEM integration at
/// each frequency. Far interactions use panel moments and cross interpolation.
pub struct PreparedExteriorVelocitySweep {
    elements: Vec<Element>,
    nodes: Vec<[f64; 3]>,
    maximum: PhysicsParams,
    beta_scale: f64,
    operator: HMatrix,
    dense: Vec<SampledTile>,
    crosses: Vec<(Vec<usize>, SampledTile, SampledTile)>,
    storage_bytes: usize,
}

impl PreparedExteriorVelocitySweep {
    /// Prepare a sweep on constant Tri3 panels with contiguous, element-order DOFs.
    /// Returns `None` when the input, acoustic panel size, memory allowance, or
    /// numerical rank prevents use of this representation.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        elements: &[Element],
        nodes: &[[f64; 3]],
        clusters: &[Cluster],
        maximum: &PhysicsParams,
        tolerance: f64,
        beta_scale: f64,
        budget_bytes: usize,
    ) -> Option<Self> {
        Self::prepare(
            elements,
            nodes,
            clusters,
            maximum,
            tolerance,
            beta_scale,
            budget_bytes,
        )
        .ok()
    }

    /// Prepare a band or report its first failed admission condition.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        elements: &[Element],
        nodes: &[[f64; 3]],
        clusters: &[Cluster],
        maximum: &PhysicsParams,
        tolerance: f64,
        beta_scale: f64,
        budget_bytes: usize,
    ) -> Result<Self, SweepPreparationError> {
        if elements.is_empty()
            || clusters.is_empty()
            || maximum.validate().is_err()
            || maximum.tau != 1.0
            || !beta_scale.is_finite()
            || !(0.0..=1.0).contains(&tolerance)
            || tolerance == 0.0
            || nodes.iter().flatten().any(|x| !x.is_finite())
            || clusters.iter().any(|c| {
                c.element_indices.iter().any(|&i| i >= elements.len())
                    || c.near_clusters
                        .iter()
                        .chain(&c.far_clusters)
                        .any(|&i| i >= clusters.len())
            })
        {
            return Err(SweepPreparationError::InvalidInput);
        }
        for (i, e) in elements.iter().enumerate() {
            if e.property.is_evaluation()
                || decode_dof_proxy_group(e.group).is_some()
                || e.element_type != ElementType::Tri3
                || e.dof_addresses.as_slice() != [i]
                || e.connectivity.len() != 3
                || !e.area.is_finite()
                || e.area <= 0.0
                || e.center.iter().chain(&e.normal).any(|x| !x.is_finite())
                || !matches!(
                    &e.boundary_condition,
                    BoundaryCondition::Velocity(_)
                        | BoundaryCondition::VelocityWithAdmittance { .. }
                )
                || e.boundary_condition
                    .admittance()
                    .is_some_and(|y| !y.re.is_finite() || y.im != 0.0)
            {
                return Err(SweepPreparationError::UnsupportedPanel { index: i });
            }
            for &node in &e.connectivity {
                let point = nodes.get(node).ok_or(SweepPreparationError::InvalidInput)?;
                let radius = point
                    .iter()
                    .zip(e.center)
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f64>()
                    .sqrt();
                let kr = maximum.wave_number * radius;
                if kr > 0.5 {
                    return Err(SweepPreparationError::PanelSize { index: i, kr });
                }
            }
        }
        // Bound the initial template and the persistent cross samples before allocating them.
        let n = elements.len();
        let required = n
            .checked_mul(n)
            .and_then(|entries| entries.checked_mul(std::mem::size_of::<Complex64>()))
            .ok_or(SweepPreparationError::SizeOverflow)?;
        if required > budget_bytes {
            return Err(SweepPreparationError::MemoryBudget {
                required,
                budget: budget_bytes,
            });
        }
        let mut operator = build_velocity_cross_template(
            elements,
            nodes,
            clusters,
            maximum,
            tolerance.min(1e-8),
            n / 4 + 1,
            EXTERIOR_TBEM_SIGN,
            beta_scale,
        );
        let storage_bytes = operator
            .memory_bytes
            .checked_mul(8)
            .ok_or(SweepPreparationError::SizeOverflow)?;
        if storage_bytes > budget_bytes {
            return Err(SweepPreparationError::MemoryBudget {
                required: storage_bytes,
                budget: budget_bytes,
            });
        }
        let rule = crate::core::integration::gauss::triangle_quadrature(4);
        let panel_rules: Vec<PanelRule> = elements
            .iter()
            .map(|e| {
                let x = nodes[e.connectivity[0]];
                let y = nodes[e.connectivity[1]];
                let z = nodes[e.connectivity[2]];
                let radius = [x, y, z]
                    .iter()
                    .map(|vertex| {
                        vertex
                            .iter()
                            .zip(e.center)
                            .map(|(a, b)| (a - b).powi(2))
                            .sum::<f64>()
                            .sqrt()
                    })
                    .fold(0.0_f64, f64::max);
                let points = rule
                    .iter()
                    .map(|&(u, v, w)| {
                        (
                            std::array::from_fn(|d| x[d] + u * (y[d] - x[d]) + v * (z[d] - x[d])),
                            2.0 * e.area * w,
                        )
                    })
                    .collect();
                PanelRule {
                    points,
                    near_distance: (4.0 * e.area.sqrt()).max(2.0 * radius),
                }
            })
            .collect();
        let ids = &operator.cluster_dof_indices;
        let sample = |rows: &[usize], cols: &[usize]| {
            SampledTile::new(rows, cols, elements, &panel_rules, maximum, beta_scale)
        };
        let dense: Vec<_> = operator
            .dense_blocks
            .par_iter()
            .map(|b| sample(&ids[b.source_cluster], &ids[b.field_cluster]))
            .collect();
        let crosses: Option<Vec<_>> = operator
            .low_rank_blocks
            .par_iter()
            .map(|b| {
                let LowRankFactors::F64 { u, v } = &b.factors else {
                    return None;
                };
                let row_ids = &ids[b.source_cluster];
                let col_ids = &ids[b.field_cluster];
                let row_pivots = selected_rows(u)?;
                let col_pivots: Vec<_> = selected_rows(v)?.iter().map(|&i| col_ids[i]).collect();
                let pivots: Vec<_> = row_pivots.iter().map(|&i| row_ids[i]).collect();
                Some((
                    row_pivots,
                    sample(row_ids, &col_pivots),
                    sample(&pivots, col_ids),
                ))
            })
            .collect();

        operator.build_stats = None;
        Ok(Self {
            elements: elements.to_vec(),
            nodes: nodes.to_vec(),
            maximum: maximum.clone(),
            beta_scale,
            operator,
            dense,
            crosses: crosses.ok_or(SweepPreparationError::CrossInterpolation)?,
            storage_bytes,
        })
    }

    /// Conservative combined memory allowance for the reusable geometry and operator.
    pub fn storage_bytes(&self) -> usize {
        self.storage_bytes
    }

    /// Refresh the integrated coefficients for a frequency in the prepared medium.
    /// Returns `None` for an unsupported frequency or a singular cross interpolation.
    pub fn matrix_at(&mut self, physics: &PhysicsParams) -> Option<&HMatrix> {
        if physics.validate().is_err()
            || physics.frequency > self.maximum.frequency
            || physics.tau != self.maximum.tau
            || physics.harmonic_factor != self.maximum.harmonic_factor
            || physics.speed_of_sound != self.maximum.speed_of_sound
            || physics.density != self.maximum.density
        {
            return None;
        }
        let elements = &self.elements;
        let nodes = &self.nodes;
        let operator = &mut self.operator;
        let gamma = Complex64::from(physics.gamma());
        let tau = Complex64::from(physics.tau);
        let beta = physics.burton_miller_beta_scaled(self.beta_scale);
        let exact_entry = |row: usize, column: usize| {
            compute_matrix_entry(
                row,
                column,
                &elements[row],
                &elements[column],
                nodes,
                physics,
                gamma,
                tau,
                beta,
                EXTERIOR_TBEM_SIGN,
            )
        };
        let fill = |tile: &SampledTile, entries: &mut [Complex64]| {
            tile.evaluate(entries, physics, &exact_entry)
        };
        operator
            .dense_blocks
            .par_iter_mut()
            .zip(&self.dense)
            .for_each(|(block, tile)| fill(tile, block.matrix.as_mut_slice()));
        operator
            .low_rank_blocks
            .par_iter_mut()
            .zip(&self.crosses)
            .try_for_each(|(block, (rows, c, r))| {
                let LowRankFactors::F64 { u, v } = &mut block.factors else {
                    return Err(());
                };
                if block.rank == 0 {
                    return Ok(());
                }
                fill(c, u.as_mut_slice());
                let mut cross = DenseMatrix::zeros(block.rank, block.rank);
                for (i, &row) in rows.iter().enumerate() {
                    cross.row_mut(i).copy_from_slice(u.row(row));
                }
                let factor = lu_factorize(&cross).map_err(|_| ())?;
                let mut rhs = vec![Complex64::default(); block.rank];
                for i in 0..u.nrows() {
                    rhs.copy_from_slice(u.row(i));
                    factor
                        .solve_transpose_into(&rhs, u.row_mut(i))
                        .map_err(|_| ())?;
                }
                let mut sampled_rows = vec![Complex64::default(); r.samples.len()];
                fill(r, &mut sampled_rows);
                let n = v.nrows();
                for i in 0..n {
                    for j in 0..v.ncols() {
                        v[[i, j]] = sampled_rows[j * n + i];
                    }
                }
                Ok::<_, ()>(())
            })
            .ok()?;
        Some(operator)
    }
}
