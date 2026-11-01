//! Coupled Poisson/drift-diffusion driver (Gummel and
//! full-Newton iteration).
//!
//! This is the device solver that
//! [`assemble_scharfetter_gummel_transport`] deliberately did not
//! claim to be: given a P1 triangle/tetrahedron mesh, per-node
//! doping, and ohmic contacts, it solves the steady coupled
//! system
//!
//! ```text
//! -div(eps grad psi) = q (p - n + N_D - N_A)          (Poisson)
//!  div(Gamma_n)      = -R_SRH                          (electrons)
//!  div(Gamma_p)      = -R_SRH                          (holes)
//!  Gamma_c = -D_c (grad c + s_c c grad psi / Vt)       (SG flux)
//! ```
//!
//! with a choice of two coupling strategies
//! ([`CouplingStrategy`]). The default is Gummel's decoupled
//! iteration, the same outer loop every TCAD code uses as its
//! workhorse nonlinear solver:
//!
//! 1. Poisson: with the quasi-Fermi potentials
//!    `phi_n = psi - Vt ln(n / n_i)`,
//!    `phi_p = psi + Vt ln(p / n_i)` frozen, Newton's method on
//!    the nonlinear Poisson-Boltzmann residual, with the
//!    potential update limited per step. Freezing the
//!    quasi-Fermi levels -- instead of the densities -- is what
//!    makes Gummel's loop converge: densities respond
//!    exponentially to `psi`, quasi-Fermi levels do not.
//! 2. Continuity: with `psi` frozen, each carrier solves one
//!    linear Scharfetter-Gummel system (SRH recombination
//!    linearized against the frozen partner density). The
//!    system is solved in Slotboom-scaled variables
//!    `c_i = s_i u_i`, `s_i = exp(-s_c psi_i / Vt)`, so the
//!    exponential dynamic range of the raw SG matrix never
//!    reaches the linear solver. Continuity runs last in each
//!    sweep so terminal currents extracted from the final
//!    densities stay conservative to linear-solver accuracy.
//!
//! The Newton strategy warm-starts each bias stage with
//! relaxed Gummel sweeps, then iterates the fully coupled
//! `(psi, phi_n, phi_p)` system with analytic Jacobians
//! (Bernoulli-derivative SG potential coupling, exact SRH
//! derivatives), step limiting, backtracking on the scaled
//! residual merit, and a row-equilibrated direct solve
//! (Poisson and Slotboom-continuity rows differ by ~24 orders
//! of magnitude). Its acceptance criteria are identical, and
//! its edge-assembled operators are cross-checked in tests
//! against the assembled-SG residual path.
//!
//! Contact voltages are reached by continuation (bias ramping
//! with adaptive substeps), starting from the charge-neutral
//! equilibrium guess or from a caller-supplied previous
//! solution.
//!
//! Convergence is certified, never assumed (the crate's house
//! convention after the 2026-10-31 solver audit): a solution is
//! returned only when the recomputed scaled Poisson and
//! continuity residuals and the last potential update are all
//! within tolerance. Otherwise the typed
//! [`DriftDiffusionError::NotConverged`] carries the final
//! residuals so callers can tighten the mesh or the bias steps
//! instead of plotting a non-solution.
//!
//! Scope, deliberately narrow: steady state, Boltzmann
//! statistics, complete ionization, constant (field-independent)
//! mobilities, midgap SRH recombination (`n_1 = p_1 = n_i`),
//! ohmic contacts only, direct linear solves. No Fermi-Dirac
//! statistics, no impact ionization, no tunneling, no transient
//! or AC analysis -- a certified 2D/3D steady device solver,
//! not a commercial TCAD replacement.
//!
//! Qualified accuracy envelope (pn-diode tests below): forward
//! I-V matches the analytic short-base Shockley law to ~1%
//! and converges under mesh refinement. Reverse and
//! near-equilibrium currents are intrinsically ill-conditioned
//! in f64: the majority-carrier contact flux is a ~1e-13
//! relative difference of near-equilibrium exchange fluxes, so
//! extracted reverse saturation currents carry percent-to-
//! ten-percent noise under either strategy (the certified
//! equation residuals are unaffected). Treat small reverse
//! currents as order-of-magnitude, not as 1% quantities.

use std::collections::HashMap;

use sonium_solvers::CsrMatrix;

use crate::basis::PolynomialDegree;
use crate::forms::WeightedLaplacianForm;
use crate::mesh::{ElementType, Mesh};
use crate::spaces::{FunctionSpace, H1Space};

use super::materials::{
    CarrierKind, CarrierMaterial, ELEMENTARY_CHARGE, VACUUM_PERMITTIVITY, thermal_voltage,
};
use super::scharfetter_gummel::assemble_scharfetter_gummel_transport;

/// One ohmic contact: a set of mesh nodes held at `voltage`.
///
/// At a contact node the driver imposes charge neutrality plus
/// mass action (`n p = n_i^2`), which fixes both carrier
/// densities from the local net doping, and
/// `psi = voltage + Vt asinh((N_D - N_A) / (2 n_i))`.
#[derive(Debug, Clone, PartialEq)]
pub struct OhmicContact {
    pub nodes: Vec<usize>,
    pub voltage: f64,
}

/// A steady drift-diffusion problem definition.
///
/// All densities are volumetric (`m^-3`), mesh coordinates are
/// meters, mobilities are `m^2 / (V s)`, lifetimes are seconds.
/// Two-dimensional meshes are treated as unit-depth (1 m)
/// devices: currents come out per meter of device depth.
#[derive(Debug, Clone, PartialEq)]
pub struct DriftDiffusionProblem {
    pub electrons: CarrierMaterial,
    pub holes: CarrierMaterial,
    /// Intrinsic carrier density `n_i` (`m^-3`).
    pub intrinsic_density: f64,
    /// Relative permittivity of the semiconductor.
    pub relative_permittivity: f64,
    /// Net ionized doping `N_D - N_A` (`m^-3`), one per node.
    pub net_doping: Vec<f64>,
    pub contacts: Vec<OhmicContact>,
}

/// Nonlinear coupling strategy for [`solve_drift_diffusion`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CouplingStrategy {
    /// Gummel's decoupled iteration (Poisson, then electron and
    /// hole continuity, per sweep). The robust workhorse:
    /// linear convergence over a wide basin, which is why it is
    /// the default and why bias continuation uses it well.
    #[default]
    Gummel,
    /// Full Newton on the coupled `(psi, phi_n, phi_p)` system
    /// (quasi-Fermi potentials as unknowns, analytic
    /// Scharfetter-Gummel Jacobians), warm-started per bias
    /// stage by relaxed Gummel sweeps -- the standard TCAD
    /// pairing. Quadratic tail convergence on coupled modes
    /// Gummel converges only linearly, at roughly triple the
    /// per-iteration linear-algebra cost. It does not change
    /// the conditioning of extracted small currents (see the
    /// module-level accuracy envelope).
    Newton,
}

/// Iteration controls for [`solve_drift_diffusion`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriftDiffusionConfig {
    /// Coupling strategy; see [`CouplingStrategy`].
    pub strategy: CouplingStrategy,
    /// Maximum nonlinear iterations per bias stage (Gummel
    /// sweeps, or Gummel pre-sweeps plus Newton iterations
    /// under the Newton strategy).
    pub max_iterations: usize,
    /// Convergence threshold for the largest potential update
    /// over one sweep, in volts.
    pub potential_tolerance: f64,
    /// Convergence threshold for the scaled equation residuals
    /// (dimensionless; see [`DriftDiffusionSolution`]).
    pub residual_tolerance: f64,
    /// Largest contact-voltage change attempted per bias stage
    /// before adaptive substepping takes over, in volts.
    pub max_bias_step: f64,
    /// Maximum inner Newton iterations for each Poisson solve.
    pub poisson_inner_iterations: usize,
    /// Largest potential update allowed in one inner Poisson
    /// Newton step, in units of the thermal voltage. Limiting
    /// the step is essential far from equilibrium: the
    /// Boltzmann exponentials turn an unlimited Newton step
    /// into overflow.
    pub max_potential_update_vt: f64,
}

impl Default for DriftDiffusionConfig {
    fn default() -> Self {
        Self {
            strategy: CouplingStrategy::default(),
            max_iterations: 100,
            potential_tolerance: 1.0e-9,
            residual_tolerance: 1.0e-8,
            max_bias_step: 0.05,
            poisson_inner_iterations: 12,
            max_potential_update_vt: 10.0,
        }
    }
}

/// A certified steady drift-diffusion solution.
///
/// The three residuals are the largest scaled equation
/// residuals over free (non-contact) nodes, recomputed from the
/// returned fields with freshly assembled operators -- not
/// solver-internal estimates:
///
/// * Poisson row `i` is scaled by
///   `Vt * sum_j |K_ij| + q m_i (n(i) + p(i) + |C(i)| + n_i)`,
/// * continuity row `i` is evaluated in Slotboom scaling
///   (`S^-1 (L c + m R)`) and scaled by the sum of its absolute
///   terms (row skipped if that is 0),
///
/// with `m_i` the lumped nodal volume and `C = N_D - N_A`.
#[derive(Debug, Clone, PartialEq)]
pub struct DriftDiffusionSolution {
    /// Electrostatic potential `psi` per node, volts.
    pub potential: Vec<f64>,
    /// Electron density per node, `m^-3`.
    pub electron_density: Vec<f64>,
    /// Hole density per node, `m^-3`.
    pub hole_density: Vec<f64>,
    /// Contact voltages this solution was computed at; used as
    /// the continuation start when passed back as `initial`.
    pub contact_voltages: Vec<f64>,
    /// Electrical current flowing *into* the device at each
    /// contact, amperes (per meter of depth for 2D meshes).
    /// Sums to zero over contacts by discrete conservation.
    pub contact_currents: Vec<f64>,
    /// Total Gummel sweeps across all bias stages.
    pub iterations: usize,
    /// Number of accepted bias-continuation stages.
    pub bias_stages: usize,
    /// Largest potential update in the final sweep, volts.
    pub potential_update: f64,
    pub poisson_residual: f64,
    pub electron_residual: f64,
    pub hole_residual: f64,
}

/// Typed failure of the drift-diffusion driver.
#[derive(Debug, Clone, PartialEq)]
pub enum DriftDiffusionError {
    /// A per-node input does not have one entry per mesh node.
    DimensionMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    /// At least one ohmic contact is required to anchor `psi`.
    NoContacts,
    /// A contact with no nodes cannot impose anything.
    EmptyContact { contact: usize },
    ContactNodeOutOfBounds {
        contact: usize,
        node: usize,
        num_nodes: usize,
    },
    /// A node may belong to at most one contact.
    DuplicateContactNode { node: usize },
    /// A scalar input is non-finite or outside its physical
    /// range; `field` names it.
    InvalidInput { field: &'static str },
    /// Scharfetter-Gummel assembly supports simplices only.
    UnsupportedElement { element: usize },
    /// The direct linear solver failed; `stage` names the
    /// equation being solved.
    LinearSolve {
        stage: &'static str,
        message: String,
    },
    /// Gummel's loop exhausted its budget. Carries the final
    /// certified residuals so the call is an honest failure,
    /// not a quietly wrong field.
    NotConverged {
        iterations: usize,
        potential_update: f64,
        poisson_residual: f64,
        electron_residual: f64,
        hole_residual: f64,
    },
    /// An iterate became non-finite; `field` names which one.
    NonFiniteSolution { field: &'static str },
}

impl std::fmt::Display for DriftDiffusionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DimensionMismatch {
                field,
                expected,
                actual,
            } => write!(f, "{field} has {actual} entries, expected {expected}"),
            Self::NoContacts => write!(f, "at least one ohmic contact is required"),
            Self::EmptyContact { contact } => write!(f, "contact {contact} has no nodes"),
            Self::ContactNodeOutOfBounds {
                contact,
                node,
                num_nodes,
            } => write!(
                f,
                "contact {contact} references node {node} outside {num_nodes} nodes"
            ),
            Self::DuplicateContactNode { node } => {
                write!(f, "node {node} belongs to more than one contact")
            }
            Self::InvalidInput { field } => {
                write!(f, "invalid drift-diffusion input: {field}")
            }
            Self::UnsupportedElement { element } => write!(
                f,
                "element {element} is not a triangle/tetrahedron; \
                 Scharfetter-Gummel transport requires simplicial P1 meshes"
            ),
            Self::LinearSolve { stage, message } => {
                write!(f, "linear solve failed during {stage}: {message}")
            }
            Self::NotConverged {
                iterations,
                potential_update,
                poisson_residual,
                electron_residual,
                hole_residual,
            } => write!(
                f,
                "Gummel iteration did not converge in {iterations} sweeps \
                 (potential update {potential_update:e} V, residuals: \
                 poisson {poisson_residual:e}, electrons {electron_residual:e}, \
                 holes {hole_residual:e})"
            ),
            Self::NonFiniteSolution { field } => {
                write!(f, "drift-diffusion iterate became non-finite: {field}")
            }
        }
    }
}

impl std::error::Error for DriftDiffusionError {}

/// Mutable iterate carried across Gummel sweeps and bias stages.
#[derive(Debug, Clone)]
struct State {
    potential: Vec<f64>,
    electrons: Vec<f64>,
    holes: Vec<f64>,
}

/// Precomputed, bias-independent operators and nodal data.
struct Operators {
    /// Poisson stiffness `eps * int grad(phi_i) . grad(phi_j)`.
    poisson: CsrMatrix<f64>,
    /// Row-sum lumped nodal volumes `m_i`.
    lumped_mass: Vec<f64>,
    /// Contact index per node, `None` for free nodes.
    contact_of_node: Vec<Option<usize>>,
    /// Geometric SG edge transmissibilities `(i, j, w_ij)`,
    /// populated only under the Newton strategy (empty under
    /// Gummel, which assembles whole operators instead).
    edges: Vec<(usize, usize, f64)>,
}

/// Largest exponent ever handed to `exp`: Boltzmann factors in a
/// sane iterate stay below `exp(+-100)`, and clamping far above
/// that turns an overflowing Newton excursion into a merely
/// wrong step that step-limiting can recover from.
const MAX_BOLTZMANN_EXPONENT: f64 = 300.0;

fn boltzmann(exp_arg: f64) -> f64 {
    exp_arg
        .clamp(-MAX_BOLTZMANN_EXPONENT, MAX_BOLTZMANN_EXPONENT)
        .exp()
}

/// Charge-neutral densities for net doping `c`: the positive
/// root of `n - p = c`, `n p = n_i^2`. The majority density is
/// formed without cancellation and the minority follows from
/// mass action; the naive `sqrt(c^2/4 + n_i^2) - |c|/2` loses
/// the minority density entirely once `|c| / n_i` exceeds
/// ~1e8, which real contacts do.
fn neutral_densities(net_doping: f64, intrinsic: f64) -> (f64, f64) {
    let root = (net_doping * net_doping + 4.0 * intrinsic * intrinsic).sqrt();
    if net_doping >= 0.0 {
        let n = 0.5 * (net_doping + root);
        (n, intrinsic * intrinsic / n)
    } else {
        let p = 0.5 * (-net_doping + root);
        (intrinsic * intrinsic / p, p)
    }
}

/// Midgap Shockley-Read-Hall recombination rate (`m^-3 s^-1`).
/// An infinite lifetime makes `R` exactly zero, which is how
/// callers select the recombination-free (short-base) regime.
fn srh_rate(n: f64, p: f64, intrinsic: f64, tau_electron: f64, tau_hole: f64) -> f64 {
    srh_rate_and_derivatives(n, p, intrinsic, tau_electron, tau_hole).0
}

fn check_all_finite(field: &'static str, values: &[f64]) -> Result<(), DriftDiffusionError> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(DriftDiffusionError::NonFiniteSolution { field })
    }
}

fn validate_problem(
    mesh: &Mesh,
    problem: &DriftDiffusionProblem,
    config: &DriftDiffusionConfig,
) -> Result<Operators, DriftDiffusionError> {
    let num_nodes = mesh.num_nodes();
    if problem.net_doping.len() != num_nodes {
        return Err(DriftDiffusionError::DimensionMismatch {
            field: "net_doping",
            expected: num_nodes,
            actual: problem.net_doping.len(),
        });
    }
    if problem.net_doping.iter().any(|v| !v.is_finite()) {
        return Err(DriftDiffusionError::InvalidInput {
            field: "net_doping",
        });
    }
    let carriers = [
        (problem.electrons, CarrierKind::Electron, "electrons"),
        (problem.holes, CarrierKind::Hole, "holes"),
    ];
    for (carrier, expected_kind, field) in carriers {
        // Lifetime may be +inf (recombination off) but not
        // NaN or non-positive; the rest must be positive finite.
        if carrier.kind != expected_kind
            || !(carrier.mobility > 0.0 && carrier.mobility.is_finite())
            || carrier.lifetime.is_nan()
            || carrier.lifetime <= 0.0
            || !(carrier.temperature > 0.0 && carrier.temperature.is_finite())
        {
            return Err(DriftDiffusionError::InvalidInput { field });
        }
    }
    if problem.electrons.temperature != problem.holes.temperature {
        return Err(DriftDiffusionError::InvalidInput {
            field: "carrier temperature mismatch",
        });
    }
    if !(problem.intrinsic_density > 0.0 && problem.intrinsic_density.is_finite()) {
        return Err(DriftDiffusionError::InvalidInput {
            field: "intrinsic_density",
        });
    }
    if !(problem.relative_permittivity >= 1.0 && problem.relative_permittivity.is_finite()) {
        return Err(DriftDiffusionError::InvalidInput {
            field: "relative_permittivity",
        });
    }
    if config.max_iterations == 0
        || config.poisson_inner_iterations == 0
        || !(config.potential_tolerance > 0.0 && config.potential_tolerance.is_finite())
        || !(config.residual_tolerance > 0.0 && config.residual_tolerance.is_finite())
        || !(config.max_bias_step > 0.0 && config.max_bias_step.is_finite())
        || !(config.max_potential_update_vt > 0.0 && config.max_potential_update_vt.is_finite())
    {
        return Err(DriftDiffusionError::InvalidInput { field: "config" });
    }
    if problem.contacts.is_empty() {
        return Err(DriftDiffusionError::NoContacts);
    }
    let mut contact_of_node = vec![None; num_nodes];
    for (contact_index, contact) in problem.contacts.iter().enumerate() {
        if contact.nodes.is_empty() {
            return Err(DriftDiffusionError::EmptyContact {
                contact: contact_index,
            });
        }
        if !contact.voltage.is_finite() {
            return Err(DriftDiffusionError::InvalidInput {
                field: "contact voltage",
            });
        }
        for &node in &contact.nodes {
            if node >= num_nodes {
                return Err(DriftDiffusionError::ContactNodeOutOfBounds {
                    contact: contact_index,
                    node,
                    num_nodes,
                });
            }
            if contact_of_node[node].replace(contact_index).is_some() {
                return Err(DriftDiffusionError::DuplicateContactNode { node });
            }
        }
    }
    for (element_index, element) in mesh.elements.iter().enumerate() {
        if !matches!(
            element.element_type,
            ElementType::Triangle | ElementType::Tetrahedron
        ) {
            return Err(DriftDiffusionError::UnsupportedElement {
                element: element_index,
            });
        }
    }
    let space = H1Space::new(PolynomialDegree::P1);
    if space.num_global_dofs(mesh) != num_nodes {
        return Err(DriftDiffusionError::InvalidInput {
            field: "P1 space must have one DOF per mesh node",
        });
    }
    let permittivity = problem.relative_permittivity * VACUUM_PERMITTIVITY;
    let poisson = crate::assembly::assemble_bilinear(
        &WeightedLaplacianForm {
            coefficient: permittivity,
        },
        &space,
        &space,
        mesh,
        crate::quadrature::required_order_for_stiffness(1),
    )
    .to_csr();
    // Row-sum lumped nodal volumes (the box-method dual
    // volumes the SG fluxes and lumped charge are paired with).
    let lumped_mass = crate::assembly::assemble_lumped_mass(mesh, PolynomialDegree::P1);
    if lumped_mass.len() != num_nodes || lumped_mass.iter().any(|m| !(m > &0.0 && m.is_finite())) {
        return Err(DriftDiffusionError::InvalidInput {
            field: "mesh nodal volumes",
        });
    }
    let edges = if config.strategy == CouplingStrategy::Newton {
        super::scharfetter_gummel::edge_transmissibilities(mesh)
    } else {
        Vec::new()
    };
    Ok(Operators {
        poisson,
        lumped_mass,
        contact_of_node,
        edges,
    })
}

/// Residual `rhs - matrix * x` with compensated (Kahan)
/// summation per row. Rows of the Slotboom systems sum terms
/// many orders of magnitude larger than their net result;
/// plain summation would set the refinement floor well above
/// the small net fluxes the device physics lives on.
fn compensated_residual(matrix: &CsrMatrix<f64>, x: &[f64], rhs: &[f64]) -> Vec<f64> {
    let mut residual = Vec::with_capacity(matrix.num_rows);
    for row in 0..matrix.num_rows {
        let mut sum = -rhs[row];
        let mut compensation = 0.0f64;
        for slot in matrix.row_ptrs[row]..matrix.row_ptrs[row + 1] {
            let term = matrix.values[slot] * x[matrix.col_indices[slot]];
            let y = term - compensation;
            let next = sum + y;
            compensation = (next - sum) - y;
            sum = next;
        }
        residual.push(-sum);
    }
    residual
}

/// Solve `matrix x = rhs` with the sparse direct (LU) backend,
/// followed by iterative refinement against the same
/// factorization. Refinement is not optional polish here: at
/// reverse bias the physical net carrier flux is ~12 orders of
/// magnitude below the near-equilibrium exchange fluxes inside
/// each matrix row, and an unrefined LU solution's backward
/// error (~1e-12 relative on these systems, measured) is
/// larger than the saturation current being computed. Two
/// refinement steps drive the backward error to the
/// compensated-residual floor for the cost of two triangular
/// solves -- the factorization dominates either way.
fn solve_direct(
    matrix: &CsrMatrix<f64>,
    rhs: &[f64],
    stage: &'static str,
) -> Result<Vec<f64>, DriftDiffusionError> {
    let config = sonium_solvers::SparseDirectConfig::default();
    let factor = sonium_solvers::factorize_sparse(matrix, &config, None).map_err(|error| {
        DriftDiffusionError::LinearSolve {
            stage,
            message: error.to_string(),
        }
    })?;
    let solve = |b: &[f64]| {
        factor
            .solve(b)
            .map_err(|error| DriftDiffusionError::LinearSolve {
                stage,
                message: error.to_string(),
            })
    };
    let mut solution = solve(rhs)?;
    for _ in 0..2 {
        let residual = compensated_residual(matrix, &solution, rhs);
        let correction = solve(&residual)?;
        for (value, delta) in solution.iter_mut().zip(&correction) {
            *value += delta;
        }
    }
    Ok(solution)
}

/// Index of the diagonal entry of `row`, if the pattern has one.
fn diagonal_slot(matrix: &CsrMatrix<f64>, row: usize) -> Option<usize> {
    (matrix.row_ptrs[row]..matrix.row_ptrs[row + 1]).find(|&slot| matrix.col_indices[slot] == row)
}

/// Add `value` to the diagonal entry of `row`.
fn add_to_diagonal(
    matrix: &mut CsrMatrix<f64>,
    row: usize,
    value: f64,
    stage: &'static str,
) -> Result<(), DriftDiffusionError> {
    let slot = diagonal_slot(matrix, row).ok_or_else(|| DriftDiffusionError::LinearSolve {
        stage,
        message: format!("row {row} has no diagonal entry"),
    })?;
    matrix.values[slot] += value;
    Ok(())
}

/// Impose Dirichlet values by symmetric elimination: fixed
/// columns move to the right-hand side, fixed rows become the
/// identity. Works unchanged for the nonsymmetric SG matrices.
fn apply_dirichlet(
    matrix: &mut CsrMatrix<f64>,
    rhs: &mut [f64],
    fixed: &HashMap<usize, f64>,
    stage: &'static str,
) -> Result<(), DriftDiffusionError> {
    for row in 0..matrix.num_rows {
        if fixed.contains_key(&row) {
            continue;
        }
        for slot in matrix.row_ptrs[row]..matrix.row_ptrs[row + 1] {
            if let Some(&value) = fixed.get(&matrix.col_indices[slot]) {
                rhs[row] -= matrix.values[slot] * value;
                matrix.values[slot] = 0.0;
            }
        }
    }
    for (&row, &value) in fixed {
        for slot in matrix.row_ptrs[row]..matrix.row_ptrs[row + 1] {
            matrix.values[slot] = 0.0;
        }
        let slot = diagonal_slot(matrix, row).ok_or_else(|| DriftDiffusionError::LinearSolve {
            stage,
            message: format!("row {row} has no diagonal entry"),
        })?;
        matrix.values[slot] = 1.0;
        rhs[row] = value;
    }
    Ok(())
}

/// Dirichlet data at every contact node for the current stage
/// voltages: `(potential, electron density, hole density)`.
fn contact_values(
    problem: &DriftDiffusionProblem,
    voltages: &[f64],
    thermal: f64,
) -> (
    HashMap<usize, f64>,
    HashMap<usize, f64>,
    HashMap<usize, f64>,
) {
    let mut potential = HashMap::new();
    let mut electrons = HashMap::new();
    let mut holes = HashMap::new();
    for (contact, &voltage) in problem.contacts.iter().zip(voltages) {
        for &node in &contact.nodes {
            let net = problem.net_doping[node];
            let (n, p) = neutral_densities(net, problem.intrinsic_density);
            potential.insert(
                node,
                voltage + thermal * (net / (2.0 * problem.intrinsic_density)).asinh(),
            );
            electrons.insert(node, n);
            holes.insert(node, p);
        }
    }
    (potential, electrons, holes)
}

/// Slotboom-equilibrated SG operator plus its scale factors:
/// returns `L_hat = S^-1 L S` and `s` with
/// `s_i = exp(-s_c psi_i / Vt)` up to a common factor. Solving,
/// residual evaluation, and current extraction all happen in
/// this scaling: in raw densities the drift and diffusion
/// parts of an almost-equilibrium edge flux cancel to many
/// digits, which would bury exactly the small net currents
/// (reverse saturation) that validation cares about.
fn scaled_transport(
    mesh: &Mesh,
    carrier: CarrierMaterial,
    potential: &[f64],
    thermal: f64,
) -> (CsrMatrix<f64>, Vec<f64>) {
    let mut matrix = assemble_scharfetter_gummel_transport(mesh, carrier, potential);
    let sign = carrier.kind.charge_sign();
    let exponents: Vec<f64> = potential.iter().map(|psi| -sign * psi / thermal).collect();
    // Centering the exponents keeps both `s` and `1/s` far from
    // overflow on any bias range a real device reaches.
    let lo = exponents.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = exponents.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mid = 0.5 * (lo + hi);
    let scale: Vec<f64> = exponents.iter().map(|e| boltzmann(e - mid)).collect();
    for row in 0..matrix.num_rows {
        for slot in matrix.row_ptrs[row]..matrix.row_ptrs[row + 1] {
            matrix.values[slot] *= scale[matrix.col_indices[slot]] / scale[row];
        }
    }
    (matrix, scale)
}

/// Net particle outflow per node, evaluated in Slotboom
/// variables and mapped back: `outflow_i = s_i (L_hat u)_i`
/// with `u = density / s`.
fn particle_outflow(
    mesh: &Mesh,
    carrier: CarrierMaterial,
    potential: &[f64],
    density: &[f64],
    thermal: f64,
) -> Vec<f64> {
    let (scaled, scale) = scaled_transport(mesh, carrier, potential, thermal);
    let u: Vec<f64> = density.iter().zip(&scale).map(|(c, s)| c / s).collect();
    scaled
        .matvec(&u)
        .iter()
        .zip(&scale)
        .map(|(flux, s)| flux * s)
        .collect()
}

/// Solve one carrier's steady continuity equation at frozen
/// potential: `(L_SG + diag(m * partner / tau_denominator)) c
/// = m * n_i^2 / tau_denominator`, the SRH rate linearized with
/// the partner density and the SRH denominator frozen at the
/// previous iterate. At a Gummel fixed point the linearization
/// point equals the solution, so the converged field satisfies
/// the exact SRH rate.
///
/// The assembled SG matrix is equilibrated into Slotboom
/// variables before the solve: with
/// `s_i = exp(-s_c psi_i / Vt)` (the equilibrium shape), the
/// scaled entries `L_ij s_j / s_i` involve Bernoulli weights of
/// order `max(1, |d_ij|)` instead of `exp(|d_ij|)`.
#[allow(clippy::too_many_arguments)]
fn solve_continuity(
    mesh: &Mesh,
    problem: &DriftDiffusionProblem,
    operators: &Operators,
    carrier: CarrierMaterial,
    potential: &[f64],
    electrons_old: &[f64],
    holes_old: &[f64],
    fixed_density: &HashMap<usize, f64>,
    thermal: f64,
    stage: &'static str,
) -> Result<Vec<f64>, DriftDiffusionError> {
    let intrinsic = problem.intrinsic_density;
    let (mut matrix, scale) = scaled_transport(mesh, carrier, potential, thermal);
    let num_nodes = matrix.num_rows;

    // SRH linearization, lumped onto the diagonal so the
    // M-matrix structure of the SG operator is preserved. The
    // diagonal is invariant under the Slotboom similarity
    // transform, and the right-hand side picks up `1 / s_i`.
    let mut rhs = vec![0.0; num_nodes];
    let partner_old = match carrier.kind {
        CarrierKind::Electron => holes_old,
        CarrierKind::Hole => electrons_old,
    };
    for node in 0..num_nodes {
        let denominator = problem.holes.lifetime * (electrons_old[node] + intrinsic)
            + problem.electrons.lifetime * (holes_old[node] + intrinsic);
        if denominator.is_finite() && denominator > 0.0 {
            add_to_diagonal(
                &mut matrix,
                node,
                operators.lumped_mass[node] * partner_old[node] / denominator,
                stage,
            )?;
            rhs[node] =
                operators.lumped_mass[node] * intrinsic * intrinsic / denominator / scale[node];
        }
    }
    let fixed_scaled: HashMap<usize, f64> = fixed_density
        .iter()
        .map(|(&node, &density)| (node, density / scale[node]))
        .collect();
    apply_dirichlet(&mut matrix, &mut rhs, &fixed_scaled, stage)?;
    let scaled = solve_direct(&matrix, &rhs, stage)?;
    check_all_finite(stage, &scaled)?;

    let mut density: Vec<f64> = scaled.iter().zip(&scale).map(|(u, s)| u * s).collect();
    // The exact solution of an M-matrix system with positive
    // data is positive; only roundoff-deep negatives are
    // clamped, anything larger stays visible to the tests.
    let peak = density.iter().copied().fold(0.0f64, f64::max);
    for value in &mut density {
        if *value < 0.0 && *value > -1.0e-10 * peak {
            *value = 0.0;
        }
    }
    check_all_finite(stage, &density)?;
    Ok(density)
}

/// Densities implied by frozen quasi-Fermi potentials at `psi`.
fn densities_from_quasi_fermi(
    potential: &[f64],
    phi_electron: &[f64],
    phi_hole: &[f64],
    intrinsic: f64,
    thermal: f64,
) -> (Vec<f64>, Vec<f64>) {
    let electrons = potential
        .iter()
        .zip(phi_electron)
        .map(|(psi, phi)| intrinsic * boltzmann((psi - phi) / thermal))
        .collect();
    let holes = potential
        .iter()
        .zip(phi_hole)
        .map(|(psi, phi)| intrinsic * boltzmann((phi - psi) / thermal))
        .collect();
    (electrons, holes)
}

/// Inner Newton solve of nonlinear Poisson at frozen
/// quasi-Fermi potentials. Updates `state` in place; returns
/// the largest potential change over the whole inner solve.
fn solve_poisson_inner(
    problem: &DriftDiffusionProblem,
    operators: &Operators,
    config: &DriftDiffusionConfig,
    fixed_potential: &HashMap<usize, f64>,
    thermal: f64,
    state: &mut State,
) -> Result<f64, DriftDiffusionError> {
    let intrinsic = problem.intrinsic_density;
    // Densities can be exactly zero after clamping; floor them
    // for the logarithm only, at an utterly sub-physical level.
    let log_floor = intrinsic * 1.0e-30;
    let phi_electron: Vec<f64> = state
        .potential
        .iter()
        .zip(&state.electrons)
        .map(|(psi, n)| psi - thermal * (n.max(log_floor) / intrinsic).ln())
        .collect();
    let phi_hole: Vec<f64> = state
        .potential
        .iter()
        .zip(&state.holes)
        .map(|(psi, p)| psi + thermal * (p.max(log_floor) / intrinsic).ln())
        .collect();
    // Contact potentials are Dirichlet data, not iterates.
    for (&node, &value) in fixed_potential {
        state.potential[node] = value;
    }

    let start = state.potential.clone();
    let step_limit = config.max_potential_update_vt * thermal;
    let homogeneous: HashMap<usize, f64> =
        fixed_potential.keys().map(|&node| (node, 0.0)).collect();
    for _ in 0..config.poisson_inner_iterations {
        let (electrons, holes) = densities_from_quasi_fermi(
            &state.potential,
            &phi_electron,
            &phi_hole,
            intrinsic,
            thermal,
        );
        // Residual F(psi) = K psi - q m (p - n + C); Newton
        // solves J delta = -F with
        // J = K + diag(q m (n + p) / Vt), since at frozen
        // quasi-Fermi levels dn/dpsi = n/Vt, dp/dpsi = -p/Vt.
        let mut rhs = operators.poisson.matvec(&state.potential);
        let mut jacobian = operators.poisson.clone();
        for node in 0..state.potential.len() {
            let charge = holes[node] - electrons[node] + problem.net_doping[node];
            rhs[node] = -(rhs[node] - ELEMENTARY_CHARGE * operators.lumped_mass[node] * charge);
            add_to_diagonal(
                &mut jacobian,
                node,
                ELEMENTARY_CHARGE * operators.lumped_mass[node] * (electrons[node] + holes[node])
                    / thermal,
                "poisson",
            )?;
        }
        apply_dirichlet(&mut jacobian, &mut rhs, &homogeneous, "poisson")?;
        let mut delta = solve_direct(&jacobian, &rhs, "poisson")?;
        check_all_finite("potential", &delta)?;
        let largest = delta.iter().map(|d| d.abs()).fold(0.0f64, f64::max);
        if largest > step_limit {
            let shrink = step_limit / largest;
            delta.iter_mut().for_each(|d| *d *= shrink);
        }
        for (psi, d) in state.potential.iter_mut().zip(&delta) {
            *psi += d;
        }
        if largest.min(step_limit) <= config.potential_tolerance {
            break;
        }
    }
    let (electrons, holes) = densities_from_quasi_fermi(
        &state.potential,
        &phi_electron,
        &phi_hole,
        intrinsic,
        thermal,
    );
    state.electrons = electrons;
    state.holes = holes;
    check_all_finite("potential", &state.potential)?;
    Ok(state
        .potential
        .iter()
        .zip(&start)
        .map(|(new, old)| (new - old).abs())
        .fold(0.0f64, f64::max))
}

/// Scaled residuals of all three equations, recomputed from
/// scratch with freshly assembled SG operators. This is the
/// only convergence evidence the driver ever reports.
fn compute_residuals(
    mesh: &Mesh,
    problem: &DriftDiffusionProblem,
    operators: &Operators,
    thermal: f64,
    state: &State,
) -> (f64, f64, f64) {
    let intrinsic = problem.intrinsic_density;
    let free = |node: usize| operators.contact_of_node[node].is_none();

    let poisson_flux = operators.poisson.matvec(&state.potential);
    let mut poisson_residual = 0.0f64;
    for node in 0..state.potential.len() {
        if !free(node) {
            continue;
        }
        let charge = state.holes[node] - state.electrons[node] + problem.net_doping[node];
        let residual =
            poisson_flux[node] - ELEMENTARY_CHARGE * operators.lumped_mass[node] * charge;
        let row_scale: f64 = (operators.poisson.row_ptrs[node]
            ..operators.poisson.row_ptrs[node + 1])
            .map(|slot| operators.poisson.values[slot].abs())
            .sum::<f64>()
            * thermal
            + ELEMENTARY_CHARGE
                * operators.lumped_mass[node]
                * (state.electrons[node]
                    + state.holes[node]
                    + problem.net_doping[node].abs()
                    + intrinsic);
        poisson_residual = poisson_residual.max((residual / row_scale).abs());
    }

    // Continuity residuals in the Slotboom scaling the systems
    // were solved in: row `i` of `S^-1 (L c + m R)`. Diagonal
    // row scaling does not change what "zero" means, but it
    // keeps near-equilibrium cancellation from masking the
    // residual of the small net flux.
    let continuity_residual = |carrier: CarrierMaterial, density: &[f64]| -> f64 {
        let (operator, scale) = scaled_transport(mesh, carrier, &state.potential, thermal);
        let scaled_density: Vec<f64> = density.iter().zip(&scale).map(|(c, s)| c / s).collect();
        let mut worst = 0.0f64;
        for node in 0..density.len() {
            if !free(node) {
                continue;
            }
            let rate = srh_rate(
                state.electrons[node],
                state.holes[node],
                intrinsic,
                problem.electrons.lifetime,
                problem.holes.lifetime,
            );
            let scaled_rate = operators.lumped_mass[node] * rate / scale[node];
            let mut flux = 0.0;
            let mut row_scale = scaled_rate.abs();
            for slot in operator.row_ptrs[node]..operator.row_ptrs[node + 1] {
                let term = operator.values[slot] * scaled_density[operator.col_indices[slot]];
                flux += term;
                row_scale += term.abs();
            }
            if row_scale > 0.0 {
                worst = worst.max(((flux + scaled_rate) / row_scale).abs());
            }
        }
        worst
    };
    (
        poisson_residual,
        continuity_residual(problem.electrons, &state.electrons),
        continuity_residual(problem.holes, &state.holes),
    )
}

/// Pin contact nodes to their Dirichlet data. The Poisson
/// inner solve updates densities through Boltzmann factors,
/// which agree with the contact data only at convergence;
/// pinning keeps every iterate's boundary data exact.
fn pin_contacts(
    state: &mut State,
    fixed_potential: &HashMap<usize, f64>,
    fixed_electrons: &HashMap<usize, f64>,
    fixed_holes: &HashMap<usize, f64>,
) {
    for (&node, &value) in fixed_potential {
        state.potential[node] = value;
    }
    for (&node, &value) in fixed_electrons {
        state.electrons[node] = value;
    }
    for (&node, &value) in fixed_holes {
        state.holes[node] = value;
    }
}

/// Outcome of one converged bias stage.
struct StageOutcome {
    sweeps: usize,
    potential_update: f64,
}

/// Run Gummel's loop at one fixed set of contact voltages.
#[allow(clippy::too_many_arguments)]
fn gummel_solve(
    mesh: &Mesh,
    problem: &DriftDiffusionProblem,
    operators: &Operators,
    config: &DriftDiffusionConfig,
    voltages: &[f64],
    thermal: f64,
    state: &mut State,
) -> Result<StageOutcome, DriftDiffusionError> {
    let (fixed_potential, fixed_electrons, fixed_holes) =
        contact_values(problem, voltages, thermal);
    pin_contacts(state, &fixed_potential, &fixed_electrons, &fixed_holes);

    let mut diagnostics = (f64::INFINITY, f64::INFINITY, f64::INFINITY, f64::INFINITY);
    for sweep in 1..=config.max_iterations {
        // Order matters: Poisson first, continuity last. The
        // Poisson step recomputes densities from Boltzmann
        // factors, which perturbs the Slotboom (quasi-Fermi)
        // field at the level of the potential change -- many
        // orders of magnitude above a reverse-bias saturation
        // current, whose net flux is a tiny difference of
        // near-equilibrium exchange fluxes. Ending the sweep
        // with the continuity solves leaves densities that
        // satisfy their equations at the final potential to
        // linear-solver accuracy, which is what makes the
        // extracted terminal currents conservative and the
        // reverse current resolvable at all.
        let potential_update =
            solve_poisson_inner(problem, operators, config, &fixed_potential, thermal, state)?;
        let electrons = solve_continuity(
            mesh,
            problem,
            operators,
            problem.electrons,
            &state.potential,
            &state.electrons,
            &state.holes,
            &fixed_electrons,
            thermal,
            "electron continuity",
        )?;
        let holes = solve_continuity(
            mesh,
            problem,
            operators,
            problem.holes,
            &state.potential,
            &electrons,
            &state.holes,
            &fixed_holes,
            thermal,
            "hole continuity",
        )?;
        state.electrons = electrons;
        state.holes = holes;
        pin_contacts(state, &fixed_potential, &fixed_electrons, &fixed_holes);
        let (poisson_residual, electron_residual, hole_residual) =
            compute_residuals(mesh, problem, operators, thermal, state);
        diagnostics = (
            potential_update,
            poisson_residual,
            electron_residual,
            hole_residual,
        );
        if potential_update <= config.potential_tolerance
            && poisson_residual <= config.residual_tolerance
            && electron_residual <= config.residual_tolerance
            && hole_residual <= config.residual_tolerance
        {
            return Ok(StageOutcome {
                sweeps: sweep,
                potential_update,
            });
        }
    }
    Err(DriftDiffusionError::NotConverged {
        iterations: config.max_iterations,
        potential_update: diagnostics.0,
        poisson_residual: diagnostics.1,
        electron_residual: diagnostics.2,
        hole_residual: diagnostics.3,
    })
}

/// SRH rate with its exact density derivatives, for Newton
/// assembly. [`srh_rate`] is the value-only wrapper.
fn srh_rate_and_derivatives(
    n: f64,
    p: f64,
    intrinsic: f64,
    tau_electron: f64,
    tau_hole: f64,
) -> (f64, f64, f64) {
    let denominator = tau_hole * (n + intrinsic) + tau_electron * (p + intrinsic);
    if !denominator.is_finite() || denominator <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let numerator = n * p - intrinsic * intrinsic;
    let rate = numerator / denominator;
    let d_rate_dn = (p * denominator - numerator * tau_hole) / (denominator * denominator);
    let d_rate_dp = (n * denominator - numerator * tau_electron) / (denominator * denominator);
    (rate, d_rate_dn, d_rate_dp)
}

/// Coupled Newton unknowns `(psi, phi_n, phi_p)`, all in
/// volts. Quasi-Fermi potentials keep every unknown O(1) and
/// every density positive by construction -- the two reasons
/// production TCAD Newton solves use them instead of raw
/// densities spanning twenty orders of magnitude.
struct NewtonVars {
    potential: Vec<f64>,
    phi_electron: Vec<f64>,
    phi_hole: Vec<f64>,
}

/// One coupled-system evaluation: residual `F` of length `3N`
/// (Poisson, electron continuity, hole continuity), its scaled
/// merit (same row scalings as [`compute_residuals`]), and
/// optionally the analytic Jacobian.
struct NewtonEvaluation {
    residual: Vec<f64>,
    merit: f64,
    jacobian: Option<CsrMatrix<f64>>,
    electrons: Vec<f64>,
    holes: Vec<f64>,
}

/// Evaluate the coupled residual (and optionally Jacobian) at
/// `vars`. Continuity rows are the Slotboom-scaled SG
/// equations `L_hat u + m R / s = 0` built edge by edge from
/// [`Operators::edges`]: with `d_ij = s_c (psi_j - psi_i)/Vt`,
/// the scaled edge flux out of node `i` is
/// `D w_ij B(d_ij) (u_i - u_j)`, whose potential derivative
/// runs through `B'(d_ij)` ([`bernoulli_derivative`]).
fn newton_evaluate(
    problem: &DriftDiffusionProblem,
    operators: &Operators,
    thermal: f64,
    vars: &NewtonVars,
    build_jacobian: bool,
) -> NewtonEvaluation {
    use super::materials::{bernoulli_derivative, bernoulli_function};

    let intrinsic = problem.intrinsic_density;
    let n_nodes = vars.potential.len();
    let (electrons, holes) = densities_from_quasi_fermi(
        &vars.potential,
        &vars.phi_electron,
        &vars.phi_hole,
        intrinsic,
        thermal,
    );
    let mut residual = vec![0.0; 3 * n_nodes];
    let mut merit = 0.0f64;
    let mut triplets: Vec<(usize, usize, f64)> = Vec::new();

    // Poisson block rows.
    let poisson_flux = operators.poisson.matvec(&vars.potential);
    for node in 0..n_nodes {
        let charge = holes[node] - electrons[node] + problem.net_doping[node];
        residual[node] =
            poisson_flux[node] - ELEMENTARY_CHARGE * operators.lumped_mass[node] * charge;
        let row_scale: f64 = (operators.poisson.row_ptrs[node]
            ..operators.poisson.row_ptrs[node + 1])
            .map(|slot| operators.poisson.values[slot].abs())
            .sum::<f64>()
            * thermal
            + ELEMENTARY_CHARGE
                * operators.lumped_mass[node]
                * (electrons[node] + holes[node] + problem.net_doping[node].abs() + intrinsic);
        // Merit excludes contact rows, as in
        // `compute_residuals`: their residuals are the
        // terminal fluxes themselves, not equation errors.
        if operators.contact_of_node[node].is_none() {
            merit = merit.max((residual[node] / row_scale).abs());
        }
        if build_jacobian {
            for slot in operators.poisson.row_ptrs[node]..operators.poisson.row_ptrs[node + 1] {
                triplets.push((
                    node,
                    operators.poisson.col_indices[slot],
                    operators.poisson.values[slot],
                ));
            }
            let coupling = ELEMENTARY_CHARGE * operators.lumped_mass[node] / thermal;
            triplets.push((node, node, coupling * (electrons[node] + holes[node])));
            triplets.push((node, n_nodes + node, -coupling * electrons[node]));
            triplets.push((node, 2 * n_nodes + node, -coupling * holes[node]));
        }
    }

    // Continuity block rows, per carrier.
    struct CarrierView<'a> {
        sign: f64,
        diffusivity: f64,
        density: &'a [f64],
        row_block: usize,
        own_phi_block: usize,
        cross_phi_block: usize,
        own_is_electron: bool,
    }
    let carriers = [
        CarrierView {
            sign: -1.0,
            diffusivity: problem.electrons.diffusivity(),
            density: &electrons,
            row_block: n_nodes,
            own_phi_block: n_nodes,
            cross_phi_block: 2 * n_nodes,
            own_is_electron: true,
        },
        CarrierView {
            sign: 1.0,
            diffusivity: problem.holes.diffusivity(),
            density: &holes,
            row_block: 2 * n_nodes,
            own_phi_block: 2 * n_nodes,
            cross_phi_block: n_nodes,
            own_is_electron: false,
        },
    ];
    for carrier in &carriers {
        let scale: Vec<f64> = vars
            .potential
            .iter()
            .map(|psi| boltzmann(-carrier.sign * psi / thermal))
            .collect();
        let u: Vec<f64> = carrier
            .density
            .iter()
            .zip(&scale)
            .map(|(c, s)| c / s)
            .collect();
        let mut row_scale = vec![0.0; n_nodes];
        let mut lhat: Vec<(usize, usize, f64)> = Vec::new();
        for node in 0..n_nodes {
            let (rate, _, _) = srh_rate_and_derivatives(
                electrons[node],
                holes[node],
                intrinsic,
                problem.electrons.lifetime,
                problem.holes.lifetime,
            );
            let scaled_rate = operators.lumped_mass[node] * rate / scale[node];
            residual[carrier.row_block + node] = scaled_rate;
            row_scale[node] = scaled_rate.abs();
        }
        for &(a, b, w_geo) in &operators.edges {
            let w = carrier.diffusivity * w_geo;
            let d_ab = carrier.sign * (vars.potential[b] - vars.potential[a]) / thermal;
            let b_ab = bernoulli_function(d_ab);
            let b_ba = bernoulli_function(-d_ab);
            residual[carrier.row_block + a] += w * b_ab * (u[a] - u[b]);
            residual[carrier.row_block + b] += w * b_ba * (u[b] - u[a]);
            row_scale[a] += w * b_ab * (u[a].abs() + u[b].abs());
            row_scale[b] += w * b_ba * (u[a].abs() + u[b].abs());
            if build_jacobian {
                lhat.push((a, a, w * b_ab));
                lhat.push((a, b, -w * b_ab));
                lhat.push((b, b, w * b_ba));
                lhat.push((b, a, -w * b_ba));
                // d(scaled flux)/d(psi): Bernoulli derivatives.
                let bp_ab = bernoulli_derivative(d_ab);
                let bp_ba = bernoulli_derivative(-d_ab);
                let dir = carrier.sign / thermal;
                triplets.push((carrier.row_block + a, a, w * bp_ab * (u[a] - u[b]) * -dir));
                triplets.push((carrier.row_block + a, b, w * bp_ab * (u[a] - u[b]) * dir));
                triplets.push((carrier.row_block + b, b, w * bp_ba * (u[b] - u[a]) * -dir));
                triplets.push((carrier.row_block + b, a, w * bp_ba * (u[b] - u[a]) * dir));
            }
        }
        for node in 0..n_nodes {
            if row_scale[node] > 0.0 && operators.contact_of_node[node].is_none() {
                merit = merit.max((residual[carrier.row_block + node] / row_scale[node]).abs());
            }
        }
        if build_jacobian {
            // dG/d(phi_own) = L_hat * diag(sign * u / Vt).
            for &(i, j, value) in &lhat {
                triplets.push((
                    carrier.row_block + i,
                    carrier.own_phi_block + j,
                    value * carrier.sign * u[j] / thermal,
                ));
            }
            // Diagonal SRH derivative terms.
            for node in 0..n_nodes {
                let (rate, d_rate_dn, d_rate_dp) = srh_rate_and_derivatives(
                    electrons[node],
                    holes[node],
                    intrinsic,
                    problem.electrons.lifetime,
                    problem.holes.lifetime,
                );
                let m_over_s = operators.lumped_mass[node] / scale[node];
                let (d_rate_down, d_rate_dcross, own_density, cross_density) =
                    if carrier.own_is_electron {
                        (d_rate_dn, d_rate_dp, electrons[node], holes[node])
                    } else {
                        (d_rate_dp, d_rate_dn, holes[node], electrons[node])
                    };
                triplets.push((
                    carrier.row_block + node,
                    carrier.own_phi_block + node,
                    m_over_s * d_rate_down * carrier.sign * own_density / thermal,
                ));
                triplets.push((
                    carrier.row_block + node,
                    carrier.cross_phi_block + node,
                    m_over_s * d_rate_dcross * -carrier.sign * cross_density / thermal,
                ));
                triplets.push((
                    carrier.row_block + node,
                    node,
                    m_over_s * (d_rate_dn * electrons[node] - d_rate_dp * holes[node]) / thermal
                        + m_over_s * rate * carrier.sign / thermal,
                ));
            }
        }
    }

    NewtonEvaluation {
        residual,
        merit,
        jacobian: if build_jacobian {
            Some(CsrMatrix::from_triplets(3 * n_nodes, 3 * n_nodes, triplets))
        } else {
            None
        },
        electrons,
        holes,
    }
}

/// Dispatch one bias stage to the configured coupling
/// strategy.
#[allow(clippy::too_many_arguments)]
fn solve_stage(
    mesh: &Mesh,
    problem: &DriftDiffusionProblem,
    operators: &Operators,
    config: &DriftDiffusionConfig,
    voltages: &[f64],
    thermal: f64,
    state: &mut State,
) -> Result<StageOutcome, DriftDiffusionError> {
    match config.strategy {
        CouplingStrategy::Gummel => {
            gummel_solve(mesh, problem, operators, config, voltages, thermal, state)
        }
        CouplingStrategy::Newton => {
            newton_solve_stage(mesh, problem, operators, config, voltages, thermal, state)
        }
    }
}

/// Run one bias stage with the full-Newton strategy: relaxed
/// Gummel sweeps into Newton's basin, then damped coupled
/// Newton iterations to the full tolerances. Acceptance uses
/// the same certified residuals as the Gummel path
/// ([`compute_residuals`], an assembly path independent of
/// the edge-based Newton operators, so the two cross-check).
#[allow(clippy::too_many_arguments)]
fn newton_solve_stage(
    mesh: &Mesh,
    problem: &DriftDiffusionProblem,
    operators: &Operators,
    config: &DriftDiffusionConfig,
    voltages: &[f64],
    thermal: f64,
    state: &mut State,
) -> Result<StageOutcome, DriftDiffusionError> {
    // Phase 1: relaxed Gummel. A converged relaxed stage that
    // already meets the full criteria needs no Newton work.
    let mut relaxed = *config;
    relaxed.strategy = CouplingStrategy::Gummel;
    relaxed.potential_tolerance = config.potential_tolerance.max(1.0e-4);
    relaxed.residual_tolerance = config.residual_tolerance.max(1.0e-6);
    relaxed.max_iterations = config.max_iterations.clamp(1, 25);
    let mut iterations = relaxed.max_iterations;
    match gummel_solve(mesh, problem, operators, &relaxed, voltages, thermal, state) {
        Ok(outcome) => {
            iterations = outcome.sweeps;
            let (poisson_r, electron_r, hole_r) =
                compute_residuals(mesh, problem, operators, thermal, state);
            if outcome.potential_update <= config.potential_tolerance
                && poisson_r <= config.residual_tolerance
                && electron_r <= config.residual_tolerance
                && hole_r <= config.residual_tolerance
            {
                return Ok(outcome);
            }
        }
        Err(DriftDiffusionError::NotConverged { .. }) => {}
        Err(error) => return Err(error),
    }

    // Phase 2: coupled Newton in (psi, phi_n, phi_p).
    let n_nodes = state.potential.len();
    let intrinsic = problem.intrinsic_density;
    let log_floor = intrinsic * 1.0e-30;
    let (fixed_potential, fixed_electrons, fixed_holes) =
        contact_values(problem, voltages, thermal);
    let mut vars = NewtonVars {
        potential: state.potential.clone(),
        phi_electron: state
            .potential
            .iter()
            .zip(&state.electrons)
            .map(|(psi, n)| psi - thermal * (n.max(log_floor) / intrinsic).ln())
            .collect(),
        phi_hole: state
            .potential
            .iter()
            .zip(&state.holes)
            .map(|(psi, p)| psi + thermal * (p.max(log_floor) / intrinsic).ln())
            .collect(),
    };
    // Contact data: psi from charge neutrality, both
    // quasi-Fermi potentials at the contact voltage. Newton
    // corrections there are homogeneous.
    let mut fixed_dofs: HashMap<usize, f64> = HashMap::new();
    for (contact, &voltage) in problem.contacts.iter().zip(voltages) {
        for &node in &contact.nodes {
            vars.phi_electron[node] = voltage;
            vars.phi_hole[node] = voltage;
            fixed_dofs.insert(node, 0.0);
            fixed_dofs.insert(n_nodes + node, 0.0);
            fixed_dofs.insert(2 * n_nodes + node, 0.0);
        }
    }
    for (&node, &value) in &fixed_potential {
        vars.potential[node] = value;
    }

    let step_limit = config.max_potential_update_vt * thermal;
    let mut last_potential_update = f64::INFINITY;
    for iteration in 1..=config.max_iterations {
        let evaluation = newton_evaluate(problem, operators, thermal, &vars, true);
        let mut jacobian = evaluation.jacobian.expect("jacobian requested");
        let mut rhs: Vec<f64> = evaluation.residual.iter().map(|f| -f).collect();
        apply_dirichlet(&mut jacobian, &mut rhs, &fixed_dofs, "newton")?;
        // Row-equilibrate before factorization: Poisson rows
        // carry `eps`-scaled entries (~1e-10) while continuity
        // rows in quasi-Fermi variables carry Slotboom-weighted
        // densities (~1e15). Without equilibration the sparse
        // LU's pivot search drowns the Poisson block entirely
        // ("zero pivot" on a structurally nonsingular matrix).
        for row in 0..jacobian.num_rows {
            let row_max = (jacobian.row_ptrs[row]..jacobian.row_ptrs[row + 1])
                .map(|slot| jacobian.values[slot].abs())
                .fold(0.0f64, f64::max);
            if row_max > 0.0 && row_max.is_finite() {
                for slot in jacobian.row_ptrs[row]..jacobian.row_ptrs[row + 1] {
                    jacobian.values[slot] /= row_max;
                }
                rhs[row] /= row_max;
            }
        }
        let mut delta = solve_direct(&jacobian, &rhs, "newton")?;
        check_all_finite("newton update", &delta)?;
        let largest = delta.iter().map(|d| d.abs()).fold(0.0f64, f64::max);
        if largest > step_limit {
            let shrink = step_limit / largest;
            delta.iter_mut().for_each(|d| *d *= shrink);
        }
        // Backtracking on the scaled-residual merit.
        let mut lambda = 1.0f64;
        let accepted = loop {
            let trial = NewtonVars {
                potential: vars
                    .potential
                    .iter()
                    .zip(&delta[..n_nodes])
                    .map(|(x, d)| x + lambda * d)
                    .collect(),
                phi_electron: vars
                    .phi_electron
                    .iter()
                    .zip(&delta[n_nodes..2 * n_nodes])
                    .map(|(x, d)| x + lambda * d)
                    .collect(),
                phi_hole: vars
                    .phi_hole
                    .iter()
                    .zip(&delta[2 * n_nodes..])
                    .map(|(x, d)| x + lambda * d)
                    .collect(),
            };
            let trial_evaluation = newton_evaluate(problem, operators, thermal, &trial, false);
            if trial_evaluation.merit <= evaluation.merit * (1.0 - 1.0e-4 * lambda)
                || lambda < 1.0 / 256.0
            {
                break (trial, trial_evaluation);
            }
            lambda *= 0.5;
        };
        let (trial, trial_evaluation) = accepted;
        // A NaN trial merit counts as worsening, not success.
        if (trial_evaluation.merit > evaluation.merit || trial_evaluation.merit.is_nan())
            && evaluation.merit.is_finite()
        {
            // Even the smallest damped step worsens the merit:
            // report honest non-convergence and let bias
            // continuation substep.
            let (poisson_r, electron_r, hole_r) =
                compute_residuals(mesh, problem, operators, thermal, state);
            return Err(DriftDiffusionError::NotConverged {
                iterations: iterations + iteration,
                potential_update: last_potential_update,
                poisson_residual: poisson_r,
                electron_residual: electron_r,
                hole_residual: hole_r,
            });
        }
        last_potential_update = delta[..n_nodes]
            .iter()
            .map(|d| (lambda * d).abs())
            .fold(0.0f64, f64::max);
        let largest_update = delta
            .iter()
            .map(|d| (lambda * d).abs())
            .fold(0.0f64, f64::max);
        vars = trial;
        state.potential.clone_from(&vars.potential);
        state.electrons = trial_evaluation.electrons;
        state.holes = trial_evaluation.holes;
        pin_contacts(state, &fixed_potential, &fixed_electrons, &fixed_holes);
        check_all_finite("potential", &state.potential)?;
        let (poisson_r, electron_r, hole_r) =
            compute_residuals(mesh, problem, operators, thermal, state);
        if largest_update <= config.potential_tolerance
            && poisson_r <= config.residual_tolerance
            && electron_r <= config.residual_tolerance
            && hole_r <= config.residual_tolerance
        {
            return Ok(StageOutcome {
                sweeps: iterations + iteration,
                potential_update: last_potential_update,
            });
        }
    }
    let (poisson_r, electron_r, hole_r) =
        compute_residuals(mesh, problem, operators, thermal, state);
    Err(DriftDiffusionError::NotConverged {
        iterations: iterations + config.max_iterations,
        potential_update: last_potential_update,
        poisson_residual: poisson_r,
        electron_residual: electron_r,
        hole_residual: hole_r,
    })
}

/// Terminal currents from discrete conservation. Row `i` of an
/// SG operator applied to its density is the net particle
/// outflow from node `i` into its neighbors. A contact node
/// accumulates nothing in steady state, so its outflow into
/// the device equals the particle inflow across the terminal;
/// holes carry `+q` with that flow, electrons `-q`, giving
/// `I_in = q * sum_contact (L_p p - L_n n)`. Because SG column
/// sums vanish identically, the extracted currents sum to zero
/// over contacts up to the continuity residual -- a
/// conservation check the pn-diode tests assert explicitly.
/// Fluxes are evaluated in Slotboom variables (see
/// [`scaled_transport`]) so near-equilibrium cancellation does
/// not bury small net currents.
fn contact_currents(
    mesh: &Mesh,
    problem: &DriftDiffusionProblem,
    thermal: f64,
    state: &State,
) -> Vec<f64> {
    let electron_outflow = particle_outflow(
        mesh,
        problem.electrons,
        &state.potential,
        &state.electrons,
        thermal,
    );
    let hole_outflow =
        particle_outflow(mesh, problem.holes, &state.potential, &state.holes, thermal);
    problem
        .contacts
        .iter()
        .map(|contact| {
            ELEMENTARY_CHARGE
                * contact
                    .nodes
                    .iter()
                    .map(|&node| hole_outflow[node] - electron_outflow[node])
                    .sum::<f64>()
        })
        .collect()
}

/// Charge-neutral equilibrium initial guess at zero bias.
fn equilibrium_guess(problem: &DriftDiffusionProblem, thermal: f64) -> State {
    let mut potential = Vec::with_capacity(problem.net_doping.len());
    let mut electrons = Vec::with_capacity(problem.net_doping.len());
    let mut holes = Vec::with_capacity(problem.net_doping.len());
    for &net in &problem.net_doping {
        let (n, p) = neutral_densities(net, problem.intrinsic_density);
        potential.push(thermal * (net / (2.0 * problem.intrinsic_density)).asinh());
        electrons.push(n);
        holes.push(p);
    }
    State {
        potential,
        electrons,
        holes,
    }
}

/// Solve the steady coupled Poisson/drift-diffusion system.
///
/// `initial` warm-starts continuation from a previous solution
/// of the *same* mesh and problem (typically the same device at
/// a nearby bias); only its fields and contact voltages are
/// read. Without it, iteration starts from the charge-neutral
/// equilibrium guess and ramps from zero bias.
///
/// # Errors
/// Returns [`DriftDiffusionError`] on malformed input, on
/// non-simplicial meshes, on linear-solver failure, and --
/// carrying the final residuals -- when Gummel's loop does not
/// converge within budget at some bias stage.
pub fn solve_drift_diffusion(
    mesh: &Mesh,
    problem: &DriftDiffusionProblem,
    config: &DriftDiffusionConfig,
    initial: Option<&DriftDiffusionSolution>,
) -> Result<DriftDiffusionSolution, DriftDiffusionError> {
    let operators = validate_problem(mesh, problem, config)?;
    let thermal = thermal_voltage(problem.electrons.temperature);
    let num_nodes = mesh.num_nodes();

    let (mut state, start_voltages) = match initial {
        Some(previous) => {
            for (field, values) in [
                ("initial potential", &previous.potential),
                ("initial electron_density", &previous.electron_density),
                ("initial hole_density", &previous.hole_density),
            ] {
                if values.len() != num_nodes {
                    return Err(DriftDiffusionError::DimensionMismatch {
                        field,
                        expected: num_nodes,
                        actual: values.len(),
                    });
                }
                check_all_finite(field, values)?;
            }
            if previous.contact_voltages.len() != problem.contacts.len() {
                return Err(DriftDiffusionError::DimensionMismatch {
                    field: "initial contact_voltages",
                    expected: problem.contacts.len(),
                    actual: previous.contact_voltages.len(),
                });
            }
            (
                State {
                    potential: previous.potential.clone(),
                    electrons: previous.electron_density.clone(),
                    holes: previous.hole_density.clone(),
                },
                previous.contact_voltages.clone(),
            )
        }
        None => (
            equilibrium_guess(problem, thermal),
            vec![0.0; problem.contacts.len()],
        ),
    };
    let target_voltages: Vec<f64> = problem.contacts.iter().map(|c| c.voltage).collect();

    // Bias continuation in the interpolation parameter between
    // start and target voltages, with adaptive substepping: a
    // failed stage retries at half the step from the last
    // certified state instead of failing the whole solve.
    let max_delta = start_voltages
        .iter()
        .zip(&target_voltages)
        .map(|(a, b)| (b - a).abs())
        .fold(0.0f64, f64::max);
    let max_step_fraction = if max_delta > 0.0 {
        (config.max_bias_step / max_delta).min(1.0)
    } else {
        1.0
    };
    // Below this fraction a stage failure is real: subdividing
    // a 50 mV nominal step more than 64-fold means the mesh or
    // the tolerances, not the ramp, are the problem.
    let min_step_fraction = max_step_fraction / 64.0;
    let mut fraction = 0.0;
    let mut step = max_step_fraction;
    let mut iterations = 0usize;
    let mut bias_stages = 0usize;
    let mut final_potential_update = 0.0f64;
    while fraction < 1.0 {
        let next_fraction = (fraction + step).min(1.0);
        let voltages: Vec<f64> = start_voltages
            .iter()
            .zip(&target_voltages)
            .map(|(a, b)| a + (b - a) * next_fraction)
            .collect();
        let mut attempt = state.clone();
        match solve_stage(
            mesh,
            problem,
            &operators,
            config,
            &voltages,
            thermal,
            &mut attempt,
        ) {
            Ok(outcome) => {
                iterations += outcome.sweeps;
                final_potential_update = outcome.potential_update;
                bias_stages += 1;
                state = attempt;
                fraction = next_fraction;
                step = (step * 1.5).min(max_step_fraction);
            }
            Err(error @ DriftDiffusionError::NotConverged { .. }) => {
                if step * 0.5 < min_step_fraction {
                    return Err(error);
                }
                step *= 0.5;
            }
            Err(error) => return Err(error),
        }
    }

    let (poisson_residual, electron_residual, hole_residual) =
        compute_residuals(mesh, problem, &operators, thermal, &state);
    let currents = contact_currents(mesh, problem, thermal, &state);
    check_all_finite("contact currents", &currents)?;
    Ok(DriftDiffusionSolution {
        potential: state.potential,
        electron_density: state.electrons,
        hole_density: state.holes,
        contact_voltages: target_voltages,
        contact_currents: currents,
        iterations,
        bias_stages,
        potential_update: final_potential_update,
        poisson_residual,
        electron_residual,
        hole_residual,
    })
}

#[cfg(test)]
mod tests {
    use super::super::materials::{CarrierKind, pn_junction_built_in_potential};
    use super::*;
    use crate::mesh::rectangular_mesh_triangles;

    /// Symmetric short-base Si pn diode used by every test
    /// below: 4 um long, junction mid-device, `1e22 m^-3`
    /// doping on both sides. The strip is two elements tall
    /// so the solve is quasi-1D but runs the full 2D code.
    struct Diode {
        mesh: Mesh,
        length: f64,
        height: f64,
        junction: f64,
        doping: f64,
        intrinsic: f64,
    }

    fn diode(nx: usize) -> Diode {
        let length = 4.0e-6;
        let height = 8.0e-8;
        let mesh = rectangular_mesh_triangles(0.0, length, 0.0, height, nx, 2);
        Diode {
            mesh,
            length,
            height,
            junction: 0.5 * length,
            doping: 1.0e22,
            intrinsic: 1.0e16,
        }
    }

    impl Diode {
        fn problem(&self, forward_voltage: f64, lifetime: f64) -> DriftDiffusionProblem {
            let net_doping = self
                .mesh
                .nodes
                .iter()
                .map(|node| {
                    if node.x < self.junction {
                        -self.doping
                    } else {
                        self.doping
                    }
                })
                .collect();
            let contact_nodes = |x: f64| -> Vec<usize> {
                self.mesh
                    .nodes
                    .iter()
                    .enumerate()
                    .filter(|(_, node)| (node.x - x).abs() < 1.0e-12)
                    .map(|(index, _)| index)
                    .collect()
            };
            DriftDiffusionProblem {
                electrons: CarrierMaterial {
                    mobility: 0.14,
                    lifetime,
                    temperature: 300.0,
                    kind: CarrierKind::Electron,
                },
                holes: CarrierMaterial {
                    mobility: 0.048,
                    lifetime,
                    temperature: 300.0,
                    kind: CarrierKind::Hole,
                },
                intrinsic_density: self.intrinsic,
                relative_permittivity: 11.7,
                net_doping,
                contacts: vec![
                    OhmicContact {
                        nodes: contact_nodes(0.0),
                        voltage: forward_voltage,
                    },
                    OhmicContact {
                        nodes: contact_nodes(self.length),
                        voltage: 0.0,
                    },
                ],
            }
        }

        /// Current density entering the p contact (`A/m^2`).
        fn current_density(&self, solution: &DriftDiffusionSolution) -> f64 {
            solution.contact_currents[0] / self.height
        }

        /// Shockley short-base current density with
        /// bias-dependent depletion widths -- the analytic
        /// reference this device was chosen to match:
        /// quasi-neutral widths (1.8 um) are far below the
        /// diffusion lengths, and recombination is off or
        /// negligible, so minority profiles are linear between
        /// the depletion edge (law of the junction) and the
        /// ohmic contact (equilibrium density).
        fn shockley_current_density(&self, voltage: f64) -> f64 {
            let thermal = thermal_voltage(300.0);
            let built_in =
                pn_junction_built_in_potential(self.doping, self.doping, self.intrinsic, 300.0);
            let permittivity = 11.7 * VACUUM_PERMITTIVITY;
            let depletion = (2.0 * permittivity * (built_in - voltage) / ELEMENTARY_CHARGE
                * (2.0 / self.doping))
                .sqrt();
            let neutral_width = 0.5 * self.length - 0.5 * depletion;
            let problem = self.problem(0.0, f64::INFINITY);
            let saturation = ELEMENTARY_CHARGE
                * self.intrinsic
                * self.intrinsic
                * (problem.electrons.diffusivity() + problem.holes.diffusivity())
                / (self.doping * neutral_width);
            saturation * ((voltage / thermal).exp() - 1.0)
        }

        /// Node nearest to `x` on the bottom row (`y = 0`).
        fn node_at(&self, x: f64) -> usize {
            self.mesh
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, node)| node.y < 1.0e-12)
                .min_by(|(_, a), (_, b)| (a.x - x).abs().total_cmp(&(b.x - x).abs()))
                .map(|(index, _)| index)
                .expect("bottom row exists")
        }

        fn solve(
            &self,
            voltage: f64,
            lifetime: f64,
            initial: Option<&DriftDiffusionSolution>,
        ) -> DriftDiffusionSolution {
            self.solve_with(voltage, lifetime, &DriftDiffusionConfig::default(), initial)
        }

        fn solve_with(
            &self,
            voltage: f64,
            lifetime: f64,
            config: &DriftDiffusionConfig,
            initial: Option<&DriftDiffusionSolution>,
        ) -> DriftDiffusionSolution {
            solve_drift_diffusion(
                &self.mesh,
                &self.problem(voltage, lifetime),
                config,
                initial,
            )
            .unwrap_or_else(|error| panic!("diode solve at {voltage} V failed: {error}"))
        }
    }

    #[test]
    fn contact_state_satisfies_neutrality_and_mass_action() {
        for net in [-1.0e23, -1.0e20, 0.0, 5.0e21, 1.0e23] {
            let (n, p) = neutral_densities(net, 1.0e16);
            assert!((n - p - net).abs() <= 1.0e-12 * net.abs().max(1.0e16));
            assert!(((n * p) / 1.0e32 - 1.0).abs() < 1.0e-12);
            assert!(n > 0.0 && p > 0.0);
        }
    }

    #[test]
    fn equilibrium_has_flat_quasi_fermi_levels_and_built_in_potential() {
        let diode = diode(100);
        let solution = diode.solve(0.0, f64::INFINITY, None);
        let saturation = diode.shockley_current_density(-0.3).abs();
        // No terminal current at equilibrium, to a small
        // fraction of the saturation scale (the current is a
        // near-cancellation of exchange fluxes; see module
        // docs on extraction conditioning).
        assert!(
            diode.current_density(&solution).abs() < 0.05 * saturation,
            "equilibrium current density {:e} vs Js {saturation:e}",
            diode.current_density(&solution),
        );
        // Quasi-neutral plateaus: majority density equals
        // doping, mass action holds, and the plateau
        // potential difference is the built-in potential.
        let thermal = thermal_voltage(300.0);
        let built_in =
            pn_junction_built_in_potential(diode.doping, diode.doping, diode.intrinsic, 300.0);
        let p_side = diode.node_at(0.5e-6);
        let n_side = diode.node_at(3.5e-6);
        for (node, majority_is_hole) in [(p_side, true), (n_side, false)] {
            let (majority, minority) = if majority_is_hole {
                (solution.hole_density[node], solution.electron_density[node])
            } else {
                (solution.electron_density[node], solution.hole_density[node])
            };
            assert!(
                (majority / diode.doping - 1.0).abs() < 0.01,
                "majority {majority:e} vs doping {:e}",
                diode.doping,
            );
            let mass_action = majority * minority / (diode.intrinsic * diode.intrinsic);
            assert!(
                (mass_action - 1.0).abs() < 0.01,
                "np/ni^2 = {mass_action} in quasi-neutral region"
            );
        }
        let plateau = solution.potential[n_side] - solution.potential[p_side];
        assert!(
            (plateau - built_in).abs() < 2.0 * thermal,
            "plateau difference {plateau} vs V_bi {built_in}"
        );
    }

    /// The headline C4 validation: terminal I-V of a short-base
    /// pn diode against the analytic Shockley law with
    /// bias-dependent depletion widths (see
    /// `shockley_current_density`). Forward biases are reached
    /// by warm-started continuation, exactly how a caller
    /// sweeps a device; reverse points are cold solves.
    #[test]
    fn pn_diode_iv_matches_shockley_short_base() {
        let diode = diode(100);
        let thermal = thermal_voltage(300.0);
        let mut previous: Option<DriftDiffusionSolution> = None;
        let mut forward: Vec<(f64, f64)> = Vec::new();
        for voltage in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6] {
            let solution = diode.solve(voltage, f64::INFINITY, previous.as_ref());
            let current = diode.current_density(&solution);
            let reference = diode.shockley_current_density(voltage);
            let ratio = current / reference;
            // The analytic model is the depletion-approximation
            // short-base law; its own error vs the full
            // drift-diffusion solution is a few percent at the
            // highest bias (series drop and high-injection
            // onset are absent from it). Bands are set from the
            // mesh-refined values, with margin.
            let (lo, hi) = if voltage <= 0.5 {
                (0.95, 1.05)
            } else {
                (0.92, 1.05)
            };
            assert!(
                (lo..=hi).contains(&ratio),
                "V={voltage}: J={current:e} vs Shockley {reference:e} (ratio {ratio:.4})"
            );
            forward.push((voltage, current));
            previous = Some(solution);
        }
        // Ideality factor from the 0.3-0.5 V slope must be 1
        // (pure diffusion current, recombination off).
        let slope = (forward[4].1 / forward[2].1).ln() / ((forward[4].0 - forward[2].0) / thermal);
        assert!(
            (slope - 1.0).abs() < 0.02,
            "ideality slope dlnJ/d(V/Vt) = {slope:.4}, expected 1"
        );
        // Reverse saturation: same law, wider band. The
        // reverse current is a ~1e-13-relative difference of
        // majority-carrier exchange fluxes at the contacts, so
        // its extraction noise in f64 is percent-to-ten-percent
        // (measured by warm-restart scatter); the band reflects
        // that qualified envelope, not solver slack -- the
        // certified equation residuals are unchanged.
        for voltage in [-0.1, -0.3] {
            let solution = diode.solve(voltage, f64::INFINITY, None);
            let current = diode.current_density(&solution);
            let reference = diode.shockley_current_density(voltage);
            let ratio = current / reference;
            assert!(
                (0.85..=1.15).contains(&ratio),
                "V={voltage}: J={current:e} vs Shockley {reference:e} (ratio {ratio:.4})"
            );
            assert!(current < 0.0, "reverse current must leave the p contact");
        }
    }

    #[test]
    fn forward_current_is_conservative_positive_and_warm_start_consistent() {
        let diode = diode(100);
        let cold = diode.solve(0.6, f64::INFINITY, None);
        // Discrete conservation: terminal currents sum to zero.
        let total: f64 = cold.contact_currents.iter().sum();
        assert!(
            total.abs() <= 1.0e-9 * cold.contact_currents[0].abs(),
            "contact currents sum to {total:e} vs {:e}",
            cold.contact_currents[0],
        );
        // SG M-matrix positivity at ~23 Vt forward bias, the
        // regime where the plain Galerkin forms oscillate.
        assert!(cold.electron_density.iter().all(|&n| n >= 0.0));
        assert!(cold.hole_density.iter().all(|&p| p >= 0.0));
        assert!(cold.contact_currents[0] > 0.0);
        assert!(cold.contact_currents[1] < 0.0);
        // Warm-started continuation reaches the same solution.
        let mid = diode.solve(0.3, f64::INFINITY, None);
        let warm = diode.solve(0.6, f64::INFINITY, Some(&mid));
        let relative = (diode.current_density(&warm) / diode.current_density(&cold) - 1.0).abs();
        assert!(
            relative < 0.005,
            "warm vs cold forward current differ by {relative:.2e}"
        );
    }

    #[test]
    fn forward_current_converges_under_mesh_refinement() {
        let currents: Vec<f64> = [50usize, 100, 200]
            .iter()
            .map(|&nx| {
                let diode = diode(nx);
                let solution = diode.solve(0.5, f64::INFINITY, None);
                diode.current_density(&solution)
            })
            .collect();
        let change = |a: f64, b: f64| ((a - b) / b).abs();
        let coarse = change(currents[1], currents[0]);
        let fine = change(currents[2], currents[1]);
        assert!(
            fine < coarse,
            "refinement changes must shrink: 50->100 {coarse:.2e}, 100->200 {fine:.2e} ({currents:?})"
        );
        assert!(fine < 0.01, "100->200 change {fine:.2e} exceeds 1%");
    }

    #[test]
    fn srh_recombination_adds_depletion_current() {
        // With midgap SRH active, depletion-region
        // recombination (forward) and generation (reverse)
        // add current on top of the ideal diffusion law --
        // the textbook ideality-2 mechanism. Signs and
        // ordering in lifetime are the physical oracle here.
        let diode = diode(100);
        let ideal_forward = diode.current_density(&diode.solve(0.2, f64::INFINITY, None));
        let srh_forward = diode.current_density(&diode.solve(0.2, 1.0e-7, None));
        assert!(
            srh_forward > 1.2 * ideal_forward,
            "SRH forward {srh_forward:e} must exceed ideal {ideal_forward:e}"
        );
        let ideal_reverse = diode.current_density(&diode.solve(-0.3, f64::INFINITY, None));
        let srh_reverse = diode.current_density(&diode.solve(-0.3, 1.0e-6, None));
        assert!(
            srh_reverse < 2.0 * ideal_reverse,
            "SRH generation must deepen reverse current: {srh_reverse:e} vs {ideal_reverse:e}"
        );
        // Shorter lifetime, more generation current.
        let shorter_reverse = diode.current_density(&diode.solve(-0.3, 1.0e-7, None));
        assert!(
            shorter_reverse < srh_reverse,
            "tau=1e-7 reverse {shorter_reverse:e} must exceed tau=1e-6 {srh_reverse:e}"
        );
    }

    #[test]
    fn nonconvergence_is_a_typed_error_not_a_fake_solution() {
        let diode = diode(20);
        let problem = diode.problem(0.5, f64::INFINITY);
        let impossible = DriftDiffusionConfig {
            max_iterations: 1,
            potential_tolerance: 1.0e-14,
            residual_tolerance: 1.0e-14,
            max_bias_step: 10.0,
            ..DriftDiffusionConfig::default()
        };
        let error = solve_drift_diffusion(&diode.mesh, &problem, &impossible, None)
            .expect_err("one sweep cannot reach 1e-14 from a cold start");
        assert!(
            matches!(error, DriftDiffusionError::NotConverged { .. }),
            "expected NotConverged, got {error:?}"
        );
    }

    #[test]
    fn malformed_problems_are_rejected_with_typed_errors() {
        let diode = diode(10);
        let config = DriftDiffusionConfig::default();

        let mut no_contacts = diode.problem(0.0, f64::INFINITY);
        no_contacts.contacts.clear();
        assert_eq!(
            solve_drift_diffusion(&diode.mesh, &no_contacts, &config, None),
            Err(DriftDiffusionError::NoContacts)
        );

        let mut duplicate = diode.problem(0.0, f64::INFINITY);
        let shared = duplicate.contacts[0].nodes[0];
        duplicate.contacts[1].nodes.push(shared);
        assert_eq!(
            solve_drift_diffusion(&diode.mesh, &duplicate, &config, None),
            Err(DriftDiffusionError::DuplicateContactNode { node: shared })
        );

        let mut short_doping = diode.problem(0.0, f64::INFINITY);
        short_doping.net_doping.pop();
        assert!(matches!(
            solve_drift_diffusion(&diode.mesh, &short_doping, &config, None),
            Err(DriftDiffusionError::DimensionMismatch {
                field: "net_doping",
                ..
            })
        ));

        let mut wrong_kind = diode.problem(0.0, f64::INFINITY);
        wrong_kind.electrons.kind = CarrierKind::Hole;
        assert!(matches!(
            solve_drift_diffusion(&diode.mesh, &wrong_kind, &config, None),
            Err(DriftDiffusionError::InvalidInput { field: "electrons" })
        ));

        // Tensor-product elements are rejected, not panicked on
        // (the SG assembler itself panics; the driver must not
        // reach it with a quad mesh).
        let quad_mesh = crate::mesh::unit_square_quads(2);
        let quad_problem = DriftDiffusionProblem {
            electrons: CarrierMaterial {
                mobility: 0.14,
                lifetime: 1.0e-6,
                temperature: 300.0,
                kind: CarrierKind::Electron,
            },
            holes: CarrierMaterial {
                mobility: 0.048,
                lifetime: 1.0e-6,
                temperature: 300.0,
                kind: CarrierKind::Hole,
            },
            intrinsic_density: 1.0e16,
            relative_permittivity: 11.7,
            net_doping: vec![1.0e22; quad_mesh.num_nodes()],
            contacts: vec![OhmicContact {
                nodes: vec![0],
                voltage: 0.0,
            }],
        };
        assert!(matches!(
            solve_drift_diffusion(&quad_mesh, &quad_problem, &config, None),
            Err(DriftDiffusionError::UnsupportedElement { .. })
        ));
    }

    /// Newton variables reproducing a converged solution's
    /// densities (quasi-Fermi levels from logarithms).
    fn vars_from_solution(
        solution: &DriftDiffusionSolution,
        intrinsic: f64,
        thermal: f64,
    ) -> NewtonVars {
        NewtonVars {
            potential: solution.potential.clone(),
            phi_electron: solution
                .potential
                .iter()
                .zip(&solution.electron_density)
                .map(|(psi, n)| psi - thermal * (n.max(intrinsic * 1e-30) / intrinsic).ln())
                .collect(),
            phi_hole: solution
                .potential
                .iter()
                .zip(&solution.hole_density)
                .map(|(psi, p)| psi + thermal * (p.max(intrinsic * 1e-30) / intrinsic).ln())
                .collect(),
        }
    }

    #[test]
    fn newton_residual_agrees_with_assembled_sg_path() {
        // The Newton operators are assembled edge-by-edge; the
        // certified residuals come from the independent
        // assembled-SG path. At a converged Gummel solution
        // both must report the same (tiny) scaled residuals --
        // this pins the two assemblies against each other.
        let diode = diode(50);
        let problem = diode.problem(0.3, 1.0e-7);
        let config = DriftDiffusionConfig {
            strategy: CouplingStrategy::Newton,
            ..DriftDiffusionConfig::default()
        };
        let operators = validate_problem(&diode.mesh, &problem, &config).unwrap();
        let solution = diode.solve(0.3, 1.0e-7, None);
        let thermal = thermal_voltage(300.0);
        let vars = vars_from_solution(&solution, diode.intrinsic, thermal);
        let evaluation = newton_evaluate(&problem, &operators, thermal, &vars, false);
        assert!(
            evaluation.merit < 1.0e-10,
            "Newton merit at converged solution: {:.3e}",
            evaluation.merit
        );
    }

    #[test]
    fn newton_jacobian_matches_finite_differences() {
        // Analytic coupled Jacobian vs central finite
        // differences of the coupled residual, at a biased
        // state with SRH active so every block (Poisson,
        // Bernoulli-derivative potential coupling, SRH density
        // derivatives, Slotboom phi blocks) is exercised.
        let diode = diode(4);
        let problem = diode.problem(0.2, 1.0e-7);
        let config = DriftDiffusionConfig {
            strategy: CouplingStrategy::Newton,
            ..DriftDiffusionConfig::default()
        };
        let operators = validate_problem(&diode.mesh, &problem, &config).unwrap();
        let solution = diode.solve(0.2, 1.0e-7, None);
        let thermal = thermal_voltage(300.0);
        let vars = vars_from_solution(&solution, diode.intrinsic, thermal);
        let n = vars.potential.len();
        let evaluation = newton_evaluate(&problem, &operators, thermal, &vars, true);
        let jacobian = evaluation.jacobian.expect("jacobian requested");
        let mut analytic: std::collections::HashMap<(usize, usize), f64> =
            std::collections::HashMap::new();
        for row in 0..jacobian.num_rows {
            for slot in jacobian.row_ptrs[row]..jacobian.row_ptrs[row + 1] {
                *analytic
                    .entry((row, jacobian.col_indices[slot]))
                    .or_insert(0.0) += jacobian.values[slot];
            }
        }
        let pack = |v: &NewtonVars| -> Vec<f64> {
            let mut x = v.potential.clone();
            x.extend_from_slice(&v.phi_electron);
            x.extend_from_slice(&v.phi_hole);
            x
        };
        let unpack = |x: &[f64]| -> NewtonVars {
            NewtonVars {
                potential: x[..n].to_vec(),
                phi_electron: x[n..2 * n].to_vec(),
                phi_hole: x[2 * n..].to_vec(),
            }
        };
        let x = pack(&vars);
        let mut worst = 0.0f64;
        let mut worst_at = (0, 0);
        // Contact rows are overwritten by Dirichlet elimination
        // in the actual solve, and their residuals are the
        // (huge) terminal fluxes whose finite differences
        // cancel catastrophically; the derivative formulas are
        // the same code path as the free rows, so the check
        // runs on free rows only.
        let is_free = |row: usize| operators.contact_of_node[row % n].is_none();
        for k in 0..3 * n {
            let h = 3.0e-7 * (1.0 + x[k].abs());
            let mut x_plus = x.clone();
            let mut x_minus = x.clone();
            x_plus[k] += h;
            x_minus[k] -= h;
            let f_plus =
                newton_evaluate(&problem, &operators, thermal, &unpack(&x_plus), false).residual;
            let f_minus =
                newton_evaluate(&problem, &operators, thermal, &unpack(&x_minus), false).residual;
            let col_scale = (0..3 * n)
                .map(|row| analytic.get(&(row, k)).copied().unwrap_or(0.0).abs())
                .fold(0.0f64, f64::max);
            for row in (0..3 * n).filter(|&row| is_free(row)) {
                let fd = (f_plus[row] - f_minus[row]) / (2.0 * h);
                let exact = analytic.get(&(row, k)).copied().unwrap_or(0.0);
                let ratio = (fd - exact).abs() / col_scale.max(1.0e-30);
                if ratio > worst {
                    worst = ratio;
                    worst_at = (row, k);
                }
            }
        }
        assert!(
            worst < 1.0e-4,
            "worst FD Jacobian deviation {worst:.3e} at {:?}",
            worst_at
        );
    }

    #[test]
    fn pn_diode_iv_matches_shockley_with_newton() {
        // Same analytic oracle as the Gummel I-V test, through
        // the full-Newton strategy; additionally the two
        // strategies must land on the same discrete solution.
        let diode = diode(100);
        let newton = DriftDiffusionConfig {
            strategy: CouplingStrategy::Newton,
            ..DriftDiffusionConfig::default()
        };
        for voltage in [0.2, 0.4, 0.5, 0.6] {
            let solution = diode.solve_with(voltage, f64::INFINITY, &newton, None);
            let ratio = diode.current_density(&solution) / diode.shockley_current_density(voltage);
            let (lo, hi) = if voltage <= 0.5 {
                (0.95, 1.05)
            } else {
                (0.92, 1.05)
            };
            assert!(
                (lo..=hi).contains(&ratio),
                "Newton V={voltage}: ratio {ratio:.4} outside [{lo}, {hi}]"
            );
        }
        for voltage in [-0.1, -0.3] {
            let solution = diode.solve_with(voltage, f64::INFINITY, &newton, None);
            let ratio = diode.current_density(&solution) / diode.shockley_current_density(voltage);
            // Same f64 extraction-conditioning envelope as the
            // Gummel path: Newton changes the solver, not the
            // conditioning of the contact-flux difference.
            assert!(
                (0.85..=1.15).contains(&ratio),
                "Newton V={voltage}: ratio {ratio:.4} outside reverse envelope"
            );
        }
        let gummel = diode.solve(0.5, f64::INFINITY, None);
        let newton_solution = diode.solve_with(0.5, f64::INFINITY, &newton, None);
        let agreement =
            (diode.current_density(&newton_solution) / diode.current_density(&gummel) - 1.0).abs();
        assert!(
            agreement < 0.005,
            "Newton vs Gummel forward current differ by {agreement:.2e}"
        );
    }

    #[test]
    fn newton_solves_single_stage_forward_bias() {
        // One bias stage straight to 0.6 V (continuation
        // effectively disabled): relaxed Gummel pre-sweeps plus
        // damped Newton must still converge, to the same
        // solution the ramped solve reaches.
        let diode = diode(100);
        let single_stage = DriftDiffusionConfig {
            strategy: CouplingStrategy::Newton,
            max_bias_step: 10.0,
            ..DriftDiffusionConfig::default()
        };
        let direct = diode.solve_with(0.6, f64::INFINITY, &single_stage, None);
        assert_eq!(direct.bias_stages, 1);
        let ramped = diode.solve_with(
            0.6,
            f64::INFINITY,
            &DriftDiffusionConfig {
                strategy: CouplingStrategy::Newton,
                ..DriftDiffusionConfig::default()
            },
            None,
        );
        let agreement =
            (diode.current_density(&direct) / diode.current_density(&ramped) - 1.0).abs();
        assert!(
            agreement < 0.005,
            "single-stage vs ramped Newton differ by {agreement:.2e}"
        );
    }
}
