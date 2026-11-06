//! Permanent-magnet bias with explicit monotone steel B–H data.
//!
//! Named overrides replace constant permeability only in nonremanent regions.
//! The permanent magnets retain their linear recoil law and true remanence
//! source. Small-signal fields use the full local tensor dH/dB at the solved
//! bias, rather than a scalar permeability or a fresh zero-bias material solve.
//! Curves are declared inputs, with no implied measurement or JBL calibration.
//! Final quadrature samples outside a supplied curve's B range are refused.
//! Hysteresis, eddy currents, demagnetization and moving-geometry forces remain
//! outside this static model. BL reports only the axial Lorentz contribution.

// Rust guideline compliant 2026-10-09
use super::{Geometry, MotorError, Resolution, build_mesh_with_grading, source_vectors};
use serde::{Deserialize, Serialize};
use sonium_fem::boundary::generic::{FemSystem, try_apply_homogeneous_dirichlet_dofs};
use sonium_fem::physics::electromagnetics::magnetostatics::{
    AxisymmetricNonlinearMagneticProblem, BhCurve, MU_0, MagneticConstitutiveLaw,
};
use sonium_solvers::traits::LinearOperator;
use std::collections::BTreeMap;

// Preserve the linear extractor's publication gate, with a stricter Newton target.
const RESIDUAL_GATE: f64 = 1e-9;
const NEWTON_TARGET: f64 = 1e-10;
const CLOSURE_GATE: f64 = 1e-8;

/// Named material data, retained verbatim in the extraction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Material {
    /// Exact geometry region name; duplicate overrides are rejected.
    pub region: String,
    /// Origin and subsequent strictly increasing (B tesla, H ampere/meter) pairs.
    pub bh_points_t_a_per_m: Vec<(f64, f64)>,
    /// Declared data origin, including whether it is assumed or measured.
    pub provenance: String,
}

/// Bounded continuation and Newton work budgets.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Equal steps ramping remanence and declared DC currents together.
    pub continuation_steps: usize,
    /// Maximum Newton corrections per continuation step.
    pub maximum_iterations: usize,
    /// Maximum halvings in residual backtracking per correction.
    pub maximum_backtracks: usize,
    /// Optional exterior-air grading scale, in meters; physical assembly cells stay uniform.
    ///
    /// For outward distance d, coordinates are uniform in log(1+d/scale). The
    /// first outward step is at most the resolution's maximum cell size.
    /// Domain and grading sensitivity require separate qualification. Omission
    /// retains the original uniform mesh and its serialized configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exterior_grading_length_m: Option<f64>,
    /// Optional smaller strip subdivision count for a fresh coarse bias solve.
    ///
    /// Its cell-size bound scales by the fine/coarse subdivision ratio. The
    /// coarse extraction is retained in the result, then P1-interpolated onto
    /// the fine mesh. Fine Newton starts at full source strength and must meet
    /// the same residual/work gates. Continuation is applied to the coarse solve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bias_initialization_subdivisions: Option<usize>,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            continuation_steps: 8,
            maximum_iterations: 60,
            maximum_backtracks: 20,
            exterior_grading_length_m: None,
            bias_initialization_subdivisions: None,
        }
    }
}

/// Accepted nonlinear iteration, including each continuation step's initial residual.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Iteration {
    /// Applied fraction of all bias sources.
    pub load_fraction: f64,
    /// Residual norm divided by the constrained applied-source norm.
    pub true_relative_residual: f64,
    /// Accepted Newton step length; zero denotes the step's initial state.
    pub step_length: f64,
}

/// Nonlinear bias potential and distinct constitutive work quantities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bias {
    /// Nodal azimuthal potential, in tesla meters.
    pub potential_atheta_tm: Vec<f64>,
    /// True residual at the final source level.
    pub true_relative_residual: f64,
    /// All accepted continuation/Newton states.
    pub iterations: Vec<Iteration>,
    /// Integral of the declared constitutive energy, excluding remanence work.
    pub constitutive_energy_j: f64,
    /// Integral of B dot H minus constitutive energy; excludes remanence work.
    pub constitutive_coenergy_j: f64,
    /// Integral of B dot H, not twice the nonlinear energy.
    pub constitutive_work_j: f64,
    /// Permanent-magnet weak source dotted with the solved potential.
    pub remanence_source_work_j: f64,
    /// DC winding weak source dotted with the solved potential.
    pub current_source_work_j: f64,
    /// Relative stationarity defect: constitutive work versus total source work.
    pub work_relative_defect: f64,
}

/// Incremental potential and energy about the actual magnetic bias.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Increment {
    /// Derivative of nodal potential with respect to one winding's current.
    pub potential_atheta_tm_per_a: Vec<f64>,
    /// True residual of the constrained tangent system.
    pub true_relative_residual: f64,
    /// Integral of delta B dot (dH/dB at bias) delta B divided by two.
    pub differential_energy_j_per_a2: f64,
    /// Half the winding source dotted with the incremental potential.
    pub source_work_half_j_per_a2: f64,
    /// Relative difference between independently integrated and assembled work.
    pub energy_relative_defect: f64,
}

/// Sampled B range for an explicit nonlinear material.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialRange {
    /// Geometry region name.
    pub region: String,
    /// Maximum at assembly quadrature points; not a certified continuous peak.
    pub sampled_maximum_b_t: f64,
    /// Last B value of the supplied table; no final-state extrapolation is accepted.
    pub supplied_maximum_b_t: f64,
}

/// Shared field, bias provenance and differential winding matrix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Extraction {
    /// Exact geometry; overridden constant permeabilities remain visible as unused inputs.
    pub geometry: Geometry,
    /// Mesh and quadrature settings.
    pub resolution: Resolution,
    /// Explicit named nonlinear material overrides.
    pub materials: Vec<Material>,
    /// Actual nonlinear solver budgets.
    pub config: Config,
    /// Declared DC winding currents defining the operating point.
    pub bias_current_a: [f64; 2],
    /// Meridional nodes, in meters.
    pub positions_rz_m: Vec<[f64; 2]>,
    /// P1 triangle connectivity.
    pub triangles: Vec<[usize; 3]>,
    /// Air0, named regions1..N, winding1001/1002.
    pub element_markers: Vec<i32>,
    /// Solved nonlinear bias.
    pub bias: Bias,
    /// Separate one-ampere derivatives about this bias.
    pub unit_current: [Increment; 2],
    /// Signed axial Lorentz force per ampere, excluding reluctance forces.
    pub lorentz_force_factor_tm: [f64; 2],
    /// Total bias flux linkage, including declared DC currents.
    pub bias_flux_linkage_wb: [f64; 2],
    /// Full differential matrix d(flux linkage_i)/d(current_j), in henries.
    pub differential_inductance_h: [[f64; 2]; 2],
    /// Raw off-diagonal mismatch divided by sqrt(L11 L22); no symmetrization.
    pub reciprocity_relative_defect: f64,
    /// Final quadrature sample checks against the supplied material ranges.
    pub material_ranges: Vec<MaterialRange>,
    /// Fresh coarse extraction used only to initialize fine Newton, when requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initialization: Option<Box<Extraction>>,
}

fn error(e: impl std::fmt::Display) -> MotorError {
    MotorError::Solve(e.to_string())
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
fn norm(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |n, x| n.hypot(*x))
}
fn relative(a: f64, b: f64) -> f64 {
    let scale = a.abs().max(b.abs());
    if scale == 0.0 {
        0.0
    } else {
        (a - b).abs() / scale
    }
}
fn direct_config() -> sonium_solvers::SparseDirectConfig {
    sonium_solvers::SparseDirectConfig {
        matrix_class: sonium_solvers::MatrixClass::SymmetricPositiveDefinite,
        method: sonium_solvers::SparseDirectMethod::SimplicialCholesky,
        ordering: sonium_solvers::Ordering::Auto,
        ..Default::default()
    }
}

/// Solve a remanent nonlinear bias and its two independent winding derivatives.
///
/// The curve's last segment may be used during Newton trials, but final samples
/// must lie inside the supplied B range. No automatic measured-data claim or
/// reduced-model promotion is made. All accepted sources share one field domain.
///
/// # Errors
/// Rejects invalid/ambiguous material overrides, source/budget errors, failed
/// Newton or tangent solves, out-of-range final samples and closure failures.
pub fn extract(
    geometry: &Geometry,
    resolution: Resolution,
    materials: &[Material],
    bias_current_a: [f64; 2],
    config: Config,
) -> Result<Extraction, MotorError> {
    geometry.validate()?;
    if materials.len() > geometry.regions.len()
        || bias_current_a.iter().any(|x| !x.is_finite())
        || !(1..=64).contains(&config.continuation_steps)
        || !(1..=128).contains(&config.maximum_iterations)
        || !(1..=32).contains(&config.maximum_backtracks)
        || config
            .bias_initialization_subdivisions
            .is_some_and(|n| n == 0 || n >= resolution.subdivisions_per_strip)
    {
        return Err(MotorError::InvalidGeometry);
    }
    let mut laws = BTreeMap::new();
    for marker in [0, 1001, 1002] {
        laws.insert(
            marker,
            MagneticConstitutiveLaw::linear(MU_0).map_err(error)?,
        );
    }
    for (i, region) in geometry.regions.iter().enumerate() {
        laws.insert(
            (i + 1) as i32,
            MagneticConstitutiveLaw::linear(MU_0 * region.relative_permeability).map_err(error)?,
        );
    }
    let mut overrides = Vec::new();
    for material in materials {
        let i = geometry
            .regions
            .iter()
            .position(|r| r.name == material.region)
            .ok_or_else(|| {
                MotorError::Extraction(format!("unknown B-H region {}", material.region))
            })?;
        if overrides.contains(&i)
            || geometry.regions[i].remanence_rz_t != [0.0; 2]
            || material.provenance.trim().is_empty()
            || material.provenance.len() > 4096
            || material.bh_points_t_a_per_m.len() > 4096
        {
            return Err(MotorError::Extraction(
                "duplicate, remanent or invalid B-H override".into(),
            ));
        }
        let curve = BhCurve::new(material.bh_points_t_a_per_m.clone()).map_err(error)?;
        laws.insert((i + 1) as i32, MagneticConstitutiveLaw::Nonlinear(curve));
        overrides.push(i);
    }
    let (mesh, constrained) =
        build_mesh_with_grading(geometry, resolution, config.exterior_grading_length_m)?;
    let problem = AxisymmetricNonlinearMagneticProblem {
        mesh,
        materials: laws,
        azimuthal_current_density_a_per_m2: BTreeMap::new(),
        quadrature_order: resolution.quadrature_order,
    };
    let (mut pm_rhs, mut coil_rhs) = source_vectors(&problem, geometry);
    for rhs in std::iter::once(&mut pm_rhs).chain(coil_rhs.iter_mut()) {
        for &dof in &constrained {
            rhs[dof] = 0.0;
        }
    }
    let total_rhs: Vec<_> = pm_rhs
        .iter()
        .enumerate()
        .map(|(i, p)| p + coil_rhs[0][i] * bias_current_a[0] + coil_rhs[1][i] * bias_current_a[1])
        .collect();
    if total_rhs.iter().any(|x| !x.is_finite()) || !norm(&total_rhs).is_finite() {
        return Err(MotorError::Extraction("nonfinite bias source".into()));
    }
    let initialization = if let Some(subdivisions) = config.bias_initialization_subdivisions {
        let coarse_resolution = Resolution {
            maximum_cell_size_m: resolution.maximum_cell_size_m
                * resolution.subdivisions_per_strip as f64
                / subdivisions as f64,
            subdivisions_per_strip: subdivisions,
            ..resolution
        };
        Some(Box::new(extract(
            geometry,
            coarse_resolution,
            materials,
            bias_current_a,
            Config {
                bias_initialization_subdivisions: None,
                ..config
            },
        )?))
    } else {
        None
    };
    let mut potential = initialization.as_ref().map_or_else(
        || vec![0.0; problem.num_dofs()],
        |coarse| prolongate_bias(coarse, &problem.mesh),
    );
    for &dof in &constrained {
        potential[dof] = 0.0;
    }
    let mut iterations = Vec::new();
    let first_step = if initialization.is_some() {
        config.continuation_steps
    } else {
        1
    };
    for step in first_step..=config.continuation_steps {
        let load = step as f64 / config.continuation_steps as f64;
        let source_norm = norm(&total_rhs) * load;
        let scaled = |r: &[f64]| {
            if source_norm == 0.0 {
                norm(r)
            } else {
                norm(r) / source_norm
            }
        };
        let mut accepted_length = 0.0;
        let mut converged = false;
        for iteration in 0..=config.maximum_iterations {
            let (mut residual, tangent) = problem.assemble(&potential, 1.0).map_err(error)?;
            for (r, f) in residual.iter_mut().zip(&total_rhs) {
                *r -= load * f;
            }
            for &dof in &constrained {
                residual[dof] = 0.0;
            }
            let value = scaled(&residual);
            iterations.push(Iteration {
                load_fraction: load,
                true_relative_residual: value,
                step_length: accepted_length,
            });
            if value.is_finite() && value <= NEWTON_TARGET {
                converged = true;
                break;
            }
            if !value.is_finite() || iteration == config.maximum_iterations {
                break;
            }
            let mut system = FemSystem::try_new(tangent, residual.iter().map(|x| -x).collect())
                .map_err(error)?;
            try_apply_homogeneous_dirichlet_dofs(&mut system, &constrained).map_err(error)?;
            let factor =
                sonium_solvers::factorize_sparse(&system.matrix.to_csr(), &direct_config(), None)
                    .map_err(error)?;
            let correction = factor.solve(&system.rhs).map_err(error)?;
            let mut length = 1.0;
            let mut accepted = None;
            for _ in 0..=config.maximum_backtracks {
                let candidate: Vec<_> = potential
                    .iter()
                    .zip(&correction)
                    .map(|(a, d)| a + length * d)
                    .collect();
                if candidate.iter().all(|x| x.is_finite()) {
                    let (mut r, _) = problem.assemble(&candidate, 1.0).map_err(error)?;
                    for (r, f) in r.iter_mut().zip(&total_rhs) {
                        *r -= load * f;
                    }
                    for &dof in &constrained {
                        r[dof] = 0.0;
                    }
                    if scaled(&r) < value * (1.0 - 1e-4 * length) {
                        accepted = Some(candidate);
                        break;
                    }
                }
                length *= 0.5;
            }
            potential = accepted.ok_or_else(|| {
                MotorError::Solve(format!(
                    "nonlinear backtracking failed at load {load}, residual {value:.6e}"
                ))
            })?;
            accepted_length = length;
        }
        if !converged {
            return Err(MotorError::Solve(format!(
                "nonlinear iteration budget exhausted at load {load}"
            )));
        }
    }
    let states = problem.quadrature_state(&potential).map_err(error)?;
    let mut material_ranges = Vec::new();
    for (material, &i) in materials.iter().zip(&overrides) {
        let peak = states
            .iter()
            .filter(|s| s.marker == (i + 1) as i32)
            .map(|s| s.flux_density_rz_t[0].hypot(s.flux_density_rz_t[1]))
            .fold(0.0_f64, f64::max);
        let limit = material
            .bh_points_t_a_per_m
            .last()
            .ok_or(MotorError::InvalidGeometry)?
            .0;
        if !peak.is_finite() || peak > limit {
            return Err(MotorError::Extraction(format!(
                "B-H range exceeded in {}: sampled {peak} T > supplied {limit} T",
                material.region
            )));
        }
        material_ranges.push(MaterialRange {
            region: material.region.clone(),
            sampled_maximum_b_t: peak,
            supplied_maximum_b_t: limit,
        });
    }
    let constitutive_energy_j = states
        .iter()
        .map(|s| s.energy_density_j_per_m3 * s.integration_weight_m3)
        .sum();
    let constitutive_coenergy_j = states
        .iter()
        .map(|s| s.coenergy_density_j_per_m3 * s.integration_weight_m3)
        .sum();
    let constitutive_work_j = states
        .iter()
        .map(|s| dot(&s.flux_density_rz_t, &s.field_strength_rz_a_per_m) * s.integration_weight_m3)
        .sum();
    let remanence_source_work_j = dot(&pm_rhs, &potential);
    let source_work = dot(&total_rhs, &potential);
    let work_relative_defect = relative(constitutive_work_j, source_work);
    if [
        constitutive_energy_j,
        constitutive_coenergy_j,
        constitutive_work_j,
        remanence_source_work_j,
        source_work,
        work_relative_defect,
    ]
    .iter()
    .any(|x| !x.is_finite())
        || work_relative_defect > CLOSURE_GATE
    {
        return Err(MotorError::Extraction(format!(
            "nonlinear work defect {work_relative_defect:.6e}"
        )));
    }
    let (_, tangent) = problem.assemble(&potential, 1.0).map_err(error)?;
    let mut system = FemSystem::try_new(tangent, vec![0.0; problem.num_dofs()]).map_err(error)?;
    try_apply_homogeneous_dirichlet_dofs(&mut system, &constrained).map_err(error)?;
    let csr = system.matrix.to_csr();
    let factor = sonium_solvers::factorize_sparse(&csr, &direct_config(), None).map_err(error)?;
    let increment = |rhs: &[f64]| -> Result<Increment, MotorError> {
        let mut a = factor.solve(rhs).map_err(error)?;
        // Same-factor refinement corrects roundoff without changing acceptance.
        for _ in 0..3 {
            let residual: Vec<_> = rhs.iter().zip(csr.apply(&a)).map(|(b, k)| b - k).collect();
            if norm(&residual) / norm(rhs) <= NEWTON_TARGET {
                break;
            }
            let correction = factor.solve(&residual).map_err(error)?;
            let candidate: Vec<_> = a.iter().zip(correction).map(|(a, d)| a + d).collect();
            let r: Vec<_> = rhs
                .iter()
                .zip(csr.apply(&candidate))
                .map(|(b, k)| b - k)
                .collect();
            if norm(&r) >= norm(&residual) {
                break;
            }
            a = candidate;
        }
        let r: Vec<_> = rhs.iter().zip(csr.apply(&a)).map(|(b, k)| b - k).collect();
        let true_relative_residual = norm(&r) / norm(rhs);
        let delta = problem.quadrature_state(&a).map_err(error)?;
        let differential_energy_j_per_a2 = states
            .iter()
            .zip(&delta)
            .map(|(s, d)| {
                let b = s.flux_density_rz_t;
                let db = d.flux_density_rz_t;
                let magnitude = b[0].hypot(b[1]);
                let nu = s.reluctivity_m_per_h;
                let tangent = s.differential_reluctivity_m_per_h;
                let quadratic = if magnitude <= 1e-14 {
                    tangent * dot(&db, &db)
                } else {
                    nu * dot(&db, &db) + (tangent - nu) * (dot(&b, &db) / magnitude).powi(2)
                };
                0.5 * quadratic * s.integration_weight_m3
            })
            .sum();
        let source_work_half_j_per_a2 = 0.5 * dot(rhs, &a);
        let energy_relative_defect =
            relative(differential_energy_j_per_a2, source_work_half_j_per_a2);
        if a.iter().any(|x| !x.is_finite())
            || !true_relative_residual.is_finite()
            || true_relative_residual > RESIDUAL_GATE
            || !energy_relative_defect.is_finite()
            || energy_relative_defect > CLOSURE_GATE
        {
            return Err(MotorError::Extraction(format!(
                "increment residual {true_relative_residual:.6e}, differential energy defect {energy_relative_defect:.6e}"
            )));
        }
        Ok(Increment {
            potential_atheta_tm_per_a: a,
            true_relative_residual,
            differential_energy_j_per_a2,
            source_work_half_j_per_a2,
            energy_relative_defect,
        })
    };
    let unit_current = [increment(&coil_rhs[0])?, increment(&coil_rhs[1])?];
    let differential_inductance_h: [[f64; 2]; 2] = std::array::from_fn(|i| {
        std::array::from_fn(|j| dot(&coil_rhs[i], &unit_current[j].potential_atheta_tm_per_a))
    });
    let scale = differential_inductance_h[0][0].sqrt() * differential_inductance_h[1][1].sqrt();
    let reciprocity_relative_defect =
        (differential_inductance_h[0][1] - differential_inductance_h[1][0]).abs() / scale;
    if !scale.is_finite()
        || scale <= 0.0
        || differential_inductance_h
            .iter()
            .flatten()
            .any(|x| !x.is_finite())
        || differential_inductance_h[0][1]
            .abs()
            .max(differential_inductance_h[1][0].abs())
            > scale
        || !reciprocity_relative_defect.is_finite()
        || reciprocity_relative_defect > RESIDUAL_GATE
    {
        return Err(MotorError::Extraction(
            "nonpassive or nonreciprocal differential matrix".into(),
        ));
    }
    let mut lorentz_force_factor_tm = [0.0; 2];
    for s in &states {
        if s.marker == 1001 || s.marker == 1002 {
            let i = (s.marker - 1001) as usize;
            lorentz_force_factor_tm[i] -= geometry.windings[i].current_density_per_amp()
                * s.flux_density_rz_t[0]
                * s.integration_weight_m3;
        }
    }
    let bias_flux_linkage_wb = std::array::from_fn(|i| dot(&coil_rhs[i], &potential));
    if lorentz_force_factor_tm
        .iter()
        .chain(&bias_flux_linkage_wb)
        .any(|x| !x.is_finite())
    {
        return Err(MotorError::Extraction("nonfinite bias observable".into()));
    }
    let true_relative_residual = iterations
        .last()
        .ok_or_else(|| MotorError::Solve("missing bias trace".into()))?
        .true_relative_residual;
    Ok(Extraction {
        geometry: geometry.clone(),
        resolution,
        materials: materials.to_vec(),
        config,
        bias_current_a,
        positions_rz_m: problem.mesh.nodes.iter().map(|p| [p.x, p.y]).collect(),
        triangles: problem
            .mesh
            .elements
            .iter()
            .map(|e| [e.nodes[0], e.nodes[1], e.nodes[2]])
            .collect(),
        element_markers: problem.mesh.elements.iter().map(|e| e.marker).collect(),
        bias: Bias {
            potential_atheta_tm: potential,
            true_relative_residual,
            iterations,
            constitutive_energy_j,
            constitutive_coenergy_j,
            constitutive_work_j,
            remanence_source_work_j,
            current_source_work_j: source_work - remanence_source_work_j,
            work_relative_defect,
        },
        unit_current,
        lorentz_force_factor_tm,
        bias_flux_linkage_wb,
        differential_inductance_h,
        reciprocity_relative_defect,
        material_ranges,
        initialization,
    })
}

fn prolongate_bias(coarse: &Extraction, fine: &sonium_fem::mesh::Mesh) -> Vec<f64> {
    // Both meshes are freshly generated tensor grids. Respect each coarse
    // triangle's actual diagonal; bilinear interpolation would change the P1 field.
    let points = &coarse.positions_rz_m;
    let nr = points.iter().take_while(|p| p[1] == points[0][1]).count();
    let radial: Vec<_> = points[..nr].iter().map(|p| p[0]).collect();
    let axial: Vec<_> = points.iter().step_by(nr).map(|p| p[1]).collect();
    let bracket = |values: &[f64], x: f64| {
        values
            .partition_point(|v| *v <= x)
            .saturating_sub(1)
            .min(values.len() - 2)
    };
    fine.nodes
        .iter()
        .map(|point| {
            let i = bracket(&radial, point.x);
            let j = bracket(&axial, point.y);
            let u = ((point.x - radial[i]) / (radial[i + 1] - radial[i])).clamp(0.0, 1.0);
            let v = ((point.y - axial[j]) / (axial[j + 1] - axial[j])).clamp(0.0, 1.0);
            let a = j * nr + i;
            let values = &coarse.bias.potential_atheta_tm;
            if 0.5 * (axial[j] + axial[j + 1]) < 0.0 {
                if u >= v {
                    (1.0 - u) * values[a] + (u - v) * values[a + 1] + v * values[a + nr + 1]
                } else {
                    (1.0 - v) * values[a] + u * values[a + nr + 1] + (v - u) * values[a + nr]
                }
            } else if u + v <= 1.0 {
                (1.0 - u - v) * values[a] + u * values[a + 1] + v * values[a + nr]
            } else {
                (1.0 - v) * values[a + 1]
                    + (u + v - 1.0) * values[a + nr + 1]
                    + (1.0 - u) * values[a + nr]
            }
        })
        .collect()
}
