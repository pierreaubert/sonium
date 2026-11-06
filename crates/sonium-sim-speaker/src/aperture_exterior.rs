//! Reusable exterior acoustic maps for identified driver and port apertures.
//!
//! Every aperture uses uniform normal velocity with its own polygonal area.
//! Pressure/volume-flow impedances are in RMS exp(+i omega t). The underlying
//! BEM receives conjugated RMS amplitudes, so this path has no peak conversion.
//! One frequency operator and its dense factors/preconditioner are reused for
//! all unit source loads. These maps require separate mesh/physical validation.

// Rust guideline compliant 2026-02-21

use crate::mesh_gen::{MeshRegion, SpeakerMesh};
use crate::model::LoudspeakerModel;
use crate::simulation::{
    EXTERIOR_TBEM_SIGN, SimulationControl, SolverConfig, build_simulation_hmatrix,
    build_surface_velocity, clusters_from_octree, dense_ilu_preconditioner,
    solve_bem_system_hmatrix_with_control, solve_bem_system_with_preconditioner_control,
    speaker_mesh_to_bem, update_driver_bcs, validate_solver_config, verify_exact_hmatrix_solution,
};
use num_complex::Complex64;
use sonium_bem::core::{
    assembly::{
        hmatrix::HMatrix,
        tbem::{build_tbem_rhs_stabilized, build_tbem_system_stabilized},
    },
    mesh::octree::Octree,
    postprocess::pressure::compute_scattered_field,
    types::{BasisOrder, BoundaryCondition, Element, PhysicsParams},
};
use sonium_solvers::{
    dense::DenseMatrix,
    direct::{LuFactorization, lu_factorize},
    preconditioners::IluPreconditioner,
};
use sonium_speaker_contract::passive_result::ExteriorAcousticLoadPoint;

fn source_index(region: MeshRegion) -> Option<usize> {
    match region {
        MeshRegion::WooferAperture => Some(0),
        MeshRegion::TweeterAperture => Some(1),
        MeshRegion::DriverAperture(index) => Some(index),
        _ => None,
    }
}

fn check(control: Option<&SimulationControl>) -> Result<(), String> {
    if control.is_some_and(SimulationControl::is_cancelled) {
        Err("speaker simulation cancelled".into())
    } else {
        Ok(())
    }
}

enum Operator {
    Dense {
        matrix: DenseMatrix<Complex64>,
        factors: Option<LuFactorization<Complex64>>,
        preconditioner: Option<Box<IluPreconditioner<Complex64>>>,
    },
    Hierarchical(HMatrix),
}

/// Exterior field and aperture pressures for a coherent volume-flow state.
#[derive(Debug, Clone)]
pub struct ApertureExteriorResponse {
    /// Average pressure per source, RMS exp(+i omega t) pascals.
    pub aperture_pressure_rms_pa: Vec<Complex64>,
    /// Receiver pressure, RMS exp(+i omega t) pascals.
    pub receiver_pressure_rms_pa: Vec<Complex64>,
}

/// One frequency's reusable exterior operator and full unit source responses.
///
/// Source order is the supplied model's driver order. Canonical callers append
/// physical ports as additional aperture sources; this type does not invent
/// electrical drivers or port terminations. The source count must match every
/// positive-area planar aperture in the supplied mesh. Returned load matrices
/// are unmodified: this operator does not certify reciprocity or passivity.
/// Coupled consumers must apply those separate physical gates before use.
pub struct ApertureExteriorOperator {
    nodes: Vec<[f64; 3]>,
    elements: Vec<Element>,
    physics: PhysicsParams,
    config: SolverConfig,
    operator: Operator,
    source_index: Vec<Option<usize>>,
    areas: Vec<f64>,
    unit_pressure: Vec<Vec<Complex64>>,
    load: ExteriorAcousticLoadPoint,
    exact_residual_evaluations: usize,
}

impl std::fmt::Debug for ApertureExteriorOperator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApertureExteriorOperator")
            .field("frequency_hz", &self.load.frequency_hz)
            .field("sources", &self.areas.len())
            .field("triangles", &self.elements.len())
            .field(
                "exact_residual_evaluations",
                &self.exact_residual_evaluations,
            )
            .finish_non_exhaustive()
    }
}

impl ApertureExteriorOperator {
    /// Builds one exterior frequency operator and solves all unit volume-flow loads.
    ///
    /// Dense LU factors or a dense iterative preconditioner are constructed
    /// once. H-matrix unit solutions always pass the exact uncompressed gate.
    /// Source identities are attached by the canonical product adapter.
    ///
    /// # Errors
    /// Rejects invalid settings/mesh, curved or missing apertures, resource
    /// bounds, cancellation, nonfinite states, and failed true residual gates.
    pub fn build(
        model: &LoudspeakerModel,
        mesh: &SpeakerMesh,
        frequency_hz: f64,
        config: &SolverConfig,
        control: Option<&SimulationControl>,
    ) -> Result<Self, String> {
        check(control)?;
        model.validate()?;
        validate_solver_config(config).map_err(|e| e.to_string())?;
        let count = model.drivers().len();
        // Same physical source limits as the canonical loaded network; bound
        // externally supplied geometry before constructing dense operators.
        if count == 0
            || count > 64
            || mesh.triangles.is_empty()
            || mesh.triangles.len() > 20_000
            || mesh.nodes.iter().flatten().any(|v| !v.is_finite())
            || !frequency_hz.is_finite()
            || frequency_hz <= 0.0
        {
            return Err("exterior operator requires 1..=64 sources, 1..=20000 panels and a positive frequency".into());
        }
        let (nodes, mut elements) = speaker_mesh_to_bem(mesh, model).map_err(|e| e.to_string())?;
        update_driver_bcs(
            &mut elements,
            mesh,
            model,
            frequency_hz,
            Some(&vec![Complex64::new(0.0, 0.0); count]),
        )
        .map_err(|e| e.to_string())?;
        if mesh.region.contains(&MeshRegion::PortAperture) {
            return Err("every physical port must be an identified volume-flow source, not a passive implicit port".into());
        }
        let indices: Vec<_> = mesh.region.iter().copied().map(source_index).collect();
        let mut areas = vec![0.0; count];
        for (element, source) in elements.iter().zip(&indices) {
            if !element.area.is_finite() || element.area <= 0.0 {
                return Err("exterior mesh contains a degenerate or nonfinite triangle".into());
            }
            if let Some(index) = source {
                if *index >= count
                    || element.normal[2] < 1.0 - 1e-10
                    || element.node_normals.iter().flatten().any(|v| *v != 0.0)
                {
                    return Err("exterior volume-flow map requires identified planar forward-facing apertures".into());
                }
                areas[*index] += element.area;
            } else if !matches!(
                element.boundary_condition,
                BoundaryCondition::VelocityWithAdmittance { .. }
            ) {
                return Err("unidentified exterior aperture is unsupported".into());
            }
        }
        if areas.iter().any(|a| !a.is_finite() || *a <= 0.0) {
            return Err("exterior source has no positive-area aperture".into());
        }
        let physics = PhysicsParams::new(
            frequency_hz,
            model.simulation.speed_of_sound,
            model.simulation.air_density,
            false,
        );
        check(control)?;
        let operator = if elements.len() > config.hmatrix_threshold {
            let centers: Vec<_> = elements.iter().map(|e| e.center).collect();
            let mut octree = Octree::build(&centers, 32, 8);
            octree.compute_interaction_lists(2.0);
            Operator::Hierarchical(build_simulation_hmatrix(
                &elements,
                &nodes,
                &clusters_from_octree(&elements, &octree),
                &physics,
                config,
            ))
        } else {
            let matrix = build_tbem_system_stabilized(
                &elements,
                &nodes,
                &physics,
                EXTERIOR_TBEM_SIGN,
                config.beta_scale,
            )
            .matrix;
            let factors = if elements.len() <= config.direct_threshold {
                Some(
                    lu_factorize(&matrix)
                        .map_err(|e| format!("exterior LU factorization failed: {e}"))?,
                )
            } else {
                None
            };
            let preconditioner = factors
                .is_none()
                .then(|| Box::new(dense_ilu_preconditioner(&matrix, config)));
            Operator::Dense {
                matrix,
                factors,
                preconditioner,
            }
        };
        let mut prepared = Self {
            nodes,
            elements,
            physics,
            config: config.clone(),
            operator,
            source_index: indices,
            areas,
            unit_pressure: Vec::with_capacity(count),
            load: ExteriorAcousticLoadPoint {
                frequency_hz,
                impedance_pa_s_per_m3: vec![vec![[0.0; 2]; count]; count],
            },
            exact_residual_evaluations: 0,
        };
        for source in 0..count {
            check(control)?;
            let mut flows = vec![Complex64::new(0.0, 0.0); count];
            flows[source] = Complex64::new(1.0, 0.0);
            prepared.set_flows(&flows);
            let rhs = build_tbem_rhs_stabilized(
                &prepared.elements,
                &prepared.nodes,
                &prepared.physics,
                EXTERIOR_TBEM_SIGN,
                config.beta_scale,
            );
            let pressure = prepared.solve(&rhs, control)?;
            for (row, average) in prepared.average_pressure(&pressure).into_iter().enumerate() {
                prepared.load.impedance_pa_s_per_m3[row][source] = [average.re, average.im];
            }
            prepared.unit_pressure.push(pressure);
        }
        Ok(prepared)
    }

    /// Returns the unmodified acoustic impedance map in canonical convention.
    pub fn load(&self) -> &ExteriorAcousticLoadPoint {
        &self.load
    }

    /// Returns the number of exact uncompressed H-matrix residual evaluations.
    pub fn exact_residual_evaluations(&self) -> usize {
        self.exact_residual_evaluations
    }

    /// Synthesizes a coherent field using previously solved unit source responses.
    ///
    /// Rechecks the combined state's true residual, including the uncompressed
    /// operator for an H-matrix. No new operator or factorization is built.
    ///
    /// # Errors
    /// Rejects invalid flows/receivers, cancellation or failed residual/finite gates.
    pub fn response(
        &mut self,
        outward_volume_flow_rms_m3_per_s: &[Complex64],
        receivers_m: &[[f64; 3]],
        control: Option<&SimulationControl>,
    ) -> Result<ApertureExteriorResponse, String> {
        check(control)?;
        let flows = outward_volume_flow_rms_m3_per_s;
        if flows.len() != self.areas.len()
            || flows.iter().any(|q| !q.is_finite())
            || receivers_m.iter().flatten().any(|v| !v.is_finite())
        {
            return Err("invalid exterior source flows or receiver coordinates".into());
        }
        let mut pressure = vec![Complex64::new(0.0, 0.0); self.elements.len()];
        for (unit, flow) in self.unit_pressure.iter().zip(flows) {
            for (p, column) in pressure.iter_mut().zip(unit) {
                *p += column * flow.conj();
            }
        }
        self.set_flows(flows);
        let rhs = build_tbem_rhs_stabilized(
            &self.elements,
            &self.nodes,
            &self.physics,
            EXTERIOR_TBEM_SIGN,
            self.config.beta_scale,
        );
        self.verify(&pressure, &rhs)?;
        let field = compute_scattered_field(
            receivers_m,
            &self.elements,
            &self.nodes,
            &pressure,
            Some(&build_surface_velocity(&self.elements)),
            &self.physics,
            BasisOrder::Constant,
        );
        if field.iter().any(|p| !p.is_finite()) {
            return Err("nonfinite exterior receiver field".into());
        }
        check(control)?;
        Ok(ApertureExteriorResponse {
            aperture_pressure_rms_pa: self.average_pressure(&pressure),
            receiver_pressure_rms_pa: field.into_iter().map(|p| p.conj()).collect(),
        })
    }

    fn set_flows(&mut self, flows: &[Complex64]) {
        for (element, source) in self.elements.iter_mut().zip(&self.source_index) {
            if let Some(index) = source {
                element.boundary_condition =
                    BoundaryCondition::Velocity(vec![flows[*index].conj() / self.areas[*index]]);
            }
        }
    }

    fn average_pressure(&self, pressure: &[Complex64]) -> Vec<Complex64> {
        let mut averages = vec![Complex64::new(0.0, 0.0); self.areas.len()];
        for ((element, source), p) in self.elements.iter().zip(&self.source_index).zip(pressure) {
            if let Some(index) = source {
                averages[*index] += p.conj() * (element.area / self.areas[*index]);
            }
        }
        averages
    }

    fn solve(
        &mut self,
        rhs: &[Complex64],
        control: Option<&SimulationControl>,
    ) -> Result<Vec<Complex64>, String> {
        check(control)?;
        let pressure = match &self.operator {
            Operator::Dense {
                factors: Some(factors),
                ..
            } => factors.solve(rhs).map_err(|e| e.to_string())?,
            Operator::Dense {
                matrix,
                preconditioner,
                ..
            } => solve_bem_system_with_preconditioner_control(
                matrix,
                rhs,
                None,
                &self.config,
                None,
                preconditioner.as_deref(),
                control,
            )
            .map_err(|e| e.to_string())?,
            Operator::Hierarchical(matrix) => {
                solve_bem_system_hmatrix_with_control(
                    matrix,
                    rhs,
                    None,
                    &self.config,
                    None,
                    control,
                )
                .map_err(|e| e.to_string())?
                .0
            }
        };
        self.verify(&pressure, rhs)?;
        check(control)?;
        Ok(pressure)
    }

    fn verify(&mut self, pressure: &[Complex64], rhs: &[Complex64]) -> Result<(), String> {
        if pressure.iter().any(|p| !p.is_finite()) || rhs.iter().any(|p| !p.is_finite()) {
            return Err("nonfinite exterior boundary state".into());
        }
        match &self.operator {
            Operator::Dense { matrix, .. } => {
                let residual = matrix
                    .matvec(pressure)
                    .iter()
                    .zip(rhs)
                    .map(|(a, b)| (*a - b).norm_sqr())
                    .sum::<f64>()
                    .sqrt();
                let norm = rhs.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt();
                let relative = residual / norm.max(1e-30);
                if !relative.is_finite() || relative > self.config.tolerance {
                    return Err(format!(
                        "exterior true residual {relative} exceeds {}",
                        self.config.tolerance
                    ));
                }
            }
            Operator::Hierarchical(_) => {
                verify_exact_hmatrix_solution(
                    &self.elements,
                    &self.nodes,
                    &self.physics,
                    pressure,
                    rhs,
                    &self.config,
                )
                .map_err(|e| e.to_string())?;
                self.exact_residual_evaluations += 1;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh_gen::try_generate_loudspeaker_mesh;
    use crate::model::TransferPoint;
    use crate::simulation::run_simulation_with_mesh_and_control;

    fn fixture() -> (LoudspeakerModel, SpeakerMesh) {
        let mut model = crate::simulation::tests::tiny_model();
        model.waveguide = None;
        model.simulation.freq_start = 120.0;
        model.simulation.freq_end = 120.0;
        model.simulation.max_mesh_frequency = Some(300.0);
        let mesh = try_generate_loudspeaker_mesh(&model).expect("planar cabinet");
        (model, mesh)
    }

    #[test]
    fn closed_box_static_hypersingular_operator_annihilates_constant_pressure() {
        let (model, mesh) = fixture();
        let (nodes, mut elements) = speaker_mesh_to_bem(&mesh, &model).expect("boundary mesh");
        for element in &mut elements {
            element.boundary_condition =
                BoundaryCondition::Velocity(vec![Complex64::new(0.0, 0.0)]);
        }
        let mut physics = PhysicsParams::new(1.0, 343.0, 1.21, false);
        physics.wave_number = 0.0;
        let matrix = sonium_bem::core::assembly::tbem::build_tbem_system_stabilized_with_beta(
            &elements,
            &nodes,
            &physics,
            EXTERIOR_TBEM_SIGN,
            Complex64::new(0.0, 1.0),
        )
        .matrix;
        let mut largest_defect = 0.0_f64;
        for row in 0..matrix.nrows() {
            let sum: f64 = (0..matrix.ncols()).map(|col| matrix[[row, col]].im).sum();
            let scale = (0..matrix.ncols())
                .map(|col| matrix[[row, col]].im.abs())
                .sum::<f64>();
            largest_defect = largest_defect.max(sum.abs() / scale.max(1e-30));
        }
        assert!(
            largest_defect < 1e-11,
            "closed-surface static W constant defect {largest_defect}"
        );
    }

    #[test]
    fn unit_flow_map_matches_existing_peak_solver_without_amplitude_or_phase_drift() {
        let (mut model, mesh) = fixture();
        let config = SolverConfig::default();
        let mut operator = ApertureExteriorOperator::build(&model, &mesh, 120.0, &config, None)
            .expect("unit volume-flow operator");
        assert!(matches!(
            operator.operator,
            Operator::Dense {
                factors: Some(_),
                ..
            }
        ));
        let load = operator.load();
        let z = |i: usize, j: usize| {
            let p = load.impedance_pa_s_per_m3[i][j];
            Complex64::new(p[0], p[1])
        };
        let scale = load
            .impedance_pa_s_per_m3
            .iter()
            .flatten()
            .map(|v| v[0].hypot(v[1]))
            .fold(0.0_f64, f64::max);
        eprintln!(
            "coarse test exterior: panels={}, reciprocity_defect={:.8e}, impedance={:?}",
            mesh.triangles.len(),
            (z(0, 1) - z(1, 0)).norm() / scale,
            load.impedance_pa_s_per_m3
        );
        let flows = [Complex64::new(1e-4, 2e-4), Complex64::new(-2e-5, 1e-5)];
        let receivers = [[0.0, 0.0, 2.0], [2.0, 0.0, 0.0], [0.0, 0.0, -2.0]];
        for (i, driver) in [&mut model.woofer, &mut model.tweeter]
            .into_iter()
            .enumerate()
        {
            let velocity = flows[i].conj() * (std::f64::consts::SQRT_2 / operator.areas[i]);
            driver.transfer_function = Some(vec![TransferPoint {
                freq: 120.0,
                magnitude: velocity.norm(),
                phase_deg: velocity.arg().to_degrees(),
            }]);
        }
        let reference =
            run_simulation_with_mesh_and_control(&model, &mesh, &receivers, &config, None)
                .expect("existing peak solver");
        let response = operator
            .response(&flows, &receivers, None)
            .expect("coherent synthesized response");
        for (i, value) in response.receiver_pressure_rms_pa.iter().enumerate() {
            let expected = reference.complex_pressure[[0, i]].conj() / std::f64::consts::SQRT_2;
            assert!((*value - expected).norm() < 1e-10 + 1e-8 * expected.norm());
        }
        for (i, pressure) in response.aperture_pressure_rms_pa.iter().enumerate() {
            let expected: Complex64 = flows
                .iter()
                .enumerate()
                .map(|(j, q)| {
                    let z = operator.load().impedance_pa_s_per_m3[i][j];
                    Complex64::new(z[0], z[1]) * q
                })
                .sum();
            assert!((*pressure - expected).norm() < 1e-11);
        }
        let negative = operator
            .response(&flows.map(|v| -v), &receivers, None)
            .expect("reused negative drive");
        for (a, b) in response
            .receiver_pressure_rms_pa
            .iter()
            .zip(&negative.receiver_pressure_rms_pa)
        {
            assert!((*a + b).norm() < 1e-12);
        }
        assert_eq!(operator.exact_residual_evaluations(), 0);
    }

    #[test]
    fn dense_iterative_and_exact_checked_hmatrix_maps_match_direct_response() {
        let (model, mesh) = fixture();
        let direct = SolverConfig::default();
        let flows = [Complex64::new(1e-4, 0.0), Complex64::new(-2e-5, 1e-5)];
        let receivers = [[0.0, 0.0, 2.0]];
        let expected = ApertureExteriorOperator::build(&model, &mesh, 120.0, &direct, None)
            .expect("direct reference")
            .response(&flows, &receivers, None)
            .expect("direct field");
        for hierarchical in [false, true] {
            let config = SolverConfig {
                direct_threshold: 0,
                hmatrix_threshold: if hierarchical { 1 } else { 20_000 },
                restart: 200,
                ..direct.clone()
            };
            let mut operator = ApertureExteriorOperator::build(&model, &mesh, 120.0, &config, None)
                .expect("iterative operator");
            let actual = operator
                .response(&flows, &receivers, None)
                .expect("iterative field");
            assert!(
                (actual.receiver_pressure_rms_pa[0] - expected.receiver_pressure_rms_pa[0]).norm()
                    < 1e-8 + 1e-5 * expected.receiver_pressure_rms_pa[0].norm()
            );
            if hierarchical {
                assert_eq!(
                    operator.exact_residual_evaluations(),
                    3,
                    "two unit states and one combined state"
                );
            } else {
                assert!(matches!(
                    operator.operator,
                    Operator::Dense {
                        factors: None,
                        preconditioner: Some(_),
                        ..
                    }
                ));
                assert_eq!(operator.exact_residual_evaluations(), 0);
            }
        }
    }

    #[test]
    fn cancellation_and_incomplete_aperture_maps_are_rejected() {
        let (model, mut mesh) = fixture();
        let config = SolverConfig::default();
        let control = SimulationControl::new(1);
        control.cancel();
        assert!(
            ApertureExteriorOperator::build(&model, &mesh, 120.0, &config, Some(&control))
                .unwrap_err()
                .contains("cancelled")
        );
        let mut implicit = mesh.clone();
        for region in &mut implicit.region {
            if *region == MeshRegion::TweeterAperture {
                *region = MeshRegion::PortAperture;
            }
        }
        assert!(
            ApertureExteriorOperator::build(&model, &implicit, 120.0, &config, None)
                .unwrap_err()
                .contains("every physical port")
        );
        let mut invalid = mesh.clone();
        invalid.nodes[0][0] = f64::NAN;
        assert!(ApertureExteriorOperator::build(&model, &invalid, 120.0, &config, None).is_err());
        for region in &mut mesh.region {
            if *region == MeshRegion::TweeterAperture {
                *region = MeshRegion::CabinetWall;
            }
        }
        assert!(
            ApertureExteriorOperator::build(&model, &mesh, 120.0, &config, None)
                .unwrap_err()
                .contains("positive-area aperture")
        );
    }
}
