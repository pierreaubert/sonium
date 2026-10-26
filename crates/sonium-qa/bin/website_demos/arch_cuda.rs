//! Native CUDA shell forces, material history and integration for the arch movie.

use sonium_compute::cuda::shell::{
    CudaShellConstraint, CudaShellElement, CudaShellMaterial, CudaShellSession,
};
use sonium_compute::{CudaBackend, MemoryPool, MemoryPoolConfig};
use sonium_fem::physics::solid::plasticity::{HardeningLaw, J2Material};
use sonium_fem::physics::solid::shell::{
    ShellElement, dkt,
    explicit::{ShellExplicitModel, ShellExplicitState},
};

pub(super) struct Stepper {
    session: CudaShellSession,
}

impl Stepper {
    /// Stage a freshly constructed CPU model's geometry and zero material history.
    pub(super) fn new(
        elements: &[ShellElement],
        model: &ShellExplicitModel,
        material: &J2Material,
        state: &ShellExplicitState,
        driven_dofs: &[usize],
    ) -> Result<Self, String> {
        if state.time != 0.0 {
            return Err("CUDA arch staging requires fresh material history at time zero".into());
        }
        let hardening_modulus = match material.hardening {
            HardeningLaw::Perfect => 0.0,
            HardeningLaw::LinearIsotropic { modulus } => modulus,
            _ => {
                return Err(
                    "CUDA corotational shell currently requires linear-isotropic hardening".into(),
                );
            }
        };
        let mut packed = Vec::with_capacity(elements.len());
        let quadrature = [
            (1.0 / 3.0, 1.0 / 3.0),
            (1.0 / 6.0, 1.0 / 6.0),
            (2.0 / 3.0, 1.0 / 6.0),
            (1.0 / 6.0, 2.0 / 3.0),
        ];
        for element in elements {
            let mut nodes = [0i32; 3];
            for (dst, &node) in nodes.iter_mut().zip(&element.nodes) {
                *dst = i32::try_from(node).map_err(|e| e.to_string())?;
            }
            // Match CorotationalShellForm::reference_points exactly. Adding a
            // world origin and later subtracting it would lose deformation bits.
            let mut reference_points = [[0.0; 3]; 3];
            for (i, &(x, y)) in element.local_coords.iter().enumerate() {
                for component in 0..3 {
                    reference_points[i][component] = element.rotation[3 * component] * x
                        + element.rotation[3 * component + 1] * y;
                }
            }
            let mut bending_b = [[0.0; 27]; 4];
            for (b, &(xi, eta)) in bending_b.iter_mut().zip(&quadrature) {
                *b = dkt::dkt_b_matrix_at(&element.local_coords, element.area, xi, eta);
            }
            packed.push(CudaShellElement {
                nodes,
                reference_rotation: element.rotation,
                reference_points,
                area: element.area,
                thickness: element.section.thickness,
                drilling_coefficient: element.section.membrane_stiffness() * element.area * 1e-6,
                membrane_b: element.cst_b_matrix(),
                bending_b,
            });
        }
        let mut constraints: Vec<_> = (0..model.n_dofs())
            .map(|i| {
                if model.is_constrained(i) {
                    CudaShellConstraint::Fixed
                } else {
                    CudaShellConstraint::Free
                }
            })
            .collect();
        for &dof in driven_dofs {
            let flag = constraints
                .get_mut(dof)
                .ok_or("CUDA arch driven DOF is out of range")?;
            *flag = CudaShellConstraint::Driven;
        }
        let backend = CudaBackend::new(0).map_err(|e| e.to_string())?;
        let pool =
            MemoryPool::new(backend, MemoryPoolConfig::default()).map_err(|e| e.to_string())?;
        let session = CudaShellSession::new(
            pool,
            &packed,
            CudaShellMaterial {
                youngs_modulus: material.youngs_modulus,
                poisson_ratio: material.poisson_ratio,
                yield_stress: material.yield_stress,
                hardening_modulus,
            },
            model.masses(),
            &constraints,
            &state.u,
            &state.v,
        )
        .map_err(|e| e.to_string())?;
        eprintln!(
            "arch backend=Cuda force_assembly=Cuda material_update=Cuda resident_history=true"
        );
        Ok(Self { session })
    }

    pub(super) fn step(&mut self, dt: f64, prescribed: f64, decay: f64) -> Result<(), String> {
        self.session
            .step(dt, prescribed, decay)
            .map_err(|e| e.to_string())
    }

    pub(super) fn fetch(&mut self, state: &mut ShellExplicitState) -> Result<(), String> {
        let snapshot = self.session.state().map_err(|e| e.to_string())?;
        state.u = snapshot.displacement;
        state.v = snapshot.velocity;
        state.time = snapshot.time;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sonium_fem::mesh::Point;
    use sonium_fem::physics::solid::shell::ShellSection;

    fn available() -> bool {
        if let Err(error) = CudaBackend::new(0) {
            assert!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                "CUDA required: {error}"
            );
            eprintln!("SKIP CUDA corotational shell: {error}");
            return false;
        }
        true
    }

    fn model() -> (Vec<ShellElement>, J2Material, ShellExplicitModel) {
        let points = [
            Point::new_3d(0.2, -0.1, 0.3),
            Point::new_3d(0.9, 0.2, 0.35),
            Point::new_3d(0.6, 0.7, 0.55),
            Point::new_3d(-0.1, 0.5, 0.45),
        ];
        let section = ShellSection::new(210e9, 0.29, 0.0025, 7850.0);
        let elements: Vec<_> = [[0, 1, 2], [0, 2, 3]]
            .into_iter()
            .map(|n| {
                ShellElement::from_points(n, &points[n[0]], &points[n[1]], &points[n[2]], section)
            })
            .collect();
        let material = J2Material::new(
            210e9,
            0.29,
            20e6,
            HardeningLaw::LinearIsotropic { modulus: 2e9 },
        );
        let model = ShellExplicitModel::elastoplastic(elements.clone(), 24, material).unwrap();
        (elements, material, model)
    }

    #[test]
    fn cuda_shell_force_history_matches_yielding_and_unloading() {
        if !available() {
            return;
        }
        let (elements, material, mut reference) = model();
        let mut state = ShellExplicitState::new(24);
        let mut device = Stepper::new(&elements, &reference, &material, &state, &[]).unwrap();
        for step in 0..64 {
            let strain = 0.012 * (step as f64 * 0.17).sin();
            for node in 0..4 {
                let x = node as f64 / 3.0;
                state.u[6 * node] = strain * x;
                state.u[6 * node + 1] = -0.25 * strain * x;
                state.u[6 * node + 2] = 0.5 * strain * x * x;
                state.u[6 * node + 3] = 0.2 * strain * (1.0 - x);
                state.u[6 * node + 4] = -0.1 * strain * x;
                state.u[6 * node + 5] = 0.05 * strain * x;
            }
            let expected = reference.internal_forces(&state.u).unwrap();
            device.session.set_state(&state.u, &state.v).unwrap();
            let actual = device.session.evaluate_forces(true).unwrap();
            let scale = expected.iter().map(|v| v.abs()).fold(0.0, f64::max);
            let error = expected
                .iter()
                .zip(&actual)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(
                error < 1e-6 + 2e-10 * scale,
                "step {step}: force error={error:e}, scale={scale:e}"
            );
        }
    }

    #[test]
    fn cuda_shell_dynamics_preserves_pins_drive_and_history() {
        if !available() {
            return;
        }
        let (elements, material, mut reference) = model();
        reference.fix_node(0);
        let mut expected = ShellExplicitState::new(24);
        let mut actual = ShellExplicitState::new(24);
        let driven = 2 * 6 + 2;
        let mut device =
            Stepper::new(&elements, &reference, &material, &actual, &[driven]).unwrap();
        let dt = 0.25 * reference.wave_dt();
        let decay = (-1.2 * dt).exp();
        let zero = vec![0.0; 24];
        for step in 1..=100 {
            let drive = -1e-4 * (step as f64 * 0.05).sin();
            reference.step(&mut expected, &zero, dt).unwrap();
            expected.u[driven] = drive;
            expected.v[driven] = 0.0;
            for v in &mut expected.v {
                *v *= decay;
            }
            device.step(dt, drive, decay).unwrap();
            device.fetch(&mut actual).unwrap();
            for (name, a, b) in [
                ("displacement", &actual.u, &expected.u),
                ("velocity", &actual.v, &expected.v),
            ] {
                let scale = b.iter().map(|v| v.abs()).fold(0.0, f64::max);
                let error = a
                    .iter()
                    .zip(b)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                assert!(
                    error < 1e-10 * (1.0 + scale),
                    "step {step}: {name} error={error:e}, scale={scale:e}"
                );
            }
            assert_eq!(actual.time, expected.time);
        }
    }
}
