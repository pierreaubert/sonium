//! Native Q4 force staging and parity checks for the crush movie.

use sonium_compute::cuda::crash::{CudaCrashElement, CudaCrashLayer, CudaCrashSession};
use sonium_compute::cuda::shell::CudaShellMaterial;
use sonium_compute::{CudaBackend, MemoryPool, MemoryPoolConfig};
use sonium_fem::physics::solid::plasticity::{HardeningLaw, J2Material};
use sonium_fem::physics::solid::shell::crash::{
    DefShell, HourglassParams, Q4CrashGeom, ThicknessPoint,
};

pub(super) fn new_session(
    elements: usize,
    material: &J2Material,
    layers: &[ThicknessPoint],
) -> Result<CudaCrashSession, String> {
    let hardening_modulus = match material.hardening {
        HardeningLaw::Perfect => 0.0,
        HardeningLaw::LinearIsotropic { modulus } => modulus,
        _ => return Err("CUDA crush requires linear-isotropic J2 hardening".into()),
    };
    let pool = MemoryPool::new(
        CudaBackend::new(0).map_err(|e| e.to_string())?,
        MemoryPoolConfig::default(),
    )
    .map_err(|e| e.to_string())?;
    let points: Vec<_> = layers
        .iter()
        .map(|p| CudaCrashLayer {
            z: p.z,
            weight: p.weight,
            moment_weight: p.moment_weight,
        })
        .collect();
    CudaCrashSession::new(
        pool,
        elements,
        CudaShellMaterial {
            youngs_modulus: material.youngs_modulus,
            poisson_ratio: material.poisson_ratio,
            yield_stress: material.yield_stress,
            hardening_modulus,
        },
        &points,
        sonium_fem::physics::solid::shell::SHEAR_CORRECTION,
    )
    .map_err(|e| e.to_string())
}

pub(super) fn stage(
    geometry: &Q4CrashGeom,
    hourglass: &HourglassParams,
    displacement: [f64; 24],
    velocity: [f64; 24],
) -> CudaCrashElement {
    CudaCrashElement {
        area: geometry.area,
        thickness: geometry.thickness,
        membrane_b: geometry.membrane_b,
        bending_b: geometry.bending_b,
        shear_b: geometry.shear_b,
        hourglass_vector: geometry.hg_vector(DefShell::explicit_defaults().formulation),
        hourglass: [
            hourglass.membrane_viscous,
            hourglass.membrane_stiffness,
            hourglass.bending_viscous,
            hourglass.bending_stiffness,
            hourglass.transverse_viscous,
            hourglass.transverse_stiffness,
            hourglass.drilling,
        ],
        displacement,
        velocity,
        axes: [geometry.ex, geometry.ey, geometry.ez],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sonium_fem::physics::solid::shell::crash::{
        ElasticShearHook, LayerStates, q4_crash_forces,
    };
    use sonium_fem::physics::solid::shell::layered::{J2LayerState, SmallStrainJ2Model};

    fn available() -> bool {
        if let Err(error) = CudaBackend::new(0) {
            assert!(
                std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
                "CUDA required: {error}"
            );
            eprintln!("SKIP CUDA Q4 crash forces: {error}");
            return false;
        }
        true
    }

    fn close(name: &str, a: &[f64], b: &[f64], absolute: f64, relative: f64) {
        let scale = b.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let error = a
            .iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            error <= absolute + relative * scale,
            "{name}: error={error:e},scale={scale:e}"
        );
    }

    #[test]
    fn native_q4_matches_history_forces_and_energy_with_gauss_and_linear_layers() {
        if !available() {
            return;
        }
        let thickness = 0.0012;
        let material = SmallStrainJ2Model {
            material: J2Material::new(
                70e9,
                0.33,
                250e6,
                HardeningLaw::LinearIsotropic { modulus: 600e6 },
            ),
        };
        let shear = 70e9 / (2.0 * (1.0 + 0.33));
        let hook = ElasticShearHook::new(shear);
        let definition = DefShell::explicit_defaults();
        let sound = (70e9 / 2700.0f64).sqrt();
        let dt = 2e-6;
        for linear in [false, true] {
            let mut layers: Vec<_> = (0..2)
                .map(|_| {
                    if linear {
                        LayerStates::new_piecewise_linear(J2LayerState::new(), 3, thickness)
                            .unwrap()
                    } else {
                        LayerStates::new(J2LayerState::new(), 5, thickness).unwrap()
                    }
                })
                .collect();
            let mut device = new_session(2, &material.material, &layers[0].points).unwrap();
            let mut plastic_work = 0.0;
            for step in 0..160 {
                let mut batch = Vec::new();
                let mut expected = Vec::new();
                for (element, layer) in layers.iter_mut().enumerate() {
                    let tilt = 0.1 + element as f64 * 0.2 + step as f64 * 0.001;
                    let corners = [
                        [0.0, 0.0, 0.0],
                        [0.05, 0.0, tilt * 0.05],
                        [0.052, 0.04, tilt * 0.05 + 0.002],
                        [0.0, 0.041, 0.001],
                    ];
                    let geometry = Q4CrashGeom::from_corners(corners, thickness).unwrap();
                    let mut hg = HourglassParams::for_shell(
                        definition.formulation,
                        2700.0,
                        sound,
                        shear,
                        geometry.area,
                        thickness,
                        geometry.char_length,
                        false,
                    )
                    .unwrap();
                    hg.drilling = 0.003;
                    let u = std::array::from_fn(|i| {
                        0.003 * (step as f64 * 0.03 + i as f64 * 0.7).sin()
                    });
                    let v = std::array::from_fn(|i| {
                        if (64..80).contains(&step) {
                            0.0
                        } else {
                            let scale = if i % 6 < 3 { 12.0 } else { 120.0 };
                            scale * (step as f64 * 0.04 + i as f64 * 0.61).cos()
                        }
                    });
                    batch.push(stage(&geometry, &hg, u, v));
                    let reference = q4_crash_forces(
                        &geometry,
                        layer,
                        &material,
                        &definition,
                        &u,
                        &v,
                        dt,
                        &hg,
                        &hook,
                    )
                    .unwrap();
                    let mut forces = [0.0; 24];
                    for node in 0..4 {
                        for block in 0..2 {
                            for i in 0..3 {
                                let base = node * 6 + 3 * block;
                                forces[base + i] = geometry.ex[i] * reference.forces[base]
                                    + geometry.ey[i] * reference.forces[base + 1]
                                    + geometry.ez[i] * reference.forces[base + 2];
                            }
                        }
                    }
                    plastic_work += reference.plastic_work_rate * dt;
                    expected.push((forces, reference));
                }
                let actual = device.step(&batch, dt).unwrap();
                for (actual, (forces, reference)) in actual.iter().zip(&expected) {
                    close("forces", &actual.forces, forces, 1e-7, 2e-9);
                    close(
                        "membrane",
                        &actual.membrane,
                        &reference.resultants.membrane,
                        1e-7,
                        2e-9,
                    );
                    close(
                        "bending",
                        &actual.bending,
                        &reference.resultants.bending,
                        1e-9,
                        2e-9,
                    );
                    close(
                        "shear history",
                        &actual.shear,
                        &reference.resultants.shear,
                        1e-7,
                        2e-9,
                    );
                    close(
                        "energy rates",
                        &[actual.hourglass_power, actual.plastic_work_rate],
                        &[reference.hg_power, reference.plastic_work_rate],
                        1e-5,
                        2e-9,
                    );
                }
            }
            assert!(
                plastic_work > 0.0,
                "the test must exercise plastic dissipation"
            );
            // A rejected host timestep must leave valid subsequent calls usable.
            assert!(device.step(&[], 0.0).is_err());
        }
    }
}
