//! CPU reference checks for native finite-strain necking assembly.

use sonium_compute::cuda::bar::{CudaBarAssembler, CudaBarMaterial, CudaBarPoint};
use sonium_compute::{CudaBackend, MemoryPool, MemoryPoolConfig};
use sonium_fem::physics::solid::plasticity::{
    FiniteStrainJ2Material, FiniteStrainState, HardeningLaw, StressUpdateModel,
};

const YIELD: f64 = 250e6;

#[test]
#[ignore = "end-to-end movie regression; run explicitly with a workspace TMPDIR"]
fn necking_movie_reaches_the_developed_neck() {
    let output =
        std::env::temp_dir().join(format!("sonium-necking-regression-{}", std::process::id()));
    std::fs::create_dir_all(&output).unwrap();
    super::necking(&output).unwrap();
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(output.join("manifest.json")).unwrap())
            .unwrap();
    let extension = manifest["times"]
        .as_array()
        .unwrap()
        .last()
        .unwrap()
        .as_f64()
        .unwrap();
    assert!(
        extension >= 0.42,
        "movie stopped before a developed neck: {extension}"
    );
}

fn available() -> bool {
    if let Err(error) = CudaBackend::new(0) {
        assert!(
            std::env::var("SONIUM_REQUIRE_CUDA").as_deref() != Ok("1"),
            "CUDA required: {error}"
        );
        eprintln!("SKIP CUDA necking assembly: {error}");
        return false;
    }
    true
}

fn reference_point(old: CudaBarPoint, axial: f64, area0: f64) -> (CudaBarPoint, f64, f64) {
    let material = FiniteStrainJ2Material::new(
        200e9,
        0.3,
        YIELD,
        HardeningLaw::VoceSaturation { q: 300e6, b: 5.0 },
    );
    let mut history = FiniteStrainState::new();
    history.stress[..3].copy_from_slice(&old.stress);
    for i in 0..3 {
        history.fp[4 * i] = old.plastic_gradient[i];
    }
    history.equiv_plastic_strain = old.equivalent_plastic_strain;
    history.yielding = old.yielding;
    let dx = (axial / old.axial_stretch).ln();
    let mut dt = -0.5 * dx;
    for _ in 0..30 {
        let increment = [dx.exp(), 0.0, 0.0, 0.0, dt.exp(), 0.0, 0.0, 0.0, dt.exp()];
        let update = material.update(&history, &increment);
        let residual = 0.5 * (update.stress[1] + update.stress[2]);
        let c = &update.tangent;
        let transverse = c[7] + c[8];
        assert!(transverse.is_finite() && transverse > 0.0);
        if residual.abs() / YIELD < 1e-12 {
            let lateral = old.lateral_stretch * dt.exp();
            let slope = -c[6] / transverse;
            let condensed = c[0] + (c[1] + c[2]) * slope;
            let area = area0 * lateral * lateral;
            let force = area * update.stress[0];
            let tangent = area / axial * (condensed + 2.0 * update.stress[0] * slope);
            material.commit(&mut history, &update);
            return (
                CudaBarPoint {
                    stress: history.stress[..3].try_into().unwrap(),
                    equivalent_plastic_strain: history.equiv_plastic_strain,
                    plastic_gradient: [history.fp[0], history.fp[4], history.fp[8]],
                    axial_stretch: axial,
                    lateral_stretch: lateral,
                    yielding: history.yielding,
                },
                force,
                tangent,
            );
        }
        dt -= residual / transverse;
    }
    panic!("CPU transverse reference failed");
}

fn assert_close(name: &str, actual: &[f64], expected: &[f64], absolute: f64, relative: f64) {
    let scale = expected.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let error = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(
        error <= absolute + relative * scale,
        "{name}: error={error:e}, scale={scale:e}"
    );
}

#[test]
fn point_traction_tangent_matches_force_difference_through_first_yield() {
    let old = CudaBarPoint::default();
    for axial in [1.0008, 1.0012, 1.0013, 1.0016, 1.01, 1.1] {
        let (_, _, tangent) = reference_point(old, axial, 1e-4);
        let h = 1e-7;
        let (_, plus, _) = reference_point(old, axial + h, 1e-4);
        let (_, minus, _) = reference_point(old, axial - h, 1e-4);
        let difference = (plus - minus) / (2.0 * h);
        eprintln!("axial={axial:.7}: tangent={tangent:e}, force_difference={difference:e}");
        assert_close("traction derivative", &[tangent], &[difference], 0.1, 1e-4);
    }
}

#[test]
fn native_bar_material_history_and_assembly_match_cpu_on_loading_and_unloading() {
    if !available() {
        return;
    }
    let n = 8usize;
    let areas: Vec<_> = (0..2 * n)
        .map(|p| 1e-4 * (1.0 - 0.01 * (p as f64 / 7.0).sin()))
        .collect();
    let pool = MemoryPool::new(CudaBackend::new(0).unwrap(), MemoryPoolConfig::default()).unwrap();
    let mut device = CudaBarAssembler::new(
        pool,
        CudaBarMaterial {
            youngs_modulus: 200e9,
            poisson_ratio: 0.3,
            yield_stress: YIELD,
            saturation: 300e6,
            exponent: 5.0,
        },
        &areas,
    )
    .unwrap();
    let mut old = vec![CudaBarPoint::default(); 2 * n];
    let mut reference_old = old.clone();
    let mut yielded = false;
    for step in 0..160 {
        let amplitude = 0.11 * (step as f64 * 0.06).sin();
        let u: Vec<_> = (0..=n)
            .map(|i| {
                let x = i as f64 / n as f64;
                amplitude * x
                    + 0.002 * (step as f64 * 0.17).sin() * (std::f64::consts::PI * x).sin()
            })
            .collect();
        let actual = device.assemble(&u, &old).unwrap();
        let mut expected_points = Vec::new();
        let mut residual = vec![0.0; n + 1];
        let mut diagonal = vec![0.0; n + 1];
        let mut upper = vec![0.0; n];
        for e in 0..n {
            let axial = 1.0 + (u[e + 1] - u[e]) / (1.0 / n as f64);
            for q in 0..2 {
                let (point, force, tangent) =
                    reference_point(reference_old[2 * e + q], axial, areas[2 * e + q]);
                let force = 0.5 * force;
                let stiffness = 0.5 * tangent / (1.0 / n as f64);
                residual[e] -= force;
                residual[e + 1] += force;
                diagonal[e] += stiffness;
                diagonal[e + 1] += stiffness;
                upper[e] -= stiffness;
                yielded |= point.yielding;
                expected_points.push(point);
            }
        }
        assert_close("force", &actual.residual, &residual, 1e-6, 2e-8);
        assert_close("diagonal", &actual.diagonal, &diagonal, 1e-3, 2e-8);
        assert_close("upper", &actual.upper, &upper, 1e-3, 2e-8);
        for (a, b) in actual.points.iter().zip(&expected_points) {
            assert_close("stress", &a.stress, &b.stress, 1e-3, 2e-8);
            assert_close("Fp", &a.plastic_gradient, &b.plastic_gradient, 1e-11, 2e-9);
            assert_close(
                "history",
                &[
                    a.axial_stretch,
                    a.lateral_stretch,
                    a.equivalent_plastic_strain,
                ],
                &[
                    b.axial_stretch,
                    b.lateral_stretch,
                    b.equivalent_plastic_strain,
                ],
                1e-11,
                2e-9,
            );
            assert_eq!(a.yielding, b.yielding);
        }
        old = actual.points;
        reference_old = expected_points;
    }
    assert!(yielded, "the test must exercise Voce plasticity");
    let mut inverted = vec![0.0; n + 1];
    inverted[1] = -2.0;
    assert!(device.assemble(&inverted, &old).is_err());
    // Failed line-search trials must not poison valid future evaluations.
    assert!(device.assemble(&vec![0.0; n + 1], &old).is_ok());
}
