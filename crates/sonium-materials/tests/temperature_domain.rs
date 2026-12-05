use num_complex::Complex64;
use sonium_materials::{
    ComplexModulusCurve, ComplexModulusPoint, MaterialError, TemperatureInterpolation,
};

fn curve(policy: TemperatureInterpolation) -> ComplexModulusCurve {
    let mut points = Vec::new();
    for temperature_k in [280.0, 300.0] {
        for (frequency_hz, delta) in [(10.0, 0.0), (1000.0, 4.0)] {
            points.push(ComplexModulusPoint {
                frequency_hz,
                temperature_k,
                storage_pa: temperature_k + delta,
                loss_pa: (temperature_k - 280.0) / 2.0 + delta,
            });
        }
    }
    ComplexModulusCurve {
        points,
        temperature_interpolation: policy,
    }
}

#[test]
fn prepared_and_direct_evaluations_obey_the_serialized_policy() {
    use TemperatureInterpolation::{Linear, Nearest};
    for (policy, midpoint, above) in [(Nearest, 280., 300.), (Linear, 290., 291.)] {
        let curve = curve(policy);
        let json = serde_json::to_string(&curve).unwrap();
        if policy == Nearest {
            // Preserve canonical JSON and checksums for existing version-1 packs.
            assert!(!json.contains("temperature_interpolation"));
        } else {
            assert!(json.contains("linear"));
        }
        let curve: ComplexModulusCurve = serde_json::from_str(&json).unwrap();
        let table = curve.prepare("rubber").unwrap();
        for f in [10.0, 100.0, 1000.0] {
            for (t, expected) in [
                (280.0, 280.0),
                (290.0, midpoint),
                (291.0, above),
                (300.0, 300.0),
            ] {
                let delta = (f / 10.0_f64).log10() * 2.0;
                let value = Complex64::new(expected + delta, (expected - 280.0) / 2.0 + delta);
                for actual in [curve.interpolate("rubber", f, t), table.interpolate(f, t)] {
                    assert!((actual.unwrap() - value).norm() < 1e-12);
                }
            }
        }
        for (f, t) in [
            (9.0, 290.0),
            (1001., 290.),
            (100., 279.),
            (100., 800.),
            (100., f64::NAN),
        ] {
            assert!(matches!(
                table.interpolate(f, t),
                Err(MaterialError::OutOfDomain { .. })
            ));
            assert!(matches!(
                curve.interpolate("rubber", f, t),
                Err(MaterialError::OutOfDomain { .. })
            ));
        }
    }
}

#[test]
fn linear_temperature_interpolation_requires_overlapping_frequency_support() {
    let mut curve = curve(TemperatureInterpolation::Linear);
    curve.points[2].frequency_hz = 200.0;
    let table = curve.prepare("rubber").unwrap();
    assert!(table.interpolate(100.0, 280.0).is_ok());
    assert!(table.interpolate(100.0, 280.01).is_err());
    curve.points.clear();
    assert!(curve.interpolate("empty", 100.0, 290.0).is_err());
    assert!(curve.prepare("empty").is_err());
}
