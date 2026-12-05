//! Time setup and per-element evaluations with identical interpolation and quadrature.
use num_complex::Complex64;
use sonium_materials::{ComplexModulusCurve, ComplexModulusPoint, TemperatureInterpolation};
use std::hint::black_box;
use std::time::Instant;

fn integrate(mut modulus: impl FnMut(f64, f64) -> Complex64) -> Complex64 {
    let mut stiffness = Complex64::default();
    for i in 0..100_000 {
        let frequency = 10.0 + (i % 1000) as f64;
        let temperature = 280.0 + (i % 150) as f64 / 10.0;
        stiffness += black_box(modulus(frequency, temperature)) * (1.0 + (i % 5) as f64 / 8.0);
    }
    stiffness
}

fn main() {
    let mut points = Vec::new();
    for slice in 0..16 {
        for knot in 0..32 {
            let frequency_hz = 10.0 * 1.2_f64.powi(knot);
            let temperature_k = 280.0 + f64::from(slice);
            points.push(ComplexModulusPoint {
                frequency_hz,
                temperature_k,
                storage_pa: 1e6 * (300.0 / temperature_k) + 500.0 * frequency_hz.ln(),
                loss_pa: 100.0 * frequency_hz.sqrt(),
            });
        }
    }
    let curve = ComplexModulusCurve {
        points,
        temperature_interpolation: TemperatureInterpolation::Linear,
    };
    let start = Instant::now();
    let table = curve.prepare("fixture").unwrap();
    let setup = start.elapsed();
    let start = Instant::now();
    let direct = integrate(|f, t| curve.interpolate("fixture", f, t).unwrap());
    let direct_time = start.elapsed();
    let start = Instant::now();
    let prepared = integrate(|f, t| table.interpolate(f, t).unwrap());
    let prepared_time = start.elapsed();
    assert_eq!(prepared, direct);
    println!(
        "100000 element evaluations, setup {setup:?}, direct {direct_time:?}, prepared {prepared_time:?}, weighted modulus sum {prepared}"
    );
}
