//! f32 accuracy and slice-dispatch coverage.

use sonium_fastmath::{sincos_f32, sincos_f32_slice};

#[test]
fn f32_scalar_matches_platform_pair() {
    for i in 0..20_000 {
        let x = -1000.0_f32 + 2000.0 * i as f32 / 19_999.0;
        let (sin, cos) = sincos_f32(x);
        let (sin_ref, cos_ref) = x.sin_cos();
        assert!(
            (sin - sin_ref).abs() <= 3e-6,
            "sin error at {x}: {sin} vs {sin_ref}"
        );
        assert!(
            (cos - cos_ref).abs() <= 3e-6,
            "cos error at {x}: {cos} vs {cos_ref}"
        );
    }
}

fn f32_ulp_distance(a: f32, b: f32) -> u32 {
    let ordered = |value: f32| {
        let bits = value.to_bits();
        if bits >> 31 == 0 {
            bits | (1 << 31)
        } else {
            !bits
        }
    };
    ordered(a).abs_diff(ordered(b))
}

#[test]
fn f32_slice_matches_scalar_for_simd_widths_and_tail() {
    // The slice API may dispatch to SIMD f32 kernels while the
    // scalar entry point is the f64 kernel rounded once to f32,
    // so bitwise equality is dispatch-dependent and must not be
    // asserted. The contract is agreement within a few f32 ULPs
    // (SIMD kernel error plus one final rounding).
    let input: Vec<f32> = (0..37).map(|i| -17.0 + i as f32 * 0.91).collect();
    let mut sins = vec![0.0; input.len()];
    let mut coss = vec![0.0; input.len()];
    sincos_f32_slice(&input, &mut sins, &mut coss);
    for i in 0..input.len() {
        let (sin, cos) = sincos_f32(input[i]);
        assert!(
            f32_ulp_distance(sins[i], sin) <= 4,
            "sin slice/scalar ULP distance at {}: {} vs {sin}",
            input[i],
            sins[i]
        );
        assert!(
            f32_ulp_distance(coss[i], cos) <= 4,
            "cos slice/scalar ULP distance at {}: {} vs {cos}",
            input[i],
            coss[i]
        );
    }
}
