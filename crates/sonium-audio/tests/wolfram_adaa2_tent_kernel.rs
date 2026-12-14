//! Wolfram cross-check: ADAA2 tent-kernel convolution and `tanh` antiderivatives.
//!
//! Oracle: `wolfram/adaa2_tent_kernel.wls` (symbolic `Log[Cosh[x]]` /
//! `PolyLog[2, -Exp[-2|x|]]` antiderivatives + direct `NIntegrate` of the
//! continuous-time tent kernel).
//!
//! Cross-checks:
//! 1. `sonium_audio::analog::hermite_lut::HermiteAdaaTable` (`eval`, `eval_ad1`,
//!    `eval_ad2`) against symbolic `tanh`, `F1`, and `F2`.
//! 2. `sonium_audio::dsp::adaa::adaa2_tanh` against direct tent-kernel integration on
//!    a linear ramp, a non-monotonic sine crest (where `x[n] ~ x[n-2]`), and
//!    a sub-`1e-4` quiet zero-crossing sequence.

// Rust guideline compliant 2026-10-09

use sonium_audio::analog::hermite_lut::HermiteAdaaTable;
use sonium_audio::dsp::adaa::adaa2_tanh;
use sonium_qa_support::wolfram_audio::{
    QaResult, allowance_digest, assert_close_abs, emit_result, provenance, reference_in,
};

const CASE: &str = "adaa2_tent_kernel";
const CASE_ID: &str = "audio.adaa2-tent-kernel.v1";
const TOL_ABS: f64 = 1e-6;

#[test]
fn wolfram_adaa2_tent_kernel() {
    let ref_json = reference_in(env!("CARGO_MANIFEST_DIR"), CASE, "adaa2_tent_kernel.wls")
        .expect("required Wolfram comparison reference");
    assert_eq!(ref_json["case"], CASE_ID);

    let grid: Vec<f64> = serde_json::from_value(ref_json["grid_points"].clone()).unwrap();
    let exp_f: Vec<f64> = serde_json::from_value(ref_json["tanh_f"].clone()).unwrap();
    let exp_f1: Vec<f64> = serde_json::from_value(ref_json["tanh_f1"].clone()).unwrap();
    let exp_f2: Vec<f64> = serde_json::from_value(ref_json["tanh_f2"].clone()).unwrap();

    let table = HermiteAdaaTable::build(-6.0, 6.0, 512, f64::tanh, |x| 1.0 / x.cosh().powi(2));
    let mut max_err: f64 = 0.0;

    for i in 0..grid.len() {
        let x = grid[i];
        let af = table.eval(x);
        let af1 = table.eval_ad1(x);
        let af2 = table.eval_ad2(x);
        assert_close_abs(af, exp_f[i], TOL_ABS, &format!("hermite tanh({x})"));
        assert_close_abs(af1, exp_f1[i], TOL_ABS, &format!("hermite F1({x})"));
        assert_close_abs(af2, exp_f2[i], TOL_ABS, &format!("hermite F2({x})"));
        max_err = max_err
            .max((af - exp_f[i]).abs())
            .max((af1 - exp_f1[i]).abs())
            .max((af2 - exp_f2[i]).abs());
    }

    for (name, in_key, out_key) in [
        ("ramp", "ramp_in", "ramp_out"),
        ("sine", "sine_in", "sine_out"),
        ("quiet", "quiet_in", "quiet_out"),
    ] {
        let input: Vec<f64> = serde_json::from_value(ref_json[in_key].clone()).unwrap();
        let expected: Vec<f64> = serde_json::from_value(ref_json[out_key].clone()).unwrap();
        let mut adaa = adaa2_tanh();
        for (i, (&x, &exp)) in input.iter().zip(expected.iter()).enumerate() {
            let actual = f64::from(adaa.process(x as f32));
            assert_close_abs(actual, exp, TOL_ABS, &format!("adaa2 {name}[{i}]"));
            max_err = max_err.max((actual - exp).abs());
        }
    }

    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "max_absolute_error".to_string(),
        unit: "amplitude".to_string(),
        error: max_err,
        tolerance: TOL_ABS,
        allowance_sha256: allowance_digest(&ref_json).expect("numeric oracle allowances"),
        provenance: provenance(),
    });
}
