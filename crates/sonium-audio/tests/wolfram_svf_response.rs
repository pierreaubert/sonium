//! Wolfram cross-check: TPT-SVF lowpass complex response.
//!
//! Oracle: `wolfram/svf_response.wls` (bilinear-discretized analog
//! prototype — the exact mapping TPT implements — evaluated by an
//! independent CAS). Tolerance 1e-6 relative on complex values.

use num_complex::Complex64;
use sonium_audio::iir::{SvfFilter, SvfFilterType};
use sonium_qa_support::wolfram_audio::{
    QaResult, complex_rel_error, emit_result, provenance, reference_in,
};

const CASE: &str = "svf_response";
const CASE_ID: &str = "audio.svf-response.v1";
const TOL: f64 = 1e-6;

#[test]
fn wolfram_svf_response() {
    let ref_json = reference_in(env!("CARGO_MANIFEST_DIR"), CASE, "svf_response.wls")
        .expect("required Wolfram comparison reference");
    assert_eq!(ref_json["case"], CASE_ID);
    let freqs: Vec<f64> = serde_json::from_value(ref_json["freqs_hz"].clone()).unwrap();
    let pairs: Vec<[f64; 2]> = serde_json::from_value(ref_json["response_re_im"].clone()).unwrap();

    let svf = SvfFilter::new(
        SvfFilterType::Lowpass,
        1000.0,
        48000.0,
        std::f64::consts::FRAC_1_SQRT_2,
        0.0,
    );
    let mut max_err = 0.0f64;
    for (f, pair) in freqs.iter().zip(pairs.iter()) {
        let rust = svf.response_at(*f);
        let expected = Complex64::new(pair[0], pair[1]);
        let err = complex_rel_error(rust, expected);
        assert!(
            err <= TOL,
            "H({f} Hz): rust={rust:?} expected={expected:?} rel_err={err:.3e} tol={TOL:.1e}"
        );
        max_err = max_err.max(err);
    }
    emit_result(&QaResult {
        case: CASE_ID.to_string(),
        pass: true,
        metric: "complex_response_relative_error".to_string(),
        unit: "ratio".to_string(),
        error: max_err,
        tolerance: TOL,
        allowance_sha256: sonium_qa_support::wolfram_audio::allowance_digest(&ref_json).unwrap(),
        provenance: provenance(),
    });
}
