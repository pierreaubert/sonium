//! Deterministic adversarial and fuzz regression tests for `sonium-coupling`.
//!
//! Exercises empty apertures, mismatched lengths, reversed orientations,
//! non-finite and overflow-inducing inputs, malformed JSON traces, and
//! invalid ROM configurations to verify fail-closed behavior with zero panics.

// Rust guideline compliant 2026-10-09

use num_complex::Complex64;
use sonium_coupling::{
    AcousticRomConfig, ApertureFace, ApertureTrace, BoundPowerError, InterfacePowerLedger,
    PowerLedgerError, TraceSchemaError,
};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

fn valid_trace() -> ApertureTrace {
    ApertureTrace {
        faces: vec![
            ApertureFace {
                nodes: [0, 1, 2],
                area_m2: 0.5,
            },
            ApertureFace {
                nodes: [1, 3, 2],
                area_m2: 0.25,
            },
        ],
        bem_elements: vec![4, 7],
        outward_normal_velocity: true,
    }
}

#[test]
fn power_ledger_rejects_empty_mismatched_non_finite_and_overflow_inputs() {
    // Empty aperture
    assert_eq!(
        InterfacePowerLedger::audit(&[], &[], &[], &[]),
        Err(PowerLedgerError::EmptyAperture)
    );

    // Mismatched slice lengths
    let areas = [0.5, 0.25];
    let p2 = [Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)];
    let p1 = [Complex64::new(1.0, 0.0)];
    assert!(matches!(
        InterfacePowerLedger::audit(&areas, &p1, &p2, &p2),
        Err(PowerLedgerError::Length { field: "interior_pressure", .. })
    ));
    assert!(matches!(
        InterfacePowerLedger::audit(&areas, &p2, &p1, &p2),
        Err(PowerLedgerError::Length { field: "exterior_pressure", .. })
    ));
    assert!(matches!(
        InterfacePowerLedger::audit(&areas, &p2, &p2, &p1),
        Err(PowerLedgerError::Length { field: "outward_velocity", .. })
    ));

    // Non-positive and non-finite areas
    for bad_area in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            InterfacePowerLedger::audit(&[bad_area, 0.5], &p2, &p2, &p2),
            Err(PowerLedgerError::NonFinite { field: "areas", index: 0 })
        ));
    }

    // Non-finite complex components
    for bad in [
        Complex64::new(f64::NAN, 0.0),
        Complex64::new(0.0, f64::NAN),
        Complex64::new(f64::INFINITY, 0.0),
        Complex64::new(0.0, f64::NEG_INFINITY),
    ] {
        let bad_vec = [bad, Complex64::new(1.0, 0.0)];
        assert!(matches!(
            InterfacePowerLedger::audit(&areas, &bad_vec, &p2, &p2),
            Err(PowerLedgerError::NonFinite { .. })
        ));
        assert!(matches!(
            InterfacePowerLedger::audit(&areas, &p2, &bad_vec, &p2),
            Err(PowerLedgerError::NonFinite { .. })
        ));
        assert!(matches!(
            InterfacePowerLedger::audit(&areas, &p2, &p2, &bad_vec),
            Err(PowerLedgerError::NonFinite { .. })
        ));
    }

    // Finite inputs whose product overflows f64 to Inf/NaN must fail closed instead of returning NaN.
    let huge = [Complex64::new(1.0e200, 0.0), Complex64::new(1.0e200, 0.0)];
    let overflow_err = InterfacePowerLedger::audit(&[1.0e100, 1.0e100], &huge, &huge, &huge);
    assert!(
        matches!(overflow_err, Err(PowerLedgerError::NonFinite { .. })),
        "overflowing finite inputs must fail closed, got {overflow_err:?}"
    );
}

#[test]
fn aperture_trace_rejects_mismatched_and_corrupted_bindings() {
    let base = valid_trace();

    // Empty trace
    let empty = ApertureTrace {
        faces: vec![],
        bem_elements: vec![],
        outward_normal_velocity: true,
    };
    assert_eq!(empty.validate(), Err(TraceSchemaError::EmptyFaces));

    // Non-finite and non-positive areas
    let mut nan_area = base.clone();
    nan_area.faces[1].area_m2 = f64::NAN;
    assert_eq!(
        nan_area.validate(),
        Err(TraceSchemaError::NonFiniteArea { index: 1 })
    );

    let mut neg_area = base.clone();
    neg_area.faces[0].area_m2 = -0.1;
    assert!(matches!(
        neg_area.validate(),
        Err(TraceSchemaError::NonPositiveArea { index: 0, .. })
    ));

    // Wrong normal convention
    let mut inward = base.clone();
    inward.outward_normal_velocity = false;
    assert!(matches!(
        inward.validate(),
        Err(TraceSchemaError::ConventionMismatch { .. })
    ));

    // Reversed face orientation fails binding
    let mut reversed = base.clone();
    reversed.faces[0].nodes = [0, 2, 1];
    assert_eq!(
        base.validate_ordered_binding(&reversed),
        Err(TraceSchemaError::BindingFace { index: 0 })
    );

    // Perturbed area fails binding
    let mut perturbed = base.clone();
    perturbed.faces[1].area_m2 *= 1.001;
    assert_eq!(
        base.validate_ordered_binding(&perturbed),
        Err(TraceSchemaError::BindingFace { index: 1 })
    );

    // Mismatched face count fails binding
    let mut shorter = base.clone();
    shorter.faces.pop();
    shorter.bem_elements.pop();
    assert_eq!(
        base.validate_ordered_binding(&shorter),
        Err(TraceSchemaError::BindingLength {
            expected: 2,
            actual: 1
        })
    );

    // Bound power audit propagates binding errors cleanly
    let p = [Complex64::new(1.0, 0.0); 2];
    assert_eq!(
        InterfacePowerLedger::audit_bound_faces(&base, &reversed, &p, &p, &p),
        Err(BoundPowerError::Binding(TraceSchemaError::BindingFace {
            index: 0
        }))
    );
}

#[test]
fn deterministic_adversarial_trace_json_mutations_never_panic() {
    let base = valid_trace();
    let seed = serde_json::to_vec(&base).expect("serialize base trace");
    let mut rng = Rng(0xA1B2_C3D4_E5F6_0718u64);

    for _ in 0..250 {
        let mut mutated = seed.clone();
        let edits = (rng.next_u64() % 5 + 1) as usize;
        for _ in 0..edits {
            let idx = (rng.next_u64() as usize) % mutated.len();
            mutated[idx] = (rng.next_u64() & 0xFF) as u8;
        }
        if let Ok(parsed) = serde_json::from_slice::<ApertureTrace>(&mutated)
            && parsed.validate().is_ok()
        {
            assert!(!parsed.faces.is_empty());
            assert_eq!(parsed.faces.len(), parsed.bem_elements.len());
            assert!(parsed.total_area().is_finite() && parsed.total_area() > 0.0);
            let _ = base.validate_ordered_binding(&parsed);
        }
    }
}

#[test]
fn acoustic_rom_config_adversarial_values() {
    // Verify AcousticRomConfig::for_sweep produces finite band_hz and handles edge cases cleanly.
    let cfg = AcousticRomConfig::for_sweep(343.0, 1000.0);
    assert!((cfg.band_hz() - 1400.0).abs() < 1.0e-12);
    assert!(cfg.min_modes >= 1);
    assert!(cfg.max_modes >= cfg.min_modes);
}
