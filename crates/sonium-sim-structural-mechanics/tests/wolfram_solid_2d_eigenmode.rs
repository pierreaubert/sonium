use sonium_sim_structural_mechanics::{
    StructuralMaterial,
    beam::{Beam2DGeometry, Beam2DStudy, run_beam2d_modal},
};
const LENGTH_M: f64 = 10.0;
const HEIGHT_M: f64 = 0.7;
const YOUNG_MODULUS_PA: f64 = 210.0e9;
const POISSON_RATIO: f64 = 0.3;
const DENSITY_KG_M3: f64 = 7850.0;
const REFERENCE_FREQUENCY_HZ: f64 = 5.85289;

fn beam_frequency() -> f64 {
    run_beam2d_modal(&Beam2DStudy {
        name: "wolfram-2d-eigenmode-0001".into(),
        geometry: Beam2DGeometry {
            length_m: LENGTH_M,
            width_m: 1.0,
            height_m: HEIGHT_M,
            elements: 40,
        },
        material: StructuralMaterial {
            youngs_modulus_pa: YOUNG_MODULUS_PA,
            poisson_ratio: POISSON_RATIO,
            density_kg_m3: DENSITY_KG_M3,
            damping_ratio: 0.0,
        },
        vertical_tip_force_n: -1.0,
        timoshenko: false,
        modal_modes: 1,
    })
    .expect("matching Euler-Bernoulli beam modal solve")
    .frequencies_hz[0]
}

#[test]
fn beam_frequency_matches_reference() {
    let beam = beam_frequency();
    let beam_relative_error = ((beam - REFERENCE_FREQUENCY_HZ) / REFERENCE_FREQUENCY_HZ).abs();
    assert!(
        beam_relative_error < 0.005,
        "matching Sonium beam frequency {beam:.9} Hz versus Wolfram {REFERENCE_FREQUENCY_HZ:.9} Hz, relative error {beam_relative_error:.3e}"
    );
}
