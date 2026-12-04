#[path = "../../sonium-qa/wolfram/structural_eigenproblem_reference.rs"]
mod reference;
use reference::{assert_spectrum_close, wolfram_reference};
use sonium_sim_structural_mechanics::{
    StructuralMaterial,
    beam::{Beam2DGeometry, Beam2DStudy, run_beam2d_modal},
};
fn solve_cantilever_beam() -> Vec<f64> {
    run_beam2d_modal(&Beam2DStudy {
        name: "wolfram-cantilever-beam".into(),
        geometry: Beam2DGeometry {
            length_m: 1.0,
            width_m: 0.1,
            height_m: 0.05,
            elements: 40,
        },
        material: StructuralMaterial {
            youngs_modulus_pa: 2.0e7,
            poisson_ratio: 0.3,
            density_kg_m3: 1000.0,
            damping_ratio: 0.0,
        },
        vertical_tip_force_n: -1.0,
        timoshenko: false,
        modal_modes: 3,
    })
    .expect("Sonium should solve the cantilever beam modes")
    .frequencies_hz
}

#[test]
fn sonium_reproduces_wolfram_structural_eigenproblem_families() {
    let beam = solve_cantilever_beam();
    assert!(beam.windows(2).all(|pair| pair[0] < pair[1]));

    if let Some(reference) = wolfram_reference() {
        assert_eq!(reference.schema_version, 1);
        assert_spectrum_close(
            "Euler-Bernoulli cantilever",
            &beam,
            &reference.beam_frequencies_hz,
            0.015,
        );
    }
}
