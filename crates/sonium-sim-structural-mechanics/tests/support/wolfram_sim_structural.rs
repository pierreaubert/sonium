use serde_json::{Value, json};
use sonium_sim_structural_mechanics::{Beam2DStudy, run_beam2d_static};
pub fn structural_case() -> Value {
    let study = Beam2DStudy::introductory();
    let result = run_beam2d_static(&study).expect("solve introductory cantilever");

    json!({
        "length_m": study.geometry.length_m,
        "width_m": study.geometry.width_m,
        "height_m": study.geometry.height_m,
        "youngs_modulus_pa": study.material.youngs_modulus_pa,
        "tip_force_n": study.vertical_tip_force_n,
        "actual_tip_deflection_m": result.tip_deflection_m,
        "actual_solver_residual": result.solver_residual,
        "actual_force_balance_residual_n": result.force_balance_residual_n,
        "actual_free_equilibrium_residual_n": result.free_equilibrium_residual_n,
        "actual_energy_balance_relative_error": result.energy_balance_relative_error,
        "actual_applied_force_n": result.applied_force_n,
        "actual_reaction_force_n": result.reaction_force_n,
        "actual_reaction_moment_nm": result.reaction_moment_nm,
        "actual_strain_energy_j": result.strain_energy_j,
        "actual_max_displacement_m": result.max_displacement_m,
        "elements": result.elements,
        "actual_nodal_displacement": result.displacement
    })
}
