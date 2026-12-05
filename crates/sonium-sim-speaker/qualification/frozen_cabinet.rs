//! Shared source and geometry of the frozen CEA fixture.

use sonium_sim_speaker::model::{
    CabinetDimensions, DriverConfig, LoudspeakerModel, SeparatorConfig, SimulationConfig,
    SpeakerMaterialAssignment,
};

pub fn frozen_cabinet() -> LoudspeakerModel {
    let woofer_radius = 0.065;
    let woofer_velocity = 0.001;
    let frequency = 1000.0;
    let c = 343.0;
    let rho = 1.21;

    LoudspeakerModel {
        cabinet: CabinetDimensions {
            height: 0.36,
            width: 0.22,
            depth: 0.20,
        },
        woofer: DriverConfig {
            radius: woofer_radius,
            x_offset: 0.0,
            y_offset: -0.055,
            piston_velocity: woofer_velocity,
            transfer_function: None,
            driver_model: None,
            cone: None,
        },
        tweeter: DriverConfig {
            radius: 0.012,
            x_offset: 0.0,
            y_offset: 0.095,
            piston_velocity: 0.0,
            transfer_function: None,
            driver_model: None,
            cone: None,
        },
        separator: SeparatorConfig {
            y_position: 0.035,
            thickness: 0.012,
        },
        waveguide: None,
        materials: SpeakerMaterialAssignment::default(),
        simulation: SimulationConfig {
            freq_start: frequency,
            freq_end: frequency,
            freq_points: 1,
            speed_of_sound: c,
            air_density: rho,
            max_mesh_frequency: Some(frequency),
        },
        additional_drivers: Vec::new(),
        product_design: None,
    }
}
