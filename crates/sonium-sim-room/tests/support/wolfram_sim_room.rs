use num_complex::Complex64;
use serde_json::{Value, json};
use sonium_sim_room::fast_room::{FastRoomConfig, run_fast_hybrid_with_config};
use sonium_xem::{
    Directivity, DirectivityGrid, Point3D, RectangularRoom, RoomGeometry, RoomSimulation, Source,
    SurfaceConfig,
};

fn complex_json(value: Complex64) -> Value {
    json!([value.re, value.im])
}

pub fn room_case() -> Value {
    // Above the forced 20 Hz blend transition, with perfectly absorbing
    // boundaries, the hybrid solver reduces exactly to the direct free-field
    // Green function exp(+ikr)/(4 pi r) for its exp(-i omega t) convention.
    let source_position = Point3D::new(1.0, 1.2, 1.1);
    let listeners = vec![
        Point3D::new(2.1, 1.5, 1.15),
        Point3D::new(3.4, 2.7, 1.2),
        Point3D::new(4.2, 3.1, 2.2),
    ];
    let source = Source::new(
        source_position,
        Directivity::Grid(DirectivityGrid::omnidirectional()),
        1.0,
    )
    .with_name("wolfram-free-field".into());
    let mut simulation = RoomSimulation::new(
        RoomGeometry::Rectangular(RectangularRoom::new(5.0, 4.0, 2.8)),
        vec![source],
        listeners.clone(),
    );
    simulation.frequencies = vec![400.0, 1_000.0, 2_400.0];
    let absorbing = SurfaceConfig::Absorption { coefficient: 1.0 };
    simulation.boundaries.floor = absorbing.clone();
    simulation.boundaries.ceiling = absorbing.clone();
    simulation.boundaries.walls = absorbing;
    let config = FastRoomConfig {
        modal_damping_floor: 5.0e-4,
        modal_frequency_margin: 1.25,
        image_order: 1,
        max_path_time: 1.0,
        min_transition_hz: 20.0,
        max_transition_hz: 20.0,
    };
    let free_field = run_fast_hybrid_with_config(&simulation, &config)
        .expect("run direct-path room reference case");

    // Zero absorption adds exactly the six first-order rectangular-room
    // images to the direct path when image_order is one.
    let reflecting = SurfaceConfig::Absorption { coefficient: 0.0 };
    simulation.boundaries.floor = reflecting.clone();
    simulation.boundaries.ceiling = reflecting.clone();
    simulation.boundaries.walls = reflecting;
    let first_order = run_fast_hybrid_with_config(&simulation, &config)
        .expect("run first-order image room reference case");

    let pressure_grid = |pressures: &[Vec<Complex64>]| {
        pressures
            .iter()
            .map(|row| row.iter().copied().map(complex_json).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    };

    json!({
        "room_dimensions_m": [5.0, 4.0, 2.8],
        "source_m": [source_position.x, source_position.y, source_position.z],
        "listeners_m": listeners.iter().map(|p| [p.x, p.y, p.z]).collect::<Vec<_>>(),
        "frequencies_hz": simulation.frequencies,
        "sound_speed_m_s": simulation.speed_of_sound,
        "actual_free_field_pressures": pressure_grid(&free_field.pressures[0]),
        "actual_first_order_pressures": pressure_grid(&first_order.pressures[0])
    })
}
