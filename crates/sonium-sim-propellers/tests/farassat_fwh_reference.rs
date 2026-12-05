use std::f64::consts::PI;

use sonium_sim_propellers::{
    FarassatFwhElementResult, FarassatFwhError, FarassatFwhOptions, MovingFwhElementHistory,
    MovingFwhSample, Point3, evaluate_farassat_1a_reference,
};

fn point(x: f64, y: f64, z: f64) -> Point3 {
    Point3 { x, y, z }
}

fn sample(
    time_s: f64,
    position: Point3,
    normal: Point3,
    area_m2: f64,
    pressure_pa: f64,
    normal_velocity_m_s: f64,
) -> MovingFwhSample {
    MovingFwhSample {
        time_s,
        position,
        normal,
        area_m2,
        pressure_pa,
        normal_velocity_m_s,
    }
}

fn stationary_history(
    normal: Point3,
    area_m2: f64,
    pressure_rate_pa_s: f64,
    normal_velocity_rate_m_s2: f64,
) -> MovingFwhElementHistory {
    MovingFwhElementHistory {
        samples: vec![
            sample(0.0, point(0.0, 0.0, 0.0), normal, area_m2, 0.0, 0.0),
            sample(
                1.0,
                point(0.0, 0.0, 0.0),
                normal,
                area_m2,
                pressure_rate_pa_s,
                normal_velocity_rate_m_s2,
            ),
        ],
    }
}

fn options(observer_time_s: f64, observer_position: Point3) -> FarassatFwhOptions {
    FarassatFwhOptions {
        observer_time_s,
        observer_position,
        minimum_observer_distance_m: 0.1,
        maximum_source_mach: 0.9,
        minimum_doppler_factor: 0.1,
        retarded_time_tolerance_s: 1.0e-12,
        maximum_retarded_iterations: 128,
        ..FarassatFwhOptions::default()
    }
}

fn expected_stationary_loading(
    pressure_pa: f64,
    pressure_rate_pa_s: f64,
    area_m2: f64,
    normal_projection: f64,
    distance_m: f64,
    sound_speed_m_s: f64,
) -> f64 {
    let load = pressure_pa * area_m2 * normal_projection;
    let load_rate = pressure_rate_pa_s * area_m2 * normal_projection;
    (load_rate / (sound_speed_m_s * distance_m) + load / distance_m.powi(2)) / (4.0 * PI)
}

fn assert_element_finite(element: FarassatFwhElementResult) {
    assert!(element.retarded_time_s.is_finite());
    assert!(element.source_observer_distance_m.is_finite());
    assert!(element.source_observer_distance_m > 0.0);
    assert!(element.source_mach.is_finite());
    assert!(element.doppler_factor.is_finite());
    assert!(element.doppler_factor > 0.0);
    assert!(element.thickness_pressure_pa.is_finite());
    assert!(element.loading_pressure_pa.is_finite());
    assert!(element.total_pressure_pa.is_finite());
}

#[test]
fn stationary_thickness_term_matches_farassat_1a_identity() {
    let density = 1.2;
    let sound_speed = 343.0;
    let area = 0.2;
    let velocity_rate = 1.5;
    let distance = 10.0;
    let observer_time = 0.5 + distance / sound_speed;
    let result = evaluate_farassat_1a_reference(
        &[stationary_history(
            point(0.0, 0.0, 1.0),
            area,
            0.0,
            velocity_rate,
        )],
        options(observer_time, point(0.0, 0.0, distance)),
    )
    .expect("stationary thickness reference");

    let expected = density * area * velocity_rate / (4.0 * PI * distance);
    assert!((result.thickness_pressure_pa - expected).abs() < 1.0e-13);
    assert!(result.loading_pressure_pa.abs() < 1.0e-14);
    assert!((result.total_pressure_pa - expected).abs() < 1.0e-13);
    assert!((result.elements[0].retarded_time_s - 0.5).abs() < 1.0e-12);
    assert_element_finite(result.elements[0]);
    assert!(result.is_finite());
}

#[test]
fn stationary_loading_term_matches_farassat_1a_dipole_identity() {
    let sound_speed = 343.0;
    let area = 0.2;
    let pressure_rate = 3.0;
    let pressure_at_retarded_time = 1.5;
    let distance = 10.0;
    let observer_time = 0.5 + distance / sound_speed;
    let history = stationary_history(point(0.0, 0.0, 1.0), area, pressure_rate, 0.0);
    let result = evaluate_farassat_1a_reference(
        &[history],
        options(observer_time, point(0.0, 0.0, distance)),
    )
    .expect("stationary loading reference");

    let expected = expected_stationary_loading(
        pressure_at_retarded_time,
        pressure_rate,
        area,
        1.0,
        distance,
        sound_speed,
    );
    assert!(result.thickness_pressure_pa.abs() < 1.0e-14);
    assert!((result.loading_pressure_pa - expected).abs() < 1.0e-13);
    assert!((result.total_pressure_pa - expected).abs() < 1.0e-13);
}

#[test]
fn signed_loading_follows_surface_normal_directivity() {
    let distance = 10.0;
    let observer_time = 0.5 + distance / 343.0;
    let positive = evaluate_farassat_1a_reference(
        &[stationary_history(point(0.0, 0.0, 1.0), 0.2, 1.0, 0.0)],
        options(observer_time, point(0.0, 0.0, distance)),
    )
    .expect("positive loading");
    let negative = evaluate_farassat_1a_reference(
        &[stationary_history(point(0.0, 0.0, -1.0), 0.2, 1.0, 0.0)],
        options(observer_time, point(0.0, 0.0, distance)),
    )
    .expect("negative loading");
    assert!(positive.loading_pressure_pa > 0.0);
    assert!(negative.loading_pressure_pa < 0.0);
    assert!((positive.loading_pressure_pa + negative.loading_pressure_pa).abs() < 1.0e-14);
}

#[test]
fn stationary_terms_add_over_elements_and_keep_retarded_diagnostics() {
    let distance = 10.0;
    let observer_time = 0.5 + distance / 343.0;
    let first = stationary_history(point(0.0, 0.0, 1.0), 0.2, 2.0, 0.5);
    let second = stationary_history(point(0.0, 0.0, 1.0), 0.3, 4.0, 1.0);
    let result = evaluate_farassat_1a_reference(
        &[first, second],
        options(observer_time, point(0.0, 0.0, distance)),
    )
    .expect("multiple Farassat elements");
    assert_eq!(result.elements.len(), 2);
    for element in result.elements {
        assert_element_finite(element);
    }
    let expected_thickness = 1.2 * (0.2 * 0.5 + 0.3 * 1.0) / (4.0 * PI * distance);
    assert!((result.thickness_pressure_pa - expected_thickness).abs() < 1.0e-13);
    assert!(
        (result.total_pressure_pa - result.thickness_pressure_pa - result.loading_pressure_pa)
            .abs()
            < 1.0e-14
    );
}

#[test]
fn moving_source_matches_explicit_farassat_motion_terms() {
    let speed = 34.3;
    let sound_speed = 343.0;
    let distance_axis = 10.0;
    let area = 0.2;
    let pressure = 2.0;
    let observer_position = point(0.0, 0.0, distance_axis);
    let source_time = 0.5;
    let source_position = point(speed * source_time, 0.0, 0.0);
    let source_distance =
        (source_position.x * source_position.x + distance_axis * distance_axis).sqrt();
    let observer_time = source_time + source_distance / sound_speed;
    let result = evaluate_farassat_1a_reference(
        &[MovingFwhElementHistory {
            samples: vec![
                sample(
                    0.0,
                    point(0.0, 0.0, 0.0),
                    point(0.0, 0.0, 1.0),
                    area,
                    pressure,
                    0.0,
                ),
                sample(
                    1.0,
                    point(speed, 0.0, 0.0),
                    point(0.0, 0.0, 1.0),
                    area,
                    pressure,
                    0.0,
                ),
            ],
        }],
        options(observer_time, observer_position),
    )
    .expect("moving Farassat element");

    let direction = point(
        -source_position.x / source_distance,
        0.0,
        distance_axis / source_distance,
    );
    let mach = speed / sound_speed;
    let m_r = mach * direction.x;
    let m_squared = mach * mach;
    let doppler = 1.0 - m_r;
    let load = pressure * area;
    let l_r = load * direction.z;
    let expected = (l_r / (source_distance.powi(2) * doppler.powi(2))
        + l_r * (m_r - m_squared) / (source_distance.powi(2) * doppler.powi(3)))
        / (4.0 * PI);
    assert!((result.loading_pressure_pa - expected).abs() < 1.0e-13);
    assert!((result.elements[0].doppler_factor - doppler).abs() < 1.0e-12);
    assert!((result.elements[0].source_observer_distance_m - source_distance).abs() < 1.0e-12);
}

#[test]
fn retarded_time_selects_later_segment_of_piecewise_history() {
    let distance = 10.0;
    let history = MovingFwhElementHistory {
        samples: vec![
            sample(
                0.0,
                point(0.0, 0.0, 0.0),
                point(0.0, 0.0, 1.0),
                0.2,
                0.0,
                0.0,
            ),
            sample(
                1.0,
                point(0.0, 0.0, 0.0),
                point(0.0, 0.0, 1.0),
                0.2,
                1.0,
                0.0,
            ),
            sample(
                2.0,
                point(0.0, 0.0, 0.0),
                point(0.0, 0.0, 1.0),
                0.2,
                3.0,
                0.0,
            ),
        ],
    };
    let result = evaluate_farassat_1a_reference(
        &[history],
        options(1.5 + distance / 343.0, point(0.0, 0.0, distance)),
    )
    .expect("later retarded segment");
    assert!((result.elements[0].retarded_time_s - 1.5).abs() < 1.0e-12);
    assert!(result.loading_pressure_pa > 0.0);
}

#[test]
fn malformed_histories_and_options_fail_closed() {
    let valid = stationary_history(point(0.0, 0.0, 1.0), 0.2, 1.0, 1.0);
    assert!(matches!(
        evaluate_farassat_1a_reference(&[], FarassatFwhOptions::default()),
        Err(FarassatFwhError::EmptySurface)
    ));
    let mut short = valid.clone();
    short.samples.pop();
    assert!(matches!(
        evaluate_farassat_1a_reference(&[short], FarassatFwhOptions::default()),
        Err(FarassatFwhError::InsufficientSamples { .. })
    ));
    let mut non_finite = valid.clone();
    non_finite.samples[1].pressure_pa = f64::NAN;
    assert!(matches!(
        evaluate_farassat_1a_reference(&[non_finite], FarassatFwhOptions::default()),
        Err(FarassatFwhError::InvalidSample {
            field: "pressure_pa",
            ..
        })
    ));
    let mut non_increasing = valid.clone();
    non_increasing.samples[1].time_s = 0.0;
    assert!(matches!(
        evaluate_farassat_1a_reference(&[non_increasing], FarassatFwhOptions::default()),
        Err(FarassatFwhError::NonIncreasingTime { .. })
    ));
    let invalid_options = FarassatFwhOptions {
        sound_speed_m_s: 0.0,
        ..FarassatFwhOptions::default()
    };
    assert!(matches!(
        evaluate_farassat_1a_reference(&[valid], invalid_options),
        Err(FarassatFwhError::InvalidOptions {
            field: "sound_speed_m_s",
            ..
        })
    ));
}

#[test]
fn budgets_and_observer_admission_fail_closed() {
    let history = stationary_history(point(0.0, 0.0, 1.0), 0.2, 1.0, 1.0);
    let mut too_many_samples = FarassatFwhOptions::default();
    too_many_samples.maximum_samples_per_element = 1;
    assert!(matches!(
        evaluate_farassat_1a_reference(&[history.clone()], too_many_samples),
        Err(FarassatFwhError::InvalidOptions { .. })
    ));
    let mut too_many_total = FarassatFwhOptions::default();
    too_many_total.maximum_total_samples = 2;
    assert!(matches!(
        evaluate_farassat_1a_reference(&[history.clone(), history.clone()], too_many_total),
        Err(FarassatFwhError::TooManyTotalSamples { .. })
    ));
    let outside =
        evaluate_farassat_1a_reference(&[history.clone()], options(0.0, point(0.0, 0.0, 10.0)));
    assert!(matches!(
        outside,
        Err(FarassatFwhError::RetardedTimeOutsideHistory { .. })
    ));
    let close = evaluate_farassat_1a_reference(
        &[history.clone()],
        options(0.5 + 0.01 / 343.0, point(0.0, 0.0, 0.01)),
    );
    assert!(matches!(
        close,
        Err(FarassatFwhError::ObserverTooClose { .. })
    ));
    let mut no_convergence = options(0.37 + 10.0 / 343.0, point(0.0, 0.0, 10.0));
    no_convergence.maximum_retarded_iterations = 1;
    no_convergence.retarded_time_tolerance_s = 1.0e-14;
    assert!(matches!(
        evaluate_farassat_1a_reference(&[history], no_convergence),
        Err(FarassatFwhError::RetardedTimeNoConvergence { .. })
    ));
}

#[test]
fn source_mach_and_doppler_limits_fail_closed() {
    let moving = MovingFwhElementHistory {
        samples: vec![
            sample(
                0.0,
                point(0.0, 0.0, 0.0),
                point(0.0, 0.0, 1.0),
                0.2,
                1.0,
                0.0,
            ),
            sample(
                1.0,
                point(0.0, 0.0, 300.0),
                point(0.0, 0.0, 1.0),
                0.2,
                1.0,
                0.0,
            ),
        ],
    };
    let mut mach_options = options(0.5 + 250.0 / 343.0, point(0.0, 0.0, 400.0));
    mach_options.maximum_source_mach = 0.5;
    assert!(matches!(
        evaluate_farassat_1a_reference(&[moving.clone()], mach_options),
        Err(FarassatFwhError::SourceMachLimit { .. })
    ));

    let near_sonic = MovingFwhElementHistory {
        samples: vec![
            sample(
                0.0,
                point(0.0, 0.0, 0.0),
                point(0.0, 0.0, 1.0),
                0.2,
                1.0,
                0.0,
            ),
            sample(
                1.0,
                point(0.0, 0.0, 300.0),
                point(0.0, 0.0, 1.0),
                0.2,
                1.0,
                0.0,
            ),
        ],
    };
    let mut doppler_options = options(0.5 + 250.0 / 343.0, point(0.0, 0.0, 400.0));
    doppler_options.maximum_source_mach = 0.99;
    doppler_options.minimum_doppler_factor = 0.99;
    assert!(matches!(
        evaluate_farassat_1a_reference(&[near_sonic], doppler_options),
        Err(FarassatFwhError::DopplerLimit { .. })
    ));
}

#[test]
fn rotating_panel_complex_bpf_converges_against_formulation_one() {
    use num_complex::Complex64;

    let area = 0.003;
    let density = 1.2;
    let sound_speed = 343.0;
    let radius = 0.11;
    let period = 0.012;
    let angular_speed = 2.0 * PI / period;
    let panel = |tau: f64, azimuth: f64| {
        let (sin, cos) = (angular_speed * tau + azimuth).sin_cos();
        sample(
            tau,
            point(radius * cos, radius * sin, 0.0),
            point(-0.3 * sin, 0.3 * cos, 0.91_f64.sqrt()),
            area,
            30.0 + 8.0 * (cos * cos - sin * sin),
            0.3 * radius * angular_speed,
        )
    };

    // Formulation 1 takes an observer-time derivative of retarded
    // potentials. Apply that derivative numerically to the analytic
    // panel trajectory independently of the cubic history and 1A terms.
    let reference = |observer: Point3, time: f64, azimuth: f64| {
        let potential = |obs_time: f64| {
            let geometry = |tau| {
                let source = panel(tau, azimuth);
                let path = point(
                    observer.x - source.position.x,
                    observer.y - source.position.y,
                    observer.z,
                );
                let distance = path.x.hypot(path.y).hypot(path.z);
                (source, path, distance)
            };
            let mut low = obs_time - period * 2.0;
            let mut high = obs_time;
            for _ in 0..48 {
                let midpoint = low.midpoint(high);
                if midpoint + geometry(midpoint).2 / sound_speed > obs_time {
                    high = midpoint;
                } else {
                    low = midpoint;
                }
            }
            let (source, path, distance) = geometry(low.midpoint(high));
            let vx = -angular_speed * source.position.y;
            let vy = angular_speed * source.position.x;
            let doppler = 1.0 - (vx * path.x + vy * path.y) / (distance * sound_speed);
            let projected_load = source.pressure_pa
                * area
                * (source.normal.x * path.x + source.normal.y * path.y + source.normal.z * path.z)
                / distance;
            (
                density * area * source.normal_velocity_m_s / (distance * doppler)
                    + projected_load / (sound_speed * distance * doppler),
                projected_load / (distance.powi(2) * doppler),
            )
        };
        let h = period * 1e-5;
        let derivative = (potential(time + h).0 - potential(time - h).0) / (2.0 * h);
        (derivative + potential(time).1) / (4.0 * PI)
    };
    let blades = [0.0, PI];
    let receivers = [point(1.8, 0.0, 1.0), point(1.15, 1.35, 1.0)];
    let receiver_samples = 1024;
    for observer in receivers {
        let bpf = |pressure: &dyn Fn(f64) -> f64| {
            (0..receiver_samples)
                .map(|index| {
                    let time = period * index as f64 / receiver_samples as f64;
                    Complex64::from_polar(1.0, -2.0 * angular_speed * time) * pressure(time)
                })
                .sum::<Complex64>()
                * (2.0 / receiver_samples as f64)
        };
        let target = bpf(&|time| {
            blades
                .iter()
                .map(|&azimuth| reference(observer, time, azimuth))
                .sum()
        });
        assert!(
            target.norm() > 1e-4,
            "phase comparison needs a resolved tone"
        );
        let mut coarse_error = None;
        for samples_per_revolution in [20, 40, 80, 160] {
            let dt = period / samples_per_revolution as f64;
            let histories: Vec<_> = blades
                .iter()
                .map(|&azimuth| MovingFwhElementHistory {
                    samples: (0..=(3 * samples_per_revolution))
                        .map(|index| panel(index as f64 * dt - period, azimuth))
                        .collect(),
                })
                .collect();
            let actual = bpf(&|time| {
                evaluate_farassat_1a_reference(&histories, options(time, observer))
                    .unwrap()
                    .total_pressure_pa
            });
            let relative_error = (actual - target).norm() / target.norm();
            let phase_error = (actual / target).arg().abs();
            eprintln!(
                "observer=({:.2},{:.2}) frames={samples_per_revolution} bpf_pa={actual:e} relative_error={relative_error:.5} phase_error_rad={phase_error:.5}",
                observer.x, observer.y,
            );
            if samples_per_revolution == 20 {
                coarse_error = Some(relative_error);
            }
            if samples_per_revolution == 160 {
                assert!(relative_error < coarse_error.unwrap());
                assert!(relative_error < 0.01 && phase_error < 0.01);
            }
        }
    }
}

#[test]
fn induced_blade_loads_converge_at_fixed_receiver_quadrature() {
    use num_complex::Complex64;
    use sonium_fem::physics::acoustics::aeroacoustics::PropellerSource;
    use sonium_sim_propellers::{
        AirfoilPolar, AirfoilPolarPoint, BladeElementBemOptions, BladeElementModel,
        BladeElementOperatingPoint, BladeElementStation,
    };

    // Same blade count, tip radius, and period as the prescribed moving-panel
    // experiment. This ladder adds one fixed spanwise geometry and airfoil polar.
    const PERIOD: f64 = 0.012;
    const TIP: f64 = 0.11;
    const HUB: f64 = 0.022;
    const BLADES: usize = 2;
    const SOURCE_STEPS: usize = 160;
    const RECEIVER_STEPS: usize = 512;
    let rpm = 60.0 / PERIOD;
    let mut rotor = PropellerSource::drone_5inch(rpm);
    rotor.n_blades = BLADES;
    rotor.hub_radius = HUB;
    rotor.tip_radius = TIP;
    let operating_point = BladeElementOperatingPoint {
        rpm,
        freestream_m_s: 12.0,
        density_kg_m3: 1.2,
    };
    let polar = AirfoilPolar::try_new(
        [
            (-24.0, -0.96, 0.09),
            (0.0, 0.0, 0.02),
            (24.0, 0.96, 0.09),
            (40.0, 0.9, 0.16),
        ]
        .into_iter()
        .map(
            |(angle_of_attack_deg, lift_coefficient, drag_coefficient)| AirfoilPolarPoint {
                angle_of_attack_deg,
                lift_coefficient,
                drag_coefficient,
            },
        )
        .collect(),
    )
    .unwrap();
    let azimuth: f64 = 0.7;
    let receivers = [
        point(1.8, 0.0, 1.0),
        point(1.8 * azimuth.cos(), 1.8 * azimuth.sin(), 1.0),
    ];
    struct Level {
        thrust_n: f64,
        shaft_power_w: f64,
        tones: [Complex64; 2],
    }
    let mut levels = Vec::new();
    for stations in [6, 12, 24, 48] {
        let geometry = (0..stations)
            .map(|index| {
                let fraction = (index as f64 + 0.5) / stations as f64;
                let radius_m = HUB + fraction * (TIP - HUB);
                let uninduced_angle = (operating_point.freestream_m_s * PERIOD
                    / (2.0 * PI * radius_m))
                    .atan()
                    .to_degrees();
                BladeElementStation {
                    radius_m,
                    chord_m: 0.023 - 0.012 * fraction,
                    pitch_deg: uninduced_angle + 2.0 + 5.0 * (PI * fraction).sin(),
                }
            })
            .collect();
        let model = BladeElementModel::try_from_source(&rotor, geometry, polar.clone()).unwrap();
        let result = model
            .evaluate_bem(operating_point, BladeElementBemOptions::default())
            .unwrap();
        assert!(result.converged);
        assert!(
            result
                .strips
                .iter()
                .any(|strip| strip.axial_induction.abs() > 0.01)
        );
        let loads = result.loads;
        assert!(loads.thrust_n > 0.0 && loads.shaft_power_w > 0.0);

        let mut histories = Vec::with_capacity(stations * BLADES);
        let mut axial_force = 0.0;
        let mut shaft_torque = 0.0;
        for strip in &loads.strips {
            // These equivalent moving dipoles preserve the integrated force on
            // the fluid. They do not represent boundary pressure or thickness.
            let area = strip.chord_m * strip.width_m;
            let axial = -strip.axial_force_per_m_n * strip.width_m;
            let tangential = strip.tangential_force_per_m_n * strip.width_m;
            let load = axial.hypot(tangential);
            for blade in 0..BLADES {
                let samples = (0..=3 * SOURCE_STEPS)
                    .map(|index| {
                        let time = PERIOD * (index as f64 / SOURCE_STEPS as f64 - 1.0);
                        let phase =
                            loads.omega_rad_s * time + 2.0 * PI * blade as f64 / BLADES as f64;
                        let (sin, cos) = phase.sin_cos();
                        sample(
                            time,
                            point(strip.radius_m * cos, strip.radius_m * sin, 0.0),
                            point(
                                -sin * tangential / load,
                                cos * tangential / load,
                                axial / load,
                            ),
                            area,
                            load / area,
                            0.0,
                        )
                    })
                    .collect();
                histories.push(MovingFwhElementHistory { samples });
                axial_force += axial;
                shaft_torque += strip.radius_m * tangential;
            }
        }
        assert!((axial_force + loads.thrust_n).abs() < 1e-12);
        assert!((shaft_torque * loads.omega_rad_s - loads.shaft_power_w).abs() < 1e-11);

        let tones = receivers.map(|observer| {
            let tone = (0..RECEIVER_STEPS)
                .map(|index| {
                    let time = PERIOD * index as f64 / RECEIVER_STEPS as f64;
                    let pressure =
                        evaluate_farassat_1a_reference(&histories, options(time, observer))
                            .unwrap();
                    assert_eq!(pressure.thickness_pressure_pa, 0.0);
                    Complex64::from_polar(1.0, -(BLADES as f64) * loads.omega_rad_s * time)
                        * pressure.loading_pressure_pa
                })
                .sum::<Complex64>()
                * (2.0 / RECEIVER_STEPS as f64);
            assert!(tone.norm() > 1e-5);
            tone
        });
        let phase_error = ((tones[1] / tones[0]).arg() + BLADES as f64 * azimuth).abs();
        assert!(phase_error < 0.01, "azimuthal phase error={phase_error:e}");
        eprintln!(
            "stations={stations} iterations={} thrust_n={:.9e} shaft_power_w={:.9e} bpf_pa={tones:?} phase_rad={:?} azimuth_phase_error_rad={phase_error:e}",
            result.max_iterations_used,
            loads.thrust_n,
            loads.shaft_power_w,
            tones.map(Complex64::arg),
        );
        levels.push(Level {
            thrust_n: loads.thrust_n,
            shaft_power_w: loads.shaft_power_w,
            tones,
        });
    }
    let relative_changes = |previous: &Level, current: &Level| {
        [
            (current.thrust_n - previous.thrust_n).abs() / current.thrust_n,
            (current.shaft_power_w - previous.shaft_power_w).abs() / current.shaft_power_w,
            (current.tones[0] - previous.tones[0]).norm() / current.tones[0].norm(),
            (current.tones[1] - previous.tones[1]).norm() / current.tones[1].norm(),
        ]
    };
    let coarse = relative_changes(&levels[0], &levels[1]);
    let fine = relative_changes(&levels[2], &levels[3]);
    eprintln!("coarse_changes={coarse:?} fine_changes={fine:?}");
    for (coarse, fine) in coarse.into_iter().zip(fine) {
        assert!(fine < coarse && fine < 0.02);
    }
}
