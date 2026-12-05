//! Manufactured work on a moving, nonmatching fluid–solid interface.

use std::f64::consts::TAU;

use num_complex::Complex64;
use sonium_fem::mesh::boundary_mesh::create_boundary_submesh;
use sonium_fem::mesh::unit_cube_tetrahedra;
use sonium_fem::physics::coupled::fsi::{
    FsiError, FsiMortarConfig, FsiMortarOperators, FsiMortarSide, FsiMortarSideSelection,
    FsiMortarSurface,
};

const STRETCH: f64 = 0.18;
const LIFT: f64 = 0.12;
const PRESSURE_MEAN: f64 = 1.7;
const PRESSURE_AMPLITUDE: f64 = 0.6;

fn trace(cells: usize) -> FsiMortarSurface {
    let mut mesh = unit_cube_tetrahedra(cells);
    for face in &mut mesh.boundaries {
        face.marker = i32::from(face.nodes.iter().all(|&node| mesh.nodes[node].z == 0.0));
    }
    FsiMortarSurface::from_boundary_submesh(&create_boundary_submesh(&mesh, 1)).unwrap()
}

fn max_abs(values: &[f64]) -> f64 {
    values.iter().map(|value| value.abs()).fold(0.0, f64::max)
}

#[test]
fn rebuild_detects_motion_of_the_master_and_validates_both_traces() {
    let fluid = trace(1);
    let mut solid = trace(2);
    let operators = FsiMortarOperators::build(&fluid, &solid, FsiMortarConfig::default()).unwrap();
    assert_eq!(operators.slave_side, FsiMortarSide::Fluid);
    assert!(
        !operators
            .needs_rebuild(&fluid.coordinates, &solid.coordinates)
            .unwrap()
    );

    let center = solid
        .coordinates
        .iter_mut()
        .find(|point| point[0] == 0.5 && point[1] == 0.5)
        .unwrap();
    center[0] += 0.12;
    assert!(
        operators
            .needs_rebuild(&fluid.coordinates, &solid.coordinates)
            .unwrap()
    );

    let velocity = |surface: &FsiMortarSurface| {
        surface
            .coordinates
            .iter()
            .flat_map(|[x, y, _]| [*x, *y, 0.2])
            .collect::<Vec<_>>()
    };
    let fluid_velocity = velocity(&fluid);
    let solid_velocity = velocity(&solid);
    assert!(max_abs(&operators.constraint_residual(&fluid_velocity, &solid_velocity)) > 1e-3);
    let rebuilt = FsiMortarOperators::build(&fluid, &solid, FsiMortarConfig::default()).unwrap();
    assert!(max_abs(&rebuilt.constraint_residual(&fluid_velocity, &solid_velocity)) < 1e-12);
    assert!(
        !rebuilt
            .needs_rebuild(&fluid.coordinates, &solid.coordinates)
            .unwrap()
    );

    assert!(matches!(
        operators.needs_rebuild(&fluid.coordinates, &solid.coordinates[1..]),
        Err(FsiError::InvalidMortarSurface)
    ));
    let mut moving_fluid = fluid.coordinates.clone();
    moving_fluid[0][2] += 0.2;
    solid.coordinates[0][0] = f64::NAN;
    assert!(matches!(
        operators.needs_rebuild(&moving_fluid, &solid.coordinates),
        Err(FsiError::InvalidMortarSurface)
    ));
}

fn nodal_areas(reference: &FsiMortarSurface) -> Vec<f64> {
    let mut areas = vec![0.0; reference.coordinates.len()];
    for &triangle in &reference.triangles {
        let [[ax, ay, _], [bx, by, _], [cx, cy, _]] = triangle.map(|i| reference.coordinates[i]);
        let area = ((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)).abs() / 2.0;
        for i in triangle {
            areas[i] += area / 3.0;
        }
    }
    areas
}

fn exact_signed_work(angle: f64) -> f64 {
    let (sin, cos) = angle.sin_cos();
    // Integrate the pressure times the swept volume rate over the reference square.
    LIFT * (PRESSURE_MEAN * (1.5 * sin + 0.5 * STRETCH * sin * sin)
        + PRESSURE_AMPLITUDE
            * (1.5 * (angle / 2.0 + (2.0 * angle).sin() / 4.0)
                + STRETCH * (1.0 - cos.powi(3)) / 3.0))
}

fn move_trace(surface: &mut FsiMortarSurface, original: &FsiMortarSurface, sin: f64) {
    for (point, &[x, y, _]) in surface.coordinates.iter_mut().zip(&original.coordinates) {
        *point = [(1.0 + STRETCH * sin) * x, y, LIFT * sin * (1.0 + x)];
    }
}

fn trace_velocity(original: &FsiMortarSurface, cos: f64) -> Vec<f64> {
    original
        .coordinates
        .iter()
        .flat_map(|[x, _, _]| [TAU * STRETCH * cos * x, 0.0, TAU * LIFT * cos * (1.0 + x)])
        .collect()
}

fn power(force: &[f64], velocity: &[f64]) -> f64 {
    force
        .iter()
        .zip(velocity)
        .map(|(force, velocity)| force * velocity)
        .sum()
}

fn cycle_work_error(cells: [usize; 2], steps: usize, slave: FsiMortarSide) -> f64 {
    let reference = cells.map(trace);
    let nodal_areas = reference.each_ref().map(nodal_areas);
    let mut surfaces = reference.clone();
    let config = FsiMortarConfig {
        slave: FsiMortarSideSelection::Explicit(slave),
        ..FsiMortarConfig::default()
    };
    let mut work = [0.0; 2];
    let mut previous = [0.0; 2];
    let mut max_work_error: f64 = 0.0;
    let mut power_harmonics = [Complex64::ZERO; 2];
    let mut reference_harmonic = Complex64::ZERO;

    for step in 0..=steps {
        let angle = TAU * step as f64 / steps as f64;
        let (sin, cos) = angle.sin_cos();
        let stretch = 1.0 + STRETCH * sin;
        let lift = LIFT * sin;
        let pressure = PRESSURE_MEAN + PRESSURE_AMPLITUDE * cos;
        // The cross product of the mapped tangents gives the oriented area vector.
        let scaled_traction = [-pressure * lift, 0.0, pressure * stretch];
        let traction_scale = stretch.hypot(lift);
        for (surface, original) in surfaces.iter_mut().zip(&reference) {
            move_trace(surface, original, sin);
        }
        let velocities = reference
            .each_ref()
            .map(|surface| trace_velocity(surface, cos));
        let operators = FsiMortarOperators::build(&surfaces[0], &surfaces[1], config).unwrap();
        let multipliers = (0..operators.multiplier_dofs)
            .map(|index| scaled_traction[index % 3] / traction_scale)
            .collect::<Vec<_>>();
        let forces = operators.multiplier_forces(&multipliers);
        assert!(max_abs(&operators.constraint_residual(&velocities[0], &velocities[1])) < 1e-12);
        assert!(forces.virtual_work(&velocities[0], &velocities[1]).abs() < 1e-12);

        let exact_power = pressure * LIFT * TAU * cos * (1.5 + STRETCH * sin);
        let phase = Complex64::new(cos, -sin);
        if step != 0 {
            reference_harmonic += exact_power * phase;
        }
        for (side, force) in [forces.fluid_forces, forces.solid_forces]
            .iter()
            .enumerate()
        {
            let sign = if side == 0 { 1.0 } else { -1.0 };
            for (actual, &area) in force.chunks_exact(3).zip(&nodal_areas[side]) {
                for (&component, exact) in actual.iter().zip(scaled_traction) {
                    assert!((component - sign * area * exact).abs() < 1e-12);
                }
            }
            let power = power(force, &velocities[side]);
            assert!((power - sign * exact_power).abs() < 1e-12);
            if step != 0 {
                work[side] += (previous[side] + power) / (2 * steps) as f64;
                power_harmonics[side] += sign * power * phase;
            }
            previous[side] = power;
            max_work_error =
                max_work_error.max((work[side] - sign * exact_signed_work(angle)).abs());
        }
    }

    let exact_work = exact_signed_work(TAU);
    assert!(exact_work > 0.25);
    assert!((work[0] - exact_work).abs() < 1e-12);
    assert!((work[1] + exact_work).abs() < 1e-12);
    for harmonic in power_harmonics {
        assert!((harmonic / reference_harmonic).arg().abs() < 1e-12);
    }
    max_work_error
}

#[test]
fn curved_pressure_profile_converges_on_deforming_nonmatching_traces() {
    let (sin, cos) = (TAU / 9.0).sin_cos();
    let stretch = 1.0 + STRETCH * sin;
    let tilt = LIFT * sin;
    let normal_length = stretch.hypot(tilt);
    let normal = [-tilt / normal_length, 0.0, stretch / normal_length];
    // Integral of (1 + x²) times (1 + x + STRETCH*sin) over the reference square.
    let exact_power = TAU * LIFT * cos * (25.0 / 12.0 + 4.0 / 3.0 * STRETCH * sin);

    for (index, side) in [FsiMortarSide::Fluid, FsiMortarSide::Solid]
        .into_iter()
        .enumerate()
    {
        let [coarse, medium, fine] = [1, 2, 4].map(|refinement| {
            let reference = [trace(2 * refinement), trace(3 * refinement)];
            let mut surfaces = reference.clone();
            for (surface, original) in surfaces.iter_mut().zip(&reference) {
                move_trace(surface, original, sin);
            }
            let operators = FsiMortarOperators::build(
                &surfaces[0],
                &surfaces[1],
                FsiMortarConfig {
                    slave: FsiMortarSideSelection::Explicit(side),
                    ..FsiMortarConfig::default()
                },
            )
            .unwrap();
            let multipliers: Vec<_> = reference[index]
                .coordinates
                .iter()
                .flat_map(|[x, _, _]| normal.map(|component| component * (1.0 + x * x)))
                .collect();
            let velocity = reference
                .each_ref()
                .map(|surface| trace_velocity(surface, cos));
            let forces = operators.multiplier_forces(&multipliers);
            let fluid_power = power(&forces.fluid_forces, &velocity[0]);
            let solid_power = power(&forces.solid_forces, &velocity[1]);
            assert!((fluid_power + solid_power).abs() < 1e-12);
            (fluid_power - exact_power).abs()
        });
        assert!(coarse / medium > 3.9 && medium / fine > 3.9);
        println!("{side:?}: spatial power errors {coarse:.4e}, {medium:.4e}, {fine:.4e} W");
    }
}

#[test]
fn deforming_nonmatching_interface_conserves_work_and_converges_in_time() {
    for slave in [FsiMortarSide::Fluid, FsiMortarSide::Solid] {
        let [coarse, medium, fine] =
            [16, 32, 64].map(|steps| cycle_work_error([2, 3], steps, slave));
        let refined = cycle_work_error([4, 7], 64, slave);
        assert!(coarse / medium > 3.8 && medium / fine > 3.8);
        assert!((refined - fine).abs() < 1e-12);
        println!("{slave:?}: peak integrated-work errors {coarse:.4e}, {medium:.4e}, {fine:.4e} J");
    }
}
