//! Conservation and sensor evidence for one-way lattice refinement.

// Rust guideline compliant 2026-10-09

use std::time::Instant;

use sonium_sim_jlr::{
    lbm::{Cell, Lattice, LatticeConfig, tau_for_viscosity},
    refinement::RefinedSolver,
};

const ORIGIN: [usize; 3] = [3, 0, 0];
const EXTENT: [usize; 3] = [8, 8, 8];
const COARSE: [usize; 3] = [18, 8, 8];

fn lattice(size: [usize; 3], spacing: f64, periodic_x: bool) -> Lattice {
    let [nx, ny, nz] = size;
    let mut config = LatticeConfig::new(nx, ny, nz, tau_for_viscosity(0.025 / spacing));
    config.periodic = [periodic_x, true, true];
    Lattice::new(config, vec![Cell::Fluid; nx * ny * nz])
}

fn fill(
    lattice: &mut Lattice,
    spacing: f64,
    origin_x: f64,
    field: impl Fn(f64, f64, f64) -> (f64, [f64; 3]),
) {
    let config = lattice.config();
    let (nx, ny, nz) = (config.nx, config.ny, config.nz);
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let (density, velocity) = field(
                    origin_x + (x as f64 + 0.5) * spacing,
                    (y as f64 + 0.5) * spacing,
                    (z as f64 + 0.5) * spacing,
                );
                lattice.set_equilibrium(lattice.index(x, y, z), density, velocity);
            }
        }
    }
}

/// Conservatively restrict a fine 2×2×2 block onto its coarse sensor cell.
fn restricted_sensor(fine: &Lattice, coordinate: [usize; 3]) -> (f64, [f64; 3]) {
    let [x, y, z] = coordinate.map(|index| 2 * index);
    let mut mass = 0.0;
    let mut momentum = [0.0; 3];
    for iz in z..z + 2 {
        for iy in y..y + 2 {
            for ix in x..x + 2 {
                let (density, velocity) = fine.macroscopic(fine.index(ix, iy, iz));
                mass += density;
                for (total, component) in momentum.iter_mut().zip(velocity) {
                    *total += density * component;
                }
            }
        }
    }
    (mass / 8.0, momentum.map(|component| component / mass))
}

#[test]
fn undisturbed_periodic_plane_transport_agrees_in_coarse_units() {
    let background = |_, _, _| (1.0, [0.04, 0.01, 0.0]);
    let mut coarse = lattice(COARSE, 1.0, true);
    let mut fine = lattice(EXTENT.map(|n| 2 * n), 0.5, false);
    fill(&mut coarse, 1.0, 0.0, background);
    fill(&mut fine, 0.5, ORIGIN[0] as f64, background);
    let mut solver = RefinedSolver::new(coarse, fine, ORIGIN, EXTENT);
    // Choose an interior plane beyond the wall-bounce stencil.
    let flux = solver.step_with_x_face_transport(1.0, 8);
    let area = (EXTENT[1] * EXTENT[2]) as f64;
    let expected = [
        area * 0.04,
        area * (1.0 / 3.0 + 0.04_f64.powi(2)),
        area * 0.04 * 0.01,
        0.0,
    ];
    for ((coarse, fine), expected) in flux.coarse.into_iter().zip(flux.fine).zip(expected) {
        assert!((coarse - expected).abs() < 1e-10);
        assert!((fine - expected).abs() < 1e-10);
    }
}

#[test]
fn pulse_and_oblique_vortex_show_the_one_way_sensor_error() {
    let background = [0.05, 0.035, 0.0];
    for (vortex, width) in [(false, 8), (true, 8), (false, 9), (true, 9)] {
        let extent = [width, EXTENT[1], EXTENT[2]];
        let face = ORIGIN[0] + width - 1;
        let mut coarse = lattice(COARSE, 1.0, true);
        let mut fine = lattice(extent.map(|n| 2 * n), 0.5, false);
        let mut uniform = lattice(COARSE.map(|n| 2 * n), 0.5, true);
        let init = |x: f64, y: f64, z: f64| {
            let dx = x - 8.5;
            let dy = y - 3.0;
            let dz = z - 4.0;
            let envelope = (-0.9 * (dx * dx + dy * dy + dz * dz)).exp();
            if vortex {
                (
                    1.0,
                    [
                        background[0] - 0.08 * dy * envelope,
                        background[1] + 0.08 * dx * envelope,
                        0.0,
                    ],
                )
            } else {
                (1.0 + 0.04 * envelope, background)
            }
        };
        fill(&mut coarse, 1.0, 0.0, |_, _, _| (1.0, background));
        fill(&mut fine, 0.5, ORIGIN[0] as f64, init);
        fill(&mut uniform, 0.5, 0.0, init);
        let baseline = |_, _, _| (1.0, background);
        let mut baseline_coarse = lattice(COARSE, 1.0, true);
        let mut baseline_fine = lattice(extent.map(|n| 2 * n), 0.5, false);
        fill(&mut baseline_coarse, 1.0, 0.0, baseline);
        fill(&mut baseline_fine, 0.5, ORIGIN[0] as f64, baseline);
        let mut control = RefinedSolver::new(baseline_coarse, baseline_fine, ORIGIN, extent);
        let mut solver = RefinedSolver::new(coarse, fine, ORIGIN, extent);
        let sensor = [12, 4, 4];
        assert!(sensor[0] >= ORIGIN[0] + width);
        let coarse_sensor = solver.coarse().index(sensor[0], sensor[1], sensor[2]);
        let mut uniform_signal = 0.0_f64;
        let mut discrepancy = [0.0_f64; 4];
        let steps = if vortex { 80 } else { 22 };
        let start = Instant::now();
        let mut fine_elapsed = std::time::Duration::ZERO;
        let mut uniform_elapsed = std::time::Duration::ZERO;
        for _ in 0..steps {
            let t = Instant::now();
            let transport = solver.step_with_x_face_transport(1.0, face);
            fine_elapsed += t.elapsed();
            let baseline_flux = control.step_with_x_face_transport(1.0, face);
            for (component, max) in discrepancy.iter_mut().enumerate() {
                let coarse = transport.coarse[component] - baseline_flux.coarse[component];
                let fine = transport.fine[component] - baseline_flux.fine[component];
                *max = max.max((fine - coarse).abs());
            }
            let t = Instant::now();
            uniform.step(1.0);
            uniform.step(1.0);
            uniform_elapsed += t.elapsed();
            let (coarse_rho, coarse_u) = solver.coarse().macroscopic(coarse_sensor);
            let (rho, u) = restricted_sensor(&uniform, sensor);
            assert!((coarse_rho - 1.0).abs() < 1e-12);
            assert!((coarse_u[1] - background[1]).abs() < 1e-12);
            let signal = if vortex {
                u[1] - background[1]
            } else {
                rho - 1.0
            };
            uniform_signal = uniform_signal.max(signal.abs());
        }
        assert!(
            uniform_signal > 1e-4,
            "uniform refinement must resolve the disturbance"
        );
        let flux_component = if vortex { 2 } else { 0 };
        assert!(discrepancy[flux_component] > 1e-3);
        eprintln!(
            "vortex={vortex} physical_time_coarse_units={steps} audited_face={face} patch_coarse_volume={} face_area={} max_flux_mismatch={discrepancy:?} uniform_peak_sensor_error={uniform_signal:e} nested_us={} uniform_us={} total_us={}",
            extent.iter().product::<usize>(),
            EXTENT[1] * EXTENT[2],
            fine_elapsed.as_micros(),
            uniform_elapsed.as_micros(),
            start.elapsed().as_micros(),
        );
    }
}
