//! Two-level static grid refinement with one-way macroscopic nesting.
//!
//! Contains the refinement driver used for the paper's level-II region
//! (Δx and Δt halved in the draft-tube inlet region). The fine lattice
//! performs two substeps per coarse step; coupling is one-way and
//! macroscopic: fine halo cells are reset each coarse step to the
//! equilibrium of the nearest coarse cell, and the coarse solution is
//! never overwritten by the patch (a two-way equilibrium overwrite acts
//! as a momentum plug across the patch, which a channel test showed
//! suppresses the through-flow). This is a documented deviation from
//! M-Star's undocumented interface rescaling.

// Rust guideline compliant 2026-02-21

use crate::lbm::{Cell, Lattice};

/// A coarse lattice with one embedded fine patch at half spacing.
#[derive(Debug)]
pub struct RefinedSolver {
    coarse: Lattice,
    fine: Lattice,
    /// Fine-patch origin in coarse-cell coordinates.
    origin: [usize; 3],
    /// Fine-patch extent in coarse cells.
    extent: [usize; 3],
}

/// Integrated signed transport over a coarse step and its fine substeps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XFaceTransport {
    /// Mass followed by the three momentum components for the coarse face.
    pub coarse: [f64; 4],
    /// Sum over the coincident fine face and both fine substeps.
    ///
    /// Converted to coarse units using the fine/coarse cell volume ratio.
    pub fine: [f64; 4],
}

impl RefinedSolver {
    /// Builds the coupled pair; fine dimensions must be twice `extent`.
    ///
    /// # Panics
    /// Panics if the fine grid does not match twice the patch extent or
    /// the patch leaves the coarse grid.
    pub fn new(coarse: Lattice, fine: Lattice, origin: [usize; 3], extent: [usize; 3]) -> Self {
        let fc = fine.config();
        assert_eq!(
            (fc.nx, fc.ny, fc.nz),
            (2 * extent[0], 2 * extent[1], 2 * extent[2]),
            "fine grid must be twice the patch extent"
        );
        let cc = coarse.config();
        assert!(
            origin[0] + extent[0] <= cc.nx
                && origin[1] + extent[1] <= cc.ny
                && origin[2] + extent[2] <= cc.nz,
            "fine patch leaves the coarse grid"
        );
        Self {
            coarse,
            fine,
            origin,
            extent,
        }
    }

    /// Returns the coarse lattice.
    #[must_use]
    pub fn coarse(&self) -> &Lattice {
        &self.coarse
    }

    /// Returns the fine lattice.
    #[must_use]
    pub fn fine(&self) -> &Lattice {
        &self.fine
    }

    /// Advances one coarse step (two fine substeps).
    pub fn step(&mut self, ramp: f64) {
        self.impose_fine_halo();
        self.fine.step(ramp);
        self.impose_fine_halo();
        self.fine.step(ramp);
        self.coarse.step(ramp);
    }

    /// Advances one coarse step and audits transport through a patch x-face.
    ///
    /// The face lies immediately before coarse cell `face_x` and must be
    /// inside the patch. At each level, the diagnostic counts a fluid streaming
    /// link when its source cell's y and z indices lie within that level's patch
    /// footprint. The whole link is assigned to that source, including diagonal
    /// links that leave the footprint transversely. A link starting outside
    /// the footprint contributes nothing, even if its destination lies inside.
    /// This is a population-link diagnostic of the one-way coupling. For
    /// partial transverse footprints, its totals can differ from flux through
    /// the geometric rectangle.
    ///
    /// # Panics
    ///
    /// Panics if the face is outside the interior of the patch.
    pub fn step_with_x_face_transport(&mut self, ramp: f64, face_x: usize) -> XFaceTransport {
        assert!(
            face_x > self.origin[0] && face_x < self.origin[0] + self.extent[0],
            "transport face must lie within the patch"
        );
        let fine_face = 2 * (face_x - self.origin[0]);
        let mut fine = [0.0; 4];
        for _ in 0..2 {
            self.impose_fine_halo();
            self.fine.step(ramp);
            let transport = self.fine.last_x_face_transport(
                fine_face,
                0..2 * self.extent[1],
                0..2 * self.extent[2],
            );
            for (total, sample) in fine.iter_mut().zip(transport) {
                *total += sample / 8.0;
            }
        }
        self.coarse.step(ramp);
        let coarse = self.coarse.last_x_face_transport(
            face_x,
            self.origin[1]..self.origin[1] + self.extent[1],
            self.origin[2]..self.origin[2] + self.extent[2],
        );
        XFaceTransport { coarse, fine }
    }

    /// Macroscopic state inside the patch, from the fine lattice.
    ///
    /// Maps a coarse-cell coordinate inside the patch to the average of
    /// its 2×2×2 fine block.
    ///
    /// # Panics
    /// Panics if the coordinate lies outside the patch.
    #[must_use]
    pub fn patch_macroscopic(&self, cx: usize, cy: usize, cz: usize) -> (f64, [f64; 3]) {
        assert!(
            cx >= self.origin[0]
                && cx < self.origin[0] + self.extent[0]
                && cy >= self.origin[1]
                && cy < self.origin[1] + self.extent[1]
                && cz >= self.origin[2]
                && cz < self.origin[2] + self.extent[2],
            "coordinate outside the fine patch"
        );
        let (lx, ly, lz) = (
            cx - self.origin[0],
            cy - self.origin[1],
            cz - self.origin[2],
        );
        let mut rho = 0.0;
        let mut mom = [0.0; 3];
        for dz in 0..2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    let (r, u) = self.fine.macroscopic(self.fine.index(
                        2 * lx + dx,
                        2 * ly + dy,
                        2 * lz + dz,
                    ));
                    rho += r;
                    for a in 0..3 {
                        mom[a] += r * u[a];
                    }
                }
            }
        }
        rho /= 8.0;
        (
            rho,
            [
                mom[0] / (8.0 * rho),
                mom[1] / (8.0 * rho),
                mom[2] / (8.0 * rho),
            ],
        )
    }

    fn impose_fine_halo(&mut self) {
        let (fx, fy, fz) = {
            let c = self.fine.config();
            (c.nx, c.ny, c.nz)
        };
        let periodic = self.fine.config().periodic;
        for z in 0..fz {
            for y in 0..fy {
                for x in 0..fx {
                    let on_halo = (!periodic[0] && (x == 0 || x == fx - 1))
                        || (!periodic[1] && (y == 0 || y == fy - 1))
                        || (!periodic[2] && (z == 0 || z == fz - 1));
                    if !on_halo {
                        continue;
                    }
                    let cx = self.origin[0] + x / 2;
                    let cy = self.origin[1] + y / 2;
                    let cz = self.origin[2] + z / 2;
                    let cidx = self.coarse.index(cx, cy, cz);
                    let (rho, u) = self.coarse.macroscopic(cidx);
                    let fidx = self.fine.index(x, y, z);
                    self.fine.set_equilibrium(fidx, rho, u);
                }
            }
        }
    }
}

/// Builds a wall-bounded channel cell mask for refinement tests.
///
/// Fluid everywhere except the two z boundary layers, which are solid.
#[must_use]
pub fn channel_cells(nx: usize, ny: usize, nz: usize) -> Vec<Cell> {
    let mut cells = vec![Cell::Fluid; nx * ny * nz];
    for z in 0..nz {
        if z == 0 || z == nz - 1 {
            for y in 0..ny {
                for x in 0..nx {
                    cells[x + nx * (y + ny * z)] = Cell::Solid;
                }
            }
        }
    }
    cells
}

#[cfg(test)]
mod conservative_planar_experiment {
    use super::{Cell, Lattice, RefinedSolver};
    use crate::lbm::{LatticeConfig, tau_for_viscosity};

    const COARSE: [usize; 3] = [18, 8, 8];
    const ORIGIN: [usize; 3] = [3, 0, 0];
    const PATCH: [usize; 3] = [8, 8, 8];
    // The patch spans both periodic transverse dimensions. Registers cover
    // every planar crossing link and assign it by the exterior cell endpoint.
    // Partial transverse footprints would also require side-face accounting.
    // Keep the fine cells next to the imposed equilibrium halo outside the
    // composite volume. The two interior cuts delimit the fine inventory.
    const FACES: [usize; 2] = [ORIGIN[0] + 1, ORIGIN[0] + PATCH[0] - 1];
    const BACKGROUND: [f64; 3] = [0.05, 0.035, 0.0];

    fn lattice(size: [usize; 3], spacing: f64, periodic_x: bool) -> Lattice {
        let [nx, ny, nz] = size;
        let mut config = LatticeConfig::new(nx, ny, nz, tau_for_viscosity(0.025 / spacing));
        config.periodic = [periodic_x, true, true];
        config.central_moment = true;
        Lattice::new(config, vec![Cell::Fluid; nx * ny * nz])
    }

    fn fill(lattice: &mut Lattice, spacing: f64, origin: f64, vortex: bool) {
        let (nx, ny, nz) = (
            lattice.config().nx,
            lattice.config().ny,
            lattice.config().nz,
        );
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let x_m = origin + (x as f64 + 0.5) * spacing;
                    let mut density = 1.0;
                    let mut velocity = BACKGROUND;
                    if x_m >= FACES[0] as f64 && x_m < FACES[1] as f64 {
                        let dx = x_m - 8.5;
                        let dy = (y as f64 + 0.5) * spacing - 3.0;
                        let dz = (z as f64 + 0.5) * spacing - 4.0;
                        let envelope = (-0.9 * (dx * dx + dy * dy + dz * dz)).exp();
                        if vortex {
                            velocity[0] -= 0.08 * dy * envelope;
                            velocity[1] += 0.08 * dx * envelope;
                        } else {
                            density += 0.04 * envelope;
                        }
                    }
                    lattice.set_equilibrium(lattice.index(x, y, z), density, velocity);
                }
            }
        }
    }

    fn composite_inventory(solver: &RefinedSolver) -> [f64; 4] {
        let mut total = [0.0; 4];
        for (lattice, origin, ratio) in [(&solver.coarse, 0, 1), (&solver.fine, ORIGIN[0], 2)] {
            let config = lattice.config();
            let measure = if ratio == 2 { 0.125 } else { 1.0 };
            for z in 0..config.nz {
                for y in 0..config.ny {
                    for x in 0..config.nx {
                        let inside = (FACES[0]..FACES[1]).contains(&(origin + x / ratio));
                        if inside != (ratio == 2) {
                            continue;
                        }
                        let (rho, velocity) = lattice.macroscopic(lattice.index(x, y, z));
                        total[0] += rho * measure;
                        for (sum, speed) in total[1..].iter_mut().zip(velocity) {
                            *sum += rho * speed * measure;
                        }
                    }
                }
            }
        }
        total
    }

    fn step_with_local_reflux(solver: &mut RefinedSolver) {
        let mut registers = FACES.map(|_| vec![[0.0; 4]; COARSE[1] * COARSE[2]]);
        for _ in 0..2 {
            solver.impose_fine_halo();
            solver.fine.step(1.0);
            for (side, (&face, register)) in FACES.iter().zip(&mut registers).enumerate() {
                let fine_face = 2 * (face - ORIGIN[0]);
                let outer = if side == 0 { fine_face - 1 } else { fine_face };
                let flux = solver
                    .fine
                    .face_transport_by_outer_cell(fine_face, outer, 2);
                for (accumulated, sample) in register.iter_mut().zip(flux) {
                    for (value, increment) in accumulated.iter_mut().zip(sample) {
                        *value += increment / 8.0;
                    }
                }
            }
        }
        solver.coarse.step(1.0);
        for (side, (&face, register)) in FACES.iter().zip(registers).enumerate() {
            let (outer, outward_from_fine) = if side == 0 {
                (face - 1, -1.0)
            } else {
                (face, 1.0)
            };
            let coarse = solver.coarse.face_transport_by_outer_cell(face, outer, 1);
            for (cell, (fine, coarse)) in register.into_iter().zip(coarse).enumerate() {
                let y = cell % COARSE[1];
                let z = cell / COARSE[1];
                let index = solver.coarse.index(outer, y, z);
                let correction = std::array::from_fn(|channel| {
                    outward_from_fine * (fine[channel] - coarse[channel])
                });
                solver.coarse.apply_moment_correction(index, correction);
            }
        }
    }

    fn sensor(lattice: &Lattice, ratio: usize, vortex: bool) -> f64 {
        let [x, y, z] = [11, 4, 4].map(|index| index * ratio);
        let mut mass = 0.0;
        let mut transverse = 0.0;
        for ix in x..x + ratio {
            for iy in y..y + ratio {
                for iz in z..z + ratio {
                    let (rho, velocity) = lattice.macroscopic(lattice.index(ix, iy, iz));
                    mass += rho;
                    transverse += rho * velocity[1];
                }
            }
        }
        if vortex {
            transverse / mass
        } else {
            mass / (ratio * ratio * ratio) as f64
        }
    }

    #[test]
    fn local_planar_reflux_closes_composite_inventory_and_quantifies_sensor_error() {
        for vortex in [false, true] {
            let pair = || {
                let mut coarse = lattice(COARSE, 1.0, true);
                for index in 0..COARSE.iter().product() {
                    coarse.set_equilibrium(index, 1.0, BACKGROUND);
                }
                let mut fine = lattice(PATCH.map(|cells| cells * 2), 0.5, false);
                fill(&mut fine, 0.5, ORIGIN[0] as f64, vortex);
                RefinedSolver::new(coarse, fine, ORIGIN, PATCH)
            };
            let mut one_way = pair();
            let mut reflux = pair();
            let mut reference = lattice(COARSE.map(|cells| cells * 2), 0.5, true);
            fill(&mut reference, 0.5, 0.0, vortex);
            let initial = composite_inventory(&reflux);
            let mut reflux_drift = [0.0_f64; 4];
            let mut one_way_drift = [0.0_f64; 4];
            let mut reflux_error = 0.0;
            let mut one_way_error = 0.0;
            let steps = if vortex { 80 } else { 24 };
            let mut reflux_duration = std::time::Duration::ZERO;
            let mut one_way_duration = std::time::Duration::ZERO;
            let mut uniform_duration = std::time::Duration::ZERO;
            for _ in 0..steps {
                let start = std::time::Instant::now();
                step_with_local_reflux(&mut reflux);
                reflux_duration += start.elapsed();
                let start = std::time::Instant::now();
                one_way.step(1.0);
                one_way_duration += start.elapsed();
                let start = std::time::Instant::now();
                reference.step(1.0);
                reference.step(1.0);
                uniform_duration += start.elapsed();
                let actual = composite_inventory(&reflux);
                let no_feedback = composite_inventory(&one_way);
                for channel in 0..4 {
                    reflux_drift[channel] =
                        reflux_drift[channel].max((actual[channel] - initial[channel]).abs());
                    one_way_drift[channel] =
                        one_way_drift[channel].max((no_feedback[channel] - initial[channel]).abs());
                }
                let reference = sensor(&reference, 2, vortex);
                reflux_error += (sensor(reflux.coarse(), 1, vortex) - reference).powi(2);
                one_way_error += (sensor(one_way.coarse(), 1, vortex) - reference).powi(2);
            }
            let reflux_rmse = (reflux_error / f64::from(steps)).sqrt();
            let one_way_rmse = (one_way_error / f64::from(steps)).sqrt();
            eprintln!(
                "vortex={vortex} physical_time_coarse_units={steps} fine_volume={} face_area={} one_way_drift={one_way_drift:?} reflux_drift={reflux_drift:?} one_way_sensor_rmse={one_way_rmse:e} reflux_sensor_rmse={reflux_rmse:e} one_way_ms={:.3} reflux_ms={:.3} uniform_ms={:.3}",
                (FACES[1] - FACES[0]) * COARSE[1] * COARSE[2],
                COARSE[1] * COARSE[2],
                one_way_duration.as_secs_f64() * 1e3,
                reflux_duration.as_secs_f64() * 1e3,
                uniform_duration.as_secs_f64() * 1e3,
            );
            assert!(reflux_drift.iter().all(|drift| *drift < 1e-9));
            assert!(one_way_drift[if vortex { 2 } else { 0 }] > 1e-4);
            assert!(one_way_rmse > 1e-5 && reflux_rmse < 0.5 * one_way_rmse);
        }
    }
}
