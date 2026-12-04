//! Original TYPE22 fluid, structural, and visualization topology.
//!
//! Model admission is not a native transient parity result.

// Rust guideline compliant 2026-02-21
use sha2::{Digest, Sha256};
use sonium_fem::physics::solid::nonlinear_solid::HexExplicitGeom;
use std::collections::BTreeMap;

const ROOT: &str = "INTERF/INT_22/1D_U-SURF_9ELEMS_LAW6_Linear_EOS_EULER_0.FVM";
pub const STARTER: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_22/1D_U-SURF_9ELEMS_LAW6_Linear_EOS_EULER_0.FVM/original_starter.rad"
);
pub const ENGINE: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_22/1D_U-SURF_9ELEMS_LAW6_Linear_EOS_EULER_0.FVM/original_engine.rad"
);
pub const MATERIALS: &str = include_str!(
    "../../../../../sonium-reference/crates/sonium-qa/goldens/miniqa-refined/INTERF/INT_22/1D_U-SURF_9ELEMS_LAW6_Linear_EOS_EULER_0.FVM/materials.inc"
);

#[derive(Debug, serde::Serialize)]
pub struct Cell {
    pub id: usize,
    pub part: usize,
    pub nodes: [usize; 8],
    pub volume: f64,
}

/// One three-dimensional fluid region inside an original Eulerian brick.
#[derive(Debug, serde::Serialize)]
pub struct CutCell {
    pub parent: usize,
    pub region: usize,
    pub vertices: [[f64; 3]; 8],
    pub volume: f64,
    /// Outward face area vectors in -X,+X,-Y,+Y,-Z,+Z order.
    pub area_vectors: [[f64; 3]; 6],
}

#[derive(Debug, serde::Serialize)]
pub struct Model {
    pub case: &'static str,
    pub nodes: BTreeMap<usize, [f64; 3]>,
    pub cells: Vec<Cell>,
    pub shells: BTreeMap<usize, [usize; 4]>,
    pub void_triangles: BTreeMap<usize, [usize; 3]>,
    pub fixed_translation: BTreeMap<usize, [bool; 3]>,
    pub rigid_main: usize,
    pub rigid_secondary: Vec<usize>,
    pub rigid_added_mass: f64,
    pub rigid_fixed_rotation: [bool; 3],
    pub shell_density: f64,
    pub shell_thickness: f64,
    pub shell_mass: f64,
    pub fluid_density: f64,
    pub initial_energy_density: f64,
    pub eos_coefficients: [f64; 6],
    pub minimum_pressure: f64,
    pub bulk_viscosity: [f64; 2],
    pub imposed_displacement: Vec<[f64; 2]>,
    pub interface_bricks: Vec<usize>,
    pub interface_surface_part: usize,
    pub end: f64,
    /// Every card remains available, including unused material definitions and output requests.
    pub cards: BTreeMap<String, Vec<String>>,
}

fn numbers<T: std::str::FromStr>(row: &str) -> Result<Vec<T>, String> {
    row.split_whitespace()
        .map(|s| s.parse().map_err(|_| format!("invalid original field {s}")))
        .collect()
}

fn cards(source: &str) -> Result<BTreeMap<String, Vec<String>>, String> {
    let mut result = BTreeMap::new();
    let mut key = String::new();
    for line in source.lines().map(str::trim) {
        if line.is_empty() || line.starts_with(['#', '$']) || line.starts_with("Copyright>") {
            continue;
        }
        if line.starts_with('/') {
            key = line.to_owned();
            // The original engine repeats /ANIM/NODA/DMAS. Retain every occurrence.
            let mut occurrence = 1;
            while result.contains_key(&key) {
                occurrence += 1;
                key = format!("{line}#{occurrence}");
            }
            result.insert(key.clone(), Vec::new());
        } else if let Some(rows) = result.get_mut(&key) {
            rows.push(line.to_owned());
        }
    }
    Ok(result)
}

impl Model {
    /// Clips each original fluid brick against both moving structural walls.
    ///
    /// The admitted deck has axis-aligned fluid bricks and two parallel planar walls.
    /// Their complete three-dimensional intersections are retained, including both
    /// sides of a wall inside one parent brick. No material state is merged here.
    ///
    /// # Errors
    /// Rejects invalid times, changed wall geometry, and nonpositive fluid cells.
    pub fn cut_cells(&self, time: f64) -> Result<Vec<CutCell>, String> {
        if !time.is_finite() || !(0. ..=self.end).contains(&time) {
            return Err("invalid original trajectory time".into());
        }
        let [a, b] = self.imposed_displacement.as_slice() else {
            return Err("original displacement function must have two points".into());
        };
        // Original FUNCT linearly extrapolates beyond its last abscissa, through END=500.
        let displacement = a[1] + (time - a[0]) * (b[1] - a[1]) / (b[0] - a[0]);
        let mut walls = Vec::new();
        for shell in self.shells.values() {
            let x = self.nodes[&shell[0]][0];
            if shell.iter().all(|n| (self.nodes[n][0] - x).abs() < 1e-12) {
                walls.push(x + displacement);
            }
        }
        walls.sort_by(f64::total_cmp);
        if walls.len() != 2 || walls[0] >= walls[1] {
            return Err("original parallel wall topology mismatch".into());
        }
        let mut result = Vec::new();
        for cell in &self.cells {
            let low: [f64; 3] = std::array::from_fn(|d| {
                cell.nodes
                    .iter()
                    .map(|n| self.nodes[n][d])
                    .fold(f64::INFINITY, f64::min)
            });
            let high: [f64; 3] = std::array::from_fn(|d| {
                cell.nodes
                    .iter()
                    .map(|n| self.nodes[n][d])
                    .fold(f64::NEG_INFINITY, f64::max)
            });
            let mut cuts = vec![low[0]];
            cuts.extend(
                walls
                    .iter()
                    .copied()
                    .filter(|x| *x > low[0] && *x < high[0]),
            );
            cuts.push(high[0]);
            for interval in cuts.windows(2) {
                let [x0, x1] = [interval[0], interval[1]];
                let [y0, z0] = [low[1], low[2]];
                let [y1, z1] = [high[1], high[2]];
                let vertices = [
                    [x0, y0, z0],
                    [x1, y0, z0],
                    [x1, y1, z0],
                    [x0, y1, z0],
                    [x0, y0, z1],
                    [x1, y0, z1],
                    [x1, y1, z1],
                    [x0, y1, z1],
                ];
                let geometry = HexExplicitGeom::new(vertices).map_err(|e| e.to_string())?;
                let [ax, ay, az] = [
                    (y1 - y0) * (z1 - z0),
                    (x1 - x0) * (z1 - z0),
                    (x1 - x0) * (y1 - y0),
                ];
                let middle = 0.5 * (x0 + x1);
                result.push(CutCell {
                    parent: cell.id,
                    region: walls.partition_point(|x| *x < middle),
                    vertices,
                    volume: geometry.volume,
                    area_vectors: [
                        [-ax, 0., 0.],
                        [ax, 0., 0.],
                        [0., -ay, 0.],
                        [0., ay, 0.],
                        [0., 0., -az],
                        [0., 0., az],
                    ],
                });
            }
        }
        Ok(result)
    }

    /// Loads all original geometry and physical cards, including the material include.
    ///
    /// # Errors
    /// Rejects altered deck bytes, missing nodes, and invalid solid geometry.
    pub fn original() -> Result<Self, String> {
        Self::from_decks(STARTER, ENGINE, MATERIALS)
    }

    /// Admits only the exact original three input files.
    ///
    /// # Errors
    /// Rejects changed input files or invalid original topology.
    pub fn from_decks(starter: &str, engine: &str, materials: &str) -> Result<Self, String> {
        for (source, expected) in [
            (
                starter,
                "752c31b866b1358435c5cb2bfb390d2991a772f84559e3090838d69644cdd875",
            ),
            (
                engine,
                "d0885dc57c0030ecd3a66d3962d94426d9a2d4309c7d10d23ed84011063d49ee",
            ),
            (
                materials,
                "fab01cc2d047cf2f7b645294919ce3ac4a2b2db3aee0d3f712ab8ecf2e8e6b89",
            ),
        ] {
            if format!("{:x}", Sha256::digest(source.as_bytes())) != expected {
                return Err("original TYPE22 input identity mismatch".into());
            }
        }
        let mut cards = cards(&starter.replace("#include materials.inc", materials))?;
        for (key, rows) in self::cards(engine)? {
            if cards.insert(key, rows).is_some() {
                return Err("duplicate starter/engine card".into());
            }
        }
        let mut nodes = BTreeMap::new();
        for row in &cards["/NODE"] {
            let fields: Vec<_> = row.split_whitespace().collect();
            let id = fields[0].parse::<usize>().map_err(|e| e.to_string())?;
            let xyz = numbers::<f64>(&fields[1..].join(" "))?;
            if xyz.len() != 3 || !xyz.iter().all(|v| v.is_finite()) {
                return Err("invalid node coordinates".into());
            }
            if nodes.insert(id, [xyz[0], xyz[1], xyz[2]]).is_some() {
                return Err("duplicate node ID".into());
            }
        }
        let mut cells = Vec::new();
        for part in [2, 3, 5] {
            for row in &cards[&format!("/BRICK/{part}")] {
                let v = numbers::<usize>(row)?;
                let ids: [usize; 8] = v[1..].try_into().map_err(|_| "invalid brick")?;
                if ids.iter().any(|n| !nodes.contains_key(n)) {
                    return Err("missing brick node".into());
                }
                let geometry =
                    HexExplicitGeom::new(ids.map(|n| nodes[&n])).map_err(|e| e.to_string())?;
                cells.push(Cell {
                    id: v[0],
                    part,
                    nodes: ids,
                    volume: geometry.volume,
                });
            }
        }
        let mut shells = BTreeMap::new();
        for row in &cards["/SHELL/1"] {
            let v = numbers::<usize>(row)?;
            shells.insert(v[0], [v[1], v[2], v[3], v[4]]);
        }
        let mut void_triangles = BTreeMap::new();
        for row in &cards["/SH3N/6"] {
            let v = numbers::<usize>(row)?;
            void_triangles.insert(v[0], [v[1], v[2], v[3]]);
        }
        let node_group = |id| -> Result<Vec<usize>, String> {
            cards[&format!("/GRNOD/NODE/{id}")][1..]
                .iter()
                .try_fold(Vec::new(), |mut out, row| {
                    out.extend(numbers::<usize>(row)?);
                    Ok(out)
                })
        };
        let rigid_secondary = node_group(51)?;
        let mut fixed_translation = BTreeMap::new();
        for n in node_group(46)? {
            fixed_translation.insert(n, [true, false, false]);
        }
        // Group 54 is the union of explicit group 53 and all nodes in part 5.
        let mut yz = node_group(53)?;
        yz.extend(cells.iter().filter(|c| c.part == 5).flat_map(|c| c.nodes));
        yz.extend(node_group(57)?);
        for n in yz {
            let mask = fixed_translation.entry(n).or_insert([false; 3]);
            mask[1] = true;
            mask[2] = true;
        }
        let mat = &cards["/MAT/HYD_VISC/0601"];
        let coefficients = numbers::<f64>(&mat[3])?;
        let energy = numbers::<f64>(&mat[5])?;
        let shell_density = numbers::<f64>(&cards["/MAT/ELAST/2"][1])?[0];
        let shell_thickness = numbers::<f64>(&cards["/PROP/SHELL/2"][3])?[2];
        let mut area = 0.;
        for ids in shells.values() {
            for triangle in [[ids[0], ids[1], ids[2]], [ids[0], ids[2], ids[3]]] {
                let a: [f64; 3] =
                    std::array::from_fn(|d| nodes[&triangle[1]][d] - nodes[&triangle[0]][d]);
                let b: [f64; 3] =
                    std::array::from_fn(|d| nodes[&triangle[2]][d] - nodes[&triangle[0]][d]);
                area += 0.5
                    * (a[1] * b[2] - a[2] * b[1])
                        .hypot(a[2] * b[0] - a[0] * b[2])
                        .hypot(a[0] * b[1] - a[1] * b[0]);
            }
        }
        let rigid = numbers::<f64>(&cards["/RBODY/1"][1])?;
        let imposed_displacement = cards["/FUNCT/1"][1..]
            .iter()
            .map(|r| {
                let v = numbers::<f64>(r)?;
                Ok([v[0], v[1]])
            })
            .collect::<Result<Vec<_>, String>>()?;
        let interface_bricks = numbers::<usize>(&cards["/GRBRIC/BRIC/30"][1])?;
        let viscosity = numbers::<f64>(&cards["/PROP/SOLID/5"][2])?;
        Ok(Self {
            case: ROOT,
            nodes,
            cells,
            shells,
            void_triangles,
            fixed_translation,
            rigid_main: rigid[0] as usize,
            rigid_secondary,
            rigid_added_mass: rigid[4],
            rigid_fixed_rotation: [true; 3],
            shell_density,
            shell_thickness,
            shell_mass: area * shell_density * shell_thickness,
            fluid_density: numbers::<f64>(&mat[1])?[0],
            initial_energy_density: energy[2],
            eos_coefficients: [
                coefficients[0],
                coefficients[1],
                coefficients[2],
                coefficients[3],
                energy[0],
                energy[1],
            ],
            minimum_pressure: numbers::<f64>(&mat[4])?[0],
            bulk_viscosity: [viscosity[0], viscosity[1]],
            imposed_displacement,
            interface_bricks,
            interface_surface_part: 1,
            end: numbers::<f64>(&cards["/RUN/9BRICKS/1"][0])?[0],
            cards,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{ENGINE, MATERIALS, Model, STARTER};

    #[test]
    fn retains_original_geometry_mass_and_motion() {
        let m = Model::original().unwrap();
        assert_eq!(
            (
                m.nodes.len(),
                m.cells.len(),
                m.shells.len(),
                m.void_triangles.len()
            ),
            (71, 9, 3, 8)
        );
        assert_eq!(m.rigid_secondary.len(), 8);
        assert_eq!(m.rigid_main, 165);
        assert!(m.cells.iter().all(|c| (c.volume - 1000.).abs() < 1e-10));
        assert!(
            (m.cells
                .iter()
                .map(|c| c.volume * m.fluid_density)
                .sum::<f64>()
                - 1098000.)
                .abs()
                < 1e-8
        );
        assert!((m.shell_mass + 1098000. - 1147852.).abs() < 0.5);
        assert_eq!(m.eos_coefficients, [100., 25., 0., 0., 0., 0.]);
        assert_eq!(m.initial_energy_density, 100.);
        assert_eq!(m.imposed_displacement, [[0., 0.], [100., -10.]]);
        assert_eq!(m.end, 500.);
        assert_eq!(m.fixed_translation[&165], [false, true, true]);
        assert_eq!(m.fixed_translation[&14], [true; 3]);
        assert_eq!(m.fixed_translation[&18], [false, true, true]);
        assert!(!m.fixed_translation.contains_key(&82));
    }

    #[test]
    fn rejects_changes_in_included_materials_and_each_deck() {
        assert!(Model::from_decks(STARTER, ENGINE, &MATERIALS.replace("25", "26")).is_err());
        assert!(
            Model::from_decks(
                &STARTER.replace("500", "501"),
                &format!("{ENGINE}\n"),
                MATERIALS
            )
            .is_err()
        );
        assert!(Model::from_decks(&format!("{STARTER}\n"), ENGINE, MATERIALS).is_err());
    }

    #[test]
    fn moving_wall_clipping_conserves_full_volume_across_topology_events() {
        let model = Model::original().unwrap();
        // Each wall crosses several original brick faces, including exactly at t=90.
        for time in [0., 79.999, 80., 80.001, 90., 180., 190., 280., 390., 500.] {
            let pieces = model.cut_cells(time).unwrap();
            let mut volume = [0.; 3];
            for cell in &pieces {
                volume[cell.region] += cell.volume;
                for d in 0..3 {
                    assert!(cell.area_vectors.iter().map(|a| a[d]).sum::<f64>().abs() < 1e-12);
                }
            }
            for (actual, expected) in
                volume
                    .into_iter()
                    .zip([6800. - 10. * time, 1100., 1100. + 10. * time])
            {
                assert!((actual - expected).abs() < 1e-8);
            }
            for parent in &model.cells {
                let sum: f64 = pieces
                    .iter()
                    .filter(|p| p.parent == parent.id)
                    .map(|p| p.volume)
                    .sum();
                assert!((sum - parent.volume).abs() < 1e-9);
            }
        }
        assert!(model.cut_cells(f64::NAN).is_err());
        assert!(model.cut_cells(500.1).is_err());
    }
}
