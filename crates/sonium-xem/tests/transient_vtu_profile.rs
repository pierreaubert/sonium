//! Opt-in export profile for a tetrahedral transient pressure field.

// Rust guideline compliant 2026-10-09

use sonium_xem::io::pvd::write_pvd;
use sonium_xem::io::{CellKind, MeshView, VtuWriter};
use std::path::PathBuf;
use std::time::Instant;

const SUBDIVISIONS: u64 = 18;
const FRAME_COUNT: usize = 6;
const FRAME_DT_S: f64 = 0.002;
const ORIGIN_X_M: f64 = 1_000_000.001;

struct Grid;

impl MeshView for Grid {
    fn num_nodes(&self) -> usize {
        (SUBDIVISIONS + 1).pow(3) as usize
    }

    fn num_cells(&self) -> usize {
        (6 * SUBDIVISIONS.pow(3)) as usize
    }

    fn nodes(&self) -> Box<dyn Iterator<Item = [f64; 3]> + '_> {
        let side = SUBDIVISIONS + 1;
        let scale = SUBDIVISIONS as f64;
        Box::new((0..side.pow(3)).map(move |index| {
            [
                ORIGIN_X_M + (index % side) as f64 / scale,
                (index / side % side) as f64 / scale,
                (index / (side * side)) as f64 / scale,
            ]
        }))
    }

    fn cells(&self) -> Box<dyn Iterator<Item = (CellKind, Vec<u64>)> + '_> {
        let side = SUBDIVISIONS + 1;
        // Six positive tetrahedra around the body diagonal, with matching neighboring faces.
        let tets = [
            [0, 1, 3, 7],
            [0, 3, 2, 7],
            [0, 2, 6, 7],
            [0, 6, 4, 7],
            [0, 4, 5, 7],
            [0, 5, 1, 7],
        ];
        Box::new((0..SUBDIVISIONS.pow(3)).flat_map(move |index| {
            let x = index % SUBDIVISIONS;
            let y = index / SUBDIVISIONS % SUBDIVISIONS;
            let z = index / SUBDIVISIONS.pow(2);
            let base = x + side * y + side * side * z;
            tets.into_iter().map(move |vertices| {
                let nodes = vertices
                    .into_iter()
                    .map(|corner| {
                        base + (corner & 1) + side * (corner >> 1 & 1) + side * side * (corner >> 2)
                    })
                    .collect();
                (CellKind::Tetra, nodes)
            })
        }))
    }
}

#[test]
#[ignore = "writes six substantial VTU files for external VTK and browser profiling"]
fn export_transient_vtu_profile() {
    let output = PathBuf::from(
        std::env::var_os("SONIUM_XEM_TRANSIENT_DIR").expect("set SONIUM_XEM_TRANSIENT_DIR"),
    );
    std::fs::create_dir_all(&output).unwrap();
    let mesh = Grid;
    let mut frames = Vec::new();
    println!("frame,time_s,export_ms,bytes,points,cells");
    for index in 0..FRAME_COUNT {
        let t = index as f64 * FRAME_DT_S;
        let zero_x = 0.25 + 40.0 * t;
        let pressure: Vec<_> = mesh
            .nodes()
            .map(|[x, _, _]| 2.0 * (x - ORIGIN_X_M - zero_x))
            .collect();
        let name = format!("pressure-{index:03}.vtu");
        let path = output.join(&name);
        let start = Instant::now();
        let mut writer = VtuWriter::new(&mesh).with_f64_fields();
        writer
            .try_add_point_scalar("pressure_pa", &pressure)
            .unwrap();
        writer.write(&path).unwrap();
        let export_ms = start.elapsed().as_secs_f64() * 1e3;
        println!(
            "{index},{t:.6},{export_ms:.3},{},{},{}",
            path.metadata().unwrap().len(),
            mesh.num_nodes(),
            mesh.num_cells()
        );
        frames.push((t, name));
    }
    let entries: Vec<_> = frames.iter().map(|(t, file)| (*t, file.as_str())).collect();
    write_pvd(output.join("pressure-transient.pvd"), &entries).unwrap();
}
