//! Phase B1 scaling probe: H(curl) DOF-map and assembly cost vs mesh
//! size, for the bulk map (`local_to_global_all`, one topology build)
//! against the legacy per-element pattern (`local_to_global` in a
//! loop, one topology build per element).
//!
//! Run optimised:
//! `cargo run --release -p sonium-fem --example phase_b_hcurl_scaling`
//! Add `--acceptance` to measure approximately 10k, 50k, and 100k elements
//! and fail if the assembly log-log slope is outside 1.0 ± 0.1.
//!
//! The acceptance shape is a log-log slope near 1.0 for the bulk
//! columns across sizes and near 2.0 for the legacy column.

use std::time::Instant;

use sonium_fem::assembly::assemble_bilinear;
use sonium_fem::forms::EdgeMassForm;
use sonium_fem::mesh::unit_cube_tetrahedra;
use sonium_fem::spaces::{FunctionSpace, HcurlSpace};

fn main() {
    let acceptance = std::env::args().any(|argument| argument == "--acceptance");
    let cells_per_axis = if acceptance {
        vec![12usize, 20, 26]
    } else {
        vec![4usize, 8, 12, 16]
    };
    let space = HcurlSpace::new();
    println!("cells_per_axis elements  bulk_maps_s  legacy_maps_s  assembly_s");
    let mut rows: Vec<(f64, f64, f64, f64)> = Vec::new();
    for n in cells_per_axis {
        let mesh = unit_cube_tetrahedra(n);
        let elements = mesh.num_elements() as f64;

        let start = Instant::now();
        let bulk = space.local_to_global_all(&mesh);
        let bulk_s = start.elapsed().as_secs_f64();
        std::hint::black_box(&bulk);

        // Legacy pattern only up to moderate sizes: it is quadratic.
        let legacy_s = if n <= 8 {
            let start = Instant::now();
            let mut total = 0usize;
            for elem_idx in 0..mesh.num_elements() {
                total += space.local_to_global(&mesh, elem_idx).len();
            }
            std::hint::black_box(total);
            start.elapsed().as_secs_f64()
        } else {
            f64::NAN
        };

        let start = Instant::now();
        let matrix = assemble_bilinear::<f64, _, _>(&EdgeMassForm, &space, &space, &mesh, 2);
        let assembly_s = start.elapsed().as_secs_f64();
        std::hint::black_box(matrix.nnz());

        println!("{n:>14} {elements:>9.0}  {bulk_s:>11.4}  {legacy_s:>13.4}  {assembly_s:>12.4}");
        rows.push((elements, bulk_s, legacy_s, assembly_s));
    }

    // Log-log slopes between first and last finite points.
    let slope = |get: &dyn Fn(&(f64, f64, f64, f64)) -> f64| -> f64 {
        let finite: Vec<_> = rows.iter().filter(|row| get(row).is_finite()).collect();
        let (first, last) = (finite.first().expect("rows"), finite.last().expect("rows"));
        (get(last) / get(first)).ln() / (last.0 / first.0).ln()
    };
    let assembly_slope = slope(&|row| row.3);
    if acceptance {
        println!(
            "acceptance slopes: bulk_maps={:.2} assembly={assembly_slope:.2}",
            slope(&|row| row.1),
        );
        assert!(
            (0.9..=1.1).contains(&assembly_slope),
            "H(curl) assembly slope {assembly_slope:.3} is outside 1.0 ± 0.1"
        );
    } else {
        println!(
            "log-log slopes: bulk_maps={:.2} legacy_maps={:.2} assembly={assembly_slope:.2}",
            slope(&|row| row.1),
            slope(&|row| row.2),
        );
    }
}
