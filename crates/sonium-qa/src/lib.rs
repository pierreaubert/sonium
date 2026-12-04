#![allow(clippy::needless_range_loop)]

//! Integration test harness for sonium solvers, BEM, and FEM
//!
//! This crate provides integration tests that validate algorithm accuracy
//! against analytical solutions where available, or self-consistency checks
//! (symmetry, conservation, FD validation) otherwise.
//!
//! Acceptance thresholds are case-specific. Many analytical gates target <1%;
//! coarse discretizations and selected physical observables have documented
//! wider bounds. See the Wolfram confidence matrix for the actual evidence.

use std::f64::consts::PI;

pub mod analytical;
#[path = "../../sonium-fem/tests/support/fem_physics_3d.rs"]
pub mod fem_physics_3d;
pub mod fixtures;
pub mod funct_python;
#[cfg(feature = "cuda")]
#[path = "../../sonium-sim-pcfan/tests/support/pcfan_cuda_adjoint.rs"]
pub mod pcfan_cuda_adjoint;
pub mod rad_cards;
pub mod rad_mesh;
pub mod rad_parse;
pub mod rad_submodel;
#[path = "../../sonium-sim-speaker/tests/support/rank.rs"]
pub mod rank;

pub use analytical::*;
pub use fixtures::*;
pub use sonium_qa_support::result::*;
#[cfg(feature = "cuda")]
pub use sonium_qa_support::{
    cuda_hardware_provenance, cuda_runtime_evidence, required_cuda_backend,
};
pub use sonium_qa_support::{host_hardware_provenance, write_qa_artifact};
pub use sonium_qa_support::{result, subprocess, validation, wolfram_audio};
pub use validation::*;

pub const REL_TOL: f64 = 1e-2;
pub const ABS_TOL: f64 = 1e-8;
pub const RESIDUAL_TOL: f64 = 1e-8;
pub const GRADIENT_TOL: f64 = 1e-8;
pub const KKT_TOL: f64 = 1e-6;

pub use sonium_qa_support::numeric::{l2_norm, relative_error, weighted_relative_l2_error};
#[path = "../../sonium-solvers/tests/support/qa_matrices.rs"]
mod matrices;
pub use matrices::*;
#[path = "../../sonium-bem/tests/support/qa_sphere.rs"]
mod sphere;
pub use sphere::*;
pub fn sphere_mesh_points(n_theta: usize, n_phi: usize, radius: f64) -> Vec<[f64; 3]> {
    let mut points = Vec::with_capacity(n_theta * n_phi);
    for i in 0..n_theta {
        let theta = PI * (i as f64) / ((n_theta - 1) as f64);
        for j in 0..n_phi {
            let phi = 2.0 * PI * (j as f64) / (n_phi as f64);
            let x = radius * theta.sin() * phi.cos();
            let y = radius * theta.sin() * phi.sin();
            let z = radius * theta.cos();
            points.push([x, y, z]);
        }
    }
    points
}

pub fn cylinder_mesh_points(n_theta: usize, n_z: usize, radius: f64, height: f64) -> Vec<[f64; 3]> {
    let mut points = Vec::with_capacity(n_theta * n_z);
    for i in 0..n_z {
        let z = -height / 2.0 + height * (i as f64) / ((n_z - 1) as f64);
        for j in 0..n_theta {
            let theta = 2.0 * PI * (j as f64) / (n_theta as f64);
            let x = radius * theta.cos();
            let y = radius * theta.sin();
            points.push([x, y, z]);
        }
    }
    points
}
