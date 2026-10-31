//! 3D Convex Hull and Computational Geometry Library
//!
//! This module implements the Quickhull algorithm for computing convex hulls
//! in 3D space.
//!
//! Based on the C implementation by Leo McCormack and the MATLAB Computational
//! Geometry Toolbox.
//!
//! # 3D Convex Hull Example
//! ```
//! use sonium_mesher::convexhull::{ConvexHull3D, Vertex};
//!
//! let vertices = vec![
//!     Vertex::new(0.0, 0.0, 0.0),
//!     Vertex::new(1.0, 0.0, 0.0),
//!     Vertex::new(0.0, 1.0, 0.0),
//!     Vertex::new(0.0, 0.0, 1.0),
//! ];
//!
//! let hull = ConvexHull3D::build(&vertices).unwrap();
//! println!("Number of faces: {}", hull.num_faces());
//! ```

mod export;
mod geometry;
mod quickhull;
mod types;

// Make testdata publicly available for tests
pub mod testdata;

// 3D types and functions
pub use export::{export_html, export_obj};
pub use types::{ConvexHull3D, Face, Vertex};

/// Error types for convex hull operations
#[derive(Debug, thiserror::Error)]
pub enum ConvexHullError {
    #[error("Not enough vertices to form a hull (minimum 4 required)")]
    InsufficientVertices,

    #[error("Vertices are coplanar or collinear")]
    DegenerateConfiguration,

    #[error("Maximum iterations exceeded")]
    MaxIterationsExceeded,

    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),

    #[error("Invalid face: {0}")]
    InvalidFace(String),
}

pub type Result<T> = std::result::Result<T, ConvexHullError>;

/// Numerical tolerance for floating-point comparisons
/// Used throughout the library for:
/// - Distance calculations
/// - Determinant checks
/// - Degeneracy detection
pub(crate) const EPSILON: f64 = 1e-10;

/// Compute a scale-aware relative epsilon based on vertex coordinates
pub(crate) fn compute_relative_epsilon(vertices: &[Vertex]) -> f64 {
    if vertices.is_empty() {
        return EPSILON;
    }
    let max_coord = vertices.iter().fold(0.0f64, |max, v| {
        max.max(v.x.abs()).max(v.y.abs()).max(v.z.abs())
    });
    // Use relative epsilon based on coordinate scale
    // For coordinates around 1.0, this gives ~1e-10
    // For coordinates around 1e8, this gives ~1e3
    (max_coord * EPSILON).max(EPSILON)
}

/// Deduplicate vertices, keeping the first occurrence of each unique point
pub(crate) fn deduplicate_vertices(vertices: &[Vertex], epsilon: f64) -> Vec<Vertex> {
    let mut unique_points: Vec<Vertex> = Vec::with_capacity(vertices.len());
    let eps_sq = epsilon * epsilon;

    // Hashed spatial-grid dedup (Phase B5), replacing the O(N^2)
    // scan over every accepted point. Semantics are preserved
    // exactly: a point is a duplicate iff its Euclidean distance to
    // some earlier-kept point is below `epsilon`. With grid cells
    // of width `epsilon`, any such pair differs by less than one
    // cell per axis, so checking the 27 neighboring cells finds
    // precisely the same duplicates in expected O(N). Non-finite
    // coordinates behave as before: every distance comparison
    // against NaN is false, so they are always kept.
    use std::collections::HashMap;
    let cell = if epsilon.is_finite() && epsilon != 0.0 {
        epsilon.abs()
    } else if epsilon == 0.0 {
        1.0 // eps_sq == 0: nothing ever duplicates; any cell works
    } else {
        EPSILON
    };
    let key_of = |point: &Vertex| -> (i64, i64, i64) {
        (
            (point.x / cell).floor() as i64,
            (point.y / cell).floor() as i64,
            (point.z / cell).floor() as i64,
        )
    };
    let mut grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    for point in vertices {
        let (cx, cy, cz) = key_of(point);
        let mut is_duplicate = false;
        'cells: for dx in -1i64..=1 {
            for dy in -1i64..=1 {
                for dz in -1i64..=1 {
                    let key = (
                        cx.saturating_add(dx),
                        cy.saturating_add(dy),
                        cz.saturating_add(dz),
                    );
                    let Some(candidates) = grid.get(&key) else {
                        continue;
                    };
                    for &candidate in candidates {
                        let existing = &unique_points[candidate];
                        let ddx = point.x - existing.x;
                        let ddy = point.y - existing.y;
                        let ddz = point.z - existing.z;
                        if ddx * ddx + ddy * ddy + ddz * ddz < eps_sq {
                            is_duplicate = true;
                            break 'cells;
                        }
                    }
                }
            }
        }
        if !is_duplicate {
            let index = unique_points.len();
            unique_points.push(*point);
            grid.entry((cx, cy, cz)).or_default().push(index);
        }
    }

    unique_points
}

#[cfg(test)]
mod dedup_tests {
    use super::{Vertex, deduplicate_vertices};

    /// Brute-force reference (the pre-Phase-B5 O(N^2) algorithm).
    fn reference_dedup(vertices: &[Vertex], epsilon: f64) -> Vec<Vertex> {
        let mut unique: Vec<Vertex> = Vec::new();
        let eps_sq = epsilon * epsilon;
        for point in vertices {
            if !unique.iter().any(|existing| {
                let dx = point.x - existing.x;
                let dy = point.y - existing.y;
                let dz = point.z - existing.z;
                dx * dx + dy * dy + dz * dz < eps_sq
            }) {
                unique.push(*point);
            }
        }
        unique
    }

    #[test]
    fn grid_dedup_matches_brute_force_at_cell_boundaries() {
        // Deterministic pseudo-random cloud concentrated near grid
        // boundaries, plus exact duplicates and near-duplicates.
        let mut vertices: Vec<Vertex> = (0..600)
            .map(|i| {
                let f = i as f64;
                Vertex::new(
                    (f * 0.371).sin() * 2.0 + (i % 5) as f64 * 0.1,
                    (f * 0.913).cos() * 2.0,
                    (f * 0.577).sin() * 0.05,
                )
            })
            .collect();
        vertices.extend_from_within(..50);
        vertices.push(Vertex::new(f64::NAN, 0.0, 0.0));
        for epsilon in [1e-10, 0.01, 0.1, 0.5] {
            let expected = reference_dedup(&vertices, epsilon);
            let actual = deduplicate_vertices(&vertices, epsilon);
            assert_eq!(actual.len(), expected.len(), "epsilon {epsilon}");
            for (a, e) in actual.iter().zip(expected.iter()) {
                assert_eq!(
                    (a.x.to_bits(), a.y.to_bits(), a.z.to_bits()),
                    (e.x.to_bits(), e.y.to_bits(), e.z.to_bits()),
                    "epsilon {epsilon}"
                );
            }
        }
    }
}
