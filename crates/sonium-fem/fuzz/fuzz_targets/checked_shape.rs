#![no_main]

//! Structured fuzzing of the checked FEM shape-evaluation boundary:
//! typed (element, degree, reference point) inputs including non-finite
//! coordinates. `try_evaluate_shape` must always return a typed
//! `Ok`/`Err` and never panic; accepted evaluations must be finite.

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use sonium_fem::basis::{PolynomialDegree, try_evaluate_shape};
use sonium_fem::mesh::ElementType;

#[derive(Arbitrary, Debug)]
struct ShapeInput {
    element: u8,
    degree: u8,
    xi: f64,
    eta: f64,
    zeta: f64,
}

fuzz_target!(|input: ShapeInput| {
    let elements = [
        ElementType::Triangle,
        ElementType::Quadrilateral,
        ElementType::Tetrahedron,
        ElementType::Hexahedron,
    ];
    let degrees = [
        PolynomialDegree::P1,
        PolynomialDegree::P2,
        PolynomialDegree::P3,
    ];
    let element = elements[usize::from(input.element) % elements.len()];
    let degree = degrees[usize::from(input.degree) % degrees.len()];
    if let Ok(values) = try_evaluate_shape(element, degree, input.xi, input.eta, input.zeta) {
        for value in values.values.iter().chain(values.gradients.iter()) {
            assert!(value.is_finite(), "accepted evaluation produced {value}");
        }
    }
});
