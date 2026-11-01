//! Phase B1 regression tests: bulk DOF maps must reproduce the
//! per-element maps exactly, for every H(curl)/H(div) order and mesh
//! family, and H(div) 2-D tabulation through local edge signs must
//! match the topology-sign tabulation it replaced (checked indirectly
//! through normal-trace continuity tests in `spaces::hdiv`; here we
//! pin bulk-map equality and assembled-matrix equality between the
//! triplet and two-pass CSR scatter paths).

use sonium_fem::assembly::{ElementScatter, assemble_bilinear};
use sonium_fem::forms::EdgeMassForm;
use sonium_fem::mesh::{
    Mesh, unit_cube_hexahedra, unit_cube_tetrahedra, unit_square_quads, unit_square_triangles,
};
use sonium_fem::spaces::{FunctionSpace, HcurlSpace, HdivOrder, HdivSpace, TabulationError};

fn assert_bulk_matches<S: FunctionSpace>(space: &S, mesh: &Mesh, label: &str) {
    let bulk = space.local_to_global_all(mesh);
    assert_eq!(bulk.len(), mesh.num_elements(), "{label}: element count");
    let n_global = space.num_global_dofs(mesh);
    for (elem_idx, bulk_dofs) in bulk.iter().enumerate() {
        let single = space.local_to_global(mesh, elem_idx);
        assert_eq!(
            bulk_dofs, &single,
            "{label}: bulk map differs from per-element map at element {elem_idx}"
        );
        assert!(
            bulk_dofs.iter().all(|&dof| dof < n_global),
            "{label}: bulk map has out-of-range DOF at element {elem_idx}"
        );
    }
}

#[test]
fn hcurl_bulk_maps_match_per_element_maps() {
    for order in [1usize, 2] {
        let space = HcurlSpace { order };
        assert_bulk_matches(&space, &unit_square_triangles(3), "hcurl tri");
        assert_bulk_matches(&space, &unit_cube_tetrahedra(2), "hcurl tet");
    }
    let space = HcurlSpace::new();
    assert_bulk_matches(&space, &unit_square_quads(3), "hcurl quad");
    assert_bulk_matches(&space, &unit_cube_hexahedra(2), "hcurl hex");
}

#[test]
fn hdiv_bulk_maps_match_per_element_maps() {
    for order in [HdivOrder::Rt0, HdivOrder::Rt1] {
        let space = HdivSpace::with_order(order);
        assert_bulk_matches(&space, &unit_square_triangles(3), "hdiv tri");
        assert_bulk_matches(&space, &unit_square_quads(3), "hdiv quad");
        assert_bulk_matches(&space, &unit_cube_tetrahedra(2), "hdiv tet");
        assert_bulk_matches(&space, &unit_cube_hexahedra(2), "hdiv hex");
    }
}

#[test]
fn hcurl_scatter_csr_matches_triplet_assembly() {
    // Exercises the two-pass count/fill CSR construction and the
    // single-tabulation Galerkin path against the triplet path.
    for (mesh, order) in [
        (unit_square_triangles(3), 1usize),
        (unit_square_triangles(2), 2),
        (unit_cube_tetrahedra(2), 1),
        (unit_cube_hexahedra(2), 1),
    ] {
        let space = HcurlSpace { order };
        let triplet = assemble_bilinear::<f64, _, _>(&EdgeMassForm, &space, &space, &mesh, 4);
        let expected = triplet.to_csr();
        let scatter = ElementScatter::build(&space, &space, &mesh);
        let actual = scatter.assemble::<f64, _, _>(&EdgeMassForm, &space, &space, &mesh, 4);
        assert_eq!(actual.num_rows, expected.num_rows);
        assert_eq!(actual.row_ptrs, expected.row_ptrs, "row pattern differs");
        assert_eq!(
            actual.col_indices, expected.col_indices,
            "column pattern differs"
        );
        for (a, e) in actual.values.iter().zip(expected.values.iter()) {
            assert!((a - e).abs() <= 1e-12 * (1.0 + e.abs()), "value {a} vs {e}");
        }
    }
}

#[test]
fn prepared_hdiv_matches_plain_hdiv_in_3d() {
    // The prepared wrapper reuses one topology build; its
    // tabulations and DOF maps must be identical to the plain
    // space's per-call results, and a foreign mesh is a typed error.
    for order in [HdivOrder::Rt0, HdivOrder::Rt1] {
        for mesh in [unit_cube_tetrahedra(2), unit_cube_hexahedra(2)] {
            let plain = HdivSpace::with_order(order);
            let prepared = HdivSpace::with_order(order).prepared(&mesh);
            assert_eq!(
                prepared.local_to_global_all(&mesh),
                plain.local_to_global_all(&mesh)
            );
            assert_eq!(
                prepared.num_global_dofs(&mesh),
                plain.num_global_dofs(&mesh)
            );
            for elem_idx in 0..mesh.num_elements() {
                for (xi, eta, zeta) in [(0.25, 0.25, 0.25), (0.1, 0.2, 0.3)] {
                    let expected = plain
                        .try_tabulate(&mesh, elem_idx, xi, eta, zeta)
                        .expect("plain tabulate");
                    let actual = prepared
                        .try_tabulate(&mesh, elem_idx, xi, eta, zeta)
                        .expect("prepared tabulate");
                    assert_eq!(actual.values.len(), expected.values.len());
                    for (a, e) in actual.values.iter().zip(expected.values.iter()) {
                        assert_eq!(a.to_bits(), e.to_bits(), "order {order:?} elem {elem_idx}");
                    }
                    for (a, e) in actual.derivatives.iter().zip(expected.derivatives.iter()) {
                        assert_eq!(a.to_bits(), e.to_bits(), "order {order:?} elem {elem_idx}");
                    }
                }
            }
            prepared.validate(&mesh).expect("prepared validation");

            let other = unit_cube_tetrahedra(1);
            assert!(matches!(
                prepared.try_tabulate(&other, 0, 0.25, 0.25, 0.25),
                Err(TabulationError::Space(_))
            ));
            // Infallible queries fall back to the plain path.
            assert_eq!(
                prepared.local_to_global(&other, 0),
                plain.local_to_global(&other, 0)
            );
        }
    }
}

#[test]
fn num_components_for_mesh_matches_tabulation_width() {
    // API redesign (remaining Phase B): dimension-agnostic
    // edge/face spaces report ambient 3 from `num_components`, but
    // the per-mesh width used to stride tabulations must come from
    // `num_components_for_mesh` and agree with
    // `BasisTabulation::spatial_dim` and the actual values layout.
    let mesh_2d = unit_square_triangles(2);
    let mesh_3d = unit_cube_tetrahedra(1);

    let hcurl = HcurlSpace::new();
    assert_eq!(hcurl.num_components(), 3, "ambient report unchanged");
    assert_eq!(hcurl.num_components_for_mesh(&mesh_2d), 2);
    assert_eq!(hcurl.num_components_for_mesh(&mesh_3d), 3);
    for mesh in [&mesh_2d, &mesh_3d] {
        let tab = hcurl.tabulate(mesh, 0, 0.25, 0.25, 0.25);
        assert_eq!(tab.spatial_dim, hcurl.num_components_for_mesh(mesh));
        assert_eq!(tab.values.len(), tab.n_dofs * tab.spatial_dim);
    }

    for order in [HdivOrder::Rt0, HdivOrder::Rt1] {
        let hdiv = HdivSpace::with_order(order);
        assert_eq!(hdiv.num_components(), 3);
        assert_eq!(hdiv.num_components_for_mesh(&mesh_2d), 2);
        assert_eq!(hdiv.num_components_for_mesh(&mesh_3d), 3);
        let prepared = HdivSpace::with_order(order).prepared(&mesh_3d);
        assert_eq!(prepared.num_components_for_mesh(&mesh_3d), 3);
        assert_eq!(prepared.num_components_for_mesh(&mesh_2d), 2);
        for mesh in [&mesh_2d, &mesh_3d] {
            let tab = hdiv.tabulate(mesh, 0, 0.25, 0.25, 0.25);
            assert_eq!(tab.spatial_dim, hdiv.num_components_for_mesh(mesh));
            assert_eq!(tab.values.len(), tab.n_dofs * tab.spatial_dim);
        }
    }
}

#[test]
fn hdiv_bulk_maps_validate_cleanly() {
    // `validate` consumes the bulk maps now; every supported family
    // must still validate (local counts, bounds, uniqueness).
    for order in [HdivOrder::Rt0, HdivOrder::Rt1] {
        let space = HdivSpace::with_order(order);
        for mesh in [
            unit_square_triangles(2),
            unit_square_quads(2),
            unit_cube_tetrahedra(1),
            unit_cube_hexahedra(1),
        ] {
            space
                .validate(&mesh)
                .unwrap_or_else(|error| panic!("hdiv {order:?} validation failed: {error}"));
        }
    }
}
