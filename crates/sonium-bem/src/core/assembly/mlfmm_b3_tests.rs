//! Pair-partition regressions for sparse, repeated and strongly nonuniform octants.

// Rust guideline compliant 2026-02-21
use super::*;
use crate::core::mesh::generators::generate_icosphere_mesh;

fn assert_partition(levels: &[ClusterLevel], n: usize) {
    let mut counts = vec![0u8; n * n];
    for level in levels {
        for (i, cluster) in level.clusters.iter().enumerate() {
            let mut seen = std::collections::HashSet::new();
            for &j in &cluster.far_clusters {
                assert!(seen.insert(j), "duplicate far cluster");
                assert_ne!(i, j);
                for &a in &cluster.element_indices {
                    for &b in &level.clusters[j].element_indices {
                        counts[a * n + b] += 1;
                    }
                }
            }
        }
    }
    let leaves = &levels.last().unwrap().clusters;
    for (i, cluster) in leaves.iter().enumerate() {
        let mut seen = std::collections::HashSet::new();
        for j in cluster
            .near_clusters
            .iter()
            .copied()
            .chain(std::iter::once(i))
        {
            assert!(seen.insert(j), "duplicate near cluster");
            for &a in &cluster.element_indices {
                for &b in &leaves[j].element_indices {
                    counts[a * n + b] += 1;
                }
            }
        }
    }
    assert!(
        counts.iter().all(|&c| c == 1),
        "missing={} duplicate={}",
        counts.iter().filter(|&&c| c == 0).count(),
        counts.iter().filter(|&&c| c > 1).count()
    );
}

#[test]
fn low_frequency_pairs_outside_hash_window_are_not_dropped() {
    let mesh = generate_icosphere_mesh(1., 3);
    let physics = PhysicsParams::new(343. / (4. * std::f64::consts::PI), 343., 1.21, false);
    let levels = build_cluster_tree(&mesh.elements, 4, &physics);
    assert!(levels.last().unwrap().clusters.len() > 100);
    assert!(
        levels
            .iter()
            .all(|l| l.clusters.iter().all(|c| c.far_clusters.is_empty()))
    );
    assert_partition(&levels, mesh.elements.len());
}

#[test]
fn ancestor_far_pairs_are_not_recounted_at_descendant_levels() {
    let mesh = generate_icosphere_mesh(1., 2);
    let mut elements = mesh.elements;
    let mut second = elements.clone();
    for e in &mut second {
        e.center[0] += 6.;
    }
    elements.extend(second);
    let physics = PhysicsParams::new(
        10. / 8. * 343. / (2. * std::f64::consts::PI),
        343.,
        1.21,
        false,
    );
    let levels = build_cluster_tree(&elements, 16, &physics);
    assert!(
        levels
            .iter()
            .filter(|l| l.clusters.iter().any(|c| !c.far_clusters.is_empty()))
            .count()
            >= 2
    );
    assert_partition(&levels, elements.len());
}

#[test]
fn nonuniform_partial_octants_and_repeated_centers_preserve_all_pairs() {
    let mesh = generate_icosphere_mesh(1., 2);
    let mut elements = mesh.elements;
    for (i, e) in elements.iter_mut().enumerate() {
        if i < 280 {
            e.center = [1e-5 * (i % 7) as f64, 1e-5 * (i % 11) as f64, 0.];
        } else {
            e.center = [i as f64 * 0.1, 0., (i % 3) as f64];
        }
    }
    let physics = PhysicsParams::new(100., 343., 1.21, false);
    let levels = build_cluster_tree(&elements, 8, &physics);
    assert!(
        levels
            .iter()
            .any(|l| l.clusters.iter().any(|c| c.sons.len() == 1))
    );
    assert_partition(&levels, elements.len());
}

#[test]
fn one_element_and_empty_tree_inputs_remain_well_formed() {
    let mesh = generate_icosphere_mesh(1., 1);
    let physics = PhysicsParams::new(100., 343., 1.21, false);
    let levels = build_cluster_tree(&mesh.elements[..1], 8, &physics);
    assert_partition(&levels, 1);
    let levels = build_cluster_tree(&[], 8, &physics);
    assert_eq!(levels.len(), 1);
    assert!(levels[0].clusters[0].element_indices.is_empty());
}

#[test]
fn corrected_low_frequency_forward_transpose_and_hermitian_match_direct_quadrature() {
    use crate::core::assembly::tbem::build_tbem_system_stabilized;
    use crate::core::types::BoundaryCondition;
    let mesh = generate_icosphere_mesh(1., 2);
    let mut elements = mesh.elements;
    for (i, e) in elements.iter_mut().enumerate() {
        e.dof_addresses = vec![i];
        e.boundary_condition = BoundaryCondition::Velocity(vec![Complex64::default()]);
    }
    let physics = PhysicsParams::new(343. / (4. * std::f64::consts::PI), 343., 1.21, false);
    let tree = build_cluster_tree(&elements, 1, &physics);
    assert!(tree.last().unwrap().clusters.len() > 100);
    let system =
        build_mlfmm_system_stabilized_checked(&elements, &mesh.nodes, tree, &physics, 1., 1.)
            .unwrap();
    let direct = build_tbem_system_stabilized(&elements, &mesh.nodes, &physics, 1., 1.).matrix;
    let n = elements.len();
    let x = (0..n)
        .map(|i| Complex64::new((i as f64 * 0.37).sin(), (i as f64 * 0.19).cos()))
        .collect::<Vec<_>>();
    for action in 0..3 {
        let got = match action {
            0 => system.matvec_checked(&x),
            1 => system.matvec_transpose_checked(&x),
            _ => system.apply_hermitian_checked(&x),
        }
        .unwrap();
        let expected = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        let value = if action == 0 {
                            direct.as_slice()[i * n + j]
                        } else {
                            let value = direct.as_slice()[j * n + i];
                            if action == 2 { value.conj() } else { value }
                        };
                        value * x[j]
                    })
                    .sum::<Complex64>()
            })
            .collect::<Vec<_>>();
        let error = expected
            .iter()
            .zip(&got)
            .fold(0.0_f64, |norm, (a, b)| norm.hypot((*a - *b).norm()));
        let scale = expected
            .iter()
            .fold(0.0_f64, |norm, z| norm.hypot(z.norm()));
        assert!(
            error / scale < 1e-12,
            "action{action} error{}",
            error / scale
        );
    }
}
