//! Repeated-mode comparison through invariant subspaces, not vector pairing.

// Rust guideline compliant 2026-10-09

use rand::{Rng, SeedableRng, rngs::StdRng};
use sonium_solvers_eigen::{LobpcgConfig, lobpcg_generalized, subspace_distance};
use sonium_solvers_sparse::TripletMatrix;

#[test]
fn repeated_eigenvalue_compares_subspaces_not_vectors() {
    // Diagonal spectrum with a triple eigenvalue at 1: any orthonormal basis
    // of span{e1, e2, e3} is correct, so only a subspace metric is meaningful.
    let spectrum = [1.0, 1.0, 1.0, 4.0, 9.0, 16.0, 25.0, 36.0];
    let dimension = spectrum.len();
    let mut stiffness = TripletMatrix::<f64>::new(dimension, dimension);
    let mut mass = TripletMatrix::<f64>::new(dimension, dimension);
    for (index, &value) in spectrum.iter().enumerate() {
        stiffness.push(index, index, value);
        mass.push(index, index, 1.0);
    }
    let stiffness = stiffness.to_csr();
    let mass = mass.to_csr();
    let config = LobpcgConfig {
        num_eigenvalues: 3,
        max_iterations: 500,
        tolerance: 1.0e-10,
        block_padding: 2,
    };
    let result = lobpcg_generalized(&stiffness, &mass, &config).expect("LOBPCG must converge");
    assert!(result.converged);
    assert_eq!(result.eigenvalues.len(), 3);
    for &value in &result.eigenvalues {
        assert!((value - 1.0).abs() < 1.0e-8, "eigenvalue = {value}");
    }
    assert!(
        result
            .residual_norms
            .iter()
            .all(|residual| *residual < 1.0e-8)
    );

    let computed: Vec<Vec<f64>> = (0..3)
        .map(|j| result.eigenvectors.column_to_vec(j))
        .collect();
    let mut exact = vec![vec![0.0; dimension]; 3];
    for (basis, slot) in exact.iter_mut().enumerate() {
        slot[basis] = 1.0;
    }
    let distance = subspace_distance(&computed, &exact).expect("valid subspaces");
    assert!(distance < 1.0e-6, "subspace distance = {distance}");

    let mut rng = StdRng::seed_from_u64(42);
    for (first, second) in [(0, 1), (1, 2), (0, 2)] {
        let angle = rng.random_range(0.0..std::f64::consts::TAU);
        let (sin, cos) = angle.sin_cos();
        let (before, after) = exact.split_at_mut(second);
        for (a, b) in before[first].iter_mut().zip(&mut after[0]) {
            (*a, *b) = (cos * *a + sin * *b, -sin * *a + cos * *b);
        }
    }
    let distance = subspace_distance(&computed, &exact).expect("rotated repeated eigenspace");
    assert!(distance < 1.0e-6, "rotated subspace distance = {distance}");
}

#[test]
fn structural_pencil_preserves_mass_orthogonality_and_modal_angles() {
    // K = sqrt(M) Q diag(lambda) Q^T sqrt(M). The first coordinate spans
    // the rigid-mode nullspace. Q rotates the first flexible mode into the second.
    let sqrt_masses = [1.0, 0.01, 100.0, 0.1, 10.0, 0.5, 2.0, 4.0];
    let spectrum = [0.0, 1.0, 4.0, 9.0, 16.0, 25.0, 36.0, 49.0];
    let dimension = spectrum.len();
    let mut mass = TripletMatrix::<f64>::new(dimension, dimension);
    for (i, &root) in sqrt_masses.iter().enumerate() {
        mass.push(i, i, root * root);
    }
    let mass = mass.to_csr();
    let config = LobpcgConfig {
        num_eigenvalues: 2,
        max_iterations: 100,
        tolerance: 1.0e-10,
        block_padding: 2,
    };
    let mut subspaces = Vec::new();
    for tilt in [0.0_f64, 0.07] {
        let (sin, cos) = tilt.sin_cos();
        let mut stiffness = TripletMatrix::<f64>::new(dimension, dimension);
        let mut diagonal =
            std::array::from_fn::<_, 8, _>(|i| spectrum[i] * sqrt_masses[i] * sqrt_masses[i]);
        diagonal[1] = sqrt_masses[1].powi(2) * (cos * cos + 4.0 * sin * sin);
        diagonal[2] = sqrt_masses[2].powi(2) * (sin * sin + 4.0 * cos * cos);
        let coupling = -3.0 * sin * cos * sqrt_masses[1] * sqrt_masses[2];
        for (i, &entry) in diagonal.iter().enumerate() {
            stiffness.push(i, i, entry);
        }
        stiffness.push(1, 2, coupling);
        stiffness.push(2, 1, coupling);
        let result =
            lobpcg_generalized(&stiffness.to_csr(), &mass, &config).expect("structural eigensolve");
        assert!(result.converged, "structural eigensolve did not converge");
        let mut weighted_columns = Vec::new();
        for (j, &expected) in spectrum[..2].iter().enumerate() {
            let lambda = result.eigenvalues[j];
            assert!((lambda - expected).abs() < 1.0e-8, "eigenvalue {lambda}");
            let x = result.eigenvectors.column_to_vec(j);
            let mut residual = Vec::with_capacity(dimension);
            for (i, (&root, &component)) in sqrt_masses.iter().zip(&x).enumerate() {
                let mut kx = diagonal[i] * component;
                if i == 1 || i == 2 {
                    kx += coupling * x[3 - i];
                }
                residual.push((kx - lambda * root * root * component) / root);
            }
            let norm = residual
                .iter()
                .map(|value| value * value)
                .sum::<f64>()
                .sqrt();
            let relative_norm = norm / spectrum[dimension - 1];
            assert!(
                relative_norm < config.tolerance,
                "mass-scaled residual = {relative_norm}"
            );
            weighted_columns.push(
                x.iter()
                    .zip(sqrt_masses)
                    .map(|(component, root)| root * component)
                    .collect::<Vec<_>>(),
            );
        }
        // Applying sqrt(M) converts the structural inner product to Euclidean.
        for (i, a) in weighted_columns.iter().enumerate() {
            for (j, b) in weighted_columns.iter().enumerate() {
                let inner: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
                let expected = f64::from(i == j);
                assert!(
                    (inner - expected).abs() < 1.0e-8,
                    "mass Gram entry {i},{j} = {inner}"
                );
            }
        }
        subspaces.push(weighted_columns);
    }
    let distance = subspace_distance(&subspaces[0], &subspaces[1]).expect("modal subspaces");
    let expected = 0.07_f64.sin() / 2.0_f64.sqrt();
    assert!(
        (distance - expected).abs() < 1.0e-8,
        "mass-weighted distance = {distance}"
    );
}
