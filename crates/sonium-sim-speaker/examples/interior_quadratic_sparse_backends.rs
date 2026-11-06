//! Compare real sparse P2 factorizations with independent true-residual checks.

// Rust guideline compliant 2026-02-21

use num_complex::Complex64;
use serde_json::json;
use sonium_fem::{
    basis::PolynomialDegree,
    physics::acoustics::pressure::{AcousticsAssemblerExt, build_acoustics_assembler},
};
use sonium_sim_speaker::canonical_interior_mesh::{
    CanonicalInteriorMeshConfig, build_canonical_interior_meshes,
};
use sonium_sim_speaker_modeling::AcousticMedium;
use sonium_solvers::direct::SparseLuFactorization;
use sonium_speaker_contract::document::ProjectDocument;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err(
            "usage: interior_quadratic_sparse_backends PROJECT_JSON CONFIG_JSON FREQUENCY_HZ"
                .into(),
        );
    }
    let project = ProjectDocument::decode(&std::fs::read_to_string(&args[0])?)?;
    let config: CanonicalInteriorMeshConfig = serde_json::from_slice(&std::fs::read(&args[1])?)?;
    let frequency_hz: f64 = args[2].parse()?;
    if !frequency_hz.is_finite() || frequency_hz <= 0.0 {
        return Err("frequency must be finite and positive".into());
    }
    let meshes = build_canonical_interior_meshes(&project, config)?;
    let chamber = meshes.first().ok_or("empty chamber list")?;
    let mesh = &chamber.interior.mesh;
    if mesh.nodes.len() > 50000 || mesh.elements.len() > 250000 {
        return Err("sparse reference resource limit".into());
    }
    let medium = AcousticMedium::standard_air();
    let omega = std::f64::consts::TAU * frequency_hz;
    let started = std::time::Instant::now();
    let assembler = build_acoustics_assembler(
        mesh,
        if config.pressure_degree == 2 {
            PolynomialDegree::P2
        } else {
            PolynomialDegree::P1
        },
    );
    let matrix = assembler.assemble_helmholtz(
        Complex64::new(omega / medium.sound_speed_m_per_s, 0.0),
        &Default::default(),
    );
    let assembly_seconds = started.elapsed().as_secs_f64();
    let mut rhs_list = Vec::new();
    for source in &chamber.sources {
        let patch = chamber
            .interior
            .patch(source.patch)
            .ok_or("missing source patch")?;
        let mut weights = vec![0.0; mesh.nodes.len()];
        let mut area = 0.0;
        for &face in &patch.boundary_faces {
            let ids = &mesh.boundaries[face].nodes;
            let a = &mesh.nodes[ids[0]];
            let b = &mesh.nodes[ids[1]];
            let c = &mesh.nodes[ids[2]];
            let u = [b.x - a.x, b.y - a.y, b.z - a.z];
            let v = [c.x - a.x, c.y - a.y, c.z - a.z];
            let cross = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            let face_area = cross.iter().map(|v| v * v).sum::<f64>().sqrt() / 2.0;
            area += face_area;
            for &i in if config.pressure_degree == 2 {
                &ids[3..]
            } else {
                &ids[..]
            } {
                weights[i] += face_area / 3.0;
            }
        }
        rhs_list.push(
            weights
                .into_iter()
                .map(|w| Complex64::new(0.0, omega * medium.density_kg_per_m3 * w / area))
                .collect::<Vec<_>>(),
        );
    }
    if matrix.values.iter().any(|v| v.im != 0.0) {
        return Err(
            "real sparse benchmark requires an exactly real lossless Helmholtz matrix".into(),
        );
    }
    let real_matrix = sonium_solvers::sparse::CsrMatrix::try_from_raw_parts(
        matrix.num_rows,
        matrix.num_cols,
        matrix.row_ptrs.clone(),
        matrix.col_indices.clone(),
        matrix.values.iter().map(|v| v.re).collect(),
    )?;
    let mut results = Vec::new();
    let mut baseline_solutions: Option<Vec<Vec<Complex64>>> = None;
    for (name, method) in [
        ("real_supernodal_amd", 0),
        ("real_supernodal_colamd", 1),
        ("real_simplicial_amd", 2),
    ] {
        let started = std::time::Instant::now();
        let factors = match method {
            0 => {
                let symbolic = SparseLuFactorization::analyze_supernodal_with_column_perm(
                    &real_matrix,
                    sonium_solvers::direct::sparse_lu::amd::amd(&real_matrix),
                )?;
                SparseLuFactorization::factorize_supernodal_with_symbolic(
                    &real_matrix,
                    &symbolic,
                    1.0,
                )
            }
            1 => SparseLuFactorization::factorize_supernodal(&real_matrix),
            _ => SparseLuFactorization::factorize_with_preprocessing_and_column_perm(
                &real_matrix,
                1.0,
                false,
                sonium_solvers::direct::sparse_lu::amd::amd(&real_matrix),
            ),
        }?;
        let factor_seconds = started.elapsed().as_secs_f64();
        eprintln!(
            "{name}: factor {factor_seconds:.3} s, {} entries",
            factors.factor_nonzeros()
        );
        let started = std::time::Instant::now();
        let mut maximum_true_relative_residual = 0.0_f64;
        let mut maximum_corrections = 0;
        let mut solutions = Vec::new();
        for rhs in &rhs_list {
            let real_rhs: Vec<_> = rhs.iter().map(|r| r.im).collect();
            let solution = factors.solve_refined(&real_matrix, &real_rhs, 1e-11, 3)?;
            let state: Vec<_> = solution.x.iter().map(|&v| Complex64::new(0.0, v)).collect();
            let residual = matrix
                .matvec(&state)
                .iter()
                .zip(rhs)
                .map(|(a, b)| (a - b).norm_sqr())
                .sum::<f64>()
                .sqrt()
                / rhs.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt();
            if !residual.is_finite() || residual > 1e-8 {
                return Err(format!("{name} true residual failed: {residual:e}").into());
            }
            maximum_true_relative_residual = maximum_true_relative_residual.max(residual);
            maximum_corrections = maximum_corrections.max(solution.iterations);
            solutions.push(state);
        }
        let maximum_solution_relative_difference =
            baseline_solutions.as_ref().map_or(0.0, |reference| {
                reference
                    .iter()
                    .zip(&solutions)
                    .map(|(a, b)| {
                        a.iter()
                            .zip(b)
                            .map(|(a, b)| (a - b).norm())
                            .fold(0.0_f64, f64::max)
                            / a.iter().map(|a| a.norm()).fold(1e-30_f64, f64::max)
                    })
                    .fold(0.0_f64, f64::max)
            });
        if maximum_solution_relative_difference > 1e-8 {
            return Err("sparse backend fields disagree by more than 1e-8".into());
        }
        if baseline_solutions.is_none() {
            baseline_solutions = Some(solutions);
        }
        results.push(json!({"backend":name,"factor_seconds":factor_seconds,"all_rhs_solve_seconds":started.elapsed().as_secs_f64(),
            "factor_nonzeros":factors.factor_nonzeros(),"supernodes":factors.supernode_count(),
            "maximum_true_relative_residual":maximum_true_relative_residual,"maximum_corrections":maximum_corrections,"maximum_solution_relative_difference":maximum_solution_relative_difference}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"schema_version":1,"chamber_id":chamber.chamber_id,"geometry_fingerprint":chamber.interior.geometry_fingerprint,
        "config":config,"frequency_hz":frequency_hz,"pressure_dofs":mesh.nodes.len(),"tetrahedra":mesh.elements.len(),"helmholtz_nonzeros":matrix.nnz(),
        "source_count":rhs_list.len(),"assembly_seconds":assembly_seconds,"results":results,
        "scope":"Actual canonical exactly real affine P1/P2 cavity, solved in real arithmetic before multiplying the unit flow response by i; complete complex original-matrix residual check. Existing sparse LU backends with strict partial pivoting, unmodified matrix and true residual gates. One local timing comparison, not mesh convergence, pole or general throughput qualification."})
        )?
    );
    Ok(())
}
