//! Restricted two-level nested row/column basis prototype on separated components.
//!
//! This is a bounded algebraic H2 experiment, not the production HCA mode and
//! not a directional H2 implementation. Construction uses direct panel blocks.
// Rust guideline compliant 2026-02-21
use num_complex::Complex64 as C;
use serde_json::json;
use sonium_bem::core::assembly::tbem::build_tbem_system_stabilized;
use sonium_bem::core::types::PhysicsParams;
use sonium_solvers::dense::DenseMatrix;
use sonium_solvers::direct::QrFactorization;
use std::time::Instant;
#[path = "cuda2_b2_support/mod.rs"]
#[allow(
    dead_code,
    reason = "the shared module also serves the complete native/compression study"
)]
mod support;
use support::{clusters, elapsed_ms, fixture, norm, probes, relative};

fn basis(a: &DenseMatrix<C>, tolerance: f64) -> Result<DenseMatrix<C>, String> {
    let qr = QrFactorization::factorize_pivoted(a).map_err(|e| e.to_string())?;
    let scale = norm(a.as_slice());
    let mut rank = qr.rank();
    for k in 0..=qr.rank() {
        let tail = (k..a.ncols())
            .flat_map(|i| (0..a.ncols()).map(move |j| (i, j)))
            .fold(0.0_f64, |s, (i, j)| s.hypot(qr.r()[(i, j)].norm()));
        if tail <= tolerance * scale {
            rank = k;
            break;
        }
    }
    Ok(DenseMatrix::from_fn(a.nrows(), rank, |i, j| qr.q()[(i, j)]))
}
struct Leaf {
    indices: Vec<usize>,
    basis: Option<DenseMatrix<C>>,
    transfer: DenseMatrix<C>,
}
struct NestedBasis {
    rank: usize,
    leaves: Vec<Leaf>,
    bytes: usize,
    nested_error: f64,
}
impl NestedBasis {
    fn new(parent: &DenseMatrix<C>, children: Vec<Vec<usize>>) -> Result<Self, String> {
        let mut covered = vec![false; parent.nrows()];
        let rank = parent.ncols();
        let mut leaves = Vec::new();
        let mut bytes = 0;
        let mut error = 0.0_f64;
        for indices in children {
            for &i in &indices {
                if i >= covered.len() || std::mem::replace(&mut covered[i], true) {
                    return Err("children do not partition the parent".into());
                }
            }
            let restriction =
                DenseMatrix::from_fn(indices.len(), rank, |i, j| parent[(indices[i], j)]);
            let (basis, transfer) = if indices.len() < rank {
                (None, restriction.clone())
            } else {
                let qr =
                    QrFactorization::factorize_pivoted(&restriction).map_err(|e| e.to_string())?;
                let r = qr.rank();
                let mut inverse = vec![0; rank];
                for (slot, &original) in qr.permutation().iter().enumerate() {
                    inverse[original] = slot;
                }
                (
                    Some(DenseMatrix::from_fn(indices.len(), r, |i, j| {
                        qr.q()[(i, j)]
                    })),
                    DenseMatrix::from_fn(r, rank, |i, j| qr.r()[(i, inverse[j])]),
                )
            };
            for i in 0..indices.len() {
                for j in 0..rank {
                    let reconstructed = if let Some(q) = &basis {
                        (0..q.ncols())
                            .map(|k| q[(i, k)] * transfer[(k, j)])
                            .sum::<C>()
                    } else {
                        transfer[(i, j)]
                    };
                    error = error.max((reconstructed - restriction[(i, j)]).norm());
                }
            }
            bytes += indices.len() * std::mem::size_of::<usize>()
                + transfer.as_slice().len() * 16
                + basis.as_ref().map_or(0, |q| q.as_slice().len() * 16);
            leaves.push(Leaf {
                indices,
                basis,
                transfer,
            });
        }
        if covered.iter().any(|&x| !x) {
            return Err("incomplete parent child partition".into());
        }
        Ok(Self {
            rank,
            leaves,
            bytes,
            nested_error: error,
        })
    }
    fn up(&self, x: &[C], conjugate: bool) -> Vec<C> {
        let mut root = vec![C::default(); self.rank];
        for leaf in &self.leaves {
            let local_rank = leaf.transfer.nrows();
            let mut local = vec![C::default(); local_rank];
            for (k, value) in local.iter_mut().enumerate() {
                for (i, &global) in leaf.indices.iter().enumerate() {
                    let q = leaf
                        .basis
                        .as_ref()
                        .map_or_else(|| C::new(f64::from(i == k), 0.), |q| q[(i, k)]);
                    *value += if conjugate { q.conj() } else { q } * x[global];
                }
            }
            for (k, value) in root.iter_mut().enumerate() {
                for (j, &p) in local.iter().enumerate() {
                    let t = leaf.transfer[(j, k)];
                    *value += if conjugate { t.conj() } else { t } * p;
                }
            }
        }
        root
    }
    fn down(&self, root: &[C], conjugate: bool, n: usize) -> Vec<C> {
        let mut y = vec![C::default(); n];
        for leaf in &self.leaves {
            let local = (0..leaf.transfer.nrows())
                .map(|i| {
                    root.iter()
                        .enumerate()
                        .map(|(j, &p)| {
                            let t = leaf.transfer[(i, j)];
                            let factor = if conjugate { t.conj() } else { t };
                            factor * p
                        })
                        .sum::<C>()
                })
                .collect::<Vec<_>>();
            for (i, &global) in leaf.indices.iter().enumerate() {
                y[global] = local
                    .iter()
                    .enumerate()
                    .map(|(j, &p)| {
                        let q = leaf
                            .basis
                            .as_ref()
                            .map_or_else(|| C::new(f64::from(i == j), 0.), |q| q[(i, j)]);
                        let factor = if conjugate { q.conj() } else { q };
                        factor * p
                    })
                    .sum();
            }
        }
        y
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let subdivision = args.first().map_or("2", String::as_str).parse::<usize>()?;
    let kd = args.get(1).map_or("10", String::as_str).parse::<f64>()?;
    if subdivision > 2 || !kd.is_finite() || kd <= 0. {
        return Err("prototype capped at two 320-panel components".into());
    }
    let (elements, nodes) = fixture(subdivision, "separated")?;
    let n = elements.len() / 2;
    let k = kd / 8.;
    let physics = PhysicsParams::new(k * 343. / (2. * std::f64::consts::PI), 343., 1.21, false);
    let c = clusters(&elements);
    let direct_started = Instant::now();
    let direct = build_tbem_system_stabilized(
        &elements,
        &nodes,
        &physics,
        PhysicsParams::optimal_formulation_sign(k),
        1.,
    )
    .matrix;
    let direct_setup_ms = elapsed_ms(direct_started);
    let start = Instant::now();
    let a = DenseMatrix::from_fn(n, n, |i, j| direct[(i, n + j)]);
    let transposed = DenseMatrix::from_fn(n, n, |i, j| a[(j, i)]);
    let u = basis(&a, 5e-6)?;
    let v = basis(&transposed, 5e-6)?;
    let coupling = DenseMatrix::from_fn(u.ncols(), v.ncols(), |i, j| {
        (0..n)
            .map(|r| {
                (0..n)
                    .map(|col| u[(r, i)].conj() * a[(r, col)] * v[(col, j)].conj())
                    .sum::<C>()
            })
            .sum::<C>()
    });
    let children = |start: usize| {
        c.iter()
            .map(|c| {
                c.element_indices
                    .iter()
                    .copied()
                    .filter(|&i| i >= start && i < start + n)
                    .map(|i| i - start)
                    .collect::<Vec<_>>()
            })
            .filter(|x| !x.is_empty())
            .collect::<Vec<_>>()
    };
    let row = NestedBasis::new(&u, children(0))?;
    let col = NestedBasis::new(&v, children(n))?;
    let setup = elapsed_ms(start);
    let apply = |x: &[C], kind: u8| {
        let (left, right) = if kind == 0 {
            (&row, &col)
        } else {
            (&col, &row)
        };
        let p = right.up(x, kind == 2);
        let q = (0..left.rank)
            .map(|i| {
                (0..right.rank)
                    .map(|j| {
                        let c = if kind == 0 {
                            coupling[(i, j)]
                        } else {
                            coupling[(j, i)]
                        };
                        let factor = if kind == 2 { c.conj() } else { c };
                        factor * p[j]
                    })
                    .sum::<C>()
            })
            .collect::<Vec<_>>();
        left.down(&q, kind == 2, n)
    };
    let mut checks = Vec::new();
    for (name, x) in probes(n) {
        for kind in 0..3 {
            let expected = (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| {
                            let z = if kind == 0 {
                                a[(i, j)]
                            } else if kind == 1 {
                                a[(j, i)]
                            } else {
                                a[(j, i)].conj()
                            };
                            z * x[j]
                        })
                        .sum::<C>()
                })
                .collect::<Vec<_>>();
            checks.push(json!({"probe":name,"orientation":(["forward","transpose","hermitian"][kind as usize]),"relative_error":relative(&expected,&apply(&x,kind))}));
        }
    }
    let mut frob = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let value = (0..u.ncols())
                .map(|r| {
                    (0..v.ncols())
                        .map(|s| u[(i, r)] * coupling[(r, s)] * v[(j, s)])
                        .sum::<C>()
                })
                .sum::<C>();
            frob = frob.hypot((a[(i, j)] - value).norm());
        }
    }
    let error = frob / norm(a.as_slice());
    let x = probes(n)[0].1.clone();
    let mut timings = Vec::new();
    let mut direct_timings = Vec::new();
    for round in 0..3 {
        for sample in 0..10 {
            for path in if (sample + round) % 2 == 0 {
                [0, 1]
            } else {
                [1, 0]
            } {
                let start = Instant::now();
                if path == 0 {
                    std::hint::black_box(a.matvec(&x));
                    direct_timings.push(elapsed_ms(start));
                } else {
                    std::hint::black_box(apply(&x, 0));
                    timings.push(elapsed_ms(start));
                }
            }
        }
    }
    // Left/right phase peeling is unitary and cannot change the algebraic rank
    // of one fixed block. Directional interpolation benefits require admissible
    // directional partitions and shared direction transfer, not just this phase.
    let peeled = DenseMatrix::from_fn(n, n, |i, j| {
        C::from_polar(1., k * elements[i].center[0])
            * a[(i, j)]
            * C::from_polar(1., -k * elements[n + j].center[0])
    });
    let peeled_rank = basis(&peeled, 5e-6)?.ncols();
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"schema":"sonium.cuda2-bem.nested-prototype/v1","geometry":"two separated unit icospheres, centers6apart","N":2*n,"cross_block_shape":[n,n],"kD":kd,"parent_cluster_diameter":2.,"cluster_surface_separation":4.,"parabolic_ratio_kD2_over_distance":k,"parabolic_eta1_admitted":k<=1.,"row_rank":row.rank,"column_rank":col.rank,"phase_peeled_row_rank":peeled_rank,"nested_row_error":row.nested_error,"nested_column_error":col.nested_error,"direct_cross_frobenius_error":error,"target":1e-5,"accuracy_pass":error<=1e-5&&checks.iter().all(|c|c["relative_error"].as_f64().unwrap()<=1e-3),"checks":checks,"direct_assembly_ms":direct_setup_ms,"basis_setup_ms":setup,"cold_total_setup_ms":direct_setup_ms+setup,"apply_ms":timings,"direct_apply_ms":direct_timings,"timing_eligibility":"diagnostic unless CPU reservation and source/binary provenance are recorded by runner","retained_nested_bytes":row.bytes+col.bytes+coupling.as_slice().len()*16,"dense_cross_bytes":n*n*16,"construction_dense_and_Q_lower_bound_bytes":direct.as_slice().len()*16+4*n*n*16,"peak_host_bytes":null,"peak_host_bytes_reason":"external process RSS required; final retained bytes are exact, construction lowerbound excludes QR work buffers","near_field":"not approximated or counted in the cross-block experiment","decision":"restricted prototype only; no directional or production H2 promotion","references":["https://arxiv.org/html/1510.07087v5#S2","https://arxiv.org/html/2310.00111v4#S3"]})
        )?
    );
    Ok(())
}
