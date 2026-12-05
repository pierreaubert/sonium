"""PETSc 99,856-unknown 2D Poisson GMRES(30) ILU(k) / SuperLU-ILUT profiling companion.

Matches `examples/ilu_99k_profile.rs` (316x316 Dirichlet 5-point Poisson,
99,856 DOFs, 498,016 NNZ, RHS=ones, GMRES(30), true-residual stopping 1e-6).
Run with system python3 (petsc4py 3.19.6) and OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1.
"""
import sys
from time import perf_counter
import numpy as np
from scipy import sparse
from petsc4py import PETSc

SIDE = 316
TOL = 1e-6


def poisson_2d(side: int) -> sparse.csr_matrix:
    n = side * side
    rows, cols, vals = [], [], []
    for y in range(side):
        for x in range(side):
            r = y * side + x
            rows.append(r); cols.append(r); vals.append(4.0)
            if x > 0:
                rows.append(r); cols.append(r - 1); vals.append(-1.0)
            if x + 1 < side:
                rows.append(r); cols.append(r + 1); vals.append(-1.0)
            if y > 0:
                rows.append(r); cols.append(r - side); vals.append(-1.0)
            if y + 1 < side:
                rows.append(r); cols.append(r + side); vals.append(-1.0)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)


def run_arm(name: str, csr: sparse.csr_matrix, rhs: np.ndarray, opts: dict):
    a = PETSc.Mat().createAIJ(size=csr.shape, csr=(csr.indptr, csr.indices, csr.data))
    ksp = PETSc.KSP().create()
    ksp.setOperators(a)
    ksp.setType("gmres")
    ksp.setGMRESRestart(30)
    ksp.setTolerances(rtol=TOL, atol=0.0, max_it=2500)
    ksp.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
    pc = ksp.getPC()
    pc.setType("ilu")

    prefix = f"{name}_"
    ksp.setOptionsPrefix(prefix)
    pdb = PETSc.Options()
    for k, v in opts.items():
        pdb[f"{prefix}{k}"] = v
    ksp.setFromOptions()

    b = PETSc.Vec().createWithArray(rhs.copy())
    x = PETSc.Vec().createWithArray(np.zeros_like(rhs))

    t0 = perf_counter()
    ksp.setUp()
    setup_ms = (perf_counter() - t0) * 1e3

    factor_mat = pc.getFactorMatrix()
    info = factor_mat.getInfo(PETSc.Mat.InfoType.LOCAL)
    factor_nnz = int(info["nz_used"])

    t0 = perf_counter()
    ksp.solve(b, x)
    solve_ms = (perf_counter() - t0) * 1e3

    sol = x.getArray()
    res = float(np.linalg.norm(csr @ sol - rhs) / np.linalg.norm(rhs))
    iters = ksp.getIterationNumber()
    ok = ksp.converged and res <= TOL

    # Isolated micro-timings of MatMult and PCApply on the same matrix/factor
    # to attribute PETSc's solve wall time cleanly without log-stage overhead.
    reps = max(20, min(iters, 200))
    tmp = b.duplicate()
    t0 = perf_counter()
    for _ in range(reps):
        a.mult(b, tmp)
    per_matvec_ms = (perf_counter() - t0) * 1e3 / reps
    t0 = perf_counter()
    for _ in range(reps):
        pc.apply(b, tmp)
    per_pc_ms = (perf_counter() - t0) * 1e3 / reps

    est_matvec_ms = per_matvec_ms * iters
    est_precond_ms = per_pc_ms * iters
    est_ortho_other_ms = max(0.0, solve_ms - est_matvec_ms - est_precond_ms)
    print(
        f"petsc,{name},{csr.shape[0]},{csr.nnz},{factor_nnz},{iters},{iters},"
        f"{setup_ms:.3f},{solve_ms:.3f},{setup_ms + solve_ms:.3f},"
        f"{est_matvec_ms:.3f},{est_precond_ms:.3f},nan,{est_ortho_other_ms:.3f},{res:.3e}"
    )
    if not ok:
        print(f"FAILED: {name} converged={ksp.converged} res={res:e}", file=sys.stderr)
        sys.exit(1)


def main():
    csr = poisson_2d(SIDE)
    rhs = np.ones(csr.shape[0], dtype=np.float64)
    print("engine,arm,n,matrix_nnz,factor_nnz,iterations,matvecs,setup_ms,solve_ms,total_ms,matvec_ms,precond_ms,ortho_ms,other_ms,true_residual")
    run_arm("ilu0", csr, rhs, {"pc_factor_levels": 0})
    run_arm("ilu2", csr, rhs, {"pc_factor_levels": 2})
    run_arm("ilu5", csr, rhs, {"pc_factor_levels": 5})
    run_arm("ilu8", csr, rhs, {"pc_factor_levels": 8})


if __name__ == "__main__":
    main()
