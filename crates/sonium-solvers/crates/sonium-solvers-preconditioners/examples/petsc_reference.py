"""PETSc GAMG reference solves for the matrices exported by amg_refinement
and matched_preconditioner.

Usage: petsc_reference.py <matrix.mtx> [<matrix.mtx> ...]
Each matrix is solved with GMRES(30), rtol=1e-8 (atol=0), zero start, and
the manufactured RHS of the exporting example: sin pattern (load 0) for
<fixture>-<side>.mtx names, ones otherwise. Elasticity fixtures also get a
rigid-mode near-nullspace arm. Prints one CSV row per solve and exits 1 if
any solve fails its independently recomputed residual gate.
"""
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from petsc4py import PETSc
from scipy.io import mmread


def rigid_modes(side):
    """Two translations + in-plane rotation for the side x side nodal grid."""
    h = 1.0 / (side - 1)
    n = 2 * side * side
    modes = np.zeros((n, 3))
    for node in range(side * side):
        x, y = (node % side) * h, (node // side) * h
        modes[2 * node, 0] = 1.0
        modes[2 * node + 1, 1] = 1.0
        modes[2 * node, 2] = -y
        modes[2 * node + 1, 2] = x
    return modes


def solve(matrix, rhs, nullspace=None):
    a = PETSc.Mat().createAIJ(size=matrix.shape, csr=(matrix.indptr, matrix.indices, matrix.data))
    if nullspace is not None:
        ns = PETSc.NullSpace().create(constant=False, vectors=[
            PETSc.Vec().createWithArray(nullspace[:, k].copy()) for k in range(nullspace.shape[1])])
        a.setNearNullSpace(ns)
    ksp = PETSc.KSP().create()
    ksp.setOperators(a)
    ksp.setType("gmres")
    ksp.setGMRESRestart(30)
    ksp.getPC().setType("gamg")
    ksp.setTolerances(rtol=1e-8, atol=0.0, max_it=1500)
    # Stop on the true (unpreconditioned) residual, matching the gate the
    # Sonium examples apply to their own reported residuals.
    ksp.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
    ksp.setFromOptions()
    b = PETSc.Vec().createWithArray(rhs.copy())
    x = PETSc.Vec().createWithArray(np.zeros_like(rhs))
    start = perf_counter()
    ksp.setUp()
    setup = perf_counter() - start
    start = perf_counter()
    ksp.solve(b, x)
    elapsed = perf_counter() - start
    residual = np.linalg.norm(matrix @ x.getArray() - rhs) / np.linalg.norm(rhs)
    return ksp.getIterationNumber(), residual, setup, elapsed, ksp.converged


def main(paths):
    failures = 0
    print("fixture,side,arm,iterations,residual,converged,setup_s,solve_s")
    for path in paths:
        matrix = mmread(path).tocsr().astype(np.float64)
        stem = Path(path).stem
        dof = np.arange(1, matrix.shape[0] + 1)
        if "-" in stem:
            fixture, side = stem.rsplit("-", 1)
            rhs = matrix @ (np.sin(dof * 0.17) + 0.2)
        else:
            fixture, side = stem, ""
            rhs = np.ones(matrix.shape[0])
        arms = [("gamg", None)]
        if fixture == "elasticity":
            arms.append(("gamg+rigid", rigid_modes(int(side))))
        for arm, nullspace in arms:
            iterations, residual, setup, elapsed, converged = solve(matrix, rhs, nullspace)
            ok = converged and residual <= 1e-8
            failures += not ok
            print(f"{fixture},{side},{arm},{iterations},{residual:.3e},{ok},{setup:.4f},{elapsed:.4f}")
    if failures:
        print(f"summary: {failures} PETSc solves missed tolerance 1e-8", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
