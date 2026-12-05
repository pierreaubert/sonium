"""Compare PyAMG's Notay pairwise V-cycle with amg_refinement at matched complexity.

Pass the exported matrix directory and the Sonium CSV. All RHS use zero starts.
"""
import csv
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from pyamg import pairwise_solver
from scipy.io import mmread
from scipy.sparse.linalg import gmres


def runs(matrix, matchings, theta):
    start = perf_counter()
    ml = pairwise_solver(matrix, aggregate=("pairwise", {"matchings": matchings,
                         "norm": "min", "theta": theta}), coarse_solver="splu", max_coarse=50)
    pc = ml.aspreconditioner(cycle="V")
    setup = perf_counter()-start
    matrix_bytes = sum(sum(v.nbytes for v in (a.data, a.indices, a.indptr))
                       for a in (level.A for level in ml.levels))
    dof = np.arange(1, matrix.shape[0]+1)
    for load in range(4):
        rhs = matrix @ (np.sin(dof*(load+1)*0.17)+0.2)
        norms = []
        start = perf_counter()
        x, status = gmres(matrix, rhs, M=pc, restart=30, maxiter=50, rtol=1e-8,
                          atol=0, callback=norms.append, callback_type="pr_norm")
        seconds = perf_counter()-start
        residual = np.linalg.norm(matrix@x-rhs)/np.linalg.norm(rhs)
        yield (ml.operator_complexity(), matrix_bytes, setup, load, len(norms),
               residual, seconds, status == 0 and residual <= 1e-8)


def main(directory, sonium_csv):
    unverified = 0
    unmatched = 0
    with open(sonium_csv) as source:
        native = list(csv.DictReader(source))
    print("fixture,side,matchings,theta,operator_complexity,operator_bytes,setup_s,rhs,"
          "iterations,residual,solve_s,verified,sonium_strength,complexity_difference")
    for path in sorted(Path(directory).glob("*.mtx")):
        fixture, side = path.stem.split("-")
        candidates = [r for r in native if r["fixture"] == fixture and r["side"] == side]
        if not candidates:
            raise ValueError(f"Missing Sonium results for {path.stem}")
        matrix = mmread(path).tocsr()
        for m in [1, 2, 3]:
            for theta in [0.1, 0.25, 0.5]:
                for oc, size, setup, load, iters, res, elapsed, ok in runs(matrix,m,theta):
                    peers = [r for r in candidates if int(r["rhs"]) == load and
                             float(r["residual"]) <= 1e-8]
                    nearest = min(peers, key=lambda r: abs(float(r["operator_complexity"])-oc),
                                  default=None)
                    delta = abs(float(nearest["operator_complexity"])/oc-1) if nearest else np.inf
                    # Declare a match only when achieved A-hierarchy complexity is within 5%.
                    strength = nearest["strength"] if ok and delta <= 0.05 else ""
                    unverified += not ok
                    unmatched += nearest is None or delta > 0.05
                    print(f"{fixture},{side},{m},{theta},{oc},{size},{setup},{load},{iters},"
                          f"{res},{elapsed},{ok},{strength},{delta}")
    print(f"summary: {unverified} unverified rows, {unmatched} rows without a "
          "complexity-matched converged Sonium peer", file=sys.stderr)
    if unverified:
        sys.exit(1)


if __name__ == "__main__":
    main(*sys.argv[1:])
