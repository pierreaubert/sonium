"""Independent LOBPCG comparison for cluster_sweep.rs. Run with one BLAS thread.

SciPy returns one eigenpair per starting-block column, so `width` is the
block width and only the three clustered fundamentals are reported,
mirroring Sonium's fixed num_eigenvalues=3 with block_padding=width-3."""

from time import perf_counter

import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded
from scipy.sparse import block_diag, diags
from scipy.sparse.linalg import LinearOperator, lobpcg


def starting_block(n, width):
    # Match Sonium's column-major draw order and xorshift64* initialization.
    mask = 2**64 - 1
    s = (0x853C49E6748FEA9B + 0x9E3779B97F4A7C15) & mask
    block = np.empty((n, width))
    for j in range(width):
        for i in range(n):
            s ^= s >> 12
            s ^= (s << 25) & mask
            s ^= s >> 27
            draw = (s * 0x2545F4914F6CDD1D) & mask
            block[i, j] = (draw >> 11) * 2**-53 - 0.5
    return block


def compare(n, gap, width):
    fundamental = 4 * np.sin(np.pi / (2*(n+1)))**2
    matrix = block_diag([diags([-1, 2+i*gap*fundamental, -1], [-1, 0, 1],
                               shape=(n,n)) for i in range(3)], format="csr")
    factor = cholesky_banded(np.vstack([np.full(n, 2.), -np.ones(n)]), lower=True)
    applications = 0

    def precondition(v):
        nonlocal applications
        columns = v.reshape(3*n, -1)
        applications += columns.shape[1]
        return np.vstack([cho_solve_banded((factor, True), part)
                          for part in np.split(columns, 3)]).reshape(v.shape)

    pre = LinearOperator(matrix.shape, matvec=precondition, matmat=precondition, dtype=float)
    x = starting_block(3*n, width)
    start = perf_counter()
    # SciPy uses an absolute residual. Require the same relative tolerance at
    # the smallest mode, and independently check every returned eigenpair.
    values, vectors = lobpcg(matrix, x, M=pre, tol=fundamental*1e-8,
                             largest=False, maxiter=250)
    seconds = perf_counter() - start
    for j, value in enumerate(values[:3]):
        residual = np.linalg.norm(matrix @ vectors[:,j] - value*vectors[:,j])
        exact = fundamental + j*gap*fundamental
        print(f"{gap},{width},{j},{value:e},{residual:e},{applications},{seconds}")
        if abs(value-exact) >= 1e-9 or residual >= 1e-8:
            raise ValueError(f"incorrect mode {j} at gap {gap} and width {width}")


if __name__ == "__main__":
    print("gap_in_fundamentals,width,mode,lambda,residual,preconditioner_columns,seconds")
    for gap in [0, 0.001, 0.1]:
        for width in [3, 6, 9]:
            compare(512, gap, width)
