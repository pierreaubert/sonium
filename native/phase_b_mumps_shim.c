#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <zmumps_c.h>

_Static_assert(sizeof(ZMUMPS_COMPLEX) == 2 * sizeof(double),
               "MUMPS complex values must contain two adjacent doubles");

typedef struct {
    ZMUMPS_STRUC_C solver;
    MUMPS_INT *rows;
    MUMPS_INT *columns;
    ZMUMPS_COMPLEX *values;
} PhaseBMumpsFactor;

static void release_factor(PhaseBMumpsFactor *factor, int initialized) {
    if (!factor) return;
    if (initialized) {
        factor->solver.job = -2;
        zmumps_c(&factor->solver);
    }
    free(factor->rows);
    free(factor->columns);
    free(factor->values);
    free(factor);
}

void *phase_b_mumps_factor(const size_t *row_ptrs, const size_t *col_indices,
                           const double *interleaved, size_t n, size_t nnz,
                           const char *ooc_dir, int *status) {
    if (!status) return NULL;
    *status = -100;
    if (!row_ptrs || !col_indices || !interleaved || !ooc_dir ||
        n == 0 || n > INT_MAX || nnz == 0 || nnz > INT_MAX ||
        row_ptrs[0] != 0 || row_ptrs[n] != nnz) return NULL;

    PhaseBMumpsFactor *factor = calloc(1, sizeof *factor);
    if (!factor) return NULL;
    factor->rows = malloc(nnz * sizeof *factor->rows);
    factor->columns = malloc(nnz * sizeof *factor->columns);
    factor->values = malloc(nnz * sizeof *factor->values);
    if (!factor->rows || !factor->columns || !factor->values) {
        release_factor(factor, 0);
        return NULL;
    }
    for (size_t row = 0; row < n; ++row) {
        if (row_ptrs[row] > row_ptrs[row + 1] || row_ptrs[row + 1] > nnz) {
            release_factor(factor, 0);
            return NULL;
        }
        for (size_t entry = row_ptrs[row]; entry < row_ptrs[row + 1]; ++entry) {
            if (col_indices[entry] >= n) {
                release_factor(factor, 0);
                return NULL;
            }
            factor->rows[entry] = (MUMPS_INT)(row + 1);
            factor->columns[entry] = (MUMPS_INT)(col_indices[entry] + 1);
            factor->values[entry].r = interleaved[2 * entry];
            factor->values[entry].i = interleaved[2 * entry + 1];
        }
    }

    ZMUMPS_STRUC_C *solver = &factor->solver;
    solver->sym = 0;
    solver->par = 1;
    solver->comm_fortran = -987654;
    solver->job = -1;
    zmumps_c(solver);
    if (solver->infog[0] < 0) {
        *status = solver->infog[0];
        release_factor(factor, 0);
        return NULL;
    }
    solver->icntl[0] = -1;
    solver->icntl[1] = -1;
    solver->icntl[2] = -1;
    solver->icntl[3] = 0;
    solver->icntl[21] = 1; /* ICNTL(22): out-of-core factorization. */
    if (snprintf(solver->ooc_tmpdir, sizeof solver->ooc_tmpdir, "%s", ooc_dir) >=
        (int)sizeof solver->ooc_tmpdir) {
        release_factor(factor, 1);
        return NULL;
    }
    solver->n = (MUMPS_INT)n;
    solver->nz = (MUMPS_INT)nnz;
    solver->irn = factor->rows;
    solver->jcn = factor->columns;
    solver->a = factor->values;
    solver->job = 4;
    zmumps_c(solver);
    *status = solver->infog[0];
    if (*status < 0) {
        release_factor(factor, 1);
        return NULL;
    }
    return factor;
}

int phase_b_mumps_solve(void *opaque, double *interleaved_rhs, size_t n) {
    PhaseBMumpsFactor *factor = opaque;
    if (!factor || !interleaved_rhs || n != (size_t)factor->solver.n) return -100;
    factor->solver.rhs = (ZMUMPS_COMPLEX *)interleaved_rhs;
    factor->solver.nrhs = 1;
    factor->solver.lrhs = (MUMPS_INT)n;
    factor->solver.job = 3;
    zmumps_c(&factor->solver);
    return factor->solver.infog[0];
}

void phase_b_mumps_free(void *opaque) {
    release_factor(opaque, 1);
}
