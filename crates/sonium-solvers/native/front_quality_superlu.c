/* Matched complex128 SuperLU reference for the front_quality Rust example.
 * Build with cc -O2 front_quality_superlu.c $(pkg-config --cflags --libs superlu) -lm.
 * Pass a single exported .mtx per process to measure peak RSS independently. */
#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include "slu_zdefs.h"

static double microseconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}
static double complex scalar(doublecomplex v) { return v.r + I * v.i; }

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    FILE *input = fopen(argv[1], "r");
    if (!input) { perror(argv[1]); return 2; }
    int n, cols, count;
    char header[128];
    if (!fgets(header,sizeof header,input) ||
        strcmp(header,"%%MatrixMarket matrix coordinate complex general\n") != 0 ||
        fscanf(input,"%d%d%d",&n,&cols,&count) != 3 || n < 1 || n != cols || count < 1) return 2;
    int_t info, nnz = count;
    int_t *row, *col;
    doublecomplex *v;
    int_t *row_starts = calloc((size_t)n+1,sizeof(*row_starts));
    int_t *columns = calloc(count,sizeof(*columns));
    doublecomplex *values = calloc(count,sizeof(*values));
    if (!row_starts || !columns || !values) return 2;
    int previous = 0;
    for (int p = 0; p < count; ++p) {
        int r,c;
        if (fscanf(input,"%d%d%lf%lf",&r,&c,&values[p].r,&values[p].i) != 4 ||
            r < 1 || r > n || r < previous || c < 1 || c > n) return 2;
        previous = r;
        ++row_starts[r];
        columns[p] = c-1;
    }
    fclose(input);
    for (int j = 1; j <= n; ++j) row_starts[j] += row_starts[j-1];
    zCompRow_to_CompCol(n,n,nnz,values,columns,row_starts,&v,&row,&col);
    free(row_starts); free(columns); free(values);
    SuperMatrix a, ac, l, u;
    zCreate_CompCol_Matrix(&a, n, n, nnz, v, row, col, SLU_NC, SLU_Z, SLU_GE);
    superlu_options_t options;
    set_default_options(&options);
    options.ColPerm = NATURAL;
    options.SymmetricMode = YES; /* keep the supplied dissection ordering */
    options.Equil = NO;
    int *pc = int32Malloc(n), *pr = int32Malloc(n), *etree = int32Malloc(n);
    SuperLUStat_t stats;
    StatInit(&stats);
    double start = microseconds();
    get_perm_c(NATURAL, &a, pc);
    sp_preorder(&options, &a, pc, etree, &ac);
    double symbolic = microseconds() - start;
    for (int i = 0; i < n; ++i) {
        if (pc[i] != i) { fprintf(stderr, "vendor changed column order\n"); return 1; }
    }
    GlobalLU_t glu = {0};
    start = microseconds();
    zgstrf(&options, &ac, sp_ienv(2), sp_ienv(1), etree, NULL, 0, pc, pr, &l, &u, &glu, &stats, &info);
    double numeric = microseconds() - start;
    if (info) return 1;
    mem_usage_t memory;
    zQuerySpace(&l, &u, &memory);
    long long fill = (long long)((SCformat *)l.Store)->nnz + ((NCformat *)u.Store)->nnz - n;
    doublecomplex *x = calloc(n, sizeof(*x));
    double complex *b = calloc(n, sizeof(*b)), *ax = calloc(n, sizeof(*ax));
    double *den = calloc(n, sizeof(*den));
    if (!x || !b || !ax || !den) return 2;
    SuperMatrix rhs;
    zCreate_Dense_Matrix(&rhs, n, 1, x, n, SLU_DN, SLU_Z, SLU_GE);
    int failed = 0;
    for (int load = 1; load <= 4; ++load) {
        for (int i = 0; i < n; ++i) b[i] = ax[i] = 0;
        for (int j = 0; j < n; ++j) {
            double complex expected = sin((j+1)*load) + I*cos(j/3.0);
            for (int_t p = col[j]; p < col[j+1]; ++p) b[row[p]] += scalar(v[p]) * expected;
        }
        for (int i = 0; i < n; ++i) { x[i].r = creal(b[i]); x[i].i = cimag(b[i]); den[i] = cabs(b[i]); }
        int solve_info;
        start = microseconds();
        zgstrs(NOTRANS, &l, &u, pc, pr, &rhs, &stats, &solve_info);
        double solve = microseconds() - start;
        if (solve_info) return 1;
        for (int j = 0; j < n; ++j) for (int_t p = col[j]; p < col[j+1]; ++p) {
            ax[row[p]] += scalar(v[p]) * scalar(x[j]);
            den[row[p]] += cabs(scalar(v[p])) * cabs(scalar(x[j]));
        }
        double worst = 0;
        for (int i = 0; i < n; ++i) {
            double error = cabs(b[i]-ax[i]);
            if (den[i] > 0) error /= den[i];
            if (!isfinite(error)) return 1;
            worst = fmax(worst,error);
        }
        printf("%s,%d,%lld,%.0f,%.3f,%.3f,%.3f,%.6e\n",argv[1],load,fill,memory.for_lu,symbolic,numeric,solve,worst);
        failed |= worst > 1e-11;
    }
    Destroy_SuperMatrix_Store(&rhs);
    free(x); free(b); free(ax); free(den);
    Destroy_SuperNode_Matrix(&l); Destroy_CompCol_Matrix(&u);
    Destroy_CompCol_Permuted(&ac); Destroy_CompCol_Matrix(&a);
    SUPERLU_FREE(pc); SUPERLU_FREE(pr); SUPERLU_FREE(etree);
    StatFree(&stats);
    return failed;
}
