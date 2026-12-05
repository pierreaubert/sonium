/*
 * petsc_reference.c — PETSc reference solver for benchmarking
 *
 * Usage:
 *   ./petsc_reference <matrix.mtx> [solver] [precond] [tol] [max_iter]
 *
 * solver:  gmres (default), fgmres, bicgstab, cg
 * precond: none (default), jacobi, ilu, ilut (requires SuperLU), amg
 * tol:     1e-6 (default)
 * max_iter: 500 (default)
 *
 * Single-rank diagnostics:
 *   ilu  -pc_factor_levels <k>
 *   ilut -mat_superlu_ilu_droptol <value> -mat_superlu_ilu_fillfactor <value>
 *   amg  -sonium_amg_diagnostics
 *
 * Factor metrics are null when the selected PETSc factor backend does not
 * expose them. The optional AMG profile uses PETSc's level-zero apply event.
 *
 * Output: JSON to stdout with timing and convergence info.
 *
 * Build:
 *   source $PETSC_DIR/$PETSC_ARCH/lib/petsc/conf/petscvariables
 *   mpicc -O2 -o petsc_reference petsc_reference.c $PETSC_CC_INCLUDES $PETSC_LIB
 *
 * Or use build_petsc.sh.
 */

static char help[] = "PETSc reference solver for sonium-solvers benchmarking.\n";

#include <petscksp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Minimal Matrix Market reader.
 * Handles: %%MatrixMarket matrix coordinate real general/symmetric
 * Returns 0 on success.
 */
static PetscErrorCode ReadMatrixMarket(const char *path, Mat *A, PetscInt *nrows_out, PetscInt *nnz_out) {
    FILE *f;
    char line[1024];
    PetscInt nrows, ncols, nnz;
    PetscInt is_symmetric = 0;

    PetscFunctionBeginUser;
    f = fopen(path, "r");
    if (!f) SETERRQ(PETSC_COMM_WORLD, PETSC_ERR_FILE_OPEN, "Cannot open %s", path);

    /* Read header */
    if (!fgets(line, sizeof(line), f)) SETERRQ(PETSC_COMM_WORLD, PETSC_ERR_FILE_READ, "Empty file");
    if (strstr(line, "symmetric")) is_symmetric = 1;

    /* Skip comments */
    while (fgets(line, sizeof(line), f)) {
        if (line[0] != '%') break;
    }

    /* Parse size line */
    if (sscanf(line, "%d %d %d", (int*)&nrows, (int*)&ncols, (int*)&nnz) != 3) {
        SETERRQ(PETSC_COMM_WORLD, PETSC_ERR_FILE_READ, "Cannot parse size line");
    }

    PetscCall(MatCreate(PETSC_COMM_WORLD, A));
    PetscCall(MatSetSizes(*A, PETSC_DECIDE, PETSC_DECIDE, nrows, ncols));
    PetscCall(MatSetFromOptions(*A));
    PetscCall(MatSetUp(*A));

    /* Read triplets (1-indexed in .mtx) */
    PetscInt total_nnz = 0;
    for (PetscInt k = 0; k < nnz; k++) {
        int i, j;
        double v;
        if (fscanf(f, "%d %d %lf", &i, &j, &v) != 3) {
            SETERRQ(PETSC_COMM_WORLD, PETSC_ERR_FILE_READ, "Cannot parse triplet %d", (int)k);
        }
        i--; j--;  /* Convert to 0-indexed */
        PetscCall(MatSetValue(*A, i, j, v, ADD_VALUES));
        total_nnz++;
        if (is_symmetric && i != j) {
            PetscCall(MatSetValue(*A, j, i, v, ADD_VALUES));
            total_nnz++;
        }
    }

    PetscCall(MatAssemblyBegin(*A, MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(*A, MAT_FINAL_ASSEMBLY));

    fclose(f);
    *nrows_out = nrows;
    *nnz_out = total_nnz;
    PetscFunctionReturn(PETSC_SUCCESS);
}

/* Linux process high-water RSS; zero means the metric is unavailable. */
static unsigned long long ProcessPeakRssKiB(void) {
#ifdef __linux__
    FILE *status = fopen("/proc/self/status", "r");
    char line[256];
    unsigned long long peak = 0;
    if (!status) return 0;
    while (fgets(line, sizeof(line), status)) {
        if (strncmp(line, "VmHWM:", 6) == 0) {
            (void)sscanf(line + 6, "%llu", &peak);
            break;
        }
    }
    fclose(status);
    return peak;
#else
    return 0;
#endif
}

int main(int argc, char **argv) {
    KSP        ksp;
    PC         pc;
    Mat        A;
    Vec        b, x, residual;
    PetscInt   nrows, nnz, its;
    PetscReal  rnorm, bnorm;
    PetscLogDouble t_setup_start, t_setup_end, t_solve_start, t_solve_end;
    PetscBool amg_diagnostics = PETSC_FALSE;

    const char *matrix_path;
    const char *solver_name  = "gmres";
    const char *precond_name = "none";
    double      tol          = 1e-6;
    int         max_iter     = 500;

    PetscFunctionBeginUser;
    PetscCall(PetscInitialize(&argc, &argv, NULL, help));

    /* Parse arguments */
    if (argc < 2) {
        PetscCall(PetscPrintf(PETSC_COMM_WORLD,
            "Usage: %s <matrix.mtx> [solver] [precond] [tol] [max_iter]\n", argv[0]));
        PetscCall(PetscFinalize());
        return 1;
    }
    matrix_path = argv[1];
    if (argc > 2) solver_name  = argv[2];
    if (argc > 3) precond_name = argv[3];
    if (argc > 4) tol          = atof(argv[4]);
    if (argc > 5) max_iter     = atoi(argv[5]);

    /* Read matrix */
    PetscCall(ReadMatrixMarket(matrix_path, &A, &nrows, &nnz));

    /* Create RHS = ones, initial guess = zeros */
    PetscCall(VecCreate(PETSC_COMM_WORLD, &b));
    PetscCall(VecSetSizes(b, PETSC_DECIDE, nrows));
    PetscCall(VecSetFromOptions(b));
    PetscCall(VecSet(b, 1.0));

    PetscCall(VecDuplicate(b, &x));
    PetscCall(VecSet(x, 0.0));
    PetscCall(VecDuplicate(b, &residual));

    /* Configure KSP */
    PetscCall(KSPCreate(PETSC_COMM_WORLD, &ksp));
    PetscCall(KSPSetOperators(ksp, A, A));

    /* Solver type */
    if      (strcmp(solver_name, "gmres")    == 0) PetscCall(KSPSetType(ksp, KSPGMRES));
    else if (strcmp(solver_name, "fgmres")   == 0) PetscCall(KSPSetType(ksp, KSPFGMRES));
    else if (strcmp(solver_name, "bicgstab") == 0) PetscCall(KSPSetType(ksp, KSPBCGS));
    else if (strcmp(solver_name, "cg")       == 0) PetscCall(KSPSetType(ksp, KSPCG));
    else {
        PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Unknown solver: %s\n", solver_name));
        PetscCall(PetscFinalize());
        return 1;
    }

    /* PETSC_DETERMINE is rejected for KSP tolerances by PETSc 3.19.  Keep
       the library defaults explicitly; PETSC_DEFAULT is portable across the
       supported PETSc 3.x releases. */
    PetscCall(KSPSetTolerances(ksp, tol, PETSC_DEFAULT, PETSC_DEFAULT, max_iter));
    /* PETSc's default left-preconditioned norm is not comparable with the
       true relative residual used by Sonium's benchmark gate. */
    PetscCall(KSPSetNormType(ksp, KSP_NORM_UNPRECONDITIONED));
    if (strcmp(solver_name, "gmres") == 0 || strcmp(solver_name, "fgmres") == 0) {
        PetscCall(KSPGMRESSetRestart(ksp, 30));
    }

    /* Preconditioner type */
    PetscCall(KSPGetPC(ksp, &pc));
    if      (strcmp(precond_name, "none")   == 0) PetscCall(PCSetType(pc, PCNONE));
    else if (strcmp(precond_name, "jacobi") == 0) PetscCall(PCSetType(pc, PCJACOBI));
    else if (strcmp(precond_name, "ilu")    == 0) {
        PetscInt levels = 0;
        PetscBool supplied;
        PetscCall(PCSetType(pc, PCILU));
        PetscCall(PetscOptionsGetInt(NULL, NULL, "-pc_factor_levels", &levels, &supplied));
        if (supplied) PetscCall(PCFactorSetLevels(pc, levels));
    }
    else if (strcmp(precond_name, "ilut") == 0) {
        /* Match Sonium's configured drop tolerance and fill factor. SuperLU
           controls total fill, whereas Sonium limits entries per row. */
        PetscCall(PCSetType(pc, PCILU));
        PetscCall(PCFactorSetMatSolverType(pc, MATSOLVERSUPERLU));
        /* The packaged SuperLU omits the optional MC64 row matcher. */
        PetscCall(PetscOptionsSetValue(NULL, "-mat_superlu_rowperm", "NOROWPERM"));
        /* Minimum degree on the A+A^T pattern retains the Poisson stencil
           coupling under threshold dropping. Numerical pivoting stays enabled. */
        PetscCall(PetscOptionsSetValue(NULL, "-mat_superlu_colperm", "MMD_AT_PLUS_A"));
        PetscBool supplied;
        PetscCall(PetscOptionsHasName(NULL, NULL, "-mat_superlu_ilu_droptol", &supplied));
        if (!supplied) PetscCall(PetscOptionsSetValue(NULL, "-mat_superlu_ilu_droptol", "1e-4"));
        PetscCall(PetscOptionsHasName(NULL, NULL, "-mat_superlu_ilu_fillfactor", &supplied));
        if (!supplied) PetscCall(PetscOptionsSetValue(NULL, "-mat_superlu_ilu_fillfactor", "10"));
    }
    else if (strcmp(precond_name, "amg")    == 0) {
        PetscCall(PCSetType(pc, PCGAMG));
        PetscCall(PetscOptionsHasName(NULL, NULL, "-sonium_amg_diagnostics", &amg_diagnostics));
        if (amg_diagnostics) {
            PetscCall(PetscLogDefaultBegin());
            PetscCall(PetscOptionsSetValue(NULL, "-pc_mg_log", NULL));
            PetscCall(PCSetFromOptions(pc));
        }
    }
    else {
        PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Unknown preconditioner: %s\n", precond_name));
        PetscCall(PetscFinalize());
        return 1;
    }

    /* Setup (preconditioner construction) */
    PetscCall(PetscTime(&t_setup_start));
    PetscCall(KSPSetUp(ksp));
    PetscCall(PetscTime(&t_setup_end));

    /* Solve */
    PetscCall(PetscTime(&t_solve_start));
    PetscCall(KSPSolve(ksp, b, x));
    PetscCall(PetscTime(&t_solve_end));

    /* Results */
    PetscCall(KSPGetIterationNumber(ksp, &its));
    PetscCall(MatMult(A, x, residual));
    PetscCall(VecAYPX(residual, -1.0, b));
    PetscCall(VecNorm(residual, NORM_2, &rnorm));
    PetscCall(VecNorm(b, NORM_2, &bnorm));
    rnorm = bnorm > 0.0 ? rnorm / bnorm : rnorm;

    KSPConvergedReason reason;
    PetscCall(KSPGetConvergedReason(ksp, &reason));

    double setup_ms = (t_setup_end - t_setup_start) * 1000.0;
    double solve_ms = (t_solve_end - t_solve_start) * 1000.0;
    unsigned long long peak_rss_kib = ProcessPeakRssKiB();
    char peak_rss_json[32];
    if (peak_rss_kib > 0) snprintf(peak_rss_json, sizeof(peak_rss_json), "%llu", peak_rss_kib);
    else strcpy(peak_rss_json, "null");

    char factor_nnz_json[32] = "null";
    char factor_bytes_json[32] = "null";
    if (strcmp(precond_name, "ilu") == 0 || strcmp(precond_name, "ilut") == 0) {
        Mat factor;
        MatInfo info;
        PetscCall(PCFactorGetMatrix(pc, &factor));
        PetscCall(MatGetInfo(factor, MAT_LOCAL, &info));
        if (info.nz_used > 0) snprintf(factor_nnz_json, sizeof(factor_nnz_json), "%.0f", (double)info.nz_used);
        if (info.memory > 0) snprintf(factor_bytes_json, sizeof(factor_bytes_json), "%.0f", (double)info.memory);
    }

    char amg_json[256] = "";
    if (amg_diagnostics) {
        PetscInt levels, sum_rows = 0;
        PetscLogEvent event = -1;
        PetscLogStage apply_stage = -1;
        PetscEventPerfInfo perf = {0};
        PetscLogDouble sum_nnz = 0;
        PetscCall(PCMGGetLevels(pc, &levels));
        for (PetscInt i = 0; i < levels; ++i) {
            KSP level_solver;
            Mat level_matrix;
            PetscInt level_rows;
            MatInfo info;
            if (i == 0) PetscCall(PCMGGetCoarseSolve(pc, &level_solver));
            else PetscCall(PCMGGetSmoother(pc, i, &level_solver));
            PetscCall(KSPGetOperators(level_solver, &level_matrix, NULL));
            PetscCall(MatGetSize(level_matrix, &level_rows, NULL));
            PetscCall(MatGetInfo(level_matrix, MAT_LOCAL, &info));
            sum_rows += level_rows;
            sum_nnz += info.nz_used;
        }
        PetscCall(PetscLogEventGetId("MGSmooth Level 0", &event));
        PetscCall(PetscLogStageGetId("MG Apply", &apply_stage));
        if (event >= 0 && apply_stage >= 0)
            PetscCall(PetscLogEventGetPerfInfo(apply_stage, event, &perf));
        PetscCheck(perf.count > 0, PETSC_COMM_WORLD, PETSC_ERR_SUP,
                   "PETSc did not record level-zero multigrid apply events");
        snprintf(amg_json, sizeof(amg_json),
                 ",\"amg_levels\":%d,\"grid_complexity\":%.8f,\"operator_complexity\":%.8f,"
                 "\"coarse_visits\":%d,\"coarse_ms\":%.6f",
                 (int)levels, (double)sum_rows / nrows, (double)sum_nnz / nnz,
                 (int)perf.count, 1000.0 * (double)perf.time);
    }

    /* JSON output */
    PetscCall(PetscPrintf(PETSC_COMM_WORLD,
        "{\"solver\":\"%s\",\"precond\":\"%s\",\"n\":%d,\"nnz\":%d,"
        "\"setup_ms\":%.3f,\"solve_ms\":%.3f,\"total_ms\":%.3f,"
        "\"iterations\":%d,\"residual\":%.6e,\"converged\":%s,"
        "\"cumulative_vm_hwm_kib\":%s,\"factor_nnz\":%s,\"factor_memory_bytes\":%s%s}\n",
        solver_name, precond_name, (int)nrows, (int)nnz,
        setup_ms, solve_ms, setup_ms + solve_ms,
        (int)its, (double)rnorm,
        reason > 0 && rnorm <= tol ? "true" : "false", peak_rss_json, factor_nnz_json, factor_bytes_json, amg_json));

    /* Cleanup */
    PetscCall(KSPDestroy(&ksp));
    PetscCall(VecDestroy(&residual));
    PetscCall(VecDestroy(&x));
    PetscCall(VecDestroy(&b));
    PetscCall(MatDestroy(&A));
    PetscCall(PetscFinalize());
    return 0;
}
