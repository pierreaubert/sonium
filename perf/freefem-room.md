# FreeFEM room-acoustics comparison

The website’s FreeFEM table comes from [freefem-room.json](freefem-room.json).
It contains every measured repetition, complex receiver pressures, solver
diagnostics, CPU affinity and thread limits, commands, compiler and FreeFEM
versions, and source/binary hashes. Timings were measured on a Threadripper
PRO 3995WX with CPU budgets of one and four cores, with a warmup followed by
five measured repetitions per case. Other work was running on the host;
affinity kept this benchmark separate from the cylinder diagnostic run.

Both solvers use the identical Sonium-exported P1 tetrahedral mesh, wall
impedances, complex wavenumber and damping, source positions, and receiver
positions. The named room scenarios use **Gaussian monopoles** with sigma
0.1 m for this comparison. The comparison explicitly replaces directional
speaker patterns with isotropic sources, preserving amplitudes and crossover
phase. It does not benchmark the production point-load source model.

The Gaussian RHS uses FreeFEM’s four-point `qfV2` tetrahedral quadrature to
match Sonium’s degree-two source quadrature. Its negative imaginary forcing
matches Sonium’s time convention. See the [FreeFEM quadrature reference](https://doc.freefem.org/references/quadrature-formulae.html).

Sonium uses CPU recycled GMRES (GCRO-DR), with block Jacobi / shifted
Laplacian preconditioning. FreeFEM uses `solver=sparsesolver`, its complex
sparse direct path. These algorithms differ. Each measured run must meet
Sonium’s configured 1e-6 residual tolerance and a 1% complex-pressure L2
agreement limit. Publication independently recomputes the pressure error
relative to FreeFEM and rejects missing reference results, mismatched sample
indices, nonfinite values, and different meshes.

The table reports median **end-to-end wall time**. Sonium’s timer includes
meshing, assembly and solving. FreeFEM’s includes launching a fresh process,
reading the mesh, assembly, solving and writing CSVs. Each sample runs Sonium
first and FreeFEM second. FreeFEM’s accumulated `clock()` solve values are
retained as diagnostics; they are CPU times and are not used for speedup.
Speedup is FreeFEM wall time divided by Sonium wall time. A CPU budget limits
affinity and native thread pools; it does not imply parallel utilization by
every solver. These small cases do not establish large-problem scaling.

From `sonium/`, reproduce the complete measurement and publication with:

```bash
python3 scripts/freefem_benchmarks.py
python3 ../website/scripts/generate_perf_data.py --freefem-only
python3 ../website/scripts/generate_perf_data.py --freefem-only --check
npm --prefix ../website run build
```

Use `--cpu-set 8,9,10,11` to select a specific allowed CPU set, or `--cpus 1`
for serial measurements only. Work files and logs stay under
`target/freefem-benchmarks/`. Website regeneration reads the measured JSON
and does not run either solver.
