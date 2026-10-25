# CUDA2 seed baseline and expanded corpus

Base production source: committed main `eb672174f9812e6dba24d040e50a41312c30e277`.
The P0 worker produced `p0-cuda-smoke.json` before its model-capacity error.
The coordinator preserved its source/artifacts and completed this handoff.
`baseline.json` summarizes the raw samples without changing them. Metadata,
source hashes, flags/environment, CPU topology, compiler/tool versions and GPU
identity are in `p0-environment.json`, collected outside the device-hiding sandbox.
Unset environment variables are null, not an assertion about effective thread placement.

## Reproduce

From the integration worktree:

```bash
mkdir -p target/tmp
TMPDIR="$PWD/target/tmp" cargo build --release --manifest-path perf/cuda2/p0-harness/Cargo.toml --features cuda --locked
flock /tmp/sonium-cuda2-gpu.lock perf/cuda2/p0-harness/target/release/cuda2-baseline cuda 1024 10 > perf/cuda2/p0-cuda-smoke.json
python3 perf/cuda2/p0-environment.py > perf/cuda2/p0-environment.json
```

CUDA runtime commands need execution outside the filesystem sandbox. Check GPU
processes before reserving a timing slot. CPU is selectable with `cpu` instead of
`cuda`; CPU numbers collected during other builds are diagnostic only.

Fixtures are deterministic, O(n) tridiagonal CSR, fixed modular solution sequence
`1 + ((17*i+23) mod 97)/97`, RHS constructed independently on host. Both use
f64, zero initial guess each solve, relative tolerance 1e-8, max_iterations 200.
PCG: screened 1D Poisson (diag3, offdiag-1), Jacobi. GMRES: nonsymmetric upper
coefficient -0.5, identity. No RNG. SHA256 of JSON fixture arrays accompanies rows.
Every first/warm solve checks returned convergence and independently recomputes
host CSR relative 2-norm residual and normwise infinity backward error after download.
The fixtures have nonzero RHS, so zero-denominator rules are not exercised here.

Cold upload/preparation, first solve (lazy allocation/JIT), ten warm resident solves
and final download are separately measured with synchronized host wall time.
These are baseline-only timings, not interleaved candidate comparisons. No performance
claim follows. Null metrics (refresh, peak allocation, launches, transfer counters,
uncertainty) were not measured by this initial driver. Application operators,
complex/f32 variants, restart/preconditioner variants, large sizes and profiling
remain pending. The small synthetic corpus cannot justify general dispatch.

## Historical correctness mismatches

`p0-historical-mismatches.json` preserves all six failure rows and the dirty-main
source artifact SHA256. It is historical evidence, not a fresh reproduction.
The old report is excluded from all speedup claims. Apparent GMRES runs beyond
500 iterations and PETSc residual conventions/preconditioner differences suggest
comparison-policy mismatches, but do not prove a root cause. Each remains unresolved
until reproduced with matched stopping rules and independent physical residuals.
No implementation error or successful fix is inferred from that dataset.

A separate benchmark correctness change makes block GMRES require `converged`,
checks the physical diagonal fixture residual before timing, and makes forced CUDA
backend absence fatal. This corrects missing validation, not those six root causes.

## Expanded evidence

The same executable/fixture construction also passed 10,000- and 50,000-row CUDA
runs (raw `p0-cuda-10000.json` and `p0-cuda-50000.json`), ten warm samples each.
GPU process query at entry was empty (`p0-expansion-processes.csv`). All six historical
comparisons have now been reproduced; see `p0-mismatch-analysis.md` for classifications
and remaining BiCGSTAB root-cause uncertainty. Earlier unresolved statements describe
the initial smoke handoff, and do not supersede this fresh evidence.

## Final corpus status

The seed driver remains deliberately small. The complete relevant CUDA2 corpus is
now evaluated in the task reports and report.json, including final public FEM
operators, repeated physical Helmholtz refresh, CPU cache/DRAM cases, dense packing,
BSR and precision comparisons. Initial pending statements above describe historical
seed scope, not outstanding implementation work. Current temporary storage follows
temp-policy.md and `$HOME/tmp`.
