# CUDA2 shared execution contract

Base: committed main `eb672174f9812e6dba24d040e50a41312c30e277`.
P1 freezes the following private CUDA seam; it does not change generic backend
capabilities or make a host-staged fallback eligible for resident execution.

## Prepared control API

`CudaBackend::try_prepare_krylov_kernels() -> BackendResult<CudaKrylovKernels>`
compiles/loads once outside capture. No scratch device allocation is hidden in
this object. The object is stream-specific; foreign-stream submission fails
before mutation. Missing NVRTC is an explicit error, never a CPU fallback.

`try_krylov_check_norm<T: BufferElement>(&self, kernels: &CudaKrylovKernels,
norms: &CudaBuffer<T>, norm_index: usize, control: &mut CudaBuffer<i32>,
tolerance: f64, max_iterations: i32, complete_iteration: bool, stage: i32)
-> BackendResult<()>` accepts **f32/f64 norm magnitudes**, including real norms
of complex vectors. It never squares the norm. It does not implement a norm
reduction: producers must certify their scale/overflow policy separately.
Tolerance is the absolute threshold computed by the solver's stopping rule.

Caller allocates scalar and control buffers through `MemoryPool`. There are
four i32 entries (16 bytes):

| Entry | Meaning | Reset |
|---|---|---|
| 0 | status | 0 |
| 1 | completed iterations | 0 |
| 2 | first failure iteration | -1 |
| 3 | first failure stage | -1 |

Status: 0 running, 1 converged, 2 breakdown, 3 nonfinite, 4 iteration limit.
Only one thread mutates control in stream order. Every terminal state freezes
all four entries. Nonfinite/negative norms record first failure. A finite norm
at or below tolerance converges before testing the iteration limit. Count only
complete updates; initial residual observation uses `complete_iteration=false`.
Budget zero may admit an already converged initial guess, otherwise terminates
with zero iterations. The control kernel cannot make an unguarded update safe:
**all subsequent division/update kernels must check status before mutation**.
Vendor SpMV after termination may write isolated scratch only.

No allocations, host transfers, or synchronization occur in this launch.
Its preflight checks pending/injected errors without reading device storage.
Kernel handles must be loaded and all buffers initialized before capture.
No host callback belongs inside a resident captured iteration. Observe status
at a deliberate replay boundary; prompt cancellation/observers require a
compatible boundary or the existing solver path.

## Existing reduction/capture audit

Audit inspected actual committed-base source, after TokenSave discovery.
The graph indexes the outer main checkout, not these new task worktrees;
current worktree source is authoritative.

- Generic `try_multi_dot_with_mode_device_into` and strided defaults allocate
  host staging and upload. The device-output name is not a residency guarantee.
- CUDA fast pointer-array multi-dot allocates host vectors, builds/uploads a
  pointer table, and obtains mutable internal reduction workspace. Preparation
  and allocation behavior must be removed or explicitly warmed/audited before
  claiming an allocation-free prepared iteration.
- CUDA `try_multi_dot_strided_with_mode_device_into` currently selects a tiled
  path that stages its result through host for eligible shapes (see
  `cublas.rs`, `tiled_multidot_tiles` branch). It is not capture eligible in
  those shapes. Non-tiled device output alone is insufficient evidence for all
  sizes. Non-fast modes explicitly return HostFallback.
- Existing `try_capture_graph_checked` preserves capture cleanup on callback
  error and unwind. CUDA2 does not replace it or weaken failure recovery.
- Existing `CudaGraphReplay` does not own solver buffers. A prepared solver
  must retain every referenced allocation and handle for the entire replay
  lifetime and prohibit concurrent replay against mutable solver state. A
  graph handle alone does not certify that lifetime contract.

The new control helper reports only its actual explicit availability through
successful preparation. It does not advertise full device-resident PCG/GMRES
or upgrade generic reduction capability claims.

## Prepared solver invalidation boundary

Buffer addresses, dimensions, scalar/layout, stream, restart capacity, matrix
structure generation, numeric generation, and preconditioner generation must
match captured dependencies. RHS or initial-guess replacement requires reset
of control/scalars and a true initial residual. Value replacement must refresh
numeric/preconditioner state; structure or incompatible capacity/layout changes
rebuild analysis and captures. Failure cannot retain a prior successful status.
Failed refresh invalidates dependent numeric state before any later solve.

A reusable public execution owner belongs in the existing session, not a new
public session abstraction. Until concrete candidate tests certify ownership,
allocation and observation behavior, generic solver fallbacks remain required.

## Validation

GPU test `krylov_control_terminal_states_and_capture` covers f32/f64 norm
observation, norm offset, zero RHS, zero budget, last-iteration convergence,
NaN/Inf/negative norm, extreme finite magnitudes, immutable failures/convergence,
invalid parameters, and two graph replays after early convergence. Forced CUDA
requires a usable driver and may not silently skip. Runtime outcome is recorded
in `p1-validation.md`; compilation is not runtime evidence.

## Final capture and public selection contract

New prepared capture uses an unexposed private stream and validated raw kernel
pointer arguments. Replay/upload targets the original backend stream, preserving
operation ordering while excluding concurrent foreign submissions. Prepared owners
retain all buffers/functions and drop graphs first. The crate-private unsafe helper
states these obligations explicitly; it does not expose handles from prepared solves.
Callback failure, unwinding, foreign work and context-sync interference are tested;
failed local capture never returns a graph or silently poisons the original stream.

PCG captures only its custom phases; vendor SpMV remains outside capture.
Public CG selects nongraph device control because private replay adds no material
incremental gain. Ordinary GMRES has no graph state: per-index/masked graph variants
were measured and rejected, with only a cfg(test) reproduction retained.

Opaque graph/module/stream metadata follows existing driver-resource semantics,
reported separately from pooled explicit device scratch. No dummy allocation
pretends to reserve unknown metadata bytes. Requested periodic residual checks
retain the standard session path. Full public type/action/size limits and the
selected source revision are recorded in report.md/json.
