# Prepare and batch CUDA BEM operators with independent acoustic validation

Repeated H-matrix and MLFMM actions previously issued work per block or per RHS,
retained redundant coefficient orientations, and staged avoidable preparation
data. This change adds explicit packed native actions and public preparation
constructors, including genuine block RHS execution. Existing automatic method
selection and the CUDA dense resource ceiling are preserved.

Prepared pair evaluation shares expensive Helmholtz geometry work, frequency
sweeps reuse immutable geometry while refreshing numerical data, and guarded
near-field CSR preparation avoids an additional global dense matrix in its
validated domain. A prepared exterior constant-triangle field workspace tiles
far interactions and uses bounded absolute adaptive coefficients near panels,
including optional gradients and a resident solution handoff.

Independent checks also exposed numerical and runtime defects: incomplete capped
quadrature, omitted or duplicated MLFMM interactions, mismatched indirect-field
representations/interior signs, overly loose fixed sweep compression accuracy,
nonfinite zero-initialization recovery, and capture rejection occurring after
device work. The fixes preserve checked publication and add targeted regression
coverage, including continuing and replaying a legal capture after rejection.

Controlled component measurements and a four-source analytic sphere workflow
are recorded with exact scopes. The latter measures a combined legacy scalar
to packed block improvement of 34.67×, with every timed sample independently
certified and below the frozen 1% scattered-field error target. This is not the
incremental gain over the best packed scalar solver. The completed stronger
comparison finds block GMRES slower: 198.276→214.608 ms, speedup 0.92390×
[0.92292,0.92451], an 8.24% total regression with both arms physically certified.
Block-solver promotion is rejected in this regime. No universal accelerator or
preconditioner default is promoted.

Validation is in progress against the final integrated source. The final review
must attach terminal CPU/native CUDA/application/13-QA outcomes and reconcile
the full plan audit. New kernels have independent parity and representative
memory/race sanitizer evidence. Conditional wideband, directional/nested,
higher-order, QBX and scheduler studies retain explicit negative or restricted
outcomes; unavailable cuSOLVERDx tooling and contaminated timings remain labeled.

One default-parallel compute unit run hit SIGSEGV without a stack; the same
unchanged binary passed an earlier run and four debugger reruns. Its cause is
unresolved. Final native gates record serialized test-case scheduling while
retaining internal concurrency tests. [Failure and diagnostic evidence](b7-compute-parallel.md)
remain visible; these results do not establish default-parallel harness safety.

See [the integration report](report.md), [machine-readable results](results.json),
and [the full plan audit](b7-review-requirements.json) for reproduction, admission,
setup/memory accounting, physical-error limits and unresolved validation.
