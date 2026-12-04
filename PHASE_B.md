# Phase B implementation and acceptance record

Source plan: `reviews/muse-20261031.md` §6 Phase B (B1–B6) in the parent
`all_of_sonium` checkout. Phase A outcomes already in the original base commit
(checked `try_tabulate`, connectivity-fingerprint topology cache in
H1, PCG true-residual certification, GMRES candidate fix) are built
on, not re-done. This record began on branch `phase-b` at base
`44e1531d`; the changes are now on `main`.

## Acceptance status (2026-12-04 follow-up)

| Item | Current acceptance state |
|---|---|
| B1 | 105,456-tet H(curl) assembly slope 1.04 over the acceptance sizes; Maxwell cavity MMS passes in release (L2 0.592208 → 0.314509 under refinement). |
| B2 | A clean-commit 20,102-panel × 24-frequency speaker sweep completed with the residual gate passed; 1,984-panel dense/compressed receiver parity passed at 1.953e-7 relative error. It took 9,449.36 s and reached 6,450,736 KiB process VmHWM; host-sharing limits its timing claim. |
| B3 | On integrated revision `24d16116`, cold operator and preconditioner setup took 7.884% of wall time on the 20-step product search and at most 8.262% on the 20,102-panel × 24-frequency sweep. Both met the 15% target. All 456 complex receiver pressures matched the independent integrated reference within 2.45e-7 relative error. [Integrated acceptance rerun](#integrated-acceptance-rerun) |
| B4 | Clean seven-sample assembled FEM CPU/GPU comparisons at 110,592 and 1,000,000 DOFs publish end-to-end ratios of 1.223 and 0.939 with conservative intervals, transfers, true residuals, and typed host setup. The compressed BEM CUDA session refreshes frequency-dependent factors while retaining Krylov storage. Seven matched two-frequency 20,102-panel speaker CPU/CUDA pairs passed receiver parity at 2.639e-8 maximum error and host residuals below 1e-7; the paired median CUDA/CPU wall ratio was 0.804 (range 0.796–0.828), with 5.83 GB peak CUDA allocation and 11.46 GB host-to-device traffic per CUDA arm. A clean 2,582-panel typed-driver test passed pressure, radiation-matrix, and impedance parity. Two clean 20,102-panel × 24-frequency CUDA sweeps passed; the telemetry rerun took 1,850.803 s, used 15,832,332 KiB process VmHWM and 5.925 GB peak CUDA allocation, and transferred 137.635 GB host-to-device. Its setup share was 82.82%. Clean 100,000-panel physical Tri3 CPU MLFMM solves at 400 Hz completed in 179.243 s with 30,938,612 KiB process VmHWM on the Threadripper PRO 3995WX (16 workers) and 383.864 s with 30,473,724 KiB on the i9-9900K (8 workers), after compacting redundant interlevel transfers. A 10,000-panel packed CUDA solve passed at 400 Hz with 966,726,951 live device bytes. At 600 Hz a mixed-storage solve passed the independent host f64 residual at 4.062e-8 after one host defect correction. The matched 100,000-panel 600 Hz sphere passed with 7.650e-7 CPU/GPU relative pressure error and 1.879e-7 independent host f64 residual. CPU wall was 117.911 s and hybrid CUDA wall was 190.781 s, a single-pair GPU/CPU ratio of 1.618 including setup, transfers and host defect correction. See the [physical BEM comparison](perf/phase-b-gpu-bem-2026-11-14.md#100000-panel-matched-cpu-and-hybrid-cuda-solve-2026-12-04). |
| B5 | Clean seven-repeat direct/iterative decks cover two CPU classes: Threadripper PRO 3995WX (16 Rayon workers) and i9-9900K (8 workers), with intervals, residuals, and memory. A 10,000-panel H-matrix matvec probe gained 2.79× throughput at 64 workers; the full production-`Auto` MLFMM solve gained 1.66× at 32 workers with ≤3.511e-13 pressure difference. A clean local seven-repeat PETSc deck passed five equal-error AMG comparisons at 97,336–99,856 unknowns across GMRES, FGMRES, CG, and three matrix families, with peak memory per arm; clean 1,000,000-unknown CG+AMG and FGMRES+AMG comparisons also passed. A seven-repeat 99,856-unknown GMRES Poisson deck passed the same true-residual gate on both engines for ILU and ILUT. PETSc ILUT used SuperLU threshold factorization. See the [ILU/ILUT measurements](perf/phase-b-petsc-2026-11-14.md#ilu-and-ilut-on-the-99856-unknown-poisson-system-2026-12-04). |
| B6 | On the integrated revision the 20-iteration product preview evaluated 25 candidates in 4.88–7.62 s each and selected the same saved model as the direct run. All seven reference frequencies were solved on its exterior. Six bands met the far-field limit and five met both 2% limits. At 8 kHz the final far-field change was 3.49%. At 16 kHz it was 1.66%, with 85.14% maximum adjacent product-observable change. The broadband gate rejected the candidate. |

The B6 ladders recorded before the independent candidate exterior was added
are cavity-boundary diagnostics. Their exterior omits the saved candidate's
wider baffle and cone profiles. Original measurements remain below for
reproduction. The candidate-exterior results appear in the [December measurement](#reference-on-the-saved-candidate-exterior).

The historical cavity-boundary follow-up below has clean physical ladder results at
200, 500, 1,000, and 2,000 Hz. Clean 4 kHz sparse-LU ladders solved. Their
final far-field changes were 28.23% on the initial ladder, 7.64% on a finer
three-level ladder, 33.46% on a four-level ladder, and 1.842% after adding a
148,590-node fifth level. The fifth level meets the named 2% far-field
last-step limit, but its adjacent maximum product-observable change is 6.283%
and the full-ladder maximum is 107.087%. The seven-frequency B6 gate remains
open. Clean three-level 8 and 16 kHz physical ladders now solve with residuals
below `1e-10`, but their final far-field changes are 13.742% and 31.421%,
respectively, above the 2% limit.

A clean 20,102-panel, 24-frequency CPU operator probe on `spin.local` measured
75.538% of wall in operator and preconditioner setup, as a lower bound. All
24 compressed true residuals passed. This historical fresh-build path exceeds the B3 setup target. The signed-source record is in
`perf/phase-b-spin-b3-2026-11-15.md`.

The B5 equal-error PETSc deck now also passes on the i9-9900K second CPU
class: five 100k AMG comparisons and one one-million-unknown FGMRES+AMG
comparison, each with seven samples per arm. The matched results and raw
hashes are in `perf/phase-b-spin-petsc-2026-11-15.md`.

The current performance records and their concurrency limits are in
`perf/phase-b-scaling-2026-10-31.md`.

## B1 — FEM assembly de-quadraticized (done)

- `FunctionSpace::local_to_global_all` bulk DOF-map API (default folds
  the per-element map); H(curl) and H(div) override it with a single
  `MeshTopology::build` per mesh via topology-parameterized cores.
  Per-element `local_to_global` keeps its old contract for
  single-element queries. This preserves Phase A's H1
  fingerprint-cache design instead of replacing its key.
- Generic assembly (`assemble_bilinear`, per-element and linear
  variants, `ElementScatter::{build,assemble_into}`) consumes bulk
  maps once per assembly; region assembly keeps the single-element
  entry points.
- Single tabulation per quadrature point when test and trial are the
  same space object (pointer equality); quadrature cache now hands
  out `Arc<QuadratureRule>` instead of a mutex-guarded clone per
  element.
- `ElementScatter::build` is two-pass CSR (count with duplicates →
  fill → per-row sort/dedup → in-place compaction), replacing the
  global (row, col) pair sort.
- Piola maps hoisted out of the per-component loops in H(curl)
  2-D/3-D tabulation (map + singularity check once per basis
  function).
- H(div) tabulation: full `validate()` per quadrature point replaced
  by cheap per-element typed checks (same pattern Phase A applied to
  H(curl)); 2-D edge signs are computed locally (the topology's
  `(min, max, sign)` rule), so 2-D H(div) tabulation builds no
  topology. 3-D face signs still need the topology: they are defined
  against the first-occurrence face normal in `MeshTopology`, which
  is not locally replicable. Removing that needs a canonical
  (order-independent) face normal in the mesher — Phase A surface,
  deliberately untouched here. The opt-in `PreparedHdivSpace`
  (`HdivSpace::prepared(mesh)`, same binding contract as
  `ElementScatter`) closes the gap for assembly callers: one
  topology build per mesh, bit-identical tabulations verified
  against the plain space on tet/hex at RT0/RT1. Plain
  `HdivSpace` 3-D tabulation still builds per point when used
  unprepared.
- Evidence: `crates/sonium-fem/tests/phase_b_bulk_dof_maps.rs`
  (bulk == per-element for all orders/families; scatter CSR ==
  triplet CSR). Scaling probe
  `crates/sonium-fem/examples/phase_b_hcurl_scaling.rs` (release):
  bulk-map log-log slope 0.99 vs legacy per-element slope 2.18 over
  384→24,576 tets; legacy map loop at 3,072 tets took 18.3 s vs
  0.016 s bulk. `cargo test -p sonium-fem --lib`: 2110 passed.
- **Remaining-parts follow-up (2026-10-31, post-merge):** the 3-D
  topology dependency is closed. `MeshTopology` now defines the
  canonical face normal by ascending-node traversal
  (`canonical_face_sign(nodes, local_face_nodes)` in
  `sonium-mesher`), an order-independent rule any element can
  replicate locally; the previous first-occurrence convention
  differs only by a per-face ±1 relabeling, so assembled operators
  are gauge-equivalent. Plain `HdivSpace` 3-D tabulation computes
  face signs locally and builds no topology (sole exception: RT1
  hexahedron face axes still read the stored global face ordering,
  built on demand in the unprepared path). Test:
  `face_signs_are_locally_replicable_from_sorted_nodes`
  (tet/hex), plus the full `sonium-fem --lib` (2111) and
  `sonium-mesher --lib` (219) suites.
- **API redesign (same follow-up):** `FunctionSpace` gained
  `num_components_for_mesh(&mesh)` (default: `num_components()`).
  The dimension-agnostic H(curl)/H(div) spaces override it to
  return `mesh.dimension`, matching their tabulation width; the
  ambient `num_components() == 3` contract is unchanged, so the
  redesign is additive. Generic striding consumers in
  boundary/fluid code are all `VectorH1Space`-typed and needed no
  migration. Test:
  `num_components_for_mesh_matches_tabulation_width` (2-D/3-D,
  tabulation `spatial_dim` and value layout).

## B2 — Compressed BEM by default + cross-frequency reuse (done, gaps noted)

- `AssemblyMethod::Auto` now resolves dense <1,280 DOFs (existing
  measured limit kept over the audit's rounded 1,000) → H-matrix →
  MLFMM at `AUTO_MLFMM_DOF_LIMIT = 5120`. Crossover measured with
  `crates/sonium-bem/examples/phase_b_auto_crossover.rs` (rigid
  sphere, kD=10, GMRES 1e-6, release, 2026-10-31): 1,280 DOFs at
  parity (26.0 s H vs 25.7 s MLFMM, rel L2 1.1e-6); at 5,120 DOFs
  H-matrix was killed at 237 GiB RSS without finishing while MLFMM
  completed in 6.5 min at 10.7 GiB. **Finding:** H-matrix memory at
  5,120 DOFs/kD=10 is itself a defect-class behavior (ACA storage
  far beyond the 419 MB dense operator); recorded here, not fixed
  in B2.
- `BemSolver::default()` is now the `Gmres + Auto` pairing (the
  former `scalable_single_node` opt-in), so dense TBEM is
  unreachable by default at/above 1,280 DOFs. Both halves moved
  together because `Direct` on compressed operators is
  `NotImplemented`. Five tests that implicitly relied on the old
  default now pin `Direct`/`Tbem` explicitly (intent preserved).
- Frequency sweep reuse: H-matrix/SLFMM already reused geometric
  clusters; MLFMM now reuses one cluster tree per sweep (built at
  the minimum wavenumber — a conservative near-field superset at
  higher k — with expansion parameters refreshed per frequency via
  `refresh_cluster_expansion_parameters`), gated to max/min
  frequency ratio ≤ 8. ACA factor *values* are still recomputed per
  frequency (they are k-dependent kernel samples; the reused part
  is the tree/pattern, per the audit wording).
- Wasm: single honest dense cap. `max_dense_bem_elements(limit)`
  derives the largest dense element count fitting the workspace
  budget (2,340 at 256 MiB, vs the previously advertised 10,000
  whose dense operator alone is 1.6 GB); dense requests above it
  are rejected early with the actionable FMM alternative. FMM
  admission remains byte-budget governed.
- Evidence: `sonium-bem --lib` 564 passed + integration suites;
  `sonium-roomsim --lib` 85; `sonium-sim-room --lib` 331;
  `sonium-audio --lib` 1144; `sonium-sim-speaker` release spot
  tests pass (full debug suite SIGKILLed under parallel resource
  contention — two named heavy tests pass single-threaded release
  in 138 s; speaker sim does not use the changed BEM default).
- **Remaining B2 gap:** the acceptance-scale run (20k panels × 24
  frequencies, published time/memory vs dense at 2k) was not
  executed; at the measured 5,120-DOF MLFMM rate it is a
  multi-hour campaign. The policy and reuse machinery it would
  exercise are in place and unit-verified at small scale.
- **Remaining-parts follow-up (2026-10-31, post-merge): the
  237 GiB H-matrix defect is fixed at the root.** The blow-up was
  not in ACA at all: per-phase RSS instrumentation
  (`examples/phase_b_hmatrix_memory.rs`) showed H-matrix build +
  200 matvecs at 1,280 DOFs using 33 MB, while
  `build_tbem_system_stabilized` — invoked for the RHS inside
  every H-matrix solve — jumped to 8.6 GiB. Its parallel assembly
  folded full dense `TbemSystem` accumulators through rayon's
  `fold`/`reduce`, allocating one dense N×N system per task split
  (~330 live at 1,280 DOFs; >48 GiB cgroup-OOM at 5,120). All
  three sites (scalar, SIMD, Metal stabilized builders in
  `tbem.rs`) now evaluate rows independently (`filter_map`) and
  scatter once into a single system. Measured after the fix:
  TBEM build at 1,280 DOFs 5.94 s/8.6 GiB → 0.21 s/0.085 GiB;
  crossover at 5,120 DOFs completes (H 328 s vs MLFMM 325 s,
  rel L2 7.0e-7, whole-process peak 11.1 GiB — timings under
  shared-machine contention, completion and memory are the
  quotable parts); at 20,480 DOFs H completes in 169 s vs MLFMM
  1,222 s (rel L2 1.4e-6, whole-process peak 82.8 GiB across both
  legs; timing again contention-affected and inconsistent with
  the 5,120 H leg, so no crossover constant was moved on this
  evidence — `AUTO_MLFMM_DOF_LIMIT = 5120` stands, now as a
  performance choice rather than an OOM guard). Regression test:
  `parallel_stabilized_build_matches_row_evaluation` (320-panel
  parallel build vs independent row evaluation, entry-exact).
  At that follow-up the 20k×24 acceptance sweep remained unexecuted;
  its OOM blocker was gone.
- **2026-11-14 acceptance follow-up:** the 20,102-panel two-way
  speaker sweep completed 24 frequencies from 200–800 Hz with the
  1e-6 residual gate passed, in 9,811.272 s at 16 Rayon threads.
  Process VmHWM was 6,466,300 KiB. On 1,984 panels at three
  matched frequencies, dense/compressed receiver-field error was
  1.953e-7 (limit 1e-6). The run was launched from a dirty
  worktree and shared the host with other probes; it establishes
  completion, parity, and a diagnostic time/memory record. A
  clean-commit rerun is needed for B5 publication and to time B3
  setup on the full B2 sweep.
- **2026-11-14 clean-commit acceptance rerun:** the same 20,102-panel
  24-frequency sweep completed from clean revision `06eba344` with
  `accepted=true`, a passed 1e-6 residual gate, and 1.953e-7
  maximum relative receiver-field error against dense on 1,984
  panels. Full-sweep wall time was 9,449.358 s at 16 Rayon threads;
  process VmHWM was 6,450,736 KiB. Source provenance is clean, but
  several focused test builds shared the host during this run, so
  the wall time is diagnostic rather than an idle-machine speed claim.
  The ignored artifact is `target/phase-b-speaker-sweep-clean-2.json`.

## B3 — Lagged preconditioners and assembly pools

- New `LaggedAmgSession` (`sonium-solvers/src/solve/lagged.rs`,
  re-exported from `solve`): GMRES+AMG across a matrix sequence
  with policy-guarded reuse — refresh on CSR pattern change,
  Frobenius value drift vs the build matrix, iteration growth over
  the best-observed count on the current build, reuse cap, or
  non-convergence (with one in-call fresh retry). Convergence is
  certified by the same true-residual recompute as the stateless
  facade, so reuse can only cost iterations, never accuracy.
- Measured (`examples/phase_b_lagged_amortization.rs`, ~100k-DOF
  shifted-Poisson sequence, 10 solves, release): stateless 18.9 s /
  110 iterations / 10 builds vs lagged 15.1 s / 133 iterations /
  2 builds (wall ratio 0.80; two AMG builds inside a 15 s total,
  well under the 15% acceptance share). First-cut policy (cold-start
  baseline) measured *slower* than stateless (1.35×) because the
  refresh never fired while iterations crept 13→28; the shipped
  best-observed baseline is the fix, and both numbers are recorded
  in the example docs. At 10k DOFs reuse also loses (builds are
  already cheap there) — lagging pays where setup dominates, as in
  the audit's stored 100k-DOF records.
- Assembly workspaces: `ElementScatter::assemble_into` no longer
  materializes per-element triplet buffers (local matrices scatter
  straight into CSR positions); mixed two-space assembly now uses
  bulk DOF maps like generic assembly. Pre-existing pools kept:
  `ElementScatter` pattern reuse, `Arc` quadrature cache (B1),
  prebaked component assemblers.
- Evidence: 3 new lagged unit tests (reuse correctness vs facade,
  drift/pattern refresh reasons, fingerprint semantics);
  `sonium-solvers --lib` 120 passed; `sonium-fem --lib` 2110.
- **Remaining B3 gap:** drivers still opt in per call site — the
  session is the reusable mechanism, but FEM/BEM sweep drivers
  with their own internal GMRES loops (BEM frequency sweep,
  speaker optimization inner solves) do not consume it yet. Wiring
  the speaker loop is B6-adjacent and recorded there.
- **Remaining-parts follow-up (2026-10-31, post-merge): driver
  adoption done for the room-FEM sweep.** The reuse decision was
  extracted from `LaggedAmgSession` into a public
  `PreconditionerReuseController` (the session is now implemented
  on it, behavior preserved). Both `fem_runner` sweep loops
  (full-space and symmetry-mode, `sonium-sim-room`) now decide
  rebuild-vs-reuse through the controller:
  `rebuild_precond_every` remains the scheduled cap
  (`max_reuses = every - 1`, same cadence as the old
  `freq_idx % every` rule), value-drift checking is disabled
  (Helmholtz values drift with k by construction), and the old
  trailing-median `iteration_spike` test — which follows slow
  iteration creep and never fires, the failure mode measured in
  B3 — is replaced by the controller's best-observed-baseline
  growth guard plus non-convergence arming. Retry-ladder rebuilds
  call `record_build`, so controller state stays truthful.
  Evidence: `controller_arms_refresh_on_slow_iteration_creep`
  (solvers), `reuse_controller_catches_iteration_creep_median_missed`
  (sim-room, replaces the median test), `sonium-sim-room --lib`
  331 passed, `sonium-solvers` lagged tests 4 passed. BEM
  frequency sweep and speaker inner solves keep their own
  certified loops (unchanged).
- **2026-11-13 product-loop follow-up:** `efdb4fa7` makes product
  seeds jointly feasible and reports operator/preconditioner setup
  in staged telemetry; `9765de42` avoids the measured 3,000-DOF
  dense-iterative cliff for product previews. At clean commit
  `b3f2dd00`, a 20-iteration product search plus five starting
  candidates completed 25/25 physical evaluations at 500/1,000 Hz,
  with 2,456–3,126 DOFs. Operator-build lane durations totalled
  463.233 s in 536.615 s wall with at most two overlapping lanes,
  bounding operator-assembly share at **43.2–86.3%**. The
  H-matrix preconditioner term was negligible because this product
  preview used dense LU; LU factor time is inside solves and was
  not separately reported. B3's <15% factor-setup criterion is
  therefore not yet established. The 20k × 24 B2 sweep remains
  the other B3 acceptance target.
- **2026-11-14 reuse follow-up:** the CPU speaker sweep now factors a
  dense direct operator once per frequency and reuses it for all typed
  driver unit loads, final field solves, and structural feedback solves.
  The serial dense iterative path also retains an ILU across right-hand
  sides and nearby frequencies, matching the parallel lane policy.
  Separate LU and ILU setup counters enter simulation provenance and
  staged telemetry. A six-candidate product smoke with two frequency
  lanes measured 4.922 s of LU setup in 145.064 s wall, an upper-bound
  share of **3.39%**; all six candidates completed with no failed solves.
  This was a dirty-worktree run sharing the host with B2. At clean
  commit `2fcb7a37`, the full 20-iteration search plus five starting
  candidates completed **25/25** previews with no failed solves;
  candidate times were 16.901–26.840 s (median 20.979 s). Across
  two frequency lanes, LU setup totalled 16.194 s in 520.718 s
  wall, an upper-bound setup share of **3.11%**. Process VmHWM
  was 1,079,484 KiB. This satisfies B3's 20-step setup target;
  the 20k × 24 sweep was built before setup timing was added.
- **2026-11-14 full-sweep setup measurement:** the clean-commit B2
  rerun measured 7,018.785 s of H-matrix operator construction in
  9,449.358 s wall, or 74.28%. H-matrix preconditioner construction
  was only 0.242 s (0.003% of wall); the sweep used neither dense LU
  nor dense ILU. The narrow preconditioner-reuse part of B3 works,
  while the broader <15% setup-share acceptance is not met because
  the frequency-dependent H-matrix operator is rebuilt at every
  frequency. Host-sharing makes the exact ratio exploratory, but
  it does not turn a 74% measured share into evidence of <15%.
- **2026-11-14 H-matrix entry reuse follow-up:** The builder now keeps a
  bounded 256-entry kernel-value cache per source cluster. Near-block and
  ACA requests share it within one operator build; a new cache is created
  for every source cluster and frequency, and higher-order DOF-proxy
  indices are isolated from ordinary element indices. In the existing
  single-thread, test-only 1,280-panel icosphere probe, clean revision
  `aabab7c2` reduced default HCA build time from 24.106 s on base
  `5b821bc8` to 17.786 s (1.36× throughput); evaluated entries fell
  from 2,533,157 to 1,831,217. An earlier 320-panel diagnostic
  measured 3.723 → 1.610 s for HCA. Both retained identical block
  counts and identical matvecs across the two test-cache arms within
  each probe. The release H-matrix unit subset passed 69 tests with one
  manual probe ignored; the five compressed exact-residual integration
  tests passed. Artifacts:
  `target/phase-b3-hmatrix-probe-1280-baseline.json` in the main checkout
  and `target/phase-b3-hmatrix-probe-1280-clean.json` in the B3 worktree.
  These probes measure construction on a sphere, not the 20k-panel
  speaker sweep; no <15% full-sweep setup claim follows from them.
- **2026-11-14 allocation follow-up:** The ACA entry cache now retains
  4,096 entries per source cluster, and regular adaptive panel
  integration returns immediately for the exact no-subdivision case.
  Near-panel subdivision workspaces use fixed arrays; unused regular
  integration vertex vectors were removed. On the same 16-thread
  1,280-panel sphere probe, rebuilding the 256-entry baseline measured
  20.83/20.71 s, the larger-cache-only version 14.75/14.78 s, and
  the final version 8.95 s for H-matrix construction. On the
  5,120-panel sphere, the larger-cache version took 239.31 s and
  the final version 122.63 s. The 5,120-panel operator kept 116,236
  dense blocks, 37,428 low-rank blocks, 361.5 MiB stored size, and
  the same reported matvec value. The 62 integration tests and 57
  H-matrix tests passed (one manual probe ignored). The final release
  probe is retained at `target/phase-b3-hmatrix-5120-final.txt`.
  These are sphere probes on a shared host, not the clean 20k × 24
  speaker sweep; the <15% B3 setup acceptance remains unproven.
- **2026-11-14 shape-workspace follow-up:** Regular integration now keeps
  triangle and quadrilateral shape values and derivatives in fixed-size
  arrays instead of allocating three vectors per quadrature point. The
  62 integration tests and 57 H-matrix tests passed (one manual probe
  ignored). On the same 16-thread sphere probe, H-matrix construction
  took 8.12 s at 1,280 panels (previously 8.95 s) and 112.94 s at
  5,120 panels (previously 122.63 s). The 5,120-panel block counts,
  361.5 MiB stored size, and reported matvec value were unchanged.
  The ignored probe logs are `target/phase-b3-hmatrix-{1280,5120}-shape-stack.txt`.
  This does not establish the full-sweep <15% setup target.
- **2026-11-14 speaker operator probe:** A new
  `sweep_scaling --phase-b-operator-probe` mode runs the actual
  20k-panel speaker with compressed certified solves and records
  setup separately, without dense parity or repeated scaling legs.
  At clean revision `96b8837a`, 20,102 panels and two frequencies
  (200 and 800 Hz) completed in 217.741 s at 16 Rayon threads.
  True residuals were 8.870e-8 and 9.977e-8; operator construction
  took 154.113 s and H-matrix preconditioner setup 0.020 s, giving
  a 70.79% setup share. Process VmHWM was 6,557,796 KiB. The ignored
  artifact and log are `target/phase-b-operator-20k-2freq.{json,log}`.
  This short-grid diagnostic confirms the dominant setup cost but
  cannot replace the 24-frequency B3 acceptance measurement.
- **2026-11-14 product-size shape-workspace rerun:** On clean revision
  `008a48b3`, the same 20,102-panel two-frequency probe completed in
  203.054 s, with 139.206 s of H-matrix operator construction (68.57%
  of wall). The previous clean revision took 217.741 s and 154.113 s
  (70.79%). Both true residuals, 8.870e-8 and 9.977e-8, were unchanged
  and passed the gate. The new ignored artifacts are
  `target/phase-b-operator-20k-2freq-shape-stack.{json,log}`. The broad
  <15% B3 setup target remains unmet.
- **2026-11-14 discarded hot-path trials:** On the same 16-worker,
  5,120-panel sphere probe, borrowing cached edge Gauss rules took
  109.93 s and skipping the overwritten planar surface E integral took
  111.55 s, versus the previous 112.94 s build. Each retained the same
  116,236 dense blocks, 37,428 low-rank blocks, 361.5 MiB stored size,
  and identical reported `y[0]`. Integration and H-matrix unit subsets
  passed for both trials. These single-run differences are too small to
  establish a useful product-size improvement; neither trial was
  merged. Ignored logs are `target/phase-b3-hmatrix-5120-edge-rule-cache.txt`
  and `target/phase-b3-hmatrix-5120-elide-planar-e.txt`.
- **2026-11-14 cluster-separation trial:** An isolated worktree at
  `5232490c` changed the speaker octree's near/far separation ratio from
  2.0 to 1.0. The 1,984-panel dense/compressed receiver error remained
  1.953e-7. A 20,102-panel, two-frequency speaker probe passed both true
  residual gates unchanged (8.870e-8 and 9.977e-8), but operator build
  still took 137.609 s in 201.568 s wall, a **68.28%** setup share. The
  previous clean probe measured 139.206 s in 203.054 s (68.57%). These
  shared-host single runs do not establish a useful speedup toward 15%; the
  ratio change was discarded. Ignored artifacts are
  `target/phase-b3-separation-1-{coarse,20k-probe}.json`, with SHA-256
  `5f75ef23fc44c37b1b322b2ba09be6f8946b6ed9eaf7eb58d415cf98c5c3a6dd`
  and `019a710b2c2e3170c7c1aadcd0654025b79a9c1a8ebccd8eee35d19f5c73e85c`.
- **2026-11-14 ACA-tolerance trial:** `sweep_scaling` now accepts
  `--aca-tolerance` for the speaker sweep and `--phase-b-coarse-only`
  for a diagnostic 1,984-panel dense/compressed parity check without
  launching the 24-frequency run. On clean revision `15ef8b74`, ACA
  tolerance 1e-6 passed the 1e-6 receiver gate at 1.953e-7 relative
  error, essentially unchanged from the prior 1e-8 default. The
  20,102-panel, two-frequency speaker probe kept true residuals
  8.870e-8/9.977e-8 and reduced operator construction from 139.206
  to 111.337 s, total wall from 203.054 to 176.317 s, and cumulative
  process `VmHWM` from 6,517,208 to 5,395,756 KiB. Setup share
  fell from 68.57% to **63.16%**. These are single shared-host runs;
  the looser setting is an explicit probe choice, not a production
  default or evidence for the unrun 24-frequency sweep. The <15%
  target still needs a larger operator-assembly change. Ignored raw
  artifacts are `target/phase-b3-aca1e6-{coarse,20k-probe}-clean.json`,
  SHA-256 `74142bf7b461e4015dd96e54c8c8d21bebc635b5099f37579fb3efef61620611`
  and `9e0a1e872c659b050bc44c1102119268027fc07c4cbe2b23bc87b0b3c6ff273b`.
  Reproduce from the named revision with 16 Rayon threads using
  `sweep_scaling --phase-b-acceptance --phase-b-coarse-only --frequencies 24 --max-frequency 800 --mesh-frequency 5800 --aca-tolerance 1e-6`
  and then
  `sweep_scaling --phase-b-operator-probe --frequencies 2 --max-frequency 800 --mesh-frequency 5800 --aca-tolerance 1e-6`.
- **2026-11-14 product H-matrix payload diagnostic:** A clean
  one-frequency 20,102-panel CPU operator probe at revision `0fc78ec1`
  (200 Hz, ACA tolerance `1e-6`, 16 Rayon workers) passed the true
  compressed residual gate at `8.870e-8`. Operator construction took
  53.500 s of 82.668 s wall, for a **64.73%** setup share. The operator
  stored 4,363,170,320 bytes, including 849,621,440 dense-block bytes;
  the remaining 80.53% was low-rank factor payload. Its compression
  ratio against the dense equivalent was 1.482. The initial probe's
  zero retained saturated-block count did **not** rule out rank-limited
  blocks: failed far-field ACA blocks are converted to dense storage.
  Process VmHWM was 5,404,628 KiB. This does not
  establish the 24-frequency setup share. The ignored raw
  artifact is `target/phase-b3-hmatrix-payload-20k-clean.json`, SHA-256
  `aa0a48f3dec620a952c7cfa144409061af1aa224f6c1267e679ddd7540819c8f`.
  Reproduce from the named revision with
  `RAYON_NUM_THREADS=16 target/release/examples/sweep_scaling --phase-b-operator-probe --frequencies 1 --max-frequency 200 --mesh-frequency 5800 --aca-tolerance 1e-6 --output target/phase-b3-hmatrix-payload-20k-clean.json`.
- **2026-11-14 product H-matrix assembly-phase diagnostic:** Clean
  revision `1ae1544a` repeated the same one-frequency 20,102-panel
  probe. The true compressed residual was unchanged at `8.870e-8`.
  Operator construction took 53.067 s of 82.396 s wall, a **64.42%**
  setup share. Summed per-cluster worker time was 67.458 s for near
  blocks and 767.745 s for far-field ACA plus dense fallback, making
  far-field work **91.92%** of those worker seconds. These sums exceed
  wall time because 16 workers ran concurrently. **162,183** far-field
  ACA blocks failed compression and were assembled densely; zero
  unresolved low-rank blocks were retained. The stored operator bytes
  and compression ratio matched the earlier run. The ignored raw
  artifact is `target/phase-b3-hmatrix-build-phases-20k-clean.json`,
  SHA-256 `afa4b307cf1414ff5fb01f8aeb80546f487ed9caee4b04f41e7193eafb23fad5`.
  This points to far-field matrix-entry evaluation and dense fallback
  work as the next profiling target.
- **2026-11-14 discarded cross-frequency dense-hint trial:** At clean
  revision `eb262bbf`, two separate 20,102-panel, two-frequency CPU
  release runs used identical mesh, frequency grid, ACA tolerance
  `1e-6`, and 16 Rayon workers. The control rebuilt every far block
  normally; the enabled arm assembled **162,182** previously failed
  ACA blocks directly as dense at the second frequency. Receiver
  pressures differed by at most `2.359e-10` relative, and both true
  residual gates passed. Operator construction was 110.821 s control
  versus 111.025 s enabled; total wall was 169.614 s versus 169.930 s.
  Both setup shares were **65.35%**. These single shared-host runs show
  no useful speedup toward B3's <15% target. The ACA entry cache likely
  makes the failed attempt useful to the ensuing dense fill; this is
  an inference, not a separate cache-miss measurement. The experiment
  was removed from the production path. Ignored control/enabled JSON
  artifacts are `target/phase-b3-dense-hint-{control,enabled}-20k-clean.json`,
  SHA-256 `3319c6a3844435de3026eb376d7650f1d51931881cf2073004299da27cc3a2d3`
  and `b0e251b147cdfab75f21d638c10f1908d791b67598b6b7cac7d0b8c75801146f`.
- **2026-11-14 planar triangle geometry cache:** The regular BEM
  integration loop now computes a Tri3 panel's constant Jacobian and
  normal once per matrix entry instead of at every quadrature point.
  A direct geometry comparison and all 16 regular-integration tests
  passed. On clean revision `92647401`, the 1,984-panel dense/compressed
  check retained `1.953e-7` maximum receiver error and passed all true
  residuals. A clean 20,102-panel, 200 Hz, 16-worker operator probe
  passed its true residual at `8.870e-8`, with receiver pressures,
  stored bytes, and dense fallback count identical to revision
  `1ae1544a`. Operator construction took 50.782 s versus 53.067 s in
  the earlier clean single run; wall was 80.728 s versus 82.396 s.
  These shared-host single runs do not establish a repeatable speedup.
  The **62.92%** setup share still fails B3's <15% target. Ignored
  coarse/product artifacts are
  `target/phase-b3-planar-cache-{coarse,20k}-clean.json`, SHA-256
  `ff8bd133d8110e34c6f581354cddcc665a2d06ebb5aaca722587a3dc12fd3a1b`
  and `6f5a970e3505a83d4379d0eb3eaf32aea46820e190bd63b394733ba1a246d0b0`.
- **2026-11-14 ACA block-size diagnosis:** Clean revision `838dc1f0`
  repeated the 20,102-panel, 200 Hz, 16-worker probe with size-bin
  counters. Of 781,232 far-field ACA attempts, 121,066 had smaller
  dimension 5–8, 105,840 had 9–16, and 554,326 had 17–32. The respective
  dense fallback counts were 94,108, 65,362, and 2,713. Thus 159,470
  of 162,183 fallbacks (98.3%) came from blocks with smaller dimension
  at most 16. The true residual passed at `8.870e-8`; construction took
  49.308 s of 78.889 s wall, a 62.51% setup share. An uncommitted trial
  assembled all 226,906 far blocks in the first two bins directly as
  dense. The 1,984-panel dense/compressed receiver error stayed
  `1.953e-7`; on the 20k probe, receiver pressures differed by at most
  `5.784e-11` relative and the true residual was unchanged. But the
  operator build took 52.634 s of 81.406 s wall (64.67% setup), and
  dense-block payload rose from 849.6 to 1,108.2 MB. Shared-host
  single runs do not establish an improvement; the direct-dense trial
  was removed. This is consistent with ACA cache entries reducing the
  cost of the subsequent dense fallback, but cache hit cost was not
  separately measured. The ignored baseline/coarse/trial artifacts are
  `target/phase-b3-aca-fallback-dimensions-20k-clean.json`,
  `target/phase-b3-direct-dense16-coarse-trial.json`, and
  `target/phase-b3-direct-dense16-20k-trial.json` (SHA-256
  `caf0b3e104a36d470e2bcfb69065c802683ea98da09089faab781b963b65bba1`,
  `aa77578c450b30030d30575d33c5643487debf713f3477f65fa4013d998e0859`,
  `118c21d351a71de0b6aa5eb512ecd7bbdda6659ea1802e2cbae083619ebfe40e`).
- **2026-11-14 larger speaker octree leaves:** Two sequential
  20,102-panel, 200 Hz, 16-worker leaf-32/leaf-64 pairs at ACA
  tolerance `1e-6`, run in opposite orders, passed the same true
  compressed-residual gate. Leaf 64 reduced operator build from
  49.321/50.868 s to 46.185/45.758 s and full probe wall from
  76.743/80.160 s to 72.417/73.437 s. Maximum receiver-pressure
  difference was `1.464e-8` relative. Dense ACA fallback blocks fell
  from 162,183 to 3,650, stored dense-block bytes from 849.6 to
  372.8 MB, and peak process `VmHWM` from 5,406,256/5,394,968 KiB to
  4,825,560/4,850,276 KiB. The
  trial worktree was dirty by design; a clean `f7f2526f` probe then
  measured 46.542 s operator build, 77.046 s wall, 4,813,468 KiB
  process `VmHWM`, and true residual `8.593e-8`. Its setup share was
  **60.42%**, still above the B3 <15% target. The 1,984-panel
  three-frequency dense/compressed trial check passed at `1.360e-7`.
  The ignored clean JSON is
  `target/phase-b3-leaf64-20k-clean-f7f2526f.json` (SHA-256
  `354cd729406dd46d19d9d4a086e9746cdb156080450dfc932a3c534fdfb4c867`).
  The ignored paired JSON hashes are leaf-32 controls
  `52f0905ec5a24c85c5e9cbd73d32d84ae02501036f822ba5d2e9a38550c7eebb`,
  `86e842779eac0ba38518f452b1ac808e5165c1726bb0b5cb6c28c1a5af08d3bd`
  and leaf-64 trials
  `ce687a609b4cb7f75bdb96b7dd9d27eef29886b7120402a1179c591ec640ec6b`,
  `5dd20ebd33f42135df1e232b875f828e10fbe8b12d71707c3f34c0d15a109542`.
  The coarse trial JSON hash is
  `4d5731a950b7f075b702dab9f5cee18873129786f1f226f2bf6bed528b19e55b`.
  Two paired samples on a shared host do not establish a confidence interval.
- **2026-11-14 speaker MLFMM feasibility trial:** An isolated, opt-in
  speaker path used the existing MLFMM operator with a near-field ILU and
  the same true-residual check. On the 1,984-panel, three-frequency
  dense/compressed receiver check, all compressed solves converged, but
  the maximum receiver difference was `8.194e-5`, above the `1e-6`
  gate. The three compressed solves took 136.2 s versus 3.6 s for the
  dense reference. The first MLFMM solve alone took 56.02 s. This path
  cannot replace the speaker H-matrix under the current accuracy and
  performance gates, so the provisional code was not merged. The
  ignored log is `target/phase-b3-mlfmm-coarse-trial.log` (SHA-256
  `ed2ad19f3e81f25eddc28ba5bd35e9e7e724bb6570139c6aa8839e4fb252dcd2`);
  the isolated release binary had SHA-256
  `704d8d4a136a0471c1711cd5d12767a676c137e751f75f831e082ea8b335e2ba`.
- **2026-11-14 hierarchical speaker H-matrix target trial:** The opt-in
  CPU path retains disjoint source leaves and groups distant target
  octree branches into bounded ACA blocks. It detects overlapping target
  clusters and uses one transpose scatter partition to preserve the
  disjoint-write invariant. A clean-commit 1,984-panel, three-frequency
  dense/compressed receiver check passed at `1.360e-7` maximum relative
  field error. A one-frequency 20,102-panel trial at ACA tolerance `1e-6`
  used 39.920 s for operator build and 48.701 s total, versus 46.542 s
  and 77.046 s for the clean leaf-64 baseline; receiver pressures
  differed by at most `1.117e-8` relative. A two-frequency 20,102-panel
  trial passed compressed true residuals `8.593e-8` and `9.370e-8`,
  with `1.402e-8` relative L2 receiver error against the saved CPU
  reference. It took 101.968 s, including 84.436 s of operator build;
  the saved CPU reference took 180.620 s. The clean-commit rerun at
  `9ceec0cf` took 101.488 s, with 83.932 s of operator build and the
  same `1.402e-8` relative L2 receiver error. Both compressed true
  residuals remained below `1e-7`. These are sequential runs on a
  shared host, without a confidence interval. The operator probe is
  diagnostic-only. The clean two-frequency setup share was **82.72%**;
  B3's **<15%** broad setup acceptance is still open. Ignored clean JSON files are
  `target/phase-b3-hier-coarse-clean-9ceec0cf.json` and
  `target/phase-b3-hier-20k-twofreq-clean-9ceec0cf.json` (SHA-256
  `a5ea48a3f514471acea8910d5e36cd59347fb156a1bc332c09a4e73826fd3fb2`,
  `85dbc54748d9b257aba46abfdd350fb62507fedb609a7431f5fa6a6e53b11ffc`).
  Ignored trial JSON
  files are `target/phase-b3-hier-coarse-trial.json`,
  `target/phase-b3-hier-20k-onefreq-trial.json`, and
  `target/phase-b3-hier-512-20k-twofreq-trial.json` (SHA-256
  `c44c2d5ec83a51d9ff85e0a67270c7bd8b6ff2132216a5547b9db4af495d40de`,
  `ed40046059586bd6e8bda4e170dda578950e4d06ecf593ab8acbf44ee3c21919`,
  `66ecabac115f9ef0b1bc2ab4a4181d2941dc22217a64aa9358dbf6ba8ce39a53`).

- **2026-11-15 full speaker setup probe on the second CPU class:** A
  clean, SSH-signed source snapshot on `spin.local` ran the same 20,102-panel
  production compressed speaker path for all 24 frequencies from 200 to
  800 Hz with eight Rayon workers. All compressed true residuals were below
  `1e-7`. Its 2,800.014 s wall included 2,114.892 s operator build and
  0.180 s preconditioner build, giving a **75.538% setup-share lower bound**.
  The diagnostic probe does not repeat dense/compressed receiver parity.
  The measured lower bound exceeds B3's <15% target. Source-tree identity,
  command, memory, and raw hashes are in
  `perf/phase-b-spin-b3-2026-11-15.md`.
- **2026-11-15 discarded far-block index trial:** An isolated build reused
  each cluster's filtered element or higher-order proxy index list instead
  of allocating two vectors for every far-field block. The 57 H-matrix
  library tests passed. In paired eight-worker `spin.local` 5,120-panel
  sphere probes, the signed baseline built in 12.49 s and the candidate in
  12.60 s. Both produced 116,236 dense blocks, 37,428 low-rank blocks,
  361.5 MiB stored size, and the identical reported matvec value. This
  single pair showed no setup improvement, so the code change was reverted.
  Ignored logs are `target/phase-b3-cluster-indices-baseline-5120.log` and
  `target/phase-b3-cluster-indices-candidate-5120.log` (SHA-256
  `6eedcc297ebe4a820797f1ebdfa08f2bd870d7c88cc36b65788ff7fb826b6580`
  and `0c6f15fbdfbc12c22c05f04341c9d3971a6bd6105b2922ee0cf19eaedb51108a`).
- **2026-11-15 edge-kernel trigonometry:** The planar Helmholtz edge
  remainder now reuses its already-computed cosine outside `|kr| < 0.1`;
  the half-angle expression stays in the small-phase branch. An isolated
  16-worker paired trial on the same 20,102-panel speaker at 200 and 800 Hz
  reduced operator build from 83.899 to 77.638 s (7.46%) and sweep wall
  from 101.539 to 95.024 s (6.42%). The largest receiver difference was
  `5.251e-12` relative; both compressed true residuals remained below
  `1e-7`, and the ACA fallback count stayed 5,329. All 63 integration
  library tests passed. This single shared-host pair is diagnostic and does
  not establish a 24-frequency timing interval or B3's <15% setup target.
  The ignored baseline/trial JSON files are
  `target/phase-b3-edge-trig-200-800-{baseline,trial}-1910f026.json`
  (SHA-256 `10ef7b5c93ccf0e01ae691422c2b0bb5b63a04cf57bcff65b14fa905f531137c` /
  `34192918bdffb39fe5154c0acebd24c720d2ee57260433538288fc0d79bd18e5`).
  A rerun from clean, SSH-signed `e2c8fded` reproduced both residuals and
  the 5,329 fallback blocks; operator build took 77.855 s of 95.476 s
  sweep wall. Its setup-share lower bound was 81.566%, so B3 remains open.
  The ignored `target/phase-b3-edge-trig-200-800-clean-e2c8fded.json`
  records `worktree_clean: true` and has SHA-256
  `e16637628f362bc062633954f8d38bd810c71a43b0683ee38768835f1a14fbba`.
- **2026-11-15 matrix-free speaker operator trial:** An isolated ignored
  diagnostic built the existing CPU MLFMM operator on the same 20,102-panel
  two-way speaker mesh, then compared one operator action against independent
  exact TBEM at 200 and 800 Hz. With 16 Rayon workers and an 80 GiB virtual
  memory cap, the 200 Hz build took 69.719 s and its relative action error
  was `2.626e-14` (peak RSS 7,134,300 KiB). At 800 Hz, the default
  expansion built in 15.611 s but had `3.869e-4` action error; increasing
  the expansion order to 16 took 17.982 s and still had `3.553e-4` error
  (peak RSS 4,793,496 and 5,515,004 KiB respectively). Thus the faster
  high-frequency arm misses the `1e-6` action target even on this single
  smooth probe vector. No MLFMM speaker solve or receiver parity is claimed.
  The exploratory test was removed, leaving production dispatch unchanged.
  Ignored logs `target/phase-b3-mlfmm-speaker-action-20k{,-800hz,-800hz-p16}.log`
  have SHA-256 `2fb1107343ba3eb9801810d0e4714d2df127bcdbaa9f1982db43594131069c11`,
  `1211d4b65e17dffb079522fd26a538ff23901391bedaea161bcdf8d9c429ae95`, and
  `7ff5101f6df33a3d5b85e11800290dbc8bd8938f36510133e1cd91347c6c5fe8`.
- **2026-11-15 MLFMM separation trial:** An isolated source snapshot of
  `279443fd` on `spin.local` compared exact and MLFMM actions at 800 Hz on
  the same 20,102-panel speaker, using expansion order 16, 32 panels per
  leaf, and one deterministic oscillatory complex vector. Raising the
  minimum geometric far-pair separation from `3.0` to `4.0` reduced
  relative action error from `4.476e-6` to `3.003e-6`, while operator build
  increased from 20.725 to 24.373 s and process peak RSS increased from
  5,556,812 to 9,903,596 KiB. Both errors exceed the `1e-6` action gate;
  the probe vector differs from the earlier smooth vector, so its absolute
  errors are not comparable to the preceding trial. The threshold change
  was not merged. Ignored logs are
  `target/sonium-b3-mlfmm-threshold-{baseline,threshold4}.log` (SHA-256
  `927adfdb2c962760c4c9f256ac0d3eec63c2a3b78a81efd0b7059e49ea0f8041`
  and `9e74fc589c18fdb3b82a7b5a9570ca6fa625b779d265a8c84638debbc538837d`).
  A bounded local retry of the threshold-4 variant raised the expansion order
  from 16 to 24 on the same 20,102-panel, 800 Hz oscillatory action probe.
  Its relative error stayed at `3.003e-6`, while operator build took 24.962 s
  and peak process RSS rose to 20,081,252 KiB. The action comparison ran for
  104.97 s after compilation. Higher expansion order alone did not meet the
  `1e-6` gate; this dirty trial did not run a speaker solve or receiver check.
  Its ignored log `target/phase-b3-mlfmm-p24-threshold4-trial.log` has SHA-256
  `9b8c9eb80689fd82cbfa1d3ab9ddfdd6b4ad7b34cb7adfe56b4b79e7565ca65c`.
  Two more bounded local trials kept expansion order 16 and raised the
  geometric near/far separation threshold on the same 20,102-panel, 800 Hz
  oscillatory action probe. At threshold 5, the build took 21.316 s, action
  error was `1.064e-6`, and peak RSS was 12,372,952 KiB. At threshold 6,
  the build took 26.813 s, action error fell to `6.149e-7`, and peak RSS was
  12,509,168 KiB. The latter clears the `1e-6` target for this one vector;
  it does not establish the full operator error, speaker solve residual, or
  receiver parity. The change remains isolated, and B3's full-sweep setup
  criterion remains open. The ignored threshold-5 and threshold-6 logs have
  SHA-256 `774d341b39d5d45b08f7d08013a179b367480041c40fc6c8a663a5b0f3ad7d67`
  and `678d2f64582a72d291588b734558e038b96987de76f8ded844c7522b602c8e1b`.
- **2026-11-15 loaded MLFMM speaker solve trial:** The isolated
  20,102-panel, 800 Hz test prescribed a unit woofer velocity and assembled
  the stabilized TBEM right-hand side separately; the MLFMM operator builder
  itself leaves its RHS at zero. An earlier zero-load test therefore gave a
  trivial zero-iteration solve and is not convergence evidence. With order 16
  and exact leaf self-block inverses as a block-Jacobi preconditioner, the
  threshold-6 and threshold-8 variants both reported approximate convergence
  in 138 iterations. Their independent exact TBEM residuals were `7.007e-5`
  and `2.986e-5`, respectively, above the `1e-6` acceptance limit. Their
  single-vector action errors were `6.149e-7` and `3.869e-7`; preconditioner
  setup took 0.061/0.070 s and solve 54.028/55.944 s. Operator setup took
  51.695/82.620 s while another large benchmark shared the host, so these
  are not controlled timing comparisons. Peak process RSS was 24,878,584/
  25,501,924 KiB. A separate near-field ILU attempt spent 23:56 on serial
  setup without reaching a solve and was stopped. Neither threshold variant
  was merged; exact solve and receiver parity, along with the full-sweep
  <15% setup target, remain open. The ignored loaded-solve logs under the
  isolated worktree's `target/` have SHA-256
  `c095b54397eda7bbb78705348c095fc882eb48ea114bfaeaed1c068795a761a1`
  and `ff8c618523cc9cfd9a20aecf18a7f0069d4b1546f19193573cd0b336fd0f1b00`.
- **2026-11-15 exact-defect correction trial:** On the same 20,102-panel,
  800 Hz loaded problem at separation threshold 8, raising the expansion
  order from 16 to 20 left both the one-vector action error (`3.869e-7`)
  and the independently evaluated solve residual (`2.986e-5`) unchanged.
  At order 16, one exact TBEM defect evaluation followed by a second MLFMM
  solve with the same leaf-block preconditioner reduced the exact residual
  from `2.986e-5` to **`3.073e-9`**. The first and correction solves took
  99.167 and 121.030 s, with 138 and 142 iterations. Operator build took
  12.786 s, preconditioner setup 0.047 s, and whole-process peak RSS was
  27,385,928 KiB. This proves an algebraic recovery path for one loaded
  frequency; receiver parity, production integration, and the 24-frequency
  setup-share gate are still open. The trial source remains isolated and
  dirty. Ignored logs `target/sonium-b3-mlfmm-threshold8-p16-refine.log`
  and `target/sonium-b3-mlfmm-threshold8-p20-64g.log` have SHA-256
  `c16aee7ed7ee7b0dcd31310d473bbc6a49b38bd903524758b43747d216495407`
  and `f08bc2559f08b6c2fc230c1ba1ac7edec1b6a131bec238b21f0c02598d5fbda8`.
- **2026-11-15 ACA-variant trial:** An isolated, dirty trial selected the
  existing ACA+ or partial-pivot builder in the speaker path without changing
  the default HCA production path. Both alternatives passed the 1,984-panel
  three-frequency dense/compressed receiver gate at `1.361e-7` and
  `1.359e-7` relative error. On the 20,102-panel, 200/800 Hz hierarchical
  speaker probe (16 Rayon workers, ACA `1e-6`, 20 GiB virtual cap), ACA+
  and a paired HCA control built in 77.280 and 77.763 s; sweep walls were
  94.388 and 94.938 s, and setup shares were 81.897% and 81.930%.
  Both passed the compressed true-residual gate. Receiver pressures differed
  by at most `2.634e-9` relative to the maximum HCA pressure. ACA+ retained
  5,422 dense fallback blocks versus HCA's 5,329 and slightly more matrix
  payload. The 0.62% build-time difference in one shared-host pair does not
  materially move the <15% B3 target; no variant change was shipped.
  Ignored JSON files `target/phase-b3-aca-{plus-coarse,partial-coarse,plus-20k,hca-paired-20k}.json`
  have SHA-256 `743e8c79e1d095efd3fcccf6e36702a627ff9cd660c775994e8e0f2cc3c54200`,
  `95e5dd35b55a2dcb05302cc5719278069c96fb707c8716636a66877aea7394ce`,
  `a5ae06ade84dd2ec42c7fb373bb9d08e860c885cbe16f9dd03bcf1519ce8e73f`, and
  `40c1447c6bdccc6668c2a8005db78b1d9fb95d0b2e53eb0e3a28ef658aa9e524`.

## B4 — One resident GPU story (partial: typed residency and driver coverage)

The persistent device-resident session already existed
(`CudaLinearSolveSession`: persistent device CSR, retained
preconditioner + Krylov workspace, device-vector I/O, numeric
refresh by values upload). Phase B4 made its staging *typed* and
published honest end-to-end numbers for it:

- `Residency` / `CudaResidencyReport` now travel with every
  `CudaLinearSolveStatus` (and via `residency_report()`), including
  per-call bulk transfer byte counts. The report states what was
  previously prose: operator/Krylov/apply are device-resident;
  preconditioner *setup* is host work for AMG/ILU/Chebyshev/
  Schwarz/Jacobi (`HostSetupDeviceApply`), device-resident for
  Identity/caller-prepared. Nothing stages bulk work per solve.
- End-to-end probe `crates/sonium-solvers/examples/phase_b_resident_session.rs`
  (RTX PRO 6000 Blackwell, ~100k DOFs, 10 solves, release):
  CUDA resident total 0.94 s — setup 0.39 s (host AMG build +
  upload, reported separately, not hidden) + 10 `solve_host` calls
  in 0.55 s *including* RHS upload and solution download per solve
  — vs CPU lagged 12.5 s and CPU stateless 14.6 s on the same
  sequence shape. Disclosure: the CUDA leg holds the operator
  fixed (the residency point) with varying RHS, while the CPU legs
  drift the matrix values per step, so the ratio (~13×) is an
  end-to-end residency statement, not a like-for-like solver race.
- Evidence: 8 native CUDA session tests pass including new
  per-solver residency assertions.
- **Remaining B4 gap:** FEM/BEM sweep *drivers* still use their own
  device sessions (`sonium-fem` device time integration, BEM CUDA
  paths) rather than this one session type; unifying driver wiring
  is follow-up work. The audit's "one story" is satisfied at the
  solver-session layer with typed staging; driver consolidation
  was not attempted in this branch.
- **2026-11-14 driver audit:** The BEM CUDA frequency-sweep path does keep
  one `CudaTbemGmresSession`, device RHS, and geometry buffers across
  frequencies, while the FEM CUDA thermal time stepper keeps its device
  operator, preconditioner, and Krylov workspace across steps. These are
  persistent device paths, but the TBEM sweep is a dense path restricted
  to fewer than 1,000 DOFs. The compressed CUDA H-matrix session retains
  its buffers across right-hand sides at one frequency and has no
  frequency-update operation. A product-size compressed BEM CUDA sweep
  therefore remains outside the demonstrated B4 driver coverage.
- **2026-11-14 compressed CUDA frequency-refresh follow-up:**
  `CudaHMatrixBemSession` and its forward/transpose/Hermitian linear wrapper
  now accept a new frequency on the same geometry and medium. They reuse the
  octree clusters, device geometry, RHS buffers, and Krylov workspace. Host
  H-matrix/cluster-inverse construction and their device uploads remain
  explicit setup at every frequency; the old device factors are released
  before upload to bound peak device storage. Refresh invalidates published
  solutions and field workspaces, so the next solve starts from zero.
  Native CUDA tests pass against fresh dense references at two refreshed
  frequencies on a 320-panel low-rank mesh, verify transpose/Hermitian
  orientation after refresh, and retain the existing block-session test.
  This closes the fixed-frequency session API gap. A product-size BEM GPU
  sweep with equal-error end-to-end timing and transfer counts is still
  required for B4 acceptance.
- **2026-11-14 clean CPU/CUDA acceptance:** Seven paired solves of the
  same assembled P1 tetrahedral Laplacian passed recomputed 1e-8
  residual checks at 110,592 and 1,000,000 DOFs. End-to-end GPU/CPU
  ratios, including assembly and host/device setup, were 1.223
  (conservative range 1.160–1.261) and 0.939 (0.926–0.957),
  respectively, with 16 Rayon threads. The GPU result names host
  AMG setup and records 884,736 or 8,000,000 bytes each of RHS upload
  and solution download. See `perf/phase-b-gpu-fem-2026-11-14.md`
  for methods, errors, intervals, memory, and raw-artifact hashes.
- **2026-11-14 compressed BEM GPU size-proxy sweep:** A clean
  5,120-panel rigid-sphere scattering probe at 200 and 400 Hz passed
  CPU/GPU surface-pressure parity (maximum relative L2 1.037e-6)
  and GPU compressed residuals below 1e-6. Keeping one frequency-
  refreshed CUDA session, the packed path took 166.374 s total
  (including backend initialization, host builds, uploads, and solves)
  versus 175.524 s for the two CPU H-matrix solves. Packed CUDA
  allocation operations dropped to 99 and 21 across the two
  frequencies, compared with 885,287 and 884,669 unpacked. The two
  packed device solves took 0.331 s together, but host H-matrix
  construction and upload took 165.670 s. These are single shared-host
  runs, so no confidence interval or product-speaker acceptance claim
  follows. See `perf/phase-b-gpu-bem-2026-11-14.md` for the methods,
  exact revisions, transfer counts, memory, and raw-artifact hashes.
- **2026-11-14 actual speaker CUDA path:** `CudaHMatrixSystemSession`
  accepts the speaker's preassembled H-matrix and its physical
  prescribed-velocity right-hand sides. The serial speaker loop retains
  the packed CUDA operator across unit-load and final coupled solves,
  refreshes it between frequencies, and recomputes each returned
  solution's residual against the host compressed matrix. A clean
  1,984-panel dense-CPU/compressed-CUDA check passed at three frequencies
  with maximum receiver error 3.015e-7. At 20,102 panels, the matched
  clean two-frequency CPU/CUDA pair passed receiver parity at 2.639e-8
  maximum error, with CUDA/CPU wall ratio 0.917 in one run per arm.
  CUDA setup (host build, inverse, and upload) was 91.9% of wall versus
  67.7% for CPU. The clean typed-driver test passed pressure,
  radiation-matrix, and loaded-impedance parity at 2,582 panels and two
  frequencies. See `perf/phase-b-gpu-speaker-2026-11-14.md` for exact
  timings, residuals, transfer and memory counts, method, limitations,
  and raw-artifact hashes. A first clean 20,102-panel, 24-frequency
  CUDA sweep passed the dense/compressed parity and true-residual gates
  in 1,905.336 s with process `VmHWM` 15,720,712 KiB. Host operator
  build plus device preconditioner setup/upload took 83.06% of wall.
  The initial full-sweep JSON omitted device allocation and transfer
  totals. The clean `561f0651` rerun passed all 24 frequencies in
  1,850.803 s with 15,832,332 KiB process `VmHWM`, 5,924,972,039 bytes
  peak CUDA allocation, and 137,635,474,120 bytes host-to-device traffic.
  Operator build plus preconditioner setup/upload took 82.82% of wall.
  See the GPU speaker performance record for the complete counters and
  artifact hashes. Seven additional paired two-frequency product probes
  from `561f0651` passed receiver and host residual gates; the paired
  median CUDA/CPU wall ratio was 0.8041 with seven-sample min/max range
  0.7956–0.8284. The full timing table and SHA-256 manifest are in the
  GPU speaker performance record. The GPU was shared, and two failed
  allocation attempts were excluded from the completed pairs.
- **2026-11-14 physical 100,000-panel BEM CPU follow-up:** Production MLFMM
  stored dense interlevel T/S matrices even though its M2M/L2L phases
  already implement the same diagonal action. At 100,000 Tri3 panels and
  400 Hz, a bounded diagnostic reached 82,637,076 KiB process RSS during
  T-matrix construction and exhausted its 80 GiB virtual-memory limit.
  The committed compact representation at `9488922a` omits these matrices
  above a 256 MiB combined dense-transfer estimate. Focused CPU tests
  match dense forward, transpose, Hermitian, and selected-row actions;
  a native CUDA solve with compact phases passes the dense-host residual
  check. A clean 400 Hz rigid-sphere CPU solve with 16 Rayon workers and
  surface-mass preconditioning then completed in 179.243 s, excluding
  23.357 s mesh generation, at 30,938,612 KiB process `VmHWM`. A second
  clean CPU run on `spin.local` (i9-9900K, 8 Rayon workers) used a signed
  source snapshot whose Git tree exactly matches local `da032ba7`. It
  completed the same 400 Hz solve in 383.864 s, excluding 17.940 s mesh
  generation, at 30,473,724 KiB process `VmHWM`. Each machine has one
  diagnostic sample, not a confidence interval or a speaker-product
  claim. The local GPU still had only 7,469 MiB free of 97,887 MiB, so
  the November campaign ended before the matching CUDA measurement. A clean 1,000-panel
  CPU/CUDA smoke passed surface-pressure relative L2 9.998e-7 and GPU
  compressed residual 4.671e-7. Methods, failures, and artifact hashes
  are in `perf/phase-b-gpu-bem-2026-11-14.md`.
- **Remaining-parts follow-up (2026-10-31, post-merge): one FEM
  driver consolidated.** The rotating-machine A_z Newton loop
  (`physics/electromagnetics/rotating_machine/az.rs`,
  `IterativeCuda` + `GmresIlu`) previously built a fresh
  `CudaBackend`, `MemoryPool`, and flexible FGMRES session on
  *every* Newton step. It now retains one
  `CudaLinearSolveSession` in its `LinearSolver` state (pool
  owned by the `solve_az` frame, session borrowed for the whole
  Newton loop): each step uploads the new tangent values and a
  fresh device ILU(0) via `try_update_matrix_with_preconditioner`,
  preserving the one-shot numerics (zero initial guess, fresh
  ILU per tangent, provenance check). Session controls are fixed
  at creation, so a step whose effective controls changed
  (Eisenstat–Walker forcing tolerance, escalated budget) rebuilds
  the session; a failed update drops it and falls through to
  plain CUDA GMRES exactly like the old setup-failure path.
  Evidence: builds clean with and without `--features cuda`;
  `rotating_machine` lib tests 38 passed under both cfgs; new
  GPU parity test
  `cuda_gmres_ilu_resident_matches_cpu_direct_on_oracle_problem`
  passes on an RTX PRO 6000 (rel L2 1.6e-8 vs CPU direct; trace
  shows one session creation + three in-place updates across the
  Newton steps of one `solve_az`), and the pre-existing oracle
  parity test still passes (Cg/GmresJacobi/GmresAmg/Gmres legs,
  rel L2 1.6e-8). The heavy coarse-motor parity test was started
  but terminated after >70 min without visibility into its
  sequential legs; it remains unverified in this follow-up (it
  is `#[ignore]`d as heavy and its GmresIlu leg now has focused
  coverage above). Stokes BDF CUDA workspace and BEM CUDA paths
  keep their own sessions (unchanged).

## B5 — Quotable performance records (two machine classes measured; broader external deck open)

- `perf/INVALID_ARMS.md` is now the do-not-quote authority
  (bf16 widening arm — annotated in all four BLAS records —
  dirty-worktree provenance, ns-scale no-op rows, thread-mismatched
  comparisons, `sample_size(20)` CI caveat, the B2 H-matrix
  non-number), linked from `perf/README.md` before any table.
- `perf/phase-b-scaling-2026-10-31.md` publishes this phase's
  measurements with provenance: FEM assembly log-log slopes and
  thread scaling to 128 threads (saturates ~4.8× at 24.6k tets;
  break-even consistent with the existing
  `ELEMENTS_PER_THREAD = 256` gate — no constant change justified),
  BEM crossover, lagged amortization, resident CUDA end-to-end.
- Code fixes the audit routed here: Quickhull vertex dedup is now
  a hashed epsilon-grid (expected O(N), bit-identical output vs
  the brute-force reference incl. NaN handling; the hull core's
  outside-set recomputation remains as-is) and the capture
  resampler caches its 1025×129 Kaiser prototype table by exact
  ratio instead of rebuilding ~132k Bessel evaluations per call.
- **Remaining B5 gap at that checkpoint:** the full canonical-deck rerun (`just bench`
  on a clean tree with medians/CI/VmHWM per cell) was not
  executed — it is a multi-hour campaign and this worktree is by
  construction dirty with the Phase B diff. The committed probe
  examples make every Phase B number above reproducible from
  named source.
- **Remaining-parts follow-up (2026-10-31, post-merge): bounded
  deck rerun executed** via `scripts/bench_machine.py --quick
  --backend cpu` restricted to the Phase-B-touched areas
  (run dir `target/bench-runs/20261031-215306-x2uhfuwf`, dirty
  worktree with the remaining-parts diff, shared machine — cite
  as smoke-level medians, not clean-tree records). 5 of 6 targets
  PASS; `sonium-fem/scaling_3d` failed in that run because its custom
  harness rejected Cargo's `--bench` argument. The current harness
  accepts that flag; this historical failure is not a current
  admission blocker. Headline medians
  (Criterion quick, 95% CI in the run logs):
  `tbem_assembly_scaling` 320 panels: 675 ms 1-thread vs
  14.2 ms all-threads (the B2 fix path); `hmatrix_matvec`
  forward 1,280/5,120 DOFs: 2.70/92.6 ms; `bem_solve`
  12×24 ka1: 118.7 ms; FEM `assembly_3d/helmholtz/10`: 8.65 ms;
  solvers `gmres/ilut/10000`: 6.73 ms, `cg/amg_sgs/10000`:
  11.1 ms. The full clean-tree deck remains a separate campaign.
- **2026-11-14 deck follow-up:** `just phase-b-perf-decks` now writes
  both direct and iterative reports into ignored `target/` locations
  during measurement and updates tracked reports only after both
  complete. Both commands use Cargo's `--locked` flag. A fake-Cargo
  smoke verified that the second deck sees a clean worktree and that
  both reports publish after success; the full canonical decks had
  not yet run on two machine classes at that checkpoint. The exact 10,000-panel BEM
  thread-scaling probe produced no first row after about 12 minutes
  from its header in a one-thread smoke, which includes mesh creation;
  it was stopped without a solve-time result. The seven-repeat BEM
  campaign was completed subsequently.
- **2026-11-14 scaling probe correction:** The 10,000-panel thread
  probe now measures `AssemblyMethod::Auto` by default (MLFMM at this
  size); its earlier hard-coded H-matrix path did not measure the
  production default. An explicit `CROSSOVER_SCALING_METHOD=h` retains
  a forced H-matrix comparison. Mesh-build and individual-solve
  progress are printed outside timed regions, so a long first cell
  can be distinguished from mesh creation. The updated example passes
  `cargo check`; the seven-repeat scaling campaign remains pending.
- **2026-11-14 iterative-deck correction:** The canonical iterative
  solver report previously stored one timing per case, so it could not
  substantiate the B5 median/interval requirement. The benchmark now
  accepts repeated setup-and-solve samples, retains their raw setup,
  solve, and total times, and reports the median-total run with a
  distribution-free min/max median interval, Rayon worker count, and
  cumulative process `VmHWM`. The Phase B two-deck recipe requests seven
  repeats. A one-case, two-thread smoke produced seven timings, a 98.44%
  nominal median interval, and measured peak RSS; it is not a publication
  measurement. The full local and second-machine runs were completed later.
- **2026-11-14 clean local deck run:** `just phase-b-perf-decks`
  completed on clean revision `1bc2b091`, with seven repeats per case.
  The direct report covers 5 dense and 5 sparse sizes, with exact
  order-statistic median intervals and process peak RSS. The iterative
  report covers 62 cases at requested 1k/10k/100k sizes; all have seven
  raw samples and 98.4375% nominal min/max median intervals. Fifty-four
  converged; eight failed their iteration/residual gate and are flagged in
  `perf/INVALID_ARMS.md`. No external equal-error baseline was run. The
  initial 10,000-panel H-matrix probe recorded exact matvec parity and
  447–449 ms medians from 1–64 Rayon workers: its former
  65,536-output-entries-per-thread gate serialized this size. The gate now
  counts compressed blocks at four blocks per worker. A clean revision
  `61bd0b1b` rerun measured 437.959 ms at one worker and 157.052 ms at
  64 (2.79×), exact parity, and 2,247,576 KiB peak process RSS. See
  `perf/phase-b-local-decks-2026-11-14.md` for methods, intervals, and
  raw-artifact hashes. Full BEM solve scaling was subsequently completed.
- **2026-11-14 second machine-class deck:** The exact source tree of
  `1bc2b091` was transferred as a history-free snapshot to `spin`
  (Intel i9-9900K, eight Rayon workers) and verified by Git tree hash.
  The full seven-repeat direct/iterative deck completed on that clean
  snapshot. The direct deck was then rerun from the same clean tree with
  a private SuperLU 6.0.1 development overlay, matching the local
  direct solver arms. All 62 iterative cases retain seven samples;
  54 converged and eight are explicitly failed, the same case identities
  as on `horn`. Maximum iterative process `VmHWM` was 423,344 KiB.
  The second-machine method, results, environment differences, raw
  artifacts, and hashes are in `perf/phase-b-spin-decks-2026-11-14.md`.
- **2026-11-14 broader equal-error PETSc deck:** On clean revision
  `f61aab10`, five seven-repeat one-worker/one-rank AMG comparisons
  covered GMRES, FGMRES, and CG on 99,856-unknown Poisson and
  anisotropic-diffusion matrices and a 97,336-unknown 3-D Laplacian.
  All five passed the shared 1e-6 independently checked true-residual
  gate, with median intervals and per-arm process peak memory recorded.
  A separate 1,000,000-unknown FGMRES+AMG Poisson comparison also passed
  seven samples per arm, complementing the earlier 1,000,000-unknown
  CG+AMG Laplacian result. This completes the selected broad AMG deck;
  ILU/ILUT comparisons still lack matched convergence. Methods, ratios,
  and ignored JSON hashes are in `perf/phase-b-petsc-2026-11-14.md`.
- **2026-11-14 full-solve cost bound:** A clean-revision, one-thread,
  one-repeat 10,000-panel rigid-sphere solve with the production `Auto`
  policy resolved to MLFMM. Mesh creation took 1.523 s. The timed solve
  produced no completed row after nearly five minutes and was terminated;
  no solve-time or memory number is inferred from it. The ignored log is
  `target/phase-b-bem-solve-10k-one-thread-smoke.log`. The 10k-panel
  matvec record above was the first completed BEM worker-scaling result;
  the end-to-end seven-repeat campaign was subsequently completed.
- **2026-11-14 clean full BEM solve scaling:** On clean revision
  `e2e2ebd9`, the 10,000-panel, `kD=10` rigid-sphere `Auto` path resolved
  to MLFMM. All 35 end-to-end solves completed: seven each at 1, 8, 16,
  32, and 64 Rayon workers. Median solve times were 307.657, 201.772,
  188.318, 185.573, and 186.796 s, respectively. The 32-worker result
  was 1.66× faster than one worker; 64 workers did not improve the
  median. Every solved pressure vector agreed with the one-worker
  reference to at most 3.511e-13 relative L2. Min/max median intervals
  have 98.44% nominal coverage; cumulative process `VmHWM` reached
  48,616,496 KiB (46.36 GiB). Mesh creation took 1.081 s outside the
  timed solves. Raw samples, method, intervals, host CPU class and log
  hash are in `perf/phase-b-scaling-2026-10-31.md`. The two-deck
  second-machine run was completed later, as recorded above.
- **2026-11-14 external baseline correction and local comparison:** The
  PETSc reference previously reported `KSPGetResidualNorm`, which can be a
  preconditioned absolute norm; the validator also counted two failed solves
  as a pass. The reference now stops on the unpreconditioned norm and
  recomputes `||b−Ax||/||b||`, while the validator requires both engines to
  satisfy the same 1e-6 true-residual limit. Old PETSc comparisons are marked
  invalid in `perf/INVALID_ARMS.md`. On clean revision `f5b5295b`, the
  97,336-DOF CG+AMG 3-D Laplacian matched one-worker comparison passed at
  Sonium/PETSc residuals 5.252e-7/5.364e-7. Seven-sample median totals were
  584.412/434.273 ms, with 98.44%-coverage min/max median intervals and
  process peak RSS reported for both. The local focused record and raw hashes
  are in `perf/phase-b-petsc-2026-11-14.md`. The canonical second-machine
  decks were completed later; a broader external solver comparison remains open.
- **2026-11-14 1M external comparison and missing-arm guard:** A clean
  revision `989af1d4` one-worker/one-rank seven-repeat CG+AMG run on a
  1,000,000-DOF, 6,940,000-nonzero 3-D Laplacian passed the shared
  1e-6 true-residual gate. Sonium/PETSc medians were 7,467.658/5,664.037 ms,
  residuals 5.486e-7/3.672e-7, and process high-water marks
  2,119,660/562,520 KiB. The ratio was 1.318, with a conservative
  sample-extreme range of 1.158–1.381. The benchmark now exits
  unsuccessfully when a requested PETSc arm fails rather than writing a
  Sonium-only result with zero comparisons. Its missing-binary check
  returned failure without a report, and the real PETSc run passed after
  Open MPI was given local shared-memory access. See the B5 PETSc record
  for timing scope, samples, and raw-artifact hash. At that checkpoint,
  second-machine external solver comparisons and other families were open.
- **2026-11-14 FGMRES+AMG external comparison:** A clean revision
  `d6b8047d` seven-repeat one-worker/one-rank comparison on a
  99,856-DOF, 498,016-nonzero 2-D Poisson matrix passed the shared
  1e-6 true-residual gate. Sonium/PETSc medians were 381.639/240.656 ms,
  residuals 6.855e-7/4.646e-7, and process high-water marks
  150,888/103,576 KiB. The median ratio was 1.586 with conservative
  sample-extreme range 1.537–1.781. A separate GMRES+ILU diagnostic
  failed equal-error validation because PETSc hit its 500-iteration
  cap at residual 4.80e-4; its rows are listed in `perf/INVALID_ARMS.md`
  and are not quoted.
- **2026-11-15 second-machine PETSc deck:** A clean history-free snapshot
  of signed revision `e6aedea3` on `spin` (i9-9900K) matched the local
  source tree exactly. A container with PETSc 3.19.6 ran both arms at one
  Rayon worker/one MPI rank. Five 97,336–99,856-unknown AMG comparisons
  across GMRES, FGMRES, and CG passed the shared 1e-6 true-residual gate;
  one 1,000,000-unknown FGMRES+AMG comparison also passed. Every arm
  retained seven samples, median intervals, and process memory. The
  100k deck validator reported five passed, zero failed or warned; the
  1M deck reported one passed, zero failed or warned. Sonium/PETSc
  median ratios span 1.358–1.900 at 100k and are 2.066 at 1M. See
  `perf/phase-b-spin-petsc-2026-11-15.md` for the six matched methods,
  exact intervals, residuals, memory scopes, environment, and raw hashes.

## B6 — Speaker loop at design speed with a real gate (partial)

- Broadband coverage is implemented in `MonolithicEvidenceGate`
  (`require_broadband_mesh_convergence`, constructor
  `strict_broadband_product()`): promotion requires a retained
  three-level ladder at each of seven frequencies spanning
  200 Hz–16 kHz (`BROADBAND_GATE_FREQUENCIES_HZ`). The initial
  gate compared interior product observables at adjacent levels.
  The 2026-11-14 correction below adds the named exterior quantities.
- Compressed adjoint: already wired — above the speaker
  H-matrix threshold the forward and adjoint solves both run
  FGMRES on the H-matrix operator (`solve_bem_system_hmatrix`,
  `solve_bem_adjoint_system_hmatrix`, used by
  `optimization.rs`), with exact-residual sentinels. No change
  needed beyond B2's defaults at the BEM-crate layer.
- **Iteration speed acceptance (< 60 s) is NOT met at product
  scale.** Measured this branch (release, shared machine): the
  tiny-model product simulation test (1,000 Hz, 2,624 exterior
  DOFs, dense LU strategy, coupled product physics) took 77.8 s
  for one frequency. The BEM-only iteration is *not* the
  bottleneck: `examples/phase_b_speaker_iteration.rs` on the
  bundled two-way model at 1,000 Hz (768 DOFs) runs 0.94 s with
  the default strategy vs 4.44 s forced H-matrix (field agreement
  3.2e-8) — the speaker thresholds select correctly there, and
  transplanting the BEM-crate 1,280-DOF crossover (measured at
  ACA 1e-6; speaker uses 1e-8) would be a regression, so they
  were deliberately left unchanged. The 77.8 s lives in the
  product-model coupled solves/meshing around the BEM core;
  closing the <60 s gated-iteration goal needs that
  speaker-specific work, not solver-strategy changes. At
  8,000 Hz the same two-way model did not complete even its
  first (default-strategy) leg within 58 minutes on this shared
  machine (25 GiB RSS, actively computing when terminated for
  this record; bound only, no timing claimed) — high-frequency
  design iteration is hours-scale today, which is precisely the
  regime the broadband gate now refuses to promote without
  evidence.
- Evidence: `broadband_gate_requires_full_band_ladders_within_two_percent`
  (pass / single-frequency reject / top-band 5% reject legs).
- **Remaining-parts follow-up (2026-10-31, post-merge): the
  <60 s product iteration is met at the measured product scale,
  via the B2 root-cause fix.** The 77.8 s was not coupled-physics
  cost: the speaker dense path assembles through the same TBEM
  builders whose rayon `fold`/`reduce` cloned a dense N×N system
  per task split (see B2 follow-up). After the fix, the identical
  tiny-model product test
  (`directivity_export::tests::exported_grid_matches_room_source_convention`,
  2,624 DOFs, dense LU, 500 Hz + 1 kHz) runs in **2.27 s** at
  0.6 GiB peak RSS (release, shared machine, measured while a
  BEM crossover probe ran concurrently). Sibling heavy tests
  scaled likewise: `export_reproduces_sim_pressures_on_grid_nodes`
  2.3 s, `test_run_simulation_single_freq` 2.1 s,
  `product_structural_feedback_is_exchanged_and_retained` 2.9 s
  (all four had been SIGKILLed or >300 s under parallel nextest
  memory contention before the fix — the contention itself was
  largely this defect). `test_adjoint_solve_hmatrix_smoke`
  remains 91 s: that path is ACA assembly-bound (entry
  evaluation), a different profile from the dense product loop.
  Speaker solver thresholds are still unchanged (the 1 kHz
  default-vs-H-matrix evidence above stands). The 8 kHz two-way
  bound is unchanged in kind: re-run after the fix, the first
  (default-strategy) leg still did not complete within 55 min
  (terminated for this record; ~27 GiB RSS, consistent with one
  dense operator at the 8 kHz mesh, actively computing) — that
  regime is dense-factorization cost at ~40k DOFs, not the
  allocation defect, and remains hours-scale; the broadband
  gate continues to refuse promotion without evidence there.
- **2026-11-13 staged product follow-up:** a 20-iteration search
  plus initial/four-seed evaluations finished 25/25 candidates
  without invalid geometry or solve failure on the product mesh
  (2,456–3,126 DOFs; 16 threads). Candidate median was 21.553 s,
  maximum 28.247 s, process VmHWM 984,988 KiB. The summary
  explicitly records `product_broadband_mesh_gate.passed=false`
  and `preview_only=true`; no optimum was promoted. These are
  low-band 500/1,000 Hz preview iterations while the B2 sweep
  shared the host, so full-band product promotion remains open.
- **2026-11-14 gate probe:** The existing
  `adjacent_mesh_convergence_error` already rejects adjacent levels
  without strictly increasing resolved node and tetrahedron counts;
  its requested-size fingerprint alone is not relied on for this.
  The saved-candidate probe `phase_b_product_broadband_gate` runs the
  exact seven-frequency, three-level production gate and retains the
  raw sweep and verdict. The initial default 0.04/0.03/0.02 m ladder
  resolved to the same 24-segment driver rim at every level and was
  rejected after solving; the probe now records resolved mesh counts and
  checks refinement before solving. Its default 0.018/0.016/0.014 m
  ladder resolves to 59/112, 67/128, and 75/144 nodes/tetrahedra on
  the saved candidate. The acceptance script uses the same ladder.
  The seven-frequency physical run then failed the strict exterior gate:
  final-step pressure-equivalent changes were 13.38% at 8 kHz and
  10.44% at 16 kHz versus the 2% limit. The ignored report is
  `target/phase-b-product-gate-candidate-20261114-clean/gate_report.json`;
  that rerun records clean revision `1bc2b091`.
  This is a failed convergence result, so no candidate was promoted.
- **2026-11-14 finer-ladder diagnosis:** Three further clean-revision
  saved-candidate runs also failed the exterior gate. Requested
  0.006/0.004/0.003 m resolved to 72/104/140 rim segments and missed the
  2% limit at 4, 8, and 16 kHz (2.08%, 2.61%, 2.44%). Requested
  0.003/0.0025/0.002 m resolved to 140/164/208 segments and missed at
  2 kHz (2.79%); 0.0025/0.002/0.0016 m resolved to 164/208/256 segments
  and missed at 8 and 16 kHz (2.84% and 3.60%). The ignored reports are
  under `target/phase-b-product-gate-candidate-20261114-finer*/`.
  In the sealed multi-driver path, every surface triangle is joined to a
  single central cavity node; `max_element_size_m` only changes the driver
  rim arc. For this 0.25×0.40×0.20 m cabinet, the center-to-corner edge
  remains about 0.256 m at every level, roughly 12 wavelengths at 16 kHz
  in 343 m/s air. Therefore, continued rim-only refinement is not a
  credible volume-mesh convergence route. The product mesh needs genuine
  interior refinement and a scalable coupled solve before B6 promotion.
- **2026-11-14 staged product routing:** Refinement previously forced
  H-matrix solves at every DOF count, and validation reverted to the
  generic 3,000-DOF direct threshold. Both paths now use the measured
  3,500-DOF product direct threshold used by coarse previews, keeping
  the 2.5k–3.1k-DOF product regime on dense LU. Larger product
  refinement meshes still use the default H-matrix threshold;
  waveguide refinement keeps its compressed route. The full
  validated product run and broadband gate are still pending.
- **2026-11-14 ranking correction:** In the clean 25-candidate
  two-frequency preview, preference scores spanned only
  3.377439281311760–3.377439281311761, while smooth objectives
  spanned 157.179–289.546. Exact floating-point preference ranking
  selected an objective of 181.576 rather than the best measured
  157.179. Candidate ordering now buckets preference scores at
  1e-9 resolution, then uses the smooth objective to break ties;
  meaningful preference differences still rank first. The
  regression test uses the measured values. The product search has
  not yet been repeated with this correction.
- **2026-11-14 full-run entry point:**
  `scripts/phase_b_product_acceptance.sh MODEL.json OUTPUT_DIR`
  generates its small plan in the ignored output directory and runs
  a clean-commit staged product search: 20 coarse iterations, up to
  24 refinement evaluations, seven validation frequencies spanning
  200 Hz–16 kHz, and three requested body-fitted gate mesh levels.
  `--plan-only` inspects the generated plan without launching a solve;
  `--resume` uses the optimizer's matching checkpoint. Product and
  waveguide summaries and CLI messages now name their actual design
  and frequency ranges. Shell syntax and the speaker library/binary
  check pass; the full run has not yet been executed.
- **2026-11-14 exterior-QoI gate correction:** The earlier broadband
  threshold checked driver velocity, cavity pressure, and other retained
  interior values; it did not test the source plan's on-axis SPL, 60° SPL,
  or directivity index. Each body-fitted monolithic solution now retains
  those far-field quantities from its solved BEM pressure and normal
  velocity trace. The strict gate requires them at all seven frequencies
  and compares the final two mesh levels using a 2%-pressure-equivalent
  threshold (about 0.17 dB). The earlier interior maximum remains in the
  report as supporting evidence. The synthetic pass/reject gate test and a
  physical body-fitted solve that retains finite exterior quantities pass;
  modeling and speaker crate checks pass. The full-band saved-candidate
  run above establishes a convergence failure at the current mesh levels;
  finer resolved product meshes and a passing gate remain required for
  product promotion.
- **2026-11-14 cavity-volume refinement follow-up:** Body-fitted product
  ladders can now request checked uniform tetrahedral refinement of the
  complete cavity. Each pass splits every tetrahedron into eight, preserves
  the tagged driver and wall faces, and recomputes patch areas, volume,
  geometry identity, and the longest tetrahedral edge. The broadband gate
  now requires the final two levels to retain evidence that this longest
  edge strictly decreases; a rim-only ladder with an unchanged cavity edge
  cannot pass. The focused two-driver patch/volume test and synthetic
  broadband acceptance/rejection test pass.
  The original 0.018/0.016/0.014 m base-size ladder with 0/1/2 volume
  passes reached 4,478 coupled DOFs on the finest mesh and stopped at the
  dense solver's 4,096-DOF policy cap before a full sweep was retained. The
  acceptance script and standalone probe now use 0.018/0.0179/0.0178 m
  base sizes with 0/1/2 volume passes. On the saved candidate, these
  resolved to 59/285/1,689 nodes, 112/896/7,168 tetrahedra, and
  longest edges 0.472/0.236/0.118 m. The seven-frequency physical probe
  completed on clean revision `40474f93` in 49.118 s with 701,880 KiB
  peak RSS; final-step exterior
  pressure-equivalent changes were 1.23% at 200 Hz, 4.60% at 500 Hz,
  241% at 1 kHz, and 113% at 16 kHz. Its strict gate failed at 500 Hz;
  the ignored record is
  `target/phase-b-product-gate-volume-refinement-compact-20261114-clean/gate_report.json`.
  The 0.118 m finest edge is still over five wavelengths at 16 kHz, so
  this mesh is far from a credible high-band volume resolution. Further
  refinement needs better initial tetrahedralization and a coupled solve
  that scales beyond the current dense 4,096-DOF cap. No candidate was
  promoted.
- **2026-11-14 compressed-reference follow-up:** The body-fitted reference
  sweep now dispatches systems above the dense 4,096-DOF cap to the existing
  compressed FEM–BEM operator. It retains the same resolved pressure,
  interface flow, driver work, structural modal state, true block residuals,
  and far-field trace in the product reference artifact. The automatic
  path uses the BEM sweep's octree clusters and a 1e-10 FGMRES tolerance.
  Dense and compressed structural solutions agree on the small parity test,
  including electrical work and far-field amplitudes; the test also caught
  and fixed dense current extraction that had included structural modes.
  A separate physical, two-driver body-fitted reference with two volume
  refinement passes exceeds the dense cap and passes the default product
  evidence gate at 200 Hz in 140.46 s (release, one frequency, working tree).
  This
  establishes an above-cap route, not the seven-frequency 2% broadband
  convergence or <60 s product iteration. The saved-candidate gate still
  needs a finer mesh ladder and a passing full rerun before any promotion.
- **2026-11-14 compressed reference diagnosis:** A clean seven-frequency
  saved-candidate run at requested 0.018/0.016/0.014 m with 0/1/2 cavity
  refinement passes reached 59/325/2,169 interior nodes and
  112/1,024/9,216 tetrahedra. It stopped at the finest mesh after 16,000
  FGMRES iterations with a 0.215 true residual; the 913.848 s report is
  `target/phase-b-product-gate-compressed-20261114-clean/gate_report.json`
  from clean revision `8bceb838`. The gate probe now records mesh and
  frequency in solve failures and has a single-frequency diagnostic mode
  that cannot pass the broadband gate. Clean revision `c54f3a43` pinned
  the stalled solve to 1,000 Hz on `mesh-3`, in 533.502 s. The 200 and
  500 Hz diagnostics completed, but their maximum adjacent-observable
  errors were 2.85% and 37.7%; the 500 Hz far-field last-step error was
  4.48%, already above the 2% limit.
- **2026-11-14 exterior field-split correction:** The compressed coupled
  preconditioner now inverts the existing dense H-matrix self-cluster
  blocks instead of probing the exterior diagonal with one global matvec
  per panel. It retains FEM ILU and the explicit aperture Schur solve.
  A noncontiguous-DOF block-inverse test and the coupling library and
  seam-contract tests pass. On clean revision `0014b743`, the saved
  candidate's 1,000 Hz finest mesh converged at a 9.75e-11 true global
  residual with interior/exterior block residuals 9.04e-11/3.66e-11;
  the ignored report and full sweep are under
  `target/phase-b-product-gate-compressed-1000hz-block-inverse/`.
  At 200 Hz, all reference numeric fields agree with the prior clean
  diagonal-preconditioned solve to at most 9.62e-10 scaled difference.
  These diagnostics shared the host, so their elapsed times are not
  performance claims. The physical 1,000 Hz far-field last-step change
  is 237%, and the finest cavity edge is still 0.118 m; the seven-frequency
  2% gate remains unpassed. No optimum was promoted.

## Verification summary (2026-10-31, this worktree)

- `cargo check --workspace`: clean.
- Suites: sonium-fem --lib 2110 passed; sonium-bem --lib 564 +
  integration suites; sonium-solvers --lib 120 (+8 native CUDA
  session tests with `--features cuda`); sonium-mesher --lib 217;
  sonium-audio --lib 1144; sonium-sim-room --lib 331;
  sonium-roomsim --lib 85; sonium-sim-speaker-modeling --lib 678
  passed with 2 failures that reproduce identically on the
  pristine main checkout at the same base commit
  (`body_fitted_tilted_driver_monolithic_closes_all_blocks`,
  `body_fitted_sealed_product_monolithic_closes_tilted_distinct_wall_driver_blocks`)
  — pre-existing, not Phase B regressions. sonium-sim-speaker:
  named heavy tests pass in release; full debug suite was
  SIGKILLed under parallel resource contention and not rerun to
  completion.
- New tests: B1 bulk-map/CSR parity (4), B2 Auto resolution +
  MLFMM sweep reuse, B3 lagged session (3), B4 residency
  assertions in CUDA session suites, B5 resampler cache + hull
  dedup equivalence, B6 broadband gate (3 legs).
- Formatting: `cargo fmt` applied per touched crate (collateral
  reformats in five untouched FEM files reverted).

## Merge notes

- Base is `44e1531d`, which already contains the audit's Phase A
  implementation; nothing in Phase A surfaces was re-done. Files
  also likely touched by concurrent Phase A work: `spaces/hcurl.rs`,
  `spaces/hdiv.rs`, `spaces/traits.rs`, `assembly/generic.rs` —
  expect textual but not semantic conflicts there.
- Phase C1 (separate worktree) touched only
  `sonium-bem/src/core/postprocess/pressure.rs` + tests/README;
  no overlap with this branch.
- Base HEAD does not compile clean (committed
  `type25_triangle_impact` module, file still untracked in the QA
  agent's checkout). This worktree carries an excluded local copy
  for compilation only; delete it when rebasing onto the commit
  that lands the real file.
- Open acceptance items not closed here are listed per section
  above (B1 3-D H(div) topology-free tabulation, B2 20k×24
  campaign, B3 driver adoption, B4 driver consolidation, B5 full
  deck rerun, B6 <60 s iteration).

## Remaining-parts implementation (2026-10-31, post-merge follow-up)

Phase B was merged to sonium `main` as `b7ee4500`; the gaps above
were then implemented on this branch (fast-forwarded to `b7ee4500`
first). Per-item detail is in the "Remaining-parts follow-up"
bullets in B1–B6. Status now: B1 3-D H(div) topology-free — done
(RT1 hex face axes still read stored face ordering); API redesign
(`num_components_for_mesh`) — done; B2 H-matrix memory defect —
fixed at root (TBEM rayon fold), 5,120 and 20,480 DOF crossovers
complete, 20k×24 sweep still unexecuted (multi-hour; blocker
gone); B3 driver adoption — done for both room-FEM sweep loops
via the extracted `PreconditionerReuseController`; B4 driver
consolidation — done for the A_z CUDA ILU Newton loop (resident
session; heavy coarse-motor parity test still unverified, see
B4); B5 — bounded deck rerun executed (5/6 PASS, full clean-tree
deck still a separate campaign); B6 <60 s — met only on the small
2,624-DOF product case (2.27 s), 8 kHz bound unchanged. This does
not establish the product-mesh staged-iteration acceptance target.

Verification recorded for that follow-up:
`cargo check --workspace` clean; suites sonium-fem --lib 2111 +
`phase_b_bulk_dof_maps` 6, sonium-bem --lib 565,
sonium-solvers --lib 121, sonium-mesher --lib 219,
sonium-sim-room --lib 331, sonium-sim-speaker named heavy tests
release (2.1–2.9 s each, `test_adjoint_solve_hmatrix_smoke`
91 s), sonium-sim-speaker-modeling --lib 678 passed + the same
2 pre-existing failures. Clippy per the Justfile gate is clean
on the touched crates' libs (`--no-deps`); two failures in
untouched dependencies (`sonium-compute` unfulfilled
`#[expect]`, `sonium-solvers-preconditioners` dead code)
reproduce identically on pristine main and are not from this
diff. The Metal TBEM site received the identical transform as
the scalar/SIMD sites but cannot be compiled on Linux (Metal is
macOS-only by `compile_error!` design) — unverified on macOS.
New durable tests/probes: `parallel_stabilized_build_matches_row_evaluation`,
`controller_arms_refresh_on_slow_iteration_creep`,
`reuse_controller_catches_iteration_creep_median_missed`,
`face_signs_are_locally_replicable_from_sorted_nodes`,
`num_components_for_mesh_matches_tabulation_width`,
`cuda_gmres_ilu_resident_matches_cpu_direct_on_oracle_problem`,
`examples/phase_b_hmatrix_memory.rs`. These are historical results
from the October follow-up; the November acceptance work is recorded
below.

## Acceptance follow-up (2026-11-13)

- B1 H(curl) assembly scaling now has an `--acceptance` probe at 10,368,
  48,000, and 105,456 tetrahedra. A release run on a Threadripper PRO
  3995WX measured an assembly log-log slope of 1.04, within the planned
  1.0 ± 0.1 interval. Bulk DOF-map slope was 1.06. The two
  `hcurl_matrix_invariants` release tests passed. The detailed run is in
  `perf/phase-b-scaling-2026-10-31.md`. The new
  `maxwell_cavity_mms` test solves a PEC cube with the production
  H(curl) Maxwell assembler: relative L2 error fell from 0.592208
  at 2 cells/axis to 0.314509 at 4 cells/axis. The identical MMS
  was run from pre-B1 commit `44e1531d` with its original per-element
  map API; both errors match the current code to 15 printed digits.
  The test now checks those baseline errors within 1e-8, in addition
  to convergence under refinement.
- B6 validated product plans now declare at least three independently
  meshed body-fitted levels. The staged optimizer solves the seven
  required frequencies (200 Hz–16 kHz), retains the physical sweep in
  `broadband_mesh_reference.json`, and rejects candidate promotion if
  the strict broadband gate fails. The summary includes per-frequency
  maximum adjacent-level errors and the rejection reason. Product
  previews remain explicitly unaccepted. The two targeted plan/gate
  tests pass; a full product-scale optimized candidate and the <60 s
  product-mesh iteration have not been demonstrated on this follow-up.
- B2's 20k-panel × 24-frequency campaign, B3's setup-share
  measurement on that campaign and a 20-step product optimization,
  B4's 100k/1M non-synthetic GPU comparisons, and B5's clean-tree
  two-machine canonical deck are still outstanding. This host has no
  working NVIDIA driver (`nvidia-smi` cannot communicate with it), so
  the GPU acceptance measurements require another machine.

## Acceptance campaign follow-up (2026-11-13)

- The bundled two-way speaker mesh has 1,984 panels at a 1,750 Hz mesh
  frequency and 20,102 panels at 5,800 Hz (the solved frequency range
  is 200–800 Hz in both cases). `sweep_scaling --phase-b-acceptance`
  compares dense and H-matrix field output at three frequencies on the
  1,984-panel mesh, then runs the 20,102-panel mesh at 24 frequencies.
  The command is:
  `RAYON_NUM_THREADS=16 cargo run --release -p sonium-sim-speaker --example sweep_scaling -- --phase-b-acceptance --frequencies 24 --max-frequency 800 --mesh-frequency 5800 --output target/phase-b-speaker-sweep.json`.
  Its small JSON artifact records elapsed times, VmHWM, field parity,
  solver provenance, and clean/dirty commit state. The 1,984-panel
  comparison passed at 200/400/800 Hz: maximum field difference
  1.953e-7 against a 1e-6 limit (dense 7.32 s; H-matrix 214.29 s;
  16 Rayon threads). The 20,102-panel 24-frequency leg is in
  progress; no full-sweep result is claimed yet. This run is from a
  dirty worktree, so its timings are exploratory until repeated on a
  clean commit.
- The B5 `scaling_3d` custom benchmark now accepts Cargo's `--bench`
  flag and defaults to 47 cells/axis (110,592 DOFs) at 1, 8, 16,
  32, and 64 threads. Its earlier 1–6 Dirichlet tags matched no
  faces: `unit_cube_tetrahedra` tags the exterior as 0. Those old
  timings solved the wrong boundary-value problem and are marked
  invalid in `perf/INVALID_ARMS.md`. Its old `PipelinedAmg` default
  also rejected complex Helmholtz systems; the default is now the
  supported GMRES+ILU path. The corrected benchmark reports
  residual, manufactured-solution nodal error, and VmHWM. A direct
  smoke run had relative nodal error 0.1029 at 125 DOFs and 0.0278
  at 729 DOFs with direct LU, with residuals below 3e-17. GMRES+ILU
  at 729 DOFs gave the same 0.0278 nodal error in 11 iterations
  (reported residual 4.06e-10). The canonical clean-tree
  two-machine deck is still unrun.
  The benchmark now repeats each end-to-end mesh/assembly/BC/solve
  cell seven times by default (`--repeats 1` for a smoke run), checks
  each result against the requested residual and nodal-error gates,
  and reports raw times, medians, and nominal min/max confidence
  coverage. A release `--n 4 --threads 1,2 --repeats 3 --solver direct`
  smoke run passed all six solves and produced both summary rows.
  The 110,592-DOF seven-repeat 1→8→16→32→64-thread run completed on
  clean commit `38b56f50`: total medians 6.544, 4.122, 3.970, 3.808,
  and 3.750 s, respectively, with residual 7.147e-10 and nodal error
  8.262e-4 in every solve. See the B5 performance record for intervals
  and cumulative VmHWM. It overlapped the B2 sweep, so idle-machine
  and second-machine scaling remain pending.
- The legacy Helmholtz `apply_dirichlet` pass had an O(nonzeros ×
  constrained nodes) RHS lookup. It now uses an indexed boundary-value
  table and indexed diagonal flags during COO elimination. On the
  110,592-DOF, 16-thread FEM cell, one release run cut the boundary
  stage from about 2.45 s to 0.364 s and total time from 6.18 s to
  4.12 s, with identical residual and nodal error. Three Dirichlet
  tests pass, including a new nonzero-value check of both RHS and
  matrix against the elimination equations. The timed runs overlapped
  the B2 sweep and are exploratory.
- `phase_b_auto_crossover` now has an opt-in 20,480-panel H-matrix
  thread-scaling mode (`CROSSOVER_SUBDIVS=5
  CROSSOVER_THREADS=1,8,16,32,64`). It records wall time, cumulative
  VmHWM, and relative surface-pressure change against the one-thread
  reference, rejecting a change above 1e-5. The example compiles;
  the full scaling sweep has not been executed.
  The scaling mode now repeats each solve seven times by default
  (`CROSSOVER_REPEATS=1` permits a smoke run), reports the median,
  raw samples, and the min/max order-statistic interval with its
  nominal coverage. The 20,480-panel repeated run is still pending.
- `just phase-b-perf-decks` is now the one-command B5 report
  regeneration path. It refuses a dirty worktree, runs the full
  seven-repeat direct and 1k/10k/100k iterative decks, and archives
  both reports, raw logs, commit, and host under
  `target/phase-b-perf-decks/`. Shell syntax and the clean-tree guard
  were verified. The direct report now retains sorted timing samples
  and exact order-statistic confidence intervals for every median;
  the seven-repeat interval has 98.44% nominal coverage. The clean
  two-machine-class runs were completed later, as recorded above.
- CPU speaker simulations now build one H-matrix block-Jacobi
  preconditioner per frequency and share it across the unit-load,
  coupled-state, and structural-feedback solves against that fixed
  operator. Their in-memory timing record separates operator and
  H-matrix preconditioner build wall time; the acceptance example
  writes the combined share of end-to-end wall time. Run-specific
  timing is excluded from serialized scientific provenance. The
  combined share remains a lower bound on B3 setup cost because mesh
  generation, RHS assembly, and dense preconditioners are excluded.
  Cross-frequency lagging and the 20-step optimization measurement
  remain outstanding. The currently running 20k×24 binary predates
  this change, so its result will not establish the <15% B3 gate.
  A release probe on the bundled 768-DOF speaker at 1 kHz passed
  dense/H-matrix field parity (5.302e-9) and measured 9.244 s of
  H-matrix operator construction in a 9.35 s forced-compressed run:
  at least 98.86% of wall time was setup. The shared block-Jacobi
  build was below the probe's 0.001 s print resolution. This small
  probe ran while the 20k sweep was active, so the wall time is
  exploratory, but it identifies frequency-dependent operator
  construction rather than preconditioner rebuilds as the dominant
  remaining B3 cost on this path. The <15% target is not met here.
  Relaxing ACA tolerance from the default 1e-8 to 1e-6 on the same
  768-DOF case kept field error at 5.302e-9 and operator construction
  at 9.26 s; it did not produce a useful speedup, so no solver default
  was changed. The probe accepts an optional ACA tolerance for further
  measured comparisons.
- The discrete-adjoint optimization driver now retains one H-matrix
  block-Jacobi factor across its unit-load, coupled forward, and
  Hermitian adjoint solves at each frequency. It no longer rebuilds
  the factor for each right-hand side. Exact-residual checks remain.
  The release adjoint smoke test passed with fresh/cached solutions
  agreeing within 1e-10 and both true residuals 7.866e-8; the
  compressed gradient-vs-dense and typed-driver forward tests passed.
  Cross-frequency lagging, the 20-step setup measurement, and the
  <15% B3 target remain outstanding.
- The `sonium-sim-speaker --features cuda` check exposed an internal
  `speaker_lab` path that incorrectly named the current crate as an
  external dependency. That path is fixed and the CUDA feature now
  compiles. The later B4 CPU/GPU comparison is recorded below.
- B4 now has `crates/sonium-fem/examples/phase_b_gpu_fem_compare.rs`:
  `cargo run --release -p sonium-fem --features cuda --example
  phase_b_gpu_fem_compare -- 47 3` and the same command with `99 3`
  target 110,592 and 1,000,000 DOFs. It assembles a real tetrahedral
  P1 Laplacian with symmetric Dirichlet elimination, gives CPU and GPU
  the identical hashed CSR/RHS and zero initial guess, and reports
  independent residuals, exact-solution error, setup/solve/transfer
  terms, typed residency, VmHWM, and the ratio including mesh assembly
  and CUDA context creation. `--cpu-only` permits a CPU-only check.
  A 2,197-DOF release smoke case passed on both CPU and RTX PRO 6000:
  CPU/GPU true residuals 2.827e-9/2.676e-9, solution difference
  2.461e-10. Those small-case timings ran during the B2 sweep and
  are diagnostics, not the B4 acceptance result. In this sandbox
  `nvidia-smi` can list the card while CUDA reports `NO_DEVICE` and
  `/dev/nvidia*` is absent; the smoke case required host device access.
  Three clean-commit samples at both acceptance sizes now pass at
  equal tolerance: 110,592 DOFs gave median CPU/GPU end-to-end
  4.618/4.252 s (ratio 0.921), and 1,000,000 DOFs gave
  46.977/44.333 s (ratio 0.944), including shared FEM assembly,
  CUDA context, session setup, transfers, and result certification.
  The 1M GPU solve itself was 0.590 s median; host AMG setup and
  upload took 14.177 s. See `perf/phase-b-scaling-2026-10-31.md`
  for residuals, sample times, memory, and provenance. The B2 sweep
  was running concurrently, so uncontended performance and a useful
  confidence interval remain outstanding.

## B6 full-volume mesh follow-up (2026-11-14)

The body-fitted sealed-cabinet builder now accepts an opt-in
`volume_target_edge_m`. It refines the marked cavity surface, seeds
interior points, and uses constrained tetrahedralization. The preview
mesh remains the default. This policy currently supports sealed
cabinet cavities without ports, braces, or a waveguide; unsupported
combinations return an error. Seed and facet limits bound requests.

On the saved two-driver candidate, targets 0.08, 0.06, 0.04, and
0.03 m produced 369, 616, 1,452, and 2,499 nodes. Measured maximum
tetrahedron edges were 0.121, 0.091, 0.067, and 0.049 m, with the
0.020 m³ cavity volume and both driver patch areas preserved. A
0.02 m request exceeded a five-minute diagnostic limit; the seed
cap now rejects this candidate setting before surface refinement.
The target is a surface/grid spacing request, not a guaranteed
maximum tetrahedron edge. The acceptance script now writes the measured
0.08/0.06/0.04 m ladder without uniform volume refinement, and the
standalone gate accepts it through `--volume-targets 0.08,0.06,0.04`.
The seven-frequency 2% physical gate has not passed, and
no optimum has been promoted.

Clean-commit single-frequency diagnostics on `2cbe25cb` resolved the
three-level ladder and solved each level to a relative residual below
5e-13. At 500 Hz, the final far-field pressure change was 0.917%,
but the maximum adjacent observable error was 68.8%. At 1 kHz, the
final far-field pressure change was 84.8% and the maximum adjacent
observable error was 142.9%. These diagnostic runs cannot pass the
broadband gate; reports and physical sweeps are retained under
`target/phase-b-volume-mesh-gate-{500,1000}hz/`. Further refinement
and a scalable high-frequency mesh/solve path are required.

A clean-commit 1 kHz diagnostic on `96ddf47b` used the finer
0.06/0.04/0.03 m ladder (616/1,452/2,499 nodes and
1,880/4,918/9,075 tetrahedra). The final far-field pressure change
fell to 2.936%, while the maximum adjacent product-observable error
remained 115.902% over both steps. On the final 0.04→0.03 m step,
the largest component was complex mean cavity pressure (65.387%);
driver 0 velocity changed by 25.029% and mean absolute pressure by
27.198%. All three solves had relative residuals
at or below 8.09e-11. This is a one-frequency diagnostic, so it cannot
pass the seven-frequency gate. The report and sweep are retained at
`target/phase-b-volume-mesh-gate-1000hz-finer/` (SHA-256 of
`gate_report.json`: `1f58689a9ce2606e969865494ab7f604d1eff1c36db15fc5a5e30a736b169864`;
`broadband_mesh_reference.json`:
`452897fdbbd1d8084688e5e9c1e5f8c025aa1f18922a1d650c13719bf0c5ccf1`).

The next 0.04/0.03/0.025 m ladder resolved to 1,452/2,499/3,762
nodes and 4,918/9,075/13,721 tetrahedra; its maximum measured edge
fell to 0.0433 m. On clean revision `5cf54659`, the 0.025 m level
failed compressed field-split ILU setup after 556.745 s of sweep work:
six pivots were below the default relative threshold. The strict ILU
setup now retries with bounded lower thresholds, retaining the
skipped-pivot check. On clean revision `7b53a12c`, the same ladder
solved with all relative residuals at or below 9.16e-11. Its final
far-field pressure change was 0.470%, but the maximum adjacent
product-observable error was 78.859%, dominated by complex mean cavity
pressure on the final step. The sweep took 601.159 s and peaked at
1,623,368 KiB process RSS. The diagnostic-only report and sweep are
under `target/phase-b-volume-mesh-gate-1000hz-finest-ilu-retry/`
(SHA-256: `gate_report.json`
`fe467e730a79049650a22b601aa106e7433748dfaab0f8ebb252f07b0c099b20`,
`broadband_mesh_reference.json`
`5208242b0f548c675c51cb7d41d24fc61217ca37c15211e347f2c3bf65a5c894`).

The monolithic reference formerly averaged pressure by counting nodes,
which biases a field's mean when mesh density varies. It now integrates
complex P1 pressure by tetrahedron volume and uses four-point quadrature
for mean absolute pressure. A clean matched 0.06/0.04/0.03 m 1 kHz rerun
on `8b9a4a68` kept solver residuals, driver velocities, and far-field
quantities bitwise identical to the pre-change run. The final-step
complex mean-pressure change fell from 65.387% to 22.616%; the full
ladder maximum fell from 115.902% to 66.649%, now set by driver 0
velocity on the first step. The final-step maximum remains 25.384% on
mean absolute pressure. The sweep took 200.211 s and peaked at
1,376,880 KiB process RSS. Its diagnostic-only artifacts are under
`target/phase-b-volume-mesh-gate-1000hz-finer-volume-mean/` (SHA-256:
`gate_report.json` `aa47e99bb33c4ed85fa5ac9d0789708fabd370fc66bc838591899ce00533b137`,
`broadband_mesh_reference.json`
`188a4874067ffc2aa3c62ca988633d17dadaa7738129fbed1b6918b4fe614bdc`).
Further physical refinement and a scalable seven-frequency solve are
still required before promotion.

A clean `be28cbd2` rerun with volume-weighted pressure on the
0.04/0.03/0.025 m ladder solved all three levels to relative residuals
at or below 9.16e-11. The last 0.03→0.025 m step changed far-field
pressure by 0.470%, complex mean cavity pressure by 4.546%, driver 0
velocity by 5.022%, and mean absolute pressure by 7.099%. The full
ladder maximum was 25.384%, set by the earlier 0.04→0.03 m step; the
final-step maximum was 7.099%. This one-frequency diagnostic took
598.484 s for the sweep and peaked at 1,631,144 KiB process RSS.
The report and sweep are under
`target/phase-b-volume-mesh-gate-1000hz-finest-volume-mean/`
(SHA-256: `gate_report.json`
`f048425cead373cc6341d460c3aac05455919dd4ed0280a32c7854dc74126e26`,
`broadband_mesh_reference.json`
`294b969c62dcdaaa75e080dceefef79de647d90a03d37980a5fc88ab531eefb4`).
The 2% physical criterion is not met, and the seven-frequency gate
has not been run on this ladder.

An optional Gmsh mesh-generation entry point,
`scripts/phase_b_gmsh_cavity.py MODEL.json OUTPUT.msh --edge-m H`, now
produces a marked Tet4 cavity for sealed, front-driver rectangular
products. It writes a companion JSON manifest with the input and mesh
hashes, Gmsh version, resolved counts, maximum tetrahedron edge, fluid
volume, and wall/driver patch areas. It rejects unsupported geometry and
checks the full volume and the 2% driver-area limit before publication.
The saved two-driver candidate's requested 0.04/0.03/0.025/0.02 m ladder
resolved to 2,183/3,085/4,161/6,205 nodes and
8,995/13,482/19,115/29,975 tetrahedra; measured maximum edges were
0.0727/0.0555/0.0490/0.0391 m. The 0.02 m mesh preserves the 0.020 m³
cavity volume and both driver areas within 0.286%; a repeat produced
the identical `.msh` SHA-256
`60968b1d51ff4602fbbee87fa5a8deba089aea726697f2a3cc18dba45005236a`.
The ignored manifest is
`target/phase-b-gmsh-cavity-0p02-checked-58664189.json` (SHA-256
`0e2cd6fbb5e7676e1cc4cdba89f0d5ddfe0e570dfbfa694ca3489287330e0b8b`).
The `gmsh` Cargo feature now imports these meshes through the marked
Gmsh reader into the product patch registry, validates their geometry,
and solves the same monolithic mesh-convergence ladder. The standalone
gate accepts `--gmsh-meshes coarse.msh,medium.msh,fine.msh` and verifies
each manifest's model hash, mesh hash, counts, and requested size. A
clean 1 kHz diagnostic at revision `4560c7a2` on the
0.04/0.03/0.02 m ladder solved all three
levels with 18.05% and 12.27% adjacent maximum observable changes; the
last-step far-field change was 0.971%. Mean absolute cavity pressure
set both adjacent maxima, with driver 0 velocity also changing 12.81%
and 7.45%. The clean diagnostic took 455.553 s and peaked at
1,084,444 KiB process RSS. Its report correctly records zero added
volume-refinement passes at every imported level. The ignored
`target/phase-b6-gmsh-1khz-clean-4560c7a2/` report and sweep have
SHA-256 hashes `63332926d25f6cd8b243d1b1be7b7241f6bafe05a407f3145c7e82fc9acbd09f`
and `eb5ab443661b9a93447c8a2df8e96105fe1023c84645bb1970b4340437636fa7`.
The sweep bytes match the earlier exploratory run exactly. The 1 kHz
last-step exterior change meets the named 2% pressure-equivalent
criterion. The larger interior-observable changes remain retained
diagnostics; `strict_broadband_product` tests the final-step exterior
quantities at every required frequency. The seven-frequency gate was not
run on this ladder, so the broadband criterion remains unproven and no
optimum was promoted. At 16 kHz and the retained 343 m/s sound speed,
one wavelength is 0.02144 m; the finest imported mesh has maximum
tetrahedron edge 0.03905 m (1.82 wavelengths). Reusing this ladder for
the top-band solve would not provide meaningful spatial resolution.

A subsequent 2 kHz diagnostic on the same checked
0.04/0.03/0.02 m Gmsh ladder used the standalone gate with
`--diagnostic-frequency 2000`, 16 Rayon workers, and a 1,200 s
process limit. It exited at that limit (`timeout` status 124) before
writing a sweep or gate report. No 2 kHz convergence error can be
inferred. The gate binary SHA-256 was
`1b9217479ac6f9c728bd2698ce6e7352b06f417b154029638a9d48dd0f74be0b`;
the product modeling and gate-example sources were unchanged from the
clean 1 kHz revision `4560c7a2`. This bounded failure and the 16 kHz
mesh-resolution limit leave the seven-frequency physical gate open.

An isolated 1 kHz rerun of that same checked three-mesh ladder disabled
per-iteration exact-residual evaluations in the reference FGMRES solve.
FGMRES still checks the true residual before accepting convergence, and
the product solve independently checks its coupled residual. The full
`broadband_mesh_reference.json` matched the clean `4560c7a2` baseline
byte for byte (SHA-256
`eb5ab443661b9a93447c8a2df8e96105fe1023c84645bb1970b4340437636fa7`).
The sweep fell from 455.553 to 413.455 s (9.24%); the isolated trial
retains timing instrumentation, so this is a diagnostic comparison, not
a clean-commit performance claim. Its ignored report and sweep are in
`target/phase-b6-gmsh-1khz-exact0-trial/`. The physical convergence
result is unchanged and the seven-frequency gate remains open.

The same 2 kHz medium Gmsh mesh exposed the reference solver's
80-vector restart limit: with per-iteration exact checks disabled,
it was still at a 1.86e-10 residual after 15,760 of 16,000 allowed
iterations when a 600 s diagnostic expired. An isolated 160-vector
restart with the same total iteration cap converged on that mesh in
309 Krylov iterations and 9.266 s of solve time, at an 8.60e-11 true
residual; operator assembly took 136.208 s in that trial. The
field-split setup took 0.019 s. The restart and exact-check settings
are now the compressed product reference defaults.

A clean rerun on signed revision `d7d19f21` solved the 1 kHz checked
three-mesh ladder in 385.363 s, versus 455.553 s on clean revision
`4560c7a2` (15.41% less wall time). Every retained non-residual numeric
field agreed to within 6.16e-10 relative difference; the final-step
far-field error remained 0.971%. Its ignored report and sweep are in
`target/phase-b6-gmsh-1khz-restart160-clean-d7d19f21/` (SHA-256
`a81d83674ca0248d2859fa4292c657c9dc994802d72e677021b3f054c275b5af`
and `fe75cf93be9a985b67266c00784efb9cd8d26d67cd17a1cf4ee876581cc1e5ee`).

The clean `d7d19f21` 2 kHz run completed that same ladder in 545.662 s;
all three coupled relative residuals were at or below 9.43e-11. Its
final-step on-axis SPL changed from 89.862 to 100.803 dB and 60-degree
SPL from 87.197 to 96.160 dB. The final-step exterior pressure-equivalent
change was 252.44%, far above the 2% acceptance limit. This is physical
mesh nonconvergence, not an algebraic solve failure. The ignored report
and sweep are in `target/phase-b6-gmsh-2khz-restart160-clean-d7d19f21/`
(SHA-256 `b3d6b3aaece44f07a0a2e7c214b94d21d451939f08738c4805e02908fcef2d9f`
and `c84910f827c1e06d94232788691c5598a97b37932ff16cd40a3c58681173a74d`).
Both diagnostics intentionally cannot pass the seven-frequency gate;
the 2 kHz result requires a finer physically resolved ladder before
any saved candidate can be promoted.

The standalone gate now accepts one-based `--diagnostic-mesh INDEX` to
solve only the selected level of a validated ladder. It writes
`single_mesh_reference.json` and a report that always states
`diagnostic_only: true` and `passed: false`; this allows a costly fine
mesh to be diagnosed without rerunning the coarser solves. A 1 kHz
coarse-mesh trial matched the same point in the clean three-mesh sweep
exactly, reached a 9.30e-11 coupled residual in 55.084 s, and retained
its ignored output in `target/phase-b6-singlemesh-cli-trial/`.

Checked 0.015 and 0.0125 m Gmsh levels for the saved candidate have
10,481/14,817 nodes, 52,865/76,835 tetrahedra, and measured maximum
edges of 0.02980/0.02637 m. Both preserve the 0.020 m³ cavity volume
and marked driver areas. The 2 kHz single-mesh diagnostics first showed
that the 0.02→0.015 m final-step exterior change was still 2.738%,
set by 60-degree SPL. The 0.015→0.0125 m step fell to 1.514%.

A clean full 2 kHz run on signed revision `8f9e9434` retained the
0.02/0.015/0.0125 m ladder and independently confirmed the 1.514%
final-step exterior pressure-equivalent change, below the 2% limit.
All three coupled residuals were at or below 1.00e-10. The interior
observable maximum on the final step remained 5.142%, and the maximum
over both steps was 19.534%; these are retained diagnostics rather than
the named exterior acceptance metric. The run took 1,105.497 s and
peaked at 4,328,368 KiB RSS. Its ignored report and sweep are under
`target/phase-b6-gmsh-2khz-finer-ladder-clean-8f9e9434/` (SHA-256
`15a9cfaf896502b422d43a0a9033f0c7a2fe95ae6dd323d250e3577d3719f169`
and `408d85112bc15a7f4ac6dba96d0abc1542e89506478d66455690624e23844037`).
This established the 2 kHz final-step exterior criterion only. At that
point six other required frequencies and a physically resolved 16 kHz
ladder remained open; no saved candidate was promoted.

The frequency-adaptive B6 path now combines independently refined
single-frequency product sweeps without discarding any retained mesh,
interface, residual, or far-field evidence. The broadband validator
still requires all seven named frequencies, strict volume-edge refinement,
and at most 2% pressure-equivalent change in the final-step exterior
quantities. The new `phase_b_combine_broadband_gate` example verifies
each input's saved model SHA-256, clean source revision, and agreement
between the report's resolved meshes and the retained ladder before
combining them. It records an incomplete verdict without promoting a
candidate. Two focused broadband validator tests pass, including distinct
per-frequency mesh identities, the legacy common-mesh invariant for other
gates, missing-frequency rejection, and duplicate-frequency rejection.

On clean signed revision `6384e3ed`, the saved two-driver candidate was
solved at 200 and 500 Hz on the checked 0.04/0.03/0.02 m Gmsh ladder
(2,183/3,085/6,205 cavity nodes). Both single-frequency diagnostics
returned the expected nonzero gate exit because they cannot prove
broadband coverage; their physical solves completed and the retained
relative residuals were below 1e-10. The 200 Hz sweep took 298.337 s,
peaked at 1,077,012 KiB process `VmHWM`, and changed the final-step
far-field quantities by 0.458%; its maximum adjacent product-observable
error was 0.228%. The 500 Hz sweep took 313.893 s, peaked at
1,084,604 KiB, and changed the final-step far-field quantities by
0.293%; its maximum adjacent product-observable error was 0.864%.
Ignored report/reference SHA-256 pairs are
`68ca090fd4176b73232dd40422d8b0bca5cc42e9d45843057aa24a65a6bf89c5` /
`1117e9230061752d45790d3929bcea59c8ff397f0dd70158919157e54246452a` for 200 Hz and
`802e2d74b062fc39b6dcf896c8c9096fbfba7512d5e8237b08747402e570dbe3` /
`112e78558ff5b2b654a39e928138a3c2f81f98ad997ebc7d107d6e85add6dd77`
for 500 Hz, under `target/phase-b6-gmsh-{200,500}hz-adaptive-clean-6384e3ed/`.

The clean adaptive combiner then joined those two reports with the earlier
clean 1 and 2 kHz reports, which share the same saved model hash. It retained
four individually measured final-step exterior changes of 0.458%, 0.293%,
0.971%, and 1.514%, respectively. The largest retained relative residual
was 1.00e-10. Its `interior_dofs` summary is the maximum of the four finest
meshes (14,817); the four mesh ladders retain their individual node counts.
The report explicitly failed on the missing 4 kHz point; 8 and 16 kHz are
also unmeasured. The ignored combined report and reference under
`target/phase-b6-adaptive-200hz-2khz-clean-6384e3ed/` have SHA-256
`f93c819e1079a5ca624e5400a4885e0d7c459c3e95cffe0fae02bf47e6c4275a` and
`6084e82496548a23f59f4a22f351a4656a1e7ff92c499aed64960a15853fe7ce`.
No optimum was promoted.

Reproduce the new physical solves and adaptive verdict from `6384e3ed`:

```bash
for hz in 200 500; do
  RAYON_NUM_THREADS=16 cargo run --release --locked \
    -p sonium-sim-speaker --example phase_b_product_broadband_gate \
    --features gmsh -- \
    target/phase-b-product-optimization-25-clean/best_candidate_model.json \
    "target/phase-b6-gmsh-${hz}hz-repro" 0.04,0.03,0.02 \
    --gmsh-meshes target/phase-b-gmsh-cavity-0p04-checked-58664189.msh,target/phase-b-gmsh-cavity-0p03-checked-58664189.msh,target/phase-b-gmsh-cavity-0p02-checked-58664189.msh \
    --diagnostic-frequency "$hz"
done
cargo run --locked -p sonium-sim-speaker \
  --example phase_b_combine_broadband_gate -- \
  target/phase-b-product-optimization-25-clean/best_candidate_model.json \
  target/phase-b6-adaptive-four-frequency-repro \
  target/phase-b6-gmsh-200hz-repro \
  target/phase-b6-gmsh-500hz-repro \
  target/phase-b6-gmsh-1khz-restart160-clean-d7d19f21 \
  target/phase-b6-gmsh-2khz-finer-ladder-clean-8f9e9434
```

Each diagnostic and the four-frequency verdict intentionally exit nonzero
because a single frequency or an incomplete frequency set cannot pass the
seven-frequency gate; their JSON reports retain the physical results.

### 2026-11-15 high-frequency solve diagnosis

On clean signed revision `e6aedea3`, a 4 kHz diagnostic used the checked
0.02/0.015/0.0125 m Gmsh ladder and 16 Rayon workers. Its first (0.02 m)
mesh failed the compressed product reference after all 16,000 allowed
FGMRES iterations; the independently recomputed relative residual was
`9.9967218273644e-1`. No second or third mesh was solved, and no 4 kHz
mesh-convergence result exists. The run spent 1,457.501 s in the attempted
sweep and reached 1,596,692 KiB process `VmHWM`. The ignored
`target/phase-b6-gmsh-4khz-adaptive-clean-e6aedea3/gate_report.json`
(SHA-256 `10c36f2c89680b7cf992e8963c38a02ef76c2f9f9c698cab1f78ed81d235172d`)
records `worktree_clean: true`, the exact revision, and the failed mesh and
frequency. It has no `broadband_mesh_reference.json` because the physical
solve stopped before a sweep point could be retained.

An isolated, uncommitted diagnostic substituted the existing checked ILUTP
factor for the cavity ILU(0) and requested only the first 4 kHz mesh. It
produced no solution or residual report within a 1,200 s wall cap (exit
124). The source change was reverted; this timeout does not establish an
ILUTP convergence result. Its ignored log has SHA-256
`03e8b8bdf16a40ddb3fae58be6beae11a4cb56698356826d6bf690b2c20e2f3c`.

A second, uncommitted single-mesh diagnostic substituted checked sparse LU
for the cavity block while retaining the compressed exterior and port
field split. On the same 6,205-node, 29,975-tetrahedron 4 kHz mesh, the
coupled solve reached a `7.50857e-11` true relative residual in one
FGMRES iteration; the attempted sweep took 413.213 s. This is a solved
point, not a three-level convergence result. The diagnostic-only report
and retained point under `target/phase-b6-gmsh-4khz-sparse-lu-mesh1-trial/`
have SHA-256 `296e07cdf8d1cd81c5e5c45c06137a97f870e58c293ee9ea873913359e315c88`
and `257336b875fd7f6c0dc83b80cd493efe55c6fa287fa8f8358f405b6d34b8a496`.
The product reference now selects this cavity factor from 4 kHz upward;
lower-frequency product and generic acoustic field splits retain ILU.
The coupling library's 13 tests and the focused dense/compressed product
parity test pass.

The clean signed `1720894e` rerun solved the full 0.02/0.015/0.0125 m 4 kHz
Gmsh ladder in 641.974 s, with 4,750,472 KiB process `VmHWM`. The three
interior true residuals were at most `2.294e-13`; exterior residuals were at
most `9.420e-11`. The adjacent maximum product-observable changes were
34.40% and 79.26%. The final far-field pressure-equivalent change was
**28.23%**, so this physically solved ladder fails the named 2% criterion.
Its ignored `target/phase-b6-gmsh-4khz-sparse-lu-clean-1720894e/`
reference and report have SHA-256
`9fbad2fcc24392bef4464bb9dae4b7ebf5e6a2f6651b8f55edb438c59db807d0`
and `01dfa6ef59e4ed72b0c963e50ffd5a8a994101f440202014af1f734ffaae3b6a`;
the report records the clean revision and all three resolved mesh identities.
The single-frequency diagnostic exits nonzero by design and adds no 4 kHz
point to a passing broadband gate.

`phase_b_combine_mesh_levels` now validates clean, same-revision
`--diagnostic-mesh` outputs for one canonical frequency and reconstructs a
three-or-more-level ladder. It checks the model hash, medium, drivers,
provenance, mesh fingerprints, counts, and measured edge refinement. The
combined reference can feed `phase_b_combine_broadband_gate`, so a failed
expensive level does not erase earlier solved levels. Against the saved clean
1 kHz Gmsh ladder, the recombined JSON reference equaled the original; a
source-revision mismatch was rejected. Use one `--diagnostic-frequency` and
one `--diagnostic-mesh` index per run, then pass the three output directories
in increasing mesh-index order. Combining only one frequency remains a
diagnostic and exits nonzero.

### Finer 4 kHz ladder and import scaling

Three clean single-mesh solves at signed `cd0c6d38` used the checked
0.0125/0.010/0.008 m Gmsh ladder and 16 Rayon workers. Their interior node
counts were 14,817/24,186/41,895; solve timers were
154.297/304.601/1,083.626 s; maximum true residuals were
`8.499e-11`/`9.761e-11`/`9.569e-11`. The combined physical reference reports
107.09% and 95.25% adjacent maximum product-observable changes and a
**7.641%** final far-field pressure-equivalent change. It still fails the
named 2% criterion. The ignored combined reference and report under
`target/phase-b6-gmsh-4khz-fine-combined-clean-cd0c6d38/` have SHA-256
`df0b087e8563904f1f3dd992bfa8cc71b2390ba0a0993be7048f3f1264c7276f`
and `5f610b95924fb8e0f187f33e4c32844d0b8eca005e284d1cd68f907a38c0e548`.
The report retains each input's reference/report hash and records a clean
worktree. These are individual solves under overlapping shared-host load, so
the timings are not a controlled scaling ratio.

Three earlier finer-mesh attempts were stopped before writing reference
points when import was found to scan every tetrahedron separately for each
Gmsh boundary face. Commit `cd0c6d38` indexes requested faces and edges in
one volume pass, preserving the first owning element. The `mshio`-enabled
mesher tests passed 6/6, including a new shared-face/curve-edge ownership
test, and the Gmsh product gate compiles. Its clean 0.0125 m point exactly
matches the old clean point's retained far-field and monolithic evidence.

An isolated dirty-worktree trial changed only the cavity factorization from
simplicial to supernodal sparse LU. At 14,817 and 41,895 nodes its solve
timers were 98.720 and 447.170 s versus 154.297 and 1,083.626 s in the
clean simplicial runs. Its true residuals stayed below `1e-10`, and all
three far-field quantities differed by less than `2e-13` dB from the matching
clean points. Shared-host load differs across runs; these single samples do
not establish a speedup interval. Trial reports are ignored under
`/tmp/sonium-b6-supernodal-4khz-mesh1-trial/` and
`/tmp/sonium-b6-supernodal-4khz-mesh3-trial/` (report SHA-256
`e9714f23622178392fd6fb4ab7bf7bb2bb217d277f38d28c970cc75cea107d63`
and `314a9e5c5f76befba7b2b7e90481525ad183eb14553034cdf65bdaa576f1a186`).
Commit `6a36e363` selects the checked supernodal backend for this product
factor. The coupling library's 13 tests and focused product
dense/compressed parity test pass.

Four clean single-mesh solves at signed `613114d3` used the checked
0.0125/0.010/0.008/0.006 m ladder, with 14,817/24,186/41,895/91,774
interior nodes and solve timers of 104.835/189.073/454.115/1,700.191 s.
Each independently recomputed true relative residual was below `1e-10`.
The first three points reproduce the earlier 7.641% final far-field change
to numerical precision. Adding the 91,774-node point gives a **33.461%**
0.008→0.006 m far-field change and 45.986% adjacent maximum product-observable
change; the four-level maximum is 107.087%. This finer physical point
therefore still fails the named 2% criterion. The ignored combined report
and reference under
`target/phase-b6-gmsh-4khz-supernodal-four-level-clean-613114d3/`
have SHA-256 `181cdde2bd5f4d851041074823147a53c1186018bfd54e008d8c1691eb81fe6f`
and `ef70acd268eb88d3c70f72465f655d4ea58c0f08fd47f269bb62b4416b5b6cff`.
The report retains the four input hashes and clean source revision. The
91,774-node run was capped at 120 GiB virtual memory and two hours wall;
it completed within both bounds. These concurrent single runs do not form
a controlled performance comparison.

For subsequent physically resolved ladders, the checked Gmsh generator
produced 0.010/0.008/0.006 m cavity meshes with 24,186/41,895/91,774 nodes,
129,487/230,373/520,908 tetrahedra, and measured maximum edges
0.02157/0.01741/0.01310 m. Each retains the 0.020 m³ cavity volume and
marked driver patches. Their ignored JSON manifests have SHA-256
`100a56c94948b632f3959e7bcaabe63a8b69797a5e3806891b3a13a5ddf8935b`,
`094313831a00f8e45ddb070ea39b5f84c7fd1eeae8717235685c9a7813a43e16`,
and `88cbc5ea6232d78a9458a993a0c7e2057f068d053d9c6ae7d6608b9187fc02bd`,
respectively. A further 0.004 m checked Gmsh mesh has 274,465 nodes,
1,608,253 tetrahedra, and a 0.008584 m maximum edge; its ignored mesh has
SHA-256 `032b83ef38240e9fb76f2073b30750a07fd22d0f0839b3e9ab94120dfc57d1a3`.
The 0.004 m mesh remains a geometry check only. The 0.010, 0.008, and
0.006 m meshes have solved 4 kHz points above. No 8 or 16 kHz field solve
on these meshes is claimed. The seven-frequency promotion gate remains
unpassed.

### Fifth 4 kHz physical mesh level (2026-11-15)

The checked 0.005 m Gmsh mesh has 148,590 nodes, 857,467 tetrahedra, and a
0.010813 m measured maximum edge. Its fluid volume is 0.020 m³, and its
driver patches are marked. The ignored mesh has SHA-256
`5c94e2b59758d8ae098078d3724c134cfc0261bc661d45b190b61d0caf07ae0b`;
the ignored JSON manifest has SHA-256
`245d69bc08d8cd5be38622f38f50c49b951e2ad267fee9041dd2a2a64312a54f`.

A clean single-mesh run from signed revision `613114d3`, using the same
saved model and four preceding mesh identities, completed the 4 kHz solve
in 3,047.042 s. Its independently recomputed interior and exterior relative
residuals were `1.416e-13` and `9.112e-11`. The process was bounded by 170
GiB virtual memory and two hours wall; its highest sampled resident memory
was 119,308,172 KiB (113.8 GiB), which is a sample rather than a process
high-water measurement. The ignored single-mesh report and reference under
`target/phase-b6-gmsh-4khz-supernodal-mesh5-clean-613114d3/` have SHA-256
`de28ac16c06cbed987f77b592bdce42254ede5ad19611ed843a5403dd877d2de`
and `a9e32d20519b4b7feb8a66a429cea0a825a43f69145b5259ddc7443ab887d2fb`.

Combining all five clean, same-revision single-mesh points gives a **1.842%**
0.006→0.005 m far-field last-step change, below the named 2% limit. The
latest adjacent maximum product-observable change is **6.283%**; the earlier
adjacent changes are 107.087%, 95.246%, and 45.986%. The full-ladder
maximum remains 107.087%. The ignored combined report and reference under
`target/phase-b6-gmsh-4khz-supernodal-five-level-clean-613114d3/` have
SHA-256 `65db04dc4e259bac363d16ba285bc0a96f7009645e26f0ecd4f397d4c61247b5`
and `d8704347eb0fbe8d1a96e4dfbec1f78845bba672a2be8e34d075245a318add16`.
The combiner exits nonzero by design because one frequency cannot pass the
seven-frequency broadband gate. No 8 or 16 kHz physical field point or
candidate promotion follows from this diagnostic.

### Compressed cavity factor and sixth-mesh bound (2026-11-15)

Signed revision `b6b79d7b` selects a multifrontal BLR cavity factor at
4 kHz and above, with a `1e-8` factor tolerance. The coupled FGMRES solve
still checks its independently recomputed true residual. The 13 coupling
library tests, the focused dense/compressed product parity test, and the
product gate example build passed. The BLR factor is a preconditioner, not a
replacement for the physical mesh-convergence check.

Five clean 4 kHz single-mesh solves from that revision used the same checked
0.0125/0.010/0.008/0.006/0.005 m Gmsh ladder and saved candidate. The
14,817/24,186/41,895-node points ran on the authorized `spin.local` i9-9900K
CPU host; the 91,774/148,590-node points ran locally. Their solve times were
132.905/255.619/558.958/1,126.539/1,932.366 s. All five reports record
the same model hash, signed source revision, and clean worktree; their
maximum independently recomputed relative residual was below `1e-10`.
The 91,774- and 148,590-node far-field values differ from the matching
supernodal LU references by at most `4.3e-14` dB across the three retained
quantities. These runs used different machines and shared-host loads, so
their durations are not a controlled speedup comparison.

The combined five-level reference again gives a **1.842%** last-step
far-field pressure-equivalent change at 4 kHz. The latest adjacent maximum
product-observable change is **6.283%**, and the full-ladder maximum is
107.087%. The ignored combined report and reference under
`target/phase-b6-blr-five-level-clean-b6b79d7b/` have SHA-256
`a46226dd34fb40a47f2a2bfe79520fcad3ea4007e18241163bdb4d3c30dbdc70`
and `0f6d39e7117146e45bbf73a159ead12747fe33`, respectively.
The combiner exits nonzero because this is a single-frequency diagnostic;
no broadband promotion is claimed.

The next checked 0.004 m Gmsh level has 274,465 nodes, 1,608,253
tetrahedra, and a 0.008584 m maximum edge. A clean `b6b79d7b` 4 kHz
single-mesh attempt with 16 Rayon workers and a 175 GiB virtual-memory cap
stopped during factorization after 36 minutes: an allocation of
145,794,888 bytes failed. The last sampled resident memory was 156,255,276
KiB. It wrote no reference point, so there is no sixth-level convergence
measurement. The ignored log is
`target/phase-b6-blr-mesh6-clean-b6b79d7b.log`. The seven-frequency
physical gate remains open, and no optimum has been promoted.

An isolated `spin.local` trial relaxed the BLR factor tolerance to `1e-5`
on the 91,774-node 4 kHz mesh. It completed in 1,726.115 s with a
`9.034e-11` coupled true residual; its three far-field values agreed with
the clean `1e-8` point within `1.6e-14` dB. `/usr/bin/time -v` measured
45,922,268 KiB peak resident memory. The corresponding clean `1e-8` run
on the other host was sampled near 46,425,828 KiB; these different hosts
and sampling methods do not demonstrate a useful memory reduction. The
trial worktree was dirty by design, and the production tolerance remains
`1e-8`. Its ignored report, reference, and log are under
`target/phase-b6-eps1e5-mesh4-trial/` and
`target/phase-b6-eps1e5-mesh4-trial.log` (SHA-256
`5835e9a3feb8fb83e61a824f167b5e594cb3461c40367b41c9e053f919204a73`,
`cc90be1b12ef4181acb9f8a7ca6b0e025248d00339bd14dbc02d85e902165dac`,
and `26d06aa8efec61a1720f565093377c46142b58ee0cd020696e11fafd6f87c244`).

An eight-worker retry of the 274,465-node point used a separate clean
`b6b79d7b` worktree and the same 175 GiB virtual-memory cap. It stopped
during factorization after 1:11:23 when an allocation of 327,899,664 bytes
failed. `/usr/bin/time -v` measured 179,032,404 KiB peak resident memory.
No field or sixth-level reference was written. Lower worker concurrency
therefore did not clear the memory bound. The ignored log
`target/phase-b6-blr-mesh6-8threads-clean-b6b79d7b.log` has SHA-256
`dbc47138d98b21a36792cf7cff15b7d72064310e6b3efd6fad4b928d9532705d`.

Two isolated lower-memory preconditioner trials were rejected. Pivoted ILUT
with drop tolerance `1e-5`, fill factor 20, and relative pivot tolerance
`1e-10` reached the 900 s process limit on the 14,817-node 4 kHz point
without writing a field result; peak resident memory was 3,788,020 KiB.
The clean BLR point on the same CPU host completed in 132.905 s. The ignored
ILUT log `target/phase-b6-ilut-mesh1-trial.log` has SHA-256
`f150453d3fc05a21e3c6b56e4a52e6d200e3b23bbbd66d6f027355b0539eb21f`.
A `PanelKind::NestedLr` factor at the production `1e-8` tolerance reached
47,790,244 KiB resident memory on the 91,774-node point after 36:26,
exceeding the 45,922,268 KiB peak of the earlier `1e-5` BLR trial on that
host. It was stopped without a field result because it had not demonstrated
a memory saving. Its ignored log
`target/phase-b6-nestedlr-mesh4-trial.log` has SHA-256
`692b38f980298bf8eb6c9833033fdbd70df065b6857b76763d00e45606d3f8cb`.
Neither trial changed production code or established a convergence value.
The seven-frequency physical gate remains open; no candidate was promoted.

An isolated shifted-Laplacian AMG trial also kept the physical FEM matrix
and coupled true-residual check intact. It assembled `K - (1+0.5i)k²M` for
the cavity preconditioner, using the existing Helmholtz AMG profile, and
retained the same compressed exterior field split. The trial compiled, then
ran the saved 14,817-node 4 kHz mesh with eight Rayon workers, a 25 GB
virtual-memory cap, and a 600 s wall cap. It reached the wall cap without a
field result (exit 124); `/usr/bin/time -v` recorded 3,674,576 KiB peak
resident memory. This provides no coupled convergence, full-solve memory
bound, or useful runtime. The separate trial worktree
`../tmp/sonium-b6-amg-trial` holds the uncommitted source; production remains
on BLR. The sixth mesh and seven-frequency gate remain open.

### First physical 8 and 16 kHz ladders (2026-11-15)

Clean signed revision `3fee4bb1` solved the saved product candidate on the
checked 0.0125/0.010/0.008 m Gmsh cavity ladder at both 8 and 16 kHz.
The three meshes have 14,817/24,186/41,895 interior nodes, 76,835/129,487/
230,373 tetrahedra, and maximum edges 0.02637/0.02157/0.01741 m. All six
compressed coupled solves completed with independently recomputed maximum
relative residuals below `1e-10`. Their solve timers were 122.473/230.936/
536.118 s at 8 kHz and 136.287/265.727/624.541 s at 16 kHz; mesh-2 and
mesh-3 arms overlapped on the shared host, so these are not scaling ratios.
Peak RSS across the six `/usr/bin/time -v` records was 15,942,832 KiB.

The clean combiner retained final-step far-field pressure-equivalent changes
of **13.742% at 8 kHz** and **31.421% at 16 kHz**, against the 2% limit.
The maximum adjacent product-observable changes across each full ladder were
116.436% and 98.106%. At 8 kHz, on-axis SPL moved 83.407 → 112.435 →
113.554 dB; at 16 kHz it moved 108.375 → 119.708 → 117.335 dB. These are
physical solves but not converged high-band evidence. The 0.008 m mesh's
0.01741 m longest tetrahedral edge is still about 0.81 wavelengths at
16 kHz in 343 m/s air. Each single-mesh report records the same model hash,
clean source revision, mesh identity, true residual, and retained far-field
quantities. The combined reports under
`target/phase-b6-blr-{8,16}khz-three-level-clean-3fee4bb1/` retain hashes
of all six inputs. Their report/reference SHA-256 pairs are
`82cabe461e60c20404592c4a36ebbb16cb46dbd5c9fb5cf34a979f6a4db47421` /
`a1d1cbb3e9508a67700ba39c3302a1c83e01afdd35d4ec977f4f7299255c3d3a`
and `9c8a7171c782e98a07af378ffe4b562ad581eafcf8b36b0366c1881efb9648da` /
`3e45612af35dfdfaac846a651fb08dfde6112c5a089336db8244693aa510b49c`.
The single-frequency combiners exit nonzero by design and did not promote an
optimum. Finer 8 and 16 kHz ladders and a lower-memory cavity solver remain
necessary for the seven-frequency gate.

### B6 ORAS cavity-factor trial (2026-11-15)

An isolated worktree at `../tmp/sonium-b6-oras-trial` replaced only the
interior BLR factor in the pressure/port field split with complex ORAS. It
used automatic subdomains, one overlap layer, and the physical 4 kHz
wavenumber `2π × 4000 / 343` rad/m. The FEM matrix, compressed exterior,
coupled FGMRES, and independently recomputed true-residual check stayed in
place. The trial compiled in release mode with the Gmsh feature.

On the saved 14,817-node 4 kHz Gmsh mesh, one-level ORAS reached a 600 s
wall limit without writing a field point. Adding the default GenEO coarse
space also reached a 600 s limit without a field point (exit 124), with
3,681,160 KiB peak resident memory under a 25 GiB virtual-memory cap and
eight Rayon workers. The GenEO timing log is ignored at
`target/phase-b6-oras-geneo-4khz-mesh1-trial-aa7f5a8c.log` (SHA-256
`9468d4078e807f72a174390c50714915a2c4fcc11f6f7513093929a2068d7309`).
The matching clean BLR solve completed in 132.905 s. Neither ORAS variant
demonstrated a usable lower-memory coupled solve; neither changed production
code or supplied mesh-convergence evidence. The seven-frequency gate remains
open.

### B6 out-of-core MUMPS cavity trial (2026-11-15)

The installed sequential complex MUMPS 5.6.2 library was tested through an
isolated native shim in `../tmp/sonium-b6-oras-trial`. It factors the actual
complex FEM cavity CSR with unsymmetric ordering and `ICNTL(22)=1`
(out-of-core); the physical matrix, compressed exterior, coupled FGMRES, and
independent true-residual check are unchanged. This is an experimental,
uncommitted solver path, and its references mark the worktree dirty.

The 14,817-node 4 kHz cavity matrix has 207,867 nonzeros. Its ignored Matrix
Market export `target/phase-b6-fem-4khz-mesh1-aa7f5a8c.mtx` has SHA-256
`5bd7a93cefae99fa3e1843804105344b2a3d092cb90af12b79736ddccea6b31b`.
A standalone out-of-core factor/solve took 0.57 s, reached 48,556 KiB peak
resident memory, and recovered a known all-ones solution with `9.74e-13`
relative error. The complete coupled mesh-1 diagnostic took 142.670 s and
3,673,088 KiB peak resident memory. It converged in one FGMRES iteration
with `8.499e-11` independently recomputed relative residual. The three
far-field quantities matched the clean BLR reference within `8.6e-14` dB.
Its ignored reference and gate report under
`target/phase-b6-mumps-4khz-mesh1-coupled-trial/` have SHA-256
`7ee26fd2a5254467f339591744f2adcb2077dc2f2ef83bd7b091011897415cf9` and
`ed0e104c78d10b71a053086993f1e9e001a114aae8624624ea9148166fcfb136`.

The 91,774-node mesh-4 cavity has 1,351,256 nonzeros and 34,120 boundary
faces. A 25 GiB virtual-memory cap stopped the coupled run before the MUMPS
factor was called, after 13:31 at 25,283,784 KiB peak resident memory.
With a 75 GiB cap, MUMPS factored the cavity in 4.869 s and the full field
split completed in 8.091 s. The complete physical diagnostic took
1,713.711 s, peaked at 42,253,596 KiB resident memory, and converged in one
FGMRES iteration with `9.031e-11` true residual. Mesh fingerprints matched;
the three far-field quantities differed from the clean BLR reference by at
most `2.9e-14` dB. The ignored reference, report, and timing log under
`target/phase-b6-mumps-4khz-mesh4-coupled-75g-trial/` have SHA-256
`802c40927619aeff5b53ecd5d2529f0442cb2cc0a3fb5261fd6a0a651d5d0a3e`,
`9cb0cc444f19cd1972f42d0324eb9920c141ed4fb30a43a95254680071006c66`, and
`312060268032e43adfeac6c8b361e28f2f0ec2927d1c599a4494d9169107bee8`.
These runs show that the cavity factor can be inexpensive while exterior
assembly and coupled field evaluation dominate this size. With eight workers
and a 175 GiB virtual-memory cap, the same isolated MUMPS path completed the
274,465-node, 1,608,253-tetrahedron sixth 4 kHz mesh in 5,410.906 s. MUMPS
factored the cavity in 23.763 s, and the coupled solve reached a `9.290e-11`
true residual in one FGMRES iteration. `/usr/bin/time -v` measured
165,453,076 KiB peak resident memory. The measured maximum tetrahedron edge
was 0.008584 m. The far-field on-axis/60-degree/directivity quantities were
107.7713/83.8835/14.0946 dB. Relative to the clean 148,590-node fifth
point, the same `ProductFarFieldQoi::pressure_equivalent_change` formula gives
a **12.123%** final-step far-field change; the same retained-observable
formula gives **12.573%**. Both exceed the 2% criterion. This is a dirty
single-mesh trial, so the clean same-revision combiner cannot admit it and no
promotion is claimed. The ignored report, reference, and timing log under
`target/phase-b6-mumps-4khz-mesh6-coupled-175g-trial/` have SHA-256
`1c2a2ae4cc00b9fa83bf23d1d0ca3b76e8093ff4bf5fb13a3a7b980cd7a8880e`,
`4788f1cda3abc437e78ba9cd2886e9f735e630126c3f80dcb5d8b98ca5866f72`, and
`f0fa0c9c63464639609983cdc139a5dc3b8b6cfa737e07f3acbd00ccc6520ffa`.
The seven-frequency physical gate remains open.

### B6 sealed-driver basis and hierarchical-target trial (2026-11-15)

The opt-in implementation in SSH-signed `b77c795e` groups exterior targets
hierarchically while retaining disjoint source leaves. Set
`PHASE_B6_HIERARCHICAL_TARGETS=1` to select that partition. For a sealed
product at 4 kHz or above, a second opt-in path constructs one exact stabilized
TBEM right-hand-side column per driver and applies those columns directly in
the coupled forward, transpose, and Hermitian operators. It avoids storing a
separate exterior velocity H-matrix and uses a pressure-only field split;
`PHASE_B6_DRIVER_BASIS=1` selects it.
The coupled FEM/BEM system, physical mesh, and independently recomputed true
residual remain intact. Focused tests passed for cluster partitioning, exact
right-hand-side parity, and all three operator actions. The initial timing
trials below used dirty worktrees; the later clean-commit checks are separate.

On the identical 91,774-node, 34,120-boundary-face 4 kHz Gmsh mesh on
`spin.local` with eight workers, hierarchical targets alone took 1,374.449 s
and 42,539,536 KiB peak resident memory. Hierarchical targets plus the driver
basis took 757.909 s and 24,360,452 KiB peak resident memory, a 1.813×
same-host speedup and 42.7% lower peak memory. The latter converged in one
FGMRES iteration with a `9.0085e-11` coupled true residual. Its three
far-field quantities differed from the clean BLR reference by at most
`1.711e-11` dB; the mesh fingerprint matched exactly. The ignored driver-basis
report, reference, and timing log under
`target/sonium-b6-driver-basis-mesh4-trial/` have SHA-256
`c829a24693eee3f0dfe3a7ca7dc62e775ccd53fdbb6fdce4967ec8902ab92a10`,
`01daee2821016b317ea13e5b475f10702b07c50bd0acf3c374dcff31a297708e`, and
`eba109c622f8f7620674687fddab464402baed1d11eebd286126befcb894ea91`.

The SSH-signed `03d0b2b7` branch repeated the opt-in physical checks from a
clean worktree. At 24,186 nodes, the 4 kHz solve took 124.124 s and
3,901,204 KiB peak resident memory; its true residual was `9.757e-11` and
the maximum far-field difference from the clean BLR point was `8.011e-11` dB.
At 91,774 nodes, it took 710.874 s and 24,353,184 KiB peak resident memory;
its true residual was `9.0085e-11` and the maximum far-field difference was
`1.711e-11` dB. Both mesh fingerprints matched their clean BLR references.
The ignored clean report/reference/log SHA-256 triples are
`d1e6c2a21ef5288a6c23b3a1e28560e4ed5759b1f0e41fe754c4c69b2c6c7bee` /
`3fb41a7bd56ee90d5737dc1e5fedac019536c434233ea99bc17611ca8f04f649` /
`9d309d0dd65143e29f7791b6a1bb000212f5b969974476a8b93984e924e55f01`
under `target/phase-b6-driver-basis-4khz-mesh2-clean-03d0b2b7/`, and
`2848f59d36dbf8d54b9da7d2544a9d7c440b4786df12d0b8ff7026a7c2825797` /
`01daee2821016b317ea13e5b475f10702b07c50bd0acf3c374dcff31a297708e` /
`736254de48773bf275b14715ed440163e0865c4b0572931a162c24a3ca875f78`
under `target/phase-b6-driver-basis-4khz-mesh4-clean-03d0b2b7/`.

The same opt-in driver basis and hierarchical-target path completed a
274,465-node 4 kHz sixth-mesh diagnostic on `spin.local` with eight workers,
the BLR cavity factor, and a 115 GiB virtual-memory cap. It took 2,919.553 s,
peaked at 105,331,220 KiB resident memory, and reached a `9.248e-11` coupled
true residual. Its mesh fingerprint matched the earlier out-of-core MUMPS
sixth point, and all three far-field quantities agreed within `1.421e-11` dB.
The previous MUMPS point ran on another host, so those two durations are not
a controlled speed comparison. The sixth-level physical change remains above
the 2% gate. This remote source snapshot was dirty; the ignored report,
reference, and timing log under `target/sonium-b6-driver-basis-mesh6-trial/`
have SHA-256
`4dba8f6ad8ce98cf323adddbd9a7cba342d2d3e017fa5038b79b1cda09d79669`,
`db3c4c027821b2e90db5fcffd3cd1f0c232caf7b30f04203a3ce6d65e981ce97`, and
`2ecafc756f1f60a6185c96687d18c61c14230c3d0608b05c1a4c2b97a1dee0ca`.

The combined driver-basis and out-of-core MUMPS path also passed a physical
24,186-node 4 kHz smoke run on the same Gmsh fingerprint as the clean BLR
mesh-2 point. Its coupled true residual was `9.755e-11`, and the three
far-field quantities differed by at most `8.015e-11` dB. It took 129.677 s
and 3,295,864 KiB peak resident memory while the much larger sixth-mesh job
ran concurrently; no controlled timing comparison is inferred. The ignored
report, reference, and log under `target/phase-b6-mumps-basis-4khz-mesh3-trial/`
have SHA-256
`b5fd5c2ffb69ded40c9d4df28e81109bfeafdc020c7414584b28f87fae0329a7`,
`d256394a8957c3b0ed1ad1b44695cc045cbc6af6dc73d3c4f164f66c89d300cc`, and
`38dff0c49db9082046b3f853a082073ad064b3ab133fa26d8a50ac0e05afe37d`.

### B6 finer 8 kHz physical point (2026-11-15)

The clean main revision `4f1e5d94` ran the opt-in driver basis and
hierarchical targets on a checked 0.006 m Gmsh mesh at 8 kHz. The mesh has
91,774 interior nodes, 520,908 tetrahedra, 34,120 boundary faces, and a
0.013102 m maximum tetrahedron edge. The coupled solve finished in 749.245 s
with an independently recomputed `8.838e-11` true residual; `/usr/bin/time -v`
measured 24,408,872 KiB peak resident memory. Its geometry fingerprint and
saved model hash match the earlier clean 0.008 m, 41,895-node point.

The 0.008 → 0.006 m final-step far-field pressure-equivalent change is
**43.848%** against the 2% gate, and the largest adjacent retained-observable
change is **82.204%**. On-axis SPL moved 113.554 → 110.396 dB. This is a
clean single-mesh diagnostic from a later revision; it has not been admitted
to a same-revision combined ladder. It does show that another physical high-band
refinement remains necessary. The ignored report, reference, and timing log
under `target/phase-b6-driver-basis-8khz-mesh4-clean-5e380cf7/` have SHA-256
`99a4fd3a12a228d3b54c764b0f1b25bdfd6b7da2b87ee6ec1b2f7ff3c54d2985`,
`8094d46d158545ebf1e9d3d919c0cd0ee7308393a53b1e37b2e0585e3b742a49`, and
`427c24dea6c1ff253116deb2fa29024da5010542d662b6f9e8b61fc937ecf72b`.
The seven-frequency physical gate remains open.

### B6 finer 16 kHz physical point (2026-11-15)

The isolated opt-in driver-basis and hierarchical-target path completed the
checked 0.006 m Gmsh mesh at 16 kHz on `spin.local`. It has 91,774 interior
nodes, 520,908 tetrahedra, 34,120 boundary faces, and a 0.013102 m maximum
tetrahedron edge. The coupled solve took 1,424.785 s, reached an independently
recomputed `9.472e-11` true residual, and peaked at 24,668,884 KiB resident
memory with eight workers. Its geometry fingerprint and model hash match the
prior clean 0.008 m, 41,895-node point.

The 0.008 → 0.006 m adjacent far-field pressure-equivalent change is
**7.353%**, and the largest adjacent retained-observable change is **19.769%**.
On-axis SPL moved 117.335 → 116.719 dB. The far-field change is smaller
than the preceding 31.421% step but remains above the 2% gate. This source
snapshot is dirty and the point has not been admitted to a clean same-revision
combined ladder. The ignored report, reference, and timing log under
`target/phase-b6-driver-basis-16khz-mesh4-trial/` have SHA-256
`57a29a239838dac3875ee9ac44e3f013e744ed54ba11e66d0466b4e99ed5263d`,
`2b3a65b12f0322cac1da0b9d68fbe148d41e8d5f0b6f2a081bb56d3c31531212`, and
`847f96545bb69d5ea5f82b1fa72223aebbe250fb5706620351a3e49f4ed9a6a8`.
A 0.005 m, 148,590-node 16 kHz diagnostic is running separately. The
seven-frequency physical gate remains open.

### B6 optional out-of-core cavity factor (2026-11-15)

SSH-signed main revision `c998f75d` adds an opt-in sequential MUMPS factor
for the sealed driver-basis pressure split. The normal BLR path remains the
default; `PHASE_B6_MUMPS=1` selects MUMPS when the driver basis is active.
The native shim is compiled separately against matching MUMPS headers and
library and loaded from `PHASE_B6_MUMPS_SHIM`; its build and scratch-directory
instructions are in `native/README.md`. This keeps the normal Rust build free
of a system MUMPS prerequisite. The native complex-CSR test reused one factor
for two right-hand sides and passed. The product modeling crate passed
`cargo check`, and the release product diagnostic built with Gmsh enabled.

From clean signed branch revision `301ca5f6`, the combined MUMPS, driver-basis,
and hierarchical-target path solved the checked 24,186-node 4 kHz physical
mesh in 129.611 s with a `9.755e-11` coupled true residual and 3,319,772 KiB
peak resident memory. The mesh fingerprint matched the clean BLR driver-basis
point exactly; all three far-field quantities agreed within `8.527e-14` dB.
This is a physical parity check, not evidence that the full seven-frequency
ladder passes. The ignored report, reference, and timing log under
`target/phase-b6-mumps-driver-basis-4khz-mesh2-clean-301ca5f6/` have SHA-256
`213541893510a8ea846270bd4fc9655bfe8645e065be5dc532fc92d5655d2767`,
`cac57d6842cf873f4d2fef0d955d057d9daf984a70fea0cc63234d1176fd6006`, and
`c95af591331123297e85b7c0eecc75efe405c1423fa1c3b8ecf6962fdd5d8775`.

### B6 seventh 4 kHz physical mesh (2026-11-15)

The isolated combined MUMPS, driver-basis, and hierarchical-target path
completed a checked 0.0035 m Gmsh cavity mesh with 400,343 interior nodes,
2,364,417 tetrahedra, 93,842 boundary faces, and a 0.007563 m maximum
tetrahedron edge. The model hash is unchanged; the mesh fingerprint is
`gmsh-v1:57d4a115c392cbe120d631c421e2bb4951efcb4cd296a07155b51e1906ce3aa0`.
With eight workers and a 180 GiB virtual-memory cap, the coupled solve took
3,857.413 s, peaked at 116,181,712 KiB resident memory, and reached an
independently recomputed `8.445e-11` true residual. Its far-field
on-axis/60-degree/directivity values were 107.7411/84.0960/14.0925 dB.

Against the previously solved 274,465-node sixth point, the far-field
pressure-equivalent change is **2.477%**, slightly above the 2% criterion;
the largest adjacent retained-observable change is **19.037%**. This is a
dirty isolated source snapshot, so the clean same-revision combiner cannot
admit it. The larger mesh is physical and converged algebraically, but the
4 kHz mesh gate and seven-frequency product gate remain open. The checked
Gmsh mesh, metadata, and generation log under `target/` have SHA-256
`57d4a115c392cbe120d631c421e2bb4951efcb4cd296a07155b51e1906ce3aa0`,
`ca415ed2499e1f05a2c64756c2e95040051a0722757a31235cc85902f203f947`, and
`7da4af9b437794fc943d7ed3575a30dada7c85596c2019207d4265fe02099b51`.
The ignored report, reference, and timing log under
`target/phase-b6-mumps-basis-4khz-mesh7-180g-trial/` have SHA-256
`1008c2f9f5b4af1834ec1a1154488d0388edba78940b174186b758323b50c2e6`,
`504041b752675a34903e5934e8fa39b1a23410ec4f0bf6e17d34a4d277047117`, and
`65cefa85a5ca0bba36f2993cd44369ec04cf8d0d9bb78971a869a43a3ac46094`.

### B6 148,590-node 16 kHz refinement (2026-11-15)

The isolated driver-basis and hierarchical-target path completed the checked
0.005 m Gmsh mesh at 16 kHz on `spin.local`. It has 148,590 interior nodes,
857,467 tetrahedra, 47,062 boundary faces, and a 0.010813 m maximum edge.
The model hash matches the prior 91,774-node point. With eight workers and an
80 GiB virtual-memory cap, the coupled solve took 2,966.880 s, peaked at
46,865,328 KiB resident memory, and reached a `7.910e-11` true residual.

The 0.006 → 0.005 m adjacent far-field pressure-equivalent change increased
to **24.991%**; the largest adjacent retained-observable change was
**77.476%**. On-axis SPL moved 116.719 → 118.657 dB. Both changes exceed
the 2% physical gate. The source snapshot is dirty and cannot enter a clean
same-revision combined ladder. The ignored report, reference, and timing log
under `target/phase-b6-driver-basis-16khz-mesh5-trial/` have SHA-256
`ee07e1eee9d3e606b75b3d04caf65d15aa53eab5aca28ae0cad993f340ebcbca`,
`b31107305d34398bffc44320e8c7c5cf2da41b09078438b6636e71b6b9a0b68e`, and
`7523b30b60e196fa440ac4af2630708002f18897424d8477762008470fdceff6`.
The seven-frequency physical gate remains open.

### B6 148,590-node 8 kHz refinement (2026-11-15)

The isolated driver-basis and hierarchical-target path completed the same
checked 0.005 m Gmsh mesh at 8 kHz on `spin.local`. Its 148,590 nodes,
857,467 tetrahedra, 47,062 boundary faces, 0.010813 m maximum edge, and
model hash match the preceding 16 kHz mesh and the earlier 91,774-node 8 kHz
model. With eight workers and an 80 GiB virtual-memory cap, the solve took
1,601.924 s, peaked at 46,901,772 KiB resident memory, and reached an
`8.353e-11` true residual.

Against the 91,774-node 0.006 m 8 kHz point, the far-field
pressure-equivalent change is **34.769%** and the largest retained-observable
change is **99.361%** (woofer velocity and its interface flow). On-axis SPL
moved 110.396 → 112.987 dB. The algebraic solve passed, but both adjacent
physical errors exceed the 2% gate. The source snapshot is dirty, so it
cannot enter the clean same-revision combined ladder. The ignored report,
reference, and timing log under `target/phase-b6-driver-basis-8khz-mesh5-trial/`
have SHA-256
`4eae71de96e8776e6d0426692e212328cefcc60a142972a6472756a0b097db65`,
`93af97491b2d6b45e1a0aeec9029374f5fdaecb6490db40611e249413c692c5c`, and
`6528cb74309c8d49d96686425e8391a1ca04ce8bbaa814509b2a4f98ae114e82`.

### B6 274,465-node 8 kHz refinement (2026-11-15)

The isolated driver-basis and hierarchical-target path completed the checked
0.004 m Gmsh mesh at 8 kHz on `spin.local`. It has 274,465 interior nodes,
1,608,253 tetrahedra, 72,084 boundary faces, and a 0.008584 m maximum edge.
Its model hash matches the 148,590-node predecessor. With eight workers and
a 115 GiB virtual-memory cap, the solve took 3,813.167 s, peaked at
108,156,688 KiB resident memory, and reached an `8.713e-11` independently
recomputed relative residual.

The 0.005 → 0.004 m far-field pressure-equivalent change is **231.897%**;
the largest adjacent retained-observable change is **106.161%** (woofer
velocity and interface flow). On-axis SPL moved 112.987 → 102.567 dB.
The small algebraic residual and matching model hash leave the 8 kHz
spatial error unresolved, far above the 2% gate. This source snapshot is
dirty and cannot enter a clean same-revision ladder. The ignored report,
reference, and timing log under
`target/phase-b6-driver-basis-8khz-mesh6-trial/` have SHA-256
`5efe528055588c251f5258cd0a88e4cd798bee3d25a6b89474fe39b7f73e5a37`,
`7ec30359b51db15ecb9f902c2a2325a69599da6da9cdc66fc33006c312980bc7`, and
`79cd432c22599397518a11eae6ad88e1a237c2dbfab2165a6fb8a632d08d2afe`.

### B6 eighth 4 kHz mesh resource limit (2026-11-15)

A clean-source diagnostic attempted the checked 0.0032 m Gmsh mesh with
510,095 interior nodes, 3,027,253 tetrahedra, and 0.007240 m maximum edge.
With eight workers, out-of-core MUMPS, and a 180 GiB address-space cap, the
process ran 1:23:24, reached 185,144,432 KiB peak resident memory, then
failed a 540,688-byte allocation at the cap (signal 6, process exit 134).
It produced no solve report or physical observable. The seventh 4 kHz mesh
remains the largest completed point, above the 2% gate. The checked eighth
mesh, metadata, and generation log under `target/` have SHA-256
`af6171625366da8b0a3bd234e370870a4e7a0fa3581853a05f45da5a22555105`,
`ffa0871eb7d9bedeaffaf2f99ae22638a24a99a60bc21864d3aa83cbb13f84e0`, and
`edcf252af4384a9593c8ffc0b11fccb5ba874874091548832f7c8bb4234079e8`.
The ignored failure log `target/phase-b6-mumps-basis-4khz-mesh8-180g-clean-31257ab8.log`
has SHA-256 `3bb91f8a24175f8811b3077401306decc0efe35c83805c7321192405ec503bed`.

A second clean-source attempt from `1a1ed3c3` raised the cap to 190 GiB,
retaining the same mesh and eight workers. After 1:29:52, MUMPS returned
factorization status `-13`; the process exited with status 1 after reaching
192,361,364 KiB peak resident memory. It again produced no solve report or
physical observable. The ignored timing and failure log
`target/phase-b6-mumps-basis-4khz-mesh8-190g-clean-1a1ed3c3.log` has
SHA-256 `171a62abcda7c3122a2fcf4b60d0f028660fe2210283098c24026f6d473d4d7d`.

### B6 quadratic interior acoustic reference (2026-11-15)

The opt-in `--fem-degree p2` path now assembles a six-node triangular
boundary mass on each affine tetrahedral face, couples the driver to the
quadratic edge trace, and reports a volume-weighted quadratic cavity pressure.
The bulk H1 map builds the P2 edge topology once for the full mesh. Small
P1/P2 dense and compressed coupling tests and a quadratic pressure integral
test passed; the release physical gate example compiled with Gmsh support.

A clean-source diagnostic at 8 kHz on `spin.local` used the checked 0.008 m
Gmsh mesh (41,895 vertices, 230,373 tetrahedra, 19,918 boundary faces,
0.017408 m maximum edge). P2 added 282,226 edge pressure DOFs for 324,121
interior pressure DOFs total. Eight workers completed the solve in
1,206.253 s with a 63,460,660 KiB peak resident set and a `7.613e-11`
independently recomputed coupled relative residual. On-axis SPL was
112.103 dB, compared with 113.554 dB on P1 at the same mesh. This is a
single-mesh diagnostic, so it does not establish the 2% spatial gate. The
ignored report, reference, and timing log under
`target/sonium-b6-p2-8khz-mesh1-82b6cbc2/` have SHA-256
`06525b90e807bdb087bfeaea89cd062f8fd8cd052bcac9939b6810666eec2699`,
`82b864fc8987aed0435b7daebe9922c9284395117b38d1a491ed54fb03233ea5`, and
`cef45efd55174250c9425d8a00a9e8a1f1fb36eea331f669b187c24ca17e86bb`.

The same clean source revision `82b6cbc2` completed a second 8 kHz P2
diagnostic on the checked 0.007 m Gmsh mesh: 61,578 vertices, 344,441
tetrahedra, 25,982 boundary faces, 480,587 pressure DOFs, and a
0.014800 m maximum edge. Eight workers on `spin.local` took 2,259.528 s,
peaked at 106,270,068 KiB resident memory, and reached a `9.588e-11`
coupled relative residual. The 0.008 → 0.007 m far-field pressure-equivalent
change is **6.741%** (largest at 60 degrees); the largest retained-observable
change is **25.463%** (woofer velocity, with its interface flow close behind).
On-axis SPL moved 112.103 → 112.289 dB. Both spatial errors remain above
2%. The ignored report, reference, and timing log under
`target/sonium-b6-p2-8khz-mesh2-82b6cbc2/` have SHA-256
`d90a87aa9fb37b628f79966ad6be377d2ba3acfa92e8f4340283fb65a321265c`,
`dc32597f19b7400eda33e0a0268f93b9df23586ab331690b8a45800be96a8922`, and
`cda6150874ef291ed526e4d22eafd89e4b3248d6f3ad17a33616e48fca4fa805`.

A clean local Threadripper PRO 3995WX diagnostic from the same `82b6cbc2`
revision completed the intermediate 0.0075 m mesh: 51,200 vertices,
284,372 tetrahedra, 22,866 boundary faces, 398,204 pressure DOFs, and a
0.015739 m maximum edge. With eight workers, it took 1,153.396 s, peaked
at 80,319,832 KiB resident memory, and reached a `7.921e-11` coupled
relative residual. Comparing it with the `spin.local` points, the
0.008 → 0.0075 m far-field pressure-equivalent change is **5.438%** and
the retained-observable change is **28.069%**. The 0.0075 → 0.007 m changes
are **1.236%** and **20.076%**, respectively. The latter far-field step
meets 2%, while the retained-observable step does not.
The ignored local report, reference, and timing log at
`target/sonium-b6-p2-8khz-mesh15-local-82b6cbc2/` (log alongside the
directory) have SHA-256
`0495cfa5b28745f9622b5bfe8c15ce16cb265b0acdddc394cfa67bad1457a0fc`,
`8e85433b81cbcf8616d384f03c9f5b81a9672bc343a3480e503c478d3e62d898`, and
`17e06ab84f303294083d60b589b15db821770f46c1f98bc88bd8342385176210`.

A matched `spin.local` rerun of that 0.0075 m P2 mesh took 1,537.926 s,
peaked at 79,386,980 KiB resident memory, and produced a byte-identical
reference JSON to the local Threadripper run (SHA-256
`8e85433b81cbcf8616d384f03c9f5b81a9672bc343a3480e503c478d3e62d898`).
Thus the three-point 0.008/0.0075/0.007 m comparison is now a clean,
same-host, same-revision comparison, and the retained-observable failure
persists. The ignored `spin.local` report and timing log under
`target/sonium-b6-p2-8khz-mesh15-spin-82b6cbc2/` have SHA-256
`e087ed3d7b26a50f3a652f46a69dbacdcaa98b10f182a20de01cf1140e53a792` and
`3ae9fa6ad5dcf3829180c394aff3743e55ea624a29eb600a82890cc939e5b3d3`.

A further clean local P2 diagnostic at 8 kHz completed the 0.0065 m mesh:
73,853 vertices, 415,860 tetrahedra, 29,338 boundary faces, 578,234
pressure DOFs, and a 0.013789 m maximum edge. Eight workers took
1,880.322 s, peaked at 137,579,204 KiB resident memory, and reached a
`7.897e-11` coupled relative residual. Against the 0.007 m point, the
far-field pressure-equivalent change is **1.957%**, within the named 2%
limit, while the largest retained-observable change is **3.884%**
(tweeter velocity and interface flow). The source revision and model hash
match, but these two points were solved on different CPU classes; the
byte-identical intermediate reference above supports cross-class numerical
parity. The ignored report and reference under
`target/sonium-b6-p2-8khz-mesh25-local-82b6cbc2/`, with its adjacent timing
log, have SHA-256
`1f7e4fc069ecc178d63ae3f83ffe0d5065129d819d7957b46b7edb8104cbdfbd`,
`c0636460d939af4cf151b5ae5219d9fbccf8ec29c43673cc9f01512d5229868b`, and
`9980bd74a113aed802666b9ef5b492d0bcc2d026ecdea1d752745457af702f53`.


### B6 split quadratic mesh diagnostics (2026-12-04)

The single-mesh combiner now checks the reported pressure-space dimension.
A P2 tetrahedron carries pressure unknowns on edges as well as vertices.
Earlier code compared the pressure count to the vertex count and rejected
valid quadratic solves before computing their mesh-convergence errors.
Each combined ladder records its FEM degree and requires the same degree
at every level. Legacy single-mesh reports use P1. The physical
seven-frequency acceptance result still requires converged measurements.

## December 4 product preview and quadratic cavity ladder

A clean 20-iteration preview at `d9cde68a` evaluated all 25 candidates.
Candidate times were 6.907–11.013 s (median 8.477 s), total wall time was
215.155 s and process VmHWM was 1,007,440 KiB. Summed factor and
preconditioner setup was 7.19% of wall. Summed operator-build time was
173.766 s across parallel frequency lanes. The preview report SHA-256 is
`94cc4f1d3db840bfdc048699dcb0083609c1258bdb676deb65ed325a1bdeeb6f`.
The candidate model SHA-256 is
`37bc8172d8f66b323ba5bd9e25b68164552ce834bed068d7c8443bd43bf13909`.
Only bands measured on this candidate can be combined for its gate.

The physical P2 Gmsh ladder with requested edge sizes 0.030, 0.025 and
0.020 m reached 45,054 pressure DOFs on its finest mesh. The figures below
measure the cavity-boundary exterior used by the original reference. That
exterior used the 250 × 400 mm internal cavity and flat disks. The saved
candidate has a 350.4 × 436 mm outer baffle and 8 mm and 3 mm cone depths.
These measurements diagnose the old reference only. All seven frequencies
require new evidence for the candidate exterior.

| Frequency | Final-pair far-field change | Maximum adjacent retained-observable change |
|---:|---:|---:|
| 200 Hz | 0.2441% | 0.0715% |
| 500 Hz | 0.1613% | 0.0762% |
| 1,000 Hz | 0.1911% | 0.0609% |
| 2,000 Hz | 0.3981% | 0.3229% |
| 4,000 Hz | 14.7741% | 57.1871% |
| 8,000 Hz | 35.7372% | 66.4424% |
| 16,000 Hz | 24.5765% | 73.0684% |

The 4 kHz case exceeds both 2% limits on this ladder. Promotion still requires the complete seven-frequency product gate.

### Reference on the saved candidate exterior

Revision `4552aaaa` uses the separate triangulated radiation surface of the
saved speaker, including its baffle, cone profiles and wall admittances.
The P2 tetrahedra represent the enclosed air. Structural cabinet modes are
coupled on the cavity walls. Each retained mesh level records a digest of
the exterior geometry, driver membership and boundary conditions.

| Frequency | Requested edges (mm) | Final-pair far-field change | Maximum adjacent retained-observable change |
|---:|---|---:|---:|
| 200 Hz | 30, 25, 20 | 1.0423% | 0.3599% |
| 500 Hz | 30, 25, 20 | 0.3069% | 0.5903% |
| 1,000 Hz | 30, 25, 20 | 0.4266% | 0.8732% |
| 2,000 Hz | 30, 25, 20 | 1.3464% | 0.4968% |
| 4,000 Hz | 30, 25, 20 | 7.8434% | 56.2703% |
| 4,000 Hz | 15, 12, 10 | 3.6014% | 1.0190% |
| 4,000 Hz | 15, 12, 10, 8 | 3.9037% | 1.0190% |
| 4,000 Hz | 15, 12, 10, 8, 7 | 1.3628% | 1.0190% |
| 8,000 Hz | 30, 25, 20 | 14.9754% | 65.7733% |
| 8,000 Hz | 12, 10, 8 | 3.4874% | 130.6175% |
| 16,000 Hz | 30, 25, 20 | 5.4186% | 74.6020% |
| 16,000 Hz | 12, 10, 8 | 1.6645% | 85.1398% |

The 30–20 mm ladder has 1,588, 2,272 and 3,354 exterior panels. The
15–10 mm ladder has 6,170, 9,368 and 13,328. On its final pair at 4 kHz,
on-axis SPL changed from 107.469 to 107.499 dB and 60° SPL changed from
81.753 to 82.060 dB. The off-axis change exceeds the 2% pressure limit.
A fourth, 20,688-panel exterior raised the 60° SPL to 82.393 dB while
on-axis SPL reached 107.526 dB. The four-level ladder is retained at
`tmp/sonium-phase-b-ladder-extension/target/verified-4000-extended/`.
Raw single-frequency sweeps and reports are under
`tmp/sonium-phase-b-product-exterior/target/{band-*,refined-4000}/`
in the enclosing checkout.

The first seven-frequency combined verdict used the four-level 4 kHz ladder and
the 30–20 mm ladder at the other six frequencies. It rejected the candidate.
The report and retained reference are in
`tmp/sonium-phase-b-ladder-extension/target/seven-candidate-exterior/`.
Their SHA-256 digests are respectively
`64eccce9723f24fd2b4cbe9a603c101b6fb0d4a1e65ec704c0654654b49a78ab`
and `9da36dae8d7d374f5c2ce065b5fe7c605038ac1a473ed562a2d6d8c922bbf889`.

The fifth 4 kHz level used 61,578 Gmsh vertices, 344,441 tetrahedra and
27,322 exterior panels. It took 1,907.759 s and reached a coupled relative
residual of 9.805e-11. The five-level ladder passes both 2% limits. At
8 kHz, the 12, 10 and 8 mm ladder took 2,030.773 s. Mean absolute cavity
pressure was 50.76, 267.19 and 51.41 Pa on successive meshes. The final
far-field change fell to 3.4874%, with both mesh criteria still above 2%.
The combined gate using these ladders rejected the saved candidate at
8 kHz. The directory `tmp/sonium-phase-b-ladder-extension/target/seven-candidate-4k5-8k3/`
holds the report (SHA-256 `56cafafdf7f52932a6495085f116d8a12412b051f58714893ab6dd5bd59858b8`)
and retained reference (`fbe871634241dcaccc18992b1a2cfe818806e833ec75874c71f91be979698ff6`).

The 16 kHz 12, 10 and 8 mm ladder took 2,349.826 s. Its 1.6645%
last-pair far-field change passes the 2% pressure limit. Its maximum
adjacent product-observable change exceeds 2%. With both high-frequency
ladders refined, the seven-frequency report still rejects the candidate.
The report and retained reference are in
`tmp/sonium-phase-b-ladder-extension/target/seven-candidate-refined/`.
Their SHA-256 hashes are
`81d61538b2bf07b2f467d9dcca32472d37edfd3ad5b9a8e1ac72d55e20372dac`
and `7411fef483cefffdf3789efc106a41a8ac380e7a1044a5f585c74e6e917b6b1a`.

Cubic interior pressure is available for sealed Gmsh cavities with
`--fem-degree p3`. A 200 Hz run on the 30 mm mesh had 68,275 pressure
unknowns, a coupled relative residual of 9.787e-11 and a wall time of
47.494 s. Relative to P2 on the identical mesh, the on-axis and 60° SPL
changed by less than 0.000042 dB. The cubic operator integrates the
driver and structural traces using all ten cubic triangle DOFs. Its
work-conjugate pressure and velocity use the same weights.

### Frozen-operator experiment on the speaker sweep

On the 1,984-panel physical speaker, reusing the 200 Hz H-matrix with
residual corrections against the exact TBEM operator took 66.67 s at
212.43 Hz (four corrections, relative residual 6.51e-7). Building and
solving a fresh H-matrix took 14.12 s. At 240 Hz the corresponding times
were 130.29 s and 15.27 s. At 300 Hz ten corrections still left a 2.37e-6
relative residual. The baseline sweep builds a fresh frequency operator. These are single shared-host diagnostics with eight
Rayon workers. The frozen-operator experiment is on the separate
`phase-b-dec04-lagged-speaker` branch at `656350d2`.


### Prepared panel moments on the full speaker sweep

The serial CPU speaker solver can reuse integrated geometry moments across
frequencies. It evaluates the singular and nearby interactions with its
ordinary stabilized TBEM routine. Spatial cross indices are selected at the
top of the band. Integrated coefficients replace the selection template at
every frequency. The option requires fixed geometry, real constant wall
admittances, and acoustically small linear triangular panels. The solver
falls back to ordinary assembly if a mesh exceeds its memory allowance or
the prepared representation cannot serve a frequency.

The clean `011ea212` run used 32 Rayon workers, 20,102 panels, 24 frequencies
from 200 to 800 Hz, and 19 receivers. All 24 operator updates used the
prepared representation. Cold preparation and operator updates took
27.052 s, block preconditioners took 0.360 s, and the complete simulation
took 329.652 s. Setup was 8.315% of wall, or 8.326% when all time outside
the core sweep is also charged to setup. Process peak RSS was 31,923,140 KiB.
These are single-run measurements on a shared Threadripper host.

An independent implementation integrates the operator at five frequencies
and interpolates the dephased coefficients. Its uncompressed endpoint
residuals were 1.528e-10 and 1.594e-10. Across 456 complex receiver values
the production solver differed by 6.33e-8 relative L2 and 2.45e-7 maximum
pointwise relative error. A separate tighter-tolerance panel-moment probe
applied the exact TBEM operator to both endpoint solutions, obtaining
relative residuals of 6.927e-8 and 6.674e-8. The production regression
compares the prepared matvec with the exact integrated action at three
frequencies, including a decrease in frequency.

Reproduce from the Sonium checkout with

```sh
RAYON_NUM_THREADS=32 OPENBLAS_NUM_THREADS=1 cargo run --release \
  -p sonium-sim-speaker --example sweep_scaling -- \
  --phase-b-operator-probe --hierarchical-targets --frequency-moments \
  --frequencies 24 --max-frequency 800 --mesh-frequency 5800 \
  --aca-tolerance 1e-6 --output target/prepared-24-final.json
```

The measured report is in
`tmp/sonium-phase-b-prepared-velocity/target/prepared-24-final.json` in the
enclosing checkout (SHA-256 `949eab15a04423c2ba746c72d0e0235a9daa38d8f72a6954a54766a0125acef6`).


### Prepared operators in the product search

On product-resolution sealed previews, the solver fills modest-sized
block matrices directly from the integrated panel moments. This avoids
constructing a centroid matrix whose values would be discarded. The
20-iteration search at 500 and 1,000 Hz on the 16-elements-per-wavelength
grid completed 25 physical evaluations in 130.214 s at clean `e1aa102c`.
Candidate wall times ranged from 4.140 to 7.484 s with a median of
5.040 s. Building the operators took 10.109 s and building
preconditioners took 0.108 s. No dense LU or ILU factor was built.
The measured combined setup fraction was 7.846%. Peak RSS was 933,000 KiB
with 16 Rayon workers. All 25 normalized candidate vectors matched the
direct-solver run in order. On-axis RMS differed by at most 1.37e-7 dB and
the saved model SHA-256 matched exactly. Its broadband verdict is recorded
above. The product report is in
`tmp/sonium-phase-b-shared-panel-moments/target/dense-moment-product/phase_b_probe.json`
(SHA-256 `adbe4a522a82bdd17ec56ca9a860a63bcb8d0036509b7b0787434fe613f5e9cf`).

### Integrated acceptance rerun

The clean integrated revision `24d16116` reproduced both B3 measurements.
The 20,102-panel, 24-frequency sweep took 325.043 s with 32 Rayon workers.
Operator and preconditioner construction took 26.512 s and 0.301 s.
Charging all time outside the core sweep to setup raises its share from
8.249% to 8.262%. Across the 456 complex receiver pressures, relative L2
error against the independently integrated five-frequency reference was
6.326e-8 and maximum relative error was 2.446e-7. Peak RSS was 31,928,944 KiB.

The 20-iteration product search took 146.797 s with 16 workers. Its 25
candidate evaluations ranged from 4.880 to 7.621 s, with a median of
5.830 s. Operator and preconditioner setup accounted for 7.884% of wall
time. Peak RSS was 982,140 KiB. The saved model was byte-identical to the
direct-solver selection. Its seven-frequency gate rejected promotion:
at 8 kHz both the far-field and interior criteria failed, and at 16 kHz
the interior criterion failed.

A sixth 4 kHz mesh at 6 mm added a solve with 520,908 tetrahedra,
36,978 exterior panels and a relative residual of 9.562e-11 in 3,429.918 s.
With this level the final far-field change was 1.800% and the maximum
adjacent interior change was 1.019%. Both stayed within 2%. The updated
seven-band report retained the rejections at 8 and 16 kHz.

Artifacts under `tmp/sonium-phase-b-acceptance-final/target/` in the enclosing checkout:

| Artifact | SHA-256 |
|---|---|
| `prepared-24.json` | `9a2d1c428ff67829bb1441566d9f8f956de6e087d29116bc90306ee53f52ad5d` |
| `candidate-20/phase_b_probe.json` | `5c7e08a788a472ef190c5517f389e505ad458aed54c3508a92487ab398131917` |
| `candidate-20/broadband-validation/gate_report.json` | `4158060ec42917f9dd04e5b7c0091726cf2295e29e0b2e44c2e995fb5e2db7c8` |
| `candidate-20/broadband-validation-4k6/gate_report.json` | `b571a557697c047885a63a9a6dcd9656cfa067f8ff27678c11a5a64f032f29b4` |

The full native workspace run (`just ntest 16`, eight Rayon workers)
passed all 13,931 executed tests across 1,034 binaries in 340.293 s.
Nextest skipped 88 tests. The batched-versus-serial finite-difference
gradient regression passed in 136.837 s.
