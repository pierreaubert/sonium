# CUDA2 completion audit (in progress)

This audit follows the original plan; implementation is not complete until the
remaining gates are supported by current evidence. Hardware access is available
with escalated runtime execution; sandbox-only driver failures are not blockers.

| Requirement | Current evidence | Remaining work |
|---|---|---|
| Isolated integration and eight workers | tasks.md; preserved base/dirty checkouts; workers dispatched in three-slot waves | P6/P7 dispatch and all handoffs |
| P0 trustworthy baseline | f64 PCG/GMRES smoke n1024/10000/50000 independently certified; six historical mismatches reproduced/excluded | Full relevant promoted corpus, application operators, metric gaps |
| P1 control/capture contracts | 203e9a0 contracts + actual CUDA control replay test | Audit each accepted solver concrete call chain |
| P2 fused/device/graph PCG | Worker candidate runtime tests and three-way timing underway | Integration, independent review, numerical/performance gate, public session |
| P3 GMRES/FGMRES device control | Worker runtime tests passed, primary timings underway | Integration, review, quota/host allocation limits, public session |
| P4 dense batching/local solves | Explicit retained c64 matrix-RHS API, numerical/memcheck evidence, matched local gains | Public/application evidence; Dx unavailable, no custom-local/preconditioner speed claim |
| P5 sparse/reuse | 61e897b fused residual/norm candidate + all-dtype worker runtime tests | Matched measurements, SpMM/reuse results, integrated tests |
| P6 CPU fusion/cache/NUMA | Existing SIMD baseline validated | Candidate + matched CPU solves, thread/NUMA and architecture status |
| P7 public APIs/application workflows | Existing session retained, candidate APIs designed for storage | Two application families + repeated solve, measured dispatch/fallback |
| X1–X4 decisions | Conditional triggers preserved in plan.md | Explicit evidence-based go/no-go |
| Gate A numerical/contracts | Full integrated compute CUDA suite before P5:990 passed,3 ignored; candidates focused tests | Integrated candidate tests + relevant applications/preconditioners |
| Gate B build/style | Baseline workspace check/Clippy and affected check/Clippy passed | Repeat applicable checks after final code integration |
| Gate C performance | P4 local rows with uncertainty; baseline raw samples | Whole-solve/application gains and intended domain regression checks |
| Gate D reports/clean changes | Baseline/raw logs/task commits retained | Final report.json/report.md, promotion/limitations, clean reviewable commits |

The first broad CUDA invocation stopped at an existing evidence test requiring
SONIUM_OUTPUT_DIR. With that environment configured, all suite groups passed.
Three deliberately ignored tests remain ignored, including a separate nightly
AddressSanitizer runner; they are not counted as passed sanitizer gates.
