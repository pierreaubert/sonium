# Original Speaker Lab migration

Workbench opens original `speaker-demo` project JSON directly. It preserves
the complete two-design scientific input and exact original source string in
a canonical `ProjectDocument` import record. The original Speaker Lab GUI
remains supported while its remaining interactions migrate.

This is the original bounded two-way demonstrator, independent of the L150
three-way project. Import does not invent physical material assignments,
passive components, excursion limits, assembled walls or measured geometry.
The original template and model assumptions remain explicit.

## Shared contracts and execution

`sonium-speaker-contract::speaker_lab` owns the original project, backend,
electrical settings, validation and lexical field conversion. Editor history
stays in the legacy app. `speaker_lab_result` owns the original dataset,
meshes, calibrated-response contract and RMS exp(−iωt) phase reconstruction.
Both apps now consume these portable types. No UI or solver is linked into
the contract crate.

`sonium-sim-speaker::speaker_lab` owns the extracted original model preparation,
preview and execution. The legacy `speaker_lab_worker` CLI and Workbench product
worker call the same implementation. Workbench no longer needs an old UI source
directory to execute these studies. The model template is embedded at compile
time from `examples/two_way_speaker.mlg`.

Execution uses a private Rayon pool with the original CPU thread budget. It
does not install a process-global pool. Original frequency-lane limits,
mesh bounds, linear-system tolerance, physical gates and model equations are
preserved. One shared `SimulationControl` covers both designs and participates
in the standard job monitor, exact-job cancellation and atomic publication.

Original limits remain: 20–1600 Hz, 2–32 sweep samples, 1–16 CPU threads and
at most 2000 triangles per design. Vented loading requires lumped mode and
its original compactness/clearance/Mach checks. These preview bounds do not
provide the paper's full-band three-way capability.

The canonical `SpeakerLab` input routes to the product worker. Its distributed
label identifies exterior BEM; the retained `prescribed`, `lumped` or `coupled`
drive mode still defines what feedback is present. An old lumped result is not
promoted to distributed mechanical motion or measured validation.

## Field coverage

| Source data | Migration |
|---|---|
| Cabinet height/width/depth, two radii and both A/B driver positions | Mapped unchanged in original units/frame |
| Prescribed peak velocity, RMS voltage, two driver parameter arrays | Mapped unchanged; no peak/RMS interchange |
| Two woofer enclosure choices/volumes, tweeter chamber, port radius/length/end correction/resistance/location | Mapped unchanged; original regime/clearance limits apply |
| Ideal active crossover frequency/family, gains and tweeter delay | Mapped unchanged, including LR2 polarity behavior |
| Sweep, receiver distance, section extent and CPU budget | Mapped unchanged; original fixed field/polar grids retained |
| Name and source payload | Retained exactly in the import record; project label also initializes the canonical name |
| Missing old `linear` object | Uses that format's original prescribed defaults, explicitly recorded in migration notes |
| CUDA selection | Retained without fallback; unified admission is capability-gated (`supports_cuda` advertised by the product worker from its `cuda` feature, fail-closed checks, never rewritten to CPU; 2026-11-06). Host replay still needs a usable CUDA host. The legacy CUDA CLI path remains feature-gated |
| Unknown scientific fields/unsupported versions | Rejected with a named error |
| Measured overlays, old saved results, SQLite history, camera/draft state | Separate artifacts; not inferred from project JSON. Measured overlays and unbound legacy result exports import read-only in the Workbench reader (2026-11-06, see `apps/speaker-workbench/SPEAKER-LAB-RESULTS.md`); draft/undo state has no file artifact |

All 47 scientific leaf controls, including backend selection, are available
through Workbench's transactional editor. Name/version are retained separately.
Unit suffixes, incomplete drafts, Apply/Discard, undo/redo, scientific snapshots
and canonical Save As use the common editor/persistence paths. Import evidence
is immutable when the user edits the mapped settings.

## Native views and result identity

The geometry panel prepares the **baseline** original solver mesh, labels its
actual nonempty wall/source selections and states its template assumptions.
An editor Design Baseline/Candidate toggle selects the candidate preview
(product-worker `preview --speaker-lab-design candidate`; 2026-11-06).
Preview creates no job store and performs no pressure solve.

The `SpeakerLabRun` result envelope retains the unchanged original dataset,
complete executed project, study ID and canonical document SHA-256. Workbench
checks the wrapper, original array dimensions/frequency grid, exact settings
and canonical binding before displaying saved A/B response and woofer impedance
on shared axes. Original diagnostic labels and model provenance remain visible.
Pending edits hide old curves. Both original fields, vertical polar samples,
complex impedances and driver diagnostics remain in the artifact.

Only the common chart container's bottom margin changes: it reserves space for
axis titles that extend below the plot widget. This prevents the next chart
or explanatory text from painting over those titles. No scientific curve is
resampled or normalized for this layout repair.

## Reproduction and evidence

```sh
cargo build --offline --manifest-path sonium/Cargo.toml \
  -p sonium-sim-speaker --bin speaker-product-worker --example speaker_lab_worker \
  -p sonium-sim-speaker-modeling --bin workbench-worker
cargo build --offline --manifest-path tests/speaker-contract/Cargo.toml \
  --example submit_native
python3 tests/speaker-contract/replay_speaker_lab_migration.py \
  --output /tmp/speaker-lab-migration
python3 tests/speaker-contract/check_speaker_lab_cancel.py \
  --output /tmp/speaker-lab-cancel
```

The output directories must be new. Native import without a job-store owner:

```sh
sonium/target/debug/speaker-product-worker --jobs-root /tmp/unused-store \
  import-speaker-lab --project apps/speaker-demo/validation/linear-project.json
```

The original worker was built and run **before extraction** for four cases:
coupled LR4, old prescribed input with absent electrical settings, vented lumped
loading, and LR2 with changed gains/delay. Exact raw inputs/results, source
archives, original binary identity and build log are retained under
`reference/speaker/migration/speaker-lab-original-baseline`.

`speaker-lab-migration-v2/report.json` records CLI and real detached-service
replays, immutable snapshots, template/build identities and original baseline
mesh comparisons. Each path compares all **66,862 numeric values**, shapes and
nonnumeric metadata. Scientific relative tolerance is explicitly **1e-10**;
the largest observed scalar relative difference is **9.50e-12**. Inputs and
preview meshes compare exactly. This is migration parity against the original
model, not a new absolute-accuracy qualification.

The preliminary exact-equality attempt is retained in `speaker-lab-migration-v1`.
Private-pool execution changed a few last bits through parallel reduction order;
the first mismatch was one ULP. Its failed byte-equality assumption was replaced
by the stated numerical comparison, without changing any physical/solver gate.

`speaker-lab-cancellation-v1/report.json` records a real 32-frequency migrated
job observed running before cancellation, then terminal `cancelled` in about
0.876 s. This single observation does not qualify general latency or all
platforms. The original seven job tests, including real native validation and
parent-pipe EOF termination, also pass.

Native captures retain source/binary identities, original input, actual worker
result, commands and screenshots. Preliminary captures separately record the
empty port-selection failure, long legend overlap and insufficient chart-title
spacing. The final walkthrough includes original-project opening, baseline
geometry, saved A/B curves and canonical native Save As. The migration QA report
indexes accepted evidence and remaining limitations.

## Remaining merger work

Update (2026-11-06, Mechano26 goal): Speaker Lab field playback/linked
directivity, measured overlays, legacy result imports, candidate preview
controls and unified CUDA capability negotiation are implemented in the
Workbench (CUDA host replay still needs a usable CUDA host). Parity and
retirement scope are tracked in `mechano26-parity-audit.md` at the worktree
root: `apps/speaker-demo` stays alive by owner decision; Studio SSH/custom
executable override are owner-wontfix; `apps/speaker-studio` is the only
retirement candidate. Cross-platform graphics/input qualification, packaging,
full L150 paper coverage, qualified exterior loading/full-band physics and
measured replica acceptance remain open; all seventeen original example
statuses stay authoritative.
