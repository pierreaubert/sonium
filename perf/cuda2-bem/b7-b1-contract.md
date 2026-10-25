# B1 follow-up benchmark contract

Freeze before native timing: all four forward and analytic wavenumber-derivative
chart channels must match the production separate kernels within relative 1e-12.
Mixed regular/bulk/edge chart arithmetic also uses 1e-12. Central differences
with h=1e-5*max(1,k) must match the analytic derivative within 1e-6. Pipeline
comparison checks every downloaded channel for every batch within 1e-12, in
addition to checksums. These are arithmetic/channel tests, not new physical
near-boundary accuracy claims; production quadrature references remain B1's
independent Duffy study.

Forward-only calls stay on the existing production kernel. The optional combined
kernel shares distances and phase only when both value and derivative are
requested. The standalone prototype adds no runtime/backend API. Repeated warm
kernel measurements include checked stream completion; upload and preparation
are separate. Three warmups precede three interleaved rounds of ten arm pairs.
Registers and local bytes come from cudaFuncGetAttributes; no inferred occupancy
or HBM measurements.

The chart pipeline compares serial CPU preparation/upload/evaluation/download
against two retained pinned buffers and two independent streams. It prepares
complete seven-point affine-triangle charts, including all four subtriangles for
28-node charts, while the other slot evaluates. The complete end-to-end batch
cost includes CPU chart construction, H2D, both requested channel outputs, D2H,
completion and checksum consumption. Two live device slots must fit a checked
64MiB manual allocation budget; this is not MemoryPool quota evidence. All pinned
host and device buffers are explicitly counted. There is no unbounded producer
queue and no shared mutable slot before its stream completes. Production chart
scheduling and singular/self admission are unchanged.

Promotion requires at least 10% median time reduction (ratio >= 1/0.9), a paired
bootstrap 95% interval excluding one, no unsupported physical extrapolation and
no contamination. GPU/CPU reservations are held for the run; unrelated GPU
processes are recorded and invalidate timing. Any numerical failure invalidates
the run. No broad production promotion is authorized by this local experiment.

Both slots coexist during both timing arms. The baseline active-slot footprint
is one slot, not an isolated allocation or process peak; coexisting allocated
device and pinned host arrays each equal two slots. Fusion cases have their own
reported explicit bytes and are outside the pipeline-only 64MiB bound.

The revised primary recipe uses a distinct translated/scaled panel for every
pair. Future batches change panel geometry, so there is no identical far-panel
chart that the baseline unnecessarily regenerates. The initial duplicate-chart
loaded diagnostic is retained as a historical arithmetic check and supplies no
preparation-overlap promotion claim. This is independent changed-geometry batch
preparation, not repeated RHS/frequency reuse of fixed charts.
