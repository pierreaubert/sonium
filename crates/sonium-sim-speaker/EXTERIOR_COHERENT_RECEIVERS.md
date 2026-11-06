# Coherent receiver fields and aperture loading

The passive acoustic system has two distinct pressure maps. With outward RMS
source volume flows `Q` in m³/s, the source-patch loading pressure is `Z Q`.
Microphone pressure at specified exterior coordinates is `H Q`. Both maps have
units Pa s/m³ and use the public RMS exp(+iωt) convention, but their rows refer
to different physical quantities. The BEM adapter handles its exp(-iωt)
convention by conjugation; it does not add an amplitude conversion.

`NetworkPoint.exterior_pressure_rms_pa` is a map of aperture-average loading
pressures by source ID. Historical audit output named its convergence metric
`front_pressure`, and earlier documentation incorrectly called it receiver
pressure. The 3.014% finest P1/P2 comparison in the explicit-capacity study is
an aperture loading comparison. Its numeric artifacts and producer identities
are preserved. The new audit names that metric `aperture_average_pressure` and
computes actual microphone pressure separately. The failed loading gate remains.

## Shared contract and checked composition

`sonium-speaker-contract::coherent_pressure` provides:

- `ExteriorReceiverTransfer`: frequency, ordered source identities, physical
  receiver coordinates and source-by-receiver pressure per unit volume flow.
  Its SHA-256 fingerprints the computed values and axes. This is a content
  identity, not a pre-solve cache key or a declaration of mesh qualification.
- `sum_coherent_pressures`: compensated real/imaginary summation, coherent RMS
  pressure, source-magnitude sum, cancellation condition and cancellation dB.
  All-zero signal and exact source cancellation have absent finite ratios;
  their source-magnitude sums distinguish them. No result is clipped to make a
  load positive or a pressure nonzero.

Transfer construction validates finite axes and values, unique nonempty source
IDs, and bounds of 64 sources and 4096 receivers. Composition revalidates the
content fingerprint and requires exact ordered source-flow coverage. Changed
content, reordered identities, incomplete flows and nonfinite values fail.
The condition is `sum(abs(p_source)) / abs(sum(p_source))`; it describes source
interference, not a numerical-error bound or a substitute for admission gates.

`GalerkinExteriorOperator::receiver_transfer` samples the existing checked
receiver reconstruction for unit source flows and returns this contract.
Callers label columns in the operator's actual source order. Existing receiver
geometry restrictions still apply. P1/P2 tests independently compare composed
fields with a direct response to a complex flow vector. Separate contract tests
check exact nulls, partial cancellation, scale/phase invariance, compensated
summation, content mutations and serialization.

## Reference study and observation convention

The passive reference example now retains 72 actual receivers at each frequency:
horizontal 0–350° followed by vertical 0–350°, in 10° steps. The origin is the
specified acoustic-axis height on the front baffle. The physical radius is 2 m;
the report radius is 1 m. These saved complex pressures remain physical 2 m
values. Report normalization is separate and is not a solve at a 1 m receiver.

For each frequency, a deterministic complex flow vector is evaluated both by
direct field reconstruction and by the sampled transfer. For each of the fifteen
switch states, the actual network flows compose all receiver pressures and
source interference diagnostics. Aperture diagnostics independently reconstruct
each load row times those same flows. Outgoing 200/400 m sphere fields remain
separate power checks; they do not replace the 2 m observations.

The audit compares four real reference runs: P1 and P2 at 894 trace DOFs,
matched P2 geometry at near orders four/five, and the 578-DOF P2 baseline. It
retains load/circuit/power, pair-work, capacity and trace checks, source-sum
reconstruction, actual receiver coordinates and direct-field closure. It also
decomposes each pressure change exactly:

```text
pA - pB = (HA - HB) QB + HA (QA - QB)
```

The first term isolates the observation operator at fixed reference flows; the
second includes changed network flows. The same decomposition is applied to
loading rows using `Z`. These are complex contributions: their magnitudes do
not add. A small receiver discrepancy cannot erase a failed aperture-loading
comparison, and neither establishes an absolute error estimate.

From the outer implementation worktree, after building the reference example:

```sh
python3 tests/speaker-contract/validate_coherent_receivers.py \
  --examples-dir sonium/target/debug/examples \
  --output /tmp/coherent-receivers.json
python3 tests/speaker-contract/export_coherent_receivers.py \
  /tmp/coherent-receivers.json
```

The raw output directory must be new. Producer sources, input and executable
identities are frozen before running; stdout/stderr and process timings are
retained before auditing each case. The deterministic SVG/PNG/CSV exports have
an identity manifest. The replay verifier checks all numerical audits and
current producers, inputs, exports and retained test/build logs.

## Native presentation

Workbench computes a compact on-axis cancellation summary from the actual
saved per-source microphone contributions, using the shared coherent-sum API.
It checks axes and source coverage and verifies agreement with the saved total
at the natural source scale. That presentation integrity check does not change
the production solver's physical gates. Old results without saved source
contributions remain viewable without an invented summary.

The native capture uses a fresh canonical project submitted through the real
job API, actual workers and an immutable input snapshot. It opens the saved
result on an authenticated private display and stops its owned processes and
supervisor afterward. The caption is checked against independent arithmetic
and visually reviewed. This validates the saved-result view of the existing
one-way finite-cabinet solve; it does not promote native full-feedback solving,
full-band convergence, packaging, the app merger or measured L150 replication.
That historical capture exposed chart titles extending above the plots. The
current native source-inspector captures verify the corrected centered title
anchors and a clear caption. Their separate identities preserve the earlier
capture and its original layout observation.

## Retained results

`reference/speaker/validation/coherent-receivers.json` retains four completed
cases, 60 switch-state evaluations and 180 independently checked frequency/state
equation systems. All 12,960 physical receiver samples and 900 aperture samples
have independent source-sum/cancellation checks. Direct field reconstruction and
transfer composition agree within 8.03e-15 relative to their natural source
scale. The current 4,376 workspace producer sources, executables, inputs and
auditors match the frozen campaign identities.

| Comparison | Largest 2 m receiver change | Largest aperture loading change |
|---|---:|---:|
| P1/P2, 894 DOFs | 0.33175% | 3.01433% |
| Matched P2 near quadrature, four/five | 0.06805% | 0.26118% |
| P2 mesh, 578/894 DOFs | 0.85142% | 2.38490% |

The cross-space worst aperture is the woofer at 30 Hz, LF −2/HF +2. Its
cancellation condition is 11.7129. The fixed-reference-flow operator effect is
0.52518% and the changed-network-flow effect is 2.48927%; these complex effects
combine into the observed 3.01433% difference. The largest physical receiver
change occurs at 42.4264 Hz with the same switches, at a vertical receiver whose
condition is 1.00851. Receiver and loading discrepancies therefore identify
different sensitivities. Overall accuracy remains unqualified.

The four completed native processes use 212.93 aggregate child CPU seconds and
212.87 aggregate wall seconds. These are observations of this low-band reference
on the current machine, not a general performance claim. Independent replay,
six contract tests, eight exterior tests and 108 integration/process checks
pass. Check then Clippy, native builds, no-default-features and targeted format
checks pass. Repeated SVG/PNG/CSV exports have identical hashes; the scientific
figure and native caption capture were visually reviewed. The native caption
reports 4.9 dB at 30 Hz from a fresh five-source one-way result. No original
paper-example acceptance status changes.


## Native source inspection

The source inspector now exposes the retained complex microphone contribution
from each driver/port, rather than only the on-axis summary. Users step through
the actual saved frequency bins and horizontal/vertical 10° receiver samples.
The coherent total, source-magnitude sum and cancellation are checked with the
shared contract math; the inspector recovers physical-receiver RMS Pa with exp(+iωt) by undoing
the stored reporting-distance amplitude factor. No load pressure is used as a receiver value. Scientific edits clear
the current inspector; result reload resets its presentation selection.

`source_pressure_sample` rejects invalid indices, shapes, identities, observation
radius, nonfinite terms and totals inconsistent at natural source scale. Tests
exercise a distinct off-axis complex sample, index bounds, exact off-axis
cancellation and corrupt/nonfinite data. The original on-axis and legacy-result
checks remain. Native captures and their independent replay are separate from
the retained numerical campaign; current UI changes do not rebind old producer
identities or qualify the failed aperture-loading comparison.


## Native reporting-pressure correction

The native one-way wire result and the Galerkin reference transfer have different
amplitude storage contracts. `PassiveRadiationResult.pressure_rms_pa` and its
source arrays include reporting-distance correction; the direct Galerkin
`ExteriorReceiverTransfer` samples actual physical pressure. The earlier native
source table labelled the wire values as physical Pa without undoing that factor.
That table-unit claim is superseded; its raw data, captures, reviews and producer
identities remain retained, with an explicit correction manifest. Cancellation
ratios are unchanged by the positive common factor. The separate 2 m Galerkin
reference comparisons and failed aperture gate are unaffected.

Current `source_pressure_sample` recovers physical values by multiplying each
source and the saved total by `reported_distance / observation_distance`. It
checks both radii, positive finite representability, overflow and loss of a
nonzero component to underflow. It retains phase, receiver coordinates, exact
nulls and source-sum checks. The footer names the original reporting radius
and conversion factor. No solve at a new receiver distance is implied.

The independent regression uses two actual one-way worker runs of identical
geometry, flows and 2 m receivers, with reporting radii 1 m and 2 m. Undoing the
1 m correction matches the separate 2 m-reported run exactly for all **1296
complex samples**: 216 total and 1080 source samples. The network, geometry,
source mapping and beamwidth are identical; on-axis report levels shift by
6.0206 dB. Reviewed native H0 and narrow-window V10 tables show the corrected
physical values and conversion factors. `native-physical-sources-verification.json`
retains producer/input/result/image identities, independent arithmetic and
111 passing integration/process checks. These checks qualify this conversion
only, not full-band convergence, native feedback, packaging or measured L150
agreement.
