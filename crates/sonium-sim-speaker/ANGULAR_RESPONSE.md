# Normalized angular maps and saved beamwidth

`sonium-speaker-contract::angular_response::NormalizedDirectivity` derives
unclipped relative pressure from an existing `PassiveRadiationResult`. It owns
the normalization used by native Workbench and the portable headless exporter;
the UI does not implement a separate scientific normalization.

The supported saved grid has 2–512 ordered positive frequencies and exactly
72 receivers: H0…350 followed by V0…350, in 10° steps. Each cut is normalized
to its own on-axis pressure. Positive off-axis levels remain positive. A stable
log-magnitude calculation avoids overflowing/underflowing an intermediate ratio.
Finite pressure/axes and schema/shape are checked before allocating derived data.

The result distinguishes three states:

- `Level(db)`: a finite, unclipped relative level.
- `ZeroPressure`: an exact off-axis null with a usable on-axis reference.
- `NoReference`: zero on-axis pressure makes normalization undefined.

No infinite dB or fabricated zero is serialized. Signed angles run from −180°
to +180°; the two endpoints alias the same saved back receiver. This is not
additional angular resolution. Horizontal/vertical asymmetry is retained.

The saved native pressure arrays include reporting-distance amplitude scaling.
That common factor cancels in the relative maps. The physical receiver sphere
and its interference remain those actually solved; this is neither a solve at
the reporting radius nor an assertion of an asymptotic far-field limit. The
source inspector separately undoes the reporting scale to show physical Pa.

## Native view

**Show angular response** opens the horizontal map; the plane control switches
to the vertical cut. Cached nearest-sample cells use log-frequency bin midpoints
and signed-angle bins. No angular/frequency smoothing or interpolation occurs.
The display has fixed −30…+6 dB color limits, distinct gray unavailable references
and a lower color for exact zero pressure. Readouts and exported data remain
unclipped. Colors are a presentation mapping, not altered solver values.

Clicking a cell selects its actual saved frequency and receiver. When source
contributions are retained, the existing physical source-pressure inspector
opens below and shows that same sample. The source inspector's controls and
map cut share selection state. Scientific edits clear current data, and a new
result resets the view. Results without saved source contributions still have
angular maps and sample readout; no source terms are invented.

The beamwidth plot uses `horizontal_beamwidth_degrees` from the worker, not a
second UI crossing calculation. Missing estimates split lines and retain gaps,
including isolated finite samples. Invalid arrays or finite widths with no
nonzero on-axis reference are rejected. A numeric count/range identifies saved
360° full-coverage samples explicitly. Ten-degree estimates remain pending
angular/mesh qualification; they do not establish full-band L150 coverage.

## Portable export and independent checks

From the outer implementation worktree:

```sh
cargo build --offline --manifest-path sonium/Cargo.toml \
  -p sonium-speaker-contract --example angular_response
sonium/target/debug/examples/angular_response result.json > angular.json
```

The exported JSON binds the raw input and normalization implementation hashes,
both maps and the original saved widths. It contains no renderer or solver
dependency. `tests/speaker-contract/export_angular_response.py` independently
reconstructs normalized levels using Python complex logarithms, checks saved
widths against the raw field, and produces CSV/SVG/PNG plus a hash manifest.
This separate developer/headless export is retained for independent checks.
Workbench now also has a native save-dialog export; see [RESULT_EXPORT.md](RESULT_EXPORT.md).

The retained fixture is actual one-way five-source native worker output at
30/42.4264/60 Hz, physical radius 2 m and reporting radius 1 m. There are 222
normalized entries per result (including duplicated back edges), independently
checked to within 3.11e-15 dB, plus three saved horizontal-width checks. Its H/V
relative ranges are approximately −1.541…+0.0148 dB and −2.926…+5.539 dB.
Its three saved widths are 360°. These low-band observations cannot substantiate
the paper's HF guide/phase-plug behavior.

`angular-response-verification.json` replays the scientific and identity checks,
current engine/UI source maps and binaries, nine contract tests, 113 integration/
process checks, and repeat-identical scientific exports. Current reviewed native
captures cover horizontal, vertical/cell-to-source linkage, and a 1200-pixel
vertical view. The selected native V10 sample is 42.4264 Hz, −0.493 dB relative
to V0, with the independently checked physical Pa source table below.

Final artifacts use `angular-response-v3.*`, `native-angular-horizontal-v2.*`,
`native-angular-linked-source-v2.*` and `native-angular-narrow.*` under
`reference/speaker/validation`. Initial captures exposed x-axis-title/note
overlap, which was corrected and recaptured. Earlier captures remain retained
with their original identities. Earlier static figures and their archived
exporter remain separate after fixing overlapping minor log tick labels.

No kernel, load, mesh or solver gate changed. The fresh native numeric result
is identical to the previous physical-pressure fixture; scientific source
changes are limited to the portable angular module, its export example and
module registration. The failed 3.01433% aperture-loading comparison, scalable/
full-band work, remaining app migration, packaging and measured validation
remain open. No original paper-example acceptance status is promoted.
