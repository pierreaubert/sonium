# Native saved radiation export

Workbench exports an already completed canonical passive-radiation job through
the native save dialog. It captures the job and visible result before opening
the dialog; a later project change cannot substitute the new draft for the
saved input. Export prepares and writes on background threads. It neither
submits a solve nor opens a job-store owner.

## Use

Open `reference/speaker/l150/coherent-native-demo.json`, run Product Radiation
or reopen its completed job, then use the actions below the result:

1. Click **Export: … (next)** to select a format. The displayed format is the
   one that **Export result…** writes.
2. Click **Export result…**, then choose a destination in the native save dialog.
3. Read the completion status, including the captured job ID and actual path.
   Canceling the dialog leaves existing exports unchanged.

Pending scientific edits disable export. Unsupported, incomplete, missing,
oversized, mixed or unbound source artifacts report a named error. Destinations
inside the source job store are refused. Selecting an existing external report
replaces it atomically only after the complete new artifact has been written
and synced; a rendering/write failure removes the staging file and preserves
the existing destination. This is not a directory-fsync or crash-durability
claim. Native dialogs still supply their platform's normal overwrite behavior.

## Formats

| Format | Contents |
|---|---|
| Bundle JSON | Original UTF-8 input snapshot and result as exact strings, their SHA-256 hashes, canonical document hash, job/study/project identities, unclipped H/V maps and qualification scope |
| Response CSV | All seven saved spinorama curves, complex terminal impedance and saved horizontal full beamwidth at every saved frequency |
| Directivity CSV | H/V signed-angle samples, frequency, explicit `level`/`zero_pressure`/`no_reference` status and unclipped finite relative dB where available |
| SVG overview | Self-contained vector H/V maps, saved horizontal beamwidth and four labeled response curves, identities and embedded JSON provenance |

CSV rows repeat source hashes, job/study IDs and physical/reporting radii so
that copied rows remain attributable. Exact zeros and missing references have
empty dB cells and distinct status values; missing beamwidths have empty cells.
CSV identifiers use standard quoted-field escaping. Numeric text retains the
Rust floating-point round trip; no chart color clipping is applied to data.

The SVG uses the same shared normalized maps and cached native color mapping.
It connects saved response/beamwidth samples for presentation, retains missing
width gaps, and draws nearest saved map cells without interpolation. Fixed map
colors cover −30…+6 dB; the bundle/CSV retain values outside those display limits.
The response legend has explicit color keys. SVG metadata uses a sorted map
so Cargo feature unification cannot change JSON key order between clients.
The native exporter requires no browser, Python or image-generation runtime.

Stored complex pressure is RMS, exp(+iωt), **after reporting-distance
correction**. The fixture observes at 2 m and reports at 1 m. Export does not
relabel those stored amplitudes as physical 2 m Pa; the separate source-pressure
inspector undoes the correction when showing physical receiver pressure.

## Portable contract and integrity

`sonium-speaker-contract::report_bundle::RadiationReportBundle` owns the envelope
and `from_artifacts`/`validate` API. The nested project and worker result keep
their own versions and original bytes. This archive does not replace the
canonical project schema or provide a generic project importer. Call `validate`
after deserialization before using its derived maps or identities.

Validation binds the exact input SHA to the captured completed job, the result
to the canonical document, and the selected study to its model/receiver geometry.
It checks normalized field dimensions, response/network/width axes, physical
source identities and optional source-to-total complex closure. The native
adapter also verifies the stored status, compares the on-disk result with the
captured visible typed result, and rereads the unchanged status before writing.
It reads bounded regular artifacts: 64 MiB input, 128 MiB result, 1 MiB status.
Unknown retained worker fields survive inside the original result string.
Hashes establish identity; they do not establish numerical or measured accuracy.

## Reproduction and retained evidence

The headless helper invokes the actual native preparation and writers:

```sh
cargo build --offline --manifest-path tests/speaker-contract/Cargo.toml \
  --example export_saved_radiation
tests/speaker-contract/target/debug/examples/export_saved_radiation \
  JOBS_ROOT JOB_ID OUTPUT_DIRECTORY
```

`tests/speaker-contract/capture_native_result_export.py` submits the real worker
through the native service API, opens the actual app and GTK portal save dialog
on an authenticated private X11/D-Bus session, and accepts JSON commands for
interaction. It retains raw job/status/input, producer identities, screenshots,
command outcomes and exports. It stops only its owned processes and supervisor.
Its recorded commands show the four writes and a fifth dialog cancellation.

`verify_native_result_export.py` independently recovers original bytes, checks
every response/CSV value, reconstructs all 222 H/V normalized levels from raw
complex pressures, parses SVG metadata and checks plotted response coordinates.
It replays source/binary identities, verifies unchanged source artifacts/no new
jobs, compares all four native files byte-for-byte against the headless writers,
and checks that canceling leaves exports unchanged.

The accepted capture is `reference/speaker/validation/native-result-export-v2/`.
The preliminary `v1` attempt remains separately retained: it exposed the SVG
metadata key-order mismatch and missing response color keys. It also records a
walkthrough filename-selection mistake (`.json.json`), followed by a corrected
save. Its original producer identities were preserved before the final rebuild.

## Scope still open

Only canonical, bound, completed **one-way finite-cabinet passive radiation**
results are supported by this export UI. Other study families need typed report
adapters. The three-frequency 30/42.4264/60 Hz example exercises export integrity,
not full-band, mesh/angular convergence, exterior feedback or L150 agreement.
The 3.01433% aperture-loading comparison remains failed. None of the seventeen
original paper examples is promoted to qualified by exporting these artifacts.

Native PNG/PDF, the complete paper-style multi-study report, measurement overlays,
generic app migration/parity and clean-machine packaging remain required.
The retained PNG is an external rasterization used for visual QA; it is not a
native PNG export capability. The full implementation goal remains active.
