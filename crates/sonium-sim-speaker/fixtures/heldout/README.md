# Held-out measured validation campaign (Phase C2)

This directory is the Phase C2 campaign of `muse-20261031.md`:
held-out measured validation for the product spine. Datasets are
split at the dataset level into calibration (may be tuned on) and
held-out (must not be). The current campaign declares three held-out
loudspeakers and no calibration datasets; no parameter of any model
in this campaign was tuned on any of them.

## Contents

| Path | What |
| --- | --- |
| `campaign.json` | Frozen manifest: datasets, file SHA-256s, model-input freeze, pre-registered acceptance |
| `c-note/`, `carmody-s2000/` | ASR Klippel NFS spinorama exports (CC BY-NC-SA 4.0, © Audio Science Review LLC; `LICENSE.txt` in each directory), copied 2026-10-31 from the spinorama dataset entries `Part Express DIY C-Note` (ASR thread 12693) and `Carmody S2000 DIY Speaker Kit` (ASR thread 17507) |
| `../tierb/mechano23/` | ASR measurement of the XMechanik Mechano23 (see `../tierb/README.md`) |
| `genelec-8340a-badroom/` | Author's REW measurements (SOTF autoeq `2.0_gen8340a_p1_badroom`, 2026-10-09): Genelec 8340A pair at 4 m in a 10×6×2.5 m room, 4 mic positions per channel, plus the frozen `case.json` model descriptor with every geometry assumption |
| `bundle/<dataset-id>/` | Prediction artifacts per dataset (`predictions.json`, curves CSV, frozen model-input descriptors, room `attestation.json`/`calibration.json`) |
| `report.json`, `REPORT.md` | Generated campaign report — regenerate, never edit |

Three of the four datasets now have predictions. Mechano23 is built
from its complete public design data (cabinet drawing, crossover,
in-cabinet driver impedances). The C-Note model (`cnote_tierb`)
uses only published kit data — manual cabinet/schematic, Dayton
datasheets; the ND25FW-4 motor is derived from the sibling
ND25FA-4 datasheet (documented estimate chain in the example). The
room case (`room_held_out_case` in `sonium-sim-room`) is a shoebox
FEM at nominal symmetric geometry: exact speaker/mic coordinates
were not recorded with the measurements, so its budgets measure
*nominal-geometry* predictive power in the modal band (20–300 Hz),
with one level scalar and the Sabine wall absorption calibrated on
a single transfer (L M1, excluded from the held-out curves). The
Carmody S2000 still has no model and counts as missing evidence.
The protocol for acquiring first-party same-unit data (which would
also supply the impedance/displacement/THD/compression/temperature
observables a complete-speaker pass needs) is `../tierc/PROTOCOL.md`;
its extraction/freeze tooling lives in
`sonium_sim_speaker_modeling::ts_extraction` and the `tierc_session`
example (runnable format demonstration: `../tierc/example-session/`).

## Freeze discipline

`mechano23_tierb` writes `mechano23_model_input.json` **before** the
BEM solve: SHA-256 of its own source file (all physical constants
live there), of both measured driver-impedance tables, the frequency
grid, the resolved solver configuration, and the `MECHANO23_*`
environment. The prediction set's provenance carries that hash; the
campaign runner refuses predictions whose hash differs from
`campaign.json`. The manifest hash was taken from the pre-solve
descriptor of the production run (17 frequencies, 50 Hz–4 kHz, mesh
sized at λ/8 for 4 kHz, 6,494 DOFs, as in Tier B). No model constant
was changed for this campaign — the example diff adds emission code
only.

## Acceptance (pre-registered 2026-10-31, before the campaign run)

Worst raw per-band `p90 |ΔdB|` ≤ 3.0 dB over the 100 Hz–4 kHz
third-octave bands, pooling all 72 measured angles. 3 dB is the
product target class for design decisions (Tier B shape MAEs were
1.8–2.3 dB after removing a separately reported broadband offset;
raw per-angle p90 is a stricter statistic and is expected to be
harder). The report prints the numbers whether or not the target is
met; the target is not evidence and was not chosen from campaign
results.

Budgets are percentiles of pointwise `20·log10(|p_pred|/|p_meas|)`
errors pooled per ISO 266 third-octave band — not band-integrated
power errors. Spinorama exports are magnitude-only, so these are
SPL-magnitude budgets; the complex all-observable gate
(`measurement_reference`) also runs and is reported separately. A
campaign cannot pass on magnitude budgets alone.

## Regenerate

```sh
# 1. Frozen Mechano23 predictions (needs the public VituixCAD archive
#    in tmp/mechano_vituix/Mechano-23, see ../tierb/README.md)
MECHANO23_FREQ_POINTS=17 MECHANO23_FREQ_END_HZ=4000 MECHANO23_MAX_MESH_HZ=4000 \
  cargo run --release -p sonium-sim-speaker --example mechano23_tierb -- \
  crates/sonium-sim-speaker/fixtures/heldout/bundle/asr-mechano23 \
  crates/sonium-sim-speaker/fixtures/tierb/mechano23 \
  tmp/mechano_vituix/Mechano-23
cp crates/sonium-sim-speaker/fixtures/heldout/bundle/asr-mechano23/mechano23_predictions.json \
   crates/sonium-sim-speaker/fixtures/heldout/bundle/asr-mechano23/predictions.json

# 1b. Frozen C-Note predictions (published kit data only)
CNOTE_FREQ_POINTS=17 CNOTE_FREQ_END_HZ=4000 CNOTE_MAX_MESH_HZ=4000 \
  cargo run --release -p sonium-sim-speaker --example cnote_tierb -- \
  crates/sonium-sim-speaker/fixtures/heldout/bundle/asr-c-note \
  crates/sonium-sim-speaker/fixtures/heldout/c-note
cp crates/sonium-sim-speaker/fixtures/heldout/bundle/asr-c-note/cnote_predictions.json \
   crates/sonium-sim-speaker/fixtures/heldout/bundle/asr-c-note/predictions.json

# 1c. Frozen room case (descriptor-driven; ~10 min FEM sweep)
cargo run --release -p sonium-sim-room --example room_held_out_case -- \
  crates/sonium-sim-speaker/fixtures/heldout/genelec-8340a-badroom/case.json \
  crates/sonium-sim-speaker/fixtures/heldout/genelec-8340a-badroom \
  crates/sonium-sim-speaker/fixtures/heldout/bundle/genelec-8340a-badroom

# 2. Campaign report (exits non-zero until the campaign passes in
#    full; the report files are written either way)
cargo run --release -p sonium-sim-speaker --example held_out_campaign -- \
  crates/sonium-sim-speaker/fixtures/heldout/campaign.json \
  crates/sonium-sim-speaker/fixtures/heldout/bundle \
  crates/sonium-sim-speaker/fixtures/heldout
```

## What remains before this campaign can pass

1. A first-principles model of the Carmody S2000 kit from its
   published design data, frozen the same way (C-Note is done).
2. Bring the three modelled datasets inside the pre-registered
   3.0 dB worst-band p90 acceptance — currently none is (see
   `REPORT.md`): Mechano23/C-Note HF directivity modelling (waveguide
   profile, dome/cone breakup, semi-inductance) and, for the room,
   a measurement session that records exact speaker/mic coordinates
   (the dominant error source there is geometry, not the solver).
3. Mesh-refinement studies (last-step QoI change) for the speaker
   BEM meshes and the room FEM mesh.
4. Tier C same-unit data for the non-pressure observables — the
   extraction/freeze pipeline exists (`ts_extraction`,
   `tierc_session`); the hardware session does not.
