# OpenCourant miniqa coverage

The 2026-10-30 scan found **81 vendor cases and 81 checked-in goldens** at
OpenCourant revision `4b520479ce1331fe413cce841648d36bc40d2342`.
A golden is reference data, not evidence of an independent native solve.
The generated [case inventory](miniqa-coverage.json) includes every case,
metadata enablement, deck hashes/cards, source mentions, and reviewed scope.
Source mentions alone never promote a case to implemented parity.

| Reviewed coverage | Cases | Meaning |
| --- | ---: | --- |
| Original spatial parity implementation | 1 | CRASH/crashsection/box1_42, via `support/crash_box_golden.rs`; runtime success not asserted by this audit |
| Integrity only | 8 | Seven SOLIDES cases and CRASH/crashtriangles |
| Material replay | 12 | Constitutive/fracture evolution, often driven by harvested strain paths |
| Reduced native model | 2 | ALE2D/bar2_v41 and SPH/WavesCompression; invariant checks do not establish vendor-deck parity |
| Prescribed kinematics | 1 | AIRBAG/jetting41b monitored-volume replay |
| Postprocessing replay | 2 | FLUIDE_NEW acoustic source/radiation checks |
| Contract replay | 6 | SUBMODEL and RESTART transform/serialization/continuity checks |
| Original native parity not established by this audit | 49 | Includes AMS, many contact cases, springs/joints, imposed motion and other material/option cases; requires explicit case-level coverage work |

The last category is deliberately conservative: it is not a claim that all
associated FEM kernels are absent. Parser support, material-point tests and
similar generated fixtures are different claims from solving the original
vendor case. `qa-oc-bench::run_sonium_arm` explicitly rejects vendor miniqa
paths; its general native arm supports the separate C3 deck family only.

Concrete additional gaps include:

- `CRASH/crashtriangles`: the CRASH integrity checks do not evolve this model.
- `SOLIDES/TYPE6_LAW28`, `SOLIDES/inibri_stress`, and the five
  `SOLIDES/nv_elts/poutre_flex/flexion/*` cases: the SOLIDES audit is schema and
  presence validation. The separate axisymmetric-cylinder gate uses a different
  fixture.
- `ALE2D/bar2_v41` and `SPH/WavesCompression`: native qualitative invariant
  checks exist; the default vendor-tolerance replay is a reference round trip.
- `RUPTURE/FAIL_TAB/ELEM_SAMP` and
  `RUPTURE/Wierzbcki/User_law/shell/input_51`: native fracture replay exists,
  but it follows prescribed strain paths rather than solving the complete
  spatial fracture problem independently.
- AMS and INTERF cases have harvested data, but the inventory does not identify
  original-case native spatial parity gates for them.

## Three C3 parity gates

Scordelis-Lo, rail crush and necking bar are separate generated C3 fixtures,
not three of the 81 vendor miniqa cases. Their original external-health checks
remain intact. Their binaries now invoke actual native integrations rather
than ending in `reference_health_result`:

- Scordelis: complete nonlinear MITC4 roof, physical mass and original gravity
  ramp/hold to eight seconds, all-node hold displacement fields and complete
  edge displacement history against the independently executed reference.
- Necking: complete three-dimensional LAW36 tensile fixture, original nominal
  geometry/material/density and one-second duration, full displacement and
  plastic-strain fields, reaction history, localized gauge contraction and
  post-peak force reduction.
- Rail: complete hollow LAW36 rail between both physical platens, 60% stroke,
  full displacement/plastic fields and platen reactions, section folding and
  native self-contact observations.

Each gate integrates the native trajectory at full and half CFL, compares
fields at the actual reference timestamp, and rejects incomplete runs,
nonfinite data, changed deck hashes or identities, erosion, and excessive
energy error. Field/history limits are 3%, temporal limits 0.3%, following the
existing full Taylor-impact gate. These are **same-mesh numerical parity**
checks; they do not establish continuum mesh convergence or experimental
accuracy. Scordelis nonlinear regression is separate from the linear MacNeal
benchmark.

Implementing the comparison does not establish that it passes. Historical
full-duration diagnostics in the workspace recorded necking plastic-field
errors around 11–14%, substantial rail shape disagreement, and Scordelis
reference mesh sensitivity. Those observations are not imported as runtime
pass evidence and tolerances are not fitted to them. Solver/reference
formulation discrepancies still require resolution wherever live metrics fail.

Live runs retain their decks and result records in the printed scratch
folder. Scordelis also retains its full native observation JSON. A missing
optional engine remains a structured skip; `SONIUM_QA_REQUIRE_OPENCOURANT=1`
makes it a failure. The fail-closed reference-only helper and its tests remain.

## Reproduction

```bash
python3 scripts/audit_opencourant_miniqa.py "$OPENCOURANT_MINIQA" \
  --output crates/sonium-qa/miniqa-coverage.json
python3 -m unittest discover -s scripts -p test_audit_opencourant_miniqa.py

cargo test -p sonium-qa --features qa-binaries \
  --bin qa-fem-opencourant-shell-scordelis-lo \
  --bin qa-fem-opencourant-necking-bar \
  --bin qa-fem-opencourant-rail-crush

# Configure OPENCOURANT_EXE, RAD_CFG_PATH and the reader library search path
# for the local installation before invoking a live reference gate.
cargo run --release -p sonium-qa --features qa-binaries \
  --bin qa-fem-opencourant-shell-scordelis-lo
P2_NECKING_FORMULATION=gauss-bbar SONIUM_NATIVE_PLASTIC_MULTIPLIER_WALLS=1 \
  cargo run --release -p sonium-qa --features qa-binaries \
  --bin qa-fem-opencourant-necking-bar
SONIUM_NATIVE_PLASTIC_MULTIPLIER_WALLS=1 SONIUM_NATIVE_GAUSS_PARALLEL=1 \
  SONIUM_NATIVE_CONTACT_FAST=1 cargo run --release -p sonium-qa \
  --features qa-binaries --bin qa-fem-opencourant-rail-crush
```

The native plastic diagnostic APIs retain their existing formulation switches;
the commands above explicitly select Gauss B-bar for necking and multiplier
walls for the plastic cases. Runtime and convergence evidence must state the
selected formulation. These long physical-duration cases require millions of
steps; an interrupted run is not numerical parity evidence.
