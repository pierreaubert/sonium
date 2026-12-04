# BEM qualification artifacts (Phase C1)

External cross-check of `sonium-bem` against the independent
Bempp-cl Galerkin BEM library, plus the case definition both codes
solve. Results are published in the crate README ("Qualified
regime"); the executable bounds live in
`../tests/qualification_envelope.rs`.

The Mie references these comparisons rely on are themselves
certified against an independent Wolfram arbitrary-precision
golden in `sonium-wave` (`fixtures/mie_golden.wls` →
`fixtures/mie-golden-wolfram-v1.json`, replayed by
`crates/sonium-wave/tests/wolfram_mie_golden.rs`): rigid/soft/
impedance coefficients and probe pressures at `ka ∈ [0.01, 10]`,
transmission traces, and the cavity radial solution agree to
7.3e-11 scaled at the golden truncation. In particular the
`ka = 8` far-field reference is Wolfram-certified, which
attributes the documented subdivision-4 far-field error there to
BEM discretization, not to the reference series.

## Files

- `crosscheck_case.json` — identical mesh/BC case for both codes:
  rigid sphere (a = 0.2 m, 320-panel icosphere), unit plane wave
  `exp(i k z)`, `ka ∈ {0.5, 1, π, 4.4934}` (the last two are
  interior Dirichlet eigenfrequencies), with sonium's surface
  pressures and far-point QoIs per `ka`. Produced by
  `cargo run --release -p sonium-bem --example bem_qualification_probe -- export-crosscheck crates/sonium-bem/qualification/crosscheck_case.json`
  (run from the `sonium/` workspace root).
- `bempp_crosscheck.py` — solves the same case with a P1
  combined-field (Burton–Miller) Galerkin formulation in
  Bempp-cl, validates its own sign conventions against the Mie
  series (SciPy) before trusting them, and writes QoI deltas
  (sonium vs Bempp, each vs Mie) to
  `bempp_crosscheck_results.json`.
- `bempp_crosscheck_results.json` — recorded output of the
  2026-10-31 run (Bempp-cl 0.4.2, Python 3.12).
- `rigid_cases.json` + `bempp_rigid_cases.py` +
  `bempp_rigid_cases_results.json` — P1 Galerkin
  comparisons on non-spherical/thin-gap geometries exported by
  `bem_qualification_probe export-rigid-cases`: cube at
  `kL/pi = sqrt(3), sqrt(6)`, two spheres at `gap/h = 0.25, 0.05`,
  two cubes and a sphere–slab pair at `gap/h = 0.1`, and a
  rectangular enclosure at 1 kHz. For the nonresonant cube pair,
  `bempp_close_gap.py` uses the direct P1 Galerkin equation and replaces
  the inter-body Laplace double-layer block by analytic source-panel
  integrals. On each of the two meshes it compares target quadrature
  orders 8 and 12, then doubles the subdivision distance used for receiver
  evaluation. The cube row records the maximum complex pressure changes
  over all five receivers. The Rust regression
  `fixed_gap_cube_pair_matches_independent_field_under_refinement` runs both
  Sonium mesh levels against the refined reference.
- `transmission_case.json` + `bempp_transmission.py` +
  `bempp_transmission_results.json` — fluid-sphere transmission
  (exterior air-like medium, interior 240 m/s / 2.4 kg/m³) at
  exterior `ka = 0.75, 2`, exported by
  `bem_qualification_probe export-transmission`. The script
  calibrates its PMCHWT trace identities against the exported
  exact Mie traces (residuals ≤ 1.8e-2) before solving, then
  compares interface traces and exterior QoIs three ways
  (sonium / Bempp / Mie).

## Rerunning

```bash
python3 -m venv /tmp/bempp-venv
/tmp/bempp-venv/bin/pip install bempp-cl
cd crates/sonium-bem/qualification
OPENBLAS_NUM_THREADS=8 /tmp/bempp-venv/bin/python \
  bempp_crosscheck.py crosscheck_case.json bempp_crosscheck_results.json
OPENBLAS_NUM_THREADS=8 /tmp/bempp-venv/bin/python \
  bempp_rigid_cases.py rigid_cases.json bempp_rigid_cases_results.json
OPENBLAS_NUM_THREADS=8 /tmp/bempp-venv/bin/python \
  bempp_transmission.py transmission_case.json bempp_transmission_results.json
```

Expected outcome (2026-10-31): sonium–Bempp surface deltas
4.3e-3 → 7.8e-2 and far-point deltas 6.3e-5 → 1.4e-3 across
`ka = 0.5 … 4.4934`, i.e. at each code's own discretization-error
level on the shared mesh.
