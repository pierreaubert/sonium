# BEM qualification artifacts (Phase C1)

External cross-check of `sonium-bem` against the independent
Bempp-cl Galerkin BEM library, plus the case definition both codes
solve. Results are published in the crate README ("Qualified
regime"); the executable bounds live in
`../tests/qualification_envelope.rs`.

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

## Rerunning

```bash
python3 -m venv /tmp/bempp-venv
/tmp/bempp-venv/bin/pip install bempp-cl
cd crates/sonium-bem/qualification
OPENBLAS_NUM_THREADS=8 /tmp/bempp-venv/bin/python \
  bempp_crosscheck.py crosscheck_case.json bempp_crosscheck_results.json
```

Expected outcome (2026-10-31): sonium–Bempp surface deltas
4.3e-3 → 7.8e-2 and far-point deltas 6.3e-5 → 1.4e-3 across
`ka = 0.5 … 4.4934`, i.e. at each code's own discretization-error
level on the shared mesh.
