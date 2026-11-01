# FOAM-02 validation subset (C5 measured-data validation)

Provenance: Caiazzo, Kraxberger, Adams, et al., "FOAM 02: A dataset of
impedance tube measurements with different materials and diameter
variations", *Acta Acustica* 2025, doi:10.1051/aacus/2025033. Data:
Zenodo record 15407780 (doi:10.5281/zenodo.15407780), license
CC BY 4.0 / Apache-2.0 per the record. Cite the dataset and paper on
any reuse.

Contents:

- `extract_and_fit.py` — downloads `alphas.csv`/`targets.csv` from
  Zenodo (cached locally, not committed), decodes the one-hot targets,
  exports `foam02_mean_alpha.csv`, and with `--fit` refits the model
  parameters committed in the Rust validation tests
  (`crates/sonium-fem/src/physics/acoustics/pressure/poroelastic.rs`,
  `test_foam02_*`).
- `foam02_mean_alpha.csv` — mean/std normal-incidence absorption per
  material (Pinta Plano Polar PET, Basotect melamine) and thickness
  (30/40/50/60 mm), 100 mm diameter specimens, averaged over
  3 specimens × 4 rotations × 3 repetitions, at 150–1600 Hz in
  50 Hz steps. The identical file is committed at
  `crates/sonium-fem/tests/fixtures/foam02_mean_alpha.csv` for the
  test; regenerate both from this script.

Validation protocols (see the script for details): equivalent-fluid
JCAL (rigid/limp) fitted jointly on 30/40/50 mm with 60 mm held out;
elastic Biot (Basotect) fitted on 40 mm with 50 mm held out for the
(u,p) FEM check. Parameter identifiability in the 150–1600 Hz band is
limited (characteristic lengths are weakly constrained); fitted
values should be read as effective parameters for this dataset, and
the elastic discrimination was inconclusive for the PET felt.
