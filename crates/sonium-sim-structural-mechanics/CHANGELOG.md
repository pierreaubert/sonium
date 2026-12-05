# Changelog

All notable changes to `sonium-sim-structural-mechanics` are documented here.

## Unreleased

## 0.3.0 — 2026-12-05

- Added a solved frictionless contact loading and unloading cycle with reaction,
  penetration and work checks, plus comparisons against a refined quadratic mesh and an
  analytical axial bar.

### Changed

- P1 locking characterization updated: the refined solver now reaches
  nu = 0.499 (locking-dominated errors remain); nu = 0.4999 stays pinned
  as a solver-limit failure.


## 0.2.0

### Changed

- Introduced this changelog for the coordinated minor release from 0.1.0 to 0.2.0.
