# Changelog

All notable changes to `sonium-solvers-sys` are documented here.

## Unreleased

## 0.6.0 — 2026-12-05

- Restricted worker placement to the process’s allowed CPUs and verified actual thread
  affinity and first-touch page placement.

### Fixed

- Bandwidth-pool teardown/rebuild test retries transient OS thread-spawn
  failures under full-suite parallel load; assertions unchanged.


## 0.5.0

### Changed

- Introduced this changelog for the coordinated minor release from 0.4.5 to 0.5.0.
