# Changelog

All notable changes to `sonium-audio` are documented here.

## Unreleased

- Ported audio changes from `math-audio` through `3948757` (previous comparison point
  `c4974f7`). Capture now supports near-field source localization, joint microphone
  calibration, and confidence estimates for sweep alignment.
- Added prepared FIR and forward–backward processing, corrected symmetric AVX2 FIR
  history, and updated warped-biquad and state-variable filter responses.
- Corrected STI modulation synthesis, added direct STIPA analysis, and updated
  room impulse response metrics, loudness gating, and true-peak metering.

## 0.3.0 — 2026-12-05

- Batched the modulation sums used for the speech transmission index. Regression tests
  compare all 98 modulation values against direct sums and check short captures and weak
  decay tails.

### Fixed

- Performance gate uses the median of 32 callbacks after warm-up, timed
  by thread CPU time instead of wall time, so scheduler preemption under
  parallel load no longer reads as a realtime overrun.


## 0.2.0

### Changed

- Introduced this changelog for the coordinated minor release from 0.1.0 to 0.2.0.
