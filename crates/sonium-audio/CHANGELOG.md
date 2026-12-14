# Changelog

All notable changes to `sonium-audio` are documented here.

## Unreleased

- Ported audio changes, metamorphic property tests, and Wolfram golden tests from
  `math-audio` through `765e32b` (previous comparison points `c4974f7`, `3948757`).
  Capture now supports near-field source localization, joint microphone
  calibration, and confidence estimates for sweep alignment.
- Added metamorphic proptest suites (`proptest_iir_fir`, `proptest_dsp`,
  `proptest_analog`, `proptest_autodiff`) and 12 Wolfram golden cross-checks
  covering ADAA2 tent-kernel antiderivatives, PEQ loudness normalization,
  multi-slope RIR decay, direct STIPA, synchronized swept-sine harmonics,
  Hermite LUT ADAA, Faraday core saturation, FDN/dynamics/Kirkeby/phase edge
  cases, and differentiable RBJ biquad variants.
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
