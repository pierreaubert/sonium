# High-frequency and fixed-points-per-wavelength diagnosis

Fixed-points-per-wavelength growth and separate fixed-kD50 refinement; single cold numerical diagnostics, no speed promotion.

| N | kD | Field relative L2 error | Independent residual | Outcome |
|---:|---:|---:|---:|---|
| 80 | 5.0 | 13.9035% | 2.696e-09 (full) | fails physical target |
| 320 | 10.0 | 6.2278% | 6.434e-09 (full) | fails physical target |
| 1280 | 20.0 | 2.7888% | 5.693e-09 (full) | fails physical target |
| 5120 | 40.0 | 2.6050% | 3.229e-08 (32 sampled rows) | fails physical target |
| 1280 | 50.0 | 20.7727% | 8.019e-09 (full) | fails physical target |
| 5120 | 50.0 | 5.6050% | 3.867e-08 (32 sampled rows) | fails physical target |
| 20480 | 50 | unavailable | unavailable | explicit wall-time cap; own process group terminated; no numerical pass; external-load mode cannot establish idle capacity |

A small linear residual does not imply a resolved physical field. The first four rows keep kD doubling while N quadruples; measured kh distributions remain in the raw records. The last three keep kD50 and refine geometry/basis. No coarse or accuracy-failing row is used to justify a speedup.

Independent scattered-only high-precision Mie series. Original total-field truncation failure is a separate historical reference attempt.

The declared 600s per-case cap is an experimental resource bound, not proof of idle-device hardware infeasibility. External-load runs cannot support time comparisons.

No automatic high-frequency admission or representation change. Preserve the frozen field target and report failures/resource limits.
