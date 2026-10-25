# Fixed-frequency baseline scaling diagnostics

These fits use only existing hashed raw CPU baseline data; no new timing was run.
Each fit fixes sphere diameter, kD, leaf16, constant Tri3/c64 and the 1e-3 action
budget. Sizes are 80/320/1280. Leaf32 N5120 points are excluded from these fits.
Accuracy-failing MLFMM rows are excluded. TBEM is the represented reference,
not an independent physical quadrature oracle.

| kD | Algorithm | Setup exponent | Apply exponent | Near-entry exponent |
|---:|---|---:|---:|---:|
|0.1|hmatrix|1.398|1.422|N/A|
|0.1|mlfmm|1.284|0.682|2.000|
|0.1|tbem|1.893|1.951|N/A|
|1|hmatrix|1.407|1.430|N/A|
|1|mlfmm|1.244|0.685|2.000|
|1|tbem|1.939|1.958|N/A|
|10|hmatrix|1.430|1.440|N/A|
|10|mlfmm|1.232|1.214|1.796|
|10|tbem|1.921|1.986|N/A|

OLS fits natural-log metric against natural-log N. Exact input hashes, points,
errors, near fractions, actual far translations and R² are in b7-review-scaling.json.
Near/far regimes may change within a fit; these finite-range exponents are not
asymptotic proofs. In particular, all-near low-k MLFMM retains quadratic near
storage even when the class is named FMM. No setup/action fit claims whole-solve
or fixed independent physical-field accuracy scaling. Historical characterization
does not support speedup promotion; independent high-frequency physical refinement
and fixed-points-per-wavelength studies remain separate.
