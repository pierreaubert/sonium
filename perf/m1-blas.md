# Apple M1 (macOS, aarch64) — Dense BLAS

_Generated 2026-10-15T07:48:44+00:00 from commit `39fde79e789e-dirty`._

- status: measured
- host: Darwin 27.0.0 arm64 · 8 logical CPUs · mem 16 GB
- rustc: rustc 1.99.0 (b940084d7 2026-09-28)

## Commands

```text
cargo bench -p sonium-compute --bench blas1_compare --bench blas2_compare --bench blas3_compare
```
## Results

Median of criterion samples; gap = sonium ÷ accelerate (1.00× is parity).

### `axpy_c32`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64 | 13.8 ns | 12.9 ns | 1.07× |
| 1024 | 211.4 ns | 181.5 ns | 1.17× |
| 16384 | 4.22 µs | 3.88 µs | 1.09× |
| 262144 | 83.85 µs | 66.36 µs | 1.26× |

### `axpy_c64`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64 | 23.8 ns | 23.0 ns | 1.03× |
| 1024 | 338.0 ns | 343.9 ns | 0.98× |
| 16384 | 7.94 µs | 7.62 µs | 1.04× |
| 262144 | 174.60 µs | 138.10 µs | 1.26× |

### `axpy_f32`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64 | 5.5 ns | 9.1 ns | 0.61× |
| 1024 | 63.3 ns | 67.7 ns | 0.93× |
| 16384 | 1.06 µs | 826.9 ns | 1.28× |
| 262144 | 29.62 µs | 13.09 µs | 2.26× |

### `axpy_f64`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64 | 10.2 ns | 14.8 ns | 0.69× |
| 1024 | 130.2 ns | 112.1 ns | 1.16× |
| 16384 | 3.69 µs | 1.66 µs | 2.22× |
| 262144 | 59.93 µs | 26.12 µs | 2.29× |

### `dense_products_f32`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64x64x64 | — | — | — |
| 256x256x256 | — | — | — |
| 1024x1024x1024 | — | — | — |
| 2048x128x2048 | — | — | — |
| 4096x64 | — | — | — |
| 4096x256 | — | — | — |
| 16384x64 | — | — | — |

### `dense_products_f64`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64x64x64 | — | — | — |
| 256x256x256 | — | — | — |
| 1024x1024x1024 | — | — | — |
| 2048x128x2048 | — | — | — |
| 4096x64 | — | — | — |
| 4096x256 | — | — | — |
| 16384x64 | — | — | — |

### `dot_f32`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64 | 4.9 ns | 8.1 ns | 0.60× |
| 1024 | 73.0 ns | 67.5 ns | 1.08× |
| 16384 | 1.28 µs | 519.8 ns | 2.45× |
| 262144 | 25.42 µs | 7.29 µs | 3.48× |

### `dot_f64`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64 | 8.8 ns | 12.8 ns | 0.68× |
| 1024 | 152.3 ns | 140.4 ns | 1.09× |
| 16384 | 3.15 µs | 3.22 µs | 0.98× |
| 262144 | 50.77 µs | 51.67 µs | 0.98× |

### `dotc_c32`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64 | 21.5 ns | 12.9 ns | 1.67× |
| 1024 | 331.9 ns | 294.4 ns | 1.13× |
| 16384 | 5.35 µs | 5.10 µs | 1.05× |
| 262144 | 85.00 µs | 81.97 µs | 1.04× |

### `dotc_c64`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64 | 48.5 ns | 19.4 ns | 2.49× |
| 1024 | 944.9 ns | 324.4 ns | 2.91× |
| 16384 | 15.35 µs | 6.39 µs | 2.40× |
| 262144 | 251.92 µs | 113.78 µs | 2.21× |

### `gemm_bf16`

> **Invalid arm — do not quote as bf16 performance** (Phase B5): `sonium_bf16` widens to f32 and routes through `sgemm`/scalar fallback; these rows measure conversion + fallback. See [INVALID_ARMS.md](INVALID_ARMS.md).


| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64x64x64 | — | — | — |
| 256x256x256 | — | — | — |
| 1024x1024x1024 | — | — | — |
| 2048x128x2048 | — | — | — |

### `gemm_c32`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64x64x64 | 11.98 µs | 12.32 µs | 0.97× |
| 256x256x256 | 215.40 µs | 215.21 µs | 1.00× |
| 1024x1024x1024 | 12.511 ms | 12.527 ms | 1.00× |
| 2048x128x2048 | 9.177 ms | 11.378 ms | 0.81× |

### `gemm_c64`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64x64x64 | 17.95 µs | 17.57 µs | 1.02× |
| 256x256x256 | 517.74 µs | 516.81 µs | 1.00× |
| 1024x1024x1024 | 35.131 ms | 35.082 ms | 1.00× |
| 2048x128x2048 | 28.662 ms | 34.013 ms | 0.84× |

### `gemm_f32`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64x64x64 | 981.0 ns | 955.6 ns | 1.03× |
| 256x256x256 | 29.35 µs | 29.48 µs | 1.00× |
| 1024x1024x1024 | 2.200 ms | 2.189 ms | 1.01× |
| 2048x128x2048 | 1.493 ms | 1.677 ms | 0.89× |

### `gemm_f64`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64x64x64 | 2.42 µs | 2.50 µs | 0.97× |
| 256x256x256 | 103.11 µs | 103.45 µs | 1.00× |
| 1024x1024x1024 | 7.993 ms | 8.176 ms | 0.98× |
| 2048x128x2048 | 5.802 ms | 9.057 ms | 0.64× |

### `gemv_c32`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64x64 | 1.01 µs | 3.31 µs | 0.30× |
| 256x256 | 17.23 µs | 60.00 µs | 0.29× |
| 1024x1024 | 119.15 µs | 1.124 ms | 0.11× |
| 4096x1024 | 601.23 µs | 13.997 ms | 0.04× |

### `gemv_c64`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64x64 | 1.65 µs | 3.20 µs | 0.52× |
| 256x256 | 33.13 µs | 63.48 µs | 0.52× |
| 1024x1024 | 230.85 µs | 3.089 ms | 0.07× |
| 4096x1024 | 1.217 ms | 18.901 ms | 0.06× |

### `gemv_f32`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64x64 | 1.33 µs | 2.23 µs | 0.60× |
| 256x256 | 34.90 µs | 58.68 µs | 0.59× |
| 1024x1024 | 866.51 µs | 1.103 ms | 0.79× |
| 4096x1024 | 3.478 ms | 115.046 ms | 0.03× |

### `gemv_f32_trans`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64x64 | 381.3 ns | 1.30 µs | 0.29× |
| 256x256 | 5.15 µs | 34.93 µs | 0.15× |
| 1024x1024 | 80.78 µs | 866.79 µs | 0.09× |
| 4096x1024 | 345.01 µs | 3.486 ms | 0.10× |

### `gemv_f64`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64x64 | 1.60 µs | 2.24 µs | 0.72× |
| 256x256 | 38.13 µs | 59.48 µs | 0.64× |
| 1024x1024 | 891.98 µs | 1.456 ms | 0.61× |
| 4096x1024 | 3.581 ms | 42.054 ms | 0.09× |

### `geqrf_f64`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 512 | 170.443 ms | 6.074 ms | 28.06× |
| 1024 | 1.412 s | 37.133 ms | 38.02× |
| 2048 | 21.576 s | 357.600 ms | 60.34× |
| 4096 | 243.557 s | 2.441 s | 99.77× |

### `getrf_f32`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 1024 | 7.607 ms | 4.238 ms | 1.79× |
| 2048 | 30.097 ms | 44.000 ms | 0.68× |

### `getrf_f64`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 512 | 7.525 ms | 1.153 ms | 6.52× |
| 1024 | 35.241 ms | 7.069 ms | 4.99× |
| 2048 | 164.678 ms | 51.974 ms | 3.17× |
| 4096 | 991.208 ms | 324.215 ms | 3.06× |

### `nrm2_c32`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64 | 4.9 ns | 12.2 ns | 0.41× |
| 1024 | 123.2 ns | 292.7 ns | 0.42× |
| 16384 | 2.54 µs | 5.09 µs | 0.50× |
| 262144 | 40.96 µs | 81.91 µs | 0.50× |

### `nrm2_c64`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64 | 9.5 ns | 109.1 ns | 0.09× |
| 1024 | 283.7 ns | 2.51 µs | 0.11× |
| 16384 | 5.09 µs | 40.91 µs | 0.12× |
| 262144 | 81.95 µs | 655.38 µs | 0.13× |

### `nrm2_f32`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64 | 3.0 ns | 8.4 ns | 0.36× |
| 1024 | 56.1 ns | 131.1 ns | 0.43× |
| 16384 | 1.25 µs | 2.53 µs | 0.50× |
| 262144 | 20.47 µs | 40.94 µs | 0.50× |

### `nrm2_f64`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64 | 5.5 ns | 18.8 ns | 0.29× |
| 1024 | 133.8 ns | 302.7 ns | 0.44× |
| 16384 | 2.54 µs | 5.11 µs | 0.50× |
| 262144 | 40.96 µs | 81.96 µs | 0.50× |

### `potrf_c32`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 512 | 7.532 ms | 4.898 ms | 1.54× |
| 1024 | 45.005 ms | 26.344 ms | 1.71× |
| 2048 | 305.954 ms | 133.960 ms | 2.28× |

### `potrf_c64`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 512 | 7.467 ms | 6.603 ms | 1.13× |
| 1024 | 43.586 ms | 33.015 ms | 1.32× |
| 2048 | 306.234 ms | 184.282 ms | 1.66× |

### `potrf_f32`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 1024 | 29.561 ms | 747.39 µs | 39.55× |
| 2048 | 207.578 ms | 6.902 ms | 30.08× |

### `potrf_f64`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 512 | 4.914 ms | 355.90 µs | 13.81× |
| 1024 | 30.631 ms | 2.993 ms | 10.24× |
| 2048 | 222.055 ms | 15.426 ms | 14.40× |
| 4096 | 1.774 s | 141.211 ms | 12.56× |

### `roofline_preflight_blas1`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| axpy_f32 | — | — | — |
| dot_f32 | — | — | — |
| scale_f32 | — | — | — |

### `roofline_preflight_cast`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| f32_to_f64 | — | — | — |
| f64_to_f32 | — | — | — |

### `roofline_preflight_copy`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| d2d_f32 | — | — | — |
| h2d_f32 | — | — | — |

### `roofline_preflight_gather4`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| f32 | — | — | — |

### `roofline_preflight_gemv`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| f32 | — | — | — |

### `roofline_preflight_overhead`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| synchronize | — | — | — |

### `roofline_preflight_spmv`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| csr_f32_prebaked | — | — | — |

### `scal_c32`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64 | 11.8 ns | 10.5 ns | 1.13× |
| 1024 | 190.4 ns | 138.8 ns | 1.37× |
| 16384 | 3.36 µs | 2.20 µs | 1.53× |
| 262144 | 47.30 µs | 40.63 µs | 1.16× |

### `scal_c64`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64 | 21.3 ns | 17.5 ns | 1.21× |
| 1024 | 330.1 ns | 254.3 ns | 1.30× |
| 16384 | 5.67 µs | 4.97 µs | 1.14× |
| 262144 | 123.75 µs | 89.83 µs | 1.38× |

### `scal_f32`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64 | 5.7 ns | 9.4 ns | 0.60× |
| 1024 | 52.4 ns | 59.4 ns | 0.88× |
| 16384 | 830.1 ns | 611.2 ns | 1.36× |
| 262144 | 19.02 µs | 9.61 µs | 1.98× |

### `scal_f64`

| shape | sonium | accelerate | gap |
|---|---|---|---|
| 64 | 10.1 ns | 12.2 ns | 0.83× |
| 1024 | 104.6 ns | 85.1 ns | 1.23× |
| 16384 | 1.71 µs | 1.23 µs | 1.40× |
| 262144 | 38.34 µs | 19.07 µs | 2.01× |

