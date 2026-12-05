# Frozen cabinet cross-check

The release pipeline and exporter share the same 1 kHz cabinet fixture. The
export contains the original 528 oriented panels, the 72 CEA receivers,
signed wall admittance, prescribed piston velocity, and the native complex
receiver pressures. The Python comparator welds duplicate seam vertices at
roundoff scale and checks closure and orientation before solving.

From the workspace root, with an isolated Python environment containing
`bempp-cl==0.4.2`, NumPy and SciPy:

```sh
cargo run -p sonium-sim-speaker --example speaker_bempp_export -- target/frozen-cabinet.json
OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=4 python \
  crates/sonium-sim-speaker/qualification/speaker_bempp_compare.py \
  target/frozen-cabinet.json target/frozen-cabinet-bempp.json --refine --refine
```

The independent dense Galerkin solver uses continuous P1 pressure and
discontinuous DP1 normal derivative with the combined-field signs from
[the BEM qualification workflow](../../sonium-bem/qualification/README.md).
The default quadrature orders 4 and 6 measure integration sensitivity on the original mesh. Each occurrence of `--refine` adds one midpoint refinement at the final quadrature order, preserving the cabinet, source regions and receiver coordinates. The output retains complex pressure in peak pascals
and derives SPL from RMS pressure. The comparison applies no phase alignment
or amplitude fitting.

At 1 kHz, the native and independent solvers gave the following receiver levels on identical planar facets. Each refinement preserved the geometry, wall conditions and receiver coordinates. Levels are in dB SPL.

| Panels | Native, on axis | Bempp order 6, on axis | Native, rear | Bempp order 6, rear |
|---:|---:|---:|---:|---:|
| 528 | 57.593 | 56.822 | 46.600 | 44.848 |
| 2,112 | 57.286 | 56.837 | 45.928 | 44.850 |
| 8,448 | 57.110 | 56.846 | 45.529 | 44.870 |

On 528 panels, raising the Bempp quadrature order from 4 to 6 changed SPL by at most 0.0010 dB across all 72 receivers. At order 6, the maximum change between successive meshes fell from 0.139 to 0.033 dB. The relative complex pressure change fell from 1.167% to 0.335%, using the finer array as the denominator. The last native refinement changed rear SPL by 0.398 dB. On the finest shared mesh the two methods still differed by 0.265 dB on axis and 0.659 dB at the rear, both above the fixture's 0.25 dB tolerance. The historical release fixture remains unqualified. [Independent complex pressures and solve residuals](../../../target/review-followup-20261204/bempp-three-meshes.json)
