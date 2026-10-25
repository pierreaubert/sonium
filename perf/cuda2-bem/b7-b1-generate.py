#!/usr/bin/env python3
"""Derive the benchmark-only optional value/derivative kernel from production."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
s=(ROOT/'crates/sonium-compute/src/cuda/kernels/bem_kernels.cu').read_text()
a=s.index('extern "C" __global__ void sonium_bem_quadrature_pair_c64_derivative(')
b=s.index('// One row per thread gives',a)
f=s[a:b].replace('sonium_bem_quadrature_pair_c64_derivative(','probe_combined(').replace('    SoniumBemRegularPairOutF64* out,','    SoniumBemRegularPairOutF64* out,\n    SoniumBemRegularPairOutF64* values,',1)
f=f.replace('    Complex64 acc_g = {0.0, 0.0};','    SoniumBemRegularPairOutF64 value = {};\n    Complex64 acc_g = {0.0, 0.0};',1)
f=f.replace('            acc_e.re += dedge_factor.re * edge_scale;','            value.e = cadd_f64(value.e, cscale_f64(edge_factor, edge_scale));\n            acc_e.re += dedge_factor.re * edge_scale;')
f=f.replace('        const Complex64 dkernel_factor = {','        const Complex64 kernel_factor = cmul_f64(green, z1);\n        value.g = cadd_f64(value.g, green);\n        value.h = cadd_f64(value.h, cscale_f64(kernel_factor, r_dot_ny));\n        value.ht = cadd_f64(value.ht, cscale_f64(kernel_factor, r_dot_nx));\n        const Complex64 dkernel_factor = {')
f=f.replace('            acc_e.re += dvalue.re;','            value.e = cadd_f64(value.e, cmul_f64(green, e_factor));\n            acc_e.re += dvalue.re;')
f=f.replace('        } else if (sample.kind == 1u) {','        } else if (sample.kind == 1u) {\n            value.e = cadd_f64(value.e, cscale_f64(green, k2 * normal_dot));')
f=f.replace('    out[out_offset + gid * out_stride] =\n        SoniumBemRegularPairOutF64{acc_g, acc_h, acc_ht, acc_e};\n}', '    out[out_offset + gid * out_stride] =\n        SoniumBemRegularPairOutF64{acc_g, acc_h, acc_ht, acc_e};\n    values[out_offset + gid * out_stride] = value;\n}')
assert 'values[out_offset' in f
out=Path.home()/'tmp/cuda2-bem/b7-b1-generated.cuh'
out.write_text('// Generated benchmark kernel; exact producer hash is in the run manifest.\n'+f)
print(out)
