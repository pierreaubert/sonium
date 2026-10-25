# Grouped vendor GEMM contract

Use complete actual HCA operators, including dense fallback, global row/column
DOF maps and all accepted low-rank blocks. Independently certify six CPU probes
against the corrected direct TBEM operator at 1e-3. Native per-block vendor,
shape-grouped vendor, production packed kernels and whole represented-dense
cuBLAS must all reproduce the same full represented action within 1e-11.
No physical observable accuracy is inferred from that algebraic certificate.

Group dense products by (m,n), projections by (rank,n), and combines by (m,rank).
The low-rank convention is U V-transpose, with no conjugation. Vendor paths
include a retained indexed gather and row-owned reduction of private block
outputs, so overlapping global target blocks have no races. All outputs are
checked after every timed action; that D2H reference check is outside resident
action timing. Timed actions include host launch overhead and stream completion.

RHS1 and16 are bounded comparison widths. Three warmups precede three
interleaved rounds of ten samples per arm. CPU/GPU locks and an otherwise idle
GPU are required for promotion. Setup, grouped pointer metadata, per-RHS
workspaces and a 16MiB explicit cuBLAS workspace are recorded. A checked 2GiB
manual allocation budget includes all coexisting explicit arrays. This is not
MemoryPool quota evidence; opaque vendor/module allocation peaks remain unknown.
A grouped per-block vendor implementation is a standalone candidate, not the
existing production legacy action. The production custom kernels are included
unchanged; the represented dense comparator is built from the same exported
blocks and is not a replacement CUDA dense admission policy.

Promotion requires ratio>=1/0.9 with bootstrap confidence excluding one in the
declared regime. No universal kernel, approximation, source/basis, resource or
automatic dispatch change is authorized by these measurements.
