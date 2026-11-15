# Optional Phase B6 MUMPS cavity factor

`phase_b_mumps_shim.c` adapts a complex CSR cavity matrix to the installed
sequential MUMPS C ABI. It is loaded only for a sealed product using the
driver-basis path when `PHASE_B6_MUMPS` is present. The normal build and BLR
solver do not need MUMPS.

Build the shared library against matching MUMPS headers and a sequential
MUMPS library. On the development host, which has the versioned library but
no unversioned linker symlink, the command is:

```sh
cc -std=c11 -O2 -fPIC -shared native/phase_b_mumps_shim.c \
  -o target/libphase_b_mumps_shim.so -l:libzmumps_seq-5.6.so
```

For a run, set `PHASE_B6_DRIVER_BASIS=1`, `PHASE_B6_MUMPS=1`, and
`PHASE_B6_MUMPS_SHIM` to the absolute path of that library. Set
`PHASE_B6_MUMPS_OOC_DIR` to an existing directory with sufficient scratch
space; it defaults to `/tmp`. The library and its scratch files belong under
ignored build or temporary directories. MUMPS calls are serialized because
the sequential library has process-wide state.

The opt-in native check is:

```sh
PHASE_B6_MUMPS_SHIM="$PWD/target/libphase_b_mumps_shim.so" \
  cargo test --locked -p sonium-coupling \
  native_factor_reuses_complex_csr_for_two_rhs_vectors --lib -- --ignored
```
