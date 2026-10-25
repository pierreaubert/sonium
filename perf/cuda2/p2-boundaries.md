# PCG boundary evaluation

Coordinator used the P2 v2 release executable from worker2718379+ece4afa, production
equivalent to integration8c8638a+8bb91f7. Same deterministic fixture, f64, fixed
Jacobi action, zero start, total budget/tolerance, three interleaved rounds of ten
samples per mode. Every sample independently certifies host CSR residual/backward
error. Process query was empty at entry; raw samples and bootstrap summary retained.

Graph/host-scalar-baseline speedups: n5121.669x,1023 1.610x,1025 1.546x,
2048 1.543x,4096 1.443x,8192 1.187x. All intervals exclude1. Prior n10000 misses
the10% median reduction gate; n100000 is slower. The public session keeps a more
conservative <=1024 limit because application evidence is restricted to that scale.
A synthetic speedup up to8192 does not establish larger application eligibility.

The analyzer now accepts explicit input paths, validates paired sample IDs/counts,
and stratifies bootstrap draws by interleaved round. Existing primary summaries
were regenerated from unchanged raw samples. No rounding/tolerance was changed.

```bash
python3 perf/cuda2/p2-analyze.py perf/cuda2/p2-boundary-[0-9]*.json > perf/cuda2/p2-boundary-summary.json
```

The first custom racecheck command used an invalid filter spelling (`regex:pcg_`)
and executed no tests. Its CLI-error log is distinct from kernel diagnostics.
The correct Compute Sanitizer filter spelling is `regex=pcg_`.
