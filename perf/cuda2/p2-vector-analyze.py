#!/usr/bin/env python3
"""Summarize independently certified P2-A/B/C comparisons with paired uncertainty."""
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

ROOT = Path(__file__).resolve().parent
CODE_COMMIT = "356523824df36b035e8b4bd8c9f7e36da35d419e"
rows = []
for n in (1024, 10000, 100000):
    path = ROOT / f"p2-vector-{n}.json"
    data = json.loads(path.read_text())
    baseline = [r for r in data["samples"]
                if r["round"] and r["mode"] == "baseline_unfused_host_scalars"]
    assert len(baseline) == 30
    for mode in dict.fromkeys(r["mode"] for r in data["samples"]):
        samples = [r for r in data["samples"] if r["round"] and r["mode"] == mode]
        assert len(samples) == 30
        assert all(r["termination"] == "converged" and
                   math.isfinite(r["true_relative_residual"]) and
                   r["true_relative_residual"] <= data["tolerance"] and
                   math.isfinite(r["backward_error"]) for r in samples)
        assert {(r["round"], r["sample"]) for r in samples} == {
            (r["round"], r["sample"]) for r in baseline}
        base_times = [r["solve_ms"] for r in baseline]
        times = [r["solve_ms"] for r in samples]
        median = statistics.median(times)
        rng = random.Random(20261025)
        draws = []
        for _ in range(10000):
            indices = [rng.randrange(30) for _ in range(30)]
            draws.append(statistics.median(base_times[i] for i in indices) /
                         statistics.median(times[i] for i in indices))
        draws.sort()
        setup = None
        if mode == "fused_vectors_host_scalars":
            setup = data["host_vector_prepare_ms"]
        elif mode == "fused_device_scalars":
            setup = data["candidate_prepare_ms"][0]
        elif mode == "fused_device_scalars_graph":
            setup = data["candidate_prepare_ms"][1]
        first = next(r for r in data["samples"] if not r["round"] and r["mode"] == mode)
        rows.append({
            "task_id": "P2-A-separate", "commit": CODE_COMMIT,
            "base": "b2bb2c71636bf217942b28f3c77525f8c4ce1bb7",
            "fixture_hash": data["fixture_hash"], "device": "RTX PRO 6000 Blackwell",
            "dtype": "f64", "arithmetic_mode": "f64_full_precision_standard_pcg",
            "shape": data["shape"], "nnz": data["nnz"], "nrhs": 1,
            "preconditioner": "Jacobi inverse diagonal 1/3", "tolerance": data["tolerance"],
            "mode": mode, "timing_scope": "warm_resident_solve_including_zero_reset",
            "setup_ms": setup, "setup_note": "compile/scratch/vendor prep; matrix upload excluded; baseline cold extra setup not isolated",
            "solve_ms": median, "first_solve_ms": first["solve_ms"],
            "refresh_ms": None, "download_ms": statistics.median(r["download_ms"] for r in samples),
            "iterations": sorted({r["iterations"] for r in samples}),
            "termination": "converged", "true_relative_residual": max(r["true_relative_residual"] for r in samples),
            "backward_error": max(r["backward_error"] for r in samples),
            "peak_bytes": None, "launches": None, "host_syncs": None,
            "h2d_bytes": None, "d2h_bytes": None,
            "allocation_operations": sorted({r["allocation_operations"] for r in samples}),
            "staging_allocation_operations": sorted({r["staging_allocation_operations"] for r in samples}),
            "baseline_id": f"p2-vector-{n}-baseline", "speedup": statistics.median(base_times) / median,
            "uncertainty": {"method": "paired bootstrap median ratio, 10000 resamples, seed 20261025",
                            "confidence": 0.95, "interval": [draws[249], draws[9749]]},
            "rounds": 3, "samples_per_round": 10,
            "break_even_repeats": None,
            "break_even_note": "matched baseline cold setup not measured; do not infer one-off/application wall-time gain",
            "raw_artifact": path.name, "raw_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "decision": "matched_baseline" if mode.startswith("baseline") else "benchmark_only_measured_candidate_no_production_promotion",
        })
sanitizers = []
for tool in ("memcheck", "synccheck", "racecheck"):
    log = ROOT / f"p2-vector-{tool}.raw.log"
    text = log.read_text()
    expected = ("RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
                if tool == "racecheck" else "ERROR SUMMARY: 0 errors")
    assert expected in text, f"Missing successful {tool} evidence"
    sanitizers.append({"tool": tool, "shape": [1027, 1027], "status": "passed",
                       "kernel_filter": "regex=host_(vectors|direction|reduce)" if tool == "racecheck" else None,
                       "summary": expected, "raw_artifact": log.name,
                       "raw_sha256": hashlib.sha256(log.read_bytes()).hexdigest()})
output = {
    "task_id": "P2-A-separate", "rows": rows, "sanitizers": sanitizers,
    "invariants": ["same fixed CSR/RHS/Jacobi/zero guess/tolerance/max iterations",
                   "independent CPU CSR true residual and normwise backward error every sample",
                   "all initializations inside solve timing; output download/certification outside every mode",
                   "no CPU fallback; actual CUDA execution under shared GPU lock"],
    "attribution_limits": [
        "A has ordinary host alpha/beta/curvature/stopping and no graph/device recurrence state",
        "A fuses vector phases and rho/norm production; parallel partial finalization is part of this data-fusion candidate",
        "baseline uses cuBLAS dot(r,r) sqrt norm; A/B/C use stable scaled norm partials",
        "A retains vendor host-returning pTq; B/C use prepared custom dot plus serial finalization",
        "therefore A-to-B differences do not isolate device control alone; B-to-C isolates graph replay",
        "benchmark direct CUDA launches and vendor scalar transfers are not fully reflected in backend telemetry totals",
    ],
}
(ROOT / "p2-vector-results.json").write_text(json.dumps(output, indent=2) + "\n")
for row in rows:
    print(row["shape"][0], row["mode"], f'{row["solve_ms"]:.6f}',
          f'{row["speedup"]:.4f}', row["uncertainty"]["interval"])
