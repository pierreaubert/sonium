#!/usr/bin/env python3
"""Summarize the safe private-PCG-graph revision; old full-capture rows are historical."""
import hashlib
import json
from pathlib import Path
import random
import statistics

ROOT = Path(__file__).resolve().parent
rows = []

def interval(reference, candidate):
    rng = random.Random(20261025)
    ratios = []
    for _ in range(10000):
        indices = [rng.randrange(30) for _ in range(30)]
        ratios.append(statistics.median(reference[i] for i in indices) /
                      statistics.median(candidate[i] for i in indices))
    ratios.sort()
    return [ratios[249], ratios[9749]]

for n in (512, 1024, 10000, 100000):
    path = ROOT / f"p2-safe-graphs-{n}.json"
    data = json.loads(path.read_text())
    groups = {mode: [s for s in data["samples"] if s["round"] and s["mode"] == mode]
              for mode in dict.fromkeys(s["mode"] for s in data["samples"])}
    baseline = [s["solve_ms"] for s in groups["baseline_unfused_host_scalars"]]
    fused = [s["solve_ms"] for s in groups["fused_device_scalars"]]
    for mode, samples in groups.items():
        assert len(samples) == 30
        assert all(s["termination"] == "converged" and
                   s["true_relative_residual"] <= data["tolerance"] for s in samples)
        times = [s["solve_ms"] for s in samples]
        median = statistics.median(times)
        setup = None if mode.startswith("baseline") else data["candidate_prepare_ms"][int("private_custom_graph" in mode)]
        first = next(s for s in data["samples"] if not s["round"] and s["mode"] == mode)
        rows.append({
            "task_id": "P2-private-capture", "commit": "0e1c9fd",
            "dependency": "6566092", "base": "2e332f4b4fd055736ca3de54459c77247f008734",
            "fixture_hash": data["fixture_hash"], "device": "RTX PRO 6000 Blackwell",
            "dtype": "f64", "arithmetic_mode": "full_precision_standard_pcg",
            "shape": data["shape"], "nnz": data["nnz"], "nrhs": 1,
            "preconditioner": "Jacobi inverse 1/3", "tolerance": data["tolerance"],
            "mode": mode, "graph_scope": data["graph_scope"] if "graph" in mode else "none",
            "timing_scope": "warm_resident_solve_including_zero_reset",
            "setup_ms": setup, "setup_note": "compile/scratch/vendor preprocessing; fixed B-then-C preparation order; baseline cold not isolated",
            "solve_ms": median, "first_solve_ms": first["solve_ms"],
            "download_ms": statistics.median(s["download_ms"] for s in samples),
            "refresh_ms": None, "iterations": sorted({s["iterations"] for s in samples}),
            "termination": "converged", "true_relative_residual": max(s["true_relative_residual"] for s in samples),
            "backward_error": max(s["backward_error"] for s in samples),
            "peak_bytes": None, "launches": None, "host_syncs": None,
            "h2d_bytes": None, "d2h_bytes": None, "graph_driver_resource_bytes": None,
            "allocation_operations": sorted({s["allocation_operations"] for s in samples}),
            "staging_allocation_operations": sorted({s["staging_allocation_operations"] for s in samples}),
            "baseline_id": f"p2-safe-graphs-{n}-baseline",
            "speedup": statistics.median(baseline) / median,
            "uncertainty": {"method": "paired bootstrap median ratio; 10000 resamples; seed 20261025", "confidence": 0.95, "interval": interval(baseline, times)},
            "speedup_vs_nongraph_fused": statistics.median(fused) / median,
            "uncertainty_vs_nongraph_fused": interval(fused, times),
            "rounds": 3, "samples_per_round": 10,
            "break_even_repeats": None,
            "break_even_note": "matched cold graph penalty not isolated; no >=10% incremental graph win in any tested shape",
            "decision": "baseline" if mode.startswith("baseline") else "experimental_graph_not_selected_for_public_dispatch" if "graph" in mode else "small_regime_nongraph_candidate_pending_public_application_regate" if n <= 1024 else "outside_promoted_domain",
            "raw_artifact": path.name, "raw_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
validation = []
for tool in ("memcheck", "synccheck", "racecheck"):
    path = ROOT / f"p2-safe-graphs-{tool}.log"
    text = path.read_text()
    expected = "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)" if tool == "racecheck" else "ERROR SUMMARY: 0 errors"
    assert expected in text
    assert "5 passed; 0 failed" in text
    validation.append({"tool": tool, "status": "passed", "summary": expected,
                       "kernel_filter": "regex=pcg_(dot|vectors|direction|finalize).*" if tool == "racecheck" else None,
                       "raw_artifact": path.name, "raw_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
output = {"task_id": "P2-private-capture", "rows": rows, "validation": validation,
          "safety_contract": ["fresh unexposed preparation stream; no capture on shared backend stream",
                              "validated raw u64 pointer arguments only; no CudaSlice tracking in callback",
                              "custom kernels only; vendor SpMV outside graph on original stream",
                              "graph upload/replay on original stream; private owner retains allocations and kernel functions",
                              "mutable methods serialize own replay/update; graph dropped before dependencies",
                              "unrelated safe backend copies and simultaneous preparation exercised by forced CUDA tests"],
          "recommendation": "Use nongraph B for small public PCG; private custom graph stays explicit experimental. Old whole-iteration graph timing rows do not describe current execution."}
(ROOT / "p2-safe-graphs-results.json").write_text(json.dumps(output, indent=2) + "\n")
for row in rows:
    print(row["shape"][0], row["mode"], f'{row["solve_ms"]:.6f}',
          f'{row["speedup"]:.4f}', f'{row["speedup_vs_nongraph_fused"]:.4f}')
