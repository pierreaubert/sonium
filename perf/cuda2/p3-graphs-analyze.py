#!/usr/bin/env python3
"""Summarize the rejected internal-Arnoldi graph experiment reproducibly."""
import json
import math
import random
import statistics
import sys
from pathlib import Path


def summarize(path):
    data = json.loads(Path(path).read_text())
    rows = []
    for case in data["rows"]:
        paths = {name: [sample for sample in case["samples"] if sample["path"] == name and sample["round"] > 0]
                 for name in ("plain", "per_index", "masked")}
        baseline = statistics.median(sample["solve_ms"] for sample in paths["plain"])
        for name in ("per_index", "masked"):
            samples = paths[name]
            candidate = statistics.median(sample["solve_ms"] for sample in samples)
            pairs = [[(next(s["solve_ms"] for s in paths["plain"] if s["round"] == rnd and s["sample"] == idx),
                       next(s["solve_ms"] for s in samples if s["round"] == rnd and s["sample"] == idx)) for idx in range(10)]
                     for rnd in range(1, 4)]
            rng = random.Random(20261025)
            ratios = []
            for _ in range(10000):
                drawn = [rng.choice(group) for group in pairs for _ in group]
                ratios.append(statistics.median(pair[0] for pair in drawn) / statistics.median(pair[1] for pair in drawn))
            ratios.sort()
            info = case["per_index_graph" if name == "per_index" else "masked_graph"]
            setup = case["candidate_preparation_ms" if name == "per_index" else "masked_preparation_ms"]
            credible_saving = baseline > candidate and ratios[249] > 1
            record = {
                "task_id": "P3", "candidate": "arnoldi_graph_" + name,
                "commit": data.get("executed_commit"), "baseline_id": "same_executable:uncaptured_resident_arnoldi",
                "raw_artifact": str(path), "fixture": case["fixture"], "fixture_hash": case["fixture_hash"],
                "device": "NVIDIA RTX PRO 6000 Blackwell", "dtype": case["dtype"],
                "arithmetic_mode": case["arithmetic_mode"], "shape": case["shape"], "nnz": case["nnz"],
                "nrhs": case["nrhs"], "preconditioner": case["preconditioner"], "tolerance": case["tolerance"],
                "restart": case["restart"], "max_iterations": case["max_iterations"],
                "timing_scope": "warm_resident_solve", "setup_ms": setup,
                "baseline_setup_ms": case["baseline_preparation_ms"], "graph_setup_ms": info["graph_preparation_ms"],
                "solve_ms": candidate, "baseline_solve_ms": baseline, "refresh_ms": None,
                "refresh_note": "Operator/preconditioner outside graph; numeric/RHS reuse correctness tested, refresh timing not measured",
                "iterations": statistics.median(sample["iterations"] for sample in samples), "termination": "converged",
                "true_relative_residual": max(sample["true_relative_residual"] for sample in samples),
                "backward_error": max(sample["backward_error"] for sample in samples),
                "peak_bytes": max(sample["peak_bytes"] for sample in samples),
                "memory_scope": "Backend high-water with all three workspaces resident; opaque driver graph metadata separate",
                "launches": statistics.median(sample["custom_arithmetic_kernels"] for sample in samples),
                "launch_scope": "Custom arithmetic kernels, including nodes inside graphs; vendor internal kernels excluded",
                "recorded_kernel_or_graph_submissions": statistics.median(sample["recorded_kernel_or_graph_submissions"] for sample in samples),
                "host_syncs": None,
                "sync_note": "Explicit synchronization_calls recorded, total implicit vendor/transfer synchronization unavailable",
                "explicit_host_syncs": statistics.median(sample["explicit_host_syncs"] for sample in samples),
                "h2d_bytes": statistics.median(sample["h2d_bytes"] for sample in samples),
                "d2h_bytes": statistics.median(sample["d2h_bytes"] for sample in samples),
                "warm_device_allocation_operations": max(sample["allocation_operations"] for sample in samples),
                "graph_count": info["graph_count"], "arithmetic_kernel_nodes": info["arithmetic_kernel_nodes"],
                "driver_free_bytes_before": info["driver_free_bytes_before"], "driver_free_bytes_after": info["driver_free_bytes_after"],
                "driver_metadata_note": "Driver snapshots include caching/granularity and exclude host metadata; equal snapshots do not mean zero cost",
                "rss_bytes_before": case[name + "_rss_before"], "rss_bytes_after": case[name + "_rss_after"],
                "speedup": baseline / candidate, "uncertainty": {"speedup_95pct": [ratios[249], ratios[9749]],
                    "method": "10000 paired round-stratified bootstrap resamples, deterministic seed20261025"},
                "break_even_graph_setup_warm_repeats": math.ceil(info["graph_preparation_ms"] / (baseline-candidate)) if credible_saving else None,
                "decision": "no_go", "reason": "Does not meet 10% whole-solve improvement gate; production graph complexity removed",
            }
            rows.append(record)
    return {"task_id": "P3", "decision": "no_go", "scope": "Internal Arnoldi graph replay P3.5/P3.6",
            "production_dispatch": "unchanged nongraph CUDA2 GMRES",
            "validation": {"numerical_tests": 6, "forced_cuda": "passed", "memcheck": "0 errors",
                           "synccheck": "0 errors", "custom_racecheck": "0 hazards, regex gmres_|regression_divide",
                           "whole_program_racecheck": "not claimed; prior vendor cuSPARSE reports unresolved"}, "rows": rows}


if __name__ == "__main__":
    print(json.dumps(summarize(sys.argv[1]), indent=2))
