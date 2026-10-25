#!/usr/bin/env python3
"""Summarize paired CUDA2 PCG samples; no unavailable counter is synthesized."""
import json
from pathlib import Path
import random
import statistics

root = Path(__file__).resolve().parent
reports = []
for path in sorted(root.glob("p2-[0-9]*.json")):
    data = json.loads(path.read_text())
    groups = {}
    for row in data["samples"]:
        if row["round"]:
            groups.setdefault(row["mode"], []).append(row)
    baseline = groups["baseline_unfused_host_scalars"]
    for mode, rows in groups.items():
        base = [r["solve_ms"] for r in baseline]
        times = [r["solve_ms"] for r in rows]
        ratio = statistics.median(base) / statistics.median(times)
        rng = random.Random(20261025)
        draws = []
        for _ in range(10000):
            indices = [rng.randrange(len(rows)) for _ in rows]
            draws.append(statistics.median(base[i] for i in indices) /
                         statistics.median(times[i] for i in indices))
        draws.sort()
        reports.append({"shape": data["shape"], "mode": mode,
                        "median_ms": statistics.median(times), "speedup": ratio,
                        "paired_bootstrap_95_ci": [draws[249], draws[9749]],
                        "median_improvement_fraction": 1 - 1 / ratio,
                        "samples": len(rows),
                        "iterations": sorted({r["iterations"] for r in rows}),
                        "maximum_true_relative_residual": max(r["true_relative_residual"] for r in rows),
                        "allocation_operations": sorted({r["allocation_operations"] for r in rows}),
                        "decision": "baseline" if mode.startswith("baseline") else
                        "experimental_only_pending_application_and_boundary_gates"})
(root / "p2-summary.json").write_text(json.dumps(reports, indent=2) + "\n")
print(json.dumps(reports, indent=2))
