#!/usr/bin/env python3
"""Reproduce matched GMRES median ratios and a stratified bootstrap interval."""
import json
import math
import random
import statistics
import sys
from pathlib import Path


def analyze(path):
    result = []
    for row in json.loads(Path(path).read_text())["rows"]:
        groups = {
            name: [sample for sample in row["samples"] if sample["path"] == name and sample["round"] > 0]
            for name in ("baseline", "candidate")
        }
        baseline = statistics.median(sample["solve_ms"] for sample in groups["baseline"])
        candidate = statistics.median(sample["solve_ms"] for sample in groups["candidate"])
        # Preserve the three rounds and resample paired observations within each.
        rng = random.Random(20261025)
        pairs = [
            [(next(sample["solve_ms"] for sample in groups["baseline"] if sample["round"] == rnd and sample["sample"] == idx),
              next(sample["solve_ms"] for sample in groups["candidate"] if sample["round"] == rnd and sample["sample"] == idx))
             for idx in range(10)]
            for rnd in range(1, 4)
        ]
        ratios = []
        for _ in range(10000):
            drawn = [rng.choice(group) for group in pairs for _ in group]
            ratios.append(statistics.median(pair[0] for pair in drawn) / statistics.median(pair[1] for pair in drawn))
        ratios.sort()
        interval = [ratios[249], ratios[9749]]
        first = {name: next(sample["solve_ms"] for sample in row["samples"] if sample["path"] == name and sample["round"] == 0)
                 for name in groups}
        delta_setup = row["candidate_preparation_ms"] + first["candidate"] - row["baseline_preparation_ms"] - first["baseline"]
        stats = {name: {key: statistics.median(sample[key] for sample in group)
                        for key in ("iterations", "launches", "library_operations", "explicit_host_syncs", "d2h_operations", "d2h_bytes", "h2d_operations", "h2d_bytes", "allocation_operations", "staging_allocation_operations")}
                 for name, group in groups.items()}
        result.append({"source": str(path), "dtype": row["dtype"], "n": row["shape"][0],
                       "fixture_hash": row["fixture_hash"], "baseline_median_ms": baseline,
                       "candidate_median_ms": candidate, "speedup": baseline / candidate,
                       "speedup_bootstrap_95pct": interval, "cold_setup_delta_ms": delta_setup,
                       "break_even_warm_repeats": math.ceil(max(0, delta_setup) / (baseline-candidate)) if baseline > candidate else None,
                       "decision": "small_fixture_candidate" if baseline/candidate >= 1.1 and interval[0] > 1 else "retain_existing_path",
                       "counters": stats})
    return result


if __name__ == "__main__":
    print(json.dumps([row for path in sys.argv[1:] for row in analyze(path)], indent=2))
