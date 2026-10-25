#!/usr/bin/env python3
"""Summarize only accuracy-qualified, guarded B6 interleaved measurements."""
import json
from pathlib import Path
import random
import statistics


def ratio_interval(baseline, candidate):
    rng = random.Random(6)
    ratios = []
    for _ in range(5000):
        selection = [rng.randrange(len(baseline)) for _ in baseline]
        ratios.append(statistics.median(candidate[i] for i in selection)/statistics.median(baseline[i] for i in selection))
    ratios.sort()
    return [ratios[int(0.025*len(ratios))], ratios[int(0.975*len(ratios))]]


def main():
    results = []
    for path in sorted(Path("perf/cuda2-bem").glob("b6-workflow-*.json")):
        if path.name.endswith(".guard.json") or path.name == "b6-workflow-summary.json":
            continue
        data = json.loads(path.read_text())
        guard = json.loads(path.with_suffix(path.suffix+".guard.json").read_text())
        result = {"artifact": str(path), "geometry": data["geometry"], "mode": data["mode"],
                  "receivers": data["receivers"], "cold": data["cold"],
                  "prepared_setup_ms": data["prepared_setup_ms"],
                  "correction_pairs": data["correction_pairs"],
                  "prepared_additional_pool_bytes": data["prepared_additional_pool_bytes"],
                  "timing_guard_passed": guard["timing_admissible"]}
        pairs = {}
        for row in data["warm"]:
            pairs.setdefault((row["round"], row["sample"]), {})[row["arm"]] = row
        qualified = (guard["timing_admissible"] and data["both_arms_physically_qualified"]
                     and len(pairs) == 30 and all(len(pair) == 2 for pair in pairs.values()))
        result["complete_accuracy_qualified_30_pairs"] = qualified
        if qualified:
            for metric in ["field_ms", "total_ms"]:
                baseline = [pair["legacy7"][metric] for _, pair in sorted(pairs.items())]
                candidate = [pair["prepared"][metric] for _, pair in sorted(pairs.items())]
                ratio = statistics.median(candidate)/statistics.median(baseline)
                interval = ratio_interval(baseline, candidate)
                result[metric] = {"baseline_median": statistics.median(baseline),
                                  "candidate_median": statistics.median(candidate),
                                  "candidate_over_baseline": ratio,
                                  "paired_bootstrap95_ratio": interval,
                                  "10_percent_gate": ratio <= 0.9 and interval[1] < 1.,
                                  "regression_over5_percent": ratio > 1.05}
            field_savings = result["field_ms"]["baseline_median"]-result["field_ms"]["candidate_median"]
            result["setup_break_even_calls"] = max(0., data["prepared_setup_ms"]-data["legacy_setup_ms"])/field_savings if field_savings > 0 else None
            result["total_workflow_gate"] = result["total_ms"]["10_percent_gate"]
        else:
            result["total_workflow_gate"] = False
            result["reason"] = "No promotion without both physical budgets, clean guard and all 3x10 interleaved pairs."
        results.append(result)
    Path("perf/cuda2-bem/b6-workflow-summary.json").write_text(json.dumps({"schema":"sonium.cuda2-bem.b6-workflow-summary/v1", "cases":results}, indent=2)+"\n")


if __name__ == "__main__":
    main()
