"""Compare all original LEAK histories without claiming physical-work qualification."""
import argparse
import hashlib
import json
from pathlib import Path

from diagnose_leak_source import STARTERS, REFERENCE_STATE, QADIAGS, REFINEMENT_PAIRS, load as source
from diagnose_qbat_transient import budget, series

CASE = "LOIS/LEAK_MAT/run2_LAW19_quads"


def native(path, names):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    time = [r["time"] for r in rows]
    if not time or time[0] != 0. or time[-1] != 40.:
        raise ValueError("Incomplete original native END40 trajectory")
    for row in rows:
        if row.get("full_case_qualified") is not False or row.get("physical_work_certified") is not False:
            raise ValueError("Diagnostic cannot inherit a qualification claim")
        if set(row.get("original_histories", {})) != set(names):
            raise ValueError("All36 original physical histories required")
    channels = {name: series(time, [row["original_histories"][name] for row in rows])
                for name in names}
    return channels


def audit(native_jobs, source_jobs):
    if native_jobs.get("case") != CASE or native_jobs.get("end") != 40:
        raise ValueError("Unrelated original native case")
    if native_jobs["input_sha256"].get("RBPLI_0000.rad") != STARTERS[CASE] \
            or native_jobs["input_sha256"].get("REFSTA_file") != REFERENCE_STATE \
            or native_jobs["input_sha256"].get("qadiags.inc") != QADIAGS:
        raise ValueError("Original native physical inputs changed")
    physical = Path(native_jobs["physical_input_root"])
    if any(hashlib.sha256((physical / name).read_bytes()).hexdigest() != digest
           for name, digest in native_jobs["input_sha256"].items()):
        raise ValueError("Native physical input identity no longer matches launch")
    jobs = [j for j in source_jobs["runs"] if j["case"] == CASE]
    if [j["level"] for j in jobs] != ["coarse", "fine"]:
        raise ValueError("Both original source levels required")
    if [j["scale"] for j in jobs] not in REFINEMENT_PAIRS:
        raise ValueError("Unadmitted source refinement pair")
    references = [source(Path(j["reference_artifact"]), j) for j in jobs]
    names = references[0].keys()
    if len(names) != 36 or references[1].keys() != names:
        raise ValueError("Original source channel coverage changed")
    root = Path(native_jobs["root"])
    if hashlib.sha256((root / "native").read_bytes()).hexdigest() != native_jobs["executable_sha256"]:
        raise ValueError("Retained executed native binary changed")
    runs = native_jobs["runs"]
    if [r["level"] for r in runs] != ["coarse", "fine"]:
        raise ValueError("Both native temporal levels required")
    paths = [root / (r["level"] + ".jsonl") for r in runs]
    for run in runs:
        text = (root / (run["level"] + ".summary.log")).read_text()
        summary, _ = json.JSONDecoder().raw_decode(text)
        if summary.get("end") != 40. or summary.get("nodes") != 602 or summary.get("shells") != 612 \
                or summary.get("maximum_dt") != run["maximum_dt"] or "SUCCESS:" not in text:
            raise ValueError("Native completion or full physical mesh is unverified")
    histories = [native(p, names) for p in paths]
    comparisons = {}

    def compare(label, a, b, relative):
        values = {name: budget(a[name], b[name], relative) for name in sorted(names)}
        comparisons[label] = dict(passed_histories=sum(v <= 1. for v in values.values()),
                                  physical_histories=36, relative_tolerance=relative,
                                  absolute_rms_tolerance=1e-8, budgets=values)

    compare("source_convergence", *references, .01)
    compare("native_convergence", *histories, .001)
    for i in range(2):
        for j in range(2):
            compare(f"native_{i}_source_{j}", histories[i], references[j], .01)
    return dict(case=CASE, full_case_qualified=False, physical_work_certified=False,
                scope="All36 original histories,all four native/source comparisons and independent temporal convergence;exact union-knot piecewise-linear RMS. Physical-work qualification remains separate and incomplete.",
                all_history_comparisons_pass=all(c["passed_histories"] == 36 for c in comparisons.values()),
                comparisons=comparisons,
                native_artifact_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_jobs", type=Path)
    parser.add_argument("source_jobs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(json.loads(args.native_jobs.read_text()), json.loads(args.source_jobs.read_text()))
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print({k: v["passed_histories"] for k, v in result["comparisons"].items()})
