"""Audit every physical history of each independently admitted ball fixture."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from diagnose_qbat_transient import budget, series


CASES = {"original": ("INTERF/INT_7/small_boule",64),
         "igsti": ("INTERF/INT_7/igsti/small_boule_igsti",76),
         "dtmin": ("INTERF/INT_7/igsti/small_boule_igsti/dtmin_02",70)}
SCOPES = {"original": (149,113,.13), "igsti": (149,113,.13),
          "dtmin": (109,72,.0025)}
STARTER_SHA256 = {
    "original": "f80552da087d5e20c266a0f7b621cb9c81a4be58b58531947ab0d4fc3aada6ee",
    "igsti": "61ede4f4de8896d75dbfba2314c250ca2bf7aaa3846519812032067a314e66e6",
    "dtmin": "fc0c7bfcaa911c523e5d50f6c4f60e9afb9575cc6fc8b01eb74cc2de7ee927a4",
}


def load(path, reference, case="original"):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
        data = json.load(stream)
    identity, count = CASES[case]
    nodes, shells, end = SCOPES[case]
    if reference and data.get("case") != identity:
        raise ValueError("Unrelated reference case")
    if reference:
        meta = data.get("meta", {})
        if meta.get("normal_termination") is not True:
            raise ValueError("Reference lacks normal termination")
        if meta.get("deck_sha256", {}).get("starter") != STARTER_SHA256[case]:
            raise ValueError("Original physical starter changed")
    if not reference:
        if data.get("case",identity if case=="original" else None) != identity:
            raise ValueError("Unrelated native case")
        if case!="original" and (data.get("nodes"),data.get("shells"),data.get("end"))!=(nodes,shells,end):
            raise ValueError("Original fixture spatial/time scope changed")
    source_minimum = .0025-1e-9 if case == "dtmin" else .1299
    if data["time"][-1] < (source_minimum if reference else end-1e-14):
        raise ValueError("Incomplete original-duration history")
    channels = {name: (data["time"], values["values"] if reference else values)
                for name, values in data["channels"].items() if name != "TIME STEP"}
    if len(channels) != count:
        raise ValueError("Original physical history coverage changed")
    for history in channels.values():
        series(*history)
    return channels


def audit(native_paths, source_paths, case="original"):
    native = [load(p, False,case) for p in native_paths]
    source = [load(p, True,case) for p in source_paths]
    keys = set(source[0])
    if any(set(c) != keys for c in source+native):
        raise ValueError("Mismatched original history identities")
    comparisons = {}

    def compare(label, a, b, tolerance):
        values = {k: budget(a[k], b[k], tolerance) for k in sorted(keys)}
        comparisons[label] = dict(passed_histories=sum(v <= 1 for v in values.values()),
                                  physical_histories=len(keys), relative_tolerance=tolerance,
                                  absolute_rms_tolerance=1e-8, budgets=values)

    compare("source_convergence", *source, .01)
    compare("native_convergence", *native, .001)
    for i in range(2):
        for j in range(2):
            compare(f"native_{i}_source_{j}", native[i], source[j], .01)
    return dict(case=CASES[case][0], verified=False,
                physical_work_certified=False,
                scope=f"Exact union-knot piecewise-linear RMS; all{CASES[case][1]} physical histories strict, no exclusions or substitute scales. History diagnostics do not certify physical work.",
                comparisons=comparisons,
                artifact_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in native_paths+source_paths})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_coarse", type=Path)
    parser.add_argument("native_fine", type=Path)
    parser.add_argument("source_coarse", type=Path)
    parser.add_argument("source_fine", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case",choices=CASES,default="original")
    args = parser.parse_args()
    result = audit([args.native_coarse, args.native_fine],
                   [args.source_coarse, args.source_fine],args.case)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k: v["passed_histories"] for k, v in result["comparisons"].items()}))
