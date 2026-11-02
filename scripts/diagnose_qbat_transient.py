"""Audit full SMOKE_TEST QBAT histories without promoting frozen baselines.

Use exact piecewise-linear integrals on the union of both observation grids.
Physical material work and full numerical dissipation close the native ledger;
the source's reported internal energy and arithmetic residual are separate
observables. All 46 histories remain strict comparison requirements.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

END = .02001


def load(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
        return json.load(stream)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def series(time, values):
    t, y = np.asarray(time, dtype=float), np.asarray(values, dtype=float)
    if len(t) < 2 or len(t) != len(y) or not np.isfinite(t).all() or not np.isfinite(y).all() \
            or not (np.diff(t) > 0).all() or t[0] != 0.:
        raise ValueError("Invalid finite history or observation grid")
    return t, y


def rms(t, y):
    return float(np.sqrt(np.sum(np.diff(t) * (y[:-1]**2 + y[:-1]*y[1:] + y[1:]**2) / 3)
                         / (t[-1]-t[0])))


def budget(a, b, relative):
    ta, ya = series(*a)
    tb, yb = series(*b)
    end = min(ta[-1],tb[-1])
    t = np.union1d(ta[ta <= end],tb[tb <= end])
    t = np.union1d(t,[end])
    x, y = np.interp(t,ta,ya), np.interp(t,tb,yb)
    return rms(t,x-y)/(relative*rms(t,y)+1e-8)


def source(path):
    data = load(path)
    if data["case"] != "SMOKE_TEST" or data["time"][-1] < .02:
        raise ValueError("Incomplete or unrelated source history")
    t = data["time"]
    channels = {name:(t,ch["values"]) for name,ch in data["channels"].items() if name != "TIME STEP"}
    if len(channels) != 46:
        raise ValueError("Source physical history coverage changed")
    for history in channels.values():
        series(*history)
    return channels


def native(path):
    data = load(path)
    if data["case"] != "SMOKE_TEST" or data["nodes"] != 172 or data["dofs"] != 1032 \
            or data["elements_per_part"] != [3,24,96] or data["end_time"] != END \
            or not data["native_formulation"].startswith("native QBAT12"):
        raise ValueError("Native full-case coverage/formulation changed")
    samples = data["samples"]
    time = [s["time"] for s in samples]
    if abs(time[-1]-END) > 1e-13:
        raise ValueError("Native integration does not reach original end time")
    channels = {name:(time,values) for name,values in data["native_histories"].items()}
    for history in channels.values():
        series(*history)
    peak = max(abs(s["external_work"]) for s in samples)
    if peak <= 0:
        raise ValueError("No physical external work")
    worst = reporting = identity = 0.
    for s in samples:
        physical = s["material_work"]+s["numerical_dissipation"]+s["kinetic"]+s["rotation"]-s["external_work"]
        report = s["material_work"]+s["reported_numerical_work"]
        worst = max(worst,abs(physical)/peak)
        identity = max(identity,abs(s["work_residual"]-physical)/peak)
        reporting = max(reporting,abs(s["internal"]-report)/peak)
        if s["numerical_dissipation"] < -1e-14*peak:
            raise ValueError("Negative numerical dissipation")
    return data,channels,{"relative_physical_closure":worst,"physical_identity_error":identity,
                          "reporting_identity_error":reporting,"physical_tolerance":1e-8,
                          "identity_tolerance":1e-12,"peak_external_work":peak}


def audit(native_paths, source_paths):
    nd = [native(p) for p in native_paths]
    sd = [source(p) for p in source_paths]
    names = set(sd[0])
    if any(set(ch)!=names for ch in sd+[n[1] for n in nd]):
        raise ValueError("Physical history coverage differs across levels")
    comparisons = {}

    def compare(name,a,b,tolerance):
        values = {key:budget(a[key],b[key],tolerance) for key in sorted(names)}
        comparisons[name] = {"passed_histories":sum(v<=1 for v in values.values()),
                             "physical_histories":len(values),"relative_tolerance":tolerance,
                             "absolute_rms_tolerance":1e-8,"budgets":values}

    compare("source_convergence",sd[0],sd[1],.01)
    compare("native_convergence",nd[0][1],nd[1][1],.001)
    for i in range(2):
        for j in range(2):
            compare(f"native_{i}_source_{j}",nd[i][1],sd[j],.01)
    passed = all(c["passed_histories"]==46 for c in comparisons.values()) and all(
        n[2]["relative_physical_closure"]<=1e-8 and n[2]["physical_identity_error"]<=1e-12
        and n[2]["reporting_identity_error"]<=1e-12 for n in nd)
    return {"case":"SMOKE_TEST","verified":False,"passed_all_checks":passed,
            "scope":"Full QBAT diagnostic; frozen reference adoption is a separate decision",
            "nodes":172,"dofs":1032,"elements_per_part":[3,24,96],"end":END,
            "comparisons":comparisons,"native_work_ledgers":[n[2] for n in nd],
            "source_sha256":{str(p):sha(p) for p in source_paths},
            "native_artifact_sha256":{str(p):sha(p) for p in native_paths},
            "diagnostic_script_sha256":sha(Path(__file__))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_coarse",type=Path)
    parser.add_argument("native_fine",type=Path)
    parser.add_argument("reference_coarse",type=Path)
    parser.add_argument("reference_fine",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    result = audit([args.native_coarse,args.native_fine],[args.reference_coarse,args.reference_fine])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    for name,comparison in result["comparisons"].items():
        print(name,comparison["passed_histories"],"/",comparison["physical_histories"],
              "worst",max(comparison["budgets"].values()))
    print("Diagnostic passed:",result["passed_all_checks"],"; frozen baseline remains unverified")


if __name__ == "__main__":
    main()
