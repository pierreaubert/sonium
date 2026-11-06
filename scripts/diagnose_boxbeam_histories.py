"""Retain every original BOXBEAM history in strict native/source diagnostics."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from audit_ams_runtime import PIN, STARTER, ENGINE, legacy_name
from diagnose_boxbeam_source import GOLD, load as refined_source
from diagnose_qbat_transient import budget, series

BASELINE_SHA="b77523a562ac8f46652f6b55f0b1bf98efe70bcdf068f5489b1ac29a2151784c"
INCLUDE="130b846f8a588888aa1839d18a7a147c1f8f9d5c2fcf93f92ff85dac96609a26"


def baseline():
    path=GOLD/"original_reference.json.gz";raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=BASELINE_SHA:raise ValueError("Pinned original BOXBEAM baseline changed")
    doc=json.loads(gzip.decompress(raw));meta=doc["meta"]
    if doc.get("case")!="AMS/boxbeam" or meta.get("engine_commit")!=PIN or meta.get("deck_sha256")!=dict(starter=STARTER,engine=ENGINE):
        raise ValueError("Original BOXBEAM physical input/source identity changed")
    result={legacy_name(k):(doc["time"],v if isinstance(v,list) else v["values"]) for k,v in doc["channels"].items() if legacy_name(k)!="TIME STEP"}
    if len(result)!=37 or len(doc["time"])!=801:raise ValueError("Original complete history coverage changed")
    for values in result.values():series(*values)
    return result


def native(path,job,names):
    if job.get("case")!="AMS/boxbeam" or job.get("end")!=8.01 or job.get("factor")!=.67 \
            or job.get("physical_histories")!=37 or job.get("complete") is not True or job.get("normal_exit")!=0 \
            or job.get("full_case_qualified") is not False:
        raise ValueError("Complete original-scope native run required")
    for key in ["target","maximum_dt","native_tolerance"]:
        if not math.isfinite(job.get(key,math.nan)) or job[key]<=0.:raise ValueError("Invalid native time/solve controls")
    executed={Path(k).name:v for k,v in job.get("executed_input_sha256",{}).items()}
    if any(executed.get(k)!=v for k,v in {"BOXBEAM_0000.rad":STARTER,"BOXBEAM_0001.rad":ENGINE,"qadiags.inc":INCLUDE}.items()):
        raise ValueError("Executed original native physical inputs changed")
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=job.get("history_sha256"):raise ValueError("Native history artifact identity changed")
    rows=[json.loads(line) for line in raw.decode().splitlines()]
    if len(rows)!=801 or any(set(r.get("original_histories",{}))!=set(names) for r in rows):
        raise ValueError("Every original physical channel and output sample required")
    times=[r["time"] for r in rows]
    summary=job.get("summary",{})
    if times[0]!=0. or not 8.<=times[-1]<=8.01 or summary.get("samples")!=801 \
            or summary.get("physical_histories")!=37 or not math.isfinite(summary.get("time",math.nan)) \
            or summary["time"]<8.01-1e-9:
        raise ValueError("Incomplete original-duration native trajectory")
    result={name:(times,[r["original_histories"][name] for r in rows]) for name in names}
    for values in result.values():series(*values)
    return result


def audit(path,job):
    original=baseline();observed=native(path,job,original)
    latest=json.loads((GOLD/"source_convergence_0p0000234375_0p00001171875.json").read_text())
    source=refined_source(GOLD/"scale_0p00001171875_reference.json.gz",latest["source_jobs"][1])
    comparisons={}
    for name,reference in [("matching_original_AMS",original),("refined_original_AMS",source)]:
        values={k:budget(observed[k],reference[k],.01) for k in sorted(original)}
        comparisons[name]=dict(passed_histories=sum(v<=1. for v in values.values()),physical_histories=37,budgets=values)
    return dict(case="AMS/boxbeam",verified=False,full_case_qualified=False,physical_work_certified=False,
        comparisons=comparisons,native_job=job,native_artifact_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        scope="All37 physical histories,exact union-knot piecewise-linear RMS,unchanged1% relative and1e-8 absolute. Matching-original and refined-source comparisons retained separately. Native temporal convergence,complete source convergence and independent work gates remain required even if these comparisons pass.")


def temporal(paths,jobs):
    """Compare completed native levels with the same AMS operator controls."""
    if len(paths)!=2 or len(jobs)!=2:
        raise ValueError("Two complete native temporal levels required")
    a,b=jobs
    if [j.get("level") for j in jobs]!=["coarse","fine"] \
            or a.get("target")!=b.get("target") or a.get("factor")!=b.get("factor") \
            or a.get("native_tolerance")!=b.get("native_tolerance") \
            or a.get("maximum_dt",0.)!=2.*b.get("maximum_dt",0.):
        raise ValueError("Halve native maximum timestep with fixed AMS target/factor and solve tolerance")
    names=baseline();coarse,fine=[native(p,j,names) for p,j in zip(paths,jobs,strict=True)]
    values={n:budget(coarse[n],fine[n],.001) for n in sorted(names)}
    return dict(case="AMS/boxbeam",verified=False,full_case_qualified=False,physical_work_certified=False,
        passed_histories=sum(v<=1. for v in values.values()),physical_histories=37,budgets=values,native_jobs=jobs,
        scope="All37 physical histories,exact union-knot piecewise-linear RMS,unchanged0.1% relative and1e-8 absolute. Same AMS target and factor;maximum timestep alone halved. Source convergence,cross comparisons and independent work remain required.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ["native","job","output"]:p.add_argument(name,type=Path)
    a=p.parse_args();result=audit(a.native,json.loads(a.job.read_text()));a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print({k:v["passed_histories"] for k,v in result["comparisons"].items()},"of37;no full-case qualification")
