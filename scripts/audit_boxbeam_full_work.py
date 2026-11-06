"""Audit complete BOXBEAM accounted work while retaining raw physical balances."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from diagnose_boxbeam_histories import baseline, native

# Same accounted-work limit as the existing original full-model ball gates.
WORK_LIMIT = 1e-6
ABSOLUTE = 1e-8
EPSILON = 2.220446049250313e-16
SHELL_DEFECTS = ["material_frame", "material_finite", "material_drift", "hourglass_frame", "hourglass_time", "hourglass_drift"]
CONTACT_DEFECTS = ["potential_quadrature", "force_time", "geometric", "interpolation", "arithmetic"]


def finite_tree(value):
    if isinstance(value, dict):
        for item in value.values(): finite_tree(item)
    elif isinstance(value, list):
        for item in value: finite_tree(item)
    elif type(value) not in [int, float] or not math.isfinite(value):
        raise ValueError("Every work observation must be numeric and finite")


def close(observed, expected, scale, name):
    if abs(observed-expected) > ABSOLUTE+128.*EPSILON*max(1., scale):
        raise ValueError(f"Inconsistent independent work identity:{name}")


def sample(value, origin):
    finite_tree(value)
    try:
        s=value;w=s["work"];h=s["shell_work"];c=s["contact_work"]
        if type(s["cycle"]) is not int or s["cycle"] < 0 or s["time"] < 0. or s["staggering_energy"] < 0.:
            raise ValueError("Invalid work epoch or kinetic staggering energy")
        raw=s["internal_energy"]-origin["internal_energy"]+h["physical_hourglass"] \
            +s["contact_potential"]-origin["contact_potential"]+c["damping"] \
            +s["cross_kinetic"]-origin["cross_kinetic"]-w["constraint"]
        defects=sum(h[n] for n in SHELL_DEFECTS)+sum(c[n] for n in CONTACT_DEFECTS)
        accounted=raw+w["added_inertia"]-w["free_residual"]-w["timestep"]-defects
        physical_scale=sum(abs(v) for v in [s["internal_energy"],h["physical_hourglass"],s["contact_potential"],c["damping"],
            s["cross_kinetic"],w["constraint"],w["added_inertia"],w["timestep"]])
        identity_scale=physical_scale+sum(abs(h[n]) for n in SHELL_DEFECTS)+sum(abs(c[n]) for n in CONTACT_DEFECTS)
        close(s["raw_total_balance"],raw,identity_scale,"raw cross balance")
        close(s["accounted_total_balance"],accounted,identity_scale,"accounted total balance")
        close(s["centered_total_balance"],raw+s["staggering_energy"]-origin["staggering_energy"],identity_scale,"raw centered balance")
        close(s["centered_kinetic"]-s["cross_kinetic"],s["staggering_energy"],identity_scale,"kinetic staggering")
        hg=s["reported_hourglass"]-h["physical_hourglass"]-h["hourglass_endpoint"]
        close(s["reported_hourglass_identity_error"],hg,identity_scale,"source hourglass endpoint")
        if abs(hg)>ABSOLUTE+WORK_LIMIT*max(1.,abs(s["reported_hourglass"])+abs(h["physical_hourglass"])+abs(h["hourglass_endpoint"])):
            raise ValueError("Source-reported hourglass work identity failed")
        if abs(accounted)>ABSOLUTE+WORK_LIMIT*max(1.,physical_scale):
            raise ValueError("Complete independent accounted-work balance failed")
        return abs(accounted)/max(1.,physical_scale)
    except (KeyError, TypeError) as error:
        raise ValueError("Missing original physical-work component") from error


def audit(path,job):
    native(path,job,baseline())
    if job.get("work_observation") is not True or type(job.get("normal_exit")) is not int:
        raise ValueError("Complete native run with independent work enabled required")
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    try:
        report=job["summary"]["work_audit"];endpoint=report["last"];origin=rows[0]["work"]
        recorded=report["worst_relative_accounted_total_balance"]
        if type(recorded) not in [float,int] or not math.isfinite(recorded) or not 0.<=recorded<=WORK_LIMIT:
            raise ValueError("Every-force-epoch accounted-work maximum failed")
        if report.get("physical_work_certified") is not False or report.get("full_case_qualified") is not False:
            raise ValueError("Accounted work must retain separate physical/case qualification")
        if origin["time"]!=0. or origin["cycle"]!=0:
            raise ValueError("Work ledger must begin at original force epoch zero")
        for group in ["work","shell_work","contact_work"]:
            if any(value!=0. for value in origin[group].values()):
                raise ValueError("Original cumulative work must start at zero")
        if abs(endpoint["time"]-8.01)>1e-9 or endpoint["time"]!=job["summary"]["time"] \
                or endpoint["cycle"]!=job["summary"]["steps"]:
            raise ValueError("Independent work must include the completed final physical drift")
        samples=[];previous=-1;contact_difference=0.
        for row in rows:
            s=row["work"]
            if s["time"]!=row["time"] or s["cycle"]<=previous:
                raise ValueError("Work and original physical history epochs differ")
            previous=s["cycle"];samples.append(s)
            scale=abs(s["internal_energy"])+abs(s["reported_hourglass"])
            close(s["internal_energy"],row["original_histories"]["INTERNAL ENERGY"],scale,"material/history observation")
            close(s["reported_hourglass"],row["original_histories"]["HOURGLASS ENERGY"],scale,"hourglass/history observation")
            contact_difference=max(contact_difference,abs(s["contact_potential"]-row["original_histories"]["ELASTIC CONTACT ENERGY"]))
        if endpoint["cycle"]<=previous or endpoint["time"]<=samples[-1]["time"]:
            raise ValueError("Final drift must have an independent endpoint work observation")
        samples.append(endpoint)
        worst=max(sample(s,origin) for s in samples)
        if worst>recorded+1e-12:
            raise ValueError("Recorded every-step maximum omits a work observation")
        return dict(case="AMS/boxbeam",accounted_work_verified=True,full_case_qualified=False,physical_conservation_certified=False,
            physical_histories=37,history_samples=801,work_samples=len(samples),completed_drifts=endpoint["cycle"],end=endpoint["time"],
            work_relative_limit=WORK_LIMIT,absolute_limit=ABSOLUTE,recorded_every_step_worst=recorded,sampled_worst=worst,
            raw_cross_balance_peak=max(abs(s["raw_total_balance"]) for s in samples),
            raw_centered_balance_peak=max(abs(s["centered_total_balance"]) for s in samples),
            maximum_source_potential_difference=contact_difference,native_job=job,history_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            scope="All37 original physical histories and complete original END8.01 accounted work. Raw cross/centered balances and every signed material/frame/hourglass/contact/inertia/time/arithmetic term retained. Every recorded work identity recomputed independently;compiled observer reports every-force-epoch maximum. Accounted closure does not establish physical conservation. Strict native/source convergence and cross comparisons remain required for case qualification.")
    except (KeyError,TypeError) as error:
        raise ValueError("Complete original-duration work observations required") from error


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ["history","job","output"]:parser.add_argument(name,type=Path)
    args=parser.parse_args();result=audit(args.history,json.loads(args.job.read_text()))
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(f"{result['work_samples']} full-duration work observations verified;no case/physical-conservation qualification")
