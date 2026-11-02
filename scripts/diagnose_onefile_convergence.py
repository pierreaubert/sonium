#!/usr/bin/env python3
"""Compare complete original onefile runs; physical-work certification remains separate."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from diagnose_onefile_history import channels
from diagnose_python_tube import history_budget, read

SOURCE_NPT3_RULE = json.loads((Path(__file__).resolve().parents[1] /
    "crates/sonium-qa/goldens/miniqa-refined/onefile_rad/shell_quadrature_source_reference.json").read_text())["scaled_rule"]


def kinematics_metadata(meta):
    epoch = meta.get("material_strain_epoch", "source endpoint correction")
    contact_epoch = meta.get("contact_velocity_epoch", "stored previous halfstep")
    hourglass_epoch = meta.get("hourglass_velocity_epoch", "stored previous halfstep")
    history_epoch = meta.get("hourglass_elastic_history_epoch", "source endpoint")
    if history_epoch not in ("source endpoint", "completed drift midpoint"):
        raise ValueError("unknown native elastic hourglass history epoch")
    if hourglass_epoch not in ("stored previous halfstep", "predicted current time"):
        raise ValueError("unknown native hourglass velocity epoch")
    if hourglass_epoch == "predicted current time":
        if meta.get("hourglass_velocity_constraints") != "original fixed supports":
            raise ValueError("predicted hourglass velocity must preserve original fixed supports")
        if meta.get("hourglass_physical_work_rule") != "elastic drift mean + trapezoidal current-time quadratic power":
            raise ValueError("predicted hourglass velocity requires consistent work quadrature")
    if history_epoch == "completed drift midpoint":
        expected_work = ("elastic drift mean + trapezoidal current-time quadratic power"
                         if hourglass_epoch == "predicted current time" else
                         "elastic drift mean + drift quadratic power")
        if meta.get("hourglass_physical_work_rule") != expected_work:
            raise ValueError("midpoint elastic hourglass history requires consistent work quadrature")
    if contact_epoch not in ("stored previous halfstep", "predicted current time"):
        raise ValueError("unknown native contact velocity epoch")
    if contact_epoch == "predicted current time" and meta.get("contact_velocity_constraints") != "original fixed supports":
        raise ValueError("predicted contact velocity must preserve original fixed supports")
    correction = meta.get("membrane_transverse_motion_correction")
    expected = {"source endpoint correction": "CDEFO3 IHBE<=1",
                "completed drift midpoint": "none; strain evaluated at drift midpoint"}
    if epoch not in expected:
        raise ValueError("unknown native material strain epoch")
    legacy = epoch == "completed drift midpoint" and correction == "CDEFO3 IHBE<=1"
    if correction != expected[epoch] and not legacy:
        raise ValueError("native strain epoch/correction metadata mismatch")
    ratio = meta.get("type7_quadratic_damping_ratio")
    if ratio is not None and ratio != .4:
        raise ValueError("native TYPE7 quadratic damping differs from source ZEP4=0.4")
    rule = meta.get("shell_npt3_rule")
    if rule is not None and rule != SOURCE_NPT3_RULE:
        raise ValueError("native shell thickness quadrature differs from source COQINI")
    warnings = []
    if legacy:
        warnings.append("Legacy midpoint run contains a stale endpoint-correction label; inspect pinned solver provenance before using it for release evidence.")
    if ratio is None:
        warnings.append("Legacy native run does not declare its TYPE7 quadratic damping ratio; pre-correction onefile callers used1e-4 instead of source0.4. Historical diagnostic only; not force-faithful qualification evidence.")
    if rule is None:
        warnings.append("Legacy native run does not declare source-rounded shell moment weights. Historical diagnostic only; shell force fidelity is not established.")
    return {"material_strain_epoch": epoch,
            "contact_velocity_epoch": contact_epoch,
            "hourglass_velocity_epoch": hourglass_epoch,
            "hourglass_elastic_history_epoch": history_epoch,
            "reported_membrane_correction": correction,
            "type7_quadratic_damping_ratio": ratio,
            "shell_npt3_rule": rule,
            "metadata_consistent": not legacy and ratio == .4 and rule == SOURCE_NPT3_RULE,
            "warning": " ".join(warnings) if warnings else None}


def require_same_variant(kinematics):
    for field in ("material_strain_epoch", "contact_velocity_epoch", "hourglass_velocity_epoch", "hourglass_elastic_history_epoch"):
        if len({k.get(field) for k in kinematics}) != 1:
            raise ValueError(f"native refinement pair changes {field}")


def native_history(path, dt):
    encoded = path.read_bytes()
    raw = gzip.decompress(encoded) if encoded[:2] == b"\x1f\x8b" else encoded
    if not raw.endswith(b"\n"):
        raise ValueError("incomplete native record")
    records = [json.loads(line) for line in raw.splitlines()]
    meta, rows = records[0], records[1:]
    if (meta.get("nodes"), meta.get("shells"), meta.get("end"), meta.get("dt")) != (851, 768, 20., dt):
        raise ValueError("native spatial/time scope or timestep changed")
    if meta.get("observation_phase") != "after constrained acceleration, before motion":
        raise ValueError("native output phase mismatch")
    if meta.get("part_observation_phase") != "after constitutive update, before wall projection":
        raise ValueError("native part-history phase mismatch")
    kinematics = kinematics_metadata(meta)
    if meta.get("shell_frame") != "CNVEC3 ISHFRAM=2 /SHFRA/V4":
        raise ValueError("native original V4 shell frame missing")
    if not rows or rows[0]["step"] != 0 or rows[-1]["step"] != meta["steps"]:
        raise ValueError("native run has not completed")
    if abs(rows[-1]["time"] - 20.) > 1e-8:
        raise ValueError("native final time mismatch")
    return [r["time"] for r in rows], [channels(r) for r in rows], hashlib.sha256(raw).hexdigest(), kinematics


def refinement_pair(timesteps, label):
    if (len(timesteps) != 2
            or any(not math.isfinite(dt) or dt <= 0. for dt in timesteps)
            or timesteps[0] != 2. * timesteps[1]):
        raise ValueError(f"{label}: expected a positive factor-two timestep refinement")
    return list(timesteps)


def diagnose(native_paths, reference_paths, jobs_path, native_timesteps=None):
    if len(native_paths) != 2 or len(reference_paths) != 2:
        raise ValueError("two native and two external histories are required")
    jobs = read(jobs_path)
    if [j["level"] for j in jobs] != ["coarse", "fine"]:
        raise ValueError("reference provenance order mismatch")
    timesteps = refinement_pair([j["dt"] for j in jobs], "external")
    native_timesteps = refinement_pair(
        timesteps if native_timesteps is None else native_timesteps, "native")
    if any(j["original_sha256"] != "e06a0b1fbd3e0ed26b62ece4c08e142a3c30f7fda0612d30ce696bcd36c62e22" for j in jobs):
        raise ValueError("original onefile deck provenance changed")
    native = [native_history(p, dt) for p, dt in zip(native_paths, native_timesteps)]
    require_same_variant([n[3] for n in native])
    references = [read(p) for p in reference_paths]
    names = set(native[0][1][0])
    if len(names) != 111 or any(set(row) != names for n in native for row in n[1]):
        raise ValueError("missing native physical channels")
    for ref, job, dt in zip(references, jobs, timesteps):
        if job["dt"] != dt or job["end"] != 20:
            raise ValueError("reference job scope mismatch")
        hashes = ref["meta"]["deck_sha256"]
        if hashes["starter"] != job["modified_sha256"] or hashes["engine"] != job["modified_sha256"]:
            raise ValueError("reference combined-deck hash mismatch")
        if not ref["meta"]["normal_termination"] or ref["time"][-1] < 19.999:
            raise ValueError("external run lacks complete original duration")
        if set(ref["channels"]) - {"TIME STEP"} != names:
            raise ValueError("reference channel set mismatch")
    result = {}
    for name in sorted(names):
        nt = [n[0] for n in native]
        nv = [[r[name] for r in n[1]] for n in native]
        rt = [r["time"] for r in references]
        rv = [r["channels"][name]["values"] for r in references]
        row = {
            "native_temporal_budget": history_budget(nt[0], nv[0], nt[1], nv[1], .001),
            "external_temporal_budget": history_budget(rt[0], rv[0], rt[1], rv[1], .01),
            "parity_budgets": [[history_budget(nt[i], nv[i], rt[j], rv[j], .01)
                                for j in range(2)] for i in range(2)],
        }
        row["passes"] = max(row["native_temporal_budget"], row["external_temporal_budget"],
                            *(v for pair in row["parity_budgets"] for v in pair)) <= 1.
        result[name] = row
    return {
        "verified": False, "stage": "full-history diagnostic; independent physical-work gate remains required",
        "mapped_channels": 111, "passing": sum(r["passes"] for r in result.values()),
        "timesteps": timesteps,
        "native_timesteps": native_timesteps,
        "native_sha256": [n[2] for n in native],
        "native_artifact_sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in native_paths],
        "native_kinematics": [n[3] for n in native],
        "native_metadata_consistent": all(n[3]["metadata_consistent"] for n in native),
        "reference_sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in reference_paths],
        "channels": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", nargs=2, type=Path, required=True)
    parser.add_argument("--reference", nargs=2, type=Path, required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--native-dt", nargs=2, type=float,
                        help="Independent coarse/fine native timesteps; defaults to external timesteps.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = diagnose(args.native, args.reference, args.jobs, args.native_dt)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{report['passing']}/111 channels pass history checks; physical-work gate remains pending.")
