#!/usr/bin/env python3
"""Compare complete original onefile runs; physical-work certification remains separate."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from diagnose_onefile_history import channels
from diagnose_python_tube import history_budget, read


def native_history(path, dt):
    raw = path.read_bytes()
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
    if meta.get("membrane_transverse_motion_correction") != "CDEFO3 IHBE<=1":
        raise ValueError("native membrane transverse-motion correction missing")
    if meta.get("shell_frame") != "CNVEC3 ISHFRAM=2 /SHFRA/V4":
        raise ValueError("native original V4 shell frame missing")
    if not rows or rows[0]["step"] != 0 or rows[-1]["step"] != meta["steps"]:
        raise ValueError("native run has not completed")
    if abs(rows[-1]["time"] - 20.) > 1e-8:
        raise ValueError("native final time mismatch")
    return [r["time"] for r in rows], [channels(r) for r in rows], hashlib.sha256(raw).hexdigest()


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
    references = [read(p) for p in reference_paths]
    names = set(native[0][1][0])
    if len(names) != 111 or any(set(row) != names for _, rows, _ in native for row in rows):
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
