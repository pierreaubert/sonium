#!/usr/bin/env python3
"""Compare available onefile observations; never certify a parity gate."""

import argparse
import bisect
import gzip
import hashlib
import json
import math
from pathlib import Path
from diagnose_python_tube import history_budget


def channels(row):
    """Map implemented physical observations, without filling unknown fields."""
    o = row["observation"]
    out = {
        "MASS": o["mass"],
        "KINETIC ENERGY": o["translational_kinetic"],
        "INTERNAL ENERGY": row["internal_energy"],
        "HOURGLASS ENERGY": row["hourglass_work"],
        "PLASTIC WORK": row["plastic_work"],
    }
    # Older retained runs predate this observation; do not synthesize it.
    if "rotational_kinetic" in o:
        out["ROTATION ENERGY"] = o["rotational_kinetic"]
    # Original hash-pinned deck: no mass scaling, springs, flow, thermal loads,
    # erosion, or TYPE7 friction. I7FOR3's IVIS2=0 branch does not accumulate
    # ECONTDT, even though its damping force and physical dissipation are nonzero.
    for name in (
        "ADDED MASS", "PERCENTAGE ADDED MASS", "SPRING ENERGY",
        "INLET ENERGY", "INLET MASS", "OUTLET ENERGY", "OUTLET MASS",
        "DAMPING CONTACT ENERGY", "FRICTIONAL CONTACT ENERGY",
    ):
        out[name] = 0.
    # I7FOR3 ECONTT is the current logarithmic gap-penalty potential. No tied
    # contact contributes ECONT_CUMU in this original model.
    out["CONTACT ENERGY"] = row["contact_energy"]
    out["ELASTIC CONTACT ENERGY"] = row["contact_energy"]
    if "rigid_wall_reported_work" in row:
        out["EXTERNAL WORK"] = row["rigid_wall_reported_work"]
        if "ROTATION ENERGY" in out:
            # HIST2 slot 23 includes all reported energies, less external work.
            out["NO NAME"] = sum(out[k] for k in (
                "KINETIC ENERGY", "ROTATION ENERGY", "INTERNAL ENERGY",
                "CONTACT ENERGY", "HOURGLASS ENERGY",
            )) - out["EXTERNAL WORK"]
    for d, axis in enumerate("XYZ"):
        out[f"{axis}-MOMENTUM"] = o["momentum"][d]
    for part_id, part in enumerate(o["parts"], 1):
        out[f"PID {part_id} HEAT"] = 0.
        out[f"PID {part_id} ERODED"] = 0.
        for name, field in {
            "MASS": "mass", "KE": "translational_kinetic",
            "IE": "internal", "HE": "hourglass",
        }.items():
            out[f"PID {part_id} {name}"] = part[field]
        for d, axis in enumerate("XYZ"):
            out[f"PID {part_id} {axis}MOM"] = part["momentum"][d]
    for node in (1, 17, 33):
        values = o["node_displacement"][str(node)] + o["node_velocity"][str(node)]
        for i, value in enumerate(values, 1):
            out[f"CRA2AV3D00_th_nodes {node} ~{i}"] = value
    for i, value in enumerate(o["shell_544"], 1):
        out[f"CRA2AV3D00_th_Shell 544 CRA2AV3D00_th_Shell ~{i}"] = value
    for i, value in enumerate(o["section_1"], 1):
        out[f"Sections 1 CRA2AD00_section_1 ~{i}"] = value
    for wall, name, values in zip((850, 851, 852, 853), (2, 1, 3, 4), o["wall_impulses"]):
        for i, value in enumerate(values, 1):
            out[f"Rigid walls {wall} CRA2AD00_rigid_wall_{name} ~{i}"] = value
    if not all(math.isfinite(v) for v in out.values()):
        raise ValueError("nonfinite native observation")
    return out


def interpolate(times, values, time):
    """Interpolate only inside a strictly increasing history's domain."""
    if not times[0] <= time <= times[-1]:
        raise ValueError("history extrapolation is forbidden")
    i = bisect.bisect_left(times, time)
    if times[i] == time:
        return values[i]
    w = (time - times[i - 1]) / (times[i] - times[i - 1])
    return values[i - 1] * (1 - w) + values[i] * w


def diagnose(native_path, reference_path):
    # A live writer may have a partial final line; snapshot complete records only.
    encoded = native_path.read_bytes()
    raw = gzip.decompress(encoded) if encoded[:2] == b"\x1f\x8b" else encoded
    complete = raw[:raw.rfind(b"\n") + 1]
    records = [json.loads(line) for line in complete.splitlines()]
    metadata, rows = records[0], records[1:]
    if (metadata.get("nodes"), metadata.get("shells"), metadata.get("end")) != (851, 768, 20.):
        raise ValueError("original onefile spatial/time scope changed")
    reference_bytes = reference_path.read_bytes()
    reference = json.loads(gzip.decompress(reference_bytes) if reference_bytes.startswith(b"\x1f\x8b") else reference_bytes)
    times = [row["time"] for row in rows]
    rt = reference["time"]
    for ts in (times, rt):
        if len(ts) < 2 or not all(math.isfinite(t) for t in ts):
            raise ValueError("at least two finite history times are required")
        if any(a >= b for a, b in zip(ts, ts[1:])):
            raise ValueError("history times must increase strictly")
    if times[0] != 0 or rows[0]["step"] != 0:
        raise ValueError("missing native initial state")
    native = [channels(row) for row in rows]
    names = set(native[0])
    if any(set(row) != names for row in native):
        raise ValueError("native channel set changed during run")
    if not names <= reference["channels"].keys():
        raise ValueError("native mapper contains unknown reference channels")
    end = min(times[-1], rt[-1])
    knots = sorted({t for t in times + rt if 0 <= t <= end})
    results = {}
    for name in sorted(names):
        nv = [row[name] for row in native]
        rv = reference["channels"][name]["values"]
        if len(rv) != len(rt) or not all(math.isfinite(v) for v in rv):
            raise ValueError(f"invalid reference history: {name}")
        pairs = [(interpolate(times, nv, t), interpolate(rt, rv, t)) for t in knots]
        errors = [abs(n - r) for n, r in pairs]
        worst = max(range(len(errors)), key=errors.__getitem__)
        # Retain raw errors and scale, not a new acceptance tolerance.
        scale = max(abs(r) for _, r in pairs)
        results[name] = {
            "parity_rms_budget": history_budget(times, nv, rt, rv, .01),
            "max_abs_error": errors[worst], "at_time": knots[worst],
            "native": pairs[worst][0], "reference": pairs[worst][1],
            "reference_peak": scale,
            "relative_to_reference_peak": errors[worst] / scale if scale else None,
        }
        # Distinguish agreement with recorded external samples from agreement
        # with its piecewise-linear interpolant between those samples.
        reference_indices = [i for i, t in enumerate(rt) if times[0] <= t <= end]
        recorded_errors = [
            abs(interpolate(times, nv, rt[i]) - rv[i]) for i in reference_indices
        ]
        recorded_worst = max(range(len(recorded_errors)), key=recorded_errors.__getitem__)
        j = reference_indices[recorded_worst]
        results[name]["at_recorded_reference_samples"] = {
            "samples": len(reference_indices),
            "max_abs_error": recorded_errors[recorded_worst],
            "at_time": rt[j], "native": interpolate(times, nv, rt[j]),
            "reference": rv[j],
            "relative_to_reference_peak": recorded_errors[recorded_worst] / scale if scale else None,
        }
    return {
        "verified": False,
        "stage": "diagnostic only; timing, convergence and physical-work gates pending",
        "native_snapshot_sha256": hashlib.sha256(complete).hexdigest(),
        "reference_sha256": hashlib.sha256(reference_bytes).hexdigest(),
        "native_end": times[-1], "required_end": metadata["end"],
        "native_material_strain_epoch": metadata.get("material_strain_epoch", "legacy unspecified"),
        "native_membrane_correction_tag": metadata.get("membrane_transverse_motion_correction"),
        "native_type7_quadratic_damping_ratio": metadata.get("type7_quadratic_damping_ratio"),
        "native_contact_velocity_epoch": metadata.get("contact_velocity_epoch", "stored previous halfstep"),
        "native_hourglass_velocity_epoch": metadata.get("hourglass_velocity_epoch", "stored previous halfstep"),
        "native_hourglass_elastic_history_epoch": metadata.get("hourglass_elastic_history_epoch", "source endpoint"),
        "native_contact_parameters_match_source": metadata.get("type7_quadratic_damping_ratio") == .4,
        "native_shell_npt3_rule": metadata.get("shell_npt3_rule"),
        "native_full_duration": rows[-1]["step"] == metadata["steps"],
        "comparison_end": end, "comparison_knots": len(knots),
        "mapped_channels": len(names),
        "within_parity_rms_budget": sum(row["parity_rms_budget"] <= 1. for row in results.values()),
        "unmapped_physical_channels": sorted(reference["channels"].keys() - names - {"TIME STEP"}),
        "unmapped_channels": sorted(reference["channels"].keys() - names),
        "channels": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = diagnose(args.native, args.reference)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Compared {result['mapped_channels']} channels through {result['comparison_end']}; unverified.")


if __name__ == "__main__":
    main()
