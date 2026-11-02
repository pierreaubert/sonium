"""Audit full-duration HA8 diagnostic histories; full-case qualification remains separate.

The diagnostic exports three physical nodes, four physical bricks and global
internal/kinetic energy. These 56 channels do not replace interface, rigid-body
or independent physical work qualification. Limits match the miniqa workflow.
"""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from diagnose_qbat_transient import budget, series

END = 5.
CASE = "INTERF/INT_25/hexa8"
STARTER = "6acdc0be3b1c0f033952b6d29b47102ad43a617bf86b6f420b2387ca3a158335"
ENGINE = "9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df"
NODES = {"13", "14", "170"}
BRICKS = {"81", "79", "41", "277"}
NODE_FIELDS = {"DX", "DY", "DZ", "VX", "VY", "VZ"}
BRICK_FIELDS = {"SX", "SY", "SZ", "SXY", "SYZ", "SXZ", "DENS", "BULK", "VOL"}


def encoded(path):
    raw = path.read_bytes()
    return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw


def histories(rows, dt, source, full_histories=False):
    if not math.isfinite(dt) or dt <= 0.:
        raise ValueError("Invalid diagnostic interval")
    time = [r["time"] for r in rows]
    expected = round(END / dt)
    tolerance = max(1e-12, 8 * expected * math.ulp(END))
    if abs(expected * dt - END) > tolerance or len(rows) != expected + 1:
        raise ValueError("Incomplete original END5 grid")
    if any(abs(t-i*dt) > tolerance for i,t in enumerate(time)):
        raise ValueError("Changed original observation grid")
    channels = {"internal_energy": [], "kinetic": []}
    for r in rows:
        if set(r["nodes"]) != NODES or set(r["elements"]) != BRICKS:
            raise ValueError("Diagnostic node/brick coverage changed")
        channels["internal_energy"].append(r["global_values"][0] if source else r["internal_energy"])
        channels["kinetic"].append(r["global_values"][1] if source else r["kinetic"])
        for group, fields in [("nodes", NODE_FIELDS), ("elements", BRICK_FIELDS)]:
            for obj, values in r[group].items():
                if set(values) != fields:
                    raise ValueError("Diagnostic field coverage changed")
                for key, value in values.items():
                    channels.setdefault(f"{group}/{obj}/{key}", []).append(value)
        if full_histories:
            if len(r.get("interface_history", [])) != 6 or len(r.get("rigid_history", [])) != 9:
                raise ValueError("Missing original default interface/rigid histories")
            for group in ["interface_history", "rigid_history"]:
                for i, value in enumerate(r[group]):
                    channels.setdefault(f"{group}/{i+1}", []).append(value)
            channels.setdefault("external_work", []).append(r["global_values"][8] if source else r["external_work"])
    if len(channels) != (72 if full_histories else 56):
        raise ValueError("Diagnostic channel count changed")
    return {key: series(time, values) for key, values in channels.items()}


def source(path, full_histories=False):
    data = json.loads(encoded(path))
    meta = data["meta"]
    if meta.get("normal_termination") is not True or meta.get("original_sha256") != STARTER \
            or meta.get("executables", {}).get("engine") != ENGINE or meta.get("end_time") != END:
        raise ValueError("Unproven termination or changed original source identity")
    if full_histories and meta.get("default_history_variables") != {"interface_1": list(range(1,7)), "rigid_body_2": list(range(1,10))}:
        raise ValueError("Original interface/rigid variable identities missing")
    return histories(data["samples"], meta["dt"], True, full_histories)


def native(path, full_histories=False):
    raw = encoded(path)
    if not raw.endswith(b"\n"):
        raise ValueError("Incomplete native record")
    rows = [json.loads(line) for line in raw.splitlines()]
    if not rows or any(r.get("case") != CASE or r.get("end") != END for r in rows):
        raise ValueError("Changed native case or duration")
    dt = rows[0]["dt"]
    if any(r.get("dt") != dt or r.get("cycle") != i for i, r in enumerate(rows)):
        raise ValueError("Changed native interval/cycle sequence")
    return histories(rows, dt, False, full_histories)


def compare(a, b, tolerance):
    if set(a) != set(b):
        raise ValueError("Mismatched diagnostic histories")
    budgets = {key: budget(a[key], b[key], tolerance) for key in sorted(a)}
    return dict(passed_histories=sum(v <= 1. for v in budgets.values()), physical_histories=len(budgets),
                relative_tolerance=tolerance, absolute_rms_tolerance=1e-8, budgets=budgets)


def audit(native_paths, source_paths, full_histories=False):
    source_levels = [source(p, full_histories) for p in source_paths]
    comparisons = {"source_convergence": compare(*source_levels, .01)}
    if native_paths:
        levels = [native(p, full_histories) for p in native_paths]
        comparisons["native_convergence"] = compare(*levels, .001)
        for i in range(2):
            for j in range(2):
                comparisons[f"native_{i}_source_{j}"] = compare(levels[i], source_levels[j], .01)
    return dict(case=CASE, verified=False, full_case_qualified=False, physical_work_certified=False,
                scope=("Full END5 72-channel node/brick/global/default interface/rigid diagnostic; independent physical work qualification separate" if full_histories else "Full END5 56-channel nodal/brick/global diagnostic; interface/rigid-body/work qualification separate"),
                comparisons=comparisons,
                artifact_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in list(native_paths)+list(source_paths)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source_coarse", type=Path)
    p.add_argument("source_fine", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--native", nargs=2, type=Path, metavar=("COARSE", "FINE"))
    p.add_argument("--full-histories", action="store_true", help="Require all original default interface/rigid variables and source external work in addition to the56 diagnostic channels")
    a = p.parse_args()
    result = audit(a.native or [], [a.source_coarse, a.source_fine], a.full_histories)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({key: value["passed_histories"] for key, value in result["comparisons"].items()}))
