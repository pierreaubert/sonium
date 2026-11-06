"""Audit all original BOXBEAM five-point material/resultant observations."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from audit_ams_runtime import PIN, read_source

CYCLES = [0, 1, 2, 100, 1000, 4000]
FLAGS = [0., 0., 1., 2., 5., 1., 0., 0., 0., 0.]
MATERIAL = [0., 1., 2., 0., 206., 450., .5, 1e20, 1e20, 0., 1., 0., 1e20, 1.]


def controls(runtime, rows):
    if runtime.get("source_history_values_unchanged") != 30438:
        raise ValueError("Full original END8.01 unchanged-source proof required")
    records = {}; parameters = 0
    for r in rows:
        if len(r) < 4 or any(not math.isfinite(v) for v in r):
            raise ValueError("Nonfinite or incomplete material record")
        tag, cycle, offset, element = r[:4]
        if any(int(v) != v for v in r[:4]) or cycle not in CYCLES or not 1 <= offset <= 897 or not 1 <= element <= 897:
            raise ValueError("Invalid original material record identity")
        if tag == 4:
            if cycle != 0 or r[4:] != MATERIAL:
                raise ValueError("Original processed LAW2 parameters changed")
            parameters += 1; continue
        if tag not in [0, 1, 2, 3] or len(r) != {0: 46, 1: 23, 2: 11, 3: 11}[tag]:
            raise ValueError("Unsupported or truncated material record")
        point = int(r[4]) if tag in [2, 3] else 0
        if tag in [2, 3] and (r[4] != point or not 1 <= point <= 5):
            raise ValueError("Invalid material point")
        key = int(cycle), int(element), int(tag), point
        if key in records: raise ValueError("Duplicate original material state")
        records[key] = r
    if parameters == 0 or len(records) != len(CYCLES)*897*12:
        raise ValueError("Incomplete original material epochs")
    result = []
    for cycle in CYCLES:
        for element in range(1, 898):
            a, b = [records[cycle, element, tag, 0] for tag in [0, 1]]
            if a[4:14] != FLAGS or a[26] != 1. or b[11] != 1.:
                raise ValueError("Original shell/plasticity/thickness/viscosity controls changed")
            old = [records[cycle, element, 2, i] for i in range(1, 6)]
            new = [records[cycle, element, 3, i] for i in range(1, 6)]
            if any(r[2] != a[2] for r in [b, *old, *new]):
                raise ValueError("Material shell offsets disagree")
            if any(r[10] < 0. for r in [*old, *new]) or any(v <= 0. for v in [a[15], a[16], a[17], b[4]]):
                raise ValueError("Invalid original material history or geometry")
            points = lambda rows: [dict(stress=r[5:10], plastic=r[10]) for r in rows]
            state = lambda points, thickness, force, moment, energy: dict(points=points, thickness=thickness, force=force, moment=moment, energy=energy)
            result.append(dict(cycle=cycle, element=element, area=a[15], thickness=a[16],
                membrane=a[18:21], shear=[a[22], a[21]], curvature=a[23:26],
                old=state(points(old), a[17], a[38:43], a[43:46], a[36:38]),
                new=state(points(new), b[4], b[13:18], b[18:21], b[21:23])))
    return result


def audit(root, output):
    runtime, run = read_source(root); path = run / "miniqa_boxbeam_material.txt"
    rows = [list(map(float, line.split())) for line in path.read_text().splitlines()]
    doc = dict(commit=PIN, full_case_qualified=False, physical_work_certified=False,
        source_history_values_unchanged=30438, controls=controls(runtime, rows),
        source_trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_engine_sha256=json.loads((root / "executables.json").read_text())["engine_linux64_gf"],
        source_prepare=json.loads((root / "prepare.json").read_text()),
        scope="All897 original shells and five points at cycles0,1,2,100,1000,4000;original fullEND8.01 decoded histories unchanged. Observed strains and prior states validate the material kernel only;no production trajectory replay or full-case qualification.")
    with output.open("xb") as f:
        f.write(gzip.compress(json.dumps(doc, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
    print(f"{len(doc['controls'])} original five-point shell material controls;no full-case qualification")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__);p.add_argument("root", type=Path);p.add_argument("output", type=Path)
    a = p.parse_args();audit(a.root, a.output)
