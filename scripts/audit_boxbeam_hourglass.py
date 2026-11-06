"""Audit complete original BOXBEAM CHVIS3 runtime controls without changing references."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from audit_ams_runtime import PIN, read_source

FIELDS = ["density", "thickness", "young", "poisson", "area", "px1", "px2", "py1", "py2",
          "vhx", "vhy", "dt", "hm", "hf", "hr", "sound", "a11", "alpe", "viscosity",
          "off", "helas", "hvisc", "hvlin", "stiffness", "shf"]


def controls(runtime, rows):
    if runtime.get("source_history_values_unchanged") != 30438 or len(runtime.get("epochs", [])) != 3:
        raise ValueError("Complete original full-duration source proof required")
    if len(rows) != 2*3*897:
        raise ValueError("Incomplete BOXBEAM CHVIS3 epochs")
    paired = {}
    for row in rows:
        if len(row) < 3 or any(not math.isfinite(v) for v in row):
            raise ValueError("Invalid BOXBEAM CHVIS3 row")
        tag, cycle, element = row[:3]
        if tag not in [0., 1.] or int(cycle) != cycle or int(element) != element \
                or int(cycle) not in [0, 1, 2] or not 1 <= element <= 897:
            raise ValueError("Invalid BOXBEAM CHVIS3 record identity")
        key = (int(cycle), int(element), int(tag))
        if key in paired or len(row) != (63 if tag == 0. else 28):
            raise ValueError("Duplicate or truncated BOXBEAM CHVIS3 record")
        paired[key] = row
    result = []
    for cycle in range(3):
        for element in range(1, 898):
            a, b = [paired[cycle, element, tag] for tag in [0, 1]]
            if a[3:9] != [1., 2., 1., 0., 0., 2.]:
                raise ValueError("Original IHBE1/ISMSTR2/IGTYP1 AMS branch changed")
            p = dict(zip(FIELDS, a[9:34]))
            if [p[k] for k in ["hm", "hf", "hr", "helas", "hvisc", "hvlin"]] != [.01, .01, .01, .5, .5, 0.]:
                raise ValueError("Original BOXBEAM processed hourglass defaults changed")
            if any(abs(a[34+i] - math.sqrt(p[k])) > 2e-16 for i, k in enumerate(["hm", "hf", "hr"])):
                raise ValueError("Original BOXBEAM square-root coefficients changed")
            velocity = [[a[37+4*d+n] if d < 5 else 0. for d in range(6)] for n in range(4)]
            force = [b[3+3*d:6+3*d] for d in range(3)]
            for row in force:
                row.append(-row[0]-row[1]-row[2])
            force += [b[12:16], b[16:20]]
            result.append(dict(cycle=cycle, element=element, parameters=p, mode=int(a[4]), velocity=velocity,
                               old=a[57:62], history=b[20:25], forces=force, stiffness=b[25:27], work=b[27]-a[62]))
    return result


def audit(root, output):
    runtime, run = read_source(root)
    path = run / "miniqa_boxbeam_chvis.txt"
    rows = [list(map(float, line.split())) for line in path.read_text().splitlines()]
    result = controls(runtime, rows)
    doc = dict(commit=PIN, full_case_qualified=False, physical_work_certified=False,
               source_history_values_unchanged=30438, controls=result,
               source_trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               source_engine_sha256=json.loads((root / "executables.json").read_text())["engine_linux64_gf"],
               source_prepare=json.loads((root / "prepare.json").read_text()),
               scope="All897 original BOXBEAM shells at source cycles0-2;original fullEND8.01 histories unchanged. Captured inputs validate the native kernel only;no production replay or native full-case qualification.")
    with output.open("xb") as f:
        f.write(gzip.compress(json.dumps(doc, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
    print(f"{len(result)} actual CHVIS3 controls;all30438 source history values unchanged;no full-case qualification")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path);p.add_argument("output", type=Path)
    a = p.parse_args();audit(a.root, a.output)
