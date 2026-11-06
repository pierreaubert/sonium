"""Join full original BOXBEAM shell forces with unchanged material-state controls."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from audit_ams_runtime import PIN, read_source
from audit_boxbeam_material import CYCLES


def controls(runtime, material, rows):
    if runtime.get("source_history_values_unchanged") != 30438 or material.get("source_history_values_unchanged") != 30438 \
            or len(material.get("controls", [])) != 5382 or len(rows) != 10764:
        raise ValueError("Full original shell/material/source proof required")
    expected = {(cycle, element) for cycle in CYCLES for element in range(1, 898)}
    identities = [(m["cycle"], m["element"]) for m in material["controls"]]
    if set(identities) != expected or len(set(identities)) != len(identities):
        raise ValueError("Complete unique original material identities required")
    nodes = set(runtime["epochs"][0]["positions"]);records = {}
    for r in rows:
        if len(r) < 4 or any(not math.isfinite(v) for v in r): raise ValueError("Invalid shell observation")
        tag, cycle, element, offset = r[:4]
        if any(int(v) != v for v in r[:4]) or tag not in [0, 1] or cycle not in CYCLES \
                or not 1 <= element <= 897 or not 1 <= offset <= 897 or len(r) != (60 if tag == 0 else 48):
            raise ValueError("Unsupported shell observation identity or length")
        key = int(cycle), int(element), int(tag)
        if key in records: raise ValueError("Duplicate original shell observation")
        records[key] = r
    result = []
    for m in material["controls"]:
        a, b = [records[m["cycle"], m["element"], tag] for tag in [0, 1]]
        if a[3] != b[3] or a[4:10] != [1., 2., 2., 5., 0., 0.] or a[10] < 0. or a[11] <= 0. \
                or a[12] <= 0. or a[13] < 0. or b[22] < a[13] or b[17] <= 0. \
                or a[11] != m["thickness"] or b[17] != m["area"]:
            raise ValueError("Original V4/IHBE1/NPT5/AMS shell controls changed")
        ids = [int(n) for n in a[14:18]]
        if len(set(ids)) != 4 or any(n not in nodes or n != v for n, v in zip(ids, a[14:18])):
            raise ValueError("Original shell node identity changed")
        corners = [a[18+3*n:21+3*n] for n in range(4)]
        velocity = [a[30+3*n:33+3*n]+a[42+3*n:45+3*n] for n in range(4)]
        result.append(dict(cycle=m["cycle"], element=m["element"], nodes=ids, dt=a[10], thickness=a[11],
            corner_mass=a[12], corners=corners, velocity=velocity,
            old=dict(material=m["old"], hourglass=a[54:59], hourglass_work=a[59], mass_increment=a[13]),
            new_material=m["new"], membrane=m["membrane"], curvature=m["curvature"], shear=m["shear"],
            axes=[b[4+3*n:7+3*n] for n in range(3)], gradient=b[13:17], area=b[17], checkerboard=b[18:20],
            stiffness=b[20:22], mass_increment=b[22], force=[b[23+6*n:29+6*n] for n in range(4)], hourglass_work=b[47]))
    return result


def audit(root, output):
    runtime, run = read_source(root)
    gold = Path(__file__).resolve().parents[1] / "crates/sonium-qa/goldens/miniqa-refined/AMS/boxbeam"
    material = json.load(gzip.open(gold / "material_runtime_source.json.gz"))
    expected = gzip.decompress((gold / "material_runtime/material.txt.gz").read_bytes())
    if (run / "miniqa_boxbeam_material.txt").read_bytes() != expected:
        raise ValueError("Original complete material trace changed")
    path = run / "miniqa_boxbeam_shell.txt";rows = [list(map(float, l.split())) for l in path.read_text().splitlines()]
    doc = dict(commit=PIN, full_case_qualified=False, physical_work_certified=False,
        source_history_values_unchanged=30438, controls=controls(runtime, material, rows),
        source_trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        material_fixture_sha256=hashlib.sha256((gold / "material_runtime_source.json.gz").read_bytes()).hexdigest(),
        source_engine_sha256=json.loads((root / "executables.json").read_text())["engine_linux64_gf"],
        source_prepare=json.loads((root / "prepare.json").read_text()),
        scope="Every original shell's full physical nodal inputs,old material/hourglass/mass state,new global nodal forces/moments,stiffness and AMS increment at six epochs. Original fullEND8.01 histories and complete material trace unchanged. Operator validation only;no production replay or native trajectory qualification.")
    with output.open("xb") as f:
        f.write(gzip.compress(json.dumps(doc, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
    print(f"{len(doc['controls'])} complete original shell force controls;no full-case qualification")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__);p.add_argument("root", type=Path);p.add_argument("output", type=Path)
    a = p.parse_args();audit(a.root, a.output)
