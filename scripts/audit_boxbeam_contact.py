"""Audit complete original BOXBEAM contact topology and six force epochs."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path

from audit_ams_runtime import PIN, read_source
from audit_boxbeam_material import CYCLES

GOLD = Path(__file__).resolve().parents[1] / "crates/sonium-qa/goldens/miniqa-refined/AMS/boxbeam"


def controls(runtime, shell, topology, forces):
    if runtime.get("source_history_values_unchanged") != 30438 or shell.get("source_history_values_unchanged") != 30438:
        raise ValueError("Complete unchanged original history proof required")
    if any(not r or r[0] not in [-1, 0, 1] or len(r) != {-1:20, 0:10, 1:6}[r[0]]
           or any(not math.isfinite(v) for v in r) or r[1] != 0. or r[2] not in [2., 3.] for r in topology):
        raise ValueError("Invalid original contact topology observation")
    surfaces = {}
    for interface, counts in [(2, (945, 868)), (3, (975, 1))]:
        rows = [r for r in topology if r[2] == interface]
        headers = [r for r in rows if r[0] == -1]
        if len(headers) != 1 or tuple(headers[0][3:5]) != counts or headers[0][5:11] != [0.]*6 \
                or headers[0][13:] != [1e30,0.,0.,-1.,0.,.05,0.]:
            raise ValueError("Original processed TYPE7 branch changed")
        faces = [r for r in rows if r[0] == 0];nodes = [r for r in rows if r[0] == 1]
        if len(faces) != counts[1] or len(nodes) != counts[0] or len({r[3] for r in nodes}) != counts[0] \
                or [r[3] for r in faces] != list(range(1, counts[1]+1)) \
                or any(r[8:] != [191939.99474999998,0.] for r in faces) \
                or any(r[4:] != [1.,0.] for r in nodes):
            raise ValueError("Original complete contact face/node coefficients changed")
        physical = runtime["epochs"][0]["positions"]
        if any(any(int(v) != v or int(v) not in physical for v in r[4:8]) or len(set(r[4:8])) != 4 for r in faces) \
                or any(int(r[3]) != r[3] or int(r[3]) not in physical for r in nodes) \
                or len({tuple(r[4:8]) for r in faces}) != counts[1] \
                or headers[0][11] <= 0. or headers[0][11] != headers[0][12]:
            raise ValueError("Invalid original contact physical identity or gap")
        surfaces[interface] = dict(gap=headers[0][11], gap_min=headers[0][12],
            masters=[list(map(int, r[4:8])) for r in faces], secondaries=[int(r[3]) for r in nodes],
            stiffness=[r[8] for r in faces], header=headers[0])
    expected = {(0,3):5,(1,3):15,(2,3):15,(100,3):15,(1000,2):1,(1000,3):7,(4000,2):25,(4000,3):9}
    if any(len(r) != 40 or any(not math.isfinite(v) for v in r) for r in forces) \
            or Counter((r[0],r[1]) for r in forces) != expected:
        raise ValueError("All92 original contact pairs at six epochs required")
    epochs = []
    for cycle in CYCLES:
        positions = {};velocity = {}
        selected = [c for c in shell["controls"] if c["cycle"] == cycle]
        if len(selected) != 897 or len({c["element"] for c in selected}) != 897:
            raise ValueError("Incomplete original shell kinematics epoch")
        for c in selected:
            for node, p, v in zip(c["nodes"],c["corners"],c["velocity"],strict=True):
                if len(p) != 3 or len(v) != 6 or any(not math.isfinite(x) for x in p+v):
                    raise ValueError("Nonfinite or incomplete original nodal contact state")
                if node in positions and (positions[node] != p or velocity[node] != v):
                    raise ValueError("Inconsistent shared-node source kinematics")
                positions[node] = p;velocity[node] = v
        if positions.keys() != runtime["epochs"][0]["positions"].keys(): raise ValueError("Complete original contact nodal state required")
        pairs = [];seen = set();rows = [r for r in forces if r[0] == cycle]
        dt = rows[0][3]
        for r in rows:
            interface = int(r[1]);secondary = int(r[4]);masters = list(map(int, r[5:9]))
            key = (interface, secondary, tuple(masters));surface = surfaces[interface]
            if key in seen or any(int(v) != v for v in r[4:9]) or r[3] != dt or dt < 0. \
                    or secondary not in surface["secondaries"] or masters not in surface["masters"] \
                    or secondary in masters or len(set(masters)) != 4 or r[10] != surface["gap"] \
                    or not 0. < r[9] < r[10] or r[11] <= 0. or r[35] <= 0. \
                    or any(v < 0. for v in r[37:40]):
                raise ValueError("Invalid original contact force identity or coefficients")
            seen.add(key)
            pairs.append(dict(interface=interface, secondary=secondary, masters=masters,
                overlap=r[9],gap=r[10],tangent=r[11],force=[[-v for v in r[20:23]]]+[r[23+3*i:26+3*i] for i in range(4)],
                weights=r[13:17],normal=r[17:20],secondary_mass=r[35],normal_velocity=r[36],coefficients=r[37:40]))
        epochs.append(dict(cycle=cycle,dt=dt,positions=positions,velocity=velocity,pairs=pairs))
    return dict(surfaces=surfaces,epochs=epochs)


def audit(root, output):
    runtime, run = read_source(root)
    shell = json.load(gzip.open(GOLD / "shell_runtime_source.json.gz"))
    if (run / "miniqa_boxbeam_shell.txt").read_bytes() != gzip.decompress((GOLD / "shell_runtime/shell.txt.gz").read_bytes()):
        raise ValueError("Complete original shell trace changed")
    paths = [run / f"miniqa_boxbeam_contact_{name}.txt" for name in ["topology", "forces"]]
    rows = [[list(map(float,line.split())) for line in p.read_text().splitlines()] for p in paths]
    doc = dict(commit=PIN,full_case_qualified=False,physical_work_certified=False,source_history_values_unchanged=30438,
        **controls(runtime,shell,*rows), source_trace_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        source_engine_sha256=json.loads((root / "executables.json").read_text())["engine_linux64_gf"],
        source_prepare=json.loads((root / "prepare.json").read_text()),
        scope="Both complete original TYPE7 topologies/defaults and all92 contact pairs at six epochs,including later self-contact. Full979-node shell kinematics are controlled validation inputs only;complete fullEND8.01 source histories and prior shell trace unchanged. No native trajectory or physical-work qualification.")
    with output.open("xb") as f: f.write(gzip.compress(json.dumps(doc,separators=(",", ":"),allow_nan=False).encode(),mtime=0))
    print("Both original contact groups;92 pairs at six epochs;30438 history values unchanged;no full-case qualification")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("output",type=Path)
    a = p.parse_args();audit(a.root,a.output)
