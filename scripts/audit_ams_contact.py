"""Join actual original I7SMS2 controls to all emitted AMS matrix couplings."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path

from audit_ams_runtime import PIN, read_source


def controls(runtime, rows):
    if runtime.get("source_history_values_unchanged") != 30438 or len(runtime.get("epochs", [])) != 3:
        raise ValueError("Full original source and three complete AMS matrices required")
    if any(not r or len(r) != (22 if r[0] == 0 else 6) or r[0] not in [0, 1]
           or r[1] not in [0., 1., 2.] or r[2] not in [2., 3.]
           or any(not math.isfinite(v) for v in r) for r in rows):
        raise ValueError("Invalid original contact-inertia observation")
    inputs = [r for r in rows if r[0] == 0];outputs = [r for r in rows if r[0] == 1]
    if Counter(r[1] for r in inputs) != {0.: 5, 1.: 15, 2.: 15} \
            or Counter(r[1] for r in outputs) != {0.: 20, 1.: 60, 2.: 60}:
        raise ValueError("Original complete contact-inertia coverage changed")
    available = defaultdict(list)
    for r in outputs:
        cycle, interface, a, b = r[1:5]
        if any(int(v) != v for v in r[1:5]) or r[5] < 0.:
            raise ValueError("Invalid contact-inertia endpoints or coefficient")
        available[int(cycle), int(interface), int(a), int(b)].append(r[5])
    result = []
    for r in inputs:
        cycle, interface, secondary = map(int, r[1:4]);masters = list(map(int, r[4:8]))
        if any(int(v) != v for v in r[1:9]) or r[8] not in [5., 6.] or r[9] <= 0. \
                or any(v < 0. for v in r[10:13]) or r[17:19] != [.0015, .67] \
                or len(set(masters + [secondary])) != 5:
            raise ValueError("Original local AMS contact branch changed")
        nodes = runtime["epochs"][cycle]["positions"]
        if any(n not in nodes for n in masters + [secondary]):
            raise ValueError("Unknown original contact node")
        increments = []
        for master, weight in zip(masters, r[13:17], strict=True):
            if weight == 0.: continue
            values = available[cycle, interface, secondary, master]
            if not values: raise ValueError("Missing original contact inertia entry")
            increments.append(values.pop(0))
        result.append(dict(cycle=cycle, interface=interface, secondary=secondary, masters=masters,
            selected=int(r[8]), tangent=r[9], elastic=r[10], damping=r[11], friction=r[12],
            weights=r[13:17], target=r[17], factor=r[18], interface_target=r[19],
            interface_factor=r[20], override=r[21], increments=increments, timestep=r[17],
            count=len(increments), endpoints=[[secondary, master] for master, weight in zip(masters, r[13:17], strict=True) if weight != 0.]))
    if any(available.values()): raise ValueError("Unmatched original contact inertia output")
    for epoch in runtime["epochs"]:
        expected = defaultdict(float);actual = defaultdict(float)
        for c in epoch["couplings"]: expected[tuple(sorted(c["nodes"]))] += c["increment"]
        for r in outputs:
            if r[1] == epoch["cycle"]: actual[tuple(sorted(map(int, r[3:5])))] += r[5]
        if expected != actual: raise ValueError("Emitted contact inertia differs from complete AMS matrix")
    return result


def audit(root, output):
    runtime, run = read_source(root)
    path = run / "miniqa_ams_contact.txt"
    rows = [list(map(float, line.split())) for line in path.read_text().splitlines()]
    doc = dict(commit=PIN, full_case_qualified=False, physical_work_certified=False,
        source_history_values_unchanged=30438, controls=controls(runtime, rows),
        source_trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_engine_sha256=json.loads((root / "executables.json").read_text())["engine_linux64_gf"],
        source_prepare=json.loads((root / "prepare.json").read_text()),
        scope="All actual original TYPE7 I7SMS2 inputs and140 emitted physical-node couplings at cycles0-2,joined exactly to all979-node mass rows. FullEND8.01 source histories unchanged. Operator controls only;native contact detection/force evolution and full trajectory/history/work qualification incomplete.")
    with output.open("xb") as f: f.write(gzip.compress(json.dumps(doc, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
    print(f"{len(doc['controls'])} actual original contact-inertia controls;140 matrix couplings;no full-case qualification")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__);p.add_argument("root", type=Path);p.add_argument("output", type=Path)
    a = p.parse_args();audit(a.root, a.output)
