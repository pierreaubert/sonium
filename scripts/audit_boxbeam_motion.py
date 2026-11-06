"""Audit original BOXBEAM rotational scaling and complete motion phases."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path

from audit_ams_runtime import PIN, read_source

CYCLES = [0,1,2,3,100,1000,4000]
LENGTHS = {-1:14,0:27,1:27,2:15,3:15,4:8,5:8,6:13}


def controls(runtime, rows):
    if runtime.get("source_history_values_unchanged") != 30438:
        raise ValueError("Complete unchanged original source proof required")
    if any(not r or r[0] not in LENGTHS or len(r) != LENGTHS[r[0]]
           or r[1] not in CYCLES or any(not math.isfinite(v) for v in r) for r in rows):
        raise ValueError("Invalid original motion observation row")
    counts = Counter((r[0],r[1]) for r in rows)
    if counts != {(tag,cycle):(1 if tag in [-1,6] else 979) for tag in LENGTHS for cycle in CYCLES}:
        raise ValueError("Complete seven-epoch six-phase motion coverage required")
    nodes = runtime["epochs"][0]["physical"];epochs = []
    for cycle in CYCLES:
        header = next(r for r in rows if r[:2] == [-1.,cycle])
        rotational = next(r for r in rows if r[:2] == [6.,cycle])
        if header[6] != .001 or header[7] != 979. or header[9:] != [2.,0.,0.,0.,4.] \
                or rotational[6:] != [.0015,.67,1.,0.,1.,1.,0.] \
                or header[2] != rotational[2] or header[3] != rotational[3] \
                or header[4] <= 0. or header[5] != .5*(header[3]+header[4]):
            raise ValueError("Original BOXBEAM solve/integration controls changed")
        phases = {}
        for tag in range(6):
            selected = [r for r in rows if r[:2] == [tag,cycle]]
            phase = {int(r[2]):r for r in selected}
            if phase.keys() != nodes.keys() or any(int(r[2]) != r[2] for r in selected):
                raise ValueError("Original physical motion-node identities changed")
            phases[tag] = phase
        values = {}
        for node in nodes:
            a,b,c,d,old,new = [phases[tag][node] for tag in range(6)]
            if a[3] != nodes[node] or a[3:21] != b[3:21] or a[4] != new[4] \
                    or old[3] == 0. or old[3] != new[3] or old[4] <= 0. or old[6] <= 0. \
                    or old[7] < 0. or new[4] < old[4] or new[7] < old[7] or new[5:7] != [1e-20,1e-20] \
                    or any(int(v) != v for v in a[5:9]) or a[7] not in [0.,1.]:
                raise ValueError("Original inertia/force/constraint state changed")
            if c[9:15] != a[15:21] or d[3:9] != [0.]*6:
                raise ValueError("Original velocity update phase ordering changed")
            predicted = [value/a[3] for value in b[21:24]]+[value/a[4] for value in b[24:27]]
            if any(abs(x-y)>2e-15*max(1.,abs(y)) for x,y in zip(predicted,c[3:9],strict=True)):
                raise ValueError("Original acceleration/inertia phase normalization changed")
            actual = [v+header[5]*acc for v,acc in zip(c[9:15],c[3:9],strict=True)]
            if actual != d[9:15]: raise ValueError("Original full velocity kick is inconsistent")
            # SMS returns mass times acceleration; ACCELE then divides physical
            # mass, followed by source constraints and imposed-motion handling.
            values[node] = dict(position=a[9:12],displacement=a[12:15],velocity=a[15:18]+a[18:21],
                force=a[21:24]+a[24:27],mass=a[3],inertia=old[4],rotational_stiffness=old[6],
                relative_inertia=old[7],new_inertia=new[4],new_relative_inertia=new[7],
                acceleration=c[3:9],next_velocity=d[9:15],
                sms_acceleration=[v/a[3] for v in b[21:24]],sms_moment=b[24:27],
                translation_code=int(a[5]),rotation_code=int(a[6]))
        epochs.append(dict(cycle=cycle,time=header[2],previous_dt=header[3],dt=header[4],kick=header[5],
            source_tolerance=header[6],nodes=values))
    return epochs


def audit(root, output):
    runtime, run = read_source(root)
    path = run / "miniqa_boxbeam_motion.txt";rows = [list(map(float,line.split())) for line in path.read_text().splitlines()]
    project = Path(__file__).resolve().parents[1];gold = project / "crates/sonium-qa/goldens/miniqa-refined/AMS/boxbeam"
    previous = next((project / "target/miniqa-boxbeam-contact-runtime-source-v2/scratch").iterdir())
    traces = {}
    for name in ["miniqa_boxbeam_shell.txt","miniqa_boxbeam_material.txt","miniqa_ams_matrix.txt","miniqa_ams_contact.txt","miniqa_boxbeam_contact_topology.txt","miniqa_boxbeam_contact_forces.txt"]:
        if (run/name).read_bytes() != (previous/name).read_bytes():raise ValueError("Original earlier trace changed:"+name)
        traces[name] = hashlib.sha256((run/name).read_bytes()).hexdigest()
    doc = dict(commit=PIN,full_case_qualified=False,physical_work_certified=False,source_history_values_unchanged=30438,
        epochs=controls(runtime,rows),source_trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),unchanged_prior_traces=traces,
        source_engine_sha256=json.loads((root / "executables.json").read_text())["engine_linux64_gf"],
        source_prepare=json.loads((root / "prepare.json").read_text()),
        scope="All979 nodes across seven original force epochs:rotational AMS before/after,complete force and constrained mass-solve phases,and aligned velocity before/after. Source NCYCLE increments before VELOCITY;its observation label uses NCYCLE-1. Original fullEND8.01 histories and all earlier traces unchanged. Controlled validation data only;no native trajectory/history/work qualification.")
    with output.open("xb") as f:f.write(gzip.compress(json.dumps(doc,separators=(",", ":"),allow_nan=False).encode(),mtime=0))
    print("6853 original rotational/solve/motion node controls;all30438 history values unchanged;no native qualification")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("output",type=Path)
    a = p.parse_args();audit(a.root,a.output)
