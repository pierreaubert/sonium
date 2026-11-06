"""Audit unchanged BOXBEAM histories and observed shell/contact AMS mass matrices."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

PIN = "33e685176cccf0c539a3ce07aa2096985a284e2a"
STARTER = "57d9e040f0175d81fac6d80493ac8f2d53c09fd71854af3acae6654ef98e5d41"
ENGINE = "4f0ef423a35af5e020069dda9ce379347806906488c97f25d510dba916c0b06f"


def legacy_name(name):
    name = " ".join(name.split())
    match = re.fullmatch(r"Wall 3 impacteur var (\d+)", name)
    if match:
        index = int(match[1]) - 32
        if not 1 <= index <= 6: raise ValueError("Unexpected legacy vent/interface index")
        return "Wall 3 impacteur ~" + str(index)
    return name


def audit(fresh, baseline, raw, node_ids, face_topology, engine_hash):
    meta = fresh["meta"]
    if fresh["case"] != "AMS/boxbeam" or baseline["case"] != fresh["case"] \
            or not meta.get("normal_termination") or meta.get("engine_commit") != PIN \
            or meta.get("deck_sha256") != dict(starter=STARTER, engine=ENGINE) \
            or meta.get("exe_sha256", {}).get("engine") != engine_hash:
        raise ValueError("Original BOXBEAM source/input identity or termination changed")
    old = {legacy_name(k): v if isinstance(v, list) else v["values"] for k,v in baseline["channels"].items()}
    new = {k: v["values"] for k,v in fresh["channels"].items()}
    if len(old) != 38 or set(old) != set(new) or fresh["time"] != baseline["time"] \
            or any(old[k] != new[k] for k in old):
        raise ValueError("Observation changed an original source history")
    if len(fresh["time"]) != 801 or fresh["time"][-1] < 8.:
        raise ValueError("Incomplete original full-duration history")
    expected_length = {-1:11, 0:16, 1:6, 2:14, 3:6}
    if any(r[0] not in expected_length or len(r) != expected_length[r[0]]
           or not all(math.isfinite(v) for v in r) or r[1] not in [0.,1.,2.] for r in raw):
        raise ValueError("Invalid AMS runtime observation row")
    headers = [r for r in raw if r[0] == -1]
    if [r[1] for r in headers] != [0.,1.,2.]: raise ValueError("All three source epochs required")
    epochs = []
    for header in headers:
        cycle = int(header[1]); time = header[2]
        if header[5:9] != [979.,2.,0.,1.] or header[9] != 979.:
            raise ValueError("Original AMS mode/node selection changed")
        rows = [r for r in raw if r[0] != -1 and r[1] == cycle]
        if any(r[2] != time for r in rows): raise ValueError("Mixed AMS source epoch")
        nodes = {int(r[3]):r for r in rows if r[0] == 0}
        if len(nodes) != 979 or set(nodes) != node_ids or sum(r[0] == 0 for r in rows) != 979:
            raise ValueError("Incomplete original nodal mass/matrix observation")
        if any(r[4] <= 0. or r[9] != 1. or r[8] <= 0. for r in nodes.values()):
            raise ValueError("Invalid physical mass,diagonal or partition weight")
        observed_faces = [r for r in rows if r[0] == 2]
        if len(observed_faces) != 897 or Counter(tuple(sorted(map(int,r[10:14]))) for r in observed_faces) != face_topology:
            raise ValueError("Original quad topology coverage changed")
        quads = []
        for r in observed_faces:
            if r[4:8] != [2.,1.,5.,1.] or r[8] < 0.:
                raise ValueError("Original quad material/formulation/selection changed")
            quads.append(dict(nodes=list(map(int,r[10:14])),increment=r[8],enabled=r[9]>0.))
        assembled = {n:defaultdict(float) for n in nodes}
        contact = defaultdict(float)
        pairs = []
        for r in rows:
            if r[0] not in [1,3]: continue
            a,b = map(int,r[3:5]); value=r[5]
            if a not in nodes or b not in nodes or a == b or value > 0.:
                raise ValueError("Unsupported or invalid AMS off-diagonal entry")
            assembled[a][b] += value
            if r[0] == 3:
                contact[a,b] += value
                if a < b: pairs.append(dict(nodes=[a,b],increment=-value))
        if not pairs or any(abs(v-contact.get((b,a),0.)) > 1e-13 for (a,b),v in contact.items()):
            raise ValueError("Missing or asymmetric original contact inertia")
        for n, row in assembled.items():
            for m, value in row.items():
                if abs(value-assembled[m].get(n,0.)) > 1e-13:
                    raise ValueError("Asymmetric original AMS matrix")
            if abs(nodes[n][8]+sum(row.values())-nodes[n][4]) > 1e-12*max(1.,nodes[n][4]):
                raise ValueError("AMS diagonal does not preserve physical nodal mass")
            row[n]=nodes[n][8]
        epochs.append(dict(cycle=cycle,time=time,physical={n:r[4] for n,r in nodes.items()},
            native={n:r[6]!=0. for n,r in nodes.items()},native_source_tags={n:int(r[6]) for n,r in nodes.items()},
            positions={n:r[10:13] for n,r in nodes.items()},quads=quads,couplings=pairs,
            rows={n:dict(row) for n,row in assembled.items()}))
    return dict(commit=PIN,full_case_qualified=False,physical_work_certified=False,
        source_history_values_unchanged=38*801,nodes=979,quads=897,epochs=epochs,
        scope="All original shell and contact AMS mass rows at source cycles0-2. Original fullEND8.01 physical inputs and every38x801 decoded source value remain unchanged. Captured coefficients are operator-validation inputs only;no native trajectory qualification.")


def read_source(root):
    fresh=json.loads((root/"output/miniqa/AMS/boxbeam.json").read_text())
    project=Path(__file__).resolve().parents[1];gold=project/"crates/sonium-qa/goldens/miniqa-refined/AMS/boxbeam"
    baseline=json.load(gzip.open(gold/"original_reference.json.gz","rt"))
    scratch=list((root/"scratch").glob("oc_harvest_AMS_boxbeam_*"));assert len(scratch)==1
    trace=scratch[0]/"miniqa_ams_matrix.txt";raw=[list(map(float,l.split())) for l in trace.read_text().splitlines()]
    section="";ids=set();faces=[]
    for line in (gold/"original_starter.rad").read_text().splitlines():
        if line.startswith("/"):section=line
        elif line.strip() and not line.startswith(("#","$")):
            if section=="/NODE":ids.add(int(line.split()[0]))
            elif section.startswith("/SHELL/"):faces.append(tuple(sorted(int(line[10*k:10*(k+1)]) for k in range(1,5))))
    executables=json.loads((root/"executables.json").read_text());result=audit(fresh,baseline,raw,ids,Counter(faces),executables["engine_linux64_gf"])
    result["source_trace_sha256"]=hashlib.sha256(trace.read_bytes()).hexdigest()
    return result,scratch[0]


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    result,_=read_source(a.root)
    with a.output.open("xb") as f:f.write(gzip.compress(json.dumps(result,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    print("All30438 original source values unchanged;three full979-node897-quad shell/contact mass matrices captured;no native qualification")
