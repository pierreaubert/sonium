"""Join original plastic-work ledgers to complete material point controls."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from audit_ams_runtime import PIN, read_source
from audit_boxbeam_material import CYCLES

GOLD=Path(__file__).resolve().parents[1]/"crates/sonium-qa/goldens/miniqa-refined/AMS/boxbeam"


def controls(runtime,material,rows):
    if runtime.get("source_history_values_unchanged")!=30438 or material.get("source_history_values_unchanged")!=30438 \
            or len(material.get("controls",[]))!=5382 or len(rows)!=10764:
        raise ValueError("Complete original source/material/plastic coverage required")
    records={}
    for r in rows:
        if len(r)!=7 or any(not math.isfinite(v) for v in r) or r[0] not in [0,1] or r[1] not in CYCLES \
                or any(int(v)!=v for v in r[:4]) or not 1<=r[2]<=897 or r[3]<=0 or r[4]<0. or r[5]<=0. or r[6]<=0.:
            raise ValueError("Invalid original plastic-work observation")
        key=tuple(map(int,r[:3]))
        if key in records:raise ValueError("Duplicate original plastic-work observation")
        records[key]=r
    result=[];seen=set()
    for m in material["controls"]:
        key=m["cycle"],m["element"]
        if key in seen:raise ValueError("Duplicate original material identity")
        seen.add(key)
        if any((tag,*key) not in records for tag in [0,1]):
            raise ValueError("Missing original plastic-work shell/epoch identity")
        a,b=[records[tag,*key] for tag in [0,1]]
        if a[3]!=b[3] or a[5:]!=b[5:] or a[5:]!=[m["area"],m["thickness"]] or b[4]<a[4]:
            raise ValueError("Original plastic ledger or physical integration changed")
        result.append(dict(cycle=key[0],element=key[1],old_work=a[4],new_work=b[4],area=a[5],thickness=a[6],
            old=m["old"]["points"],new=m["new"]["points"],source_work_flag=int(a[3])))
    if seen!={(cycle,element) for cycle in CYCLES for element in range(1,898)}:
        raise ValueError("Every original shell and epoch is required")
    return result


def audit(root,output):
    runtime,run=read_source(root);material=json.load(gzip.open(GOLD/"material_runtime_source.json.gz"))
    if (run/"miniqa_boxbeam_material.txt").read_bytes()!=gzip.decompress((GOLD/"material_runtime/material.txt.gz").read_bytes()):
        raise ValueError("Original complete material trace changed")
    path=run/"miniqa_boxbeam_plastic.txt";rows=[list(map(float,l.split())) for l in path.read_text().splitlines()]
    doc=dict(commit=PIN,full_case_qualified=False,physical_work_certified=False,source_history_values_unchanged=30438,
        controls=controls(runtime,material,rows),source_trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_engine_sha256=json.loads((root/"executables.json").read_text())["engine_linux64_gf"],source_prepare=json.loads((root/"prepare.json").read_text()),
        scope="All5382 original five-point shell plastic-work updates at six epochs. FullEND8.01 decoded histories and complete material trace unchanged. Reporting operator controls only;no full native history/convergence/work qualification.")
    with output.open("xb") as f:f.write(gzip.compress(json.dumps(doc,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    print("5382 original complete shell plastic-work controls;no full-case qualification")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();audit(a.root,a.output)
