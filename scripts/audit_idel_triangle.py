"""Retain actual inactive IDEL triangle drilling flags and local force observations."""
import argparse
import gzip
import json
import math
from pathlib import Path
from audit_idel_nodal import admit
from diagnose_idel_histories import sha


def controls(data):
    ids=set(range(356,364))
    if any(len(r)!=21 or not all(map(math.isfinite,r)) for r in data):
        raise ValueError('Malformed original triangle observation')
    if len(data)!=16 or {(r[1],r[2]) for r in data}!={(c,e) for c in (10,100) for e in ids}:
        raise ValueError('Both observed epochs and all eight original triangles required')
    if any(r[0]!=1 or r[3:6]!=[0,2,1] for r in data):
        raise ValueError('Original processed IDRIL0/ISH3N2/IFRAM_OLD1 flags changed')
    return [dict(cycle=int(r[1]),element=int(r[2]),idril=int(r[3]),ish3n=int(r[4]),
                 legacy_frame=int(r[5]),local_forces=r[6:15],local_moments=r[15:21]) for r in data]


def audit(root,baseline,output):
    work,d=admit(root,baseline,'c3forc3')
    trace=work/'miniqa_idel_triangle.txt'
    d.update(controls=controls([list(map(float,l.split())) for l in trace.read_text().splitlines()]),
        source_trace_sha256=sha(trace),
        scope='Actual C3FORC3 processed controls: all eight original triangles have IDRIL0, ISH3N2 and IFRAM_OLD1. C3FINTRZ never executes. All92726 original histories unchanged.')
    data=gzip.compress(json.dumps(d,separators=(',',':'),allow_nan=False).encode(),mtime=0)
    if output.exists() and output.read_bytes()!=data:raise ValueError('Refusing to replace different evidence')
    output.write_bytes(data)
    print('16 processed triangle controls; IDRIL0; all92726 original values unchanged')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['root','baseline','output']:p.add_argument(name,type=Path)
    a=p.parse_args();audit(a.root,a.baseline,a.output)
