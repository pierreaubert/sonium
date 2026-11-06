"""Audit original first-contact observations and unchanged full-END40 histories."""
import argparse
from collections import Counter,defaultdict,deque
import gzip
import hashlib
import json
from pathlib import Path


def audit(scratch,output):
    output.mkdir(parents=True,exist_ok=False)
    rel='miniqa/LOIS/LEAK_MAT/run2_LAW19_quads.json'
    original=json.loads((scratch/'baseline-output'/rel).read_text())
    observed=json.loads((scratch/'instrumented-output'/rel).read_text())
    if original['time']!=observed['time'] or original['channels']!=observed['channels']:
        raise ValueError('Observation instrumentation altered original history')
    if original['meta'].get('engine_commit')!='33e685176cccf0c539a3ce07aa2096985a284e2a':
        raise ValueError('Unexpected original source identity')
    if any(not d['meta'].get('normal_termination') or len(d['channels'])!=37
           or not 39.9<d['time'][-1]<=40. for d in [original,observed]):
        raise ValueError('Incomplete original END40 diagnostic')
    records={}
    for kind in [7,11]:
        paths=list((scratch/'instrumented-scratch').rglob(f'miniqa_i{kind}_controls.txt'))
        if len(paths)!=1:raise ValueError('Missing/ambiguous source contact trace')
        raw=paths[0].read_bytes();rows=[list(map(float,line.split())) for line in raw.decode().splitlines()]
        lengths={len(r) for r in rows};expected={28} if kind==7 else {42,56}
        if lengths!=expected:raise ValueError(f'Unexpected TYPE{kind} trace widths:{lengths}')
        pending=defaultdict(deque);controls=[]
        for row in rows:
            key=tuple(row[1:4]+row[7:12] if kind==7 else row[1:4]+row[7:15])
            if row[0]==0:pending[key].append(row)
            elif row[0]==1:
                if not pending[key]:raise ValueError('Missing paired contact input')
                controls.append(dict(input=pending[key].popleft(),output=row))
            else:raise ValueError('Unknown source contact trace stage')
        if any(pending.values()):raise ValueError('Missing paired source output')
        if kind==7:
            if any(c['input'][12:16]!=[-5.,0.,0.,0.] or c['input'][19]!=0. for c in controls):
                raise ValueError('Unexpected actual TYPE7 runtime flags/history')
            if any(c['input'][16:20]!=c['output'][16:20] for c in controls):raise ValueError('Unexpected TYPE7 initial-offset update')
        else:
            if any(c['input'][11:13]!=[0.,0.] or c['input'][40:]!=[.05,0.] for c in controls):
                raise ValueError('Unexpected actual TYPE11 runtime flags/damping')
        doc=dict(commit=original['meta']['engine_commit'],full_case_qualified=False,scope=f'Original TYPE{kind} first contact cycles with paired source input/output;no full native assembly qualification.',trace_sha256=hashlib.sha256(raw).hexdigest(),controls=controls)
        with gzip.open(output/f'type{kind}_runtime.json.gz','wt') as f:json.dump(doc,f,separators=(',',':'),allow_nan=False)
        with gzip.open(output/f'type{kind}_trace.txt.gz','wb') as f:f.write(raw)
        records[str(kind)]=dict(paired_controls=len(controls),first_cycle=min(int(r[1]) for r in rows),cycles=sorted({int(r[1]) for r in rows}),flags=sorted({tuple(r[12:16] if kind==7 else r[11:13]) for r in rows}),source_trace_sha256=hashlib.sha256(raw).hexdigest())
    for name,doc in [('original',original),('instrumented',observed)]:
        with gzip.open(output/f'{name}.json.gz','wt') as f:json.dump(doc,f,separators=(',',':'),allow_nan=False)
    report=dict(commit=original['meta']['engine_commit'],full_case_qualified=False,source_end=40.,all_history_values_unchanged=len(original['time'])*len(original['channels']),channels=len(original['channels']),samples=len(original['time']),interfaces=records,scope='Observation-only original full-END40 regression;TYPE7 INACTI=-5 skips original offset-history branch because no initial impacts,IBAG0;TYPE11 INACTI0/IVIS2=0,VISC.05/friction0. Full native contact assembly is not yet qualified.')
    (output/'validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scratch',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();audit(a.scratch,a.output)
