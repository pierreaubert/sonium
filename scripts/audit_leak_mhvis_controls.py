"""Audit actual original MHVIS3 settings and unchanged source startup histories."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from audit_leak_triangle_startup import ENGINE, STARTER

COLUMNS=['n1','n2','n3','n4','cycle','ismstr','ihbe','invstr','hvisc','helas','nodadt','idt1sh','idtmins','geo17','pm91','h1','h2','off','dt','young','poisson','sound_speed','area','vhx','vhy','thickness']
EXPECTED=dict(ismstr=11,ihbe=4,invstr=110,hvisc=.5,helas=.5,nodadt=0,idt1sh=0,idtmins=0,geo17=0,h1=.01,h2=.01,off=1,young=.38/(1-.35*.35),poisson=.35,thickness=.3)


def audit(original,instrumented,trace,engine,output):
    a=json.loads(original.read_text());b=json.loads(instrumented.read_text())
    if a['meta']['exe_sha256']['engine']!=ENGINE:raise ValueError('Original engine changed')
    if b['meta']['exe_sha256']['engine']!=hashlib.sha256(engine.read_bytes()).hexdigest():raise ValueError('Observed engine changed')
    for doc in [a,b]:
        if not doc['meta']['normal_termination'] or doc['meta']['deck_sha256']['starter']!=STARTER:raise ValueError('Original input/termination changed')
    if a['meta']['deck_sha256']!=b['meta']['deck_sha256'] or a['time']!=b['time'] or a['channels']!=b['channels']:raise ValueError('Instrumentation changed source histories/inputs')
    if len(a['time'])!=5 or len(a['channels'])!=37:raise ValueError('Source sample coverage changed')
    body=gzip.decompress(trace.read_bytes()).decode() if trace.suffix=='.gz' else trace.read_text()
    rows=[list(map(float,line.split())) for line in body.splitlines()]
    if len(rows)!=1764 or any(len(r)!=26 or not all(map(math.isfinite,r)) for r in rows):raise ValueError('Incomplete MHVIS observations')
    connections={tuple(r[:4]) for r in rows if r[4]==0}
    if len(connections)!=588 or any(len(set(c))!=4 for c in connections):raise ValueError('Original quad connectivity coverage changed')
    for cycle in [0,1,2]:
        selected=[r for r in rows if r[4]==cycle]
        if len(selected)!=588 or {tuple(r[:4]) for r in selected}!=connections:raise ValueError('MHVIS cycle coverage changed')
    for row in rows:
        for key,value in EXPECTED.items():
            if row[COLUMNS.index(key)]!=value:raise ValueError(f'Unsupported original MHVIS control {key}')
    result=dict(full_case_qualified=False,physical_work_certified=False,scope='1764 actual MHVIS3 entry observations over588 quads and3 startup cycles;185 original-engine history values and5 times preserved exactly.',controls=EXPECTED,columns=COLUMNS,records=rows,
                original_engine_sha256=ENGINE,observed_engine_sha256=b['meta']['exe_sha256']['engine'],artifacts=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [original,instrumented,trace]])
    output.write_text(json.dumps(result,indent=2)+'\n');print('1764 actual MHVIS3 controls;185 source history values unchanged');return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['original','instrumented','trace','engine','output']:p.add_argument(name,type=Path)
    a=p.parse_args();audit(a.original,a.instrumented,a.trace,a.engine,a.output)
