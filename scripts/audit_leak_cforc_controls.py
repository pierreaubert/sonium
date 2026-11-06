"""Audit actual original LEAK ordinary-quad caller controls and preserved source histories."""
import argparse
import hashlib
import gzip
import json
import math
from pathlib import Path
from audit_leak_triangle_startup import ENGINE, STARTER

COLUMNS=['stage','element','cycle','npt','ihbe','ismstr','ishfram','irep','density','poisson','g','a11','sound_speed','shear_factor','material_damping','thickness','area','area_ratio','off','offg','hm','hf','hr','strain_xx','strain_yy','strain_xy','stress_xx','stress_yy','stress_xy','offset_xx','offset_yy','offset_xy','direction_x','direction_y','x2','y2','x3','y3','x4','y4','e1x','e1y','e1z','e2x','e2y','e2z','e3x','e3y','e3z']
EXPECTED=dict(npt=1,ihbe=4,ismstr=11,ishfram=0,irep=0,density=8e-7,poisson=.35,g=.14,shear_factor=0,material_damping=.25,thickness=.3,area_ratio=1,off=1,offg=2,hm=.01,hf=.01,hr=.01)


def audit(original,instrumented,trace,engine,output):
    a=json.loads(original.read_text());b=json.loads(instrumented.read_text())
    if a['meta']['exe_sha256']['engine']!=ENGINE:raise ValueError('Original engine changed')
    if b['meta']['exe_sha256']['engine']!=hashlib.sha256(engine.read_bytes()).hexdigest():raise ValueError('Observed engine changed')
    for doc in [a,b]:
        if not doc['meta']['normal_termination'] or doc['meta']['deck_sha256']['starter']!=STARTER:raise ValueError('Original starter or termination changed')
    if a['meta']['deck_sha256']!=b['meta']['deck_sha256'] or a['time']!=b['time'] or a['channels']!=b['channels']:raise ValueError('Source histories or inputs changed')
    if len(a['time'])!=5 or len(a['channels'])!=37:raise ValueError('Startup sample coverage changed')
    controls=json.loads(Path('crates/sonium-fem/tests/fixtures/fabric_mass_selected_source.json').read_text())
    ids={c['element'] for c in controls['controls'] if len(c['reference'])==4}
    trace_text=gzip.decompress(trace.read_bytes()).decode() if trace.suffix=='.gz' else trace.read_text()
    rows=[list(map(float,line.split())) for line in trace_text.splitlines()]
    if len(ids)!=588 or len(rows)!=3528 or any(len(r)!=49 or not all(map(math.isfinite,r)) for r in rows):raise ValueError('Incomplete ordinary-quad observations')
    for stage in [0,1]:
        for cycle in [0,1,2]:
            selected=[r for r in rows if r[0]==stage and r[2]==cycle]
            if len(selected)!=588 or {r[1] for r in selected}!=ids:raise ValueError('Ordinary-quad stage/cycle coverage changed')
    for r in rows:
        for name,value in EXPECTED.items():
            if r[COLUMNS.index(name)]!=value:raise ValueError(f'Unsupported original quad control {name}')
    initial=[]
    for r in rows:
        if r[0]==0 and r[2]==0:
            initial.append(dict(element=int(r[1]),direction=r[32:34],shell_stress=r[26:29],saved_offset=r[29:32],local=r[34:40],area=r[16]))
    result=dict(full_case_qualified=False,physical_work_certified=False,scope='Original CFORC3 controls for588 quads over3 cycles and2 material stages;185 decoded history values and5times remain identical to original engine.',
                active_quad_formulation='IHBE4/CFORC3 with NPT1/MHVIS3',qbat_is_active=False,controls=EXPECTED,columns=COLUMNS,records=rows,initial=initial,
                original_engine_sha256=ENGINE,observed_engine_sha256=b['meta']['exe_sha256']['engine'],
                artifacts=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [original,instrumented,trace]])
    output.write_text(json.dumps(result,indent=2)+'\n');print('3528 original CFORC3 observations;185 source history values unchanged')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['original','instrumented','trace','engine','output']:p.add_argument(name,type=Path)
    a=p.parse_args();audit(a.original,a.instrumented,a.trace,a.engine,a.output)
