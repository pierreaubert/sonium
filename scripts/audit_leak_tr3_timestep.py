"""Audit original-source timestep observations and unchanged decoded startup histories."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from audit_leak_triangle_startup import ENGINE, STARTER

COLUMNS=['element','cycle','nodal_dt','idtm_ins','idtmin7','g_dt','jsms','material','geometry_type','dtfac7','stiffness_factor','dtmin7','max_viscosity','characteristic_length','area_ratio','sound_speed','a11','g','thickness','area','off','offg','z_offset','shear_factor']
EXPECTED=dict(nodal_dt=0,idtm_ins=0,idtmin7=2,g_dt=1,jsms=0,material=19,geometry_type=9,
              dtfac7=0.8999999761581421,stiffness_factor=.81,dtmin7=0,max_viscosity=.25,
              area_ratio=1,thickness=.3,off=1,offg=2,z_offset=0,shear_factor=0)


def audit(original,instrumented,trace,engine,output):
    a=json.loads(original.read_text());b=json.loads(instrumented.read_text())
    if a['meta']['exe_sha256']['engine']!=ENGINE:raise ValueError('Original engine changed')
    if b['meta']['exe_sha256']['engine']!=hashlib.sha256(engine.read_bytes()).hexdigest():raise ValueError('Observed engine identity changed')
    for doc in [a,b]:
        if not doc['meta']['normal_termination'] or doc['meta']['deck_sha256']['starter']!=STARTER:raise ValueError('Source input/termination changed')
    if a['meta']['deck_sha256']!=b['meta']['deck_sha256'] or a['time']!=b['time'] or a['channels']!=b['channels']:raise ValueError('Observation changed source histories/inputs')
    if len(a['time'])!=5 or len(a['channels'])!=37:raise ValueError('Startup coverage changed')
    fixture=json.loads(Path('crates/sonium-fem/tests/fixtures/tr3_reference_source.json').read_text())
    ids={c['element'] for c in fixture['controls'] if c['element'] is not None}
    rows=[list(map(float,line.split())) for line in trace.read_text().splitlines()]
    if len(ids)!=24 or len(rows)!=72 or any(len(r)!=len(COLUMNS) or not all(map(math.isfinite,r)) for r in rows):raise ValueError('Incomplete timestep observations')
    for cycle in [0,1,2]:
        selected=[r for r in rows if r[1]==cycle]
        if len(selected)!=24 or {r[0] for r in selected}!=ids:raise ValueError('Timestep triangle/cycle coverage changed')
    for r in rows:
        for name,value in EXPECTED.items():
            if r[COLUMNS.index(name)]!=value:raise ValueError(f'Unsupported original timestep control {name}')
        if any(r[COLUMNS.index(name)]<=0 for name in ['characteristic_length','sound_speed','a11','g','area']):raise ValueError('Invalid observed material/geometry')
    doc=dict(full_case_qualified=False,scope='72 actual C3DT3 entry observations across24 original triangles and3 startup cycles; all185 decoded original-engine history values and5 times preserved exactly.',
             controls=EXPECTED,columns=COLUMNS,records=rows,original_engine_sha256=ENGINE,
             observed_engine_sha256=b['meta']['exe_sha256']['engine'],
             artifacts=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [original,instrumented,trace]])
    output.write_text(json.dumps(doc,indent=2)+'\n');print('72 original TR3 timestep records;185 source history values unchanged')
    return doc


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['original','instrumented','trace','engine','output']:p.add_argument(name,type=Path)
    a=p.parse_args();audit(a.original,a.instrumented,a.trace,a.engine,a.output)
