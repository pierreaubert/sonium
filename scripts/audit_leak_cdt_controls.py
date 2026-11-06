"""Audit actual ordinary-quad CDT3 mode, returned timestep/stiffness and source fidelity."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from audit_leak_triangle_startup import ENGINE, STARTER

COLUMNS=['stage','element','cycle','nodadt','idt1sh','idtmins','idtmin3','g_dt','jsms','factor','dtmin3','length','sound_speed','viscosity_factor','area_ratio','young','volume','volume0','off','offg','stiffness','rotation_stiffness','dt']
EXPECTED=dict(nodadt=0,idt1sh=0,idtmins=0,idtmin3=2,g_dt=1,jsms=0,factor=0.8999999761581421,dtmin3=0,area_ratio=1,young=.38/(1-.35*.35),off=1,offg=2)


def audit(original,instrumented,trace,engine,output):
    a=json.loads(original.read_text());b=json.loads(instrumented.read_text())
    if a['meta']['exe_sha256']['engine']!=ENGINE:raise ValueError('Original engine changed')
    if b['meta']['exe_sha256']['engine']!=hashlib.sha256(engine.read_bytes()).hexdigest():raise ValueError('Observed engine changed')
    for doc in [a,b]:
        if not doc['meta']['normal_termination'] or doc['meta']['deck_sha256']['starter']!=STARTER:raise ValueError('Original input/termination changed')
    if a['meta']['deck_sha256']!=b['meta']['deck_sha256'] or a['time']!=b['time'] or a['channels']!=b['channels']:raise ValueError('Instrumentation changed source histories/inputs')
    if len(a['time'])!=5 or len(a['channels'])!=37:raise ValueError('Source history coverage changed')
    body=gzip.decompress(trace.read_bytes()).decode() if trace.suffix=='.gz' else trace.read_text()
    rows=[list(map(float,line.split())) for line in body.splitlines()]
    fixture=json.loads(Path('crates/sonium-fem/tests/fixtures/fabric_mass_selected_source.json').read_text())
    ids={c['element'] for c in fixture['controls'] if len(c['reference'])==4}
    if len(ids)!=588 or len(rows)!=3528 or any(len(r)!=23 or not all(map(math.isfinite,r)) for r in rows):raise ValueError('Incomplete CDT observations')
    for stage in [0,1]:
        for cycle in [0,1,2]:
            selected=[r for r in rows if r[0]==stage and r[2]==cycle]
            if len(selected)!=588 or {r[1] for r in selected}!=ids:raise ValueError('CDT stage/cycle/element coverage changed')
    for row in rows:
        for key,value in EXPECTED.items():
            if row[COLUMNS.index(key)]!=value:raise ValueError(f'Unsupported original CDT control {key}')
    grouped={(r[0],r[1],r[2]):r for r in rows};worst=0.
    for row in rows:
        if row[0]!=0:continue
        result=grouped[(1.,row[1],row[2])]
        length=row[11]*row[13]/math.sqrt(row[14]);dt=row[9]*length/row[12]
        stiffness=.5*row[16]*row[15]/max(length*length,1e-20);stiffness=.81*stiffness*row[18]
        for x,y in [(result[11],length),(result[22],dt),(result[20],stiffness),(result[21],0.)]:
            error=abs(x-y)/max(1.,abs(y));worst=max(worst,error)
            if not math.isfinite(error) or error>1e-12:raise ValueError('Observed CDT return differs from selected branch')
    report=dict(full_case_qualified=False,physical_work_certified=False,scope='3528 actual CDT3 input/output records over588 quads and3 startup cycles. Selected returned timestep/stiffness audited;185 original-engine history values and5times unchanged.',controls=EXPECTED,columns=COLUMNS,records=rows,worst_scaled_return_error=worst,original_engine_sha256=ENGINE,observed_engine_sha256=b['meta']['exe_sha256']['engine'],artifacts=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [original,instrumented,trace]])
    output.write_text(json.dumps(report,indent=2)+'\n');print('3528 actual CDT3 records;returned limits checked;185 source history values unchanged');return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['original','instrumented','trace','engine','output']:p.add_argument(name,type=Path)
    a=p.parse_args();audit(a.original,a.instrumented,a.trace,a.engine,a.output)
