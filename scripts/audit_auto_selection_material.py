"""Retain original evolving QEPH section controls after complete source-history checks."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from audit_auto_selection_runtime import canonical, PIN, REFERENCE, STARTER, ENGINE, STARTER_EXE, CONVERTER_EXE

CYCLES=[0,1,2,100,1000,4000,10000,30000,49000]
FLAGS=[1.,1.,23.,2.,5.,1.,0.,0.,0.,0.015000000000000003]
PARAMETERS=[0.,1.,2.,0.,270.,350.,.59,1e20,1e20,0.,1.,0.,1e20,1.]


def physical_shells():
    active=False;result=set()
    for line in (REFERENCE.parent/'original_starter.rad').read_text().splitlines():
        line=line.strip()
        if not line or line.startswith(('#','$')):continue
        if line.startswith('/'):
            active=line.startswith('/SHELL/');continue
        if active:
            values=[int(v) for v in line.split()]
            if len(values)!=6 or values[-1]!=0 or values[0] in result:raise ValueError('Changed original shell topology')
            result.add(values[0])
    if len(result)!=322:raise ValueError('Incomplete original shell topology')
    return result


def controls(rows):
    elements=physical_shells();records={};parameters=0
    for r in rows:
        if len(r)<4 or not all(map(math.isfinite,r)) or any(int(v)!=v for v in r[:4]):raise ValueError('Invalid material record')
        tag,cycle,offset,element=map(int,r[:4])
        if cycle not in CYCLES or not 1<=offset<=322 or element not in elements:raise ValueError('Changed original material scope')
        if tag==4:
            if cycle!=0 or r[4:]!=PARAMETERS:raise ValueError('Changed original material parameters')
            parameters+=1;continue
        if tag not in [0,1,2,3] or len(r)!={0:46,1:27,2:11,3:11}[tag]:raise ValueError('Truncated material record')
        point=int(r[4]) if tag in [2,3] else 0
        if tag in [2,3] and (r[4]!=point or not 1<=point<=5):raise ValueError('Invalid material point')
        key=cycle,element,tag,point
        if key in records:raise ValueError('Duplicate original material record')
        records[key]=r
    if parameters!=3 or len(records)!=len(CYCLES)*322*12:raise ValueError('Incomplete material point coverage')
    result=[]
    order={int(r[2]):int(r[3]) for r in rows if r[0]==0 and r[1]==0}
    if set(order)!=set(range(1,323)) or set(order.values())!=elements:raise ValueError('Changed original element order')
    for cycle in CYCLES:
        for offset,element in sorted(order.items()):
            a,b=[records[cycle,element,tag,0] for tag in [0,1]]
            old=[records[cycle,element,2,p] for p in range(1,6)];new=[records[cycle,element,3,p] for p in range(1,6)]
            if a[4:14]!=FLAGS or a[26]!=1. or b[11]!=1. or b[24]!=1. or any(r[2]!=offset for r in [a,b,*old,*new]):raise ValueError('Changed original shell/material controls')
            if a[16]!=a[17] or min(a[15:18]+[b[4]])<=0 or a[14]<0:raise ValueError('Invalid evolving section geometry')
            if any(r[10]<0 for r in old+new) or any(b[10]<a[10] for a,b in zip(old,new)):raise ValueError('Invalid original plastic history')
            point=lambda rows:[dict(stress=r[5:10],plastic=r[10]) for r in rows]
            state=lambda points,thickness,force,moment,energy:dict(points=points,thickness=thickness,force=force,moment=moment,energy=energy)
            result.append(dict(cycle=cycle,element=element,
                increment=dict(area=a[15],thickness=a[16],membrane=a[18:21],shear=[a[22],a[21]],curvature=a[23:26],dt=a[14]),
                old=state(point(old),a[17],a[38:43],a[43:46],a[36:38]),
                new=state(point(new),b[4],b[13:18],b[18:21],b[21:23]),yield_stress=b[23],plastic_factor=b[25:27]))
    return result


def audit(root,output):
    source=root/'output/miniqa/AMS/auto_element_selection.json';doc=json.loads(source.read_text());meta=doc['meta']
    original=json.loads(gzip.decompress(REFERENCE.read_bytes()));exe=hashlib.sha256((root/'exec/engine_linux64_gf').read_bytes()).hexdigest()
    if (doc['case']!='AMS/auto_element_selection' or not meta['normal_termination'] or meta['engine_commit']!=PIN
            or meta['np']!=1 or meta['threads']!=1 or meta['deck_sha256']!=dict(starter=STARTER,engine=ENGINE)
            or meta['exe_sha256']!=dict(starter=STARTER_EXE,engine=exe,th_to_csv=CONVERTER_EXE)
            or len(canonical(doc))!=176 or canonical(doc)!=canonical(original) or doc['time']!=original['time']):raise ValueError('Observer changed original source identity or trajectory')
    path=next((root/'scratch').rglob('miniqa_boxbeam_material.txt'))
    rows=[[float(v) for v in line.split()] for line in path.read_text().splitlines()]
    result=dict(case=doc['case'],commit=PIN,full_case_qualified=False,physical_work_certified=False,
        source_history_values_unchanged=26400,controls=controls(rows),source_engine_sha256=exe,
        source_prepare=json.loads((root/'prepare/prepare.json').read_text()),source_trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_history_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        scope='All322 original QEPH shells, five points and9 force epochs through49000; complete source trajectory unchanged. Checkpoint states and strains are material operator controls, not production trajectory inputs.')
    output.write_bytes(gzip.compress(json.dumps(result,separators=(',',':')).encode(),mtime=0))
    print(f'{len(result["controls"])} original evolving five-point material controls,26400 source values unchanged')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args();audit(a.root,a.output)
