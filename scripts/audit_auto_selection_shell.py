"""Retain complete original CZFORC3 element-composition controls."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from audit_auto_selection_runtime import canonical,PIN,REFERENCE,STARTER,ENGINE,STARTER_EXE,CONVERTER_EXE
from audit_auto_selection_material import CYCLES,physical_shells


def controls(rows,material,stabilization):
    elements=physical_shells();records={}
    for r in rows:
        if len(r)<3 or not all(map(math.isfinite,r)) or any(int(v)!=v for v in r[:3]):raise ValueError('Invalid shell observation')
        tag,cycle,element=map(int,r[:3])
        if tag not in [0,1,2,3] or cycle not in CYCLES or element not in elements or len(r)!={0:72,1:54,2:10,3:10}[tag]:raise ValueError('Changed original shell observation scope')
        point=int(r[3]) if tag in [2,3] else 0
        if tag in [2,3] and (point!=r[3] or not 1<=point<=5):raise ValueError('Invalid original material point')
        key=cycle,element,tag,point
        if key in records:raise ValueError('Duplicate original shell record')
        records[key]=r
    if len(records)!=len(CYCLES)*322*12:raise ValueError('Missing complete original shell controls')
    mats={(c['cycle'],c['element']):c for c in material['controls']}
    hgs={(c['cycle'],c['element']):c for c in stabilization['controls']}
    result=[];changed_material=0;changed_hourglass=0
    for cycle in CYCLES:
        for element in sorted(elements):
            a,b=[records[cycle,element,t,0][3:] for t in [0,1]]
            if a[37:45]!=[23.,2.,1.,1.,0.,0.,5.,0.] or a[36]<0.:raise ValueError('Changed original complete QEPH branch')
            points=lambda tag:[dict(stress=records[cycle,element,tag,p][4:9],plastic=records[cycle,element,tag,p][9]) for p in range(1,6)]
            old=dict(points=points(2),thickness=a[45],force=a[46:51],moment=a[51:54],energy=a[54:56])
            new=dict(points=points(3),thickness=b[24],force=b[25:30],moment=b[30:33],energy=b[33:35])
            if old!=mats[cycle,element]['old']:changed_material+=1
            if a[56:68]!=hgs[cycle,element]['old']['stress']:changed_hourglass+=1
            if (new['points']!=mats[cycle,element]['new']['points'] or new['force']!=mats[cycle,element]['new']['force']
                or new['moment']!=mats[cycle,element]['new']['moment'] or new['thickness']!=mats[cycle,element]['new']['thickness']
                or b[35:47]!=hgs[cycle,element]['new']['stress']):raise ValueError('Independent source operator observations disagree')
            dt=a[36];m=mats[cycle,element]['increment']
            rates=([v/dt if dt else 0. for v in m['membrane']]
                  +[m['shear'][1]/dt if dt else 0.,m['shear'][0]/dt if dt else 0.]
                  +[v/dt if dt else 0. for v in m['curvature']]+hgs[cycle,element]['increment']['rate'])
            result.append(dict(cycle=cycle,element=element,
                increment=dict(corners=[a[i:i+3] for i in range(0,12,3)],velocity=a[12:36],dt=dt),
                old=dict(section=old,stabilization=dict(stress=a[56:68],internal_work=[0.,0.],damping_work=0.),plastic_work=a[68]),
                new=dict(section=new,hourglass=b[35:47],plastic_work=b[50],yield_stress=b[47],plastic_factor=b[48:50]),
                force=b[:24],rates=rates,area=m['area']))
    return result,changed_material,changed_hourglass


def audit(root,output):
    source=root/'output/miniqa/AMS/auto_element_selection.json';doc=json.loads(source.read_text());meta=doc['meta']
    original=json.loads(gzip.decompress(REFERENCE.read_bytes()));exe=hashlib.sha256((root/'exec/engine_linux64_gf').read_bytes()).hexdigest()
    if (doc['case']!='AMS/auto_element_selection' or not meta['normal_termination'] or meta['engine_commit']!=PIN or meta['threads']!=1 or meta['np']!=1
        or meta['deck_sha256']!=dict(starter=STARTER,engine=ENGINE) or meta['exe_sha256']!=dict(starter=STARTER_EXE,engine=exe,th_to_csv=CONVERTER_EXE)
        or canonical(doc)!=canonical(original) or doc['time']!=original['time']):raise ValueError('Observer changed original source identity or full trajectory')
    path=next((root/'scratch').rglob('miniqa_auto_shell.txt'));rows=[[float(v) for v in line.split()] for line in path.read_text().splitlines()]
    prerequisites=[REFERENCE.parent/name for name in ['material_runtime_source.json.gz','stabilization_runtime_source.json.gz']]
    material,stabilization=[json.loads(gzip.decompress(p.read_bytes())) for p in prerequisites]
    if any(d['commit']!=PIN or d['source_history_values_unchanged']!=26400 for d in [material,stabilization]):raise ValueError('Missing original component proofs')
    cases,changed_material,changed_hourglass=controls(rows,material,stabilization)
    fixture=dict(case=doc['case'],commit=PIN,full_case_qualified=False,physical_work_certified=False,source_history_values_unchanged=26400,
        controls=cases,entry_material_changed_by_geometry=changed_material,entry_hourglass_changed_by_geometry=changed_hourglass,
        source_trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_engine_sha256=exe,
        source_prepare=json.loads((root/'prepare/prepare.json').read_text()),prerequisite_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in prerequisites},
        scope='Complete CZFORC3 element operator on all322 physical shells at9 actual force epochs. Checkpoint states are validation inputs only; virgin native coupled evolution remains separate.')
    output.write_bytes(gzip.compress(json.dumps(fixture,separators=(',',':')).encode(),mtime=0))
    print(json.dumps(dict(controls=len(cases),preserved_source_values=26400,entry_material_changed_by_geometry=changed_material,entry_hourglass_changed_by_geometry=changed_hourglass),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args();audit(a.root,a.output)
