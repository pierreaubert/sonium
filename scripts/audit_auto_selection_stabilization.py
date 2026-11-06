"""Retain original QEPH stabilization and grouped damping-work controls."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path

from audit_auto_selection_runtime import canonical, PIN, REFERENCE, STARTER, ENGINE, STARTER_EXE, CONVERTER_EXE
from audit_auto_selection_material import CYCLES, physical_shells


def nodal(state):
    vf=state[14:26];vm=state[26:34];result=[0.]*24
    for node,pair,sign in [(0,0,1),(2,0,-1),(1,1,1),(3,1,-1)]:
        for d in range(3):result[6*node+d]=sign*vf[3*pair+d]+vf[3*(pair+2)+d]
        for d in range(2):result[6*node+3+d]=sign*vm[2*pair+d]+vm[2*(pair+2)+d]
    return result


def controls(rows,material):
    expected=physical_shells();seen=set();result=[];groups=[];cursor=0
    material={(c['cycle'],c['element']):c for c in material['controls']}
    while cursor<len(rows):
        before=[];after=[]
        while cursor<len(rows) and rows[cursor][0]==0:before.append(rows[cursor]);cursor+=1
        while cursor<len(rows) and rows[cursor][0]==1:after.append(rows[cursor]);cursor+=1
        if len(before) not in [66,128] or len(before)!=len(after):raise ValueError('Incomplete source stabilization group')
        start=len(result);parts={}
        for a,b in zip(before,after):
            if len(a)!=83 or len(b)!=39 or not all(map(math.isfinite,a+b)) or a[1:4]!=b[1:4]:raise ValueError('Invalid stabilization observation')
            cycle,element,part=map(int,a[1:4]);key=cycle,element
            if a[1:4]!=[cycle,element,part] or cycle not in CYCLES or element not in expected or key in seen:raise ValueError('Changed original stabilization coverage')
            seen.add(key);v=a[4:48];old=a[48:];new=b[4:]
            if v[21:23]!=[1.,1.] or v[27:30]!=[5.,23.,0.] or v[1]<=0 or v[15]<=0 or v[0]<0:raise ValueError('Changed original QEPH branch')
            m=material[key]
            if (v[36:41]!=m['new']['force'] or v[41:44]!=m['new']['moment']
                or v[20]!=m['yield_stress'] or v[25:27]!=m['plastic_factor'] or v[1]!=m['increment']['thickness']):raise ValueError('Material and stabilization force epochs disagree')
            mx,my=v[10],v[12];x13,x24,y13,y24,z=v[4:9]
            local=[[mx+x13,my+y13,z],[-mx+x24,-my+y24,-z],[mx-x13,my-y13,z],[-mx-x24,-my-y24,-z]]
            parameters=dict(thickness=v[1],a11=v[16],a12=v[17],shear=v[18],density=v[23],damping=v[24])
            inc=dict(rate=v[30:36],dt=v[0],membrane=v[36:39],bending=v[41:44],yield_stress=v[20],plastic_factor=v[25:27],active=True)
            state=lambda raw:dict(stress=raw[:12],internal_work=raw[12:14],damping_work=0.)
            result.append(dict(cycle=cycle,element=element,part=part,local=local,parameters=parameters,
                increment=inc,old=state(old),new=state(new),old_nodal=nodal(old),new_nodal=nodal(new),
                source_geometry=dict(area=v[15],mx23=v[9],mx34=v[11],my23=v[13],my34=v[14])))
            pair=[old[34],new[34]]
            if part in parts and parts[part]!=pair:raise ValueError('Inconsistent grouped damping ledger')
            parts[part]=pair
        groups.append(dict(start=start,end=len(result),parts=[dict(part=k,before=v[0],after=v[1]) for k,v in sorted(parts.items())]))
    if len(seen)!=322*len(CYCLES) or len(groups)!=27 or any({e for c,e in seen if c==cycle}!=expected for cycle in CYCLES):raise ValueError('Missing original shell stabilization epoch')
    return result,groups


def audit(root,output):
    source=root/'output/miniqa/AMS/auto_element_selection.json';doc=json.loads(source.read_text());meta=doc['meta']
    original=json.loads(gzip.decompress(REFERENCE.read_bytes()));exe=hashlib.sha256((root/'exec/engine_linux64_gf').read_bytes()).hexdigest()
    if (doc['case']!='AMS/auto_element_selection' or not meta['normal_termination'] or meta['engine_commit']!=PIN or meta['threads']!=1 or meta['np']!=1
        or meta['deck_sha256']!=dict(starter=STARTER,engine=ENGINE) or meta['exe_sha256']!=dict(starter=STARTER_EXE,engine=exe,th_to_csv=CONVERTER_EXE)
        or canonical(doc)!=canonical(original) or doc['time']!=original['time']):raise ValueError('Observer changed full source identity or trajectory')
    path=next((root/'scratch').rglob('miniqa_auto_stabilization.txt'));rows=[[float(v) for v in line.split()] for line in path.read_text().splitlines()]
    mat_path=REFERENCE.parent/'material_runtime_source.json.gz';mat=json.loads(gzip.decompress(mat_path.read_bytes()))
    if mat['commit']!=PIN or mat['source_history_values_unchanged']!=26400:raise ValueError('Missing original material observation proof')
    cases,groups=controls(rows,mat)
    fixture=dict(case=doc['case'],commit=PIN,full_case_qualified=False,physical_work_certified=False,
        source_history_values_unchanged=26400,controls=cases,groups=groups,
        source_trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_engine_sha256=exe,
        material_fixture_sha256=hashlib.sha256(mat_path.read_bytes()).hexdigest(),source_prepare=json.loads((root/'prepare/prepare.json').read_text()),
        scope='Actual original CZFINTN1 at all322 shells and9 force epochs. Checkpoint histories/rates validate the operator only; no native trajectory is driven by these responses.')
    output.write_bytes(gzip.compress(json.dumps(fixture,separators=(',',':')).encode(),mtime=0))
    print(f'{len(cases)} original stabilization controls and{len(groups)} damping-ledger groups;26400 source values unchanged')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args();audit(a.root,a.output)
