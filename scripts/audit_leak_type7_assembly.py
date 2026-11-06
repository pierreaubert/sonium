"""Audit original TYPE7 surface topology, complete force epochs and unchanged histories."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path


def audit(scratch,baseline,existing,output):
    rel='miniqa/LOIS/LEAK_MAT/run2_LAW19_quads.json';a=json.loads((scratch/'output'/rel).read_text());b=json.loads((baseline/rel).read_text())
    if a['time']!=b['time'] or a['channels']!=b['channels'] or not a['meta']['normal_termination'] or a['meta']['engine_commit']!='33e685176cccf0c539a3ce07aa2096985a284e2a':raise ValueError('Changed/incomplete original source history')
    proofs=[]
    def raw(name):
        paths=list((scratch/'scratch').rglob(name))
        if len(paths)!=1:raise ValueError('Missing/ambiguous '+name)
        data=paths[0].read_bytes();proofs.append(dict(path=name,sha256=hashlib.sha256(data).hexdigest()));return data
    def rows(name,lengths):
        data=raw(name);result=[list(map(float,l.split())) for l in data.decode().splitlines()]
        if any(len(r) not in lengths or not all(map(math.isfinite,r)) for r in result):raise ValueError('Invalid '+name)
        return result
    base=json.load(gzip.open(existing/'type11_assembly_source.json.gz'))
    if raw('miniqa_i11_mesh.txt')!=gzip.open(existing/'contact_startup/miniqa_i11_mesh.txt.gz','rb').read():raise ValueError('Full-mesh force states changed')
    topology=rows('miniqa_i7_topology.txt',{7,15});forces=rows('miniqa_i7_forces.txt',{36})
    faces=[];secondary=[]
    for r in topology:
        if r[1:3]!=[0.,0.]:raise ValueError('TYPE7 topology was not captured at startup')
        if r[0]==0:
            if r[3]!=len(faces)+1 or r[4:10]!=[612.,602.,-5.,0.,0.,0.]:raise ValueError('Changed TYPE7 source startup flags')
            nodes=list(map(int,r[10:14]));faces.append(dict(nodes=nodes,triangle=nodes[2]==nodes[3],stiffness=r[14]))
        elif r[0]==1:
            if r[3]!=len(secondary)+1 or r[4]!=602. or r[6]!=1.:raise ValueError('Changed TYPE7 secondary flags')
            secondary.append(int(r[5]))
        else:raise ValueError('Unknown TYPE7 topology stage')
    if len(faces)!=612 or len(set(secondary))!=602 or len({tuple(f['nodes']) for f in faces})!=612:raise ValueError('Incomplete original TYPE7 topology')
    face_index={tuple(f['nodes']):i for i,f in enumerate(faces)};by_cycle=defaultdict(list)
    for r in forces:by_cycle[int(r[0])].append(r)
    if sorted(by_cycle)!=[119,120,121] or [len(by_cycle[c]) for c in [119,120,121]]!=[10,240,744]:raise ValueError('Incomplete first-contact force epochs')
    epochs=[]
    for e in base['epochs']:
        loads={id:dict(force=[0.]*6,stiffness=0.) for id in e['nodes']};members=[]
        for r in by_cycle[e['cycle']]:
            node=int(r[3]);ids=list(map(int,r[4:8]))
            if tuple(ids) not in face_index:raise ValueError('Unknown source TYPE7 face')
            face=face_index[tuple(ids)]
            if r[1]!=e['time'] or r[2]!=e['completed_dt'] or r[9]!=2. or node not in secondary or node in ids:raise ValueError('Invalid TYPE7 force-epoch pairing')
            if r[34]!=e['nodes'][str(node)]['mass']:raise ValueError('TYPE7 secondary mass differs from original nodal mass')
            members.append([node,face]);s=loads[str(node)]
            for axis in range(3):s['force'][axis]-=r[19+axis]
            s['stiffness']+=r[10]
            for slot,id in enumerate(ids):
                target=loads[str(id)]
                for axis in range(3):target['force'][axis]+=r[22+3*slot+axis]
                target['stiffness']+=r[10]*abs(r[12+slot])
        if len({tuple(p) for p in members})!=len(members):raise ValueError('Duplicate original TYPE7 pair')
        epochs.append(dict(cycle=e['cycle'],time=e['time'],completed_dt=e['completed_dt'],nodes=e['nodes'],loads=loads,pairs=sorted(members)))
    doc=dict(commit=a['meta']['engine_commit'],full_case_qualified=False,physical_work_certified=False,source_history_values_unchanged=len(a['time'])*len(a['channels']),faces=faces,secondaries=sorted(secondary),epochs=epochs,source_traces=proofs,scope='Original612 master faces,602 secondaries and full TYPE7 nodal force/stiffness scatter at cycles119-121;all captured mesh states and136382 complete history values unchanged. No full native trajectory qualification.')
    with gzip.open(output,'wt') as f:json.dump(doc,f,separators=(',',':'),allow_nan=False)
    print('TYPE7 faces',len(faces),'secondaries',len(secondary),'pairs',[len(e['pairs']) for e in epochs],'unchanged histories',doc['source_history_values_unchanged'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['scratch','baseline','existing','output']:p.add_argument(name,type=Path)
    a=p.parse_args();audit(a.scratch,a.baseline,a.existing,a.output)
