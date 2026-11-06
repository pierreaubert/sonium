"""Audit original TYPE11 topology and independently scatter complete contact epochs."""
import argparse
from collections import defaultdict,deque
import gzip
import hashlib
import json
import math
from pathlib import Path


def audit(scratch,baseline,output):
    rel='miniqa/LOIS/LEAK_MAT/run2_LAW19_quads.json'
    a=json.loads((scratch/'output'/rel).read_text());b=json.loads((baseline/rel).read_text())
    if a['time']!=b['time'] or a['channels']!=b['channels'] or not a['meta']['normal_termination'] or not b['meta']['normal_termination']:
        raise ValueError('Observation run changed original complete history')
    if a['meta']['engine_commit']!='33e685176cccf0c539a3ce07aa2096985a284e2a':raise ValueError('Unexpected source identity')
    provenance=[]
    def rows(name,widths):
        paths=list((scratch/'scratch').rglob(name))
        if len(paths)!=1:raise ValueError('Missing/ambiguous '+name)
        raw=paths[0].read_bytes();result=[list(map(float,l.split())) for l in raw.decode().splitlines()]
        if any(len(r) not in widths or not all(map(math.isfinite,r)) for r in result):raise ValueError('Malformed '+name)
        provenance.append(dict(path=name,sha256=hashlib.sha256(raw).hexdigest()))
        return result
    topology=rows('miniqa_i11_edges.txt',{21});mesh=rows('miniqa_i11_mesh.txt',{12});trace=rows('miniqa_i11_controls.txt',{42,56})
    if len(topology)!=2424:raise ValueError('Incomplete original edge buffers')
    sides=[[],[]];node_map={};initial={}
    for r in topology:
        if r[2]!=0. or r[4:8]!=[1212.,0.,5.,0.]:raise ValueError('Unexpected edge startup flags/time')
        stage=int(r[0]);index=int(r[3]);ids=list(map(int,r[10:12]))
        if stage not in [0,1] or index!=len(sides[stage])+1 or ids[0]>=ids[1]:raise ValueError('Invalid edge identity/orientation')
        sides[stage].append(dict(nodes=ids,stiffness=r[20]))
        for internal,global_id,point,mass in [(int(r[8]),ids[0],r[12:15],r[18]),(int(r[9]),ids[1],r[15:18],r[19])]:
            if internal in node_map and node_map[internal]!=global_id:raise ValueError('Inconsistent original node identity')
            node_map[internal]=global_id
            value=dict(position=point,mass=mass)
            if global_id in initial and initial[global_id]!=value:raise ValueError('Inconsistent original nodal data')
            initial[global_id]=value
    if sides[0]!=sides[1] or len(initial)!=602 or len(set(node_map.values()))!=602:raise ValueError('Incomplete/nonidentical source edge groups')
    if sides[0]!=sorted(sides[0],key=lambda e:(e['nodes'][1],e['nodes'][0])):raise ValueError('Unexpected original LINEDGE order')
    state=defaultdict(dict);times={};dt={}
    for r in mesh:
        epoch=int(r[0]);internal=int(r[3]);global_id=int(r[4])
        if node_map[internal]!=global_id or global_id in state[epoch] or r[11]!=initial[global_id]['mass']:raise ValueError('Invalid full-mesh contact state')
        if epoch in times and (times[epoch]!=r[1] or dt[epoch]!=r[2]):raise ValueError('Inconsistent source epoch')
        times[epoch]=r[1];dt[epoch]=r[2];state[epoch][global_id]=dict(position=r[5:8],velocity=r[8:11],mass=r[11])
    if set(state)!={0,1,2} or any(len(s)!=602 for s in state.values()):raise ValueError('Incomplete three original contact mesh states')
    pending=defaultdict(deque);pairs=defaultdict(list)
    for r in trace:
        if r[11:13]!=[0.,0.] or r[40:42]!=[.05,0.]:raise ValueError('Unexpected TYPE11 force controls')
        key=tuple(r[1:4]+r[7:15])
        if r[0]==0:pending[key].append(r)
        elif r[0]==1:
            if not pending[key]:raise ValueError('Missing source pair input')
            pairs[int(r[1])].append((pending[key].popleft(),r))
        else:raise ValueError('Unknown pair trace phase')
    if any(pending.values()) or sorted(pairs)!=[119,120,121]:raise ValueError('Incomplete original first-contact epochs')
    epochs=[]
    for epoch,cycle in enumerate(sorted(pairs)):
        loads={id:dict(force=[0.]*6,stiffness=0.) for id in initial};members=[]
        for before,after in pairs[cycle]:
            if before[4]!=dt[epoch]:raise ValueError('Source force interval differs from mesh epoch')
            sec=int(before[13])-1;main=int(before[14])-1
            expected=sides[0][sec]['nodes']+sides[1][main]['nodes'];actual=[node_map[int(n)] for n in before[7:11]]
            if expected!=actual or set(expected[:2])&set(expected[2:]):raise ValueError('Invalid shared-node pair or edge identity')
            if expected[2]<expected[0]:raise ValueError('Wrong original IAUTO orientation')
            members.append([sec,main])
            for slot,id in enumerate(actual):
                for axis in range(3):loads[id]['force'][axis]+=after[44+3*slot+axis]
                # The force observer runs before I11FOR3's STIF=TWO*STIF.
                # K1..K4 and the nodal bound use the subsequently doubled value.
                loads[id]['stiffness']+=2.*after[16]*abs(after[20+slot])
        if len({tuple(p) for p in members})!=len(members):raise ValueError('Duplicate original contact pair')
        epochs.append(dict(cycle=cycle,time=times[epoch],completed_dt=dt[epoch],nodes=state[epoch],loads=loads,pairs=sorted(members)))
    doc=dict(commit=a['meta']['engine_commit'],full_case_qualified=False,physical_work_certified=False,history_values_unchanged=len(a['time'])*len(a['channels']),initial_nodes=initial,edges=sides[0],epochs=epochs,source_traces=provenance,nodal_stiffness_stage='I11FOR3 STIF=TWO*STIF after force observer, before K1..K4',scope='All1212 original oriented edges and602 nodal mass/position fields;independent scatter of every accepted source TYPE11 pair in three full-mesh contact epochs. No full native trajectory qualification.')
    with gzip.open(output,'wt') as f:json.dump(doc,f,separators=(',',':'),allow_nan=False)
    print('original edges',len(sides[0]),'nodes',len(initial),'accepted pairs',[len(e['pairs']) for e in epochs],'unchanged values',doc['history_values_unchanged'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['scratch','baseline','output']:p.add_argument(name,type=Path)
    a=p.parse_args();audit(a.scratch,a.baseline,a.output)
