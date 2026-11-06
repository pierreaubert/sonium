"""Admit original LAW58 combined quad force callers after unchanged-startup audits."""
import argparse
import gzip
import json
from pathlib import Path

from audit_fabric58_numerical_controls import retain as retain_numerical, rows, sha


def retain(root, baseline, material_fixture, output):
    audit_path=root/'numerical_audit.json.gz'
    audit=retain_numerical(root,baseline,material_fixture,audit_path)
    traces=list((root/'scratch').glob('*/miniqa_fabric58_quad_runtime.txt'))
    if len(traces)!=1:raise ValueError('Exactly one combined quad runtime trace required')
    work=traces[0].parent
    raw=[[float(v) for v in line.split()] for line in traces[0].read_text().splitlines()]
    if len(raw)!=588*6*2:raise ValueError('Incomplete combined quad runtime epochs')
    import math
    pairs={}
    allowed={(c['element'],c['cycle']) for c in audit['controls']}
    for r in raw:
        if len(r)!=(78 if r[0]==0. else 107) or not all(map(math.isfinite,r)):
            raise ValueError('Invalid active combined quad runtime record')
        key=(int(r[1]),int(r[2]))
        if r[0] not in [0.,1.] or r[1]!=key[0] or r[2]!=key[1] or key not in allowed:
            raise ValueError('Changed combined quad runtime identity')
        entry=pairs.setdefault(key,{})
        if int(r[0]) in entry:raise ValueError('Duplicate combined quad runtime epoch')
        entry[int(r[0])]=r
    if set(pairs)!=allowed or any(set(p)!={0,1} for p in pairs.values()):
        raise ValueError('Missing combined quad runtime pair')
    cdt={}
    for r in rows(work/'miniqa_fabric58_cdt.txt',6,588*6):
        key=(int(r[0]),int(r[1]))
        if r[0]!=key[0] or r[1]!=key[1] or key not in allowed or key in cdt:
            raise ValueError('Duplicate or changed actual timestep epoch')
        cdt[key]=r
    material=json.loads(material_fixture.read_text());points={c['element']:c for c in material['controls']}
    controls=[]
    for element in sorted({k[0] for k in allowed}):
        steps=[]
        volume=pairs[(element,0)][0][7]
        for cycle in range(6):
            before,after=pairs[(element,cycle)][0],pairs[(element,cycle)][1]
            if before[1:45]!=after[1:45] or before[7]!=before[5]*before[6] or before[8]!=before[7]:
                raise ValueError('Observer changed force inputs or current shell volume')
            m=points[element]['steps'][cycle]
            if before[3]!=m['dt'] or before[4]!=m['density'] or before[6]!=m['area'] \
                    or after[78]!=m['sound_speed']:
                raise ValueError('Material-to-combined-quad association changed')
            t=cdt[(element,cycle)]
            if [t[2],t[4],t[5]] != [after[80],after[81],after[82]]:
                raise ValueError('CDT-to-force stability association changed')
            steps.append(dict(cycle=cycle,time=m['time'],dt=before[3],
                              corners=[before[i:i+3] for i in range(9,21,3)],
                              velocity=[before[i:i+3] for i in range(21,33,3)],
                              angular=[before[i:i+3] for i in range(33,45,3)],
                              before=before,after=after,element_dt=t[3]))
        controls.append(dict(element=element,initial_volume=volume,steps=steps))
    p=root/'cdt';d=json.loads((p/'prepare.json').read_text())
    if d['commit']!=audit['commit'] or sha(p/'instrumented.F')!=d['source_sha256'] \
            or sha(p/'before.F')!=d['compatibility']['build_source_sha256']:
        raise ValueError('Actual timestep observer provenance changed')
    result=dict(commit=audit['commit'],full_case_qualified=False,physical_work_certified=False,
                scope='All588 original LAW58 quads at six actual startup force epochs. Prescribed source positions/velocities/dt/time are operator inputs; material/yarn/strain/hourglass histories must advance natively from independent mesh/reference initialization. No independent nodal trajectory, gas/contact or full END40 qualification.',
                numerical_audit=dict(path=str(audit_path),sha256=sha(audit_path)),
                source_provenance=audit['source_provenance']+[d],input_sha256=audit['input_sha256'],
                executable_sha256=audit['executable_sha256'],unchanged_history_values=222,
                trace_sha256=dict(quad=sha(traces[0]),cdt=sha(work/'miniqa_fabric58_cdt.txt')),
                controls=controls)
    output.write_bytes(gzip.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['root','baseline','material_fixture','output']:p.add_argument(n,type=Path)
    a=p.parse_args();d=retain(a.root,a.baseline,a.material_fixture,a.output)
    print(f'{len(d["controls"])} complete six-epoch quad histories retained; no case qualification')
