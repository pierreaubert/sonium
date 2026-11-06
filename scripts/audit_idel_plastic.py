"""Retain original IDEL active plastic-work and point-width controls."""
import argparse
import gzip
import json
import math
from pathlib import Path
from audit_idel_material import PIN,CASE,sha,controls


def audit(root, baseline, output):
    rel = Path('miniqa')/(CASE+'.json')
    paths = [r/'output'/rel for r in (root, baseline)]
    observed, original = [json.loads(p.read_text()) for p in paths]
    for d in (observed, original):
        if d['case'] != CASE or d['meta']['engine_commit'] != PIN \
                or d['meta']['normal_termination'] is not True or d['meta']['decimation'] is not None \
                or len(d['channels']) != 71 or d['time'][0] != 0 or d['time'][-1] < .0499:
            raise ValueError('Complete original IDEL source trajectory required')
    if any(observed[k] != original[k] for k in ('time', 'cycle', 'channels')) \
            or observed['meta']['deck_sha256'] != original['meta']['deck_sha256']:
        raise ValueError('Observer changed the original source trajectory')
    if original['meta']['exe_sha256']['engine'] != '9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df':
        raise ValueError('Unpinned original engine')
    launch = json.loads((root/'launch.json').read_text())
    work = next((root/'scratch').iterdir())
    for name, digest in launch['input_sha256'].items():
        if sha(work/name) != digest:
            raise ValueError('Executed physical input changed')
    if launch['input_sha256']['IDEL8_0000.rad'] != '09b44c301de00a7af48368e8331393a1e21cfebd3b5edec575d1082208784c48':
        raise ValueError('Original starter changed')
    original_engine = Path('crates/sonium-qa/decks/idel_original/IDEL8_0001.rad').read_bytes()
    dense_engine = original_engine.replace(b'0.000098', b'0.00001')
    if (work/'IDEL8_0001.rad').read_bytes() != dense_engine:
        raise ValueError('Original END0.05/controller changed beyond output cadence')
    for role, name in dict(engine='engine_linux64_gf', starter='starter_linux64_gf', th_to_csv='th_to_csv_linux64_gf').items():
        if sha(root/'exec'/name) != launch['executable_sha256'][name] \
                or observed['meta']['exe_sha256'][role] != launch['executable_sha256'][name]:
            raise ValueError('Observer executable changed')
    prep = json.loads((root/'prepare.json').read_text())
    if prep['commit'] != PIN or sha(root/'cmain3.instrumented.F') != prep['instrumented_sha256'] \
            or sha(root/'cmain3.before.F') != prep['compatibility']['build_source_sha256']:
        raise ValueError('Observer source identity changed')
    ids=set();active=False
    for line in (work/'IDEL8_0000.rad').read_text().splitlines():
        line=line.strip()
        if line.startswith('/'):active=line in ('/SHELL/2','/SH3N/2')
        elif active and line and not line.startswith(('#','$')):ids.add(int(line.split()[0]))
    trace=work/'miniqa_idel_plastic.txt'
    rows=[list(map(float,line.split())) for line in trace.read_text().splitlines()]
    cycles=sorted(set([0,1,2,*range(100,1301,100),*range(150,201)]))
    material=controls([r for r in rows if r[0]<=4],ids,cycles)
    ledgers={};widths={}
    for r in rows:
        tag=int(r[0])
        if tag not in (5,6,7):continue
        if not all(map(math.isfinite,r)) or len(r)!=(7 if tag==7 else 6):
            raise ValueError('Invalid plastic work observation')
        key=int(r[1]),int(r[3]),tag
        if tag in (5,6):
            if key in ledgers or r[5]!=1 or r[4]<0:raise ValueError('Invalid/duplicate plastic ledger')
            ledgers[key]=r[4]
        else:
            point=int(r[4]);key=key[:2]+(point,)
            if key in widths or point not in (1,2,3) or r[5:]!=[{1:.25,2:.5,3:.25}[point],3.]:
                raise ValueError('Original plastic integration width changed')
            widths[key]=r[5]*r[6]
    if len(ledgers)!=2*len(material) or len(widths)!=3*len(material):raise ValueError('Incomplete plastic ledgers/points')
    active=0;result=[];yielding=[]
    for c in material:
        key=c['cycle'],c['element']
        old,new=ledgers[key+(5,)],ledgers[key+(6,)]
        if new<old:raise ValueError('Decreasing source plastic work')
        active+=new>old
        if new>old:yielding.append(c)
        result.append(dict(cycle=c['cycle'],element=c['element'],area=c['area'],thickness=c['thickness'],old=c['old']['points'],new=c['new']['points'],previous_work=old,work=new,widths=[widths[key+(i,)] for i in (1,2,3)]))
    if active==0:raise ValueError('No active plastic work controls')
    result=dict(commit=PIN,full_case_qualified=False,physical_work_certified=False,source_history_values_unchanged=92726,controls=result,yielding_sections=yielding,active_controls=active,source_trace_sha256=sha(trace),launch=launch,prepare=prep,original_source_sha256=sha(paths[1]),observed_source_sha256=sha(paths[0]),scope='All358 original shells at66 actual source epochs, including active plastic loading. Actual three-point integration widths and before/after plastic ledgers. Constitutive/operator controls only, not native trajectory/work qualification.')
    output.write_bytes(gzip.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','baseline','output'):p.add_argument(n,type=Path)
    a=p.parse_args();d=audit(a.root,a.baseline,a.output);print(len(d['controls']),'plastic controls,',d['active_controls'],'active,92726 source values unchanged')
