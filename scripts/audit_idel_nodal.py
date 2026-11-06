"""Admit unchanged original IDEL nodal observations for diagnostic kernel replay."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from diagnose_idel_histories import CASE, PIN, STARTER, ENGINE, EXE, sha


def admit(root, baseline, stem):
    rel = Path('output/miniqa')/(CASE+'.json')
    a, b = [json.loads((r/rel).read_text()) for r in (root, baseline)]
    for d in [a, b]:
        m=d['meta']
        if d['case']!=CASE or m['engine_commit']!=PIN or m['normal_termination'] is not True \
                or m['decimation'] is not None or m['engine_decks']!=['IDEL8_0001.rad'] \
                or m['deck_sha256']['starter']!=STARTER or len(d['channels'])!=71 \
                or d['time'][0]!=0. or d['time'][-1]<.0499:
            raise ValueError('Complete pinned original source scope required')
    if b['meta']['exe_sha256']['engine']!=EXE or any(a[k]!=b[k] for k in ['time','cycle','channels']):
        raise ValueError('Observer changed original source histories')
    launch=json.loads((root/'launch.json').read_text())
    prep=json.loads((root/'prepare.json').read_text())
    work=next((root/'scratch').iterdir())
    for name,digest in launch['input_sha256'].items():
        if sha(work/name)!=digest:raise ValueError('Executed physical input changed')
    original=Path('crates/sonium-qa/decks/idel_original/IDEL8_0001.rad')
    if sha(original)!=ENGINE or (work/original.name).read_bytes()!=original.read_bytes().replace(b'0.000098',b'0.00001'):
        raise ValueError('Original engine changed beyond output cadence')
    if sha(work/'IDEL8_0000.rad')!=STARTER:raise ValueError('Original starter changed')
    for role,name in dict(engine='engine_linux64_gf',starter='starter_linux64_gf',th_to_csv='th_to_csv_linux64_gf').items():
        if sha(root/'exec'/name)!=launch['executable_sha256'][name] or a['meta']['exe_sha256'][role]!=launch['executable_sha256'][name]:
            raise ValueError('Observer executable identity changed')
    if prep['commit']!=PIN or prep['compatibility']['executable_payload_identical'] is not True \
            or prep['before_sha256']!=prep['compatibility']['build_source_sha256'] \
            or sha(root/(stem+'.before.F'))!=prep['before_sha256'] \
            or sha(root/(stem+'.instrumented.F'))!=prep['instrumented_sha256']:
        raise ValueError('Observer source identity changed')
    return work,dict(case=CASE,commit=PIN,full_case_qualified=False,physical_work_certified=False,
        source_history_values_unchanged=len(a['time'])*len(a['channels']),launch=launch,prepare=prep,
        original_history_sha256=sha(baseline/rel),observed_history_sha256=sha(root/rel))


def rows(path):
    result=[]
    with path.open() as stream:
        for line in stream:
            r=list(map(float,line.split()))
            if len(r)!=23 or not all(map(math.isfinite,r)) or r[0]!=int(r[0]) or r[5]!=int(r[5]):
                raise ValueError('Malformed source nodal record')
            result.append(r)
    if len(result)!=101*450 or len({(r[0],r[5]) for r in result})!=len(result):
        raise ValueError('All consecutive original nodal epochs required')
    ids={r[5] for r in result if r[0]==0}
    if len(ids)!=450 or any({r[5] for r in result if r[0]==c}!=ids for c in range(101)):
        raise ValueError('Original node coverage changed')
    return result


def audit(root,baseline,output):
    work,d=admit(root,baseline,'resol')
    trace=work/'miniqa_idel_nodal.txt'
    d.update(rows=rows(trace),source_trace_sha256=sha(trace),
        scope='Observation-only all450 nodes at101 consecutive original force epochs. Replay consumes source motion and cannot qualify native dynamics.')
    data=gzip.compress(json.dumps(d,separators=(',',':'),allow_nan=False).encode(),mtime=0)
    if output.exists() and output.read_bytes()!=data:raise ValueError('Refusing to replace different admitted evidence')
    output.write_bytes(data)
    print(len(d['rows']),'nodal observations; all92726 original source values unchanged')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['root','baseline','output']:p.add_argument(name,type=Path)
    a=p.parse_args();audit(a.root,a.baseline,a.output)
