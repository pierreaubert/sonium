"""Retain full-trajectory-preserving original SPR_BEAM runtime controls."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from audit_auto_selection_runtime import canonical, PIN, REFERENCE, STARTER, ENGINE


def state(v):
    return dict(active=v[0],energy=v[1],displacement=v[2:8],force=v[8:14],
                elastic_force=v[14:20],plastic=v[20:26],negative_plastic=v[26:32],
                work=v[32:38],criterion=v[38],reference=v[39:42])


def retain(root):
    doc=json.loads((root/'output/miniqa/AMS/auto_element_selection.json').read_text())
    reference=json.loads(gzip.decompress(REFERENCE.read_bytes()))
    meta=doc['meta']
    exe=hashlib.sha256((root/'exec/engine_linux64_gf').read_bytes()).hexdigest()
    if (doc['case'] != 'AMS/auto_element_selection' or not meta['normal_termination']
            or meta['engine_commit'] != PIN or meta['threads'] != 1 or meta['np'] != 1
            or meta['deck_sha256'] != dict(starter=STARTER,engine=ENGINE)
            or meta['exe_sha256']['engine'] != exe
            or doc['time'] != reference['time'] or canonical(doc) != canonical(reference)):
        raise ValueError('Changed original identity, termination or full source trajectory')
    raw=next((root/'scratch').glob('oc_harvest*'))
    rows=[[float(v) for v in line.split()] for line in (raw/'miniqa_auto_springs.txt').read_text().splitlines()]
    if len(rows) != 371 or any(len(r)!=122 or not all(map(math.isfinite,r)) for r in rows):
        raise ValueError('Incomplete original spring observations')
    controls=[]
    for row in rows:
        cycle,time,dt,element,ismdisp,version=row[:6]
        if ismdisp!=0 or version!=2612 or element not in range(339,346):
            raise ValueError('Unexpected original spring kinematic branch')
        old,new=state(row[6:48]),state(row[48:90]);v=row[90:]
        controls.append(dict(cycle=int(cycle),time=time,element=int(element),old=old,new=new,
                             increment=dict(half_frame=[v[9:12],v[12:15],v[15:18]],
                                            angular=[v[18:21],v[21:24]],velocity=[v[24:27],v[27:30]],
                                            length=v[30],half_length=v[31],dt=dt)))
    expected=[(c,e) for c in [0,1,2,3]+list(range(1000,50000,1000)) for e in range(339,346)]
    if [(c['cycle'],c['element']) for c in controls] != expected:
        raise ValueError('Missing spring or force epoch')
    properties=[[float(v) for v in line.split()] for line in (raw/'miniqa_auto_spring_properties.txt').read_text().splitlines()]
    if len(properties)!=7 or any(len(r)!=315 or not all(map(math.isfinite,r)) for r in properties):
        raise ValueError('Missing processed spring properties')
    if any(r[1:]!=properties[0][1:] for r in properties):
        raise ValueError('Unexpected heterogeneous original spring property')
    g=properties[0]
    if [g[i] for i in [3,10,15,19,23,27,65,66,79,93,95]] != [1e5,5e5,5e5,5e6,5e6,5e6,.5,.5,0.,0.,0.]:
        raise ValueError('Changed original physical law or failure policy')
    result=dict(case=doc['case'],commit=PIN,full_case_qualified=False,physical_work_certified=False,
                source_history_values_unchanged=26400,source_channels_unchanged=176,
                observed_ruptures=sum(c['new']['active']<c['old']['active'] for c in controls),
                scope='One-step R4DEF3 observations from the unchanged full source run; checkpoint states are operator controls, not native trajectory inputs.',
                source_provenance=json.loads((root/'prepare/prepare.json').read_text()),
                engine_sha256=exe,history_sha256=hashlib.sha256((root/'output/miniqa/AMS/auto_element_selection.json').read_bytes()).hexdigest(),
                controls=controls,processed_properties=properties)
    out=REFERENCE.parent/'spring_runtime_source.json.gz'
    out.write_bytes(gzip.compress(json.dumps(result,separators=(',',':')).encode(),mtime=0))
    print(json.dumps(dict(fixture=str(out),sha256=hashlib.sha256(out.read_bytes()).hexdigest(),controls=len(controls),source_values_preserved=26400,observed_ruptures=result['observed_ruptures']),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    retain(parser.parse_args().root)
