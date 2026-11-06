"""Retain original R4EVEC3 controls after verifying full source history equality."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from audit_auto_selection_runtime import canonical, PIN, REFERENCE, STARTER, ENGINE, STARTER_EXE, CONVERTER_EXE


def retain(root):
    doc=json.loads((root/'output/miniqa/AMS/auto_element_selection.json').read_text())
    reference=json.loads(gzip.decompress(REFERENCE.read_bytes()));meta=doc['meta']
    exe=hashlib.sha256((root/'exec/engine_linux64_gf').read_bytes()).hexdigest()
    if (doc['case']!='AMS/auto_element_selection' or not meta['normal_termination']
            or meta['engine_commit']!=PIN or meta['threads']!=1 or meta['np']!=1
            or meta['deck_sha256']!=dict(starter=STARTER,engine=ENGINE)
            or meta['exe_sha256']!=dict(starter=STARTER_EXE,engine=exe,th_to_csv=CONVERTER_EXE)
            or doc['time']!=reference['time'] or canonical(doc)!=canonical(reference)):
        raise ValueError('Changed original source identity, termination or trajectory')
    raw=next((root/'scratch').glob('oc_harvest*'))/'miniqa_auto_spring_frame.txt'
    rows=[[float(v) for v in line.split()] for line in raw.read_text().splitlines()]
    if len(rows)!=371 or any(len(r)!=56 or not all(map(math.isfinite,r)) for r in rows):
        raise ValueError('Missing or invalid original frame observations')
    controls=[]
    for r in rows:
        if r[4:6]!=[0.,2612.]:raise ValueError('Changed finite-displacement or precision branch')
        controls.append(dict(cycle=int(r[0]),time=r[1],element=int(r[3]),
            increment=dict(previous_y=r[6:9],previous_error=r[9:12],nodes=[r[12:15],r[15:18]],
                           velocity=[r[18:21],r[21:24]],angular=[r[24:27],r[27:30]],dt=r[2]),
            new=dict(y=r[30:33],error=r[33:36],full=[r[36:39],r[39:42],r[42:45]],
                     half=[r[45:48],r[48:51],r[51:54]],length=r[54],half_length=r[55])))
    expected=[(c,e) for c in [0,1,2,3]+list(range(1000,50000,1000)) for e in range(339,346)]
    if [(c['cycle'],c['element']) for c in controls]!=expected:raise ValueError('Changed force epoch or element coverage')
    fixture=dict(case=doc['case'],commit=PIN,full_case_qualified=False,physical_work_certified=False,
        source_history_values_unchanged=26400,source_channels_unchanged=176,controls=controls,
        source_provenance=json.loads((root/'prepare/prepare.json').read_text()),engine_sha256=exe,
        scope='Original frame transport operator controls, not response inputs for a native trajectory.')
    out=REFERENCE.parent/'spring_frame_runtime_source.json.gz'
    out.write_bytes(gzip.compress(json.dumps(fixture,separators=(',',':')).encode(),mtime=0))
    print(json.dumps(dict(fixture=str(out),sha256=hashlib.sha256(out.read_bytes()).hexdigest(),controls=371,preserved_values=26400),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);retain(p.parse_args().root)
