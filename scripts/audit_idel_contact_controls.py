"""Retain actual processed IDEL TYPE7 friction and startup controls."""
import argparse
import gzip
import json
import math
from pathlib import Path
from audit_idel_material import PIN, CASE, sha


def audit(root, baseline, output):
    rel = Path('output/miniqa')/(CASE+'.json')
    observed, original = [json.loads((p/rel).read_text()) for p in (root, baseline)]
    for d in (observed, original):
        if d['case'] != CASE or d['meta']['engine_commit'] != PIN or not d['meta']['normal_termination'] \
                or d['meta']['decimation'] is not None or len(d['channels']) != 71 \
                or len(d['time']) != 1306 or d['time'][0] != 0 or d['time'][-1] < .0499:
            raise ValueError('Incomplete original IDEL source trajectory')
    if any(observed[k] != original[k] for k in ('time', 'cycle', 'channels')) \
            or observed['meta']['deck_sha256'] != original['meta']['deck_sha256']:
        raise ValueError('Observer changed original histories or inputs')
    if original['meta']['exe_sha256']['engine'] != '9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df':
        raise ValueError('Unpinned source engine')
    launch = json.loads((root/'launch.json').read_text())
    work = next((root/'scratch').iterdir())
    for name, digest in launch['input_sha256'].items():
        if sha(work/name) != digest:
            raise ValueError('Executed physical input changed')
    if launch['input_sha256']['IDEL8_0000.rad'] != '09b44c301de00a7af48368e8331393a1e21cfebd3b5edec575d1082208784c48':
        raise ValueError('Original physical starter changed')
    engine = Path('crates/sonium-qa/decks/idel_original/IDEL8_0001.rad').read_bytes()
    if (work/'IDEL8_0001.rad').read_bytes() != engine.replace(b'0.000098', b'0.00001'):
        raise ValueError('Original engine controls changed beyond output cadence')
    for role, name in dict(engine='engine_linux64_gf',starter='starter_linux64_gf',th_to_csv='th_to_csv_linux64_gf').items():
        if sha(root/'exec'/name) != launch['executable_sha256'][name] \
                or observed['meta']['exe_sha256'][role] != launch['executable_sha256'][name]:
            raise ValueError('Observed executable changed')
    prep = json.loads((root/'prepare.json').read_text())
    if prep['commit'] != PIN or len(prep['sources']) != 1:
        raise ValueError('Changed observation source scope')
    source = prep['sources'][0]
    if sha(root/'i7for3.instrumented.F') != source['instrumented_sha256'] or sha(root/'i7for3.before.F') != source['before_sha256']:
        raise ValueError('Changed observation source identity')
    trace=work/'miniqa_idel_i7_controls.txt'
    rows=[list(map(float,line.split())) for line in trace.read_text().splitlines()]
    if len(rows)!=164 or any(len(r)!=36 or not all(map(math.isfinite,r)) for r in rows):
        raise ValueError('Incomplete original contact observations')
    expected_epochs={(stage,cycle,interface) for stage in (0,1) for interface,cycles in ((1,(10,11,12)),(2,(8,9,10))) for cycle in cycles}
    if {tuple(r[:3]) for r in rows} != expected_epochs:
        raise ValueError('Changed first-contact epochs')
    for r in rows:
        if r[12:16] != [1,0,0,0] or r[16]!=1.5 or r[28:] != [0,0,0,0,0,.05,1,.1]:
            raise ValueError('Changed original processed friction/contact controls')
    result=dict(commit=PIN,full_case_qualified=False,physical_work_certified=False,
                source_history_values_unchanged=92726,records=rows,node_identity="Original physical deck node IDs mapped through source ITAB; supersedes prior internal-index observations.",launch=launch,prepare=prep,
                source_trace_sha256=sha(trace),original_source_sha256=sha(baseline/rel),observed_source_sha256=sha(root/rel),
                processed_controls=dict(inacti=1,ibag=0,ivis2=0,itied=0,gap=1.5,ifq=0,iform=0,iorthfric=0,ifric=0,mfrot=0,visc=.05,viscf=1,fric=.1),
                first_contact_cycles={'1':10,'2':8},
                columns=['stage','cycle','interface','block_size','dt1','dt2','dt12','secondary','main1','main2','main3','main4','inacti','ibag','ivis2','itied','gap','overlap','pair_stiffness','saved_penetration','nx_storage','ny_storage','nz_storage','weight1','weight2','weight3','weight4','normal_velocity','ifq','iform','iorthfric','ifric','mfrot','visc','viscf','fric'],
                scope='Actual original TYPE7 processed flags and geometry-stage controls for both interfaces over their first three active cycles; observation leaves the full source trajectory unchanged. No native search, friction trajectory or work certification.')
    output.write_bytes(gzip.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','baseline','output'):p.add_argument(name,type=Path)
    a=p.parse_args();d=audit(a.root,a.baseline,a.output);print(len(d['records']),'processed IDEL contact controls;92726 source values unchanged')
