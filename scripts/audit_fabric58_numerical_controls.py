"""Admit original LAW58 shell controls after complete unchanged-startup audits."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from probe_opencourant_fabric58_runtime import validate_physical_launch
from probe_opencourant_fabric_reference import COMMIT
from probe_opencourant_qbat_velocity import constant_provenance

CASE = 'LOIS/LEAK_MAT/run2_LAW58_quads'
ORIGINAL_EXES = dict(engine='9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df',
                     starter='122c09311ecf6155fb998cd980d4c478c01734fdd1d4287e6f7a817b62e39db8',
                     th_to_csv='704d647331ae4befd329d18b991d644f2af930abd117c5d204c23925f75fc8db')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path, width, count, unused=()):
    result = [[float(v) for v in line.split()] for line in path.read_text().splitlines()]
    if len(result) != count or any(len(r) != width or not all(math.isfinite(v) for i,v in enumerate(r) if i not in unused) for r in result):
        raise ValueError('Incomplete or nonfinite shell control trace')
    # ISMSTR4 never reads or initializes the frozen-reference SMSTR storage.
    # Retain its raw bytes only in the trace; exclude all six inactive slots
    # from the semantic control record, whether their contents happen to be finite.
    for r in result:
        for i in unused:r[i]=None
    return result


def retain(root, baseline, material_fixture, output):
    launch = json.loads((root/'launch.json').read_text())
    validate_physical_launch(launch)
    rel = Path('miniqa')/(CASE+'.json')
    observed = json.loads((root/'output'/rel).read_text())
    original = json.loads((baseline/rel).read_text())
    for d in [observed, original]:
        if d.get('case') != CASE or d['meta'].get('normal_termination') is not True \
                or d['meta'].get('engine_commit') != COMMIT or d['meta'].get('decimation') is not None:
            raise ValueError('Incomplete original physical startup')
        if d['meta'].get('deck_sha256') != dict(starter=launch['input_sha256']['RBPLI_0000.rad'],
                                               engine=launch['input_sha256']['RBPLI_0001.rad']):
            raise ValueError('Executed deck hash differs from physical launch')
    if original['meta'].get('exe_sha256') != ORIGINAL_EXES:
        raise ValueError('Original baseline executables changed')
    if observed['channels'] != original['channels'] or observed['time'] != original['time'] \
            or len(observed['channels']) != 37 or len(observed['time']) != 6:
        raise ValueError('Observer changed the complete original histories')
    names = dict(engine='engine_linux64_gf',starter='starter_linux64_gf',th_to_csv='th_to_csv_linux64_gf')
    for key, name in names.items():
        if observed['meta']['exe_sha256'][key] != sha(root/'exec'/name) \
                or launch['executable_sha256'][name] != sha(root/'exec'/name):
            raise ValueError('Observer executable identity changed')
    traces = list((root/'scratch').glob('*/miniqa_cforc_controls.txt'))
    if len(traces) != 1:
        raise ValueError('Exactly one shell controls trace required')
    work = traces[0].parent
    if {n:sha(work/n) for n in launch['input_sha256']} != launch['input_sha256']:
        raise ValueError('Executed physical inputs changed')
    cforc = rows(traces[0],49,588*6*2,range(34,40))
    mhvis = rows(work/'miniqa_mhvis_controls.txt',26,588*6)
    material = json.loads(material_fixture.read_text())
    if material.get('commit') != COMMIT or material.get('qualified') is not False:
        raise ValueError('Unrelated material observation fixture')
    points = {c['element']:c for c in material['controls']}
    inputs = json.loads(Path('crates/sonium-fem/tests/fixtures/fabric58_reference_inputs.json').read_text())
    ids = {q['element'] for q in inputs['quads']}
    if len(ids) != 588:
        raise ValueError('Original quad topology changed')
    seen = set()
    before = {}
    post = []
    for r in cforc:
        phase, element, cycle = r[:3]
        if phase not in [0.,1.] or element not in ids or cycle not in range(6) \
                or (phase,element,cycle) in seen:
            raise ValueError('Changed or duplicate original shell epoch')
        seen.add((phase,element,cycle))
        expected = {3:1.,4:4.,5:4.,6:0.,7:2.,8:8e-7,9:0.,10:.19,11:.38,
                    13:0.,14:.075,15:.3,17:1.,18:1.,19:1.,20:.01,21:.01,22:.01}
        if any(not math.isclose(r[i],v,rel_tol=1e-14,abs_tol=1e-14) for i,v in expected.items()):
            raise ValueError('LAW58 CFORC scope/controls changed')
        if phase == 0.:before[(element,cycle)]=r
        if phase == 1.:
            s = points[int(element)]['steps'][int(cycle)]
            if r[12] != s['sound_speed'] or r[16] != s['area']:
                raise ValueError('Material-to-shell caller observations disagree')
            post.append(r)
    records = []
    # The observer is run with one engine thread. Both routine loops traverse
    # the same shell groups; sound/area/epoch equality checks their association.
    for c, h in zip(post,mhvis,strict=True):
        if h[4] != c[2] or h[21] != c[12] or h[22] != c[16]:
            raise ValueError('Hourglass-to-shell epoch association changed')
        expected = {5:4.,6:4.,7:110.,8:.5,9:.5,10:0.,11:0.,12:0.,13:0.,14:8e-7,
                    15:.01,16:.01,17:1.,18:0. if c[2]==0 else 1e-5,19:.38,20:0.,25:.3}
        if any(not math.isclose(h[i],v,rel_tol=1e-14,abs_tol=1e-14) for i,v in expected.items()):
            raise ValueError('LAW58 MHVIS scope/controls changed')
        records.append(dict(element=int(c[1]),cycle=int(c[2]),before=before[(c[1],c[2])],after=c,mhvis=h))
    provenance = []
    for name in ['cforc','mhvis']:
        p = root/name
        d = json.loads((p/'prepare.json').read_text())
        if d['commit'] != COMMIT or d['material'] != 58 or sha(p/'instrumented.F') != d['source_sha256'] \
                or sha(p/'before.F') != d['compatibility']['build_source_sha256']:
            raise ValueError('Source observation provenance changed')
        provenance.append(d)
    result = dict(commit=COMMIT,full_case_qualified=False,physical_work_certified=False,
                  scope='Actual original LAW58 CFORC3/MHVIS3 controls over all588 quads and six startup epochs. Unchanged37-channel startup history. No full END40 or conservation claim.',
                  unchanged_history_values=222,source_provenance=provenance,
                  inactive_fields='CFORC six SMSTR slots are unused/uninitialized in ISMSTR4; semantic records mask them with null. Raw trace bytes remain hashed and retained.',
                  source_material_fixture=dict(path=str(material_fixture),sha256=sha(material_fixture)),
                  input_sha256=launch['input_sha256'],executable_sha256=launch['executable_sha256'],
                  trace_sha256=dict(cforc=sha(traces[0]),mhvis=sha(work/'miniqa_mhvis_controls.txt')),
                  controls=records)
    output.write_bytes(gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['root','baseline','material_fixture','output']:p.add_argument(n,type=Path)
    a=p.parse_args();d=retain(a.root,a.baseline,a.material_fixture,a.output)
    print(f'{len(d["controls"])} actual LAW58 shell epochs retained; no case qualification')
