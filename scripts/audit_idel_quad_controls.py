"""Retain actual IDEL quad dispatch, masking inactive isotropic direction storage."""
import argparse
import gzip
import json
import math
from pathlib import Path
from audit_idel_material import PIN, CASE, sha
from audit_leak_cforc_controls import COLUMNS


def controls(rows, ids):
    if len(ids) != 350 or len(rows) != 2800 or any(len(r) != 49 for r in rows):
        raise ValueError('Incomplete quad caller controls')
    for stage in (0,1):
        for cycle in (0,1,2,100):
            selected = [r for r in rows if r[0] == stage and r[2] == cycle]
            if len(selected) != 350 or {r[1] for r in selected} != ids:
                raise ValueError('Incomplete/duplicate quad epochs')
    expected = dict(npt=3,ihbe=2,ismstr=2,ishfram=0,irep=0,density=3e-10,poisson=.35,
                    g=10/(2*(1+.35)),a11=10/(1-.35**2),sound_speed=(10/3e-10)**.5,
                    shear_factor=5/6,material_damping=0,thickness=3,area_ratio=1,off=1,offg=1,hm=.5,hf=.5,hr=.5)
    for r in rows:
        # IREP0 never reads DIR_A. Raw storage can contain uninitialized values;
        # preserve raw trace digest while excluding those slots from semantics.
        r[32:34] = [None,None]
        if any(v is not None and not math.isfinite(v) for v in r):
            raise ValueError('Nonfinite active quad state')
        for name, value in expected.items():
            actual = r[COLUMNS.index(name)]
            if abs(actual-value) > 3e-15*max(abs(value),1e-30):
                raise ValueError('Changed processed quad control '+name)
    return rows, expected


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
    if prep['commit'] != PIN or prep['material'] != 2 or sha(root/'instrumented.F') != prep['source_sha256'] \
            or sha(root/'before.F') != prep['compatibility']['build_source_sha256']:
        raise ValueError('Observation source identity changed')
    ids = set(); active = False
    for line in (work/'IDEL8_0000.rad').read_text().splitlines():
        line = line.strip()
        if line.startswith('/'):
            active = line == '/SHELL/2'
        elif active and line and not line.startswith(('#','$')):
            ids.add(int(line.split()[0]))
    trace = work/'miniqa_cforc_controls.txt'
    rows = [list(map(float,line.split())) for line in trace.read_text().splitlines()]
    rows, expected = controls(rows, ids)
    result = dict(commit=PIN,full_case_qualified=False,physical_work_certified=False,
                  scope='Actual original350 quads,4 epochs,2 material stages; all92726 full-history values unchanged. Runtime IHBE2 selects CHSTI3; stabilized CDEFO3/CFINT3 operators shared with IHBE3.',
                  controls=expected,columns=COLUMNS,records=rows,inactive_columns=['direction_x','direction_y'],
                  source_history_values_unchanged=92726,launch=launch,prepare=prep,
                  original_source_sha256=sha(baseline/rel),observed_source_sha256=sha(root/rel),trace_sha256=sha(trace))
    output.write_bytes(gzip.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','baseline','output'):p.add_argument(name,type=Path)
    a=p.parse_args();d=audit(a.root,a.baseline,a.output)
    print(len(d['records']),'original IDEL caller controls;92726 history values unchanged')
