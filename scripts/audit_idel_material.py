"""Retain original IDEL three-point shell material controls with unchanged full histories."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

PIN = '33e685176cccf0c539a3ce07aa2096985a284e2a'
CASE = 'INTERF/INT_7/idel7=2'
CYCLES = [0, 1, 2, *range(100, 1301, 100)]
FLAGS = [0., 0., 2., 2., 3., 1., 0., 0., 0., 0.]
MATERIAL = [0., 1., 2., 0., .1, .2, 1., 1e31, 1e31, 0., 1., 0., 1e20, 1.]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def controls(rows, ids, cycles=None):
    if cycles is None:cycles=CYCLES
    records = {}; parameters = 0
    for r in rows:
        if len(r) < 4 or not all(map(math.isfinite, r)) or any(int(v) != v for v in r[:4]):
            raise ValueError('Invalid material record')
        tag, cycle, offset, element = map(int, r[:4])
        if cycle not in cycles or element not in ids or not 1 <= offset <= 358:
            raise ValueError('Changed original material identity')
        if tag == 4:
            if cycle != 0 or r[4:] != MATERIAL:
                raise ValueError('Original processed LAW2 parameters changed')
            parameters += 1
            continue
        if tag not in (0, 1, 2, 3) or len(r) != {0:46, 1:23, 2:11, 3:11}[tag]:
            raise ValueError('Truncated material state')
        point = int(r[4]) if tag in (2, 3) else 0
        if tag in (2, 3) and (point != r[4] or point not in (1, 2, 3)):
            raise ValueError('Changed NPT3 layer identity')
        key = cycle, element, tag, point
        if key in records:
            raise ValueError('Duplicate material epoch')
        records[key] = r
    if parameters == 0 or len(records) != len(cycles)*358*8:
        raise ValueError('Incomplete original material controls')
    result = []
    for cycle in cycles:
        for element in sorted(ids):
            a, b = [records[cycle, element, tag, 0] for tag in (0, 1)]
            if a[4:14] != FLAGS or a[26] != 1 or b[11] != 1 or a[16] != 3 \
                    or a[27] != 3e-10 or a[29] != .35:
                raise ValueError('Original section/material flags changed')
            old = [records[cycle, element, 2, i] for i in (1, 2, 3)]
            new = [records[cycle, element, 3, i] for i in (1, 2, 3)]
            if any(r[2] != a[2] for r in (b, *old, *new)) or any(r[10] < 0 for r in (*old, *new)):
                raise ValueError('Invalid material association or plastic history')
            def state(points, thickness, force, moment, energy):
                return dict(points=[dict(stress=r[5:10], plastic=r[10]) for r in points],
                            thickness=thickness, force=force, moment=moment, energy=energy)
            result.append(dict(cycle=cycle, element=element, area=a[15], thickness=a[16],
                               membrane=a[18:21], shear=[a[22], a[21]], curvature=a[23:26],
                               old=state(old, a[17], a[38:43], a[43:46], a[36:38]),
                               new=state(new, b[4], b[13:18], b[18:21], b[21:23])))
    return result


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
    ids = set(); active = False
    for line in (work/'IDEL8_0000.rad').read_text().splitlines():
        line = line.strip()
        if line.startswith('/'):
            active = line in ('/SHELL/2', '/SH3N/2')
        elif active and line and not line.startswith(('#', '$')):
            ids.add(int(line.split()[0]))
    if len(ids) != 358:
        raise ValueError('Original shell coverage changed')
    path = work/'miniqa_boxbeam_material.txt'
    rows = [list(map(float, line.split())) for line in path.read_text().splitlines()]
    result = dict(commit=PIN, full_case_qualified=False, physical_work_certified=False,
                  source_history_values_unchanged=len(observed['time'])*71,
                  controls=controls(rows, ids), launch=launch, prepare=prep,
                  source_trace_sha256=sha(path), original_source_sha256=sha(paths[1]),
                  observed_source_sha256=sha(paths[0]),
                  scope='All350 quads and8 triangles, NPT3/IPLA0/ITHK0 at sixteen actual original source epochs including plastic loading. Prescribed constitutive inputs only; full independent native nodal/rigid/contact integration and qualification remain required.')
    output.write_bytes(gzip.compress(json.dumps(result, separators=(',', ':'), allow_nan=False).encode(), mtime=0))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'baseline', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    data = audit(args.root, args.baseline, args.output)
    print(len(data['controls']), 'original NPT3 section controls retained')
