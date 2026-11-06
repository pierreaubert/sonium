"""Retain observation-only LAW58 quad operators on the original adaptive trajectory."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

COMMIT = '33e685176cccf0c539a3ce07aa2096985a284e2a'
CASE = 'LOIS/LEAK_MAT/run2_LAW58_quads'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def retain(root, baseline, output, selected_elements=None, cycle_count=6):
    if (type(cycle_count) is not int or not 1 <= cycle_count <= 512
            or (selected_elements is None and cycle_count != 6)):
        raise ValueError('Six full startup epochs or a bounded explicit diagnostic subset required')
    if selected_elements is not None and (not selected_elements
            or len(set(selected_elements)) != len(selected_elements)
            or any(type(e) is not int or e <= 0 for e in selected_elements)):
        raise ValueError('Unique positive diagnostic element IDs required')
    relative = Path('miniqa') / (CASE + '.json')
    observed_path, original_path = root/'output'/relative, baseline/'output'/relative
    observed, original = [json.loads(p.read_text()) for p in (observed_path, original_path)]
    launch = json.loads((root/'launch.json').read_text())
    for data in (observed, original):
        if data['case'] != CASE or data['meta']['normal_termination'] is not True \
                or data['meta']['engine_commit'] != COMMIT or data['meta']['decimation'] is not None \
                or len(data['channels']) != 37 or data['time'][0] != 0 or data['time'][-1] < 39.98:
            raise ValueError('Complete pinned original adaptive source trajectory required')
    if any(observed[k] != original[k] for k in ('channels', 'time', 'cycle')) \
            or observed['meta']['deck_sha256'] != original['meta']['deck_sha256']:
        raise ValueError('Observer changed the physical trajectory or deck')
    if original['meta']['exe_sha256']['engine'] != '9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df':
        raise ValueError('Original source engine identity changed')
    for key, name in dict(engine='engine_linux64_gf', starter='starter_linux64_gf', th_to_csv='th_to_csv_linux64_gf').items():
        if sha(root/'exec'/name) != launch['executable_sha256'][name] \
                or observed['meta']['exe_sha256'][key] != launch['executable_sha256'][name]:
            raise ValueError('Observation executable changed')
    traces = list((root/'scratch').glob('*/miniqa_fabric58_quad_runtime.txt'))
    if len(traces) != 1:
        raise ValueError('One runtime trace required')
    work = traces[0].parent
    if any(sha(work/name) != digest for name, digest in launch['input_sha256'].items()):
        raise ValueError('Executed input changed')
    provenance = []
    for name in ('cforc', 'mhvis', 'cdt'):
        p = root/name
        record = json.loads((p/'prepare.json').read_text())
        if record['commit'] != COMMIT or sha(p/'instrumented.F') != record['source_sha256'] \
                or sha(p/'before.F') != record['compatibility']['build_source_sha256']:
            raise ValueError('Observer source provenance changed')
        provenance.append(record)
    if provenance[0]['runtime_trace'].get('hourglass_work_source') != 'EANI(NFT+NUMELS+I), updated by MHVIS3':
        raise ValueError('Legacy observer read the wrong hourglass-work offset')
    pairs = {}
    for line in traces[0].read_text().splitlines():
        r = list(map(float, line.split()))
        if len(r) != (78 if r[0] == 0 else 107) or not all(map(math.isfinite, r)):
            raise ValueError('Invalid combined quad row')
        phase, element, cycle = map(int, r[:3])
        if [phase, element, cycle] != r[:3] or phase not in (0, 1) or cycle not in range(cycle_count) or (selected_elements is not None and element not in selected_elements):
            raise ValueError('Invalid quad epoch')
        pair = pairs.setdefault((element, cycle), {})
        if phase in pair:
            raise ValueError('Duplicate quad epoch')
        pair[phase] = r
    expected_elements = set(selected_elements) if selected_elements is not None else {k[0] for k in pairs}
    if (len(expected_elements) != (588 if selected_elements is None else len(selected_elements))
            or set(pairs) != {(e, c) for e in expected_elements for c in range(cycle_count)}
            or any(set(p) != {0, 1} for p in pairs.values())):
        raise ValueError('Incomplete quad force epochs')
    cdt = {}
    for line in (work/'miniqa_fabric58_cdt.txt').read_text().splitlines():
        r = list(map(float, line.split()))
        key = tuple(map(int, r[:2]))
        if len(r) != 6 or list(key) != r[:2] or key in cdt or not all(map(math.isfinite, r)):
            raise ValueError('Invalid actual element timestep')
        cdt[key] = r
    if cdt.keys() != pairs.keys():
        raise ValueError('Missing timestep controls')
    steps_dt = {}
    for (_, cycle), pair in pairs.items():
        dt = pair[0][3]
        if dt != steps_dt.setdefault(cycle, dt):
            raise ValueError('Unexpected element subcycling')
    times = {0: 0.}
    for cycle in range(1, cycle_count):
        times[cycle] = times[cycle-1] + steps_dt[cycle]
    controls = []
    for element in sorted({k[0] for k in pairs}):
        steps = []
        for cycle in range(cycle_count):
            before, after = pairs[(element, cycle)][0], pairs[(element, cycle)][1]
            t = cdt[(element, cycle)]
            if before[1:45] != after[1:45] or before[7] != before[5]*before[6] \
                    or [t[2], t[4], t[5]] != [after[80], after[81], after[82]]:
                raise ValueError('Force/timestep association changed')
            steps.append(dict(cycle=cycle, time=times[cycle], dt=before[3],
                              corners=[before[i:i+3] for i in range(9, 21, 3)],
                              velocity=[before[i:i+3] for i in range(21, 33, 3)],
                              angular=[before[i:i+3] for i in range(33, 45, 3)],
                              before=before, after=after, element_dt=t[3]))
        controls.append(dict(element=element, initial_volume=pairs[(element, 0)][0][7], steps=steps))
    result = dict(commit=COMMIT, full_case_qualified=False, physical_work_certified=False,
                  scope='All588 quads over six original adaptive startup epochs. Prescribed operator inputs only; native material, strain and hourglass histories remain independent. No nodal trajectory qualification.',
                  unchanged_history_values=len(observed['time'])*37,
                  original_reference=dict(path=str(original_path), sha256=sha(original_path)),
                  observed_reference=dict(path=str(observed_path), sha256=sha(observed_path)),
                  source_provenance=provenance, launch=launch,
                  trace_sha256={p.name:sha(p) for p in (traces[0], work/'miniqa_fabric58_cdt.txt')},
                  controls=controls)
    if selected_elements is not None:
        result.update(diagnostic_subset=True, selected_elements=sorted(selected_elements),
                      cycle_count=cycle_count,
                      scope=f'Original selected LAW58 quads at {cycle_count} contiguous adaptive epochs; '
                            'prescribed operator inputs with independently evolved native material, strain '
                            'and hourglass histories. No nodal trajectory or case qualification.')
    output.write_bytes(gzip.compress(json.dumps(result, separators=(',', ':'), allow_nan=False).encode(), mtime=0))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'baseline', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--elements', nargs='+', type=int)
    parser.add_argument('--cycles', type=int, default=6)
    args = parser.parse_args()
    data = retain(args.root, args.baseline, args.output, args.elements, args.cycles)
    print(f'{len(data["controls"])} adaptive quad operator histories retained; no qualification')
