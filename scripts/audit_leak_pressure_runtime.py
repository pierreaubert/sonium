"""Retain the active original PARITH/ON pressure observations without changing histories."""
import argparse
import gzip
import json
import math
from pathlib import Path
import subprocess

from audit_leak_nodal_startup import run_history
from decode_oc_time_precision import sha
from probe_leak_nodal_startup import PIN
from probe_opencourant_qbat_velocity import constant_provenance


def physical_faces(path):
    faces = {}
    arity = None
    for line in path.read_text().splitlines():
        if line.startswith('/'):
            arity = 4 if line.startswith('/SHELL/') else 3 if line.startswith('/SH3N/') else None
        elif arity and line.strip() and not line.startswith('#'):
            values = line.split()
            if len(values) >= arity + 1:
                key = tuple(map(int, values[1:arity + 1]))
                if key in faces:
                    raise ValueError('Ambiguous original physical pressure face')
                faces[key] = int(values[0])
    if len(faces) != 612:
        raise ValueError('Every original physical pressure face required')
    return faces


def retain(root, baseline, build, vendor, output):
    observed, work, run = run_history(root)
    original, nodal_work, prior = run_history(baseline)
    if observed['time'] != original['time'] or observed['channels'] != original['channels']:
        raise ValueError('Pressure observer changed a complete saved source history')
    proof = json.loads((root/'executable.json').read_text())
    source = build/proof['source']
    if (proof['commit'] != PIN or sha(source) != proof['before_sha256']
            or sha(root/'observer/before.F') != proof['before_sha256']
            or sha(root/'observer/instrumented.F') != proof['instrumented_sha256']
            or sha(root/'exec/engine_linux64_gf') != proof['engine_sha256']
            or (root/'exit-status').read_text().strip() != '0'):
        raise ValueError('Pressure observer provenance changed or source was not restored')
    pinned = subprocess.check_output(['git', '-C', str(vendor), 'show', f'{PIN}:{proof["source"]}'])
    constant_provenance(pinned, source.read_bytes())
    nodal_trace = nodal_work/'miniqa_leak_nodal_startup.txt'
    nodal = [list(map(float, line.split())) for line in nodal_trace.read_text().splitlines()]
    initial = [row for row in nodal if row[0] == 0 and row[1] == 0]
    node_ids = {index + 1: int(row[5]) for index, row in enumerate(initial)}
    if len(node_ids) != 602 or set(node_ids.values()) != set(range(1, 603)):
        raise ValueError('Complete original internal-to-external node map required')
    faces = physical_faces(work/'RBPLI_0000.rad')
    trace = work/'miniqa_pressure_order.txt'
    rows = [list(map(float, line.split())) for line in trace.read_text().splitlines()]
    if len(rows) != 1836 or any(len(r) != 20 or not all(map(math.isfinite, r)) for r in rows):
        raise ValueError('All three complete finite pressure epochs required')
    epochs = []
    for cycle in range(3):
        selected = [r for r in rows if r[0] == cycle]
        if len(selected) != 612 or [r[2] for r in selected] != list(range(1, 613)):
            raise ValueError('Complete ordered original pressure surfaces required')
        records = []
        for row in selected:
            if row[3] not in [3, 7] or row[15] != 1 or row[1] != selected[0][1]:
                raise ValueError('Original active PARITH/ON pressure branch changed')
            if row[11:15] != selected[0][11:15]:
                raise ValueError('Mixed uniform pressure data within a source epoch')
            count = 4 if row[3] == 3 else 3
            nodes = [node_ids[int(v)] for v in row[4:4 + count]]
            if any(v != int(v) or v <= 0 for v in row[16:16 + count]):
                raise ValueError('Positive integer original skyline addresses required')
            element = faces[tuple(nodes)]
            records.append(dict(element=element, nodes=nodes, normal=row[8:11],
                                skyline=[int(v) for v in row[16:16 + count]]))
        expected = sorted((0 if len(nodes) == 4 else 1, element) for nodes, element in faces.items())
        actual = [(0 if len(r['nodes']) == 4 else 1, r['element']) for r in records]
        if actual != expected:
            raise ValueError('Source pressure faces are not in external-ID quad/triangle order')
        epochs.append(dict(cycle=cycle, time=selected[0][1], pressure=selected[0][12],
                           viscous_pressure=selected[0][13], external_pressure=selected[0][14], faces=records))
    doc = dict(commit=PIN, case=observed['case'], full_case_qualified=False,
               physical_work_certified=False, source_response_drives_motion=False,
               active_pressure_routine='VOLPREP', parith_mode=1, epochs=epochs,
               source_restored=True, observer=proof, source_run=run, baseline_run=prior,
               trace_sha256=sha(trace), node_map_trace_sha256=sha(nodal_trace),
               unchanged_saved_values=len(original['channels'])*len(original['time']),
               scope='Read-only actual original pressure normals/order/skyline slots at cycles0,1,2; '
                     'all141192 saved source values unchanged. VOLPRE is inactive in this original deck. '
                     'Native motion never consumes source pressure observations.')
    output.write_bytes(gzip.compress(json.dumps(doc, separators=(',', ':'), allow_nan=False).encode(), mtime=0))
    return doc


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['root', 'baseline', 'build', 'vendor', 'output']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    doc = retain(args.root, args.baseline, args.build, args.vendor, args.output)
    print(doc['unchanged_saved_values'], 'saved values preserved; actual pressure PARITH mode', doc['parith_mode'])
