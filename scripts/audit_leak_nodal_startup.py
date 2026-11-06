"""Retain read-only original startup observations with phase and history integrity checks."""
import argparse
import gzip
import json
import math
from pathlib import Path
import re

from decode_oc_time_precision import sha
from diagnose_leak_source import STARTERS, REFERENCE_STATE, QADIAGS
from probe_leak_nodal_startup import PIN
from probe_opencourant_qbat_velocity import constant_provenance
from retain_idel_dense_source import unchanged_samples

CASE = 'LOIS/LEAK_MAT/run2_LAW19_quads'
CYCLES = [0, 1, 2, 3, 10, 50, 118, 119, 120, 121]
DIRECTORY = Path('crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT')


def epochs(rows, cycles=CYCLES, paired=False, wall_projection=None):
    if not cycles or cycles[0] != 0 or any(a >= b for a, b in zip(cycles, cycles[1:])):
        raise ValueError('Ordered original force cycles beginning at zero required')
    expected = {(0, c) for c in cycles} | ({(1, c + 1) for c in cycles} if paired
                                         else {(1, c) for c in cycles if c > 0})
    groups = {}
    for row in rows:
        if len(row) != 23 or not all(map(math.isfinite, row)):
            raise ValueError('Finite complete23-column nodal observations required')
        stage, cycle, node = [row[i] for i in [0, 1, 5]]
        if ((stage, cycle) not in expected or cycle != int(cycle) or node != int(node)):
            raise ValueError('Unexpected original nodal phase,cycle or identifier')
        group = groups.setdefault((int(stage), int(cycle)), {})
        if int(node) in group or row[6] <= 0. or row[7] <= 0.:
            raise ValueError('Duplicate node or nonpositive original nodal mass/inertia')
        group[int(node)] = row
    if set(groups) != expected or any(set(g) != set(range(1, 603)) for g in groups.values()):
        raise ValueError('All602 original nodes at every selected phase required')
    result = []
    for cycle in cycles:
        before = groups[0, cycle]
        after = groups.get((1, cycle + 1))
        clock = before[1][2:5]
        if clock[0] < 0. or clock[1] < 0. or clock[2] <= 0.:
            raise ValueError('Invalid original force-epoch clock')
        nodes = {}
        for node, row in before.items():
            if row[2:5] != clock:
                raise ValueError('Mixed clocks within an original nodal force epoch')
            acceleration = None
            projected_velocity = None
            if after is not None:
                next_row = after[node]
                # RESOL advances NCYCLE and TT between ACCELE and VELOCITY.
                # Geometry, mass and angular velocity must remain unchanged.
                # RGWALL can project the incoming normal velocity in between.
                if (next_row[3:11] != row[3:11] or next_row[14:17] != row[14:17]
                        or abs(next_row[2] - row[2] - row[4]) > 1e-14):
                    raise ValueError('Acceleration/velocity phases do not describe the same force evaluation')
                if next_row[11:14] != row[11:14]:
                    predictor = row[13] + (row[19] / row[6]) * (.5 * (row[3] + row[4]))
                    if (wall_projection is None or node not in wall_projection[1]
                            or next_row[11:13] != row[11:13] or next_row[13] != 0.
                            or next_row[19] != 0. or row[13] >= 0. or predictor > 0.
                            or row[10] + row[4] * predictor > wall_projection[0]):
                        raise ValueError('Unadmitted velocity change between source nodal phases')
                    projected_velocity = next_row[11:14]
                acceleration = next_row[17:23]
            nodes[node] = dict(position=row[8:11], velocity=row[11:14], angular_velocity=row[14:17],
                               mass=row[6], inertia=row[7], force=row[17:23], acceleration=acceleration)
            if projected_velocity is not None:
                nodes[node]['projected_incoming_velocity'] = projected_velocity
        result.append(dict(cycle=cycle, time=clock[0], completed_dt=clock[1], dt=clock[2], nodes=nodes))
    return result


def run_history(run, case=CASE):
    if case == CASE:
        folder, samples = 'run2_LAW19_quads', 3816
    elif case == 'LOIS/LEAK_MAT/run2_LAW58_quads':
        folder, samples = 'law58', 3331
    else:
        raise ValueError('Only the two original LEAK fabric cases are admitted')
    path = run/'output/miniqa'/f'{case}.json'
    data = json.loads(path.read_text())
    meta = data['meta']
    if (data['case'] != case or meta['engine_commit'] != PIN or not meta['normal_termination']
            or meta['np'] != 1 or meta['threads'] != 1 or meta['decimation'] is not None
            or len(data['channels']) != 37 or len(data['time']) != samples
            or data['time'][0] != 0. or not 39.98 < data['time'][-1] <= 40.
            or 'SUCCESS: qa-oc-harvest' not in (run/'output.log').read_text()):
        raise ValueError('Complete original dense source scope required')
    candidates = list((run/'scratch').iterdir())
    if len(candidates) != 1:
        raise ValueError('Unambiguous executed source scratch required')
    work = candidates[0]
    inputs = {name: sha(work/name) for name in ['RBPLI_0000.rad', 'RBPLI_0001.rad', 'REFSTA_file', 'qadiags.inc']}
    original_engine = Path('crates/sonium-qa/decks/leak_mat_original')/folder/'RBPLI_0001.rad'
    expected, count = re.subn(r'(?m)^/TFILE\s*\n[^\n]+', '/TFILE\n1e-9', original_engine.read_text())
    if (count != 1 or (work/'RBPLI_0001.rad').read_text() != expected
            or inputs['RBPLI_0000.rad'] != STARTERS[case]
            or inputs['REFSTA_file'] != REFERENCE_STATE
            or meta['deck_sha256'] != dict(starter=inputs['RBPLI_0000.rad'], engine=inputs['RBPLI_0001.rad'])):
        raise ValueError('Observer changed original physical inputs or timestep controls')
    diagnostics = Path('crates/sonium-qa/decks/leak_mat_original')/folder/'qadiags.inc'
    if sha(diagnostics) != QADIAGS:
        raise ValueError('Pinned original diagnostics include changed')
    constant_provenance(diagnostics.read_bytes(), (work/'qadiags.inc').read_bytes())
    executable_root = run/'exec'
    if not executable_root.is_dir():
        executable_root = run.parent/'exec'
    for role, name in [('engine', 'engine_linux64_gf'), ('starter', 'starter_linux64_gf'), ('th_to_csv', 'th_to_csv_linux64_gf')]:
        if sha(executable_root/name) != meta['exe_sha256'][role]:
            raise ValueError('Executed source executable changed')
    return data, work, dict(history=str(path), history_sha256=sha(path), input_sha256=inputs,
                            executable_sha256=meta['exe_sha256'])


def observer(probe, build):
    proof = json.loads((probe/'prepare.json').read_text())
    original, instrumented = probe/'original.F', probe/'instrumented.F'
    if (proof['commit'] != PIN or sha(original) != proof['original_sha256']
            or sha(instrumented) != proof['instrumented_sha256']
            or sha(build/proof['path']) != proof['original_sha256']):
        raise ValueError('Observer provenance changed or source was not restored')
    constant_provenance(original.read_bytes(), (build/proof['path']).read_bytes())
    return proof


def retain(nodal_root, gas_root, build, output):
    baseline, _, base_job = run_history(nodal_root/'base')
    observed, nodal_work, nodal_job = run_history(nodal_root/'observed')
    gas, gas_work, gas_job = run_history(gas_root)
    for data in [observed, gas]:
        if data['time'] != baseline['time'] or data['channels'] != baseline['channels']:
            raise ValueError('Read-only observer changed a saved source history value')
    original = json.loads((Path('crates/sonium-qa/goldens/miniqa')/f'{CASE}.json').read_text())
    preserved = unchanged_samples(original, baseline)
    nodal_trace = nodal_work/'miniqa_leak_nodal_startup.txt'
    selected = epochs([list(map(float, line.split())) for line in nodal_trace.read_text().splitlines()])
    gas_trace = gas_work/'miniqa_leak_gas_startup.txt'
    gas_rows = [list(map(float, line.split())) for line in gas_trace.read_text().splitlines()]
    if (len(gas_rows) != 56 or any(len(r) != 33 or not all(map(math.isfinite, r)) for r in gas_rows)
            or gas_rows[0][0] != 0. or any(a[0] >= b[0] for a, b in zip(gas_rows, gas_rows[1:]))):
        raise ValueError('Incomplete or invalid original gas startup observations')
    proof = dict(commit=PIN, case=CASE, full_case_qualified=False, physical_work_certified=False,
                 source_response_drives_motion=False, epochs=selected, gas_rows=gas_rows,
                 gas_columns=['time', 'dt', 'volume', 'old_volume', 'allowance', 'area', 'surface_density',
                              'viscosity', 'pressure', 'old_pressure', 'temperature', 'old_temperature',
                              'mass', 'old_mass', 'rnm', 'old_rnm', 'gamma', 'viscous_pressure',
                              'old_viscous_pressure', 'caloric_left', 'caloric_right', 'timestep', 'initial_mass',
                              *[f'stored_{i}' for i in range(5)], *[f'level_{i}' for i in range(5)]],
                 nodal_observer=observer(nodal_root/'observer', build),
                 gas_observer=observer(gas_root/'observer-v2', build),
                 source_runs=dict(baseline=base_job, nodal=nodal_job, gas=gas_job),
                 trace_sha256={str(p): sha(p) for p in [nodal_trace, gas_trace]},
                 earlier_saved_values_unchanged=preserved,
                 unchanged_values_per_observer=(len(baseline['channels']) * len(baseline['time'])),
                 scope='Complete602-node startup/first-contact force observations and original gas startup. '
                       'Both read-only observers preserve every fullEND40 saved value. '
                       'No source response initializes or advances the native model.')
    payload = gzip.compress(json.dumps(proof, separators=(',', ':'), allow_nan=False).encode(), mtime=0)
    if output.exists() and output.read_bytes() != payload:
        raise ValueError('Refusing to replace different original startup evidence')
    output.write_bytes(payload)
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['nodal_root', 'gas_root', 'build', 'output']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = retain(args.nodal_root, args.gas_root, args.build, args.output)
    print(len(result['epochs']), 'original nodal checkpoints retained; no case qualification')
