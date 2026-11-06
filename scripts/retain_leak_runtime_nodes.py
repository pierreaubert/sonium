"""Retain complete original freely evolved nodal force checkpoints through cycle3000."""
import argparse
import gzip
import json
from pathlib import Path

from audit_leak_nodal_startup import CASE, epochs, observer, run_history
from decode_oc_time_precision import sha
from probe_leak_nodal_startup import PIN

CYCLES = [0, 1, 2, 3, 10, 50, 118, 119, 120, 121, 150, 200, 300, 400,
          500, 750, 1000, 1250, 1500, 1750, 2000, 2500, 3000]


def original_wall_projection(path):
    cards = {}
    current = None
    for line in path.read_text().splitlines():
        if line.startswith('/'):
            current = line.strip()
            cards[current] = []
        elif current and line.strip() and not line.startswith('#'):
            cards[current].append(line.split())
    wall = cards['/RWALL/PLANE/1'][1:]
    if (list(map(float, wall[0])) != [0., 12., 14.]
            or list(map(float, wall[1])) != [0., 0., 0., 0., 0.]
            or list(map(float, wall[2])) != [100., 100., -1.5]
            or list(map(float, wall[3])) != [100., 100., 1.5]):
        raise ValueError('Only the original fixed frictionless positive-z plane is admitted')
    def group(number, active=frozenset()):
        if number in active:
            raise ValueError('Cyclic original wall candidate group')
        direct, nested = f'/GRNOD/NODE/{number}', f'/GRNOD/GRNOD/{number}'
        if (direct in cards) == (nested in cards):
            raise ValueError('Missing or ambiguous original wall candidate group')
        key = direct if direct in cards else nested
        values = {int(value) for row in cards[key][1:] for value in row}
        if key == direct:
            return values
        result = set()
        for value in values:
            result.update(group(value, active | {number}))
        return result
    candidates = group(12) - group(14)
    if not candidates or not candidates <= set(range(1, 603)):
        raise ValueError('Original plane candidate membership changed')
    return -1.5, candidates


def retain(root, baseline, build, output, case=CASE):
    observed, work, run = run_history(root, case)
    original, _, prior = run_history(baseline, case)
    proof = observer(root/'observer', build)
    if (proof.get('cycles') != CYCLES or proof.get('paired_velocity_phase') is not True
            or observed['time'] != original['time'] or observed['channels'] != original['channels']
            or (root/'exit-status').read_text().strip() != '0'):
        raise ValueError('Complete unchanged original runtime nodal observation required')
    trace = work/'miniqa_leak_nodal_startup.txt'
    wall = original_wall_projection(work/'RBPLI_0000.rad') if case != CASE else None
    selected = epochs([list(map(float, line.split())) for line in trace.read_text().splitlines()],
                      cycles=CYCLES, paired=True, wall_projection=wall)
    doc = dict(commit=PIN, case=observed['case'], full_case_qualified=False,
               physical_work_certified=False, source_response_drives_motion=False,
               epochs=selected, source_run=run, baseline_run=prior, observer=proof,
               trace_sha256=sha(trace), unchanged_saved_values=len(original['channels'])*len(original['time']),
               scope='All602 original nodes at23 force epochs through cycle3000,with paired acceleration '
                     'phases. Every completeEND40 source history value is unchanged. Source observations '
                     'only test freely evolved native states;they never initialize or advance motion.')
    payload = gzip.compress(json.dumps(doc, separators=(',', ':'), allow_nan=False).encode(), mtime=0)
    if output.exists() and output.read_bytes() != payload:
        raise ValueError('Refusing to replace different original runtime nodal evidence')
    output.write_bytes(payload)
    return doc


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['root', 'baseline', 'build', 'output']:
        parser.add_argument(name, type=Path)
    parser.add_argument('--case', choices=[CASE, 'LOIS/LEAK_MAT/run2_LAW58_quads'], default=CASE)
    args = parser.parse_args()
    doc = retain(args.root, args.baseline, args.build, args.output, args.case)
    print(len(doc['epochs']), 'original runtime epochs retained;', doc['unchanged_saved_values'], 'saved values preserved')
