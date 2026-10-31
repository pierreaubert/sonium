"""Collect diagnostic energy components only after exact reference-history validation."""
import argparse
import collections
import csv
import gzip
import hashlib
import json
import math
import re
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(run, reference, engine):
    log = run / 'engine.log'
    if 'NORMAL TERMINATION' not in log.read_text():
        raise ValueError('The reference engine did not terminate normally')
    csv_path = run / 'test_torsion_orthstrain_shellT01.csv'
    with csv_path.open() as stream:
        reader = csv.DictReader(stream)
        headings = reader.fieldnames
        rows = list(reader)
    names = {}
    counts = collections.Counter()
    for heading in headings:
        name = re.sub(r' var \d+$', '', ' '.join(heading.split()))
        if name.startswith('TH '):
            counts[name] += 1
            name += f' ~{counts[name]}'
        if name in names:
            raise ValueError(f'Duplicate normalized channel: {name}')
        names[name] = heading
    data = reference.read_bytes()
    expected = json.loads(gzip.decompress(data) if data[:2] == b'\x1f\x8b' else data)
    if len(rows) != len(expected['time']) or len(expected['channels']) != 53:
        raise ValueError('Reference sample/channel count changed')
    if set(names) - {'time'} != set(expected['channels']):
        raise ValueError('Reference channel set changed')
    for row, time in zip(rows, expected['time']):
        if float(row['time']) != time:
            raise ValueError('Reference times changed')
    for name, channel in expected['channels'].items():
        if len(channel['values']) != len(rows):
            raise ValueError(f'Incomplete reference channel: {name}')
        if any(float(row[names[name]]) != value
               for row, value in zip(rows, channel['values'])):
            raise ValueError(f'Instrumented engine changed reference channel: {name}')
    trace = [list(map(float, line.split()[1:]))
             for line in log.read_text().splitlines()
             if line.strip().startswith('QA_TUBE_ENERGY ')]
    if len(trace) != len(rows) or any(len(row) != 6 for row in trace):
        raise ValueError('Incomplete energy-component trace')
    if any(not math.isfinite(value) for row in trace for value in row):
        raise ValueError('Nonfinite energy-component trace')
    for row, time in zip(trace, expected['time']):
        # CSV uses six digits after the decimal in scientific notation.
        if float(f'{row[0]:.6e}') != time:
            raise ValueError('Trace timestamps differ from the validated CSV')
    extra = {}
    for key, marker, width in [('rigid_history', 'QA_TUBE_RIGID ', 15),
                               ('mass_work_history', 'QA_TUBE_MASS_WORK ', 4)]:
        extra[key] = [list(map(float, line.split()[1:]))
                      for line in log.read_text().splitlines()
                      if line.strip().startswith(marker)]
        if any(len(row) != width or any(not math.isfinite(v) for v in row)
               for row in extra[key]):
            raise ValueError(f'Invalid diagnostic trace: {key}')
    return dict(
        verified=False, scope='Diagnostic source-component trace, not native parity',
        source_commit='33e685176cccf0c539a3ce07aa2096985a284e2a',
        all_53_reference_channels_identical=True,
        fields=['time', 'internal', 'kinetic', 'rotation', 'external_work',
                'part_viscous_work'],
        rigid_fields=['time', 'primary_internal_index', 'primary_mass',
                      'primary_scalar_inertia', 'principal_inertia_1',
                      'principal_inertia_2', 'principal_inertia_3', 'slave_mass_sum',
                      'slave_inertia_sum', 'vx', 'vy', 'vz', 'wx', 'wy', 'wz'],
        mass_work_fields=['time', 'all_nodes_kinetic_increment',
                          'upper_primary_kinetic_increment', 'lower_primary_kinetic_increment'],
        **extra,
        history=trace, reference_sha256=digest(reference),
        csv_sha256=digest(csv_path), log_sha256=digest(log),
        engine_sha256=digest(engine),
        starter_deck_sha256=digest(run / 'test_torsion_orthstrain_shell_0000.rad'),
        engine_deck_sha256=digest(run / 'test_torsion_orthstrain_shell_0001.rad'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('engine', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = collect(args.run, args.reference, args.engine)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(f"Validated all 53 channels at {len(result['history'])} output times")
