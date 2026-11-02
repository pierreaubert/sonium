"""Compare read-only source-engine material traces with prescribed-state replay."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re

from diagnose_type25_hexa import ENGINE, STARTER


def point_value(field, row, element, point):
    coordinate = re.fullmatch(r'([XYZ])(\d)\(I\)', field)
    velocity = re.fullmatch(r'V([XYZ])(\d)\(I\)', field)
    rotation = re.fullmatch(r'R(\d)(\d)\(I\)', field)
    stress = re.fullmatch(r'LBUF%SIG\(I\+\((\d)-1\)\*NEL\)', field)
    if field == 'TT':
        return 'clock', row['time']
    if field == 'DBLE(IRESP)':
        return 'response_mode', 0.
    if coordinate:
        return 'coordinates', element['coordinates'][int(coordinate[2])-1]['XYZ'.index(coordinate[1])]
    if velocity:
        return 'velocity', element['velocity'][int(velocity[2])-1]['XYZ'.index(velocity[1])]
    if rotation:
        return 'axes', element['axes'][int(rotation[2])-1][int(rotation[1])-1]
    if stress:
        return 'stress', point['stress'][int(stress[1])-1]
    if field == 'NU(I)':
        return 'poisson', element['poisson']
    rates = ['DXX(I)', 'DYY(I)', 'DZZ(I)', 'D4(I)', 'D5(I)', 'D6(I)']
    if field in rates:
        return 'rates', point['rates'][rates.index(field)]
    group = {'VOLN(I)': 'volume', 'LBUF%VOL(I)': 'reference_volume',
             'LBUF%VOL0DP(I)': 'response_reference_volume', 'LBUF%RHO(I)': 'density',
             'LBUF%PLA(I)': 'plastic_strain', 'LBUF%QVIS(I)': 'bulk_pressure'}[field]
    return group, point[group]


def diagnose(original_run, instrumented_run, native, trace_provenance):
    original = json.loads((original_run/'reference.json').read_text())
    source = json.loads((instrumented_run/'reference.json').read_text())
    if original['meta']['executables']['engine'] != ENGINE or original['meta']['original_sha256'] != STARTER:
        raise ValueError('Changed original source identity')
    if not all(r['meta']['normal_termination'] is True for r in [original, source]):
        raise ValueError('Abnormal source termination')
    if original['samples'] != source['samples']:
        raise ValueError('Instrumentation changes decoded physical source histories')
    with native.open() as stream:
        header = json.loads(next(stream))
        sequence = list(map(json.loads, stream))
        rows = {row['cycle']: row for row in sequence}
    if len(sequence) != len(rows):
        raise ValueError('Duplicate native observation cycle')
    dt, end = original['meta']['dt'], original['meta']['end_time']
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(end) or end <= 0:
        raise ValueError('Invalid source diagnostic grid')
    steps = round(original['meta']['end_time']/original['meta']['dt'])
    if set(rows) != set(range(steps+1)) or header['dt'] != original['meta']['dt']:
        raise ValueError('Incomplete or changed native diagnostic grid')
    if any(not math.isfinite(row['time']) or abs(row['time']-cycle*dt) > 1e-12
           for cycle, row in rows.items()):
        raise ValueError('Changed native diagnostic clock')
    fields = json.loads(trace_provenance.read_text())['instrumentation']['point_fields']
    groups = defaultdict(lambda: dict(comparisons=0, different=0, maximum_absolute_error=0., first=None))
    points, elements = set(), set()

    def compare(cycle, brick, point, group, field, actual, expected):
        if not math.isfinite(actual) or not math.isfinite(expected):
            raise ValueError('Nonfinite material diagnostic')
        result = groups[f'{cycle}/{group}']
        result['comparisons'] += 1
        if actual != expected:
            result['different'] += 1
            result['maximum_absolute_error'] = max(result['maximum_absolute_error'], abs(actual-expected))
            if result['first'] is None:
                result['first'] = dict(brick=brick, point=point, field=field, source=actual, native=expected)

    with (instrumented_run/'engine.log').open() as stream:
        for line in stream:
            if not line.startswith(('QAHA8_POINT ', 'QAHA8_ELEMENT ')):
                continue
            parts = line.split()
            cycle, brick = int(parts[1]), parts[2]
            if cycle not in rows:
                continue
            row = rows[cycle]
            element = row['material_trace'][brick]
            if parts[0] == 'QAHA8_ELEMENT':
                key = cycle, brick
                if key in elements:
                    raise ValueError('Duplicate source element trace')
                elements.add(key)
                values = list(map(float, parts[3:]))
                if len(values) != 25:
                    raise ValueError('Incomplete source element force')
                compare(cycle, brick, None, 'clock', 'TT_DP', values[0], row['time'])
                for i, (actual, expected) in enumerate(zip(values[1:], [v for node in element['force'] for v in node], strict=True)):
                    compare(cycle, brick, None, 'force', str(i), actual, expected)
            else:
                ir, is_, it = map(int, parts[3:6])
                if any(v not in [1, 2] for v in [ir, is_, it]):
                    raise ValueError('Changed source integration grid')
                point_index = ir-1+2*(is_-1)+4*(it-1)
                key = cycle, brick, point_index
                if key in points:
                    raise ValueError('Duplicate source point trace')
                points.add(key)
                for field, value in zip(fields, map(float, parts[6:]), strict=True):
                    group, expected = point_value(field, row, element, element['points'][point_index])
                    compare(cycle, brick, point_index, group, field, value, expected)
    expected_elements = {(cycle, brick) for cycle, row in rows.items() for brick in row['material_trace']}
    if elements != expected_elements or points != {(c, b, p) for c, b in elements for p in range(8)}:
        raise ValueError('Incomplete point/element diagnostic coverage')
    return dict(verified=False, full_case_qualified=False, physical_work_certified=False,
                scope='Actual source point/element observations versus prescribed source kinematics; no independent motion qualification.',
                instrumentation_preserves_source_samples=True, rows=len(rows), point_records=len(points),
                element_records=len(elements), groups=dict(groups))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['original_run', 'instrumented_run', 'native', 'trace_provenance', 'output']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = diagnose(args.original_run, args.instrumented_run, args.native, args.trace_provenance)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({key: value for key, value in result['groups'].items() if value['different']}, indent=2))
