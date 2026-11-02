"""Locate full-mesh source/native state differences without qualifying a trajectory."""
import argparse
import hashlib
from itertools import zip_longest
import json
import math
from pathlib import Path

from diagnose_type25_hexa import CASE, ENGINE, STARTER


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def diagnose(source, native):
    model_path = Path(__file__).resolve().parents[1] / 'crates/sonium-qa/decks/type25_original/hexa8/model.json'
    model = json.loads(model_path.read_text())
    node_ids = set(model['nodes'])
    bricks = [e for e in model['elements'] if e['kind'] == 'BRICK']
    brick_ids = {str(e['id']) for e in bricks}
    slaves = {str(n) for n in model['rigid_slave_nodes']}
    master = str(model['prescribed_master'])
    solid = {str(n) for e in bricks for n in e['nodes']}
    free = solid - slaves
    node_fields = ['X', 'Y', 'Z', 'VX', 'VY', 'VZ']
    element_fields = ['SX', 'SY', 'SZ', 'SXY', 'SYZ', 'SXZ', 'DENS', 'BULK', 'VOL']
    thresholds = [0., 1e-12, 1e-8, 1e-5]
    material_groups = {field: 'material_stress' for field in element_fields[:6]}
    material_groups.update(DENS='material_density', BULK='material_bulk_pressure', VOL='material_volume')
    first = {group: {} for group in ['free_position', 'free_velocity', *dict.fromkeys(material_groups.values())]}
    maxima = {}
    snapshots = {}
    boundary = {key: 0 for key in ['slave_velocity_different_components', 'slave_position_different_components',
                                  'slave_velocity_different_components_before_endpoint',
                                  'slave_position_different_components_before_endpoint']}
    initial_master_offset = None
    with source.open() as src, native.open() as dst:
        meta = json.loads(next(src))['meta']
        if meta.get('normal_termination') is not True or meta.get('original_sha256') != STARTER \
                or meta.get('executables', {}).get('engine') != ENGINE:
            raise ValueError('Unverified original source identity or termination')
        dt, end = meta['dt'], meta['end_time']
        if not math.isfinite(dt) or dt <= 0 or not 0 < end <= 5:
            raise ValueError('Invalid source diagnostic grid')
        steps = round(end / dt)
        clock_tolerance = max(1e-12, 8*steps*math.ulp(end))
        for cycle, pair in enumerate(zip_longest(src, dst)):
            if None in pair:
                raise ValueError('Source/native observation counts differ')
            reference, actual = map(json.loads, pair)
            if actual.get('case') != CASE or actual.get('cycle') != cycle \
                    or actual.get('dt') != dt or actual.get('end') != end:
                raise ValueError('Changed native model or diagnostic grid')
            if any(abs(row['time'] - cycle*dt) > clock_tolerance for row in [reference, actual]):
                raise ValueError('Changed source/native observation clock')
            if any(set(row['nodes']) != node_ids or set(row['elements']) != brick_ids
                   for row in [reference, actual]):
                raise ValueError('Full original mesh coverage required')
            if cycle == 0:
                initial_master_offset = [actual['nodes'][master][axis]-reference['nodes'][master][axis]
                                         for axis in ['X','Y','Z']]
            local = {}
            for group, fields in [('nodes', node_fields), ('elements', element_fields)]:
                for obj, values in reference[group].items():
                    for field in fields:
                        value, expected = actual[group][obj][field], values[field]
                        if not math.isfinite(value) or not math.isfinite(expected):
                            raise ValueError('Nonfinite diagnostic state')
                        error = abs(value-expected)
                        if group == 'nodes' and obj in slaves and error != 0:
                            key = 'slave_velocity_different_components' if field.startswith('V') else 'slave_position_different_components'
                            boundary[key] += 1
                            if cycle < steps:
                                boundary[key + '_before_endpoint'] += 1
                        category = (material_groups[field] if group == 'elements' else
                                    ('free_velocity' if field.startswith('V') else 'free_position') if obj in free else None)
                        if category is None:
                            continue
                        entry = dict(cycle=cycle, time=actual['time'], object=obj, field=field,
                                     absolute_error=error, native=value, source=expected)
                        if error > maxima.get(category, {}).get('absolute_error', -1):
                            maxima[category] = entry
                        if error > local.get(category, {}).get('absolute_error', -1):
                            local[category] = entry
                        for threshold in thresholds:
                            if error > threshold:
                                first[category].setdefault(str(threshold), entry)
            if cycle in {0,1,2,3,5,10,100,500,677,1000,2500,5000,6000}:
                snapshots[str(cycle)] = local
        if cycle != steps:
            raise ValueError('Incomplete diagnostic duration')
    return dict(verified=False, full_case_qualified=False, physical_work_certified=False,
                scope='Independent all-node/all-brick state diagnostic only; no qualification or changed tolerances',
                dt=dt, end=end, rows=cycle+1, nodes=len(node_ids), bricks=len(brick_ids), free_nodes=len(free),
                first_exceeding_absolute_error=first, maxima=maxima, snapshots=snapshots,
                boundary=boundary, initial_master_position_offset=initial_master_offset,
                endpoint_note='The independent driver closes END exactly; source fixed-clock accumulation may differ at the last sample.',
                artifact_sha256={str(p): digest(p) for p in [source,native,model_path]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['source', 'native', 'output']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = diagnose(args.source, args.native)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(rows=result['rows'], maxima=result['maxima'])))
