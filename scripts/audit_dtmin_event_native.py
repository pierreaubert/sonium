"""Audit every native event-refined DTMIN epoch, independent work, and full histories."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from audit_dtmin_event_text import END, compare
from audit_dtmin_work import work
from decode_oc_staged_time_precision import names
from decode_oc_time_precision import sha

CASE = 'INTERF/INT_7/igsti/small_boule_igsti/dtmin_02'


def native(root, level, columns):
    run = root / level
    job = json.loads((run / 'job.json').read_text())
    refinement = int(level == 'fine')
    summary = json.loads((run / 'summary.log').read_text())
    expected = ['nice', '-n', '10', str(root.resolve() / 'native'), str(refinement),
                str(run.resolve() / 'epochs.jsonl.gz')]
    if (job['command'] != expected or job['complete'] is not True or job['normal_exit'] != 0
            or (run / 'exit-status').read_text().strip() != '0'
            or job['environment'] != {'RAYON_NUM_THREADS': '1'}
            or summary['case'] != CASE or summary['end'] != END
            or summary['nodes'] != 109 or summary['shells'] != 72
            or summary['physical_histories'] != 70 or summary['refinement'] != refinement
            or summary['physical_input_only'] is not True
            or summary['source_response_drives_motion'] is not False
            or summary['full_case_qualified'] is not False or summary['physical_work_certified'] is not False
            or summary['epochs'] != summary['steps'] + 1):
        raise ValueError('Complete original-scope native event run required')
    # Independent readers must never truncate a cache still mapped by another
    # audit. Publish a complete validated cache with one atomic rename.
    with tempfile.NamedTemporaryFile(prefix='.histories-', suffix='.npy', dir=run, delete=False) as temporary:
        cache_path = Path(temporary.name)
    cache = np.lib.format.open_memmap(cache_path, mode='w+', dtype=np.float64,
                                      shape=(summary['epochs'], 71))
    previous, initial, initial_momentum, count = None, None, None, 0
    peaks = dict(accounted_work=0., kinetic_identity=0., momentum_identity=0., raw_work=0.)
    event_rows = []
    with gzip.open(run / 'epochs.jsonl.gz', 'rt') as stream:
        for row in map(json.loads, stream):
            sample = row['sample']
            time, incoming, outgoing = row['time'], row['incoming_dt'], row['outgoing_dt']
            kick = .5*outgoing if count == 0 else .5*(incoming+outgoing)
            if (count >= len(cache) or row['epoch'] != count or sample['time'] != time
                    or set(row['channels']) != set(columns) or row['kick_dt'] != kick
                    or not all(math.isfinite(v) for v in [time, incoming, outgoing, kick])
                    or incoming <= 0. or outgoing <= 0. or time > END
                    or len(sample['displacement']) != 109 or len(sample['velocity']) != 109
                    or any(len(v) != 3 for v in sample['displacement'])
                    or any(len(v) != 6 for v in sample['velocity'])
                    or any(not math.isfinite(v) for key in ['displacement', 'velocity']
                           for vector in sample[key] for v in vector)
                    or any(not math.isfinite(v) for v in row['channels'].values())):
                raise ValueError('All109 nodes and70 finite histories at every actual epoch required')
            if previous is None:
                if time != 0.:
                    raise ValueError('Original initial state required')
                initial = math.fsum([*sample['kinetic'], *sample['rotation']])
                initial_momentum = [math.fsum(v[axis] for v in sample['momentum']) for axis in range(3)]
            elif (time <= previous['time'] or incoming != time - previous['time']
                  or previous['outgoing_dt'] != incoming):
                raise ValueError('Contiguous incoming and outgoing numerical steps required')
            balance = work(sample, initial)
            peaks['accounted_work'] = max(peaks['accounted_work'], abs(balance['independently_accounted_residual']))
            peaks['kinetic_identity'] = max(peaks['kinetic_identity'], abs(balance['kinetic_identity_error']))
            peaks['raw_work'] = max(peaks['raw_work'], abs(balance['raw_centered_residual']))
            for axis in range(3):
                momentum = math.fsum(v[axis] for v in sample['momentum']) - initial_momentum[axis]
                impulse = math.fsum(v[axis] for v in sample['interface_normal_impulse']) + sample['wall_impulse'][axis]
                peaks['momentum_identity'] = max(peaks['momentum_identity'], abs(momentum-impulse))
            if any(sample['active_pairs']):
                event_rows.append(dict(time=time, incoming_dt=incoming, outgoing_dt=outgoing,
                                       active_pairs=sample['active_pairs'], deactivated_count=sample['deactivated_count']))
            cache[count] = [time, *(row['channels'][name] for name in columns)]
            count += 1
            previous = row
    if count != summary['epochs'] or previous['time'] != END:
        raise ValueError('Every actual epoch through original END required')
    cache.flush()
    cache_path.replace(run / 'histories.npy')
    result = dict(summary=summary, epochs=count, peak_errors=peaks, events=event_rows,
                  work_passed=all(peaks[name] <= 1e-8 for name in ['accounted_work','kinetic_identity','momentum_identity']),
                  archive_sha256=sha(run / 'epochs.jsonl.gz'), histories_sha256=sha(run / 'histories.npy'),
                  job_sha256=sha(run / 'job.json'), absolute_work_tolerance=1e-8)
    (run / 'work-validation.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return np.asarray(cache), result


def audit(root, source_root, binary_root, source_proof):
    manifest = json.loads((root / 'manifest.json').read_text())
    if (manifest['case'] != CASE or manifest['end'] != END
            or manifest['source_response_drives_motion'] is not False
            or manifest['full_case_qualified'] is not False or manifest['physical_work_certified'] is not False
            or sha(root / 'native') != manifest['executable_sha256']):
        raise ValueError('Original independent native event experiment required')
    for name, digest in manifest['source_sha256'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or sha(root / 'snapshot' / name) != digest:
            raise ValueError('Frozen native source changed')
    proof = json.loads(source_proof.read_text())
    if proof['case'] != CASE or proof['passed_histories'] != 70 or proof['compared_end'] != END:
        raise ValueError('All70 admitted original source histories must converge')
    header_file = next((binary_root / 'coarse/scratch').glob('*/BOULE1V5T01.csv'))
    if sha(header_file) != proof['runs']['coarse']['stages'][0]['original_csv_sha256']:
        raise ValueError('Original source channel order changed')
    with header_file.open() as stream:
        source_columns = names(next(csv.reader(stream)))
    columns = [name for name in source_columns if name != 'TIME STEP']
    source_data = []
    native_data, evidence = [], {}
    for level in ['coarse','fine']:
        path = source_root / level / 'histories.npy'
        if sha(path) != proof['runs'][level]['histories_sha256']:
            raise ValueError('Original high-precision source histories changed')
        source_data.append(np.load(path)[:, [0] + [i+1 for i,n in enumerate(source_columns) if n != 'TIME STEP']])
        data, report = native(root, level, columns)
        native_data.append(data)
        evidence[level] = report
    comparisons = {'source_convergence': compare(*source_data, columns),
                   'native_convergence': compare(*native_data, columns, relative=.001)}
    for i in range(2):
        for j in range(2):
            comparisons[f'native_{i}_source_{j}'] = compare(native_data[i], source_data[j], columns)
    results = {name: dict(passed_histories=sum(v<=1. for v in values.values()), physical_histories=70, budgets=values)
               for name, values in comparisons.items()}
    passed = all(item['passed_histories'] == 70 for item in results.values()) and all(e['work_passed'] for e in evidence.values())
    return dict(case=CASE, passed_all_checks=passed, comparisons=results, native=evidence,
                source_proof_sha256=sha(source_proof), manifest_sha256=sha(root / 'manifest.json'),
                full_case_qualified=False, physical_work_certified=False,
                scope='All70 full-END histories at both independently evolved levels, all four source/native crosses, '
                      'source/native convergence, and independent work/kinetic/impulse checks at every native epoch. '
                      'Numerical geometry-only event grids retain original physical input. Permanent QA gate/registration remain separate.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ['root', 'source_root', 'binary_root', 'source_proof', 'output']:
        parser.add_argument(argument, type=Path)
    arguments = parser.parse_args()
    result = audit(arguments.root, arguments.source_root, arguments.binary_root, arguments.source_proof)
    arguments.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print({name: value['passed_histories'] for name, value in result['comparisons'].items()},
          {name: value['peak_errors'] for name, value in result['native'].items()})
