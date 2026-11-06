"""Audit staged high-precision observations against the original binary trajectories."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

from decode_oc_staged_time_precision import names
from decode_oc_time_precision import sha
from diagnose_qbat_transient import budget

END = .0025


def compare(a, b, columns, relative=.01):
    """Compare at original END while retaining every interior interpolation knot."""
    def limited(data, column):
        if data[0, 0] != 0. or data[-1, 0] < END:
            raise ValueError('Original-duration source coverage required')
        count = np.searchsorted(data[:, 0], END, side='left')
        time = np.concatenate((data[:count, 0], [END]))
        values = np.concatenate((data[:count, column], [np.interp(END, data[:, 0], data[:, column])]))
        return time, values
    return {name: budget(limited(a, i+1), limited(b, i+1), relative)
            for i, name in enumerate(columns) if name != 'TIME STEP'}


def rows(path):
    """Read the original DTMIN schema: time, globals, parts, wall, four nodes."""
    with path.open() as stream:
        def records():
            for line in stream:
                match = re.fullmatch(r'ZZZZZEOR\s+([0-9]+)R\s*', line)
                if match:
                    length = int(match[1])
                    values = []
                    while len(values) < length:
                        values.extend(map(float, next(stream).split()))
                    if len(values) != length:
                        raise ValueError('Complete high-precision output record required')
                    yield values
        iterator = iter(records())
        while True:
            first = next(iterator, None)
            if first is None:
                return
            if len(first) != 1:
                raise ValueError('Each original sample must start with its actual time')
            result = first
            for length in [23, 18, 6, 24]:
                record = next(iterator)
                if len(record) != length:
                    raise ValueError('Original full71-channel output schema changed')
                result = result + record
            yield result


def level(root, binary_root, name):
    run, original = root / name, binary_root / name
    job = json.loads((run / 'job.json').read_text())
    if (job['complete'] is not True or job['normal_exit'] != 0 or len(job['stages']) != 14
            or any(stage['exit_code'] != 0 for stage in job['stages'])
            or job['source_response_used_for_schedule'] is not False):
        raise ValueError('All13 normally completed independent source stages required')
    raw = run / 'scratch'
    old = next((original / 'scratch').iterdir())
    stages, blocks, columns = [], [], None
    for index in range(1, 14):
        output = raw / f'BOULE1V5_{index:04}.out'
        if 'NORMAL TERMINATION' not in output.read_text():
            raise ValueError('Every source restart must terminate normally')
        current_deck, old_deck = raw / f'BOULE1V5_{index:04}.rad', old / f'BOULE1V5_{index:04}.rad'
        if current_deck.read_bytes().replace(b'/TFILE/3\n', b'/TFILE\n') != old_deck.read_bytes():
            raise ValueError('Only source output format may differ between paired executions')
        text, legacy = raw / f'BOULE1V5T{index:02}', old / f'BOULE1V5T{index:02}.csv'
        with legacy.open() as stream:
            current_names = names(next(csv.reader(stream)))
        if columns is not None and columns != current_names:
            raise ValueError('Source channel identity changed across restarts')
        columns = current_names
        observed = np.array(list(rows(text)), dtype=np.float64)
        expected = np.loadtxt(legacy, delimiter=',', skiprows=1, ndmin=2)
        if observed.shape != expected.shape or not np.isfinite(observed).all():
            raise ValueError('Every original integration epoch and finite channel required')
        # Original IEEE32 history storage followed by its unchanged %.6e
        # converter must reproduce every field of the original execution.
        encoded = observed.astype(np.float32)
        underflow = (encoded != 0.) & (np.abs(encoded) < np.finfo(np.float32).tiny)
        # The retained IEEE32 output path flushes subnormal records to zero.
        # Apply that storage conversion only to the roundtrip check; retain
        # the actual double values in the high-precision observation cache.
        encoded[underflow] = 0.
        printed = np.array([float(format(value, '.6e'))
                            for value in encoded.ravel()]).reshape(observed.shape)
        if not np.array_equal(printed, expected):
            raise ValueError('Observation change altered original trajectory or epoch order')
        if not (np.diff(observed[:, 0]) > 0.).all():
            raise ValueError('Actual double-precision source times must be distinct')
        start = 0 if not blocks else int(np.searchsorted(observed[:, 0], blocks[-1][-1, 0], side='right'))
        if start > 1:
            raise ValueError('Only one repeated physical restart boundary may be dropped')
        blocks.append(observed[start:])
        stages.append(dict(stage=index, samples=len(observed), repeated_boundary_rows=start,
                           output_sha256=sha(output), text_history_sha256=sha(text),
                           original_binary_history_sha256=sha(old / text.name),
                           original_csv_sha256=sha(legacy),
                           ieee32_subnormal_values_flushed=int(np.count_nonzero(underflow)),
                           all_original_printed_values_identical=True))
    data = np.concatenate(blocks)
    if data[0, 0] != 0. or data[-1, 0] < END or not (np.diff(data[:, 0]) > 0.).all():
        raise ValueError('Complete distinct source epochs through original END required')
    cache = run / 'histories.npy'
    np.save(cache, data)
    return data, columns, dict(samples=len(data), stages=stages, histories_sha256=sha(cache),
                               job_sha256=sha(run / 'job.json'))


def audit(root, binary_root):
    proof = json.loads((root / 'observer-format.json').read_text())
    binary = (root / 'exec/engine_linux64_gf').read_bytes()
    offset = proof['offset']
    before, after = proof['before'].encode(), proof['after'].encode()
    if (before != b'1PE15.8' or after != b'ES26.17' or binary[offset:offset+7] != after
            or sha(root / 'exec/engine_linux64_gf') != proof['observer_engine_sha256']):
        raise ValueError('Exact observer-only format substitution required')
    import hashlib
    restored = binary[:offset] + before + binary[offset+7:]
    if hashlib.sha256(restored).hexdigest() != '9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df':
        raise ValueError('Executable code or another source binary byte changed')
    a, an, ap = level(root, binary_root, 'coarse')
    b, bn, bp = level(root, binary_root, 'fine')
    if an != bn or len(an) != 71:
        raise ValueError('All71 original fields required')
    values = compare(a, b, an)
    return dict(case='INTERF/INT_7/igsti/small_boule_igsti/dtmin_02',
                passed_histories=sum(value <= 1. for value in values.values()), physical_histories=70,
                relative_tolerance=.01, absolute_tolerance=1e-8, compared_end=END, budgets=values,
                runs=dict(coarse=ap, fine=bp), observer_format=proof,
                full_case_qualified=False, physical_work_certified=False,
                scope='Source convergence only. Full original physical input and geometry-only '
                      'numerical event schedule; every high-precision row roundtrips to the '
                      'original pinned binary execution. Native convergence and independent work remain required.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ['root', 'binary_root', 'output']:
        parser.add_argument(argument, type=Path)
    arguments = parser.parse_args()
    result = audit(arguments.root, arguments.binary_root)
    arguments.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(result['passed_histories'], 'of70 source histories; no case qualification')
