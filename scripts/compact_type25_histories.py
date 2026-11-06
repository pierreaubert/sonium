"""Retain every HA8 history epoch in lossless float64 caches and compare in blocks."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np

from diagnose_type25_hexa import BRICKS, BRICK_FIELDS, CASE, END, ENGINE, NODES, NODE_FIELDS, STARTER

try:
    from orjson import loads
except ImportError:
    loads = json.loads

NAMES = sorted(['internal_energy', 'kinetic', 'external_work']
    + [f'nodes/{node}/{field}' for node in NODES for field in NODE_FIELDS]
    + [f'elements/{element}/{field}' for element in BRICKS for field in BRICK_FIELDS]
    + [f'interface_history/{i}' for i in range(1, 7)]
    + [f'rigid_history/{i}' for i in range(1, 10)])


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(data)
    return digest.hexdigest()


def fields(row, source=False):
    if set(row['nodes']) != NODES or set(row['elements']) != BRICKS:
        raise ValueError('All original HA8 nodes and bricks required')
    result = {name: row['global_values'][index] if source else row[name]
              for name, index in [('internal_energy', 0), ('kinetic', 1), ('external_work', 8)]}
    for group, required in [('nodes', NODE_FIELDS), ('elements', BRICK_FIELDS)]:
        for identifier, values in row[group].items():
            if set(values) != required:
                raise ValueError('Every original physical history field required')
            result.update({f'{group}/{identifier}/{key}': value for key, value in values.items()})
    for group, count in [('interface_history', 6), ('rigid_history', 9)]:
        if len(row[group]) != count:
            raise ValueError('Original interface/rigid variable coverage changed')
        result.update({f'{group}/{i + 1}': value for i, value in enumerate(row[group])})
    values = [row['time']] + [result[name] for name in NAMES]
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        raise ValueError('Finite numeric physical histories required')
    return values


def write_cache(rows, output, dt, *, source=False):
    if not math.isfinite(dt) or dt <= 0. or abs(END / dt - round(END / dt)) > 1e-8:
        raise ValueError('Integral original END5 grid required')
    count = round(END / dt) + 1
    tolerance = max(1e-12, 8 * (count - 1) * math.ulp(END))
    if tolerance >= dt / 4 or output.exists() or output.with_suffix('.meta.json').exists():
        raise ValueError('Unambiguous representable grid and unused cache output required')
    temporary = output.with_name(output.name + '.partial')
    if temporary.exists():
        raise ValueError('Unfinished cache already exists')
    matrix = np.lib.format.open_memmap(temporary, mode='w+', dtype='<f8', shape=(count, 73))
    previous = -1.
    seen = 0
    for index, row in enumerate(rows):
        if index >= count:
            raise ValueError('Unexpected extra history epochs')
        if not source and (row['case'] != CASE or row['end'] != END or row['dt'] != dt or row['cycle'] != index):
            raise ValueError('Changed native scope or cycle sequence')
        values = fields(row, source)
        if abs(values[0] - index * dt) > tolerance or values[0] <= previous:
            raise ValueError('Incomplete or nonmonotone original observation grid')
        matrix[index] = values
        previous = values[0]
        seen += 1
    if seen != count or abs(previous - END) > tolerance:
        raise ValueError('Original END5 was not completed')
    matrix.flush()
    del matrix
    temporary.rename(output)
    return dict(case=CASE, end=END, dt=dt, rows=seen, names=NAMES, dtype='<f8',
                cache_sha256=sha(output), every_epoch_retained=True,
                full_case_qualified=False, physical_work_certified=False)


def native(path, output):
    digest = hashlib.sha256()
    stream = sys.stdin.buffer if str(path) == '-' else path.open('rb')
    first = stream.readline()
    if not first.endswith(b'\n'):
        raise ValueError('Complete initial native record required')
    initial = loads(first)

    def rows():
        digest.update(first)
        yield initial
        for line in stream:
            if not line.endswith(b'\n'):
                raise ValueError('Truncated native JSONL record')
            digest.update(line)
            yield loads(line)

    try:
        result = write_cache(rows(), output, initial['dt'])
    finally:
        if str(path) != '-':
            stream.close()
    result.update(input=str(path), input_sha256=digest.hexdigest(), kind='native')
    return result


def records(stream):
    while True:
        marker = stream.read(4)
        if not marker:
            return
        if len(marker) != 4:
            raise ValueError('Truncated sequential-record marker')
        size, = struct.unpack('<I', marker)
        if size > 1024 * 1024:
            raise ValueError('Unexpected HA8 sequential-record size')
        payload = stream.read(size)
        if len(payload) != size or stream.read(4) != marker:
            raise ValueError('Truncated or corrupt sequential record')
        yield payload


def source_rows(stream, dt, *, include_after_end=False):
    iterator = iter(records(stream))
    def required():
        try:
            return next(iterator)
        except StopIteration as error:
            raise ValueError('Incomplete HA8 sequential history') from error
    header = [required() for _ in range(32)]
    integers = lambda data: struct.unpack('<' + 'i' * (len(data) // 4), data)
    elements = [integers(header[i][:4])[0] for i in range(19, 23)]
    nodes = [integers(header[i][:4])[0] for i in range(25, 28)]
    if (len(header[3]) != 92 or integers(header[15][:20]) != (2, 101, 0, 1, 6)
            or integers(header[16][:4]) != (1,) or integers(header[17]) != tuple(range(1, 7))
            or integers(header[18][:20]) != (4, 1, 0, 4, 9)
            or set(map(str, elements)) != BRICKS or integers(header[23]) != (2, 3, 4, 5, 6, 7, 9, 10, 11)
            or integers(header[24][:20]) != (3, 0, 0, 3, 6)
            or set(map(str, nodes)) != NODES or integers(header[28]) != tuple(range(1, 7))
            or integers(header[29][:20]) != (1, 103, 0, 1, 9)
            or integers(header[30][:4]) != (2,) or integers(header[31]) != tuple(range(1, 10))):
        raise ValueError('Original HA8 double-precision history schema changed')
    tolerance = max(1e-12, 8 * round(END / dt) * math.ulp(END))
    for time_record in iterator:
        chunk = [time_record] + [required() for _ in range(5)]
        if list(map(len, chunk)) != [8, 184, 48, 288, 144, 72]:
            raise ValueError('Original HA8 history sample layout changed')
        values = [struct.unpack('<' + 'd' * (len(data) // 8), data) for data in chunk]
        if not include_after_end and values[0][0] > END + tolerance:
            continue
        yield dict(time=values[0][0], global_values=values[1], interface_history=values[2],
            elements={str(node):dict(zip(['SX','SY','SZ','SXY','SYZ','SXZ','DENS','BULK','VOL'],
                                        values[3][i * 9:(i + 1) * 9])) for i, node in enumerate(elements)},
            nodes={str(node):dict(zip(['DX','DY','DZ','VX','VY','VZ'], values[4][i * 6:(i + 1) * 6]))
                   for i, node in enumerate(nodes)}, rigid_history=values[5])


def source(root, output):
    meta = json.loads((root / 'provenance.json').read_text())
    if 'history_sha256' not in meta:
        # Older probes stored final history identity in the reference header,
        # while provenance.json retained the pre-decoding execution metadata.
        with (root / 'reference.json').open() as stream:
            prefix = stream.read(65536)
        marker = prefix.find('"samples":')
        if marker < 0:
            raise ValueError('Bounded original reference metadata header required')
        complete = json.loads(prefix[:marker].rstrip().rstrip(',') + '}')['meta']
        if any(complete.get(key) != value for key, value in meta.items()):
            raise ValueError('Original source execution and decoded metadata disagree')
        meta = complete
    path = root / 'model_00T01'
    digest = sha(path)
    if (meta['normal_termination'] is not True or meta['original_sha256'] != STARTER
            or meta['executables']['engine'] != ENGINE or meta['end_time'] != END
            or meta.get('history_sha256') != digest):
        raise ValueError('Complete pinned original source and unchanged binary history required')
    for filename, key in [('model_00_0000.rad', 'starter_deck_sha256'),
                          ('model_00_0001.rad', 'engine_deck_sha256')]:
        if sha(root / filename) != meta[key]:
            raise ValueError('Executed original source inputs changed')
    with path.open('rb') as stream:
        result = write_cache(source_rows(stream, meta['dt']), output, meta['dt'], source=True)
    result.update(input=str(path), input_sha256=digest, kind='source', source_provenance=meta)
    return result


def compare_arrays(a, b, relative, block_rows=32768, *, end=None):
    if a.shape[1] != 73 or b.shape[1] != 73 or not 0. < relative < 1. or block_rows < 1:
        raise ValueError('All72 histories and positive comparison controls required')
    for matrix in [a, b]:
        previous = -1.
        for index in range(0, len(matrix), block_rows):
            block = matrix[index:index + block_rows]
            if (not np.isfinite(block).all() or block[0, 0] <= previous
                    or not (np.diff(block[:, 0]) > 0.).all()):
                raise ValueError('Finite strictly increasing cached histories required')
            previous = block[-1, 0]
    ta, tb = a[:, 0], b[:, 0]
    if ta[0] != 0. or tb[0] != 0. or min(ta[-1], tb[-1]) <= 0.:
        raise ValueError('Positive complete observation grids required')
    covered_end = min(ta[-1], tb[-1])
    if end is None:
        end = covered_end
    elif not math.isfinite(end) or not 0. < end <= covered_end:
        raise ValueError('Requested comparison END must be covered by both actual trajectories')
    start = 0.
    integrals = []
    while start < end:
        ia, ib = np.searchsorted(ta, start, side='right'), np.searchsorted(tb, start, side='right')
        cut = min(ta[min(ia + block_rows - 1, len(ta) - 1)],
                  tb[min(ib + block_rows - 1, len(tb) - 1)], end)
        if not cut > start:
            raise ValueError('Nonmonotone history cache')
        ja, jb = np.searchsorted(ta, cut, side='right'), np.searchsorted(tb, cut, side='right')
        t = np.union1d(np.union1d(ta[ia:ja], tb[ib:jb]), [start, cut])
        sa, sb = slice(max(0, ia - 1), min(ja + 1, len(a))), slice(max(0, ib - 1), min(jb + 1, len(b)))
        x = np.column_stack([np.interp(t, ta[sa], a[sa, i]) for i in range(1, 73)])
        y = np.column_stack([np.interp(t, tb[sb], b[sb, i]) for i in range(1, 73)])
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Nonfinite cached physical histories')
        error, delta = x - y, np.diff(t)[:, None]
        integrals.append((np.sum(delta * (error[:-1]**2 + error[:-1]*error[1:] + error[1:]**2) / 3., axis=0),
                          np.sum(delta * (y[:-1]**2 + y[:-1]*y[1:] + y[1:]**2) / 3., axis=0)))
        start = cut
    # Only two72-element vectors per block are retained; physical samples remain mapped.
    budgets = {name: math.sqrt(math.fsum(row[0][i] for row in integrals) / end)
               / (relative * math.sqrt(math.fsum(row[1][i] for row in integrals) / end) + 1e-8)
               for i, name in enumerate(NAMES)}
    return dict(passed_histories=sum(value <= 1. for value in budgets.values()), physical_histories=72,
                relative_tolerance=relative, absolute_rms_tolerance=1e-8, budgets=budgets)


def load_cache(path):
    meta = json.loads(path.with_suffix('.meta.json').read_text())
    if (meta['case'] != CASE or meta['end'] != END or meta['names'] != NAMES
            or meta['every_epoch_retained'] is not True
            or meta['full_case_qualified'] is not False or meta['physical_work_certified'] is not False
            or sha(path) != meta['cache_sha256']):
        raise ValueError('Complete unchanged lossless physical history cache required')
    data = np.load(path, mmap_mode='r', allow_pickle=False)
    if data.shape != (meta['rows'], 73) or data.dtype != np.dtype('<f8'):
        raise ValueError('Cache row count or float64 format changed')
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ['native', 'source']:
        sub = commands.add_parser(name)
        sub.add_argument('input', type=Path)
        sub.add_argument('output', type=Path)
    sub = commands.add_parser('compare')
    sub.add_argument('coarse', type=Path)
    sub.add_argument('fine', type=Path)
    sub.add_argument('output', type=Path)
    sub.add_argument('--relative', type=float, default=.001)
    args = parser.parse_args()
    if args.command == 'compare':
        result = compare_arrays(load_cache(args.coarse), load_cache(args.fine), args.relative)
        args.output.write_text(json.dumps(dict(comparison=result, full_case_qualified=False,
            physical_work_certified=False), indent=2, allow_nan=False) + '\n')
        print(result['passed_histories'], 'of72')
    else:
        result = (native if args.command == 'native' else source)(args.input, args.output)
        args.output.with_suffix('.meta.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(result['rows'], 'complete unchanged history epochs')


if __name__ == '__main__':
    main()
