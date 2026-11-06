"""Retain every complete TYPE25 source epoch without changing scientific admission."""
import argparse
import io
import json
import math
from pathlib import Path
import struct

import numpy as np

from compact_type25_histories import CASE, END, NAMES, fields, records, sha, source_rows

LAYOUT = [('time', 1), ('global', 23), ('interface', 6),
          ('elements', 36), ('nodes', 18), ('rigid', 9)]
# Keep both source and output blocks within roughly12MiB of working memory.
BLOCK_ROWS = 8192


def frame_dtype():
    names, formats, offsets, position = [], [], [], 0
    for name, count in LAYOUT:
        names.extend([name+'_begin', name, name+'_end'])
        formats.extend(['<u4', '<f8' if count == 1 else ('<f8', count), '<u4'])
        offsets.extend([position, position+4, position+4+8*count])
        position += 8*count+8
    return np.dtype(dict(names=names, formats=formats, offsets=offsets, itemsize=position))


def retain(path, output, cap, expected_cycles, *, block_rows=BLOCK_ROWS):
    """Check and copy all complete frames; never infer native process completion."""
    if (type(cap) not in (int, float) or not math.isfinite(cap) or cap <= 0.
            or type(expected_cycles) is not int or expected_cycles < 2
            or type(block_rows) is not int or block_rows <= 0):
        raise ValueError('Finite positive cap,actual completed cycle count and positive block size required')
    temporary = output.with_suffix('.npy.partial')
    if any(p.exists() for p in [output, temporary, output.with_suffix('.meta.json')]):
        raise ValueError('Unused retention output paths required')
    initial = path.stat()
    with path.open('rb') as stream:
        iterator = records(stream)
        try:
            header = [next(iterator) for _ in range(32)]
        except StopIteration as error:
            raise ValueError('Complete original HA8 header required') from error
        offset = stream.tell()
        stream.seek(0)
        header_bytes = stream.read(offset)
        first = stream.read(frame_dtype().itemsize)
    if len(first) != frame_dtype().itemsize:
        raise ValueError('At least one complete source force epoch required')
    # The existing decoder remains authoritative for the entire header schema.
    next(source_rows(io.BytesIO(header_bytes+first), cap, include_after_end=True))
    dtype = frame_dtype()
    payload = initial.st_size-offset
    if payload <= 0 or payload % dtype.itemsize or payload//dtype.itemsize != expected_cycles:
        raise ValueError('Exactly every complete engine force epoch required;no trailing partial frame')
    count = payload//dtype.itemsize
    frames = np.memmap(path, mode='r', offset=offset, dtype=dtype, shape=(count,))
    elements = [str(struct.unpack('<i', header[i][:4])[0]) for i in range(19, 23)]
    nodes = [str(struct.unpack('<i', header[i][:4])[0]) for i in range(25, 28)]
    columns = {'internal_energy': ('global', 0), 'kinetic': ('global', 1),
               'external_work': ('global', 8)}
    for key, ids, names in [('elements', elements, ['SX','SY','SZ','SXY','SYZ','SXZ','DENS','BULK','VOL']),
                            ('nodes', nodes, ['DX','DY','DZ','VX','VY','VZ'])]:
        for i, identifier in enumerate(ids):
            for j, name in enumerate(names):
                columns[f'{key}/{identifier}/{name}'] = (key, len(names)*i+j)
    for key, width in [('interface', 6), ('rigid', 9)]:
        columns.update({f'{key}_history/{i+1}': (key, i) for i in range(width)})
    if set(columns) != set(NAMES):
        raise ValueError('Exactly all72 physical history fields required')
    # Exclusive creation prevents concurrent retainers from replacing a cache.
    with temporary.open('xb'):
        pass
    destination = None
    previous, maximum = None, 0.
    try:
        destination = np.lib.format.open_memmap(temporary, mode='w+', dtype='<f8', shape=(count, 73))
        with path.open('rb') as scalar:
            for start in range(0, count, block_rows):
                stop = min(start+block_rows, count)
                block = frames[start:stop]
                for name, width in LAYOUT:
                    if not ((block[name+'_begin'] == 8*width).all()
                            and (block[name+'_end'] == 8*width).all()):
                        raise ValueError('Corrupt sequential-record marker inside source history')
                values = np.empty((stop-start, 73), dtype='<f8')
                values[:, 0] = block['time']
                for index, name in enumerate(NAMES, 1):
                    key, component = columns[name]
                    values[:, index] = block[key][:, component]
                if not np.isfinite(values).all():
                    raise ValueError('Every retained physical field must be finite')
                times = values[:, 0]
                if previous is None and times[0] != 0.:
                    raise ValueError('Original initial force epoch required')
                intervals = np.diff(times) if previous is None else np.diff(np.concatenate(([previous], times)))
                if intervals.size:
                    if (intervals <= 0.).any() or (intervals > cap+2*math.ulp(END+cap)).any():
                        raise ValueError('Every actual time interval must be monotone and within its cap')
                    maximum = max(maximum, float(intervals.max()))
                # Cross-check both endpoints of every block with the scalar parser.
                for index in sorted({start, stop-1}):
                    scalar.seek(offset+dtype.itemsize*index)
                    row = next(source_rows(io.BytesIO(header_bytes+scalar.read(dtype.itemsize)),
                                           cap, include_after_end=True))
                    reference = np.asarray(fields(row, source=True), dtype='<f8')
                    if reference.tobytes() != values[index-start].tobytes():
                        raise ValueError('Vector field mapping differs from the scalar decoder')
                destination[start:stop] = values
                previous = float(times[-1])
        if not END <= previous <= END+cap+2*math.ulp(END+cap):
            raise ValueError('Complete original END5 coverage required')
        identity = sha(path)
        final = path.stat()
        if (final.st_size, final.st_mtime_ns) != (initial.st_size, initial.st_mtime_ns):
            raise ValueError('Source changed during retention;live prefixes cannot be admitted')
        destination.flush()
        del destination
        destination = None
        temporary.rename(output)
    except BaseException:
        if destination is not None:
            del destination
        temporary.unlink(missing_ok=True)
        raise
    return dict(case=CASE, end=END, maximum_dt=cap, rows=count, names=NAMES, dtype='<f8',
                actual_last_epoch=previous, actual_maximum_step=maximum,
                cache_sha256=sha(output), input=str(path), input_sha256=identity,
                every_epoch_retained=True, all_sequential_record_markers_checked=True,
                every_block_endpoints_scalar_decoder_bit_exact=True,
                grid='actual adaptive force epochs',
                decoder_script_sha256=sha(Path(__file__)),
                scalar_schema_script_sha256=sha(Path(source_rows.__code__.co_filename)),
                source_process_completion_verified=False, full_case_qualified=False,
                physical_work_certified=False,
                scope='Lossless complete raw-history retention only. Original physical input,engine '
                      'identity,normal process completion,all72 convergence budgets and independent '
                      'native work remain separate admission requirements.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cap', type=float, required=True)
    parser.add_argument('--expected-cycles', type=int, required=True)
    args = parser.parse_args()
    result = retain(args.input, args.output, args.cap, args.expected_cycles)
    args.output.with_suffix('.meta.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result), flush=True)
