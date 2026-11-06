"""Recover every staged binary epoch before merging restart histories."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from decode_oc_time_precision import CONVERTER_SHA, SHIM, sha, verify


def names(header):
    titles = [re.sub(r' var [0-9]+$', '', ' '.join(cell.split())) for cell in header[1:]]
    counts, seen = Counter(titles), Counter()
    result = []
    for title in titles:
        seen[title] += 1
        result.append(title + (' ~' + str(seen[title]) if counts[title] > 1 else ''))
    if len(set(result)) != len(result):
        raise ValueError('Distinct original channel names required')
    return result


def decode(scratch, original, converter, output):
    if sha(converter) != CONVERTER_SHA:
        raise ValueError('Pinned original converter required')
    histories = sorted(scratch.glob('*T[0-9][0-9]'))
    if len(histories) < 2:
        raise ValueError('Multiple complete raw restart histories required')
    original_doc = json.loads(original.read_text())
    output.mkdir(exist_ok=False, parents=True)
    work = output / 'work'
    work.mkdir()
    shim = output / 'format_precision.c'
    shim.write_text(SHIM)
    library = output / 'format_precision.so'
    subprocess.run(['cc', '-O2', '-Wall', '-Wextra', '-Werror', '-fPIC', '-shared',
                    str(shim), '-o', str(library)], check=True)
    for title in scratch.glob('*_TITLES'):
        shutil.copy2(title, work / title.name)
    environment = os.environ.copy()
    environment.update(LC_ALL='C', LD_PRELOAD=str(library.resolve()))
    columns, blocks, stages = None, [], []
    for history in histories:
        local = work / history.name
        shutil.copy2(history, local)
        process = subprocess.run([str(converter.resolve()), local.name], cwd=work,
                                 env=environment, capture_output=True, text=True, check=True)
        (output / (history.name + '-converter.log')).write_text(process.stdout + process.stderr)
        legacy, precise = history.with_name(history.name + '.csv'), local.with_name(local.name + '.csv')
        with legacy.open() as stream:
            header = next(csv.reader(stream))
        current_names = names(header)
        if set(current_names) != set(original_doc['channels']):
            raise ValueError('Every original channel required at each stage')
        if columns is not None and columns != current_names:
            raise ValueError('Restart channel ordering changed')
        columns = current_names
        old = np.loadtxt(legacy, delimiter=',', skiprows=1, ndmin=2)
        times, count = verify(legacy, precise, old[:, 0])
        if old.shape != (len(times), len(columns) + 1):
            raise ValueError('Complete original stage rows required')
        if sha(history) != sha(local):
            raise ValueError('Raw history changed')
        old[:, 0] = times
        # Decide restart overlap from actual binary epochs. Rounded CSV times
        # can otherwise discard thousands of distinct fine-step observations.
        start = 0 if not blocks else int(np.searchsorted(old[:, 0], blocks[-1][-1, 0], side='right'))
        if start > 1 or start >= len(old):
            raise ValueError('Only a repeated physical restart boundary may be removed')
        blocks.append(old[start:])
        stages.append(dict(history=history.name, raw_sha256=sha(history),
                           legacy_csv_sha256=sha(legacy), precise_csv_sha256=sha(precise),
                           raw_samples=len(times), repeated_boundary_rows=start,
                           legacy_numeric_values_reproduced=count))
    data = np.concatenate(blocks)
    if data[0, 0] != 0. or not np.isfinite(data).all() or not (np.diff(data[:, 0]) > 0.).all():
        raise ValueError('Distinct finite complete actual epochs required')
    np.save(output / 'histories.npy', data)
    proof = dict(case=original_doc['case'], samples=len(data), channel_names=columns,
                 stages=stages, original_harvest_sha256=sha(original),
                 converter_sha256=sha(converter), shim_source_sha256=sha(shim),
                 shim_library_sha256=sha(library), histories_sha256=sha(output / 'histories.npy'),
                 full_case_qualified=False, physical_work_certified=False,
                 scope='Every raw stage row roundtrips to its legacy printed values. '
                       'Only timestamps gain precision; binary restart boundaries determine merging. '
                       'Epochs lost by the earlier rounded-time merge are recovered from raw histories.')
    (output / 'decode.json').write_text(json.dumps(proof, indent=2) + '\n')
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ['scratch', 'original', 'converter', 'output']:
        parser.add_argument(argument, type=Path)
    arguments = parser.parse_args()
    result = decode(arguments.scratch, arguments.original, arguments.converter, arguments.output)
    print(result['samples'], 'actual binary epochs retained across', len(result['stages']), 'stages')
