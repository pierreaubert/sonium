#!/usr/bin/env python3
"""Diagnose all original tube histories; never promotes miniqa coverage."""
import argparse
import bisect
import gzip
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'crates/sonium-qa/goldens/miniqa-refined/PYTHON/FUNCT_PYTHON'


def read(path):
    data = Path(path).read_bytes()
    return json.loads(gzip.decompress(data) if data[:2] == b'\x1f\x8b' else data)


def interpolate(times, values, target):
    if not times or len(times) != len(values):
        raise ValueError('empty or inconsistent time history')
    if not all(math.isfinite(v) for v in [*times, *values, *target]):
        raise ValueError('nonfinite history')
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('history times must strictly increase')
    result = []
    for t in target:
        if t < times[0] - 1e-15 or t > times[-1] + 1e-15:
            raise ValueError('comparison requires extrapolation')
        i = bisect.bisect_left(times, t)
        if i == 0:
            result.append(values[0])
        elif i == len(times):
            result.append(values[-1])
        else:
            a = (t - times[i - 1]) / (times[i] - times[i - 1])
            result.append(values[i - 1] + a * (values[i] - values[i - 1]))
    return result


def history_budget(ta, a, tb, b, relative):
    """Existing miniqa gate contract: common-domain union knots, RMS + 1e-8."""
    if len(ta) < 2 or len(tb) < 2 or ta[0] != 0. or tb[0] != 0.:
        raise ValueError('missing full history start')
    end = min(ta[-1], tb[-1])
    grid = sorted(set(t for t in [*ta, *tb] if t <= end))
    x, y = interpolate(ta, a, grid), interpolate(tb, b, grid)
    error = norm = 0.
    for i in range(1, len(grid)):
        weight = 0.5 * (grid[i] - grid[i - 1])
        error += weight * ((x[i] - y[i]) ** 2 + (x[i - 1] - y[i - 1]) ** 2)
        norm += weight * (y[i] ** 2 + y[i - 1] ** 2)
    return math.sqrt(error) / (relative * math.sqrt(norm) + 1e-8 * math.sqrt(end))


def diagnose(native, prefix=""):
    reference = [read(REFERENCE / f'{prefix}{level}_reference.json.gz')
                 for level in ['coarse', 'fine']]
    names = set(reference[0]['channels']) - {'TIME STEP'}
    if len(names) != 52 or names != set(reference[1]['channels']) - {'TIME STEP'}:
        raise ValueError('reference physical channel set changed')
    for run in native:
        if (run['end'] != 0.0015 or run['shells'] != 1000
                or run['free_spatial_dofs'] != 5700
                or len(run['history']) != len(run['physical_history'])):
            raise ValueError('native full spatial/time scope changed')
        if any(set(sample) != names for sample in run['physical_history']):
            raise ValueError('native physical channel set differs')
    end = min(ref['time'][-1] for ref in reference)
    target = sorted(set(t for ref in reference for t in ref['time'] if t <= end))
    channels = {}
    for name in sorted(names):
        raw = [ref['channels'][name] for ref in reference]
        # The same fixed reference-derived scale applies to every pairing.
        scale = max(abs(v) for record in raw for v in record['values'])
        tolerance = min(v['abs_tol'] + v['rel_tol'] * scale for v in raw)
        external = [interpolate(ref['time'], record['values'], target)
                    for ref, record in zip(reference, raw)]
        local = [interpolate([s['time'] for s in run['history']],
                             [s[name] for s in run['physical_history']], target)
                 for run in native]

        def budget(a, b):
            return max(abs(x - y) for x, y in zip(a, b)) / tolerance

        parity = [[budget(n, r) for r in external] for n in local]
        temporal_native = budget(*local)
        temporal_external = budget(*external)
        native_times = [[s['time'] for s in run['history']] for run in native]
        native_values = [[s[name] for s in run['physical_history']] for run in native]
        rms_parity = [[history_budget(native_times[i], native_values[i],
                                      ref['time'], ref['channels'][name]['values'], .01)
                       for ref in reference] for i in range(2)]
        rms_native = history_budget(native_times[0], native_values[0],
                                    native_times[1], native_values[1], .001)
        rms_external = history_budget(reference[0]['time'], raw[0]['values'],
                                      reference[1]['time'], raw[1]['values'], .01)
        channels[name] = {
            'established_rms': {
                'parity_budgets_native_rows_external_columns': rms_parity,
                'native_temporal_budget': rms_native,
                'external_temporal_budget': rms_external,
                'passes_diagnostic': max(rms_native, rms_external,
                                         *(v for row in rms_parity for v in row)) <= 1.,
            },
            'parity_budgets_native_rows_external_columns': parity,
            'native_temporal_budget': temporal_native,
            'external_temporal_budget': temporal_external,
            'passes_diagnostic': max(temporal_native, temporal_external,
                                     *(v for row in parity for v in row)) <= 1.,
        }
    work = [max(abs(s['energy_residual']) for s in run['history']) /
            max(abs(s['external_work']) for s in run['history']) for run in native]
    return {
        'verified': False,
        'description': 'All-channel diagnostic only; permanent native QA gate still required.',
        'physical_channels': len(channels),
        'established_rms_channels_passing': sum(v['established_rms']['passes_diagnostic']
                                               for v in channels.values()),
        'channels_passing_diagnostic': sum(v['passes_diagnostic'] for v in channels.values()),
        'native_work_error': work,
        'native_work_passes': all(v <= 1e-4 for v in work),
        'channels': channels,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('coarse', type=Path)
    parser.add_argument('fine', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-prefix', default='')
    args = parser.parse_args()
    result = diagnose([read(args.coarse), read(args.fine)], args.reference_prefix)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f"{result['channels_passing_diagnostic']}/{result['physical_channels']} physical channels pass")
    print(f"Established RMS: {result['established_rms_channels_passing']}/{result['physical_channels']}")
    print('Failed:', ', '.join(k for k, v in result['channels'].items() if not v['passes_diagnostic']))


if __name__ == '__main__':
    main()
