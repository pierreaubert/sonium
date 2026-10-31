"""Stream full TYPE25 reference refinement diagnostics without promoting coverage."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def samples(path):
    """Read the indented reference format emitted by the TYPE25 probe."""
    with path.open() as stream:
        header = []
        for line in stream:
            if line == '  "samples": [\n':
                break
            header.append(line)
        else:
            raise ValueError('Missing samples array')
        meta = json.loads(''.join(header).rstrip().removesuffix(',') + '\n}')['meta']
        yield meta
        buffer = []
        for line in stream:
            if line == '  ]\n':
                if buffer or stream.read().strip() != '}':
                    raise ValueError('Incomplete sample or unexpected trailing data')
                return
            buffer.append(line)
            if line in ('    },\n', '    }\n'):
                yield json.loads(''.join(buffer).rstrip().removesuffix(','))
                buffer = []
        raise ValueError('Missing samples-array terminator')


def fields(sample):
    result = {f'node:{node}:{field}': value
              for node, data in sample['nodes'].items() for field, value in data.items()}
    for index, value in enumerate(sample['global_values']):
        if index != 6:  # The deliberately changed timestep is not a physical history.
            result[f'global:{index}'] = value
    for element, data in sample.get('elements', {}).items():
        result.update({f'element:{element}:{field}': value for field, value in data.items()})
    return result


def compare(coarse_path, fine_path):
    coarse, fine = samples(coarse_path), samples(fine_path)
    cm, fm = next(coarse), next(fine)
    dt, end = cm['dt'], cm['end_time']
    if end != 5 or fm['end_time'] != end or dt != 2 * fm['dt']:
        raise ValueError('Expected complete END=5 runs with a 2:1 refinement')
    count = round(end / dt)
    tolerance = max(1e-12, 8 * (2 * count) * math.ulp(end))
    if tolerance >= fm['dt'] / 4:
        raise ValueError('Clock error bound too large')
    stats = {}
    previous = None
    for index in range(count + 1):
        c = next(coarse)
        if index:
            midpoint = next(fine)
            if abs(midpoint['time'] - (index - .5) * dt) >= tolerance:
                raise ValueError('Fine midpoint off the expected time grid')
        f = next(fine)
        if any(abs(row['time'] - index * dt) >= tolerance for row in (c, f)):
            raise ValueError('Sample off the expected time grid')
        cf, ff = fields(c), fields(f)
        if cf.keys() != ff.keys() or (stats and cf.keys() != stats.keys()):
            raise ValueError('Physical field set changed')
        current = {}
        for key in cf:
            if not math.isfinite(cf[key]) or not math.isfinite(ff[key]):
                raise ValueError(f'Nonfinite {key}')
            error = cf[key] - ff[key]
            current[key] = (error, ff[key])
            stat = stats.setdefault(key, dict(max_abs=0., error_integral=0.,
                                             reference_integral=0., reference_peak=0.))
            stat['max_abs'] = max(stat['max_abs'], abs(error))
            stat['reference_peak'] = max(stat['reference_peak'], abs(ff[key]))
            if previous is not None:
                pe, pv = previous[key]
                stat['error_integral'] += .5 * dt * (pe * pe + error * error)
                stat['reference_integral'] += .5 * dt * (pv * pv + ff[key] * ff[key])
        previous = current
    if next(coarse, None) is not None or next(fine, None) is not None:
        raise ValueError('Unexpected additional samples')
    for stat in stats.values():
        stat['rms'] = math.sqrt(stat['error_integral'] / end)
        norm = stat['reference_integral']
        stat['relative_l2'] = math.sqrt(stat['error_integral'] / norm) if norm else None
    def digest(path):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(verified=False, description=__doc__,
                comparison='Trapezoidal time integrals on coarse knots; no pass criterion applied',
                coarse_dt=dt, fine_dt=fm['dt'], end_time=end, samples=count + 1,
                reference_sha256=dict(coarse=digest(coarse_path), fine=digest(fine_path)),
                metrics=stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scratch', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = compare(args.scratch / 'coarse/reference.json', args.scratch / 'fine/reference.json')
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print({key: value['relative_l2'] for key, value in result['metrics'].items()
           if key.startswith('node:13:')})
