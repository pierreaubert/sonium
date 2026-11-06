"""Verify inlet-counter rounding from prescribed increments, independently of gas work."""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path

from decode_oc_time_precision import sha


def validate_replay(value, macro_dt, gas_dt):
    if (value['end'] != 40. or value['structural_dt'] != macro_dt or value['gas_dt'] != gas_dt
            or value['macrosteps'] != round(40. / macro_dt)
            or value['gas_or_mechanical_response_used'] is not False
            or value['full_case_qualified'] is not False or value['physical_work_certified'] is not False
            or any(type(value[name]) not in (int, float) or not math.isfinite(value[name])
                   for name in ['reported_inlet', 'actual_increment_sum', 'independent_addition_roundoff', 'roundoff_identity'])
            or abs(value['reported_inlet'] - value['actual_increment_sum']
                   - value['independent_addition_roundoff']) > 1e-9
            or abs(value['roundoff_identity']) > 1e-9 or len(value['examples']) < 40):
        raise ValueError('Complete independent original-input counter replay required')
    nonzero = 0
    for example in value['examples']:
        a, b, c, error = [example[name] for name in ['old_counter', 'increment', 'new_counter', 'roundoff']]
        if any(type(v) not in (float, int) or not math.isfinite(v) for v in [a, b, c, error]):
            raise ValueError('Finite actual addition operands required')
        exact = Fraction(c) - Fraction(a) - Fraction(b)
        if a + b != c or exact != Fraction(error):
            raise ValueError('Actual floating-point addition rounding differs from exact rational arithmetic')
        nonzero += error != 0.
    if nonzero < 10:
        raise ValueError('Nonzero actual large-counter rounding controls required')


def audit(root, coupled_root):
    job = json.loads((root / 'job.json').read_text())
    if (sha(root / 'native') != job['executable_sha256']
            or job['gas_or_mechanical_response_used'] is not False
            or job['full_case_qualified'] is not False or job['physical_work_certified'] is not False):
        raise ValueError('Frozen independent physical-input replay required')
    for name, digest in job['source_sha256'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or sha(root / 'source' / name) != digest:
            raise ValueError('Frozen replay implementation changed')
    if any(sha(Path(name)) != digest for name, digest in job['physical_input_sha256'].items()):
        raise ValueError('Original injector input changed')
    results = {}
    for level, macro_dt, gas_dt in [('coarse', .001, 1.25e-7), ('fine', .0005, 6.25e-8)]:
        value = json.loads((root / (level + '.json')).read_text())
        validate_replay(value, macro_dt, gas_dt)
        comparisons = {}
        for law in ['law19', 'law58']:
            run = coupled_root / law / level
            native = json.loads((run / 'summary.log').read_text().splitlines()[0])
            if (native['end'] != 40. or native['gas_steps'] != value['microsteps']
                    or native['structural_steps'] != value['macrosteps']
                    or native['gas_work']['injection_enthalpy'] != value['reported_inlet']
                    or (run / 'exit-status').read_text().strip() != '0'):
                raise ValueError('Replay does not reproduce the completed actual coupled counter exactly')
            remaining = native['gas_work']['component_closure'] + value['independent_addition_roundoff']
            comparisons[law] = dict(reported_counter_bit_exact=True,
                previous_gas_closure=native['gas_work']['component_closure'],
                closure_after_inlet_rounding_only=remaining,
                remaining_exceeds_absolute_1e_minus_8=abs(remaining) > 1e-8,
                coupled_summary_sha256=sha(run / 'summary.log'))
        results[level] = dict(replay=value, comparisons=comparisons,
                              replay_sha256=sha(root / (level + '.json')))
    return dict(results=results, full_case_qualified=False, physical_work_certified=False,
                scope='FullEND40 prescribed-input additions only; no gas/mechanical response used. '
                      'Exact rational controls validate independently measured counter rounding. '
                      'Residual remaining after this correction is explicitly retained, not qualified.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--coupled-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root, args.coupled_root)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print({key: value['replay']['independent_addition_roundoff'] for key, value in result['results'].items()})
