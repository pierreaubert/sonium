"""Validate operation-derived gas arithmetic certificates against exact rational expressions."""
import argparse
from fractions import Fraction as F
import json
import math
from pathlib import Path

EPS = 2.**-52


def finite(value):
    """Reject nonfinite input before comparisons can silently accept NaN."""
    if isinstance(value, dict):
        for item in value.values():
            finite(item)
    elif isinstance(value, list):
        for item in value:
            finite(item)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Finite thermal arithmetic evidence required')


def check(actual, expected, bound, name):
    if not math.isfinite(actual) or abs(F(actual) - expected) > F(bound):
        raise ValueError('Independent exact arithmetic rejected ' + name)
    return float(abs(F(actual) - expected))


def control(value):
    finite(value)
    old, new = value['old'], value['new']
    cert = value['certificate']
    t, tn = F(old['temperature']), F(new['temperature'])
    dv = F(value['new_volume'] - value['old_volume'])
    masses = list(map(F, new['masses']))
    cvs, us = list(map(F, value['cv'])), list(map(F, value['u_over_t']))
    dm = [F(max(value['sample_levels'][i] - old['levels'][i], 0.)) for i in range(5)]
    loss = [F(rate * value['dt']) for rate in value['out_mass_rates']]
    inlet = [F(float(dm[i]) * value['sample_enthalpies'][i]) for i in range(5)]
    outlet = [F(rate * value['dt']) for rate in value['out_energy_rates']]
    left = sum((masses[i] * cvs[i] for i in range(6)), F(0))
    left += F(1, 2) * F(new['rnm']) * dv / F(value['new_volume'])
    right = sum(inlet, F(0)) - sum(outlet, F(0))
    right += sum((masses[i] * cvs[i] * t for i in range(6)), F(0))
    right -= sum((((dm[i - 1] if i else F(0)) - loss[i]) * t * us[i] for i in range(6)), F(0))
    right -= F(1, 2) * t * F(old['rnm']) * dv / F(value['old_volume'])
    # The propagated error arithmetic has only second-order rounding of the
    # error terms themselves. This bound is far below a single source-operation ULP.
    bound = 16384 * EPS**2 * max(1., abs(float(left)), abs(float(right)))
    errors = {}
    errors['left'] = check(cert['left']['error'], F(cert['left']['value']) - left, bound, 'left coefficient error')
    errors['right'] = check(cert['right']['error'], F(cert['right']['value']) - right, bound, 'right coefficient error')
    if cert['temperature'] != new['temperature'] or cert['right']['value'] / cert['left']['value'] != new['temperature']:
        raise ValueError('Changed source temperature projection')
    errors['projection'] = check(cert['projection'], left * tn - right, bound, 'temperature projection work')
    expected_inlet_rounding = F(new['inlet_counter']) - F(old['inlet_counter']) - sum(inlet, F(0))
    errors['inlet'] = check(cert['inlet_roundoff'], expected_inlet_rounding,
        16384 * EPS**2 * max(1., abs(old['inlet_counter']), abs(new['inlet_counter'])), 'inlet additions')
    inlet_actual = (new['inlet_counter'] - old['inlet_counter']) - cert['inlet_roundoff']
    outlet_actual = 0.
    for rate in value['out_energy_rates']:
        outlet_actual += rate
    outlet_actual *= value['dt']
    flux = -(F(inlet_actual) - sum(inlet, F(0))) + F(outlet_actual) - sum(outlet, F(0))
    errors['flux'] = check(cert['flux_evaluation'], flux,
        16384 * EPS**2 * max(1e-300, abs(float(sum(inlet, F(0)))), abs(float(sum(outlet, F(0))))), 'flux evaluation')
    exact_work = F(1, 2) * (F(old['rnm']) * t / F(value['old_volume'])
        + F(new['rnm']) * tn / F(value['new_volume'])) * dv
    observed_work = .5 * (old['pressure'] + new['pressure']) * float(dv)
    errors['pressure'] = check(cert['pressure_work'], F(observed_work) - exact_work,
        16384 * EPS**2 * max(1e-300, abs(observed_work)), 'pressure-volume evaluation')
    caloric, caloric_scale = F(0), F(0)
    for i in range(6):
        a, b, c, d, e, f = map(F, value['cp'][i])
        r = F(value['constants'][i])
        u = (a-r)*t + b*t*t/2 + c*t**3/3 + d*t**4/4 - e/t + f*t**5/5
        cv = (a-r) + b*t + c*t*t + d*t**3 + e/(t*t) + f*t**4
        requested = (dm[i-1] if i else F(0)) - loss[i]
        caloric += requested * (u-t*us[i]) + masses[i]*(cv-cvs[i])*(tn-t)
        caloric_scale += ((dm[i-1] if i else F(0)) + loss[i]) * abs(u)
        caloric_scale += masses[i] * abs(tn-t) * abs(cv)
    errors['caloric'] = check(cert['caloric_evaluation'], caloric,
        1024 * EPS * max(1e-300, float(caloric_scale)), 'caloric polynomial evaluation')
    if abs(cert['work'] - math.fsum(cert[key] for key in ['projection','caloric_evaluation','pressure_work','flux_evaluation'])) > bound:
        raise ValueError('Complete operation-derived thermal work required')
    return errors


def audit(path):
    value = json.loads(path.read_text())
    finite(value)
    if (value['steps'] != 200000 or len(value['controls']) != 8
            or value['full_case_qualified'] is not False or value['physical_work_certified'] is not False):
        raise ValueError('Complete unqualified controlled gas arithmetic experiment required')
    errors = [control(row) for row in value['controls']]
    if abs(value['ledger']['component_closure']) > 1e-12:
        raise ValueError('Controlled gas work does not close after independent arithmetic accounting')
    return dict(experiment=value, exact_rational_errors=errors, full_case_qualified=False,
                physical_work_certified=False,
                scope='Exact rational coefficient/projection/flux/EOS checks on actual controlled gas updates. '
                      'Certificates derive from individual arithmetic operations; no gas energy residual enters their calculation.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = audit(args.input)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print('Exact rational controls passed;', result['experiment']['ledger']['component_closure'])
