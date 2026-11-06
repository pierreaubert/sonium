"""Independent finite caloric-energy audit of pinned AIRBAGA1 observations."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct

from probe_leak_nodal_startup import PIN

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT/'crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/thermo_source.json.gz'
SHA = 'e5c061db681956b3ea723e7499ce3f5ae420262143a88c0945a80524d4feccac'


def real(value):
    return struct.unpack('f', struct.pack('f', value))[0]


def gases():
    # HM_READ_MATGAS default-real molar constants, converted to kg/mm/ms.
    values = [(.02896, [26.789065, .0077213, -1.8027e-6, 1.4705e-10, 1.1359e4, 0.]),
              (.02801, [26.092, .0082188, -1.9761e-6, 1.5927e-10, 4.4434e4, 0.]),
              (.04401, [24.99735, .055187, -3.3691e-5, 7.9484e-9, -1.3664e5, 0.]),
              (.01802, [30.092, .0068325, 6.7934e-6, -2.5345e-9, 8.2139e4, 0.]),
              (.00202, [33.066178, -.011363, 1.1433e-5, -2.7729e-9, -1.5856e5, 0.])]
    return [(tuple(real(x)/real(mass) for x in coefficients), real(8.314472)/real(mass))
            for mass, coefficients in values]


def internal(gas, temperature):
    cp, constant = gas
    a, b, c, d, e, f = cp
    t = temperature
    return (a-constant)*t + b*t*t/2 + c*t**3/3 + d*t**4/4 - e/t + f*t**5/5


def caloric_increment(gas, old, new):
    """Exact integral of cv without subtracting nearby primitive values."""
    cp, constant = gas
    a, b, c, d, e, f = cp
    delta = new-old
    polynomial = math.fsum([a-constant, b*(new+old)/2,
        c*(new*new+new*old+old*old)/3,
        d*(new**3+new*new*old+new*old*old+old**3)/4,
        e/(old*new), f*sum(new**(4-k)*old**k for k in range(5))/5])
    return delta*polynomial


def linearization_defect(gas, old, new):
    """Integrate cv(T)-cv(old) independently, factoring (new-old)^2."""
    cp, _ = gas
    _, b, c, d, e, f = cp
    delta = new-old
    return delta*delta*math.fsum([b/2, c*(old+delta/3),
        d*(1.5*old*old+old*delta+delta*delta/4), -e/(old*old*new),
        f*(2*old**3+2*old*old*delta+old*delta*delta+delta**3/5)])


def step_work(old, new, volume_change, losses, dt, species):
    if (len(old) != 21 or len(new) != 21 or len(losses) != 6 or len(species) != 6
            or any(not math.isfinite(x) for x in [*old, *new, volume_change, *losses, dt])
            or old[1] <= 0. or new[1] <= 0. or dt < 0.
            or any(x < 0. for x in losses)):
        raise ValueError('Finite complete positive gas state and lagged enthalpy losses required')
    old_mass, new_mass = [old[6], *old[11:16]], [new[6], *new[11:16]]
    if any(x < 0. for x in old_mass+new_mass):
        raise ValueError('Nonnegative complete species masses required')
    # Exact finite U change = species transfer at old temperature plus exact
    # integral of cv for the final mixture. This never uses reported gas work.
    energy = math.fsum((b-a)*internal(g, old[1]) + b*caloric_increment(g, old[1], new[1])
                      for a, b, g in zip(old_mass, new_mass, species, strict=True))
    defect = math.fsum(m*linearization_defect(g, old[1], new[1])
                       for m, g in zip(new_mass, species, strict=True))
    inlet = new[9]-old[9]
    outlet = math.fsum(losses)*dt
    pressure_work = .5*(old[0]+new[0])*volume_change
    raw = math.fsum([energy, -inlet, outlet, pressure_work])
    closure = raw-defect
    scale = max(1., abs(energy), abs(inlet), abs(outlet), abs(pressure_work), abs(defect))
    if not math.isfinite(closure) or abs(closure)/scale > 1e-10:
        raise ValueError('Independent caloric-energy components do not close')
    mass_error = max(abs(math.fsum(new_mass)-new[2]), abs(math.fsum(old_mass)-old[2]))
    if mass_error > 1e-14:
        raise ValueError('Species mass does not match total gas mass')
    return dict(exact_internal_energy_change=energy, injection_enthalpy=inlet,
                outlet_enthalpy=outlet, absolute_pressure_volume_work=pressure_work,
                raw_first_law_residual=raw, caloric_linearization_defect=defect,
                independent_component_closure=closure, scaled_closure=abs(closure)/scale,
                species_mass_error=mass_error)


def analyze(data):
    if (data['commit'] != PIN or data['full_case_qualified'] is not False
            or data['physical_work_certified'] is not False or data['updates'] != 1328
            or len(data['histories']) != 8):
        raise ValueError('Complete pinned controlled gas source scope required')
    species = gases()
    # AIR initial bucket followed by original AIR,N2,CO2,H2O,H2 injector buckets.
    species = [species[0], *species]
    reports = []
    for history in data['histories']:
        steps = history['steps']
        if len(steps) != 166 or steps[0]['dt'] != 0.:
            raise ValueError('All166 controlled force epochs required')
        rows = []
        for old, new in zip(steps, steps[1:]):
            rows.append(step_work(old['response'], new['response'], new['volume']-old['volume'],
                                  new['out_energy_rate'], new['dt'], species))
        reports.append(dict(mode=history['mode'], losses=history['losses'], checked_drifts=len(rows),
            cumulative_raw_first_law_residual=math.fsum(r['raw_first_law_residual'] for r in rows),
            cumulative_caloric_linearization_defect=math.fsum(r['caloric_linearization_defect'] for r in rows),
            maximum_scaled_closure=max(r['scaled_closure'] for r in rows),
            maximum_species_mass_error=max(r['species_mass_error'] for r in rows)))
    return dict(commit=PIN, full_case_qualified=False, physical_work_certified=False,
        source_response_drives_motion=False, controlled_histories=8, checked_drifts=1320,
        results=reports, scope='Independent exact finite caloric-energy and species-mass audit of '
        'controlled source observations. Analytic cv integration exposes the source temperature '
        'linearization defect separately from absolute pressure work and lagged species enthalpy '
        'losses. No global residual counterterm, actual coupled-trajectory or full-case certification.')


def audit():
    raw = FIXTURE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError('Pinned complete source fixture changed')
    result = analyze(json.loads(gzip.decompress(raw)))
    result.update(source=str(FIXTURE.relative_to(ROOT)), source_sha256=SHA)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = audit()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(max(r['maximum_scaled_closure'] for r in result['results']))
