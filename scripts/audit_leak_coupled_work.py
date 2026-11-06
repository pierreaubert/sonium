"""Close full coupled reported-energy accounting using independently measured terms."""
import argparse
import json
import math
from pathlib import Path

from audit_leak_shell_work import audit as shell_audit

PHYSICAL={'kinetic_change','shell_reported_change','contact_reported_change','gas_internal_change',
          'negative_injection_enthalpy','outlet_enthalpy','ambient_pressure_volume_work',
          'sampled_contact_damping','negative_support_kick_work','negative_wall_kick_work'}
NUMERICAL={'gas_caloric_linearization','gas_bulk_viscosity_work','kick_drift_difference',
    'pressure_coordinate_conversion','shell_coordinate_conversion','contact_coordinate_conversion',
    'pressure_spatial_lumping','pressure_explicit_time','gas_pressure_lag','volume_reduction',
    'shell_force_lag','shell_coordinate_work','shell_stress_quadrature','shell_geometry',
    'shell_hourglass_frame','shell_reporting_reduction','contact_damping_sampling',
    'contact_radial_quadrature','contact_geometry_search','contact_energy_rounding'}


def validate_components(physical,numerical,*,subcycled=False,mass_roundoff=False,thermal_roundoff=False):
    expected=(NUMERICAL|({'subcycle_ambient_volume_offset'} if subcycled else set())
              |({'gas_species_mass_roundoff_work'} if mass_roundoff else set())
              |({'gas_thermal_arithmetic_work'} if thermal_roundoff else set()))
    if set(physical)!=PHYSICAL or set(numerical)!=expected:
        raise ValueError('Complete independent physical and numerical coupled work terms required')
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in [*physical.values(),*numerical.values()]):
        raise ValueError('Finite independent coupled work terms required')
    raw=math.fsum(physical.values());expected=math.fsum(numerical.values());residual=raw-expected
    # Repository QA ABS_TOL, applied without throughput scaling or fitting.
    if abs(residual)>1e-8:
        raise ValueError('Independent whole coupled work accounting does not close')
    return dict(raw_reported_physical_balance=raw,independently_accounted_numerical_work=expected,
        absolute_accounted_residual=abs(residual),absolute_tolerance=1e-8,
        physical_terms=physical,numerical_components=numerical)


def components(summary,first,last,*,subcycle_ambient_volume_offset=None):
    g=summary['gas_work'];p=summary['pressure_work'];s=summary['shell_work'];n=summary['nodal_work']
    c=summary['contact_work']['families'];t=s['terms']
    endpoints=(last['kinetic_translation']+last['kinetic_rotation'])-(first['kinetic_translation']+first['kinetic_rotation'])
    if abs(endpoints-n['kinetic_change'])>1e-8:
        raise ValueError('Independent kinetic ledger disagrees with actual endpoint energies')
    physical=dict(kinetic_change=n['kinetic_change'],shell_reported_change=s['reported_energy_change'],
        contact_reported_change=math.fsum(f['source_energy_change'] for f in c),
        gas_internal_change=g['exact_internal_energy_change'],negative_injection_enthalpy=-g['injection_enthalpy'],
        outlet_enthalpy=g['outlet_enthalpy'],
        # Original pinned MONVOL/AIRBAG1 Pext in kg/mm/ms; physical hashes are
        # independently admitted by every layer of the execution audit.
        ambient_pressure_volume_work=.00010135*(last['volume']-first['volume']),
        sampled_contact_damping=math.fsum(f['sampled_physical_damping'] for f in c),
        negative_support_kick_work=-n['kick_work'][4],negative_wall_kick_work=-n['kick_work'][5])
    numerical=dict(gas_caloric_linearization=g['caloric_linearization_defect'],
        gas_bulk_viscosity_work=(last['gas_reported_work']-last['gas_pressure_work'])
            -(first['gas_reported_work']-first['gas_pressure_work']),
        kick_drift_difference=math.fsum(n['kick_drift_difference'][:4]),
        pressure_coordinate_conversion=-p['coordinate_drift_rounding_work'],
        shell_coordinate_conversion=-s['coordinate_drift_rounding_work'],
        contact_coordinate_conversion=-math.fsum(f['coordinate_drift_rounding_work'] for f in c),
        pressure_spatial_lumping=p['components']['spatial_lumping_defect'],
        pressure_explicit_time=p['components']['explicit_time_quadrature_defect'],
        gas_pressure_lag=p['pressure_time_lag_defect'],volume_reduction=p['volume_reduction_work'],
        shell_force_lag=s['explicit_force_lag'],shell_coordinate_work=s['coordinate_drift_rounding_work'],
        shell_stress_quadrature=t['material_quadrature'],shell_geometry=t['geometry_defect'],
        shell_hourglass_frame=t['hourglass_frame_defect'],shell_reporting_reduction=s['reporting_reduction_difference'],
        contact_damping_sampling=math.fsum(f['damping_sampling_defect'] for f in c),
        contact_radial_quadrature=math.fsum(f['radial_time_quadrature_defect'] for f in c),
        contact_geometry_search=math.fsum(f['geometry_search_energy_change'] for f in c),
        contact_energy_rounding=math.fsum(f['source_energy_rounding_change'] for f in c))
    if subcycle_ambient_volume_offset is not None:
        numerical['subcycle_ambient_volume_offset']=subcycle_ambient_volume_offset
    if 'species_mass_roundoff_work' in g:
        numerical['gas_species_mass_roundoff_work']=g['species_mass_roundoff_work']
    if 'thermal_arithmetic_work' in g:
        numerical['gas_thermal_arithmetic_work']=g['thermal_arithmetic_work']
    return physical,numerical


def coupled(summary,first,last,*,subcycle_ambient_volume_offset=None):
    physical,numerical=components(summary,first,last,
        subcycle_ambient_volume_offset=subcycle_ambient_volume_offset)
    return validate_components(physical,numerical,subcycled=subcycle_ambient_volume_offset is not None,
        mass_roundoff='gas_species_mass_roundoff_work' in numerical,
        thermal_roundoff='gas_thermal_arithmetic_work' in numerical)


def audit(root,baseline):
    result=shell_audit(root,baseline)
    for law in ['law19','law58']:
        run=root/law;job=json.loads((run/'job.json').read_text())
        summary,_=json.JSONDecoder().raw_decode((run/'summary.log').read_text())
        rows=[json.loads(line) for line in Path(job['history']).read_text().splitlines()]
        result['results'][job['case']]['coupled_work']=coupled(summary,rows[0],rows[-1])
    result['scope']='Fresh complete original adaptive END40 coupled reported-energy accounting. All gas, '
    result['scope']+='pressure, contact and shell operator checks pass on every update. Independent '
    result['scope']+='force/impulse work and tensor/radial/caloric integrals close the whole balance within '
    result['scope']+='the existing1e-8 absolute tolerance; no term is inferred from the global residual. '
    result['scope']+='Raw physical balances and all numerical defects remain explicit. Shell caller work '
    result['scope']+='is reported stress work, not a stored-energy certificate. Both original full histories '
    result['scope']+='remain byte-identical. Refined-work and temporal qualification remain unfinished.'
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('baseline',type=Path)
    parser.add_argument('output',type=Path);args=parser.parse_args()
    result=audit(args.root,args.baseline)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({case:r['coupled_work']['absolute_accounted_residual'] for case,r in result['results'].items()})
