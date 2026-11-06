"""Verify actual full-trajectory pressure and gas-to-shell work components."""
import argparse
import json
import math
from pathlib import Path

from audit_leak_coupled_gas_work import audit as gas_audit


def validate(summary):
    ledger=summary['pressure_work']
    expected={'steps','faces','components','worst_local_scaled_closure',
        'worst_volume_reduction_difference','force_times_velocity_work',
        'coordinate_drift_rounding_work','gas_reported_work_increment',
        'pressure_time_lag_defect','volume_reduction_work','gas_to_shell_component_closure',
        'worst_gas_to_shell_scaled_closure'}
    components={'applied_work','geometric_volume_work','spatial_lumping_defect',
        'explicit_time_quadrature_defect','volume_change','component_closure'}
    if (set(ledger)!=expected or set(ledger['components'])!=components
            or type(ledger['steps']) is not int or ledger['steps']!=summary['steps']
            or type(ledger['faces']) is not int or ledger['faces']!=612*summary['steps']):
        raise ValueError('Every original face and actual constrained drift required')
    c=ledger['components']
    values=[v for k,v in ledger.items() if k!='components']+list(c.values())
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in values):
        raise ValueError('Finite complete pressure-work components required')
    if (not 0.<=ledger['worst_local_scaled_closure']<=1e-10
            or not 0.<=ledger['worst_gas_to_shell_scaled_closure']<=1e-10
            or ledger['worst_volume_reduction_difference']<0.):
        raise ValueError('Local actual pressure or gas-to-shell component closure fails')
    # Normalize energy closures only by energy; volume has different units.
    scale=max(1.,*(abs(c[k]) for k in components if k!='volume_change'),
              abs(ledger['gas_reported_work_increment']))
    closures=[math.fsum([c['applied_work'],-c['geometric_volume_work'],
                          -c['spatial_lumping_defect'],-c['explicit_time_quadrature_defect'],
                          -c['component_closure']]),
        math.fsum([c['applied_work'],-ledger['force_times_velocity_work'],
                   -ledger['coordinate_drift_rounding_work']]),
        math.fsum([c['applied_work'],-ledger['gas_reported_work_increment'],
                   -c['spatial_lumping_defect'],-c['explicit_time_quadrature_defect'],
                   -ledger['pressure_time_lag_defect'],-ledger['volume_reduction_work'],
                   -ledger['gas_to_shell_component_closure']]),
        c['component_closure'],ledger['gas_to_shell_component_closure']]
    if max(abs(v) for v in closures)/scale>1e-10:
        raise ValueError('Accumulated independent pressure-work components do not close')
    agreement=abs(ledger['force_times_velocity_work']-summary['nodal_work']['drift_work'][0])/max(
        1.,abs(ledger['force_times_velocity_work']))
    if not math.isfinite(agreement) or agreement>1e-10:
        raise ValueError('Per-face pressure work disagrees with independent nodal force gather')
    return dict(ledger=ledger,maximum_scaled_cumulative_closure=max(abs(v) for v in closures)/scale,
                independent_nodal_drift_work_agreement=agreement)


def audit(root,baseline):
    result=gas_audit(root,baseline)
    for law in ('law19','law58'):
        run=root/law
        job=json.loads((run/'job.json').read_text())
        if job.get('pressure_work_audit') is not True:
            raise ValueError('Actual constrained pressure-work audit must be enabled')
        summary,_=json.JSONDecoder().raw_decode((run/'summary.log').read_text())
        pressure=validate(summary)
        rows=[json.loads(line) for line in Path(job['history']).read_text().splitlines()]
        if abs(pressure['ledger']['gas_reported_work_increment']-rows[-1]['gas_reported_work'])>1e-8:
            raise ValueError('Gas-to-shell ledger does not retain original reported work')
        result['results'][job['case']]['pressure_work']=pressure
    result['scope']='Fresh full original END40 trajectories: every actual constrained pressure-face drift '
    result['scope']+='is independently integrated against the differentiated cubic volume. Spatial lumping, '
    result['scope']+='explicit-time quadrature, old/new gas pressure lag, coordinate rounding and six-bin '
    result['scope']+='volume-reduction effects remain explicit. Per-face work agrees with the separate nodal '
    result['scope']+='gather. Every gas update retains exact caloric accounting. Complete shell/contact '
    result['scope']+='energy and temporal qualification remain unfinished; all36 histories remain byte-identical.'
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    result=audit(args.root,args.baseline)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({case:r['pressure_work']['ledger']['worst_gas_to_shell_scaled_closure']
           for case,r in result['results'].items()})
