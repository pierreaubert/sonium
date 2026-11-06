"""Audit complete original shell stress, stabilization and actual drift work."""
import argparse
import json
import math
from pathlib import Path

from audit_leak_contact_drift_work import audit as contact_audit

TERMS={'elements','material_reported','hourglass_reported','membrane_strain_work','material_nodal_work',
    'hourglass_nodal_work','total_nodal_work','material_quadrature','geometry_defect',
    'hourglass_frame_defect','reporting_closure','force_split_rounding'}
FIELDS={'steps','terms','applied_work','reported_energy_change','explicit_force_lag',
    'coordinate_drift_rounding_work','reporting_reduction_difference','component_closure',
    'worst_scaled_component_closure','force_times_velocity_work','worst_element_count'}


def validate(summary,first,last):
    w=summary['shell_work'];t=w['terms']
    if (set(w)!=FIELDS or set(t)!=TERMS or type(w['steps']) is not int or w['steps']!=summary['steps']
            or type(t['elements']) is not int or t['elements']!=612*w['steps']
            or type(w['worst_element_count']) is not int or w['worst_element_count']!=612):
        raise ValueError('All original shell elements on every actual drift required')
    values=[v for k,v in w.items() if k!='terms']+list(t.values())
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in values):
        raise ValueError('Finite complete shell-work components required')
    if not 0.<=w['worst_scaled_component_closure']<=1e-10:
        raise ValueError('Independent local shell-work components do not close')
    scale=max(1.,*(abs(v) for k,v in w.items() if k not in ['terms','steps','worst_element_count']),
                  *(abs(v) for k,v in t.items() if k!='elements'))
    reported=last['material_caller_work']-first['material_caller_work']+last['hourglass_work']-first['hourglass_work']
    closures=[math.fsum([w['applied_work'],w['reported_energy_change'],-w['explicit_force_lag'],
        -w['coordinate_drift_rounding_work'],-t['material_quadrature'],-t['geometry_defect'],
        -t['hourglass_frame_defect'],-t['reporting_closure'],t['force_split_rounding'],
        -w['reporting_reduction_difference'],-w['component_closure']]),
        math.fsum([t['material_reported'],-t['membrane_strain_work'],-t['material_quadrature'],-t['reporting_closure']]),
        math.fsum([t['membrane_strain_work'],-t['material_nodal_work'],-t['geometry_defect']]),
        math.fsum([t['hourglass_reported'],-t['hourglass_nodal_work'],-t['hourglass_frame_defect']]),
        math.fsum([t['total_nodal_work'],-t['material_nodal_work'],-t['hourglass_nodal_work'],-t['force_split_rounding']]),
        math.fsum([w['reported_energy_change'],-t['material_reported'],-t['hourglass_reported'],
                   -w['reporting_reduction_difference']]),
        w['applied_work']-w['force_times_velocity_work']-w['coordinate_drift_rounding_work'],
        w['reported_energy_change']-reported,w['component_closure']]
    if max(abs(v) for v in closures)/scale>1e-10:
        raise ValueError('Accumulated independent shell-work components do not close')
    agreement=abs(w['force_times_velocity_work']-summary['nodal_work']['drift_work'][1])/scale
    if not math.isfinite(agreement) or agreement>1e-10:
        raise ValueError('Shell actual work disagrees with independent nodal force ledger')
    return dict(ledger=w,maximum_scaled_cumulative_closure=max(abs(v) for v in closures)/scale,
        independent_nodal_drift_work_agreement=agreement,
        raw_physical_shell_balance=w['applied_work']+w['reported_energy_change'])


def audit(root,baseline):
    result=contact_audit(root,baseline)
    for law in ['law19','law58']:
        run=root/law;job=json.loads((run/'job.json').read_text())
        if job.get('shell_work_audit') is not True:raise ValueError('Passive shell work audit must be enabled')
        summary,_=json.JSONDecoder().raw_decode((run/'summary.log').read_text())
        rows=[json.loads(line) for line in Path(job['history']).read_text().splitlines()]
        result['results'][job['case']]['shell_work']=validate(summary,rows[0],rows[-1])
    result['scope']='Fresh original fullEND40 shell work: every original quad and triangle independently '
    result['scope']+='contracts old/new numerical stresses, strain increments, material-only nodal forces '
    result['scope']+='and hourglass-only nodal forces. Actual drift work separates force lag, stress '
    result['scope']+='quadrature, geometry/strain conjugacy, hourglass-frame and rounding effects. '
    result['scope']+='Gas, pressure and contact audits also pass; original histories remain byte-identical. '
    result['scope']+='This accounts reported numerical work, not constitutive stored energy or physical '
    result['scope']+='conservation. Whole coupled energy and temporal qualification remain unfinished.'
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('baseline',type=Path)
    parser.add_argument('output',type=Path);args=parser.parse_args()
    result=audit(args.root,args.baseline)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({case:r['shell_work']['ledger']['worst_scaled_component_closure'] for case,r in result['results'].items()})
