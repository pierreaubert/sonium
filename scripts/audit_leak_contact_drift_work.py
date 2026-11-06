"""Verify full original moving-contact drift accounting without case promotion."""
import argparse
import json
import math
from pathlib import Path

from audit_leak_actual_pressure_work import audit as pressure_audit


FIELDS={'pair_drifts','activated_pairs','exited_pairs','applied_work','source_energy_change',
    'damping_work','sampled_physical_damping','damping_sampling_defect',
    'radial_time_quadrature_defect','geometry_search_energy_change','source_energy_rounding_change',
    'component_closure','worst_local_scaled_closure','force_times_velocity_work','coordinate_drift_rounding_work'}


def validate(summary,first,last):
    ledger=summary['contact_work']
    if (set(ledger)!={'steps','families'} or type(ledger['steps']) is not int
            or ledger['steps']!=summary['steps'] or len(ledger['families'])!=2):
        raise ValueError('Every actual constrained drift and both contact families required')
    result={}
    for index,name in enumerate(['TYPE7','TYPE11']):
        f=ledger['families'][index]
        if set(f)!=FIELDS or any(type(v) not in (int,float) or not math.isfinite(v) for v in f.values()):
            raise ValueError('Finite complete contact-drift components required')
        if any(type(f[k]) is not int or f[k]<0 for k in ['pair_drifts','activated_pairs','exited_pairs']):
            raise ValueError('Nonnegative actual contact-pair counts required')
        tag='type7' if index==0 else 'type11'
        initial,final=first[tag+'_pairs'],last[tag+'_pairs']
        if (initial!=0 or f['pair_drifts']+final!=summary['face_pair_updates' if index==0 else 'edge_pair_updates']
                or f['activated_pairs']-f['exited_pairs']!=final-initial):
            raise ValueError('Contact drift coverage and search entry/exit counts disagree')
        if not 0.<=f['worst_local_scaled_closure']<=1e-10 or f['sampled_physical_damping']<0.:
            raise ValueError('Local independent contact work or damping fails')
        scale=max(1.,*(abs(v) for k,v in f.items() if k not in ['pair_drifts','activated_pairs','exited_pairs']))
        closures=[math.fsum([f['applied_work'],f['source_energy_change'],-f['damping_work'],
            -f['radial_time_quadrature_defect'],-f['geometry_search_energy_change'],
            -f['source_energy_rounding_change'],-f['component_closure']]),
            math.fsum([f['damping_work'],f['sampled_physical_damping'],-f['damping_sampling_defect']]),
            math.fsum([f['applied_work'],-f['force_times_velocity_work'],-f['coordinate_drift_rounding_work']]),
            f['component_closure'],
            f['source_energy_change']-(last[tag+'_energy']-first[tag+'_energy'])]
        if max(abs(v) for v in closures)/scale>1e-10:
            raise ValueError('Accumulated finite contact-work components do not close')
        agreement=abs(f['force_times_velocity_work']-summary['nodal_work']['drift_work'][index+2])/scale
        if not math.isfinite(agreement) or agreement>1e-10:
            raise ValueError('Per-pair contact work disagrees with independent nodal force gather')
        result[name]=dict(ledger=f,maximum_scaled_cumulative_closure=max(abs(v) for v in closures)/scale,
            independent_nodal_drift_work_agreement=agreement,
            raw_physical_contact_balance=math.fsum([f['applied_work'],f['source_energy_change'],
                                                    f['sampled_physical_damping']]))
    return result


def audit(root,baseline):
    result=pressure_audit(root,baseline)
    for law in ['law19','law58']:
        run=root/law;job=json.loads((run/'job.json').read_text())
        if job.get('contact_work_audit') is not True:
            raise ValueError('Actual moving-contact work audit must be enabled')
        summary,_=json.JSONDecoder().raw_decode((run/'summary.log').read_text())
        rows=[json.loads(line) for line in Path(job['history']).read_text().splitlines()]
        result['results'][job['case']]['contact_work']=validate(summary,rows[0],rows[-1])
    result['scope']='Fresh original fullEND40 coupled trajectories: every actual constrained TYPE7/TYPE11 '
    result['scope']+='pair drift independently separates finite radial spring integration, damping, '
    result['scope']+='moving-geometry/search energy, coordinate rounding and source energy rounding. '
    result['scope']+='Geometry/search and damping sampling defects remain explicit numerical terms, not '
    result['scope']+='physical dissipation. Contact deactivation and singular frozen-coordinate crossings '
    result['scope']+='fail closed and did not occur. Gas and pressure-work audits also pass, and complete '
    result['scope']+='original histories remain byte-identical. Shell energy and temporal qualification remain unfinished.'
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('baseline',type=Path)
    parser.add_argument('output',type=Path);args=parser.parse_args()
    result=audit(args.root,args.baseline)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({case:{name:r['ledger']['worst_local_scaled_closure'] for name,r in value['contact_work'].items()}
           for case,value in result['results'].items()})
