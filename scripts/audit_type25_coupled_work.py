"""Reconstruct complete HA8 signed work accounting from actual audited native runs."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

from audit_type25_motion_work import audit as motion_audit
from compact_type25_histories import loads

MODEL_SHA='74ee09a1215f211f5b5c203ce208926fd2f9f4b7ddf6d722d822e6be426baeb2'
COMPONENTS={
    'stress_strain_time_pairing','bulk_viscosity_time_pairing',
    'assumed_volume_energy_rescale_roundoff','material_energy_storage_roundoff',
    'material_force_scatter_roundoff','active_contact_energy_pairing',
    'released_contact_energy','contact_force_scatter_roundoff',
    'combined_force_assembly_roundoff','free_velocity_update_roundoff',
    'nodal_kinetic_product_roundoff','reported_internal_energy_reduction',
    'reported_contact_energy_reduction','reported_kinetic_clock',
    'reported_constraint_work_clock','reported_contact_work_reduction',
}
PHYSICAL={'reported_kinetic','nodal_kinetic','reported_internal','contact_elastic',
          'signed_normal_source_work','signed_friction_source_work',
          'reported_external_work','constraint_impulse_work'}
LOCAL=1e-10
ABSOLUTE=1e-8


def model_counts():
    path=Path(__file__).resolve().parents[1]/'crates/sonium-qa/decks/type25_original/hexa8/model.json'
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=MODEL_SHA:
        raise ValueError('Original physical HA8 model identity changed')
    model=json.loads(raw)
    slaves=set(model['rigid_slave_nodes'])
    deformable=sum(e['kind']=='BRICK' and not all(n in slaves for n in e['nodes'])
                   for e in model['elements'])
    return len(model['nodes']),deformable


def finite(value):
    if type(value) not in (int,float) or not math.isfinite(value):
        raise ValueError('Finite numeric coupled-work terms required')
    return value


def close(actual,expected):
    if abs(finite(actual)-finite(expected))>LOCAL:
        raise ValueError('Independent HA8 coupled-work reconstruction disagrees')


def validate(summary,final,motion,epochs,pairs,nodes,deformable):
    if (summary.get('full_coupled_work_audit_complete') is not True
            or summary.get('full_case_qualified') is not False
            or summary.get('physical_work_certified') is not False
            or summary.get('end')!=final['end']
            or summary.get('local_absolute_tolerance')!=LOCAL
            or summary.get('absolute_tolerance')!=ABSOLUTE):
        raise ValueError('Complete declared component accounting with unchanged limits required')
    kicks=epochs-1
    expected={'force_epochs':epochs,'kicks':kicks,'nodes':nodes,
              'deformable_bricks':deformable,'point_visits':kicks*deformable*8,
              'nodal_kicks':kicks*nodes,'contact_pairs':pairs}
    for key,value in expected.items():
        if type(summary.get(key)) is not int or summary[key]!=value:
            raise ValueError('Every original point, node, force epoch, and contact pair required: '+key)
    for key in ['active_points','deleted_points']:
        if type(summary.get(key)) is not int or summary[key]<0:
            raise ValueError('Actual active/deleted point coverage required')
    if summary['active_points']+summary['deleted_points']!=expected['point_visits']:
        raise ValueError('Every original Gauss point must be accounted for')
    if final['end']==5. and not (summary['active_points']>0 and summary['deleted_points']>0 and pairs>0):
        raise ValueError('Original full-END fracture and contact coverage required')
    for key in ['maximum_energy_identity_error','maximum_force_identity_error','maximum_pair_reaction_error']:
        if not 0.<=finite(summary.get(key))<=LOCAL:
            raise ValueError('Every local work and force identity must pass')
    physical=summary.get('physical_terms',{})
    numerical=summary.get('numerical_components',{})
    if set(physical)!=PHYSICAL or set(numerical)!=COMPONENTS:
        raise ValueError('All8 physical and all16 signed numerical components required')
    for value in list(physical.values())+list(numerical.values()):finite(value)
    for term,field in [('reported_kinetic','kinetic'),('reported_internal','internal_energy'),
                       ('contact_elastic','contact_elastic_energy'),('signed_normal_source_work','damping_work'),
                       ('signed_friction_source_work','friction_work'),('reported_external_work','external_work')]:
        close(physical[term],final[field])
    close(physical['nodal_kinetic'],motion['kinetic_after'])
    close(physical['constraint_impulse_work'],motion['constraint_work'])
    raw=math.fsum([physical['reported_kinetic'],physical['reported_internal'],physical['contact_elastic'],
                   physical['signed_normal_source_work'],physical['signed_friction_source_work'],-physical['reported_external_work']])
    physical_raw=math.fsum([physical['nodal_kinetic'],physical['reported_internal'],physical['contact_elastic'],
                            physical['signed_normal_source_work'],physical['signed_friction_source_work'],-physical['constraint_impulse_work']])
    numerical_work=math.fsum(numerical.values())
    residual=abs(raw-numerical_work)
    for key,value in [('raw_reported_physical_balance',raw),('raw_impulse_work_physical_balance',physical_raw),
                       ('independently_accounted_numerical_work',numerical_work),('absolute_accounted_residual',residual)]:
        close(summary.get(key),value)
    if residual>ABSOLUTE:
        raise ValueError('Complete independently accounted HA8 work does not close at absolute1e-8')
    return dict(end=final['end'],force_epochs=epochs,kicks=kicks,point_visits=expected['point_visits'],
                nodal_kicks=expected['nodal_kicks'],contact_pairs=pairs,physical_terms=physical,
                numerical_components=numerical,raw_reported_physical_balance=raw,
                raw_impulse_work_physical_balance=physical_raw,
                independently_accounted_numerical_work=numerical_work,absolute_accounted_residual=residual,
                absolute_tolerance=ABSOLUTE,local_absolute_tolerance=LOCAL,
                full_coupled_work_audit_complete=True,full_case_qualified=False,physical_work_certified=False)


def audit_history(path,end,cap,producer=None):
    counts=model_counts()
    final=None
    epochs=pairs=0
    digest=hashlib.sha256()
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rb') as stream:
        def rows():
            nonlocal final,epochs,pairs
            for line in stream:
                if not line.endswith(b'\n'):raise ValueError('Truncated actual native history/work record')
                digest.update(line)
                row=loads(line)
                if type(row.get('contacts')) is not int or row['contacts']<0:
                    raise ValueError('Actual contact owner count required at every force epoch')
                if 'independent_coupled_work' in row and row['time']!=end:
                    raise ValueError('Complete work accounting may only appear at the original END')
                final=row;epochs+=1;pairs+=row['contacts']
                yield row
        motion=motion_audit(rows(),end,cap)
    if not final or 'independent_coupled_work' not in final:
        raise ValueError('Actual final native coupled-work accounting required')
    result=validate(final['independent_coupled_work'],final,motion,epochs,pairs,*counts)
    result.update(input=str(path),uncompressed_history_sha256=digest.hexdigest(),independent_motion_audit=motion,
                  producer_completion_verified=False,model_sha256=MODEL_SHA)
    if producer is not None:
        job=json.loads(producer.read_text())
        if not job.get('complete') or job.get('normal_exit')!=0:
            raise ValueError('Normally completed actual native producer required')
        identity=job.get('decoded_history_and_work_sha256',job.get('raw_history_and_work_sha256'))
        if identity!=digest.hexdigest():raise ValueError('Actual executed history identity changed')
        result.update(producer_completion_verified=True,producer_executable_sha256=job['executable_sha256'])
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('history',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--end',type=float,required=True)
    parser.add_argument('--cap',type=float,required=True)
    parser.add_argument('--job',type=Path)
    args=parser.parse_args()
    result=audit_history(args.history,args.end,args.cap,args.job)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:value for key,value in result.items() if key not in ['physical_terms','numerical_components','independent_motion_audit']}))
