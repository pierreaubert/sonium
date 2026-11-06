"""Audit full original dtmin_02 work and impulses without relaxing history budgets."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

CASE='INTERF/INT_7/igsti/small_boule_igsti/dtmin_02'
ENCODED_SHA='734a5e50264a460c6030ed766a7f4e98166b40fefb763c61f45eb4d2f938c8d8'
DT=1.25e-7
END=.0025
OPERATORS=['material_frame_work_defect','material_increment_work_defect','hourglass_work_defect',
           'contact_potential_quadrature_work_defect','contact_force_time_work_defect']


def work(row,initial_energy):
    source=row['contact_geometric_work']+row['contact_interpolation_work']
    operators=math.fsum(row[k] for k in OPERATORS)
    base=math.fsum([*row['internal'],*row['hourglass_physical_work'],row['contact_elastic'],
                   row['contact_damping'],-row['constraint_reaction_work'],-row['imposed_work']])
    raw=base+math.fsum(row['centered_kinetic'])-initial_energy
    accounted=base+math.fsum(row['cross_kinetic'])-initial_energy-source-operators
    kinetic=math.fsum(row['centered_kinetic'])-math.fsum(row['cross_kinetic'])-math.fsum(row['kinetic_staggering_energy'])
    if (not all(math.isfinite(v) for v in [initial_energy,source,operators,base,raw,accounted,kinetic])
            or initial_energy<=0. or any(not math.isfinite(v) or v<0. for v in row['kinetic_staggering_energy'])):
        raise ValueError('Finite independent operator work and nonnegative kinetic staggering required')
    return dict(raw_centered_residual=raw,independently_accounted_residual=accounted,
                kinetic_identity_error=kinetic,signed_source_defect=source,operator_defects=operators,
                relative_accounted_residual=abs(accounted)/initial_energy,
                relative_kinetic_identity_error=abs(kinetic)/initial_energy)


def audit(path, *, level='fine'):
    profiles={'fine':(DT,20001,ENCODED_SHA),
              'coarse':(2.5e-7,10001,'e406f44c46ba722332846cad600d9441e6d6671156941269c7ee5e1b6cd31106')}
    if level not in profiles:raise ValueError('An admitted original dtmin refinement level is required')
    dt,expected_samples,encoded_sha=profiles[level]
    if hashlib.sha256(path.read_bytes()).hexdigest()!=encoded_sha:
        raise ValueError('Pinned complete original dtmin sample archive changed')
    digest=hashlib.sha256();count=0;initial=None;previous=None
    peaks={};events=[];retained=[];endpoints=[];worst_momentum=0.
    with gzip.open(path,'rb') as stream:
        for line in stream:
            digest.update(line)
            if not line.endswith(b'\n'):raise ValueError('Truncated original force-epoch record')
            row=json.loads(line)
            if (len(row['displacement'])!=109 or len(row['velocity'])!=109
                    or any(len(v)!=3 for v in row['displacement']) or any(len(v)!=6 for v in row['velocity'])
                    or any(not math.isfinite(v) for field in ['displacement','velocity'] for values in row[field] for v in values)
                    or not math.isfinite(row['time']) or abs(row['time']-count*dt)>1e-14):
                raise ValueError('All109 original nodes at every actual contiguous force epoch required')
            if count==0:
                if row['time']!=0.:raise ValueError('Original zero-time state required')
                initial=math.fsum([*row['kinetic'],*row['rotation']]);first=row
                retained.append(row)
            metrics=work(row,initial)
            for name,value in metrics.items():
                if name not in peaks or abs(value)>peaks[name]['absolute']:
                    peaks[name]=dict(absolute=abs(value),signed=value,time=row['time'])
            # Interface1 acts on ball secondaries; interface2 acts on rear
            # secondaries, hence its opposite impulse enters the ball balance.
            for axis in range(3):
                expected=row['interface_normal_impulse'][0][axis]-row['interface_normal_impulse'][1][axis]+row['wall_impulse'][axis]
                actual=row['momentum'][0][axis]-first['momentum'][0][axis]
                worst_momentum=max(worst_momentum,abs(actual-expected))
            if previous is not None:
                if any(b<a for a,b in zip(previous['deactivated_count'],row['deactivated_count'],strict=True)):
                    raise ValueError('Permanent secondary deactivation must remain monotone')
                if row['deactivated_count']!=previous['deactivated_count']:
                    events.append(dict(time=row['time'],active_pairs=row['active_pairs'],deactivated_count=row['deactivated_count'],
                        contact_elastic=row['contact_elastic'],work=metrics))
                    retained.append(row)
            previous=row;count+=1
    if count!=expected_samples or previous['time']!=END:
        raise ValueError('Complete pinned original deep dtmin trajectory required')
    retained.append(previous)
    root=Path(__file__).resolve().parents[1]
    proof_path=root/'crates/sonium-qa/goldens/miniqa-refined'/CASE/'deep_refinement_validation.json'
    proof=json.loads(proof_path.read_text())
    if proof['case']!=CASE or proof['deletion_events']['samples_sha256']!=ENCODED_SHA:
        raise ValueError('Original branch history/deletion provenance changed')
    for name,expected in proof['artifact_sha256'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Pinned native/source branch histories changed')
    execution_job_sha256=None
    if level=='coarse':
        job_path=path.parent/'coarse-job.json';job=json.loads(job_path.read_text())
        if (job['case']!=CASE or job['dt']!=dt or job['end']!=END or job['expected_samples']!=expected_samples
                or job['complete'] is not True or job['normal_exit']!=0 or job['samples_sha256']!=encoded_sha
                or job['source_sha256']!=proof['provenance']['source_sha256']
                or job['executable_sha256']!=proof['provenance']['native_sha256']
                or hashlib.sha256((root/job['executable']).read_bytes()).hexdigest()!=job['executable_sha256']):
            raise ValueError('Fresh original coarse work execution provenance changed')
        execution_job_sha256=hashlib.sha256(job_path.read_bytes()).hexdigest()
    history_counts={name:entry['passed_histories'] for name,entry in proof['comparisons'].items()}
    source_equivalence={name:hashlib.sha256((root/name).read_bytes()).hexdigest()==expected
                        for name,expected in proof['provenance']['source_sha256'].items()}
    return dict(case=CASE,verified=False,full_case_qualified=False,physical_work_certified=False,
        source_response_drives_motion=False,samples=count,nodes_per_sample=109,shells=72,end=END,dt=dt,level=level,
        archive_sha256=encoded_sha,execution_job_sha256=execution_job_sha256,raw_samples_sha256=digest.hexdigest(),initial_kinetic_energy=initial,
        normalization='Original initial kinetic energy; raw absolute residuals are also retained.',
        maximum_residuals=peaks,maximum_ball_impulse_closure=worst_momentum,
        absolute_accounted_tolerance=1e-8,
        absolute_accounted_work_passed=peaks['independently_accounted_residual']['absolute']<=1e-8,
        accounted_work_passed=peaks['relative_accounted_residual']['absolute']<=1e-6,
        original_history_comparison_counts=history_counts,
        source_validation=str(proof_path.relative_to(root)),
        source_validation_sha256=hashlib.sha256(proof_path.read_bytes()).hexdigest(),
        current_source_hash_equivalence=source_equivalence,
        kinetic_identity_passed=peaks['relative_kinetic_identity_error']['absolute']<=1e-12,
        deletion_events=events,retained_observations=retained,
        scope='Independent cross-halfstep kinetic identity and existing local constitutive/hourglass/contact '
              'work terms on every epoch of the original109-node END0.0025 fixture. Initial positive '
              'kinetic energy is subtracted explicitly; the moving-wall normalization of other ball '
              'fixtures is inapplicable to this stationary-wall impact. Raw source and operator defects '
              'remain visible. This does not alter13 failing histories or certify temporal convergence.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--level',choices=['coarse','fine'],default='fine');args=parser.parse_args()
    result=audit(args.samples,level=args.level)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({k:result[k] for k in ['samples','initial_kinetic_energy','accounted_work_passed','kinetic_identity_passed','maximum_ball_impulse_closure']})
    print(result['maximum_residuals'])
