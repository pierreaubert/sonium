"""Audit every HA8 nodal-kick work identity; this is not a full material-work audit."""
import argparse
import gzip
import json
import math
from pathlib import Path

from compact_type25_histories import CASE, fields, loads

LOCAL = 1e-10
TOTAL = 1e-8


def audit(rows, end, cap):
    if not (math.isfinite(end) and 0. < end <= 5. and math.isfinite(cap) and cap > 0.):
        raise ValueError('Original positive END<=5 and finite positive cap required')
    previous_time, previous_after, previous_dt = None, None, None
    first_kinetic, last_kinetic = None, None
    block_terms, block_sums = [], []
    force_terms, constraint_terms, forces, constraints = [], [], [], []
    count, worst, worst_continuity, finished = 0, 0., 0., False
    for index,row in enumerate(rows):
        if finished or row.get('case') != CASE or row.get('end') != end or row.get('dt') != cap or row.get('cycle') != index:
            raise ValueError('Original complete HA8 scope and consecutive force epochs required')
        # Validate every physical channel even though this component only
        # certifies the kick's independently reconstructed arithmetic identity.
        values=fields(row)
        epoch=values[0]
        if (index == 0 and epoch != 0.) or (index and epoch <= previous_time) or epoch > end:
            raise ValueError('Original ordered force epochs through the exact END required')
        if index:
            expected = previous_time + previous_dt
            if abs(epoch-expected) > 2*math.ulp(end):
                raise ValueError('Every motion interval must lead to the next actual force epoch')
        motion=row.get('motion',{})
        terms=[]
        for name in ['kinetic_before','kinetic_after','force_work','constraint_work']:
            value=motion.get(name)
            if type(value) not in (int,float) or not math.isfinite(value):
                raise ValueError('Finite complete nodal motion-work terms required')
            terms.append(value)
        before,after,force,constraint=terms
        impulses=motion.get('constraint_impulses')
        if not isinstance(impulses,dict) or any(len(v)!=3 or any(type(x) not in (int,float) or not math.isfinite(x) for x in v) for v in impulses.values()):
            raise ValueError('All actual constraint impulses must remain finite')
        finished=epoch==end
        if finished:
            if terms!=[0.,0.,0.,0.] or impulses:
                raise ValueError('Final force-only observation must not advance physical motion')
        else:
            dt=row.get('actual_next_dt',min(cap,end-epoch))
            if type(dt) not in (int,float) or not math.isfinite(dt) or not 0.<dt<=cap+2*math.ulp(end):
                raise ValueError('Finite positive actual motion interval required')
            if min(before,after)<0.:
                raise ValueError('Nonnegative nodal kinetic endpoints required')
            if first_kinetic is None:
                first_kinetic=before
            if previous_after is not None:
                continuity=abs(before-previous_after)
                worst_continuity=max(worst_continuity,continuity)
                if continuity>LOCAL:
                    raise ValueError('Nodal kinetic state changed between consecutive kicks')
            residual=abs(math.fsum([after,-before,-force,-constraint]))
            worst=max(worst,residual)
            if residual>LOCAL:
                raise ValueError('Independent local nodal kinetic/work identity failed')
            block_terms.extend([after,-before,-force,-constraint])
            force_terms.append(force)
            constraint_terms.append(constraint)
            if len(force_terms)>=32768:
                block_sums.append(math.fsum(block_terms));block_terms.clear()
                forces.append(math.fsum(force_terms));force_terms.clear()
                constraints.append(math.fsum(constraint_terms));constraint_terms.clear()
            previous_after,last_kinetic,previous_dt=after,after,dt
            count+=1
        previous_time=epoch
    if not finished or count<1 or first_kinetic is None:
        raise ValueError('Complete original END and at least one actual kick required')
    force_total=math.fsum(forces+[math.fsum(force_terms)])
    constraint_total=math.fsum(constraints+[math.fsum(constraint_terms)])
    accumulated=abs(math.fsum(block_sums+[math.fsum(block_terms)]))
    endpoint=abs(math.fsum([last_kinetic,-first_kinetic,-force_total,-constraint_total]))
    if max(accumulated,endpoint)>TOTAL:
        raise ValueError('Independent cumulative nodal kick work identity failed')
    return dict(case=CASE,end=end,maximum_dt=cap,kicks=count,force_epochs=count+1,
                maximum_local_residual=worst,maximum_kinetic_discontinuity=worst_continuity,
                accumulated_local_residual=accumulated,endpoint_residual=endpoint,
                force_work=force_total,constraint_work=constraint_total,
                kinetic_before=first_kinetic,kinetic_after=last_kinetic,
                local_absolute_tolerance=LOCAL,total_absolute_tolerance=TOTAL,
                mechanical_motion_identity_only=True,
                full_coupled_work_audit_complete=False,
                full_case_qualified=False,physical_work_certified=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('history',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--end',type=float,required=True)
    parser.add_argument('--cap',type=float,required=True)
    args=parser.parse_args()
    opener=gzip.open if args.history.suffix=='.gz' else open
    with opener(args.history,'rb') as stream:
        def rows():
            for line in stream:
                if not line.endswith(b'\n'):
                    raise ValueError('Truncated native motion-work record')
                yield loads(line)
        result=audit(rows(),args.end,args.cap)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result))
