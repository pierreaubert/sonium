"""Independent finite-gap potential and contact power audits of source observations."""
import argparse
from decimal import Decimal, localcontext
import gzip
import hashlib
import json
import math
from pathlib import Path

from probe_leak_nodal_startup import PIN

ROOT=Path(__file__).resolve().parents[1]
DIRECTORY=ROOT/'crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT'
SOURCES={
    'type11_source.json.gz':('0e884a695d14b6da41c50f7a447fcbff15c863418ba38017694798c2539a9617',1944,'controls'),
    'contact_startup/type11_runtime.json.gz':('7986142c51985b1265a312adfdc5065b7d462abbd9395ccef04e28047606ebfc',1805,'controls'),
    'fabric58_type7_runtime.json.gz':('0ee56178ca2fc807b2f7815b1486cfb882556db9c81907e1ba6edacb20f2866b',1640,'rows'),
}


def dot(a,b):
    return math.fsum(x*y for x,y in zip(a,b,strict=True))


def primitive(stiffness,gap,overlap):
    """Integrate k*g*u/(2*(g-u)) in 70-digit arithmetic, independently of source log."""
    if (any(type(v) not in (float,int) or not math.isfinite(v) for v in [stiffness,gap,overlap])
            or stiffness<0. or gap<=0. or not 0.<=overlap<gap):
        raise ValueError('Finite nonnegative stiffness and unsaturated finite-gap overlap required')
    with localcontext() as ctx:
        ctx.prec=70
        k,g,u=map(Decimal.from_float,map(float,[stiffness,gap,overlap]))
        fraction=u/g
        if fraction<Decimal('.25'):
            # Integrate the convergent geometric force series. Unlike subtracting
            # logarithms, this retains tiny positive quadratic contact energies.
            power=fraction*fraction
            total=power/2
            exponent=3
            while power:
                power*=fraction
                updated=total+power/exponent
                if updated==total:break
                total=updated
                exponent+=1
        else:
            total=-fraction-(1-fraction).ln()
        return float(k*g*g*total/2)


def elastic_force(stiffness,gap,overlap):
    return .5*stiffness*gap*overlap/(gap-overlap)


def coefficient(stiffness,gap,overlap,mass,velocity):
    remaining=gap-overlap
    tangent=.5*stiffness*gap/remaining
    square=2.*tangent*mass
    if velocity<0.:square/=remaining/gap
    return .05*math.sqrt(square)+.32*mass*max(-velocity,0.)/remaining


def force_power(velocities,forces):
    if len(velocities)!=len(forces):raise ValueError('All contact-node velocities and forces required')
    return math.fsum(dot(v,f) for v,f in zip(velocities,forces,strict=True))


def require(error,label):
    if not math.isfinite(error) or error>2e-12:
        raise ValueError(f'Independent contact {label} mismatch: {error}')


def type11_controls(data):
    reports=[]
    deactivated=inactive=0
    for c in data['controls']:
        r=c['response']
        if len(r)!=26 or any(not math.isfinite(v) for v in r):
            raise ValueError('Complete finite TYPE11 source control required')
        if c['deactivated']==-1:
            deactivated+=1
            continue
        if r[7]<=0.:
            inactive+=1
            continue
        weights,normal=r[:4],r[4:7]
        overlap,gap,source_force,source_energy=r[8],r[9],r[11],r[12]
        k=c['secondary_stiffness']*c['main_stiffness']/(c['secondary_stiffness']+c['main_stiffness'])
        if gap!=.9*c['gap']:raise ValueError('Original TYPE11 reduced force gap changed')
        velocity=c['secondary_velocity']+c['main_velocity']
        relative=[weights[0]*velocity[0][i]+weights[1]*velocity[1][i]
                  -weights[2]*velocity[2][i]-weights[3]*velocity[3][i] for i in range(3)]
        vn=dot(normal,relative)
        mass=min(weights[0]*c['secondary_mass'][0]+weights[1]*c['secondary_mass'][1],
                 weights[2]*c['main_mass'][0]+weights[3]*c['main_mass'][1])
        elastic=elastic_force(k,gap,overlap)
        damping=min(coefficient(k,gap,overlap,mass,vn)*vn,elastic)
        integral=primitive(k,gap,overlap)
        force_error=abs(source_force-(-elastic+damping))/max(1.,abs(source_force))
        energy_error=abs(source_energy-integral)/max(1.,abs(integral))
        power=force_power(velocity,[r[i:i+3] for i in range(14,26,3)])
        closure=power-elastic*vn+damping*vn
        power_error=abs(closure)/max(1.,abs(power),abs(elastic*vn),abs(damping*vn))
        require(force_error,'TYPE11 force derivative');require(energy_error,'TYPE11 finite force integral')
        require(power_error,'TYPE11 nodal elastic/damping power')
        reports.append(dict(force_error=force_error,energy_error=energy_error,power_error=power_error,
                            damping_power=damping*vn))
    if not reports:raise ValueError('Nonempty active TYPE11 finite-gap controls required')
    return dict(controls=len(data['controls']),active=len(reports),deactivated=deactivated,inactive=inactive,
        maximum_force_error=max(r['force_error'] for r in reports),
        maximum_energy_error=max(r['energy_error'] for r in reports),
        maximum_power_error=max(r['power_error'] for r in reports),
        minimum_damping_power=min(r['damping_power'] for r in reports),
        deactivation_energy_certified=False)


def type11_runtime(data):
    reports=[]
    for c in data['controls']:
        a,b=c['input'],c['output']
        if len(a)!=42 or len(b)!=56 or any(not math.isfinite(v) for v in a+b):
            raise ValueError('Complete finite actual TYPE11 point record required')
        if a[11:13]!=[0.,0.] or a[40:]!=[.05,0.]:raise ValueError('Original frictionless contact flags changed')
        gap,k,overlap,signed=b[15],a[16],b[42],b[43]
        if gap!=.9*a[15]:raise ValueError('Actual TYPE11 force gap changed')
        weights,normal=a[20:24],b[17:20]
        v=[a[i:i+3] for i in range(28,40,3)]
        relative=[weights[0]*v[0][i]+weights[1]*v[1][i]-weights[2]*v[2][i]-weights[3]*v[3][i] for i in range(3)]
        vn=dot(normal,relative)
        mass=min(weights[0]*a[24]+weights[1]*a[25],weights[2]*a[26]+weights[3]*a[27])
        elastic=elastic_force(k,gap,overlap)
        damping=min(coefficient(k,gap,overlap,mass,vn)*vn,elastic)
        force_error=abs(signed-(-elastic+damping))/max(1.,abs(signed))
        power=force_power(v,[b[i:i+3] for i in range(44,56,3)])
        closure=power-elastic*vn+damping*vn
        error=abs(closure)/max(1.,abs(power),abs(elastic*vn),abs(damping*vn))
        require(force_error,'actual TYPE11 force derivative');require(error,'actual TYPE11 nodal power')
        reports.append(dict(force_error=force_error,power_error=error,damping_power=damping*vn))
    return dict(controls=len(reports),maximum_force_error=max(r['force_error'] for r in reports),
                maximum_power_error=max(r['power_error'] for r in reports),
                minimum_damping_power=min(r['damping_power'] for r in reports))


def type7_runtime(data):
    reports=[]
    if data['pair_stiffness']!=.38*.3 or data['physical_work_certified'] is not False:
        raise ValueError('Original LAW58 contact stiffness and observation scope required')
    for row in data['rows']:
        if len(row)!=66 or any(not math.isfinite(v) for v in row):
            raise ValueError('Complete finite actual TYPE7 point record required')
        overlap,gap,signed,weights,normal=row[8],row[9],row[11],row[12:16],row[16:19]
        k=data['pair_stiffness'];mass=row[34];vn=row[35]
        v=[row[i:i+3] for i in range(51,63,3)];secondary=row[63:66]
        scatter_vn=dot(normal,[secondary[i]-math.fsum(weights[j]*v[j][i] for j in range(4)) for i in range(3)])
        elastic=elastic_force(k,gap,overlap)
        damping=coefficient(k,gap,overlap,mass,vn)*vn
        force_error=abs(signed-(-elastic+damping))/max(1.,abs(signed))
        forces=[[-x for x in row[19:22]],*[row[i:i+3] for i in range(22,34,3)]]
        power=force_power([secondary,*v],forces)
        raw=power-elastic*vn+damping*vn
        # Source damping uses pre-hourglass interpolation; forces scatter with
        # corrected weights. This predicts the measured power difference directly.
        interpolation=-signed*(scatter_vn-vn)
        error=abs(raw-interpolation)/max(1.,abs(power),abs(elastic*vn),abs(damping*vn))
        require(force_error,'actual TYPE7 finite-gap force derivative');require(error,'TYPE7 interpolation power defect')
        reports.append(dict(cycle=row[0],node=row[3],raw_power_defect=raw,
            predicted_interpolation_defect=interpolation,force_error=force_error,power_error=error,
            damping_power=damping*vn,independent_potential=primitive(k,gap,overlap)))
    return dict(controls=len(reports),maximum_force_error=max(r['force_error'] for r in reports),
        maximum_power_error=max(r['power_error'] for r in reports),
        minimum_damping_power=min(r['damping_power'] for r in reports),
        worst_interpolation_defect=max(reports,key=lambda r:abs(r['raw_power_defect'])))


def audit():
    results={};provenance={}
    for name,(digest,count,key) in SOURCES.items():
        raw=(DIRECTORY/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('Pinned complete contact source changed')
        data=json.loads(gzip.decompress(raw))
        if data['commit']!=PIN or data['full_case_qualified'] is not False or len(data[key])!=count:
            raise ValueError('Complete pinned observation-only contact scope required')
        method=type7_runtime if key=='rows' else type11_controls if name.startswith('type11_') else type11_runtime
        results[name]=method(data);provenance[name]=digest
    return dict(commit=PIN,full_case_qualified=False,physical_work_certified=False,
        source_response_drives_motion=False,source_sha256=provenance,results=results,
        scope='Independent 70-digit finite-gap force primitive and original point-force power audits. '
        'TYPE11 elastic energy is checked against the force integral; actual TYPE7 and TYPE11 '
        'nodal powers separate elastic and damping terms. TYPE7 pre/post-hourglass interpolation '
        'power defects remain explicit. No moving-geometry finite-drift, contact deactivation energy '
        'or full coupled-trajectory certification.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args();result=audit()
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['results'])
