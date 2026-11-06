"""Retain compiled original LAW58 material and selected MULAWC shell caller controls."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
from itertools import product

from probe_opencourant_fabric58 import DRIVER, COMMIT, source, units


def fixed(block):
    """Preserve free-form arithmetic while adapting its indentation to fixed form."""
    return ''.join('      '+line.strip()+'\n' for line in block.splitlines()
                   if line.strip() and not line.lstrip().startswith('!'))


def probe(vendor, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    unit, sources = units(vendor)
    caller_path = 'engine/source/materials/mat_share/mulawc.F90'
    caller = source(vendor, caller_path)
    text = caller.decode()
    a = text.index('                      t1 = exx(i) + zt*kxx(i)', text.index('!               igtyp = 51 or 52 + ilaw=58'))
    a = text.rfind('                    do i=1,jlt', 0, a)
    b = text.index('                    enddo', a)+len('                    enddo')
    projection = text[a:b]
    a = text.index('                if (ilaw == 58 .or. ilaw == 158) then', text.index('else   ! igtyp /= 1)'))
    a = text.index('                  do i=1,jlt', a)
    b = text.index('                  enddo', a)+len('                  enddo')
    transform = text[a:b]
    # The no-failure caller adds material damping only to membrane components;
    # its following LAW58 transform overwrites transverse components with elastic stress.
    a = text.index('                    tens(1:jlt,1) = signxx(1:jlt)+sigvxx(1:jlt)')
    b = text.index('                  else', a)
    damping = text[a:b]
    for index, name in enumerate(['xx', 'yy', 'xy', 'yz', 'zx'], 1):
        transform = transform.replace(f'sign{name}(i)', f'STRESS(1,{index})')
        damping = damping.replace(f'sign{name}(1:jlt)', f'STRESS(1:jlt,{index})')
        damping = damping.replace(f'sigv{name}(1:jlt)', f'VISC(1:jlt,{index})')
    driver = DRIVER.replace('      USE MINIQA_TYPES', '      USE MINIQA_TYPES\n      USE CONSTANT_MOD').replace('      DO\n      READ', '''      INTEGER I,II,JDIR
      INTEGER,PARAMETER :: JLT=1,NEL=1,IPT=1
      DOUBLE PRECISION DIR_A(2),DIR_B(2),POSLY(1,1),THK0(1),
     . EXX(1),EYY(1),EXY(1),KXX(1),KYY(1),KXY(1),
     . R1,S1,R2,S2,T1,T2,T3,ZT,TENS(1,5),SHELL_DEPS(1,5),
     . DEPSXX(1),DEPSYY(1),DEPSXY(1),RS1,RS2,R12A,R22A,
     . S12B,S22B,RS3,R3R3,S3S3
      DO
      READ''', 1)
    driver = driver.replace('      SHF=5D0/6D0', '      READ(*,*)SHF')
    driver = driver.replace('      DO J=1,NSTEP', '''      JDIR=1
      POSLY=0D0
      THK0=THK
      KXX=0D0
      KYY=0D0
      KXY=0D0
      DO J=1,NSTEP''')
    driver = driver.replace('      READ(*,*)TIME,DT,DEPS,STRAIN', '''      READ(*,*)TIME,DT,SHELL_DEPS,STRAIN,DIR_A,DIR_B
      EXX=SHELL_DEPS(1,1)
      EYY=SHELL_DEPS(1,2)
      EXY=SHELL_DEPS(1,3)
'''+fixed(projection)+'''      DEPS(1,1)=DEPSXX(1)
      DEPS(1,2)=DEPSYY(1)
      DEPS(1,3)=DEPSXY(1)
      DEPS(1,4:5)=SHELL_DEPS(1,4:5)''')
    driver = driver.replace('ALDT,SENSORS,11,TABLE', 'ALDT,SENSORS,4,TABLE')
    driver = driver.replace("      WRITE(*,'(*(ES26.17E3,1X))')STRESS,VISC,SOUND", fixed(damping)+fixed(transform)+"      WRITE(*,'(*(ES26.17E3,1X))')TENS\n      WRITE(*,'(*(ES26.17E3,1X))')STRESS,VISC,SOUND")
    src = scratch/'oracle.F'; src.write_text(unit+driver)
    flags = ['-O0', '-ffp-contract=off', '-ffixed-line-length-none', '-fcheck=all',
             '-finit-real=snan', '-ffpe-trap=invalid,zero,overflow']
    exe = scratch/'oracle'
    subprocess.run(['gfortran', *flags, str(src), '-o', str(exe)], cwd=scratch, check=True)
    controls, lines = [], []
    for dt, rotation, skew, shf, warp in product([.001,.01,.1],[0.,.73],[-.3,0.,.2],[0.,5/6],[1.,.005]):
        par = [.38,.38,0.,0.,.01,.095,.190,45.,.05,0.,1.,1.,.1,.1,0.,1.]
        lines.append(' '.join(map(str,[*par,8e-7,25.,.3,5.,1,warp,skew,7])))
        lines.append(str(shf))
        steps, total = [], [0.,0.,0.,0.,0.]
        for epoch, strain in enumerate([[0.,0.,0.,0.,0.],[.02,.01,.03,.002,-.001],[-.03,.02,-.04,-.003,.004],[.04,-.03,.02,.002,.003],[.01,.02,-.01,-.001,.002],[-.02,-.01,.03,.004,-.002],[.01,.01,.01,0.,0.]]):
            angle = rotation+.07*epoch
            a = angle
            b = angle+math.pi/2-math.atan(skew+.15*math.sin(epoch))
            directions = [[math.cos(a),math.sin(a)],[math.cos(b),math.sin(b)]]
            total = [total[i]+strain[i] for i in range(5)]
            time = epoch*dt
            step_dt = 0. if epoch==0 else dt
            steps.append(dict(time=time,dt=step_dt,increment=strain,total_strain=total[:2],directions=directions))
            lines.append(' '.join(map(str,[time,step_dt,*strain,*total,*directions[0],*directions[1]])))
        controls.append(dict(parameters=par,initial_shear_tangent=skew,warp=warp,shear_factor=shf,steps=steps))
    inputs='\n'.join(lines)+'\n';(scratch/'input.txt').write_text(inputs)
    result=subprocess.check_output([str(exe)],input=inputs,text=True)
    (scratch/'output.txt').write_text(result)
    rows=iter(result.splitlines())
    for c in controls:
        c['processed_parameters']=list(map(float,next(rows).split()))
        for s in c['steps']:
            stress=list(map(float,next(rows).split()));v=list(map(float,next(rows).split()))
            if len(stress)!=5 or len(v)!=54 or not all(map(math.isfinite,stress+v)):
                raise ValueError('Invalid shell/material response')
            s.update(stress=stress,material_stress=v[:5],viscous_stress=v[5:10],sound_speed=v[10],maximum_viscosity=v[11],state=v[14:])
    if next(rows,None) is not None: raise ValueError('Unexpected source output')
    document=dict(commit=COMMIT,qualified=False,physical_work_certified=False,
                  scope='Original analytic material plus selected no-failure ISMSTR4 MULAWC projection, damping and shell stress transform. Supplied evolving yarn directions and shell increments; no geometry/hourglass/full transient claim.',
                  sources=sources+[dict(path=caller_path,sha256=hashlib.sha256(caller).hexdigest())],
                  caller_blocks=dict(projection=projection,stress_transform=transform,damping=damping),
                  compiler_flags=flags,wrapper_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                  executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                  input_sha256=hashlib.sha256(inputs.encode()).hexdigest(),output_sha256=hashlib.sha256(result.encode()).hexdigest(),controls=controls)
    output.write_bytes(gzip.compress(json.dumps(document,allow_nan=False).encode(),mtime=0))
    print(f'{len(controls)} histories, {sum(len(c["steps"]) for c in controls)} shell updates')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['vendor','scratch','output']:p.add_argument(n,type=Path)
    a=p.parse_args();probe(a.vendor.resolve(),a.scratch.resolve(),a.output.resolve())
