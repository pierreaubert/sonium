"""Compile pinned ACCELE/BCS10/BCS1V/VELOCITY/DEPLA nodal update controls."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
from probe_opencourant_fabric_reference import COMMIT
from probe_opencourant_qbat_velocity import constant_provenance


def unit(raw, name):
    source = raw.decode()
    source = source[source.index('      SUBROUTINE '):]
    source = re.sub(r'^#include[^\n]*\n', '', source, flags=re.M)
    insertion = source.index('C-----------------------------------------------')
    environment = '      USE MINIQA_ENV\n      IMPLICIT NONE\n'
    if name != 'DEPLA':
        environment += '      INTEGER, PARAMETER :: NUMNOD=1\n'
    source = source[:insertion] + environment + source[insertion:]
    return source.replace('my_real', 'DOUBLE PRECISION')


def probe(vendor, build_root, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    paths = ['engine/source/assembly/accele.F',
             'engine/source/constraints/general/bcs/bcs10.F',
             'engine/source/constraints/general/bcs/bcs1.F',
             'engine/source/assembly/velocity.F',
             'engine/source/assembly/displacement.F',
             'engine/source/engine/resol.F',
             'common_source/modules/constant_mod.F']
    raw = [subprocess.check_output(['git', '-C', str(vendor), 'show', f'{COMMIT}:{p}']) for p in paths]
    identity = constant_provenance(raw[-1], (build_root/paths[-1]).read_bytes())
    averaging = next(line for line in raw[-2].decode().splitlines() if 'DT12=HALF*(DT1+DT2)' in line)
    wrapper = '''      MODULE MINIQA_ENV
      USE CONSTANT_MOD, ONLY: ONE,ZERO,HALF
      IMPLICIT NONE
      INTEGER, PARAMETER :: N2D=0,NMULT=0,INT22=0,IRODDL=1,NNPBY=1,
     . NRBODY=0,ISIGI=0,IRESP=0,ISECUT=0,IISROT=0,IMPOSE_DR=0,
     . IDROT=0,LSKEW=9,SISKEW=1,SICODT=1,SSKEW=9
      DOUBLE PRECISION DT1,DT2,DT12
      END MODULE
      PROGRAM NODAL_MOTION
      USE MINIQA_ENV
      IMPLICIT NONE
      INTEGER STATUS,ITAB(1),NALE(1),NPBY(1,1),ICODT(1),
     . ICODR(1),ISKEW(1),FIXED
      DOUBLE PRECISION A(3,1),AR(3,1),V(3,1),VR(3,1),MS(1),
     . XI(1),MS2D(1),X(3,1),D(3,1),DR(3,1),XDP(3,1),DDP(3,1),
     . FZERO(3,1),SKEW(9,1),ACC(3,1),RACC(3,1)
      ITAB=1
      NALE=0
      NPBY=0
      ICODR=0
      ISKEW=1
      SKEW=0D0
      FZERO=0D0
      MS2D=0D0
      DO
        READ(*,*,IOSTAT=STATUS)X,D,V,VR,A,AR,MS,XI,DT1,DT2,FIXED
        IF(STATUS<0)EXIT
        IF(STATUS/=0)STOP 1
        ICODT=7*FIXED
        DR=0D0
        XDP=X
        DDP=D
'''+averaging+'''
        CALL ACCELE(A,AR,V,MS,XI,1,NALE,MS2D,1,NPBY)
        CALL BCS10(1,1,ICODT,ICODR,ISKEW,SKEW,A,AR,MS,V,VR)
        ACC=A
        RACC=AR
        CALL VELOCITY(A,AR,V,VR,FZERO,ITAB,NALE)
        CALL DEPLA(V,D,X,VR,DR,XDP,DDP,1)
        WRITE(*,'(*(ES26.17E3,1X))')ACC,RACC,V,VR,X,D,A,AR
      ENDDO
      END
'''+''.join(unit(body, name) for body,name in zip(raw[:5], ['ACCELE','BCS10','BCS1V','VELOCITY','DEPLA'], strict=True))
    file=scratch/'oracle.F';file.write_text(wrapper)
    flags=['-O0','-ffp-contract=off','-ffixed-line-length-none','-fcheck=all','-I'+str(build_root/'build/CMakeFiles/modules')]
    exe=scratch/'oracle';subprocess.run(['gfortran',*flags,str(file),'-o',str(exe)],check=True)
    dependency=Path('crates/sonium-fem/tests/fixtures/fabric_mass_selected_source.json')
    mass=json.loads(dependency.read_text())
    if mass['commit']!=COMMIT or mass['quad_ihbe']!=4 or len(mass['controls'])!=612:
        raise ValueError('Selected mass provenance changed')
    controls=[];lines=[]
    for idx,e in enumerate(mass['controls']):
        for dt1,dt2 in [(0.,.01),(.01,.01),(.01,.005),(.005,.01)]:
            for fixed in [False,True]:
                c=dict(element=e['element'],position=e['reference'][0],displacement=[.001,-.002,.003],
                       velocity=[.3,-.2,.1],angular=[-.07,.02,.05],
                       force=[1e-5*(1+idx%7),-2e-5,3e-6],moment=[-1e-4,3e-5,2e-4],
                       mass=e['mass'][0],inertia=e['inertia'][0],previous_dt=dt1,dt=dt2,fixed=fixed)
                controls.append(c)
                values=[*c['position'],*c['displacement'],*c['velocity'],*c['angular'],*c['force'],*c['moment'],c['mass'],c['inertia'],dt1,dt2,int(fixed)]
                lines.append(' '.join(format(v,'.17g') for v in values))
    inputs='\n'.join(lines)+'\n';(scratch/'inputs.txt').write_text(inputs)
    result=subprocess.check_output([str(exe)],input=inputs,text=True);(scratch/'output.txt').write_text(result)
    rows=result.splitlines()
    if len(rows)!=len(controls):raise ValueError('Incomplete nodal controls')
    for c,line in zip(controls,rows,strict=True):
        c['response']=list(map(float,line.split()))
        if len(c['response'])!=24:raise ValueError('Unexpected nodal response layout')
    doc=dict(commit=COMMIT,full_case_qualified=False,scope='Full pinned ACCELE,BCS10,BCS1V,VELOCITY and DEPLA bodies with wrapper environments selecting positive mass/inertia,3D,no ALE,FVM,initial force balancing or extended coordinate storage. Both fixed and free translations;rotations free. Original mass ranges on612 shells and four timestep pairs. Not a complete original nodal transient.',constants=identity,sources=[dict(path=p,sha256=hashlib.sha256(b).hexdigest()) for p,b in zip(paths,raw,strict=True)],dependency=dict(path=str(dependency),sha256=hashlib.sha256(dependency.read_bytes()).hexdigest()),wrapper_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),input_sha256=hashlib.sha256(inputs.encode()).hexdigest(),output_sha256=hashlib.sha256(result.encode()).hexdigest(),compiler_flags=flags,compiler_version=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],controls=controls)
    output.write_bytes(gzip.compress(json.dumps(doc,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    print(f'{len(controls)} pinned nodal motion controls retained')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build_root','scratch','output']:p.add_argument(name,type=Path)
    a=p.parse_args();probe(a.vendor,a.build_root,a.scratch,a.output)
