"""Compile coupled selected-TR3 geometry, LAW19 history, viscosity, force and work controls."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from probe_opencourant_fabric_reference import COMMIT, routine
from probe_opencourant_tr3_runtime import probe as runtime_probe
from probe_opencourant_tr3_viscosity import probe as viscosity_probe


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'Unexpected source-wrapper anchor: {old}')
    return text.replace(old, new)


def material_unit(vendor):
    paths = ['starter/source/materials/mat/mat019/hm_read_mat19.F',
             'engine/source/materials/mat/mat019/sigeps19c.F',
             'engine/source/airbag/roto.F', 'engine/source/airbag/uroto.F']
    raw = [subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{p}']) for p in paths]
    starter, engine, roto, uroto = [v.decode() for v in raw]
    a = starter.index('      N21    =')
    coefficients = starter[a:starter.index('C-----------------------------------------------------', a)]
    body = engine[engine.index('      ISENS = IPARAM(1)'):engine.index('      RETURN')]
    wrapper = '''      SUBROUTINE MINIQA_MATERIAL(PAR,DIR,TIME,STRAIN,STATE,
     . REFERENCE,STRESS,FACTOR,SPEED)
      IMPLICIT NONE
      TYPE SENSOR_STR_
        DOUBLE PRECISION TSTART
      END TYPE
      TYPE(SENSOR_STR_) SENSOR_TAB(1)
      INTEGER NEL,I,ISENS,NPTTOT,IPARAM(1)
      PARAMETER(NEL=1,NPTTOT=1)
      LOGICAL FLAG_ZCFAC
      DOUBLE PRECISION PAR(11),DIR(1,2),TIME,STRAIN(1,8),STATE(5),
     . REFERENCE(1,3),STRESS(1,5),FACTOR,SPEED,TENS(1,5)
      DOUBLE PRECISION UPARAM(15),ZCFAC(1,2),SHF(1),SSP(1)
      DOUBLE PRECISION EPSXX(1),EPSYY(1),EPSXY(1),EPSYZ(1),EPSZX(1)
      DOUBLE PRECISION SIGOXX(1),SIGOYY(1),SIGOXY(1),SIGOYZ(1),SIGOZX(1)
      DOUBLE PRECISION SIGNXX(1),SIGNYY(1),SIGNXY(1),SIGNYZ(1),SIGNZX(1)
      DOUBLE PRECISION SIGI(1,3),ET(1),E11,E22,NU12,NU21,N12,N21
      DOUBLE PRECISION G12,G23,G31,A11,A12,A22,RCOMP,S,D,P1,P2,R,BETA
      DOUBLE PRECISION ZEROSTRESS,TSTART,DSIG,TT,DETC,C1,RHO0
      DOUBLE PRECISION ONE,ZERO,HALF
      ONE=1D0
      ZERO=0D0
      HALF=.5D0
      FLAG_ZCFAC=.FALSE.
      E11=PAR(1)
      E22=PAR(2)
      N12=PAR(3)
      G12=PAR(4)
      G23=PAR(5)
      G31=PAR(6)
      RHO0=PAR(7)
      RCOMP=PAR(8)
      ZEROSTRESS=PAR(9)
      IPARAM(1)=NINT(PAR(10))
      SENSOR_TAB(1)%TSTART=PAR(11)
''' + coefficients.replace('      SSP =', '      SPEED =') + '''      IF(RCOMP==ZERO)RCOMP=ONE
      RCOMP=MAX(RCOMP,1D-3)
      UPARAM=(/E11,E22,N12,N21,G12,G23,G31,RCOMP,SPEED,
     . A11,A22,A12,ZERO,ZEROSTRESS,ZERO/)
      SHF=ZERO
      TT=TIME
      SIGI=REFERENCE
      SIGOXX=STATE(1)
      SIGOYY=STATE(2)
      SIGOXY=STATE(3)
      SIGOYZ=STATE(4)
      SIGOZX=STATE(5)
      TENS(1,:)=(/STRAIN(1,1),STRAIN(1,2),HALF*STRAIN(1,3),
     . HALF*STRAIN(1,4),HALF*STRAIN(1,5)/)
      CALL ROTOV(1,1,TENS,DIR,1)
      EPSXX=TENS(1,1)
      EPSYY=TENS(1,2)
      EPSXY=2D0*TENS(1,3)
      EPSYZ=2D0*TENS(1,4)
      EPSZX=2D0*TENS(1,5)
''' + body + '''      STATE=(/SIGNXX(1),SIGNYY(1),SIGNXY(1),SIGNYZ(1),SIGNZX(1)/)
      REFERENCE=SIGI
      FACTOR=ET(1)
      SPEED=SSP(1)
      TENS(1,:)=STATE
      CALL UROTOV(1,1,TENS,DIR,1)
      STRESS=TENS
      END
'''
    wrapper += routine(roto,'ROTOV') + routine(uroto,'UROTOV')
    return wrapper, [dict(path=p,sha256=hashlib.sha256(v).hexdigest()) for p,v in zip(paths,raw,strict=True)]


def probe(vendor, build_root, scratch, output):
    scratch.mkdir(parents=True,exist_ok=False)
    runtime_path=scratch/'runtime.json.gz';runtime_probe(vendor,scratch/'runtime',runtime_path)
    viscosity_path=scratch/'viscosity.json.gz';viscosity_probe(vendor,build_root,scratch/'viscosity',viscosity_path)
    runtime=json.loads(gzip.decompress(runtime_path.read_bytes()))
    viscosity=json.loads(gzip.decompress(viscosity_path.read_bytes()))
    wrapper=(scratch/'runtime/oracle.F').read_text()
    wrapper=replace_once(wrapper,'      INTEGER JFT,JLT,I,J,K,STATUS,IREP','''      INTEGER NSTEP,ISTEP
      DOUBLE PRECISION PAR(11),DIR(1,2),TIME,STATE(5),REFERENCE(1,3),
     . CURRENT(1,5),FACTOR,SPEED,COEFF,WORK,TOTALWORK,DAMP,DENS
      INTEGER JFT,JLT,I,J,K,STATUS,IREP''')
    start=wrapper.index('      DO\n      READ(*,*,IOSTAT=STATUS)DT1')
    end=wrapper.index('      X1=X(1,1)',start)
    wrapper=wrapper[:start]+'''      DO
      READ(*,*,IOSTAT=STATUS)PAR,DIR,DAMP,THK,SMSTR,GSTR,FOR,NSTEP
      IF(STATUS<0)EXIT
      IF(STATUS/=0)STOP 1
      STATE=0D0
      REFERENCE=0D0
      TOTALWORK=0D0
      DENS=PAR(7)
      MOM=0D0
      DO ISTEP=1,NSTEP
      READ(*,*)TIME,DT1,((X(J,K),J=1,3),K=1,3),
     . ((V(J,K),J=1,3),K=1,3),((R(J,K),J=1,3),K=1,3)
'''+wrapper[end:]
    wrapper=replace_once(wrapper,'      ECOS=1D0','''      CALL MINIQA_MATERIAL(PAR,DIR,TIME,GSTR,STATE,REFERENCE,
     . CURRENT,FACTOR,SPEED)
      CALL MINIQA_VISC(DT1,DAMP,AREA,DENS,SPEED,THK,FOR,CURRENT,
     . EXX,EYY,EXY,EYZ,EZX,COEFF,WORK)
      TOTALWORK=TOTALWORK+WORK
      WRITE(*,'(*(ES26.17E3,1X))')STATE,REFERENCE,CURRENT,FOR,
     . COEFF,WORK,TOTALWORK,SPEED,FACTOR
      ECOS=1D0''')
    wrapper=replace_once(wrapper,'      ENDDO\n      END\n','      ENDDO\n      ENDDO\n      END\n')
    material,sources=material_unit(vendor)
    file=scratch/'oracle.F';file.write_text(wrapper+material)
    vis=(scratch/'viscosity/oracle.F90').read_text()
    vis=replace_once(vis,'program tr3_viscosity','''subroutine MINIQA_VISC(dt1,dm,area,rho,ssp,thickness,for,current,exx,eyy,exy,eyz,exz,coefficient,work)''')
    vis=replace_once(vis,'integer :: status','real(wp) :: coefficient,work')
    a=vis.index(' do\n');b=vis.index('          degmb(1:jlt) =',a)
    vis=vis[:a]+vis[b:]
    a=vis.index("write(*,'(*(ES26.17E3,1X))')")
    vis=vis[:a]+'''coefficient=visc(1)
work=eint
end subroutine
'''
    vfile=scratch/'viscosity.F90';vfile.write_text(vis)
    flags=['-O0','-ffp-contract=off','-ffixed-line-length-none','-fcheck=all','-I'+str(build_root/'build/CMakeFiles/modules')]
    exe=scratch/'oracle';subprocess.run(['gfortran',*flags,str(file),str(vfile),'-o',str(exe)],check=True)
    dependency=Path('crates/sonium-fem/tests/fixtures/tr3_preload_source.json')
    initial=json.loads(dependency.read_text())
    if initial['commit']!=COMMIT:raise ValueError('Preload commit changed')
    scenarios=[];lines=[]
    for c in initial['controls']:
        if c['legacy_frame']!=1:continue
        for damping in [0.,.25]:
            for reference_start in [0.,.025]:
                for zero_stress in [0.,1.]:
                    s=dict(initial=c,damping=damping,density=8e-7,reference_start=reference_start,zero_stress=zero_stress,steps=[])
                    par=[*c['young'],c['poisson12'],*([c['shear']]*3),8e-7,c['compression_ratio'],zero_stress,int(reference_start>0),reference_start]
                    header=[*par,*c['direction'],damping,c['thickness'],*c['local'],*c['accumulated_strain'],*([0.]*5),*c['shell_stress'],0.,0.,9]
                    lines.append(' '.join(format(v,'.17g') for v in header))
                    scales=[(1.,1.,0.),(1.02,.99,.02),(1.04,1.02,-.03),(1.01,1.03,.01),(.98,.96,.03),(1.03,1.01,-.02),(.97,1.02,0.),(1.,1.,.01),(1.01,.99,0.)]
                    for j,(sx,sy,sh) in enumerate(scales):
                        corners=[]
                        for x,y in [(0.,0.),(c['local'][0],0.),(c['local'][1],c['local'][2])]:
                            corners.append([c['folded'][0][k]+c['frame'][0][k]*(sx*x+sh*y)+c['frame'][1][k]*sy*y for k in range(3)])
                        if j==0:corners=c['folded']
                        dt=0. if j==0 else [.0001,.003,.01][j%3]
                        velocity=[[.003*(j+1)*(i+1)+.001*y,-.002*(j+1)*(i+2)-.001*z,.004*(i*i+1)+.0005*x] for i,(x,y,z) in enumerate(corners)]
                        angular=[[.005*i*(j+1),-.004*(i+1),.003*i] for i in range(3)]
                        step=dict(time=.01*j,dt=dt,corners=corners,velocity=velocity,angular=angular)
                        s['steps'].append(step)
                        values=[step['time'],dt,*sum(corners,[]),*sum(velocity,[]),*sum(angular,[])]
                        lines.append(' '.join(format(v,'.17g') for v in values))
                    scenarios.append(s)
    text='\n'.join(lines)+'\n';(scratch/'inputs.txt').write_text(text)
    result=subprocess.check_output([str(exe)],input=text,text=True);(scratch/'output.txt').write_text(result)
    rows=iter(result.splitlines());count=0
    for s in scenarios:
        for step in s['steps']:
            values=[list(map(float,next(rows).split())) for _ in range(5)]
            if [len(v) for v in values]!=[20,11,16,23,18]:raise ValueError('Coupled TR3 output layout changed')
            step.update(geometry=values[0],raw=values[1],strain=values[2],response=values[3],force=values[4]);count+=1
    if next(rows,None) is not None:raise ValueError('Unexpected trailing source output')
    doc=dict(commit=COMMIT,full_case_qualified=False,physical_work_certified=False,
             scope='Controlled coupled legacy-frame TR3 geometry, LAW19 state, ordinary one-point viscosity/work and force histories; not full native bag trajectories.',
             sources=runtime['sources']+viscosity['sources']+sources,constants=viscosity['constants'],
             dependency=dict(path=str(dependency),sha256=hashlib.sha256(dependency.read_bytes()).hexdigest()),
             wrapper_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),viscosity_wrapper_sha256=hashlib.sha256(vfile.read_bytes()).hexdigest(),
             executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),input_sha256=hashlib.sha256(text.encode()).hexdigest(),output_sha256=hashlib.sha256(result.encode()).hexdigest(),
             compiler_flags=flags,compiler_version=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],scenarios=scenarios,steps=count)
    output.write_bytes(gzip.compress(json.dumps(doc,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    print(f'{count} compiled coupled TR3 updates in {len(scenarios)} histories retained')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build_root','scratch','output']:p.add_argument(name,type=Path)
    a=p.parse_args();probe(a.vendor,a.build_root,a.scratch,a.output)
