"""Compile coupled ordinary-quad LAW19, membrane viscosity, MHVIS3 and force histories."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from probe_opencourant_fabric_reference import COMMIT
from probe_opencourant_cforc_runtime import probe as runtime_probe
from probe_opencourant_tr3_viscosity import probe as viscosity_probe
from probe_opencourant_fabric19_tr3 import material_unit, replace_once
from probe_opencourant_mhvis import mhvis_unit


def probe(vendor,build_root,scratch,output):
    scratch.mkdir(parents=True,exist_ok=False)
    runtime_path=scratch/'runtime.json.gz';runtime_probe(vendor,scratch/'runtime',runtime_path)
    viscosity_path=scratch/'viscosity.json.gz';viscosity_probe(vendor,build_root,scratch/'viscosity',viscosity_path)
    runtime=json.loads(gzip.decompress(runtime_path.read_bytes()));viscosity=json.loads(gzip.decompress(viscosity_path.read_bytes()))
    wrapper=(scratch/'runtime/oracle.F').read_text()
    wrapper=replace_once(wrapper,'      INTEGER I,J,K,STATUS,JFT,JLT','''      INTEGER NSTEP,ISTEP,IXC(7,1),PID(1),MAT(1),IPARTC(1),IGEO(300,1)
      DOUBLE PRECISION PAR(11),DIR(1,2),TIME,STATE(5),REFERENCE(1,3),
     . CURRENT(1,5),FACTOR,SPEED(1),COEFF,WORK,TOTALWORK,DAMP,DENS(1),
     . PM(200,1),GEO(300,1),HOUR(1,5),PARTSAV(12,1),
     . HVISC,HELAS,EHOUR,EANI(1),OLD_HOUR_WORK,YM(1),PR(1),ALPE(1),
     . VISCMX(1),H1(1),H2(1),H14(1),H24(1),H34(1),MEM_COEF,FLEX_COEF,NU21
      COMMON /MINIQA_HOUR/ HVISC,HELAS,EHOUR
      INTEGER I,J,K,STATUS,JFT,JLT''')
    a=wrapper.index('      DO\n      READ(*,*,IOSTAT=STATUS)DT1C');b=wrapper.index('      X1=X(1,1)',a)
    wrapper=wrapper[:a]+'''      IXC(:,1)=(/1,1,2,3,4,0,0/)
      PID=1
      MAT=1
      IPARTC=1
      IGEO=0
      IGEO(11,1)=9
      PM=0D0
      GEO=0D0
      ALPE=1D0
      DO
      READ(*,*,IOSTAT=STATUS)PAR,DIR,DAMP,THK,SMSTR,GSTR,FOR,
     . MEM_COEF,FLEX_COEF,GEO(17,1),HVISC,HELAS,NSTEP
      IF(STATUS<0)EXIT
      IF(STATUS/=0)STOP 1
      STATE=0D0
      REFERENCE=0D0
      TOTALWORK=0D0
      DENS=PAR(7)
      MOM=0D0
      HOUR=0D0
      PARTSAV=0D0
      EANI=0D0
      EHOUR=0D0
      NU21=PAR(3)*PAR(2)/PAR(1)
      YM=MAX(PAR(1),PAR(2))/(1D0-PAR(3)*NU21)
      PR=PAR(3)
      PM(24,1)=YM(1)
      PM(22,1)=PAR(4)
      DO ISTEP=1,NSTEP
      READ(*,*)TIME,DT1C,((X(J,K),J=1,3),K=1,4),
     . ((V(J,K),J=1,3),K=1,4),((R(J,K),J=1,3),K=1,4)
'''+wrapper[b:]
    wrapper=replace_once(wrapper,'      CALL CFINT3(1,1,FOR,MOM,THK,THK02,', '''      CALL MINIQA_MATERIAL(PAR,DIR,TIME,GSTR,STATE,REFERENCE,
     . CURRENT,FACTOR,SPEED(1))
      CALL MINIQA_VISC(DT1C,DAMP,AREA,DENS,SPEED,THK,FOR,CURRENT,
     . EXX,EYY,EXY,EYZ,EXZ,COEFF,WORK)
      TOTALWORK=TOTALWORK+WORK
      OLD_HOUR_WORK=EANI(1)
      H1=MEM_COEF
      H2=FLEX_COEF
      VISCMX=SQRT(1D0+DAMP*DAMP)-DAMP
      CALL MHVIS3(1,1,PM,THK,HOUR,OFFG,PX1,PX2,PY1,PY2,IXC,DT1C,
     . SPEED,DENS,STI,EANI,GEO,PID,STIR,MAT,THK,VISCMX,ALPE,IPARTC,
     . PARTSAV,4,0,11,RX1,RX2,RX3,RX4,RY1,RY2,RY3,RY4,
     . VX1,VX2,VX3,VX4,VY1,VY2,VY3,VY4,VZ1,VZ2,VZ3,VZ4,
     . B11,B12,B13,B14,B21,B22,B23,B24,AREA,YM,PR,VHX,VHY,
     . H11,H12,H13,H14,H21,H22,H23,H24,H31,H32,H33,H34,H1,H2,IGEO,1,19,YM)
      WRITE(*,'(*(ES26.17E3,1X))')STATE,REFERENCE,CURRENT,FOR,
     . COEFF,WORK,TOTALWORK,SPEED,FACTOR,HOUR,
     . H11,H12,H13,H14,H21,H22,H23,H24,H31,H32,H33,H34,
     . B11,B12,B13,B14,B21,B22,B23,B24,EANI,PARTSAV(8,1),EHOUR,
     . EANI(1)-OLD_HOUR_WORK,H1,H2
      CALL CFINT3(1,1,FOR,MOM,THK,THK02,''')
    # OFFG=2 is the reference-geometry state, while material/activity OFF=1.
    wrapper=wrapper.replace('CALL MHVIS3(1,1,PM,THK,HOUR,OFFG,','CALL MHVIS3(1,1,PM,THK,HOUR,ACTIVE,')
    wrapper=replace_once(wrapper,'      DOUBLE PRECISION X21,','      DOUBLE PRECISION ACTIVE(1)\n      DOUBLE PRECISION X21,')
    wrapper=replace_once(wrapper,'      ALPE=1D0','      ALPE=1D0\n      ACTIVE=1D0')
    wrapper=replace_once(wrapper,'      ENDDO\n      END\n','      ENDDO\n      ENDDO\n      END\n')
    material,material_sources=material_unit(vendor)
    path='engine/source/airbag/mhvis3.F';hg_raw=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{path}'])
    file=scratch/'oracle.F';file.write_text(wrapper+material+mhvis_unit(hg_raw.decode()))
    vis=(scratch/'viscosity/oracle.F90').read_text()
    vis=replace_once(vis,'program tr3_viscosity','subroutine MINIQA_VISC(dt1,dm,area,rho,ssp,thickness,for,current,exx,eyy,exy,eyz,exz,coefficient,work)')
    vis=replace_once(vis,'integer :: status','real(wp) :: coefficient,work')
    a=vis.index(' do\n');b=vis.index('          degmb(1:jlt) =',a);vis=vis[:a]+vis[b:]
    a=vis.index("write(*,'(*(ES26.17E3,1X))')");vis=vis[:a]+'coefficient=visc(1)\nwork=eint\nend subroutine\n'
    vfile=scratch/'viscosity.F90';vfile.write_text(vis)
    flags=['-O0','-ffp-contract=off','-ffixed-line-length-none','-fcheck=all','-I'+str(build_root/'build/CMakeFiles/modules')]
    exe=scratch/'oracle';subprocess.run(['gfortran',*flags,str(file),str(vfile),'-o',str(exe)],check=True)
    dependencies=[Path('crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/initial_state_source.json.gz'),Path('crates/sonium-fem/tests/fixtures/fabric_preload_source.json')]
    original=json.loads(gzip.decompress(dependencies[0].read_bytes()));synthetic=json.loads(dependencies[1].read_text())
    if original['commit']!=COMMIT or synthetic['commit']!=COMMIT:raise ValueError('Initializer source commit changed')
    initials=[c for c in original['controls'] if c['kind']==4 and c['element'] is not None]
    initials += [c for c in synthetic['controls'] if len(c['folded'])==4 and c['element'] is None]
    if len(initials)!=591:raise ValueError('Incomplete ordinary quad initialization')
    scenarios=[];lines=[]
    for initial in initials:
        c=dict(initial);c['legacy_zero_stress']=c.get('legacy_zero_stress',c['zero_stress'])
        local=sum(c['local'][1:],[]);processed_young=max(c['young'])/(1-c['poisson12']*(c['poisson12']*c['young'][1]/c['young'][0]))
        h4=0. if c['element'] is not None else .0001
        for damping in [0.,.25]:
            for reference_start in [0.,.025]:
                for zero_stress in [0.,1.]:
                    s=dict(initial=c,damping=damping,density=8e-7,reference_start=reference_start,zero_stress=zero_stress,processed_young=processed_young,membrane_coefficient=.01,flexural_coefficient=.01,v_shape_coefficient=h4,hvisc=.5,helas=.5,steps=[])
                    par=[*c['young'],c['poisson12'],*([c['shear']]*3),8e-7,c['compression_ratio'],zero_stress,int(reference_start>0),reference_start]
                    header=[*par,*c['direction'],damping,c['thickness'],*local,*c['accumulated_strain'],*([0.]*5),*c['shell_stress'],0.,0.,.01,.01,h4,.5,.5,9]
                    lines.append(' '.join(format(v,'.17g') for v in header))
                    scales=[(1.,1.,0.),(1.02,.99,.02),(1.04,1.02,-.03),(1.01,1.03,.01),(.98,.96,.03),(1.03,1.01,-.02),(.97,1.02,0.),(1.,1.,.01),(1.01,.99,0.)]
                    for j,(sx,sy,sh) in enumerate(scales):
                        corners=[[c['folded'][0][k]+c['frame'][0][k]*(sx*x+sh*y)+c['frame'][1][k]*sy*y for k in range(3)] for x,y in c['local']]
                        if j==0:corners=c['folded']
                        dt=0. if j==0 else [.0001,.003,.01][j%3]
                        velocity=[[.003*(j+1)*(i+1)+.001*y,-.002*(j+1)*(i+2)-.001*z,.004*(i*i+1)+.0005*x] for i,(x,y,z) in enumerate(corners)]
                        angular=[[.005*i*(j+1),-.004*(i+1),.003*i] for i in range(4)]
                        step=dict(time=.01*j,dt=dt,corners=corners,velocity=velocity,angular=angular);s['steps'].append(step)
                        lines.append(' '.join(format(v,'.17g') for v in [step['time'],dt,*sum(corners,[]),*sum(velocity,[]),*sum(angular,[])]))
                    scenarios.append(s)
    inputs='\n'.join(lines)+'\n';(scratch/'inputs.txt').write_text(inputs)
    result=subprocess.check_output([str(exe)],input=inputs,text=True);(scratch/'output.txt').write_text(result)
    rows=iter(result.splitlines());count=0
    for s in scenarios:
        for step in s['steps']:
            values=[list(map(float,next(rows).split())) for _ in range(5)]
            if [len(v) for v in values]!=[30,28,16,54,24]:raise ValueError('Coupled ordinary-quad layout changed')
            step.update(geometry=values[0],raw=values[1],strain=values[2],response=values[3],force=values[4]);count+=1
    if next(rows,None) is not None:raise ValueError('Unexpected trailing source output')
    doc=dict(commit=COMMIT,full_case_qualified=False,physical_work_certified=False,scope='Coupled ordinary IHBE4/ISMSTR11/ISHFRAM0 LAW19 one-point material,ordinary membrane viscosity,MHVIS3 and global force/work controlled histories. All588 original quads and3 distorted controls;not a full native bag trajectory.',
             sources=runtime['sources']+viscosity['sources']+material_sources+[dict(path=path,sha256=hashlib.sha256(hg_raw).hexdigest())],constants=viscosity['constants'],
             dependencies=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in dependencies],
             wrapper_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),viscosity_wrapper_sha256=hashlib.sha256(vfile.read_bytes()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),input_sha256=hashlib.sha256(inputs.encode()).hexdigest(),output_sha256=hashlib.sha256(result.encode()).hexdigest(),
             compiler_flags=flags,compiler_version=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],scenarios=scenarios,steps=count)
    output.write_bytes(gzip.compress(json.dumps(doc,separators=(',',':'),allow_nan=False).encode(),mtime=0));print(f'{count} coupled ordinaryquad updates across{len(scenarios)} histories retained')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build_root','scratch','output']:p.add_argument(name,type=Path)
    a=p.parse_args();probe(a.vendor,a.build_root,a.scratch,a.output)
