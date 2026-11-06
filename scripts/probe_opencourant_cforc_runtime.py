"""Compile selected IHBE4 ordinary-quad geometry, deformation, strain and force operators."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
from probe_opencourant_fabric_reference import COMMIT
from probe_opencourant_tr3_runtime import unit as tr3_unit


def unit(source,name):
    return tr3_unit(source,name).replace('NIXTG=6,','NIXTG=6,ISHFRAM=0,')


def probe(vendor,scratch,output,strain_mode=11):
    if strain_mode not in (2,4,11): raise ValueError("Unsupported strain mode")
    scratch.mkdir(parents=True,exist_ok=False)
    names=['cnvec3','cderi3','cdefo3','ccurv3','cstra3','cfint3']
    paths=[f'engine/source/elements/shell/coque/{name}.F' for name in names]
    raw=[subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{p}']) for p in paths]
    vec,deri,defo,curv,stra,fint=[v.decode() for v in raw]
    a=vec.index('      DO I=JFT,JLT',vec.index('C======================================================================='))
    frame=vec[a:vec.index('      IF (IREP > 0)',a)]
    a=vec.index('        DO I=JFT,JLT',vec.index('      IF (ISHFRAM == 0'))
    frame+=vec[a:vec.index('      ELSEIF (ISHFRAM == 2)',a)]
    scalars='X1 X2 X3 X4 Y1 Y2 Y3 Y4 Z1 Z2 Z3 Z4 E1X E1Y E1Z E2X E2Y E2Z E3X E3Y E3Z XL2 XL3 XL4 YL2 YL3 YL4 ZL2 AREA PX1 PX2 PY1 PY2 OFFG STI STIR VHX VHY A_I UX1 UX2 UX3 UX4 UY1 UY2 UY3 UY4 EXX EYY EXY EYZ EXZ KXX KYY KXY VX1 VX2 VX3 VX4 VY1 VY2 VY3 VY4 VZ1 VZ2 VZ3 VZ4 RX1 RX2 RX3 RX4 RY1 RY2 RY3 RY4 WXY SHF THK THK02 F11 F12 F13 F14 F21 F22 F23 F24 F31 F32 F33 F34 M11 M12 M13 M14 M21 M22 M23 M24 M31 M32 M33 M34 H11 H12 H13 H21 H22 H23 H31 H32 H33 B11 B12 B13 B14 B21 B22 B23 B24'.split()
    wrapper='''      PROGRAM CFORC_RUNTIME
      IMPLICIT NONE
      INTEGER I,J,K,STATUS,JFT,JLT
      PARAMETER(JFT=1,JLT=1)
      DOUBLE PRECISION X(3,4),V(3,4),R(3,4),SMSTR(6),DT1C(1)
      DOUBLE PRECISION VL1(1,3),VL2(1,3),VL3(1,3),VL4(1,3)
      DOUBLE PRECISION VRL1(1,3),VRL2(1,3),VRL3(1,3),VRL4(1,3)
      DOUBLE PRECISION GSTR(1,8),FOR(1,5),MOM(1,3),EPSDOT(6,1),
     . F_DEF(1,8),GSTRW(1),FZERO(3,4,1)
      DOUBLE PRECISION X21,X32,X34,X41,Y21,Y32,Y34,Y41,
     . Z21,Z32,Z34,Z41,SUMA,S1,S2
      DOUBLE PRECISION,PARAMETER :: ONE=1D0,EM20=1D-20
'''
    wrapper+=''.join('      DOUBLE PRECISION '+','.join(n+'(1)' for n in scalars[i:i+6])+'\n' for i in range(0,len(scalars),6))
    wrapper+='''      DO
      READ(*,*,IOSTAT=STATUS)DT1C,THK,((X(J,K),J=1,3),K=1,4),
     . SMSTR,((V(J,K),J=1,3),K=1,4),((R(J,K),J=1,3),K=1,4),
     . GSTR,FOR,MOM,H11,H12,H13,H21,H22,H23,H31,H32,H33,
     . B11,B12,B13,B14,B21,B22,B23,B24
      IF(STATUS<0)EXIT
      IF(STATUS/=0)STOP 1
      X1=X(1,1)
      X2=X(1,2)
      X3=X(1,3)
      X4=X(1,4)
      Y1=X(2,1)
      Y2=X(2,2)
      Y3=X(2,3)
      Y4=X(2,4)
      Z1=X(3,1)
      Z2=X(3,2)
      Z3=X(3,3)
      Z4=X(3,4)
      VL1(1,:)=V(:,1)
      VL2(1,:)=V(:,2)
      VL3(1,:)=V(:,3)
      VL4(1,:)=V(:,4)
      VRL1(1,:)=R(:,1)
      VRL2(1,:)=R(:,2)
      VRL3(1,:)=R(:,3)
      VRL4(1,:)=R(:,4)
      OFFG=2D0
      SHF=0D0
      THK02=THK*THK
      WXY=0D0
      FZERO=0D0
      EPSDOT=0D0
      F_DEF=0D0
      GSTRW=0D0
      UX1=0D0
      UX2=0D0
      UX3=0D0
      UX4=0D0
      UY1=0D0
      UY2=0D0
      UY3=0D0
      UY4=0D0
'''+frame+'''      CALL CDERI3(1,1,SMSTR,OFFG,STI,STIR,AREA,PX1,PX2,PY1,PY2,
     . XL2,XL3,XL4,YL2,YL3,YL4,ZL2,X1,X2,X3,X4,Y1,Y2,Y3,Y4,
     . Z1,Z2,Z3,Z4,E1X,E1Y,E1Z,E2X,E2Y,E2Z,E3X,E3Y,E3Z,
     . VHX,VHY,A_I,UX1,UX2,UX3,UX4,UY1,UY2,UY3,UY4,1,11)
      WRITE(*,'(*(ES26.17E3,1X))')E1X,E1Y,E1Z,E2X,E2Y,E2Z,
     . E3X,E3Y,E3Z,XL2,YL2,XL3,YL3,XL4,YL4,PX1,PX2,PY1,PY2,
     . AREA,VHX,VHY,UX1,UX2,UX3,UX4,UY1,UY2,UY3,UY4
      CALL CDEFO3(1,1,VL1,VL2,VL3,VL4,DT1C,PX1,PX2,PY1,PY2,
     . AREA,EXX,EYY,EXY,EXZ,EYZ,XL2,XL3,XL4,YL2,YL3,YL4,ZL2,
     . VX1,VX2,VX3,VX4,VY1,VY2,VY3,VY4,VZ1,VZ2,VZ3,VZ4,
     . E1X,E1Y,E1Z,E2X,E2Y,E2Z,E3X,E3Y,E3Z,4)
      CALL CCURV3(1,1,VRL1,VRL2,VRL3,VRL4,PX1,PX2,PY1,PY2,AREA,
     . RX1,RX2,RX3,RX4,RY1,RY2,RY3,RY4,
     . E1X,E1Y,E1Z,E2X,E2Y,E2Z,E3X,E3Y,E3Z,KXX,KYY,KXY,EXZ,EYZ,WXY,11)
      WRITE(*,'(*(ES26.17E3,1X))')EXX,EYY,EXY,EYZ,EXZ,KXX,KYY,KXY,
     . VX1,VX2,VX3,VX4,VY1,VY2,VY3,VY4,VZ1,VZ2,VZ3,VZ4,
     . RX1,RX2,RX3,RX4,RY1,RY2,RY3,RY4
      CALL CSTRA3(1,1,GSTR,SHF,AREA,EXX,EYY,EXY,EXZ,EYZ,KXX,KYY,KXY,
     . DT1C,EPSDOT,FOR,MOM,11,19,4,0,1,UX1,UX2,UX3,UX4,
     . UY1,UY2,UY3,UY4,PX1,PX2,PY1,PY2,WXY,GSTRW,F_DEF,1)
      WRITE(*,'(*(ES26.17E3,1X))')EXX,EYY,EXY,EYZ,EXZ,KXX,KYY,KXY,GSTR
      CALL CFINT3(1,1,FOR,MOM,THK,THK02,PX1,PX2,PY1,PY2,AREA,ZL2,
     . F11,F12,F13,F14,F21,F22,F23,F24,F31,F32,F33,F34,
     . H11,H12,H13,H21,H22,H23,H31,H32,H33,
     . B11,B12,B13,B14,B21,B22,B23,B24,1,
     . M11,M12,M13,M14,M21,M22,M23,M24,M31,M32,M33,M34,
     . E1X,E1Y,E1Z,E2X,E2Y,E2Z,E3X,E3Y,E3Z,4,1,FZERO)
      WRITE(*,'(*(ES26.17E3,1X))')F11,F21,F31,M11,M21,M31,
     . F12,F22,F32,M12,M22,M32,F13,F23,F33,M13,M23,M33,
     . F14,F24,F34,M14,M24,M34
      ENDDO
      END
'''
    if strain_mode == 4:
        wrapper=wrapper.replace('1,11)', '1,4)').replace('WXY,11)', 'WXY,4)').replace('FOR,MOM,11,19,4', 'FOR,MOM,4,58,4')
    if strain_mode == 2:
        # Original IDEL remains OFF=1 in every observed force epoch. OFF=2
        # instead reads frozen SMSTR geometry and is a different source branch.
        wrapper=wrapper.replace('OFFG=2D0','OFFG=1D0')
        wrapper=wrapper.replace('1,11)', '1,2)').replace('WXY,11)', 'WXY,2)')
        wrapper=wrapper.replace('E2Y,E2Z,E3X,E3Y,E3Z,4)', 'E2Y,E2Z,E3X,E3Y,E3Z,3)')
        wrapper=wrapper.replace('FOR,MOM,11,19,4', 'FOR,MOM,2,2,3')
        wrapper=wrapper.replace('E1X,E1Y,E1Z,E2X,E2Y,E2Z,E3X,E3Y,E3Z,4,1,FZERO)',
                                'E1X,E1Y,E1Z,E2X,E2Y,E2Z,E3X,E3Y,E3Z,3,3,FZERO)')
    wrapper+=''.join(unit(s,n) for s,n in [(deri,'CDERI3'),(defo,'CDEFO3'),(curv,'CCURV3'),(stra,'CSTRA3'),(fint,'CFINT3')])
    source=scratch/'oracle.F';source.write_text(wrapper)
    flags=['-O0','-ffp-contract=off','-ffixed-line-length-none','-fcheck=all'];exe=scratch/'oracle'
    subprocess.run(['gfortran',*flags,str(source),'-o',str(exe)],check=True)
    shapes=[]
    if strain_mode == 11:
        dependency=Path('crates/sonium-fem/tests/fixtures/fabric_reference_source.json');base=json.loads(dependency.read_text())
        if base['commit']!=COMMIT or len(base['controls'])!=591:raise ValueError('Reference dependency changed')
        shapes=[]
        for c in base['controls']:
            for corners in [c['folded'],c['reference'],[[x+.007*y,y-.003*z,z+.004*x] for x,y,z in c['folded']]]:
                shapes.append(dict(element=c['element'],corners=corners,reference_local=sum(c['local'][1:],[])))
    if strain_mode == 4:
        dependency=Path('crates/sonium-fem/tests/fixtures/fabric58_reference_inputs.json')
        fabric=json.loads(dependency.read_text())
        if fabric['commit']!=COMMIT or len(fabric['quads'])!=588: raise ValueError('LAW58 physical mesh changed')
        shapes=[]
        for c in fabric['quads']:
            folded=[fabric['nodes'][str(n)] for n in c['nodes']]
            reference=[fabric['reference_nodes'][str(n)] for n in c['nodes']]
            for corners in [folded,reference,[[x+.007*y,y-.003*z,z+.004*x] for x,y,z in folded]]:
                shapes.append(dict(element=c['element'],corners=corners,reference_local=[0.]*6))
    if strain_mode == 2:
        dependency=Path('crates/sonium-qa/decks/idel_original/IDEL8_0000.rad')
        if hashlib.sha256(dependency.read_bytes()).hexdigest() != '09b44c301de00a7af48368e8331393a1e21cfebd3b5edec575d1082208784c48':
            raise ValueError('Original IDEL physical deck changed')
        nodes={};quads=[];active=None
        for line in dependency.read_text().splitlines():
            line=line.strip()
            if not line or line.startswith(('#','$')):continue
            if line.startswith('/'):
                active=line
            elif active=='/NODE':
                v=line.split();nodes[int(v[0])]=list(map(float,v[1:4]))
            elif active=='/SHELL/2':
                quads.append(list(map(int,line.split())))
        if len(quads)!=350:raise ValueError('Original IDEL quad count changed')
        shapes=[]
        for q in quads:
            original=[nodes[n] for n in q[1:5]]
            affine=[[x+.007*y,y-.003*z,z+.004*x] for x,y,z in original]
            warped=[p.copy() for p in original];warped[1][2]+=.31
            for corners in [original,affine,warped]:
                shapes.append(dict(element=q[0],corners=corners,reference_local=[0.]*6))
    controls=[];lines=[]
    for idx,s in enumerate(shapes):
        for dt in [0.,.0002,.005]:
            for mode in range(4):
                velocity=[];angular=[]
                for i,(x,y,z) in enumerate(s['corners']):
                    if mode==0:v=[.2,-.3,.4];r=[0.,0.,0.]
                    elif mode==1:v=[.001*x-.002*y,.002*x-.001*z,.002*y+.003*z];r=[.02,-.03,.01]
                    elif mode==2:v=[.03*(i+1),-.02*i,.04*(i*i+1)];r=[.005*i,-.004*(i+1),.003*i]
                    else:v=[-.02*y,.02*x,0.];r=[0.,0.,.02]
                    velocity.append(v);angular.append(r)
                old=[.002,-.001,.003,-.002,.001,.004,-.003,.002]
                stress=[.021,-.017,.009,.004,-.006];moment=[0.,0.,0.] if mode%2==0 else [.004,-.003,.002]
                h=[[.0001*(i+1)*(j+1) for j in range(3)] for i in range(3)] if mode==2 else [[0.]*3 for _ in range(3)]
                b=[[.0002*(i+1)*(j+1) for j in range(4)] for i in range(2)] if mode==2 else [[0.]*4 for _ in range(2)]
                c=dict(geometry=idx,dt=dt,velocity=velocity,angular=angular,initial_strain=old,stress=stress,moment=moment,thickness=.3,hourglass_force=h,hourglass_moment=b)
                controls.append(c)
                values=[dt,.3,*sum(s['corners'],[]),*s['reference_local'],*sum(velocity,[]),*sum(angular,[]),*old,*stress,*moment,*sum(h,[]),*sum(b,[])]
                lines.append(' '.join(format(v,'.17g') for v in values))
    inputs='\n'.join(lines)+'\n';(scratch/'inputs.txt').write_text(inputs)
    result=subprocess.check_output([str(exe)],input=inputs,text=True);(scratch/'output.txt').write_text(result);rows=result.splitlines()
    if len(rows)!=4*len(controls):raise ValueError('Incomplete ordinary-quad outputs')
    for i,c in enumerate(controls):
        values=[list(map(float,rows[4*i+j].split())) for j in range(4)]
        if [len(v) for v in values]!=[30,28,16,24]:raise ValueError('Ordinary-quad field layout changed')
        if not all(math.isfinite(v) for row in values for v in row): raise ValueError('Nonfinite ordinary-quad outputs')
        c.update(geometry_fields=values[0],raw=values[1],strain=values[2],force=values[3])
    doc=dict(commit=COMMIT,full_case_qualified=False,strain_mode=strain_mode,hourglass_mode=3 if strain_mode==2 else 4,scope=f'SelectedIHBE{3 if strain_mode==2 else 4}/ISMSTR{strain_mode}/ISHFRAM0 ordinaryquad frame,geometry,deformation,curvature,strain accumulation or reference refresh and force operators; supplied hourglass loads only,no MHVIS3 history/material/contact/full transient claim.',
             sources=[dict(path=p,sha256=hashlib.sha256(v).hexdigest()) for p,v in zip(paths,raw,strict=True)],dependency=dict(path=str(dependency),sha256=hashlib.sha256(dependency.read_bytes()).hexdigest()),wrapper_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),input_sha256=hashlib.sha256(inputs.encode()).hexdigest(),output_sha256=hashlib.sha256(result.encode()).hexdigest(),compiler_flags=flags,compiler_version=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],shapes=shapes,controls=controls)
    output.write_bytes(gzip.compress(json.dumps(doc,separators=(',',':'),allow_nan=False).encode(),mtime=0));print(f'{len(controls)} selected ordinaryquad controls retained')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','scratch','output']:p.add_argument(name,type=Path)
    p.add_argument('--strain-mode',type=int,choices=[2,4,11],default=11)
    a=p.parse_args();probe(a.vendor,a.scratch,a.output,a.strain_mode)
