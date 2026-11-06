"""Compile pinned explicit DKT geometry, velocity, bending and force operators."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from probe_opencourant_fabric_reference import COMMIT, routine


def probe(vendor, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    names=['cdkcoor3','cdkderi3','cdkdefo3','cdkfint3','cdkfcum3','cdkforc3']
    paths=[f'engine/source/elements/sh3n/coquedk/{n}.F' for n in names]
    raw=[subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{p}']) for p in paths]
    coor,deri,defo,fint,fcum,caller=[v.decode() for v in raw]
    start=coor.index('      MAT_1 = IXTG(1,JFT)')
    end=coor.index('      CALL CORTDIR3',start)
    coordinates=coor[start:end]
    start=coor.index('      DT05 = HALF*DT1')
    end=coor.index('C     OFF',start)
    correction=coor[start:end]
    start=caller.index('      DATA A_HAMMER /')
    end=caller.index('C====',start)
    quadrature=caller[start:end]
    scalars='R11 R12 R13 R21 R22 R23 R31 R32 R33 XL2 YL2 XL3 YL3 AREA AREA2 CDET OFFG OFF PX2 PY2 PX3 PY3 ALPE ALDT VOL VOLG NU THK2 THK EXX EYY EXY EXZ EYZ KXX KYY KXY F11 F12 F13 F21 F22 F23 F31 F32 F33 M11 M12 M13 M21 M22 M23 M31 M32 M33 VX2 VX3 VY2 VY3 VZ2 VZ3 RX1 RX2 RX3 RY1 RY2 RY3 RZ1 RZ2 RZ3 X1 X2 X3 Y1 Y2 Y3 Z1 Z2 Z3 RX RY RZ SX SY SZ'.split()
    header='''      PROGRAM DKT_CONTROL
      IMPLICIT NONE
      INTEGER JFT,JLT,NEL,I,J,K,STATUS,ISMSTR,NC1,NC2,NC3,I1,MAT_1,NG
      PARAMETER(JFT=1,JLT=1,NEL=1)
      INTEGER IXTG(6,1),MAT(1),PID(1),NGL(1),II(4)
      DOUBLE PRECISION X(3,3),V(3,3),R(3,3),SMSTR(4),DT1
      DOUBLE PRECISION VX1,VY1,VZ1,DT05,DDRX,DDRY,DDRZ1,DDRZ2,V21X,V31X
      DOUBLE PRECISION EXZ0,EYZ0
      DOUBLE PRECISION VLX(1,2),VLY(1,2),VLZ(1,2),RLX(1,3),RLY(1,3)
      DOUBLE PRECISION PX(1,3),PY(1,3),PXY(1,3),PYY(1,3)
      DOUBLE PRECISION BZ1(1,2),BZ2(1,2),BZ3(1,2)
      DOUBLE PRECISION BRX1(1,3),BRX2(1,3),BRX3(1,3)
      DOUBLE PRECISION BRY1(1,3),BRY2(1,3),BRY3(1,3)
      DOUBLE PRECISION VDEF(1,8),EPSDOT(6,1),GSTR(1,8),FOR(1,5),MOM(1,3)
      DOUBLE PRECISION A_HAMMER(3,2)
      DOUBLE PRECISION,PARAMETER :: ZERO=0D0,ONE=1D0,HALF=.5D0,
     . TWO=2D0,THIRD=1D0/3D0
'''
    header+=''.join('      DOUBLE PRECISION '+','.join(n+'(1)' for n in scalars[i:i+6])+'\n' for i in range(0,len(scalars),6))
    header+=quadrature+'''      IXTG(:,1)=(/1,1,2,3,1,1/)
      II=(/0,1,2,3/)
      DO
      READ(*,*,IOSTAT=STATUS)ISMSTR,DT1,THK,
     . ((X(J,K),J=1,3),K=1,3),SMSTR,
     . ((V(J,K),J=1,3),K=1,3),((R(J,K),J=1,3),K=1,3),
     . FOR(1,1:3),MOM
      IF(STATUS<0)EXIT
      IF(STATUS/=0)STOP 1
      OFFG=2D0
      NU=.35D0
      THK2=THK*THK
      GSTR=0D0
      VDEF=0D0
      EPSDOT=0D0
'''
    # EXZ/EYZ are local scalars in CDKCOOR3, arrays in CDKDEFO3.
    correction=correction.replace('EXZ','EXZ0').replace('EYZ','EYZ0')
    body='''      VOLG=AREA*THK
      CALL CDKDERIC3(1,1,XL2,YL2,XL3,YL3,AREA2,ALPE,ALDT,
     . PX2,PY2,PX3,PY3,PX,PY,PXY,PYY,VOL,VOLG,NU,THK2)
      CALL CDKDEFO3(1,1,VLX,VLY,PX2,PY2,PX3,PY3,EXX,EYY,EXY,
     . EXZ,EYZ,DT1,EPSDOT,0,1,GSTR,VDEF,1)
      WRITE(*,'(*(ES26.17E3,1X))')R11,R21,R31,R12,R22,R32,
     . R13,R23,R33,XL2,YL2,XL3,YL3,AREA,AREA2,CDET,
     . PX2,PY2,PX3,PY3,VLX,VLY,VLZ,RLX,RLY,EXX,EYY,EXY,ALDT
      DO NG=1,3
      CALL CDKDERI3(1,1,PX2,PY2,PX3,PY3,PX,PY,PXY,PYY,
     . BZ1,BZ2,BZ3,BRX1,BRX2,BRX3,BRY1,BRY2,BRY3,
     . A_HAMMER(NG,1),A_HAMMER(NG,2))
      CALL CDKCURV3(1,1,BZ1,BZ2,BZ3,BRX1,BRX2,BRX3,
     . BRY1,BRY2,BRY3,VLZ,RLX,RLY,KXX,KYY,KXY)
      WRITE(*,'(*(ES26.17E3,1X))')BZ1,BZ2,BZ3,
     . BRX1,BRX2,BRX3,BRY1,BRY2,BRY3,KXX,KYY,KXY
      CALL CDKFINT3(1,1,VOL,THK,FOR,MOM,PX2,PY2,PX3,PY3,
     . BZ1,BZ2,BZ3,BRX1,BRX2,BRX3,BRY1,BRY2,BRY3,
     . F11,F12,F13,F21,F22,F23,F32,F33,M11,M12,M13,M21,M22,M23,1)
      ENDDO
      CALL CDKFCUM3(1,1,PX2,PY2,PX3,PY3,
     . R11,R12,R13,R21,R22,R23,R31,R32,R33,
     . F11,F12,F13,F21,F22,F23,F31,F32,F33,
     . M11,M12,M13,M21,M22,M23,M31,M32,M33)
      WRITE(*,'(*(ES26.17E3,1X))')F11,F21,F31,M11,M21,M31,
     . F12,F22,F32,M12,M22,M32,F13,F23,F33,M13,M23,M33
      ENDDO
      END
'''
    units=''
    for src,sub in [(coor,'CLSKEW3'),(deri,'CDKDERIC3'),(deri,'CDKDERI3'),(defo,'CDKDEFO3'),(defo,'CDKCURV3'),(fint,'CDKFINT3'),(fcum,'CDKFCUM3')]:
        unit=routine(src,sub).replace('INTEGER,PARAMETER :: MVSIZ=1','INTEGER,PARAMETER :: MVSIZ=1,IEPSDOT=0\n      INTEGER IDEL7NOK')
        unit=unit.replace('EM20=1D-20','EM20=1D-20,\n     . THREE=3D0,SIX=6D0,THIRD=1D0/3D0')
        units+=unit
    source=scratch/'oracle.F';source.write_text(header+coordinates+correction+body+units)
    flags=['-O0','-ffp-contract=off','-ffixed-line-length-none','-fcheck=all']
    exe=scratch/'oracle'
    subprocess.run(['gfortran',*flags,str(source),'-o',str(exe)],check=True)
    geometry_path=Path('crates/sonium-fem/tests/fixtures/fabric_triangle_reference_source.json')
    base=json.loads(geometry_path.read_text())
    if base['commit']!=COMMIT or base['deck_sha256']!='902f140a04273969dc9bcbcc3a072bb5939e61527ebe14c0d5cd0698135858ab':raise ValueError('triangle provenance')
    shapes=[]
    for c in base['controls']:
        for corners in [c['folded'],c['reference'],[[x+.007*y,y-.003*z,z+.004*x] for x,y,z in c['folded']]]:
            shapes.append(dict(element=c['element'],corners=corners,reference_local=sum(c['local'][1:],[])))
    controls=[];inputs=[]
    for idx,s in enumerate(shapes):
        for mode in [1,11]:
            for dt in [0.,1e-4,.03]:
                for velocity_mode in range(4):
                    v=[[0.,0.,0.] for _ in range(3)];r=[[0.,0.,0.] for _ in range(3)]
                    for i,(x,y,z) in enumerate(s['corners']):
                        if velocity_mode==0:v[i]=[.2,-.3,.4]
                        elif velocity_mode==1:v[i]=[.001*x-.002*y,.002*x-.001*z,.002*y+.003*z];r[i]=[.02,-.03,.01]
                        elif velocity_mode==2:v[i]=[.03*(i+1),-.02*i,.04*(i*i+1)];r[i]=[.005*i,-.004*(i+1),.003*i]
                        else:v[i]=[-.02*y,.02*x,0.];r[i]=[0.,0.,.02]
                    stress=[.021,-.017,.009];moment=[0.,0.,0.] if velocity_mode%2==0 else [.004,-.003,.002]
                    controls.append(dict(geometry=idx,mode=mode,dt=dt,velocity=v,angular=r,stress=stress,moment=moment,thickness=.3))
                    values=[mode,dt,.3,*sum(s['corners'],[]),*s['reference_local'],*sum(v,[]),*sum(r,[]),*stress,*moment]
                    inputs.append(' '.join(format(a,'.17g') for a in values))
    data='\n'.join(inputs)+'\n';(scratch/'inputs.txt').write_text(data)
    rows=subprocess.check_output([str(exe)],input=data,text=True);(scratch/'output.txt').write_text(rows)
    rows=rows.splitlines()
    if len(rows)!=5*len(controls):raise ValueError('incomplete DKT outputs')
    for idx,c in enumerate(controls):
        geometry=list(map(float,rows[5*idx].split()));gauss=[list(map(float,rows[5*idx+j].split())) for j in [1,2,3]];force=list(map(float,rows[5*idx+4].split()))
        if len(geometry)!=36 or any(len(g)!=27 for g in gauss) or len(force)!=18:raise ValueError(f'incomplete DKT fields {len(geometry)}')
        c.update(packed=geometry,gauss=gauss,force=force)
    result=dict(commit=COMMIT,full_case_qualified=False,scope='Compiled DKT kinematic/bending/internal-force operators only; modes1/11, original and distorted shapes. No material, stabilization, contact or independent trajectories.',
                sources=[dict(path=p,sha256=hashlib.sha256(b).hexdigest()) for p,b in zip(paths,raw,strict=True)],
                geometry_dependency=dict(path=str(geometry_path),sha256=hashlib.sha256(geometry_path.read_bytes()).hexdigest()),
                wrapper_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                input_sha256=hashlib.sha256(data.encode()).hexdigest(),output_sha256=hashlib.sha256((scratch/'output.txt').read_bytes()).hexdigest(),compiler_flags=flags,
                compiler_version=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],shapes=shapes,controls=controls)
    output.write_bytes(gzip.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    print(f'{len(controls)} compiled DKT controls on {len(shapes)} shapes')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['vendor','scratch','output']:p.add_argument(n,type=Path)
    a=p.parse_args();probe(a.vendor,a.scratch,a.output)
