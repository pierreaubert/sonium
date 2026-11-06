"""Compile active legacy-frame TR3 runtime geometry, strain and force operators."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from probe_opencourant_fabric_reference import COMMIT, routine


def unit(text,name):
    result=routine(text,name)
    result='\n'.join(l for l in result.splitlines() if not l.lstrip().lower().startswith('use element_mod'))+'\n'
    result=result.replace('INTEGER,PARAMETER :: MVSIZ=1','''INTEGER,PARAMETER :: MVSIZ=1,NIXTG=6,NPROPM=200,
     . NPROPG=300,IEPSDOT=0,IMPL_S=0,IMP_LR=0,ISIGI=0,NCYCLE=0,IRUN=1
      DOUBLE PRECISION DT1
      COMMON /MINIQA_STEP/ DT1''')
    result=result.replace('EM20=1D-20','EM20=1D-20,THREE=3D0,THIRD=1D0/3D0,EM15=1D-15,TT=0D0')
    return result


def probe(vendor,scratch,output,material=19):
    if material not in (19,58):raise ValueError("Unsupported fabric material")
    scratch.mkdir(parents=True,exist_ok=False)
    names=['c3evec3','c3deri3','c3defo3','c3curv3','c3stra3','c3fint3','c3fcum3','c3mcum3']
    paths=[f'engine/source/elements/sh3n/coque3n/{n}.F' for n in names]
    raw=[subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{p}']) for p in paths]
    vec,deri,defo,curv,stra,fint,fcum,mcum=[s.decode() for s in raw]
    start=vec.index('      DO I=JFT,JLT',vec.index('      IGTYP  ='))
    end=vec.index('C---\n      DO I=JFT,JLT',start)
    frame=vec[start:end]
    # The copied coordinate/frame blocks are the IREP0,IFRAM_OLD1 path only.
    scalars='X1 X2 X3 Y1 Y2 Y3 Z1 Z2 Z3 X21 Y21 Z21 X31 Y31 Z31 X32 Y32 Z32 E1X E1Y E1Z E2X E2Y E2Z E3X E3Y E3Z E11 E12 E13 E21 E22 E23 SUM AREA PX1 PY1 PY2 OFFG ALPE ALDT UX1 UX2 UX3 UY1 UY2 UY3 XL2 YL2 XL3 YL3 EXX EYY EXY EYZ EZX KXX KYY KXY VX13 VX23 VY12 WXY SSP RHO NU SHF THK F11 F12 F13 F21 F22 F23 F31 F32 F33 M11 M12 M13 M21 M22 M23 M31 M32 M33 ECOS ESIN'.split()
    header='''      PROGRAM TR3_RUNTIME
      IMPLICIT NONE
      INTEGER JFT,JLT,I,J,K,STATUS,IREP
      PARAMETER(JFT=1,JLT=1,IREP=0)
      INTEGER IXTG(6,1),MAT(1),PID(1)
      DOUBLE PRECISION X(3,3),V(3,3),R(3,3),SMSTR(3),DT1
      COMMON /MINIQA_STEP/ DT1
      DOUBLE PRECISION VL1(1,3),VL2(1,3),VL3(1,3)
      DOUBLE PRECISION VRL1(1,3),VRL2(1,3),VRL3(1,3)
      DOUBLE PRECISION PM(200,1),GEO(300,1),GSTR(1,8),EPSDOT(6,1)
      DOUBLE PRECISION F_DEF(1,8),FOR(1,5),MOM(1,3),NFOR(1,5),NMOM(1,3)
      DOUBLE PRECISION F(3,3),M(3,3),FZERO(3,4,1)
      IXTG(:,1)=(/1,1,2,3,1,1/)
'''
    # All declarations must precede executable statements.
    header=header.replace('      IXTG(:,1)=(/1,1,2,3,1,1/)\n','')
    header+=''.join('      DOUBLE PRECISION '+','.join(n+'(1)' for n in scalars[i:i+6])+'\n' for i in range(0,len(scalars),6))
    header+='''      DOUBLE PRECISION,PARAMETER :: HALF=.5D0,ZERO=0D0
      IXTG(:,1)=(/1,1,2,3,1,1/)
      MAT=1
      PID=1
      DO
      READ(*,*,IOSTAT=STATUS)DT1,THK,((X(J,K),J=1,3),K=1,3),SMSTR,
     . ((V(J,K),J=1,3),K=1,3),((R(J,K),J=1,3),K=1,3),GSTR,FOR,MOM
      IF(STATUS<0)EXIT
      IF(STATUS/=0)STOP 1
      X1=X(1,1)
      X2=X(1,2)
      X3=X(1,3)
      Y1=X(2,1)
      Y2=X(2,2)
      Y3=X(2,3)
      Z1=X(3,1)
      Z2=X(3,2)
      Z3=X(3,3)
      VL1(1,:)=V(:,1)
      VL2(1,:)=V(:,2)
      VL3(1,:)=V(:,3)
      VRL1(1,:)=R(:,1)
      VRL2(1,:)=R(:,2)
      VRL3(1,:)=R(:,3)
      PM=0D0
      GEO=0D0
      EPSDOT=0D0
      F_DEF=0D0
      OFFG=2D0
      WXY=0D0
'''
    body='''      CALL C3DERI3(1,1,PX1,PY1,PY2,SMSTR,OFFG,11,ALPE,ALDT,
     . UX1,UX2,UX3,UY1,UY2,UY3,1,AREA,X21,Y21,Z21,X31,Y31,Z31,
     . XL2,YL2,XL3,YL3,E1X,E1Y,E1Z,E2X,E2Y,E2Z,E3X,E3Y,E3Z)
      WRITE(*,'(*(ES26.17E3,1X))')E1X,E1Y,E1Z,E2X,E2Y,E2Z,
     . E3X,E3Y,E3Z,XL2,XL3,YL3,PX1,PY1,PY2,AREA,ALDT,UX2,UX3,UY3
      CALL C3DEFO3(1,1,VL1,VL2,VL3,IXTG,2,PX1,PY1,PY2,
     . EXX,EYY,EXY,EYZ,EZX,VX13,VX23,VY12,
     . E1X,E1Y,E1Z,E2X,E2Y,E2Z,E3X,E3Y,E3Z)
      CALL C3CURV3(1,1,VRL1,VRL2,VRL3,IXTG,WXY,11,KXX,KYY,KXY,
     . PX1,PY1,PY2,EYZ,EZX,E1X,E1Y,E1Z,E2X,E2Y,E2Z,E3X,E3Y,E3Z)
      WRITE(*,'(*(ES26.17E3,1X))')EXX,EYY,EXY,EYZ,EZX,KXX,KYY,KXY,
     . VX13,VX23,VY12
      CALL C3STRA3(1,1,PM,MAT,AREA,EXX,EYY,EXY,EZX,EYZ,
     . KXX,KYY,KXY,GEO,PID,NU,SHF,GSTR,SSP,RHO,EPSDOT,0,1,11,
     . UX1,UX2,UX3,UY1,UY2,UY3,PX1,PY1,PY2,19,F_DEF,WXY,F_DEF,1)
      WRITE(*,'(*(ES26.17E3,1X))')EXX,EYY,EXY,EYZ,EZX,KXX,KYY,KXY,GSTR
      ECOS=1D0
      ESIN=0D0
      CALL C3SROTO3(1,1,ECOS,ESIN,FOR,MOM,NFOR,NMOM,1,1)
      CALL C3FINT3(1,1,NFOR,NMOM,THK,PX1,PY1,PY2,
     . F11,F12,F13,F21,F22,F23,F31,F32,F33,M11,M12,M13,M21,M22,M23,1)
      FZERO=0D0
      CALL C3FCUM3(1,1,F,F11,F12,F13,F21,F22,F23,F31,F32,F33,FZERO,
     . E1X,E1Y,E1Z,E2X,E2Y,E2Z,E3X,E3Y,E3Z)
      CALL C3MCUM3(1,1,M,M11,M12,M13,M21,M22,M23,M31,M32,M33,
     . E1X,E1Y,E1Z,E2X,E2Y,E2Z,E3X,E3Y,E3Z)
      WRITE(*,'(*(ES26.17E3,1X))')F11,F21,F31,M11,M21,M31,
     . F12,F22,F32,M12,M22,M32,F13,F23,F33,M13,M23,M33
      ENDDO
      END
'''
    units=''.join(unit(s,n) for s,n in [(deri,'C3DERI3'),(defo,'C3DEFO3'),(curv,'C3CURV3'),(stra,'C3STRA3'),(vec,'C3SROTO3'),(fint,'C3FINT3'),(fcum,'C3FCUM3'),(mcum,'C3MCUM3')])
    if material==58:
        body=body.replace('SMSTR,OFFG,11,ALPE','SMSTR,OFFG,4,ALPE').replace('WXY,11,KXX','WXY,4,KXX').replace('EPSDOT,0,1,11,','EPSDOT,0,1,4,').replace('PY1,PY2,19,F_DEF','PY1,PY2,58,F_DEF')
        header=header.replace('      WXY=0D0','      WXY=0D0\n      UX1=0D0\n      UX2=0D0\n      UX3=0D0\n      UY1=0D0\n      UY2=0D0\n      UY3=0D0')
    source=scratch/'oracle.F';source.write_text(header+frame+body+units)
    flags=['-O0','-ffp-contract=off','-ffixed-line-length-none','-fcheck=all'];exe=scratch/'oracle'
    subprocess.run(['gfortran',*flags,str(source),'-o',str(exe)],check=True)
    dependency=Path('crates/sonium-fem/tests/fixtures/tr3_reference_source.json');base=json.loads(dependency.read_text())
    if base['commit']!=COMMIT:raise ValueError('Reference commit changed')
    shapes=[]
    for c in base['controls']:
        if c['legacy_frame']!=1:continue
        for corners in [c['folded'],c['reference'],[[x+.007*y,y-.003*z,z+.004*x] for x,y,z in c['folded']]]:
            shapes.append(dict(element=c['element'],corners=corners,reference_local=c['local']))
    if material==58:
        dependency=Path('crates/sonium-fem/tests/fixtures/fabric58_reference_inputs.json')
        physical=json.loads(dependency.read_text())
        if physical['commit']!=COMMIT or len(physical['triangles'])!=24:raise ValueError('Changed LAW58 triangle mesh')
        shapes=[]
        for c in physical['triangles']:
            folded=[physical['nodes'][str(n)] for n in c['nodes']]
            reference=[physical['reference_nodes'][str(n)] for n in c['nodes']]
            for corners in [folded,reference,[[x+.007*y,y-.003*z,z+.004*x] for x,y,z in folded]]:
                shapes.append(dict(element=c['element'],corners=corners,reference_local=[0.]*3))
    controls=[];inputs=[]
    for idx,s in enumerate(shapes):
        for dt in [0.,1e-4,.03]:
            for mode in range(4):
                v=[];r=[]
                for i,(x,y,z) in enumerate(s['corners']):
                    if mode==0:vv=[.2,-.3,.4];rr=[0.,0.,0.]
                    elif mode==1:vv=[.001*x-.002*y,.002*x-.001*z,.002*y+.003*z];rr=[.02,-.03,.01]
                    elif mode==2:vv=[.03*(i+1),-.02*i,.04*(i*i+1)];rr=[.005*i,-.004*(i+1),.003*i]
                    else:vv=[-.02*y,.02*x,0.];rr=[0.,0.,.02]
                    v.append(vv);r.append(rr)
                old=[.002,-.001,.003,-.002,.001,.004,-.003,.002]
                stress=[.021,-.017,.009,.004,-.006];moment=[0.,0.,0.] if mode%2==0 else [.004,-.003,.002]
                controls.append(dict(geometry=idx,dt=dt,velocity=v,angular=r,initial_strain=old,stress=stress,moment=moment,thickness=.3))
                values=[dt,.3,*sum(s['corners'],[]),*s['reference_local'],*sum(v,[]),*sum(r,[]),*old,*stress,*moment]
                inputs.append(' '.join(format(x,'.17g') for x in values))
    text='\n'.join(inputs)+'\n';(scratch/'inputs.txt').write_text(text)
    result=subprocess.check_output([str(exe)],input=text,text=True);(scratch/'output.txt').write_text(result);rows=result.splitlines()
    if len(rows)!=4*len(controls):raise ValueError('Incomplete runtime controls')
    for i,c in enumerate(controls):
        values=[list(map(float,rows[4*i+j].split())) for j in range(4)]
        if [len(v) for v in values]!=[20,11,16,18]:raise ValueError('Runtime field layout changed')
        c.update(geometry_fields=values[0],raw=values[1],strain=values[2],force=values[3])
    doc=dict(commit=COMMIT,material=material,full_case_qualified=False,scope='Active legacy-frame TR3 runtime geometry/strain/internal-force operators on81 original/distorted shapes;no material history,stabilization,contact or independent trajectory admission.',
             sources=[dict(path=p,sha256=hashlib.sha256(v).hexdigest()) for p,v in zip(paths,raw,strict=True)],
             dependency=dict(path=str(dependency),sha256=hashlib.sha256(dependency.read_bytes()).hexdigest()),
             wrapper_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),input_sha256=hashlib.sha256(text.encode()).hexdigest(),output_sha256=hashlib.sha256(result.encode()).hexdigest(),
             compiler_flags=flags,compiler_version=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],shapes=shapes,controls=controls)
    if material==58:doc['scope']='Selected ISH3N2/IFRAM_OLD1/ISMSTR4 triangle current geometry, finite-step deformation, accumulated strain and internal forces. All24 original triangles in folded/reference/distorted geometry, prescribed stress/moment and velocity controls. No material/gas/contact or full transient qualification.'
    output.write_bytes(gzip.compress(json.dumps(doc,separators=(',',':'),allow_nan=False).encode(),mtime=0));print(f'{len(controls)} activeTR3 runtime controls retained')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['vendor','scratch','output']:p.add_argument(n,type=Path)
    p.add_argument('--material',type=int,choices=[19,58],default=19)
    a=p.parse_args();probe(a.vendor,a.scratch,a.output,a.material)
