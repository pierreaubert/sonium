"""Compile the selected TR3 C3EPSINI small-strain reference initialization."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from probe_opencourant_fabric_reference import COMMIT, routine


def probe(vendor,scratch,output):
    scratch.mkdir(parents=True,exist_ok=False)
    paths=['starter/source/elements/sh3n/coque3n/c3epsini.F',
           'starter/source/elements/sh3n/coque3n/c3evec3.F',
           'starter/source/elements/sh3n/coquedk/cdkevec3.F',
           'starter/source/elements/shell/coque/clskew.F']
    raw=[subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{p}']) for p in paths]
    init,first,symmetric,skew=[v.decode() for v in raw]
    start=init.index('      DO I=JFT,JLT',init.index('      IGTYP  ='))
    end=init.index('      IF (ISMSTR/=1 .AND. ISMSTR/=11) THEN',start)
    body=init[start:end]
    header='''      PROGRAM TR3_REFERENCE
      IMPLICIT NONE
      INTEGER JFT,JLT,NEL,I,J,K,I1,I2,I3,NITRS,STATUS,ISH3NFR
      PARAMETER(JFT=1,JLT=1,NEL=1)
      INTEGER IXTG(4,1)
      DOUBLE PRECISION X(3,3),XREFTG(3,3,1),XL(3,3,1),VL(3,3,1)
      DOUBLE PRECISION X1(1),X2(1),X3(1),Y1(1),Y2(1),Y3(1)
      DOUBLE PRECISION Z1(1),Z2(1),Z3(1),AREA(1),X31(1),Y31(1),Z31(1)
      DOUBLE PRECISION X2L(1),X3L(1),Y3L(1),X2S(1),X3S(1),Y3S(1)
      DOUBLE PRECISION E1X(1),E1Y(1),E1Z(1),E2X(1),E2Y(1),E2Z(1)
      DOUBLE PRECISION E3X(1),E3Y(1),E3Z(1),ECOS(1),ESIN(1),FAC
      DOUBLE PRECISION PX1G(1),PY1G(1),PY2G(1),PX1(1),PY1(1),PY2(1)
      DOUBLE PRECISION EXX(1),EYY(1),EXY(1),EYZ(1),EZX(1),GSTR(1,8)
      DOUBLE PRECISION,PARAMETER :: ZERO=0D0,ONE=1D0
      IXTG(:,1)=(/0,1,2,3/)
      ECOS=1D0
      ESIN=0D0
      PX1G=0D0
      PY1G=0D0
      PY2G=0D0
      DO
      READ(*,*,IOSTAT=STATUS)ISH3NFR,NITRS,((X(J,K),J=1,3),K=1,3),
     . ((XREFTG(K,J,1),J=1,3),K=1,3)
      IF(STATUS<0)EXIT
      IF(STATUS/=0)STOP 1
      IF(NITRS==0)NITRS=100
      GSTR=0D0
      ECOS=1D0
      ESIN=0D0
'''
    tail='''      CALL C3PXPYI(1,1,1,PX1G,PY1G,PY2G,PX1,PY1,PY2,
     . X2S,X3S,Y3S,X1,X2,X3,Y1,Y2,Y3,Z1,Z2,Z3,
     . E1X,E2X,E3X,E1Y,E2Y,E3Y,E1Z,E2Z,E3Z)
      DO K=1,NITRS
      CALL C3DEFOI(1,1,1,VL,GSTR,PX1,PY1,PY2,AREA,
     . EXX,EYY,EXY,EYZ,EZX,E1X,E2X,E3X,E1Y,E2Y,E3Y,E1Z,E2Z,E3Z)
      IF(ISH3NFR==0)CALL SHTROTO3(1,1,ECOS,ESIN,GSTR,1)
      ENDDO
      WRITE(*,'(*(ES26.17E3,1X))')X2S,X3S,Y3S,GSTR(1,1:3),
     . E1X,E1Y,E1Z,E2X,E2Y,E2Z,E3X,E3Y,E3Z,AREA,ECOS,ESIN,EXX,EYY,EXY
      IF(ISH3NFR==0)CALL CDKEVEC3(1,1,AREA,X1,X2,X3,Y1,Y2,Y3,Z1,Z2,Z3,
     . E1X,E2X,E3X,E1Y,E2Y,E3Y,E1Z,E2Z,E3Z)
      WRITE(*,'(*(ES26.17E3,1X))')E1X,E1Y,E1Z,E2X,E2Y,E2Z,E3X,E3Y,E3Z
      ENDDO
      END
'''
    units=''.join(routine(src,name) for src,name in [(first,'C3EVEC3'),(symmetric,'CDKEVEC3'),(skew,'CLSKEW3'),(init,'C3NEWVE3'),(init,'C3PXPYI'),(init,'C3DEFOI'),(init,'SHTROTO3')])
    source=scratch/'oracle.F';source.write_text(header+body+tail+units)
    flags=['-O0','-ffp-contract=off','-ffixed-line-length-none','-fcheck=all'];exe=scratch/'oracle'
    subprocess.run(['gfortran',*flags,str(source),'-o',str(exe)],check=True)
    geometry=Path('crates/sonium-fem/tests/fixtures/fabric_triangle_reference_source.json');base=json.loads(geometry.read_text())
    if base['commit']!=COMMIT or base['deck_sha256']!='902f140a04273969dc9bcbcc3a072bb5939e61527ebe14c0d5cd0698135858ab':raise ValueError('Original triangle input identity')
    controls=[dict(element=c['element'],folded=c['folded'],reference=c['reference'],iterations=c['iterations'],legacy_frame=legacy) for c in base['controls'] for legacy in [0,1]]
    data='\n'.join(' '.join(format(v,'.17g') for v in [c['legacy_frame'],c['iterations'],*sum(c['folded'],[]),*sum(c['reference'],[])]) for c in controls)+'\n'
    (scratch/'inputs.txt').write_text(data)
    rows=subprocess.check_output([str(exe)],input=data,text=True);(scratch/'output.txt').write_text(rows)
    rows=rows.splitlines()
    if len(rows)!=2*len(controls):raise ValueError('Incomplete TR3 controls')
    for idx,c in enumerate(controls):
        g=list(map(float,rows[2*idx].split()));m=list(map(float,rows[2*idx+1].split()))
        if len(g)!=21 or len(m)!=9:raise ValueError('Incomplete TR3 fields')
        c.update(local=g[:3],strain=g[3:6],frame=[g[6:9],g[9:12],g[12:15]],area=g[15],rotation=g[16:18],increment=g[18:21],material_frame=[m[:3],m[3:6],m[6:9]])
    result=dict(commit=COMMIT,scope='TR3 C3EPSINI initialization in both legacy/modern frame modes:24 original triangles and3 distorted controls per mode. No material work or runtime qualification.',
                sources=[dict(path=p,sha256=hashlib.sha256(v).hexdigest()) for p,v in zip(paths,raw,strict=True)],
                geometry_dependency=dict(path=str(geometry),sha256=hashlib.sha256(geometry.read_bytes()).hexdigest()),
                wrapper_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                input_sha256=hashlib.sha256(data.encode()).hexdigest(),output_sha256=hashlib.sha256((scratch/'output.txt').read_bytes()).hexdigest(),
                compiler_flags=flags,compiler_version=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],controls=controls)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('54 compiled TR3 reference controls retained across both frame modes')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['vendor','scratch','output']:p.add_argument(n,type=Path)
    a=p.parse_args();probe(a.vendor,a.scratch,a.output)
