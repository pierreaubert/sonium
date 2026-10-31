"""Probe original TYPE25 REAL*4 face/edge normals and double-precision column conversion."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__);p.add_argument('vendor',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
source=a.vendor/'engine/source/interfaces/int25/i25norm.F'
cor=a.vendor/'engine/source/interfaces/int25/i25cor3.F'
s=source.read_text();face=s[s.index('            X1=X(1,IX1)'):s.index('          ELSE ! IF(STIFM(IRM)/=ZERO)THEN')]
edge=s[s.index('              NX=NOD_NORMAL(1,J,IRM)+WNOD_NORMAL(1,J,IRM)'):]
edge=edge[:edge.index('            ENDIF')]
s=cor.read_text();convert=s[s.index('        XN=ONE/MAX(EM20,SQRT(NNX(I,5)'):];convert=convert[:convert.index('        NNZ(I,5)=XN*NNZ(I,5)')+len('        NNZ(I,5)=XN*NNZ(I,5)')]
header='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER IX1,IX2,IX3,IX4,I,J,IRM
      REAL*8 X(3,3),NNX(1,5),NNY(1,5),NNZ(1,5),XN
      REAL*8, PARAMETER :: ONE=1D0,EM20=1D-20
      REAL*4, PARAMETER :: RUN=1.,REM30=1E-30
      REAL*4 X0,Y0,Z0,X1,X2,X3,X4,Y1,Y2,Y3,Y4,Z1,Z2,Z3,Z4,
     . X01,X02,X03,X04,Y01,Y02,Y03,Y04,Z01,Z02,Z03,Z04,
     . XN1(1),XN2(1),XN3(1),XN4(1),YN1(1),YN2(1),YN3(1),YN4(1),
     . ZN1(1),ZN2(1),ZN3(1),ZN4(1),AAA,NX,NY,NZ,
     . NOD_NORMAL(3,4,1),WNOD_NORMAL(3,4,1),FN(3)
      IX1=1;IX2=2;IX3=3;IX4=3;I=1;J=1;IRM=1
      READ(*,*)X
      READ(*,*)WNOD_NORMAL(:,1,1)
'''
program=header+face+'''
      FN=(/XN1(1),YN1(1),ZN1(1)/)
      NOD_NORMAL(:,1,1)=FN
'''+edge+'''
      NNX(1,5)=NOD_NORMAL(1,1,1)
      NNY(1,5)=NOD_NORMAL(2,1,1)
      NNZ(1,5)=NOD_NORMAL(3,1,1)
'''+convert+'''
      WRITE(*,'(9ES25.16)')FN,NOD_NORMAL(:,1,1),
     . NNX(1,5),NNY(1,5),NNZ(1,5)
      END
'''
cases=[[[0.,0.,0.],[2.,0.,0.],[0.,2.,0.]],[[.13,.27,.39],[2.2,.41,.7],[.01,2.4,.8]],
       [[100000.13,-100000.27,.39],[100002.2,-100000.41,.7],[100000.01,-99997.6,.8]],
       [[.001,.002,.003],[.004,.006,.008],[.002,.005,.001]]]
records=[]
with tempfile.TemporaryDirectory(prefix='type25-normals-') as tmp:
    root=Path(tmp);(root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    for vertices in cases:
        for neighbor in [[.6,0.,.8],[0.,0.,-1.],[0.,0.,1.]]:
            data=' '.join(str(v) for node in vertices for v in node)+'\n'+' '.join(map(str,neighbor))+'\n'
            out=list(map(float,subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True).stdout.split()))
            assert len(out)==9
            records.append(dict(vertices=vertices,neighbor=neighbor,expected_face=out[:3],expected_edge=out[3:6],expected_geometry_column5=out[6:]))
a.output.write_text(json.dumps(dict(verified=False,description='Unchanged I25NORMP REAL*4 face and shared-edge normal blocks, then I25COR3 column-5 conversion; explicit neighbor supplied, no adjacency/search claim.',
    source_sha256={str(p.relative_to(a.vendor)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,cor]},block_sha256=[hashlib.sha256(b.encode()).hexdigest() for b in [face,edge,convert]],records=records),indent=2)+'\n')
print(f'Retained {len(records)} source-precision normal probes')
