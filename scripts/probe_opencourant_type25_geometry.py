"""Probe unchanged I25DST3_3 solid-triangle branch after closest-point projection."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
source=a.vendor/'engine/source/interfaces/int25/i25dst3_3.F'
s=source.read_text()
branch=s.split('        ELSEIF(IX3(I)==IX4(I))THEN\n',1)[1].split('\nC\n        END IF\n',1)[0]
header='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER I,I1,I2,MVOISN(1,4)
      LOGICAL SHELL_CONTACT
      REAL*8, PARAMETER :: ZERO=0D0,ONE=1D0,TWO=2D0,
     . EM30=1D-30,EM03=1D-3,EPSEG=.025D0
      REAL*8 LA(1),LB(1),LC(1),XX(1,5),YY(1,5),ZZ(1,5),
     . XI(1),YI(1),ZI(1),NX(1),NY(1),NZ(1),
     . N1(1),N2(1),N3(1),NN1(1),NN2(1),NN3(1),
     . NNX(1,5),NNY(1,5),NNZ(1,5),XP(1),YP(1),ZP(1),
     . BB(1),GAPV(1),GAPS(1),PENE(1),DIST(1),
     . DD,NN,AAA,AX,BX,CX,S,NNI,NI2,GAP_NM(3)
      I=1;I1=1;I2=2;MVOISN=0;SHELL_CONTACT=.FALSE.
      XX=0;YY=0;ZZ=0;XX(1,2)=2;YY(1,3:5)=2
      NX=0;NY=0;NZ=1;GAPS=0;GAP_NM=(/.1D0,.2D0,.3D0/)
      READ(*,*)XI,YI,ZI,LB,LC
      READ(*,*)NNX(1,1),NNY(1,1),NNZ(1,1),
     . NNX(1,2),NNY(1,2),NNZ(1,2),NNX(1,5),NNY(1,5),NNZ(1,5)
      LA=1-LB-LC
      GAPV=MIN(LA*GAP_NM(3)+LB*GAP_NM(1)+LC*GAP_NM(2),.25D0)
      BB=-ZI
'''
program=header+branch+'''
      WRITE(*,'(6ES25.16)')N1,N2,N3,PENE,DIST,GAPV
      END
'''
records=[]
with tempfile.TemporaryDirectory(prefix='type25-geometry-') as tmp:
    root=Path(tmp);(root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    for b,c in [[.3,.3],[.49,.5],[.01,.4],[.4,.01],[0.,0.],[1.,0.],[.4,.575],[.5,.5],[0.,.4],[.4,0.]]:
        for z in [-.2,.0005,.1]:
            for bisectors in [[[0.,0.,1.]]*3,[[3.,1.,.1],[-2.,1.,.1],[.2,-2.,.1]],[[0.,0.,0.]]*3]:
                point=[2*c,2*(1-b-c),z]
                data=' '.join(map(str,point+[b,c]))+'\n'+' '.join(str(x) for v in bisectors for x in v)+'\n'
                out=list(map(float,subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True).stdout.split()))
                assert len(out)==6
                records.append(dict(secondary=point,coordinates=[b,c],bisectors=bisectors,
                    expected_normal=out[:3],expected_penetration=out[3],expected_distance=out[4],expected_gap=out[5]))
a.output.write_text(json.dumps(dict(verified=False,description='Unchanged I25DST3_3 solid triangle branch with supplied closest-point coordinates; no shell-boundary or search claim.',
    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),block_sha256=hashlib.sha256(branch.encode()).hexdigest(),records=records),indent=2)+'\n')
print(f'Retained {len(records)} solid-triangle geometry probes')
