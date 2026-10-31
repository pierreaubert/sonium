"""Compile unchanged I25DST3_1 triangle projection blocks, including sharp-corner selection."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__);p.add_argument('vendor',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
source=a.vendor/'engine/source/interfaces/int25/i25dst3_1.F';s=source.read_text()
start=s.rfind('      DO I=1,JLT',0,s.index('        X0N(I,1) ='))
end=s.index('C     Check if penetra vs cylindrical gap')
block=s[start:end]
far=s[s.index('        IF(LB(I,IT) < -EM03'):];far=far[:far.index('\n',far.index('FAR(I,IT)=1'))]
header='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER, PARAMETER :: JLT=1
      INTEGER I,J,IT,I1,I2,IX3(1),IX4(1),SUBTRIA_N(1),
     . ITRIA(2,4),FAR(1,4)
      REAL*8, PARAMETER :: ZERO=0D0,ONE=1D0,FOURTH=.25D0,
     . EM30=1D-30,EM20=1D-20,EM03=1D-3
      REAL*8 X(3,3),XX(1,5),YY(1,5),ZZ(1,5),STIF(1),
     . XI(1),YI(1),ZI(1),XI0V(1),YI0V(1),ZI0V(1),
     . X0N(1,4),Y0N(1,4),Z0N(1,4),XIJ(1,4),YIJ(1,4),ZIJ(1,4),
     . XN(1,4),YN(1,4),ZN(1,4),LB(1,4),LC(1,4),
     . LBP(1,4),LCP(1,4),AL(1,4),HLC(1,4),HLB(1,4),DD(1,4),
     . X12(1),Y12(1),Z12(1),GAP_MM(1),GAP_NM(4,1),
     . SX1,SX2,SX3,SX4,SY1,SY2,SY3,SY4,SZ1,SZ2,SZ3,SZ4,
     . AAA,NN,LAP,HLA,XP,YP,ZP,DX,DY,DZ
      DATA ITRIA/1,2,2,3,3,4,4,1/
      READ(*,*)X
      READ(*,*)XI,YI,ZI
      XX(1,1:3)=X(1,:);YY(1,1:3)=X(2,:);ZZ(1,1:3)=X(3,:)
      XX(1,4:5)=X(1,3);YY(1,4:5)=X(2,3);ZZ(1,4:5)=X(3,3)
      IX3=3;IX4=3;STIF=1;GAP_NM=0;FAR=0
'''
program=header+block+'      I=1\n'+far+'''
      WRITE(*,'(5ES25.16,I3)')LB(1,1),LC(1,1),LBP(1,1),
     . LCP(1,1),DD(1,1),FAR(1,1)
      END
'''
triangles=[[[0.,0.,0.],[2.,0.,0.],[0.,2.,0.]],[[0.,0.,0.],[4.,0.,0.],[.01,.02,0.]],[[.13,.27,.39],[2.2,.41,.7],[.01,2.4,.8]]]
points=[[-1.,-1.,.1],[0.,0.,0.],[.1,.1,.2],[.5,.5,-.2],[2.,0.,0.],[3.,1.,.3],[1.,3.,-.4],[-.2,1.,.2],[1.,-.2,.5],[.01,.02,.1],[4.,-.1,0.],[2.,.01,0.]]
records=[]
with tempfile.TemporaryDirectory(prefix='type25-projection-') as tmp:
    root=Path(tmp);(root/'probe.F').write_text(program);(root/'vectorize.inc').write_text('')
    subprocess.run(['gfortran','-cpp','-fcheck=bounds','-ffixed-line-length-none',str(root/'probe.F'),'-o',str(root/'probe')],check=True)
    for vertices in triangles:
        for point in points:
            data=' '.join(str(v) for node in vertices for v in node)+'\n'+' '.join(map(str,point))+'\n'
            values=subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True).stdout.split()
            out=list(map(float,values[:5]));assert len(values)==6
            records.append(dict(vertices=vertices,point=point,expected_plane=out[:2],expected_closest=out[2:4],expected_squared_distance=out[4],expected_outside=int(values[5])==1))
a.output.write_text(json.dumps(dict(verified=False,description='Unchanged I25DST3_1 projection, sharp-corner clamping and preliminary FAR blocks. No gap admission or impact selection claim.',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),block_sha256=[hashlib.sha256(b.encode()).hexdigest() for b in [block,far]],records=records),indent=2)+'\n')
print(f'Retained {len(records)} triangle projection probes')
