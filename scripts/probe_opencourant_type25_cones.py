"""Compile the unchanged I25DST3_1 solid-triangle edge-cone branch."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__);p.add_argument('vendor',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
source=a.vendor/'engine/source/interfaces/int25/i25dst3_1.F';s=source.read_text();start=s.index('          IF(FAR(I,IT)==1 .OR. BB(I,IT) <= ZERO)THEN',s.index('          D1=(XH-XX(I,1))'))
end=s.index('        END IF',s.index('          IF(FAR(I,1)==2.OR.FAR(I,2)==2.OR.FAR(I,3)==2)',start))
block=s[start:end]
header='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER I,IT,FAR(1,4),MVOISN(1,4)
      REAL*8, PARAMETER :: ZERO=0D0,ONE=1D0,EM30=1D-30,ZEP01=.01D0
      REAL*8 XX(1,5),YY(1,5),ZZ(1,5),XI(1),YI(1),ZI(1),
     . BB(1,4),SIDE(1,4),PENT(1,4),NNX(1,5),NNY(1,5),NNZ(1,5),
     . X12(1),Y12(1),Z12(1),XI1(1),YI1(1),ZI1(1),PX,PY,PZ,PP,LL
      I=1;IT=1;FAR=0;SIDE=1D20;MVOISN=0;PENT=.5D0
      XX=0;YY=0;ZZ=0;XX(1,2)=2;YY(1,3:5)=2
      READ(*,*)XI,YI,ZI,BB(1,1),FAR(1,1)
      READ(*,*)NNX(1,1),NNY(1,1),NNZ(1,1),
     . NNX(1,2),NNY(1,2),NNZ(1,2),NNX(1,4),NNY(1,4),NNZ(1,4)
      READ(*,*)MVOISN(1,1),MVOISN(1,2),MVOISN(1,4)
'''
program=header+block+'''
      WRITE(*,'(3I3,4ES25.16)')FAR(1,1:3),SIDE(1,1),SIDE(1,2),SIDE(1,4),PENT(1,1)
      END
'''
records=[]
with tempfile.TemporaryDirectory(prefix='type25-cones-') as tmp:
    root=Path(tmp);(root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-fcheck=bounds','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    for point in [[.5,.5,-.1],[.5,.5,.1],[-.1,.5,-.1],[-.1,.5,.1],[.5,-.1,.1],[1.5,1.5,.1],[0.,0.,0.],[2.,0.,0.]]:
        for bisectors in [[[0.,0.,1.]]*3,[[0.,0.,0.]]*3,[[.6,0.,.8],[0.,.6,.8],[0.,0.,1.]]]:
            for neighbors in [[1,1,1],[0,1,0]]:
                x,y,z=point;b=1-x/2-y/2;c=x/2;outside=b<-.001 or c<-.001 or b+c>1.001
                data=' '.join(map(str,point+[-z,int(outside)]))+'\n'+' '.join(str(x) for v in bisectors for x in v)+'\n'+' '.join(map(str,neighbors))+'\n'
                out=subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True).stdout.split();assert len(out)==7
                records.append(dict(point=point,bisectors=bisectors,neighbors=[bool(n) for n in neighbors],
                    expected_far=list(map(int,out[:3])),expected_sides=[None if float(v)==1e20 else float(v) for v in out[3:6]],expected_allows=float(out[6])>0))
a.output.write_text(json.dumps(dict(verified=False,description='Unchanged I25DST3_1 triangle cone branch with source projection/depth inputs for a fixed triangle. No complete gap or impact-selection claim.',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),block_sha256=hashlib.sha256(block.encode()).hexdigest(),records=records),indent=2)+'\n')
print(f'Retained {len(records)} cone-admission probes')
