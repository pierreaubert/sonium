"""Execute original I25DST3_21 projections and within-face retained selection."""
import argparse
from contextlib import nullcontext
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__);p.add_argument('vendor',type=Path);p.add_argument('output',type=Path)
p.add_argument('--cases',type=Path);p.add_argument('--scratch',type=Path);p.add_argument('--source-commit')
a=p.parse_args()
source_path='engine/source/interfaces/int25/i25dst3_21.F';source=a.vendor/source_path
raw=(subprocess.check_output(['git','-C',str(a.vendor),'show',f'{a.source_commit}:{source_path}'])
     if a.source_commit else source.read_bytes())
s=raw.decode();start=s.index('      FAR(1:JLT,1:4)');end=s.index('C     PREVENT IMPACT',start)
block='\n'.join(l for l in s[start:end].splitlines() if not l.startswith('#include'))+'\n'
header='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER JLT,I,J,K,JJ,IT,I1,I2,N4N,I4N(1),IX3(1),IX4(1),
     . ITRIA(2,4),FAR(1,4),INGAP(1,4),SUBTRIA(1)
      REAL*8,PARAMETER::ZERO=0D0,ONE=1D0,FOURTH=.25D0,
     . EM30=1D-30,EM20=1D-20,EP20=1D20,ONEP03=1.03D0
      REAL*8 STIF(1),XX(1,5),YY(1,5),ZZ(1,5),XI(1),YI(1),ZI(1),
     . X0N(1,4),Y0N(1,4),Z0N(1,4),GAP_MM(1),GAP_NM(4,1),
     . XI0V(1),YI0V(1),ZI0V(1),XIJ(1,4),YIJ(1,4),ZIJ(1,4),
     . XN(1,4),YN(1,4),ZN(1,4),LB(1,4),LC(1,4),HLB(1,4),HLC(1,4),AL(1,4),
     . X12(1),Y12(1),Z12(1),LBP(1,4),LCP(1,4),DD(1,4),BB(1,4),
     . GAPS(1),GAPMXL(1),PENT(1,4),DIST(1),LD(1),
     . SX1,SY1,SZ1,SX2,SY2,SZ2,SX3,SY3,SZ3,SX4,SY4,SZ4,NN,AAA,
     . LAP,HLA,XP,YP,ZP,DX,DY,DZ,GAP,GAP2,DRAD,DGAPLOAD,DMIN,LBX,LCX,LAX,LX
      DATA ITRIA/1,2,2,3,3,4,4,1/
      JLT=1;IX3=3;IX4=4;STIF=1;GAP_NM=.75D0;GAPS=0;GAPMXL=1D10
      DRAD=0;DGAPLOAD=0
      READ(*,*)XX(1,1:4),YY(1,1:4),ZZ(1,1:4)
      READ(*,*)XI,YI,ZI
      XX(1,5)=FOURTH*(XX(1,1)+XX(1,2)+XX(1,3)+XX(1,4))
      YY(1,5)=FOURTH*(YY(1,1)+YY(1,2)+YY(1,3)+YY(1,4))
      ZZ(1,5)=FOURTH*(ZZ(1,1)+ZZ(1,2)+ZZ(1,3)+ZZ(1,4))
'''
program=header+block+'''      WRITE(*,*)SUBTRIA
      DO IT=1,4
        WRITE(*,'(6ES25.16)')LB(1,IT),LC(1,IT),LBP(1,IT),LCP(1,IT),DD(1,IT),BB(1,IT)
      ENDDO
      END
'''
quads=[[[0.,0.,0.],[2.,0.,0.],[2.,2.,0.],[0.,2.,0.]],[[0.,0.,0.],[2.,0.,.2],[2.,2.,.6],[0.,2.,-.1]],[[0.,0.,0.],[3.,0.,0.],[2.,.3,.4],[.2,2.,-.1]]]
cases=[dict(vertices=q,point=[x,y,z]) for q,x,y,z in itertools.product(quads,[-.2,0.,.5,1.,2.,2.2],[-.2,.5,1.,2.2],[-.1,0.,.1])]
# Exact centroid and vertex ties in each geometry.
for q in quads:
    cases.append(dict(vertices=q,point=[.25*sum(p[k] for p in q) for k in range(3)]))
    cases.extend(dict(vertices=q,point=p) for p in q)
if a.cases:
    cases=json.loads(a.cases.read_text())['records']
if a.scratch:
    a.scratch=a.scratch.resolve();a.scratch.mkdir(parents=True,exist_ok=False)
context=nullcontext(str(a.scratch)) if a.scratch else tempfile.TemporaryDirectory(prefix='type25-quad-projection-')
with context as tmp:
    root=Path(tmp);(root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    for row in cases:
        data=' '.join(str(row['vertices'][j][k]) for k in range(3) for j in range(4))+'\n'+' '.join(map(str,row['point']))+'\n'
        out=list(map(float,subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True).stdout.split()))
        assert len(out)==25;row['selected']=int(out[0])-1 if out[0] else None;row['expected']=[out[1+6*i:1+6*i+6] for i in range(4)]
a.output.write_text(json.dumps(dict(verified=False,description=__doc__,source_sha256=hashlib.sha256(raw).hexdigest(),block_sha256=hashlib.sha256(block.encode()).hexdigest(),records=cases),indent=2)+'\n')
print(f'Retained {len(cases)} quadrilateral projection cases')
