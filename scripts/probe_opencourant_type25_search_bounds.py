"""Replay original I25OPTCD local candidate bounds for original HA8 search controls."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import tempfile

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path);p.add_argument('output',type=Path)
a=p.parse_args()
source=a.vendor/'engine/source/interfaces/intsort/i25optcd.F'
s=source.read_text();blocks=[]
for axis in ['Z','Y','X']:
    start=s.index(('            ZI = X(' if axis=='Z' else f'          {axis}I=X('))
    end=s.index(f'IF ({axis}MIN<={axis}I.AND.{axis}MAX>={axis}I)',start)
    blocks.append(s[start:s.rfind('\n',start,end)+1])
program='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER I,IS,L,K,NCASE,IG(1),IX1(1),IX2(1),IX3(1),IX4(1),
     . CAND_N(1),CAND_E(1),IRECT(4,1),PASS
      REAL*8 X(3,5),V(3,5),GAPV(1),GAP_S(1),GAP_M(1),DT1,
     . DRAD,DGAPLOAD,PREC,ONEP01,TZINF,
     . XI,X1,X2,X3,X4,XMIN,XMAX,VXI,VX1,VX2,VX3,VX4,VX,
     . YI,Y1,Y2,Y3,Y4,YMIN,YMAX,VYI,VY1,VY2,VY3,VY4,VY,
     . ZI,Z1,Z2,Z3,Z4,ZMIN,ZMAX,VZI,VZ1,VZ2,VZ3,VZ4,VZ
      DATA IRECT/1,2,3,4/
      READ(*,*)NCASE
      I=1;IS=1;L=1;IG=5;CAND_N=1;CAND_E=1
      DRAD=0D0;DGAPLOAD=0D0;PREC=1D-8;ONEP01=1.01D0
      DO K=1,NCASE
        READ(*,*)X
        READ(*,*)V
        READ(*,*)GAP_S,GAP_M,DT1
'''
# Preserve the source GAPV sum as well as each axis arithmetic block.
line=next(x for x in s.splitlines() if 'GAPV(IS)=GAP_S(CAND_N(I)) + GAP_M(CAND_E(I))' in x)
program+=line+'\n'+''.join(blocks)+'''        PASS=1
        IF(.NOT.(XMIN<=XI.AND.XMAX>=XI))PASS=0
        IF(.NOT.(YMIN<=YI.AND.YMAX>=YI))PASS=0
        IF(.NOT.(ZMIN<=ZI.AND.ZMAX>=ZI))PASS=0
        WRITE(*,*)PASS
      ENDDO
      END
'''
records=[]
vertices=[[-2.,-1.,0.],[2.,-1.,0.],[2.,1.,0.],[-2.,1.,0.]]
for axis in range(3):
    for main_gap in [0.,.75]:
        for dt in [0.,.1]:
            for delta in [-1e-10,0.,1e-10]:
                point=[0.,0.,0.];upper=max(v[axis] for v in vertices)
                point[axis]=upper+max(main_gap,1.01*dt,1e-8)+delta
                velocity=[0.,0.,0.];velocity[axis]=1.
                records.append(dict(vertices=vertices,main_velocity=[[0.,0.,0.]]*4,point=point,secondary_velocity=velocity,main_gap=main_gap,secondary_gap=0.,dt=dt))
rng=random.Random(25)
for i in range(512):
    offset=[rng.uniform(-1e5,1e5) for _ in range(3)]
    nodes=[[v[k]+offset[k]+rng.uniform(-.05,.05) for k in range(3)] for v in vertices]
    boost=[rng.uniform(-1e3,1e3) for _ in range(3)]
    records.append(dict(vertices=nodes,main_velocity=[[boost[k]+rng.uniform(-5.,5.) for k in range(3)] for _ in range(4)],point=[offset[k]+rng.uniform(-3.,3.) for k in range(3)],secondary_velocity=[boost[k]+rng.uniform(-5.,5.) for k in range(3)],main_gap=rng.choice([0.,.75]),secondary_gap=rng.choice([0.,.75]),dt=rng.choice([0.,1e-4,.1,1.])))
lines=[str(len(records))]
for r in records:
    lines.append(' '.join(map(str,[v for node in r['vertices']+[r['point']] for v in node])))
    lines.append(' '.join(map(str,[v for node in r['main_velocity']+[r['secondary_velocity']] for v in node])))
    lines.append(f"{r['secondary_gap']} {r['main_gap']} {r['dt']}")
with tempfile.TemporaryDirectory(prefix='ha8-bounds-') as tmp:
    root=Path(tmp);f=root/'probe.f';exe=root/'probe';f.write_text(program)
    subprocess.run(['gfortran','-ffixed-line-length-none',str(f),'-o',str(exe)],check=True)
    values=list(map(int,subprocess.run([str(exe)],input='\n'.join(lines)+'\n',text=True,capture_output=True,check=True).stdout.split()))
assert len(values)==len(records) and set(values)=={0,1}
for r,v in zip(records,values):r['accepted']=bool(v)
a.output.write_text(json.dumps(dict(verified=False,full_case_qualified=False,description=__doc__,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),block_sha256=hashlib.sha256((line+'\n'+''.join(blocks)).encode()).hexdigest(),wrapper_sha256=hashlib.sha256(program.encode()).hexdigest(),records=records),indent=2)+'\n')
print(len(records),'original bound controls;',sum(values),'accepted')
