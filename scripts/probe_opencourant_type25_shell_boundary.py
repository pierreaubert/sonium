"""Probe unchanged I25DST3_3 boundary shape branches for ISHARP 1/2/3."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__);p.add_argument('vendor',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
source=a.vendor/'engine/source/interfaces/int25/i25dst3_3.F';s=source.read_text();start=s.index('      IF(ISHARP==3)THEN');end=s.index('C      calculate pene and hi',start);block=s[start:end]
program='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER ISHARP,K,I,NBORD,KBORD(1)
      REAL*8 NNE(1),BB(1),GAPV(1),GAPS(1),GAPM,XC,YC,ZC,DC,NN,
     . XI(1),YI(1),ZI(1),XP(1),YP(1),ZP(1),XH(1),YH(1),ZH(1),
     . NX(1),NY(1),NZ(1),NN1(1),NN2(1),NN3(1),N1(1),N2(1),N3(1),PENE(1)
      REAL*8,PARAMETER::ZERO=0D0,ONE=1D0,EM04=1D-4
      NBORD=1;KBORD(1)=1
      READ(*,*)ISHARP,BB,NNE,GAPV,GAPS,PENE
      READ(*,*)XI,YI,ZI,XP,YP,ZP,XH,YH,ZH
      READ(*,*)NX,NY,NZ,NN1,NN2,NN3,N1,N2,N3
'''+block+'''      WRITE(*,'(4ES25.16)')N1,N2,N3,PENE
      END
'''
records=[]
for shape,depth,lateral,secondary_gap in itertools.product([1,2,3],[-1.,-.75,-.25,0.,.25],[-1.,-.5,0.,.2,.5,.8],[0.,.5]):
    gap=.75+secondary_gap
    records.append(dict(shape=shape,plane_depth=depth,boundary_distance=lateral,gap=gap,secondary_gap=secondary_gap,secondary=[lateral,0.,-depth],closest=[min(lateral,0.),0.,0.],plane_projection=[lateral,0.,0.],face_normal=[0.,0.,1.],boundary_normal=[1.,0.,0.],initial=dict(normal=[0.,0.,1.],penetration=max(0.,gap+depth))))
# Explicit near-threshold and nonunit/zero-corner-normal probes retain source behavior.
for shape,distance in itertools.product([1,2],[0.,.999999e-4,1e-4,1.000001e-4]):
    records.append(dict(shape=shape,plane_depth=-.75000001,boundary_distance=1e-8,gap=1.25,secondary_gap=.5,secondary=[distance,0.,.75],closest=[0.,0.,0.],plane_projection=[distance,0.,0.],face_normal=[0.,0.,1.],boundary_normal=[1.,0.,0.],initial=dict(normal=[.6,0.,.8],penetration=.123)))
for shape,normal in itertools.product([1,2,3],[[0.,0.,0.],[.6,.8,0.],[1.,1.,0.]]):
    records.append(dict(shape=shape,plane_depth=.2,boundary_distance=-.1,gap=1.25,secondary_gap=.5,secondary=[-.06,-.08,-.2],closest=[-.06,-.08,0.],plane_projection=[-.06,-.08,0.],face_normal=[0.,0.,1.],boundary_normal=normal,initial=dict(normal=[0.,0.,1.],penetration=1.45)))
with tempfile.TemporaryDirectory(prefix='type25-shell-boundary-') as tmp:
    root=Path(tmp);(root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    for row in records:
        lines=[[row[k] for k in ['shape','plane_depth','boundary_distance','gap','secondary_gap']]+[row['initial']['penetration']],row['secondary']+row['closest']+row['plane_projection'],row['face_normal']+row['boundary_normal']+row['initial']['normal']]
        values=list(map(float,subprocess.run([str(root/'probe')],input='\n'.join(' '.join(map(str,l)) for l in lines)+'\n',text=True,capture_output=True,check=True).stdout.split()))
        assert len(values)==4;row['expected']=dict(normal=values[:3],penetration=values[3])
a.output.write_text(json.dumps(dict(verified=False,description=__doc__,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),block_sha256=hashlib.sha256(block.encode()).hexdigest(),records=records),indent=2)+'\n')
print(f'Retained {len(records)} boundary correction cases')
