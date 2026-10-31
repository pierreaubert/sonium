"""Compile source stiffness arithmetic for TYPE25 linear solid faces and IGSTI=5."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor', type=Path)
p.add_argument('output', type=Path)
a = p.parse_args()
source = a.vendor/'starter/source/interfaces/inter3d1/i25sti3.F'
force = a.vendor/'engine/source/interfaces/int25/i25cor3.F'
s = source.read_text()
lines = s.splitlines()
first = next(x for x in lines if 'STF(I)=SLSFAC*FILLSOL(NELS)*AREA*AREA*BULK/VOL' in x)
second = next(x for x in lines if 'STF2 = SLSFAC*FILLSOL(NELS2)*AREA*AREA*PM(32,MT2)/VOL2' in x)
mean = next(x for x in lines if 'STF(I) = HALF*(STF2+STF1)' in x)
marker = next(x for x in lines if 'IF(IELEM_M(2,I) > 0) STF(I) = - STF(I)' in x)
f = force.read_text().split('      ELSEIF(IGSTI==5)THEN',1)[1]
harmonic = f[f.index('          STIF(I)=STF(L)*STIF(I)/'):]
harmonic = '\n'.join(harmonic.splitlines()[:2])
blocks = [first,second,mean,marker,harmonic]
program = '''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER I,L,NELS,NELS2,MT2,IELEM_M(2,1),INTERNAL
      REAL*8 STF(1),STIF(1),SLSFAC,FILLSOL(2),AREA,BULK,VOL,
     . VOL2,PM(32,1),STF1,STF2,SECONDARY,FACE
      REAL*8,PARAMETER :: HALF=.5D0,EM30=1D-30
      I=1;L=1;NELS=1;NELS2=2;MT2=1
      READ(*,*)AREA,SLSFAC,VOL,BULK,FILLSOL(1),VOL2,
     . PM(32,1),FILLSOL(2),INTERNAL,SECONDARY
      IELEM_M=0
''' + first + '\n      IF(INTERNAL==1)THEN\n      IELEM_M(2,1)=2\n' + second + '\n      STF1=STF(I)\n' + mean + '\n      ENDIF\n' + marker + '''
      FACE=STF(I)
C The candidate test explicitly exposes the face before combining stiffness.
      STF(I)=ABS(STF(I))
      STIF(I)=ABS(SECONDARY)
''' + harmonic + "\n      WRITE(*,'(2ES25.16)')FACE,STIF(I)\n      END\n"
records = []
with tempfile.TemporaryDirectory(prefix='type25-stiffness-') as tmp:
    root=Path(tmp)
    (root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-fcheck=bounds','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    for area, scale, volume, bulk, fill in [(12.5,1.,125./6.,70./3.,1.),(25.,1.,125.,70./3.,1.),(1.,0.5,2.,10.,0.25),(1.,0.,2.,10.,1.),(1e-10,1.,1.,1.,1.)]:
        for internal in [0,1]:
            for secondary in [0.,1.,-200.]:
                values=[area,scale,volume,bulk,fill,2*volume,3*bulk,0.5,internal,secondary]
                out=subprocess.run([str(root/'probe')],input=' '.join(map(str,values))+'\n',text=True,capture_output=True,check=True)
                face,pair=map(float,out.stdout.split())
                records.append(dict(input=values,face=face,candidate=pair))
a.output.write_text(json.dumps(dict(verified=False,description='Source arithmetic only; not segment lookup, secondary stiffness initialization, or full transient parity.',
    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),force_sha256=hashlib.sha256(force.read_bytes()).hexdigest(),
    block_sha256=[hashlib.sha256(b.encode()).hexdigest() for b in blocks],records=records),indent=2)+'\n')
print(f'Retained {len(records)} solid-face and IGSTI=5 probes')
