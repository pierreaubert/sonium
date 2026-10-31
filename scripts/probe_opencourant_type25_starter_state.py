"""Probe I25PWR3 INACTI=5 owner/offset finalization after starter geometry selection."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path);p.add_argument('output',type=Path)
args=p.parse_args()
source=args.vendor/'starter/source/interfaces/inter3d1/i25pwr3.F'
s=source.read_text();start=s.index('             IF(INACTI==0)THEN');end=s.index('         END IF\n 100',start)
block='           IF(PENE_OLD(5,J)/=ZERO)THEN\n'+s[start:end]
program='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER J,INACTI,ICONT_I(1),IRTLM(4,1),IWPENE0,IOUT
      REAL*8 PENE_OLD(5,1),STFN(1),TOL,ZERO
      J=1;INACTI=5;ICONT_I=0;IWPENE0=0;IOUT=6
      ZERO=0D0;TOL=1D-6;PENE_OLD=0D0;STFN=123D0
      IRTLM(:,1)=(/42,2,7,0/)
      READ(*,*)PENE_OLD(5,1)
'''+block+'''      WRITE(*,*)IRTLM(:,1),ICONT_I,PENE_OLD(5,1),STFN
      END
'''
records=[]
with tempfile.TemporaryDirectory(prefix='type25-starter-state-') as tmp:
    root=Path(tmp);(root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    for offset in [0.,1e-30,1e-10,1e-6,.1,.75,2.,1e10]:
        out=list(map(float,subprocess.run([str(root/'probe')],input=str(offset)+'\n',text=True,capture_output=True,check=True).stdout.split()))
        records.append(dict(offset=offset,owner=[int(x) for x in out[:4]],negative_status=out[4]<0,retained_offset=out[5],stiffness=out[6]))
args.output.write_text(json.dumps(dict(verified=False,description=__doc__,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),block_sha256=hashlib.sha256(block.encode()).hexdigest(),records=records),indent=2)+'\n')
print(f'Retained {len(records)} starter state cases')
