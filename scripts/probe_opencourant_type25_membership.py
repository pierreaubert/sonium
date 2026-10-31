"""Compile unchanged I25S1S2 and BITGET to check all membership combinations."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
base=a.vendor/'starter/source/interfaces/inter3d1'
source=base/'i25sto.F';bits=base/'bitget.F'
s=source.read_text();routine=s[s.index('      SUBROUTINE I25S1S2('):];routine=routine[:routine.index('\n      END\n')+len('\n      END\n')]
s=bits.read_text();bit=s[s.index('      INTEGER FUNCTION BITGET('):];bit=bit[:bit.index('\n      END\n')+len('\n      END\n')]
driver='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER PROV_N(1),PROV_E(1),NBINFLG(1),MBINFLG(1)
      REAL*8 PENE(1)
      READ(*,*)MBINFLG,NBINFLG,PENE
      PROV_N=1;PROV_E=1
      CALL I25S1S2(1,PROV_N,PROV_E,NBINFLG,MBINFLG,PENE)
      WRITE(*,'(ES25.16)')PENE
      END
'''
records=[]
with tempfile.TemporaryDirectory(prefix='type25-membership-') as tmp:
    root=Path(tmp)
    (root/'implicit_f.inc').write_text('      IMPLICIT NONE\n      REAL*8,PARAMETER :: ZERO=0D0\n')
    (root/'mvsiz_p.inc').write_text('      INTEGER,PARAMETER :: MVSIZ=1\n')
    (root/'probe.F').write_text(driver+routine+bit)
    subprocess.run(['gfortran','-cpp','-Dmy_real=REAL*8','-fcheck=bounds','-ffixed-line-length-none',str(root/'probe.F'),'-o',str(root/'probe')],check=True)
    for main in range(4):
        for secondary in range(4):
            out=subprocess.run([str(root/'probe')],input=f'{main} {secondary} 1.25\n',capture_output=True,text=True,check=True)
            penetration=float(out.stdout)
            records.append(dict(main=main,secondary=secondary,expected_penetration=penetration))
a.output.write_text(json.dumps(dict(verified=False,description='Full source I25S1S2 and BITGET on all two-bit membership pairs; no geometry or owner selection claim.',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),bits_sha256=hashlib.sha256(bits.read_bytes()).hexdigest(),block_sha256=[hashlib.sha256(b.encode()).hexdigest() for b in [routine,bit]],records=records),indent=2)+'\n')
print(f'Retained {len(records)} membership probes')
