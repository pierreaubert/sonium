"""Probe the unchanged EOSMAIN temperature block for the original solid EOS."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('vendor', type=Path)
parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1]/'crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/temperature_reference.json')
a = parser.parse_args()
src = a.vendor/'common_source/eos/eosmain.F'
text = src.read_text()
start = text.index('          IF(IFLAG == 0) RETURN')
block = text[start:text.index('        END SUBROUTINE EOSMAIN', start)]
prefix = '''      SUBROUTINE PROBE(THETA,V0,VNEW,DVOL,PNEW,PMIN,C,OFF)
      IMPLICIT NONE
      TYPE EOS_T
        INTEGER ISFLUID
      END TYPE
      TYPE MAT_T
        TYPE(EOS_T) EOS
      END TYPE
      TYPE(MAT_T) MAT_PARAM
      INTEGER I,ISFLUID,MAT(1)
      INTEGER,PARAMETER::NEL=1,EOSTYP=1,IFLAG=1,ANALY_TEMP=0
      REAL(8),PARAMETER::ZERO=0D0,ONE=1D0
      REAL(8) THETA(1),V0,VNEW(1),DVOL(1),PNEW(1),PMIN,C,OFF(1)
      REAL(8) DTEMP(1),TAB_TEMP(1),DPDE(1),DF(1),MU(1)
      REAL(8) PM(69,1),RHO0(1),CP,CV,PSH(1)
      MAT_PARAM%EOS%ISFLUID=0
      PM=0D0
      RHO0=1D0
      PSH=0D0
      MAT=1
      MU=V0/VNEW-1D0
      DF=VNEW/V0
      DPDE=C+C*MU
'''
driver = '''program run
implicit none
real(8)::t,v0,v,dv,p,pmin,c,off
read(*,*)t,v0,v,dv,p,pmin,c,off
call probe(t,v0,v,dv,p,pmin,c,off)
write(*,'(ES25.16)')t
end program
'''
records = []
with tempfile.TemporaryDirectory(prefix='activation-temperature-',dir=Path('target').resolve()) as tmp:
    root=Path(tmp)
    (root/'probe.F').write_text(prefix+block+'      END\n')
    (root/'driver.f90').write_text(driver)
    subprocess.run(['gfortran','-ffixed-line-length-none',str(root/'probe.F'),str(root/'driver.f90'),'-o',str(root/'probe')],capture_output=True,check=True)
    for part,c,pmin in [(1,.3,-.005),(2,1.83,-.015),(3,1.83,-.015)]:
        for volume in [.8,1.,1.2]:
            for dv in [-.2,.1,2.]:
                for active in [False,True]:
                    for pressure in [pmin,.01]:
                        values=[800.,1.,volume,dv,pressure,pmin,c,int(active)]
                        run=subprocess.run([str(root/'probe')],input=' '.join(map(str,values))+'\n',text=True,capture_output=True,check=True)
                        records.append(dict(part=part,temperature=800.,reference_volume=1.,volume=volume,volume_change=dv,pressure=pressure,active=active,expected=float(run.stdout)))
a.output.write_text(json.dumps(dict(verified=False,description='Unmodified EOSMAIN temperature block, solid polynomial branch, ANALY_TEMP=0. Includes compression, expansion, pressure cutoff, inactive and zero-temperature clamp.',source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),block_sha256=hashlib.sha256(block.encode()).hexdigest(),records=records),indent=2)+'\n')
print(len(records),'original EOSMAIN temperature probes retained')
