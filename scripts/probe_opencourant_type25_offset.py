"""Compile TYPE25 INACTI=5 penetration-offset and zero-force stiffness-seeding blocks."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('vendor', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
geometry = args.vendor/'engine/source/interfaces/int25/i25dst3_3.F'
main = args.vendor/'engine/source/interfaces/int25/i25mainf.F'
s = geometry.read_text()
block = s[s.index('      IF (TIME==ZERO) THEN'):s.index('      ELSE ! IVIS2==-1 (Adhesion case)')]
s = main.read_text()
start = s.index('C       Needs to compute STIF_OLD even if PENE ==0')
seed = s[s.index('           IF(STIF(I)>ZERO)THEN',start):]
seed = seed[:seed.index('          ENDDO')]
header = '''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER, PARAMETER :: JLT=1,NSN=1
      INTEGER I,N,JG,NIN,INACTI,IVIS2,JLT_NEW
      INTEGER NSVG(1),CAND_N(1),CAND_N_N(1),IRTLM(4,1)
      TYPE FOREIGN_REAL
        REAL*8 P(5,1)
      END TYPE
      TYPE FOREIGN_INT
        INTEGER P(4,1)
      END TYPE
      TYPE LOCAL_BUFFER
        REAL*8 STIF_OLD(2)
      END TYPE
      TYPE(FOREIGN_REAL) PENE_OLDFI(1),STIF_OLDFI(1)
      TYPE(FOREIGN_INT) IRTLM_FI(1)
      TYPE(LOCAL_BUFFER) INTBUF_TAB
      REAL*8, PARAMETER :: ZERO=0D0
      REAL*8 TIME,PENE(1),PENE_OLD(5,1),PENE_SHFT,STIF(1)
      PENE_OLD=0;IRTLM=0;NIN=1;INACTI=5;IVIS2=1
      NSVG=1;CAND_N=1;CAND_N_N=1;STIF=200;JLT_NEW=0
      INTBUF_TAB%STIF_OLD(1)=150
      INTBUF_TAB%STIF_OLD(2)=100
      READ(*,*)TIME,IRTLM(1,1),PENE,PENE_OLD(5,1)
'''
program = header+block+'      ENDIF\n      DO I=1,JLT\n'+seed+'''      ENDDO
      WRITE(*,'(3ES25.16)')PENE,PENE_OLD(5,1),
     . INTBUF_TAB%STIF_OLD(1)
      END
'''
records=[]
with tempfile.TemporaryDirectory(prefix='type25-offset-') as tmp:
    root=Path(tmp)
    (root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    for startup in [True,False]:
        for status in [-1,0,1]:
            for penetration in [0.,.1,.2,.3]:
                data=f'{0 if startup else 1} {status} {penetration} .15\n'
                result=list(map(float,subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True).stdout.split()))
                assert len(result)==3
                records.append(dict(startup=startup,status=status,penetration=penetration,
                    expected_shifted_penetration=result[0],expected_offset=result[1],expected_seeded_stiffness=result[2]))
args.output.write_text(json.dumps(dict(verified=False,
    description='Unchanged I25DST3_3 nonadhesive offset block and I25MAINF zero-penetration stiffness seeding; scalar harness, no search/transient parity claim.',
    source_sha256={str(p.relative_to(args.vendor)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [geometry,main]},
    block_sha256=[hashlib.sha256(b.encode()).hexdigest() for b in [block,seed]],records=records),indent=2)+'\n')
print(f'Retained {len(records)} TYPE25 offset/seeding probes')
