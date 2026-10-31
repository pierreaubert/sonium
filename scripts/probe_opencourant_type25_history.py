"""Compile the unchanged local I25IRTLM history branch with bounds checking."""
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
source = args.vendor / 'engine/source/interfaces/int25/i25irtlm.F'
text = source.read_text()
block = text.split('        DO N=1,NSN\n', 1)[1].split('        END DO\n', 1)[0]
reset_source = args.vendor / 'engine/source/interfaces/intsort/i25main_opt_tri.F'
reset = next(line for line in reset_source.read_text().splitlines() if 'IF(INTBUF_TAB%IRTLM(4*(N-1)+3) < 0)' in line)
header = '''      PROGRAM PROBE
      IMPLICIT NONE
      TYPE BUFFER
        INTEGER IRTLM(4)
        REAL*8 STFNS(1),STFM(1),TIME_S(2),SECND_FR(6),
     .    STIF_OLD(2),PENE_OLD(5)
      END TYPE
      TYPE(BUFFER) INTBUF_TAB
      INTEGER N,L,ISPMD,ITASK,STEP,COUNT,MODE,
     . LOCAL_I_STOK(1),LOCAL_CAND_OPT_N(1),LOCAL_CAND_OPT_E(1)
      REAL*8,PARAMETER :: ZERO=0D0,EP20=1D20
      N=1;ISPMD=0;ITASK=0
      INTBUF_TAB%STFNS=1;INTBUF_TAB%STFM=1
      INTBUF_TAB%IRTLM=0;INTBUF_TAB%TIME_S=0
      READ(*,*)COUNT
      READ(*,*)INTBUF_TAB%PENE_OLD,INTBUF_TAB%STIF_OLD,
     . INTBUF_TAB%SECND_FR
      DO STEP=1,COUNT
        READ(*,*)MODE
        LOCAL_I_STOK=0
        INTBUF_TAB%STFM=1
        IF(MODE==0)THEN
          INTBUF_TAB%IRTLM(1)=0
        ELSE
          INTBUF_TAB%IRTLM=(/1,1,1,1/)
          IF(MODE==2)INTBUF_TAB%STFM=0
        ENDIF
'''
program = header + block + '''
        WRITE(*,'(16ES25.16)')INTBUF_TAB%PENE_OLD,
     . INTBUF_TAB%STIF_OLD,INTBUF_TAB%SECND_FR,
     . REAL(INTBUF_TAB%IRTLM(3),8),INTBUF_TAB%TIME_S
''' + reset + '''
      ENDDO
      END
'''
records = []
with tempfile.TemporaryDirectory(prefix='type25-history-') as tmp:
    root = Path(tmp)
    (root/'probe.f').write_text(program)
    subprocess.run(['gfortran', '-fcheck=bounds', '-ffixed-line-length-none', str(root/'probe.f'), '-o', str(root/'probe')], check=True)
    for scale in [0., 1., 2.5]:
        seed = [scale*x for x in [.2, .1, .3, .4, .05, 200., 100., 1., -2., 3., -4., 5., -6.]]
        for modes in [[1, 1], [2, 0, 1], [0, 1]]:
            data = str(len(modes))+'\n'+' '.join(map(str, seed))+'\n'+'\n'.join(map(str, modes))+'\n'
            result = subprocess.run([str(root/'probe')], input=data, text=True, capture_output=True, check=True)
            rows = [list(map(float, line.split())) for line in result.stdout.splitlines()]
            assert len(rows) == len(modes) and all(len(row)==16 for row in rows)
            records.append(dict(seed=seed, modes=modes, expected=rows))
args.output.write_text(json.dumps(dict(verified=False,
    description='Unchanged local nonadhesive I25IRTLM branch. Retained, deleted, and absent preceding impacts only; no distributed or shooting-node parity claim.',
    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    block_sha256=hashlib.sha256(block.encode()).hexdigest(),
    reset_source_sha256=hashlib.sha256(reset_source.read_bytes()).hexdigest(),
    reset_block=reset, records=records), indent=2)+'\n')
print(f'Retained {len(records)} I25IRTLM history sequences')
