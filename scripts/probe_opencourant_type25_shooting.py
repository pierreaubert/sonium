"""Probe the serial TYPE25 shooting-secondary retirement stages, not nodal tagging."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor', type=Path)
p.add_argument('output', type=Path)
args = p.parse_args()
base = args.vendor / 'engine/source/interfaces'
paths = [base / 'interf/check_nodal_state.F', base / 'intsort/i25buce_crit.F',
         base / 'int25/i25irtlm.F']
sources = [path.read_text() for path in paths]
start = sources[0].index('                IF(INTBUF_TAB(NIN)%STFNS(NODE_ID)>ZERO)')
end = sources[0].index('                ENDIF', start) + len('                ENDIF')
mark = sources[0][start:end]
start = sources[1].index('      IF(NSPMD==1) THEN', sources[1].index('C dist is calculated'))
end = sources[1].index('      ENDIF', start) + len('      ENDIF')
finalize = sources[1][start:end]
start = sources[2].index('          IF(INTBUF_TAB%IRTLM(4*(N-1)+1) > 0)THEN')
end = sources[2].index('            ELSEIF', start)
cleanup = sources[2][start:end] + '\n            ENDIF\n          ENDIF'
# Adapt the scalar routine dummy to the one-interface array in the harness.
cleanup = cleanup.replace('INTBUF_TAB%', 'INTBUF_TAB(1)%')
program = '''      PROGRAM PROBE
      IMPLICIT NONE
      TYPE BUFFER
        REAL*8 STFNS(1)
        INTEGER IRTLM(4)
      END TYPE
      TYPE(BUFFER) INTBUF_TAB(1)
      REAL*8 ZERO,STFN(1),MARKED
      INTEGER NIN,NODE_ID,NEWFRONT(1),NSPMD,NSNF,NSNL,I,N,ITAG
      ZERO=0D0;NIN=1;NODE_ID=1;NEWFRONT=0
      NSPMD=1;NSNF=1;NSNL=1;N=1
      READ(*,*)ITAG,INTBUF_TAB(1)%STFNS,INTBUF_TAB(1)%IRTLM(1)
      INTBUF_TAB(1)%IRTLM(2:4)=(/2,7,1/)
      IF(ITAG==0)THEN
''' + mark + '''
      ENDIF
      MARKED=INTBUF_TAB(1)%STFNS(1)
      STFN=INTBUF_TAB(1)%STFNS
''' + finalize + '''
      INTBUF_TAB(1)%STFNS=STFN
''' + cleanup + '''
      WRITE(*,*)MARKED,STFN,NEWFRONT,INTBUF_TAB(1)%IRTLM
      END
'''
records = []
with tempfile.TemporaryDirectory(prefix='type25-shooting-') as tmp:
    root = Path(tmp)
    (root / 'probe.f').write_text(program)
    subprocess.run(['gfortran', '-ffixed-line-length-none', str(root / 'probe.f'),
                    '-o', str(root / 'probe')], check=True)
    for tag in [0, 1]:
        for stiffness in [123., -123., 0.]:
            for owner in [42, 0]:
                out = list(map(float, subprocess.run([str(root / 'probe')],
                    input=f'{tag} {stiffness} {owner}\n', text=True,
                    capture_output=True, check=True).stdout.split()))
                records.append(dict(tag=tag, stiffness=stiffness, owner=owner,
                    marked=out[0], finalized=out[1], newfront=int(out[2]),
                    final_owner=[int(x) for x in out[3:]]))
args.output.write_text(json.dumps(dict(verified=False, description=__doc__,
    sources={str(path.relative_to(args.vendor)): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in paths},
    block_sha256=hashlib.sha256((mark+finalize+cleanup).encode()).hexdigest(),
    records=records), indent=2)+'\n')
print(f'Retained {len(records)} shooting-secondary stage cases')
