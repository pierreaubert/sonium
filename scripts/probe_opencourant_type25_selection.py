"""Compile the unchanged local I25DST3_22 new-impact owner update."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
source=a.vendor/'engine/source/interfaces/int25/i25dst3_22.F'
s=source.read_text()
block=s[s.index('          IF(  TIME_S(1,N) < PENE .OR.'):]
block=block[:block.index('          END IF')+len('          END IF')]
program='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER I,N,MGLOB,IT,ISPMD,CAND_E(1),IRTLM(4,1),COUNT,STEP
      REAL*8 TIME_S(2,1),PENE
      I=1;N=1;ISPMD=0;IRTLM=0;TIME_S=-1D20
      READ(*,*)COUNT
      DO STEP=1,COUNT
        READ(*,*)MGLOB,CAND_E,IT,PENE
'''+block+'\n'+'''        WRITE(*,'(4I12,ES25.16)')IRTLM(:,1),TIME_S(1,1)
      ENDDO
      END
'''
candidates=[[7,11,1,.1],[3,12,2,.2],[9,13,3,.2]]
cases=list(itertools.permutations(candidates))
cases += [ [[9,1,1,.2],[9,2,4,.2]], [[9,2,4,.2],[9,1,1,.2]],
           [[99,1,1,.2],[1,2,2,.20000000000000004]],
           [[1,1,1,1e-25],[2,2,2,2e-25]] ]
records=[]
with tempfile.TemporaryDirectory(prefix='type25-selection-') as tmp:
    root=Path(tmp);(root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-fcheck=bounds','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    for candidates in cases:
        data=str(len(candidates))+'\n'+'\n'.join(' '.join(map(str,row)) for row in candidates)+'\n'
        result=subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True)
        rows=[line.split() for line in result.stdout.splitlines()]
        records.append(dict(candidates=candidates,expected=[dict(global_segment=-int(row[0]),subtriangle=int(row[1]),local_segment=int(row[2]),domain=int(row[3]),penetration=float(row[4])) for row in rows]))
a.output.write_text(json.dumps(dict(verified=False,description='Unchanged local new-impact reduction after positive geometric admission; no side selection, sliding, or full impact-search parity claim.',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),block_sha256=hashlib.sha256(block.encode()).hexdigest(),records=records),indent=2)+'\n')
print(f'Retained {len(records)} new-impact selection sequences')
