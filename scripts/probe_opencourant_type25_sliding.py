"""Compile the unchanged local I25DST3_21 retained sliding owner update."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import subprocess
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor', type=Path)
p.add_argument('output', type=Path)
a = p.parse_args()
source = a.vendor / 'engine/source/interfaces/int25/i25dst3_21.F'
s = source.read_text()
block = s[s.index('          IF(DIST(I) < ONEP02*TIME_S(1,N) .AND.'):]
block = block[:block.index('          END IF') + len('          END IF')]
program = '''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER I,N,MGLOB,IT,ISPMD,CAND_E(1),IRTLM(4,1),COUNT,STEP
      REAL*8 TIME_S(2,1),DIST(1),ONEP02
      I=1;N=1;ISPMD=0;ONEP02=1D0+2D0/100D0
      READ(*,*)IRTLM(1,1),IRTLM(3,1),IRTLM(2,1),TIME_S(1,1)
      IRTLM(4,1)=1;TIME_S(2,1)=1D20
      READ(*,*)COUNT
      DO STEP=1,COUNT
        READ(*,*)MGLOB,CAND_E,IT,DIST
''' + block + '\n' + '''        WRITE(*,'(4I12,ES25.16)')IRTLM(:,1),TIME_S(2,1)
      ENDDO
      END
'''
base = [[7,11,1,.1], [3,12,2,.2], [9,13,3,.1]]
cases = [([5,1,1,1.], list(rows)) for rows in itertools.permutations(base)]
cases += [([5,1,1,1.], [[9,2,1,1.02], [9,2,1,math.nextafter(1.02,0.)]]),
          ([5,1,1,0.], [[9,2,1,0.]]),
          ([5,1,1,1.], [[9,2,1,.2], [9,3,4,.2], [1,4,2,math.nextafter(.2,0.)]]),
          ([5,1,1,1e21], [[3,2,1,1e20], [9,3,2,1e20], [10,4,3,1.1e20]])]
records = []
with tempfile.TemporaryDirectory(prefix='type25-sliding-') as tmp:
    root = Path(tmp)
    (root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-fcheck=bounds','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    for retained, candidates in cases:
        data = '\n'.join(' '.join(map(str,row)) for row in [retained,[len(candidates)],*candidates])+'\n'
        result = subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True)
        rows = [line.split() for line in result.stdout.splitlines()]
        records.append(dict(retained=retained,candidates=candidates,expected=[dict(global_segment=int(row[0]),subtriangle=int(row[1]),local_segment=int(row[2]),domain=int(row[3]),best_distance_squared=float(row[4])) for row in rows]))
a.output.write_text(json.dumps(dict(verified=False,description='Local retained sliding reduction only; candidates pre-admitted by geometry.',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),block_sha256=hashlib.sha256(block.encode()).hexdigest(),records=records),indent=2)+'\n')
print(f'Retained {len(records)} sliding selection sequences')
