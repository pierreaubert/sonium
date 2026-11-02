"""Compile original I25NORMP face/side blocks; no full-contact parity claim."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor', type=Path)
p.add_argument('output', type=Path)
p.add_argument('--inputs', type=Path)
a = p.parse_args()
source = a.vendor / 'engine/source/interfaces/int25/i25norm.F'
s = source.read_text()
face = s[s.index('            X1=X(1,IX1)'):s.index('          ELSE ! IF(STIFM(IRM)/=ZERO)THEN')]
start = s.index('          IF(IS_QUAD(I))THEN', s.index('          ELSE ! IF(STIFM(IRM)/=ZERO)THEN'))
front = s[start:s.index('        END DO', start)]
start = s.index('          ISH=MSEGTYP(IRM)', start)
reverse = s[start:s.index('        END DO', start)]
header = '''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER IX1,IX2,IX3,IX4,I,IRM,ISH,NRTM,MSEGTYP(2),NV
      LOGICAL IS_QUAD(1)
      REAL*8 X(3,4)
      REAL*4, PARAMETER :: RUN=1.,REM30=1E-30
      REAL*4 X0,Y0,Z0,X1,X2,X3,X4,Y1,Y2,Y3,Y4,Z1,Z2,Z3,Z4,
     . X01,X02,X03,X04,Y01,Y02,Y03,Y04,Z01,Z02,Z03,Z04,
     . XN1(1),XN2(1),XN3(1),XN4(1),YN1(1),YN2(1),YN3(1),YN4(1),
     . ZN1(1),ZN2(1),ZN3(1),ZN4(1),AAA,NOD_NORMAL(3,4,2)
      IX1=1;IX2=2;IX3=3;I=1;IRM=1;NRTM=2
      MSEGTYP=(/2,-1/);NOD_NORMAL=0.
      READ(*,*) NV
      READ(*,*) X
      IX4=NV;IS_QUAD(1)=NV==4
'''
program = header + face + front + reverse + '''
      WRITE(*,'(24ES25.16)')NOD_NORMAL
      END
'''
model_path = Path('crates/sonium-qa/decks/type25_original/tetra4/model.json')
model = json.loads(model_path.read_text())
cases = [(f'original_shell_{e["id"]}', [model['nodes'][str(n)] for n in e['nodes']])
         for e in model['elements'] if e['kind'] == 'SHELL']
cases += [('warped', [[.1,.2,.3],[2.,.1,.4],[2.1,2.2,1.4],[.2,2.,-.2]]),
          ('large_offset', [[100000.1,.2,.3],[100002.,.1,.4],[100002.1,2.2,1.4],[100000.2,2.,-.2]]),
          ('degenerate_quad', [[1.,1.,1.]] * 4),
          ('triangle', [[.1,.2,.3],[2.,.1,.4],[2.1,2.2,1.4]]),
          ('degenerate_triangle', [[1.,1.,1.]] * 3)]
if a.inputs:
    cases=[(row['label'],row['vertices']) for row in json.loads(a.inputs.read_text())['records']]
records = []
with tempfile.TemporaryDirectory(prefix='type25-shell-normals-') as tmp:
    root = Path(tmp)
    (root / 'probe.f').write_text(program)
    subprocess.run(['gfortran','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    for label, vertices in cases:
        points = vertices if len(vertices) == 4 else vertices + [vertices[-1]]
        data = str(len(vertices))+'\n'+' '.join(str(v) for n in points for v in n)+'\n'
        values = list(map(float,subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True).stdout.split()))
        assert len(values) == 24
        records.append(dict(label=label,vertices=vertices,front=[values[i:i+3] for i in range(0,12,3)],reverse=[values[i:i+3] for i in range(12,24,3)]))
a.output.write_text(json.dumps(dict(verified=False,description=__doc__,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),block_sha256=[hashlib.sha256(b.encode()).hexdigest() for b in [face,front,reverse]],records=records),indent=2)+'\n')
print(f'Retained {len(records)} original shell normal probes')
