"""Evaluate original fixed-shell mass and contact stiffness with CINMAS source arithmetic."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
from collections import defaultdict

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path)
p.add_argument('model',type=Path)
p.add_argument('output',type=Path)
a=p.parse_args()
source=a.vendor/'starter/source/elements/shell/coque/cinmas.F'
lines=source.read_text().splitlines()
blocks=[next(line for line in lines if 'EMS(I)=RHO(I)*THK(I)*AREA(I)*FOURTH' in line),
        next(line for line in lines if 'ET=PM(20,IMID)*THK(I)' in line),
        next(line for line in lines if 'STC(I)=ET' in line)]
program='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER I,IMID
      REAL*8 EMS(1),RHO(1),THK(1),AREA(1),PM(20,1),ET,STC(1)
      REAL*8,PARAMETER :: FOURTH=.25D0
      I=1;IMID=1
      READ(*,*)AREA
      RHO=7.9D-6;THK=1.5D0;PM(20,1)=210D0
'''+ '\n'.join(blocks)+"\n      WRITE(*,'(2ES25.16)')EMS,STC\n      END\n"
model=json.loads(a.model.read_text())
def sub(a,b): return [x-y for x,y in zip(a,b)]
def cross(a,b): return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
def area(a,b,c):return .5*math.sqrt(sum(x*x for x in cross(sub(b,a),sub(c,a))))
records=[]
nodal_mass=defaultdict(float)
with tempfile.TemporaryDirectory(prefix='type25-shell-') as tmp:
    root=Path(tmp)
    (root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-fcheck=bounds','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    for e in model['elements']:
        if e['kind']!='SHELL':continue
        v=[model['nodes'][str(n)] for n in e['nodes']]
        # Independent triangle decomposition of these planar original quads.
        face_area=area(v[0],v[1],v[2])+area(v[0],v[2],v[3])
        result=subprocess.run([str(root/'probe')],input=str(face_area)+'\n',capture_output=True,text=True,check=True)
        mass,stiffness=map(float,result.stdout.split())
        records.append(dict(id=e['id'],area=face_area,mass_per_node=mass,stiffness=stiffness))
        for node in e['nodes']:nodal_mass[str(node)]+=mass
assert len(records)==180 and len(nodal_mass)==188
a.output.write_text(json.dumps(dict(verified=False,description='Original planar shell areas from independent triangle decomposition; unchanged CINMAS mass and E*t arithmetic. No shell edge/corner contact or transient parity claim.',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),block_sha256=[hashlib.sha256(b.encode()).hexdigest() for b in blocks],model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),faces=records,nodal_mass=nodal_mass),indent=2)+'\n')
print(f'Retained {len(records)} fixed-shell source probes')
