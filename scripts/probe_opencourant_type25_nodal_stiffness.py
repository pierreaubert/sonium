"""Compile unchanged ASSTIFI arithmetic and evaluate the original solid-node assembly."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path)
p.add_argument('model',type=Path)
p.add_argument('output',type=Path)
a=p.parse_args()
source=a.vendor/'starter/source/interfaces/inter3d1/asstifi.F'
s=source.read_text()
block=s[s.index('      DO N=1,NUMNOD'):s.index('      RETURN')]
program='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER N,NUMNOD,NSHNOD(1)
      REAL*8 VOLNOD(1),BVOLNOD(1),ETNOD(1),STIFINT(1)
      REAL*8,PARAMETER :: EM30=1D-30,THIRD=1D0/3D0
      NUMNOD=1
      READ(*,*)VOLNOD,BVOLNOD,ETNOD,NSHNOD,STIFINT
'''+block+'''      WRITE(*,'(ES25.16)')STIFINT
      END
'''
model=json.loads(a.model.read_text())
contributions=defaultdict(lambda:[0.,0.])
for e in model['elements']:
    if e['kind']!='TETRA4':
        continue
    for node in e['positive_orientation_nodes']:
        volume=e['volume']*0.25
        contributions[node][0]+=volume
        contributions[node][1]+=(70./3.)*volume
records=[]
original={}
with tempfile.TemporaryDirectory(prefix='type25-nodal-stiffness-') as tmp:
    root=Path(tmp)
    (root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-fcheck=bounds','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    def probe(values):
        r=subprocess.run([str(root/'probe')],input=' '.join(map(str,values))+'\n',text=True,capture_output=True,check=True)
        return float(r.stdout)
    for volume,bulk_volume in [(0.,0.),(1e-32,1e-30),(1.,70./3.),(15.,300.),(125./6.,(125./6.)*(70./3.))]:
        for shell_sum,count,other in [(0.,0,0.),(420.,2,0.),(600.,3,11.),(5.,0,7.)]:
            values=[volume,bulk_volume,shell_sum,count,other]
            records.append(dict(input=values,expected=probe(values)))
    for node,(volume,bulk_volume) in sorted(contributions.items()):
        original[str(node)]=probe([volume,bulk_volume,0.,0,0.])
assert len(original)==220
assert abs(sum(v[0] for v in contributions.values())-15000.)<1e-8
a.output.write_text(json.dumps(dict(verified=False,description='Unchanged ASSTIFI calculation. Original input contributions use extracted tetrahedral reference volume/4 and LAW2 bulk 70/3; no shell obstacle or transient parity claim.',
    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),block_sha256=hashlib.sha256(block.encode()).hexdigest(),model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),
    records=records,original_solid_nodes=original),indent=2)+'\n')
print(f'Retained {len(records)} ASSTIFI probes and {len(original)} original solid-node values')
