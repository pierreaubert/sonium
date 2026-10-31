"""Probe unchanged I25NORMP free-boundary cross products; no transient parity claim."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
source=a.vendor/'engine/source/interfaces/int25/i25norm.F'
s=source.read_text();start=s.index('        X12=X(1,I2)-X(1,I1)');end=s.index('        NOD_NORMAL(1,IEDG,IRM)=VX',start)
block=s[start:end]
program='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER I1,I2
      REAL*8 X(3,2)
      REAL*4 X12,Y12,Z12,NX,NY,NZ,VX,VY,VZ,AAA
      REAL*4, PARAMETER :: RUN=1.,REM30=1E-30
      I1=1;I2=2
      READ(*,*)X
      READ(*,*)NX,NY,NZ
'''+block+'''      WRITE(*,'(3ES25.16)')VX,VY,VZ
      END
'''
base=Path('crates/sonium-qa/decks/type25_original')
model=json.loads((base/'tetra4/model.json').read_text())
normal_fixture=json.loads((base/'shell_normals_reference.json').read_text())
face_normals={}
for e in model['elements']:
    if e['kind']!='SHELL':continue
    row=next(r for r in normal_fixture['records'] if r['label']==f'original_shell_{e["id"]}')
    n=e['nodes'];face_normals[tuple(n)]=row['front'];face_normals[(n[1],n[0],n[3],n[2])]=row['reverse']
mixed=json.loads((base/'mixed_neighbors_reference.json').read_text())['records'][0]
cases=[]
for i,face in enumerate(mixed['faces']):
    if tuple(face) not in face_normals:continue
    for edge,neighbor in enumerate(mixed['expected_neighbors'][i]):
        if neighbor is not None:continue
        points=[model['nodes'][str(face[j])] for j in [edge,(edge+1)%4]]
        cases.append(dict(label='original_free_edge',face=face,edge=edge,endpoints=points,normal=face_normals[tuple(face)][edge]))
for label,points,normal in [
    ('difference_before_cast',[[1e8,1e8,0.],[1e8+1,1e8+2,0.]],[0.,0.,1.]),
    ('difference_before_cast_reverse',[[1e8+1,1e8+2,0.],[1e8,1e8,0.]],[0.,0.,-1.]),
    ('zero_edge',[[1.,2.,3.],[1.,2.,3.]],[0.,0.,1.]),
    ('zero_normal',[[0.,0.,0.],[1.,2.,3.]],[0.,0.,0.]),
    ('skew',[[.17,.39,.41],[3.3,-.7,.8]],[.3,.4,.5])]:
    cases.append(dict(label=label,endpoints=points,normal=normal))
with tempfile.TemporaryDirectory(prefix='type25-free-normals-') as tmp:
    root=Path(tmp);(root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    for row in cases:
        data=' '.join(str(v) for p in row['endpoints'] for v in p)+'\n'+' '.join(map(str,row['normal']))+'\n'
        row['expected']=list(map(float,subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True).stdout.split()))
        assert len(row['expected'])==3
inputs=[base/'tetra4/model.json',base/'shell_normals_reference.json',base/'mixed_neighbors_reference.json']
a.output.write_text(json.dumps(dict(verified=False,description=__doc__,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),block_sha256=hashlib.sha256(block.encode()).hexdigest(),input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},records=cases),indent=2)+'\n')
print(f'Retained {len(cases)} free-edge normal source probes')
