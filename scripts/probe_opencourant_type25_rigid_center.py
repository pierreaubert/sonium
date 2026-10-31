"""Compile the original ICoG=1 mass-center arithmetic for TYPE25's rigid body."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path);p.add_argument('model',type=Path);p.add_argument('output',type=Path)
a=p.parse_args()
source=a.vendor/'starter/source/constraints/general/rbody/inirby.F'
s=source.read_text().split('      IF(ICDG==1)THEN',1)[1].split('      ELSEIF(ICDG==2)THEN',1)[0]
accumulate=s[:s.index('        IF(MASRB<=')]
normalize='\n'.join(s[s.index('        DO J=1,3',s.index('        IF(MASRB<=')):].splitlines()[:3])
model=json.loads(a.model.read_text());slaves=model['rigid_slave_nodes'];master=model['prescribed_master']
mass={node:0. for node in slaves}
for e in model['elements']:
    if e['kind']!='TETRA4':continue
    for node in e['nodes']:
        if node in mass:mass[node]+=2.7e-6*e['volume']/4.
program='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER I,J,N,M,NSL,LSN(40)
      REAL*8 MS(41),X(3,41),MS_LOC(40),XG(3),MASRB
      M=1;NSL=40;MS=0
      READ(*,*)X
      READ(*,*)MS_LOC
      DO I=1,40
        LSN(I)=I+1
      ENDDO
'''+accumulate+normalize+"\n      WRITE(*,'(4ES25.16)')X(:,M),MASRB\n      END\n"
with tempfile.TemporaryDirectory(prefix='type25-center-') as tmp:
    root=Path(tmp);(root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-fcheck=bounds','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    data=' '.join(str(v) for node in [master]+slaves for v in model['nodes'][str(node)])+'\n'+' '.join(str(mass[n]) for n in slaves)+'\n'
    result=subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True)
    output=list(map(float,result.stdout.split()));assert len(output)==4
payload=dict(verified=False,description='Unchanged ICoG=1 accumulation/normalization with extracted tetrahedral lumped masses. Error/reporting branch omitted; no full rigid dynamics or transient parity claim.',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),block_sha256=[hashlib.sha256(b.encode()).hexdigest() for b in [accumulate,normalize]],center=output[:3],mass=output[3])
a.output.write_text(json.dumps(payload,indent=2)+'\n');print(output)
