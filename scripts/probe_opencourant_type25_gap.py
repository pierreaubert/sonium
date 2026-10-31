"""Compile I25BORD edge/tag blocks with the original MY_ORDERS sorter."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path);p.add_argument('model',type=Path);p.add_argument('output',type=Path)
a=p.parse_args()
source=a.vendor/'starter/source/interfaces/inter3d1/i25sti3.F'
s=source.read_text().split('      SUBROUTINE I25BORD(',1)[1]
block=s[s.index('      IS = 0'):s.index('      DEALLOCATE (INDEX)')]
sort=a.vendor/'common_source/tools/sort/my_orders.c'
program='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER NRTM,NN,J,K,L,LL,I1,I2,I3,I4,I1M,I2M,IS,BORD,BOLD
      INTEGER NEXTK(4),IWORK(70000)
      INTEGER,ALLOCATABLE :: IRECT(:,:),TAGB(:),LINEIX(:,:),INDEX(:)
      DATA NEXTK/2,3,4,1/
      READ(*,*)NRTM,NN
      ALLOCATE(IRECT(4,NRTM),TAGB(NN),LINEIX(2,4*NRTM),INDEX(8*NRTM))
      READ(*,*)IRECT
      TAGB=0
'''+block+'''      WRITE(*,*)TAGB
      END
'''
model=json.loads(a.model.read_text())
shells=[e['nodes'] for e in model['elements'] if e['kind']=='SHELL']
cases=[('quad',[[1,2,3,4]]),('triangle',[[1,2,3,3]]),
       ('double_quad',[[1,2,3,4],[4,3,2,1]]),
       ('duplicate_then_last_edge',[[1,2,3,3],[1,2,4,4]]),
       ('three_owners',[[1,2,3,4],[1,2,3,4],[1,2,3,4]]),
       ('original_shells',shells),('original_shells_two_sides',shells+[f[::-1] for f in shells])]
records=[]
with tempfile.TemporaryDirectory(prefix='type25-gap-') as tmp:
    root=Path(tmp);(root/'probe.f').write_text(program)
    subprocess.run(['cc','-c',str(sort),'-o',str(root/'sort.o')],check=True)
    subprocess.run(['gfortran','-fcheck=bounds','-ffixed-line-length-none',str(root/'probe.f'),str(root/'sort.o'),'-o',str(root/'probe')],check=True)
    for label,faces in cases:
        nn=max(max(f) for f in faces)
        data=f'{len(faces)} {nn}\n'+' '.join(str(n) for f in faces for n in f)+'\n'
        out=subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True)
        tags=list(map(int,out.stdout.split()));assert len(tags)==nn
        records.append(dict(label=label,segments=faces,expected_nodes=[i+1 for i,t in enumerate(tags) if t]))
a.output.write_text(json.dumps(dict(verified=False,description='I25BORD with original MY_ORDERS. Explicit segment lists only; original starter interface ordering/composition still requires integration.',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),sort_sha256=hashlib.sha256(sort.read_bytes()).hexdigest(),block_sha256=hashlib.sha256(block.encode()).hexdigest(),records=records),indent=2)+'\n')
print([(r['label'],len(r['expected_nodes'])) for r in records])
