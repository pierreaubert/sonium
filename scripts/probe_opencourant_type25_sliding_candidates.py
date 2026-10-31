"""Probe source I25PREP_SLID_2 local marked-vertex candidate enumeration."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import tempfile

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path)
p.add_argument('output',type=Path)
args=p.parse_args()
source=args.vendor/'engine/source/interfaces/int25/i25slid.F'
s=source.read_text()
start=s.index('          DO J=1,4',s.index('      IF(FLAGREMN == 2)THEN',s.index('      SUBROUTINE I25PREP_SLID_2(')))
end=s.index('      ELSE !FLAGREMN',start)
block=s[start:end]
program='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER NRTM,NSN,N,J,NOR,NL,L,ISH,K_STOK,SIZOPT,M,NOR1,NOR2,REMNOR(64)
      INTEGER ISLIDE(4,1),KNOR2MSR(33),NOR2MSR(256),MSEGTYP(64),
     . MSEGLO(64),IRTLM(4,1),ITAGM(64),TAGMSR(64),NSV(1),
     . IRECT(4,64),PROV_N(64),PROV_E(64)
      REAL*8 STFM(64),ZERO
      ZERO=0D0;NSN=1;SIZOPT=64;K_STOK=0;ITAGM=0;IRTLM=0
      NOR1=1;NOR2=0
      READ(*,*)NRTM,NSV,IRTLM(1,1)
      READ(*,*)ISLIDE
      READ(*,*)MSEGLO(1:NRTM),MSEGTYP(1:NRTM),STFM(1:NRTM),TAGMSR(1:NRTM)
      READ(*,*)IRECT(:,1:NRTM)
      READ(*,*)KNOR2MSR
      READ(*,*)NOR2MSR
      DO N=1,NSN
'''+block+'''      WRITE(*,*)K_STOK,PROV_E(1:K_STOK)
      END
'''
rng=random.Random(2502)
cases=[]
for case in range(320):
    count=12
    global_ids=rng.sample(range(100,200),count)
    faces=[]
    for i in range(count):
        vertices=[rng.randrange(12) for _ in range(4)]
        if i%3==0: vertices[3]=vertices[2]
        faces.append(dict(global_segment=global_ids[i],vertices=vertices,
                          nodes=[rng.randrange(1,18) for _ in range(4)],
                          stiffness=rng.choice([-1.,0.,1.,2.]),
                          opposite=(i^1) if i<6 else None,excluded=rng.choice([False,False,True])))
    owner=rng.randrange(count)
    faces[owner]['stiffness']=1.
    marked=[rng.choice([None]+list(range(12))) for _ in range(4)]
    if case%8==0: marked=[None]*4
    if case%8==1: marked=[faces[owner]['vertices'][0]]*4
    encoded=[0 if f['opposite'] is None else (f['opposite']+1+(count if case%2 else 0))*(-1 if case%3 else 1) for f in faces]
    cases.append(dict(faces=faces,vertex_count=12,marked=marked,owner=owner,secondary_node=1,encoded_types=encoded))
with tempfile.TemporaryDirectory(prefix='type25-sliding-candidates-') as tmp:
    root=Path(tmp);(root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    for row in cases:
        faces=row['faces'];owner=row['owner']
        offsets=[0];adjacency=[]
        for vertex in range(32):
            adjacency.extend(i+1 for i,f in enumerate(faces) if vertex in f['vertices'])
            offsets.append(len(adjacency))
        adjacency += [0]*(256-len(adjacency))
        data=f"{len(faces)} {row['secondary_node']} {faces[owner]['global_segment']}\n"
        data+=' '.join(str(0 if v is None else v+1) for v in row['marked'])+'\n'
        data+=' '.join(map(str,[f['global_segment'] for f in faces]+row['encoded_types']+[f['stiffness'] for f in faces]+[int(f['excluded']) for f in faces]))+'\n'
        data+=' '.join(str(n) for f in faces for n in f['nodes'])+'\n'
        data+=' '.join(map(str,offsets))+'\n'+' '.join(map(str,adjacency))+'\n'
        out=list(map(int,subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True).stdout.split()))
        assert len(out)==out[0]+1
        row['candidates']=[x-1 for x in out[1:]]
args.output.write_text(json.dumps(dict(verified=False,description=__doc__,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),block_sha256=hashlib.sha256(block.encode()).hexdigest(),records=cases),indent=2)+'\n')
print(f'Retained {len(cases)} source candidate sequences')
