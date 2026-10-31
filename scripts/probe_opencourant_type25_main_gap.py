"""Compile unchanged I25INI_GAP_N solid clearing, capping, and gap scattering."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path);p.add_argument('model',type=Path);p.add_argument('output',type=Path)
a=p.parse_args()
source=a.vendor/'starter/source/interfaces/inter3d1/i25neigh.F'
s=source.read_text().split('      SUBROUTINE I25INI_GAP_N(',1)[1]
scale_block='\n'.join(s[s.index('         DO I=1,NUMNOD\n           WA(I)=GAPSCALE'):].splitlines()[:3])
block=s[s.index('      DO I=1,NRTM\n       IF (MSEGTYP(I)==0)'):s.index('      IF(ITHK25==1)')]
program='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER I,J,M,NUMNOD,NRTM,NMN
      INTEGER,ALLOCATABLE :: IRECT(:,:),MSEGTYP(:),MSR(:)
      REAL*8,ALLOCATABLE :: WA(:),GAPN_M(:),GAP_N(:,:),GAP_M(:)
      REAL*8 GAPSCALE,GAPMAX_M
      REAL*8,PARAMETER :: ZERO=0D0
      READ(*,*)NUMNOD,NRTM,NMN,GAPSCALE,GAPMAX_M
      ALLOCATE(IRECT(4,NRTM),MSEGTYP(NRTM),MSR(NMN),WA(NUMNOD),
     . GAPN_M(NMN),GAP_N(4,NRTM),GAP_M(NRTM))
      READ(*,*)WA
      READ(*,*)IRECT
      READ(*,*)MSEGTYP
      READ(*,*)MSR
'''+scale_block+'\n'+block+'''      DO I=1,NRTM
        WRITE(*,'(5ES25.16)')GAP_N(:,I),GAP_M(I)
      ENDDO
      END
'''
model=json.loads(a.model.read_text());groups=defaultdict(list)
for e in model['elements']:
    if e['kind']!='TETRA4':continue
    n=e['positive_orientation_nodes']
    for slots in [[0,2,1],[0,1,3],[1,2,3],[2,0,3]]:
        face=[n[i] for i in slots];groups[tuple(sorted(face))].append(face)
solid=[f[0]+[f[0][2]] for _,f in sorted(groups.items()) if len(f)==1]
shell=[e['nodes'] for e in model['elements'] if e['kind']=='SHELL']
half={str(n):.75 for f in shell for n in f}
cases=[('original_disjoint_solid_and_shell',solid+shell,[True]*len(solid)+[False]*len(shell),half,1.,1e30)]
for scale in [0.,1.,2.]:
    for maximum in [.4,5.]:
        for types in [[False,False],[True,False]]:
            cases.append(('shared_nodes',[[1,2,3,3],[3,4,5,6]],types,{'1':2.,'3':.75,'4':1.,'5':.2},scale,maximum))
records=[]
with tempfile.TemporaryDirectory(prefix='type25-main-gap-') as tmp:
    root=Path(tmp);(root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-fcheck=bounds','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    for label,faces,types,half,scale,maximum in cases:
        nodes=sorted({n for f in faces for n in f});nn=max(nodes)
        data=f'{nn} {len(faces)} {len(nodes)} {scale} {maximum}\n'+' '.join(str(half.get(str(n),0.)) for n in range(1,nn+1))+'\n'+' '.join(str(n) for f in faces for n in f)+'\n'+' '.join('0' if t else '1' for t in types)+'\n'+' '.join(map(str,nodes))+'\n'
        out=subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True)
        expected=[list(map(float,line.split())) for line in out.stdout.splitlines()]
        assert len(expected)==len(faces) and all(len(row)==5 for row in expected)
        records.append(dict(label=label,faces=faces,solid=types,half_thickness=half,scale=scale,maximum=maximum,expected=expected))
a.output.write_text(json.dumps(dict(verified=False,description='Unchanged I25INI_GAP_N blocks for explicitly supplied main segments and resolved shell half-thickness maxima; not final interface composition or thickness override parsing.',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),block_sha256=[hashlib.sha256(b.encode()).hexdigest() for b in [scale_block,block]],records=records),indent=2)+'\n')
print(f'Retained {len(records)} main gap setups, including {len(solid)+len(shell)} original faces')
