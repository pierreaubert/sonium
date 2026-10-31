"""Compile I25STI3 shell filtering/scaling and I25BORD for secondary gaps."""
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
s=source.read_text()
coat=s[s.index('      IF (ILEV/=3) THEN'):s.index('C-------\n      DO I=1,NUMELT')]
scale=s[s.index('      DO I=1,NSN\n        IF ( IGAP == 5.AND.THK_S /= ZERO)'):s.index('C\n      DO I=1,NSN\n        IF(IGAP /= 3)')]
b=s.split('      SUBROUTINE I25BORD(',1)[1]
border=b[b.index('      IS = 0'):b.index('      DEALLOCATE (INDEX)')]
program='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER NRT,NUMNOD,NSN,I,J,NN,NS,ILEV,IGAP,IGAP0
      INTEGER,ALLOCATABLE :: IRECT(:,:),TAGB(:),MSEGTYP(:),NSV(:)
      REAL*8,ALLOCATABLE :: WA(:),GAP_S(:)
      REAL*8 GAPSCALE,GAPMAX_S,THK_S,THK_S_SCALE
      REAL*8,PARAMETER :: ZERO=0D0
      READ(*,*)NRT,NUMNOD,NSN,GAPSCALE,GAPMAX_S,IGAP0
      ALLOCATE(IRECT(4,NRT),TAGB(NUMNOD),MSEGTYP(NRT),
     . NSV(NSN),WA(NUMNOD),GAP_S(NSN))
      READ(*,*)IRECT
      READ(*,*)MSEGTYP
      READ(*,*)NSV
      READ(*,*)WA
      ILEV=2;IGAP=1;THK_S=0D0;THK_S_SCALE=1D0
'''+coat+scale+'''      WRITE(*,*)GAP_S
      END
      SUBROUTINE I25BORD(NRTM,IRECT,TAGB)
      IMPLICIT NONE
      INTEGER NRTM,J,K,L,LL,I1,I2,I3,I4,I1M,I2M,IS,BORD,BOLD
      INTEGER NEXTK(4),IWORK(70000),IRECT(4,*),TAGB(*)
      INTEGER,ALLOCATABLE :: LINEIX(:,:),INDEX(:)
      DATA NEXTK/2,3,4,1/
      ALLOCATE(LINEIX(2,4*NRTM),INDEX(8*NRTM))
'''+border+'''      END
'''
model=json.loads(a.model.read_text())
solid=set()
for e in model['elements']:
    if e['kind']=='TETRA4':
        n=e['positive_orientation_nodes']
        for slots in [[0,2,1],[0,1,3],[1,2,3],[2,0,3]]:
            solid.add(tuple(sorted(n[i] for i in slots)))
solid=[list(f)+[f[2]] for f in sorted(solid)]
shell=[e['nodes'] for e in model['elements'] if e['kind']=='SHELL']
expanded=shell+[[f[1],f[0],f[3],f[2]] for f in shell]
half={str(n):.75 for f in shell for n in f}
cases=[('original_self',solid,[True]*len(solid),half,1.,1e30,True),
       ('original_cross',solid+expanded,[True]*len(solid)+[False]*len(expanded),half,1.,1e30,True)]
for exclude in [False,True]:
    for scale_factor in [0.,1.,2.]:
        cases.append(('shared_and_unselected_shell_nodes',[[1,2,3,3],[3,4,5,6]],[True,False],{'1':2.,'3':.75,'4':1.,'5':.2},scale_factor,.4,exclude))
records=[]
sort=a.vendor/'common_source/tools/sort/my_orders.c'
with tempfile.TemporaryDirectory(prefix='type25-secondary-gap-') as tmp:
    root=Path(tmp);(root/'probe.f').write_text(program)
    subprocess.run(['cc','-c',str(sort),'-o',str(root/'sort.o')],check=True)
    subprocess.run(['gfortran','-fcheck=bounds','-ffixed-line-length-none',str(root/'probe.f'),str(root/'sort.o'),'-o',str(root/'probe')],check=True)
    for label,faces,types,half,scale_factor,maximum,exclude in cases:
        nodes=sorted({n for f in faces for n in f});nn=max(nodes)
        data=f'{len(faces)} {nn} {len(nodes)} {scale_factor} {maximum} {int(exclude)}\n'+' '.join(str(n) for f in faces for n in f)+'\n'+' '.join('0' if t else '1' for t in types)+'\n'+' '.join(map(str,nodes))+'\n'+' '.join(str(half.get(str(n),0.)) for n in range(1,nn+1))+'\n'
        result=subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True)
        expected=list(map(float,result.stdout.split()));assert len(expected)==len(nodes)
        records.append(dict(label=label,faces=faces,solid=types,half_thickness=half,nodes=nodes,scale=scale_factor,maximum=maximum,exclude=exclude,expected=expected))
a.output.write_text(json.dumps(dict(verified=False,description='Shell/solid secondary gaps; explicit expanded segment lists, source numbering and transient search not certified.',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),sort_sha256=hashlib.sha256(sort.read_bytes()).hexdigest(),block_sha256=[hashlib.sha256(x.encode()).hexdigest() for x in [coat,scale,border]],records=records),indent=2)+'\n')
print(f'Retained {len(records)} secondary gap setups')
