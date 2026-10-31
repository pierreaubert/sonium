"""Compile the T4 reader orientation check and solid surface face extraction."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path);p.add_argument('model',type=Path);p.add_argument('output',type=Path)
a=p.parse_args()
reader=a.vendor/'starter/source/elements/reader/hm_read_solid.F'
checks=a.vendor/'starter/source/elements/solid/solide/checksvolume.F'
surface=a.vendor/'starter/source/model/sets/solid_surface_buffer.F'
r=reader.read_text();r=r[r.index('C      READING TETRA4 INPUTS'):]
r=r[r.index('        IXS(9,I)=IXS(5,I)'):r.index('      ENDDO',r.index('        IXS(9,I)=IXS(5,I)'))]
c=checks.read_text().split('      FUNCTION CHECKVOLUME_4N(X,IXS)',1)[1]
c=c[c.index('      CHECKVOLUME_4N = ZERO'):c.index('      RETURN')]
s=surface.read_text();f=s[s.index('            DO K1=1,4\n              I1'):s.index('C---   find shells SURF/PART/EXT')]
program='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER I,J,JS,JJ,K1,K2,I1,N1,N2,NN,IC2,IC4,COUNT,STEP,NODES(4)
      INTEGER IXS(11,1),ISOLNOD(1),FACE(4),FACES(4,6)
      REAL*8,ALLOCATABLE :: X(:,:)
      REAL*8 CHECKVOLUME_4N
      REAL*8,PARAMETER :: ZERO=0D0
      DATA FACES/4,3,2,1,5,6,7,8,1,2,6,5,3,4,8,7,
     . 2,3,7,6,1,5,8,4/
      READ(*,*)COUNT
      I=1;JS=1
      DO STEP=1,COUNT
        READ(*,*)NODES
        ALLOCATE(X(3,MAXVAL(NODES)))
        X=0D0;IXS=0
        DO J=1,4
          READ(*,*)X(:,NODES(J))
        ENDDO
        IXS(2:5,1)=NODES
'''+r+'''        DO JJ=1,6
'''+f+'''          IF(NN==3)WRITE(*,*)FACE(1:3),FACE(3)
        ENDDO
        DEALLOCATE(X)
      ENDDO
      END
      REAL*8 FUNCTION CHECKVOLUME_4N(X,IXS)
      IMPLICIT NONE
      INTEGER IXS(11)
      REAL*8 X(3,*)
      REAL*8 X1,X2,X3,X4,Y1,Y2,Y3,Y4,Z1,Z2,Z3,Z4
      REAL*8 JAC1,JAC2,JAC3,JAC4,JAC5,JAC6,JAC7,JAC8,JAC9
      REAL*8 JAC_59_68,JAC_67_49,JAC_48_57
      REAL*8,PARAMETER :: ZERO=0D0,ONE_OVER_6=1D0/6D0
'''+c+'''      END
'''
model=json.loads(a.model.read_text());cases=[]
for e in model['elements']:
    if e['kind']=='TETRA4':
        cases.append(dict(label=f'original_{e["id"]}',nodes=e['nodes'],positions=[model['nodes'][str(n)] for n in e['nodes']]))
for points in [[[0,0,0],[1,0,0],[0,1,0],[0,0,1]],[[0,0,0],[0,1,0],[1,0,0],[0,0,1]]]:
    cases.append(dict(label='unit_orientation',nodes=[1,2,3,4],positions=points))
with tempfile.TemporaryDirectory(prefix='type25-tetra-faces-') as tmp:
    root=Path(tmp);(root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-fcheck=bounds','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    data=str(len(cases))+'\n'
    for case in cases:
        data+=' '.join(map(str,case['nodes']))+'\n'
        data+='\n'.join(' '.join(map(str,pt)) for pt in case['positions'])+'\n'
    out=subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True)
    rows=[list(map(int,line.split())) for line in out.stdout.splitlines()]
    assert len(rows)==4*len(cases)
    for i,case in enumerate(cases):case['expected']=rows[4*i:4*i+4]
a.output.write_text(json.dumps(dict(verified=False,description='Original raw T4 reader orientation and ordered surface faces, before surface sorting/node renumbering.',source_sha256={str(path.relative_to(a.vendor)):hashlib.sha256(path.read_bytes()).hexdigest() for path in [reader,checks,surface]},block_sha256=[hashlib.sha256(b.encode()).hexdigest() for b in [r,c,f]],records=cases),indent=2)+'\n')
print(f'Retained {len(cases)} tetrahedron face sets')
