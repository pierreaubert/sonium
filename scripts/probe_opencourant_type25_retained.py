"""Execute original I25DST3_21 retained-candidate geometry and rejection loops."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor', type=Path)
p.add_argument('output', type=Path)
args = p.parse_args()
source = args.vendor / 'engine/source/interfaces/int25/i25dst3_21.F'
s = source.read_text()
declarations = s[s.index('      INTEGER JLT,'):s.index('C-----------------------------------------------------------------------', s.index('      INTEGER JLT,'))]
declarations = declarations.replace('my_real , INTENT(IN) ::', 'REAL*8').replace('my_real', 'REAL*8')
declarations = declarations.replace('(*)', '(5)').replace('(4,*)', '(4,5)').replace('(3,2,*)', '(3,2,4)').replace('(4,NSN)', '(4,5)').replace('(2,NSN)', '(2,5)')
start = s.index('      FAR(1:JLT,1:4)')
end = s.index('      DO I=1,JLT', s.index('       IF(FAR(I,IT)==2) PENT(I,IT)=ZERO'))
block = '\n'.join(line for line in s[start:end].splitlines() if not line.startswith('#include'))+'\n'
header = '''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER,PARAMETER::MVSIZ=1
      REAL*8,PARAMETER::ZERO=0D0,ONE=1D0,TWO=2D0,FOURTH=.25D0,
     . EM30=1D-30,EM20=1D-20,EM03=1D-3,EM04=1D-4,EP20=1D20,
     . ONEP03=1.03D0,ZEP01=.01D0
      TYPE REMOTE
        INTEGER,POINTER::P(:)
      END TYPE
      TYPE(REMOTE) ICODT_FI(1),ISKEW_FI(1)
'''
setup = '''      JLT=1;NSN=1;NIN=1;NRTM=10;CAND_N=1;NSVG=5
      IX1=1;IX2=2;IX3=3
      INGAP=0;SUBTRIA=0
      READ(*,*)IX4,ETYP(1),STIF
      READ(*,*)XX(1,1:4),YY(1,1:4),ZZ(1,1:4)
      READ(*,*)XI,YI,ZI
      READ(*,*)GAP_NM,GAPS(1),GAPMXL,DRAD,DGAPLOAD
      READ(*,*)KSLIDE,MVOISN,IBOUND
      READ(*,*)NNX(1,1:4),NNY(1,1:4),NNZ(1,1:4)
      READ(*,*)VTX_BISECTOR
      READ(*,*)ICODT,ISKEW
      XX(1,5)=FOURTH*SUM(XX(1,1:4))
      YY(1,5)=FOURTH*SUM(YY(1,1:4))
      ZZ(1,5)=FOURTH*SUM(ZZ(1,1:4))
      IF(IX4(1)==3)THEN
        XX(1,5)=XX(1,3)
        YY(1,5)=YY(1,3)
        ZZ(1,5)=ZZ(1,3)
      ENDIF
'''
program = header+declarations+setup+block+'''      IT=SUBTRIA(1)
      IF(IT==0)THEN
        WRITE(*,*)0,0D0,0,0D0,0D0,0D0
      ELSE
        WRITE(*,*)IT,PENT(1,IT),FAR(1,IT),DIST(1),LBP(1,IT),LCP(1,IT)
      ENDIF
      END
'''
cases=[]
for triangle, name in [(True,'triangle_impact_reference.json'),(False,'quad_impact_reference.json')]:
    base=json.loads((args.output.parent/name).read_text())['records']
    for index, row in enumerate(base):
        case={k:copy.deepcopy(row[k]) for k in ['vertices','point','nodal_gaps','secondary_gap','maximum_gap','minimum_radius','gap_increment','positive_stiffness']}
        case.update(triangle=triangle,shell_contact=row['shell'],boundary=copy.deepcopy(row['boundaries'][0]),sliding_vertices=[False]*4,blocked_axes=[False]*3)
        cases.append(case)
        if index % 5 == 0:
            for flags in [[True]*4,[True,False,False,False],[False,True,False,False]]:
                cases.append(dict(case,sliding_vertices=flags))
        if index % 7 == 0:
            for axis in range(3):
                axes=[False]*3;axes[axis]=True
                cases.append(dict(case,blocked_axes=axes,shell_contact=False))
with tempfile.TemporaryDirectory(prefix='type25-retained-') as tmp:
    root=Path(tmp);(root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    for row in cases:
        b=row['boundary']
        data=f"{3 if row['triangle'] else 4} {int(row['shell_contact'])} {int(row['positive_stiffness'])}\n"
        data+=' '.join(str(row['vertices'][j][k]) for k in range(3) for j in range(4))+'\n'
        data+=' '.join(map(str,row['point']))+'\n'
        data+=' '.join(map(str,row['nodal_gaps']+[row[k] for k in ['secondary_gap','maximum_gap','minimum_radius','gap_increment']]))+'\n'
        data+=' '.join(map(str,[int(x) for x in row['sliding_vertices']+b['neighbors']]+[i+1 if n is not None else 0 for i,n in enumerate(b['corners'])]))+'\n'
        data+=' '.join(str(b['normals'][i][k]) for k in range(3) for i in range(4))+'\n'
        data+=' '.join(str(v) for n in b['corners'] for normal in (n if n is not None else [[0.,0.,0.]]*2) for v in normal)+'\n'
        code=sum(bit for bit,flag in zip([4,2,1],row['blocked_axes']) if flag)
        data+=' '.join(map(str,[code]*5+[1]*5))+'\n'
        out=list(map(float,subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True).stdout.split()))
        row.update(subtriangle=int(out[0])-1 if out[0] else None,penetration=out[1],far=int(out[2]),squared_distance=out[3],coordinates=out[4:6])
args.output.write_text(json.dumps(dict(verified=False,description=__doc__,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),block_sha256=hashlib.sha256(block.encode()).hexdigest(),records=cases),indent=2)+'\n')
print(f'Retained {len(cases)} retained-candidate source cases')
