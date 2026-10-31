"""Probe full original TYPE25 triangle force geometry and shell boundary correction."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__);p.add_argument('vendor',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
source=a.vendor/'engine/source/interfaces/int25/i25dst3_3.F';s=source.read_text()
start=s.index('      DO I=1,JLT',s.index('      EPSEG ='))
end=s.index('C cas general',start)
prefix=s[start:end]
start=s.index('      DO I=1,JLT',end);end=s.index('      NBORD = 0',start)
general=s[start:end]
weights='''          H1(I)=LB(I)
          H2(I)=LC(I)
          H3(I)=LA(I)
          H4(I)=ZERO
'''
start=s.index('      NBORD = 0');end=s.index('      IF(ISHARP==3)THEN',start)
selection=s[start:end]
start=s.index('      IF(ISHARP==3)THEN');end=s.index('C      calculate pene and hi',start);correction=s[start:end]
program='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER I,JLT,IT,I1,I2,ITRIA(2,4),SUBTRIA(1),IX3(1),IX4(1),ETYP(1),MVOISN(1,4)
      INTEGER IB1,IB2,IB3,IBX,IX,IY,IZ,NBORD,KBORD(1),IBOUND(4,1),ISHARP,K
      REAL*4 VTX_BISECTOR(3,2,4)
      REAL*8 XH(1),YH(1),ZH(1),NNE(1),P1,P2,VX,VY,VZ,PN,GAPM,XC,YC,ZC,DC,NNE1,NNE2,NNE4,AX,BX,CX
      LOGICAL SHELL_CONTACT
      REAL*8,PARAMETER::ZERO=0D0,ONE=1D0,TWO=2D0,FOURTH=.25D0,
     . EM30=1D-30,EM20=1D-20,EM04=1D-4,EM03=1D-3,EPSEG=.025D0
      REAL*8 XX(1,5),YY(1,5),ZZ(1,5),X0N(1,4),Y0N(1,4),Z0N(1,4),
     . GAP_NM(4,1),GAP_MM(1),NX(1),NY(1),NZ(1),NN,LA(1),LB(1),LC(1),
     . GAPV(1),GAPS(1),GAPMXL(1),BB(1),XI(1),YI(1),ZI(1),XP(1),YP(1),ZP(1),
     . N1(1),N2(1),N3(1),NN1(1),NN2(1),NN3(1),NNX(1,5),NNY(1,5),NNZ(1,5),
     . DD,PENE(1),DIST(1),NNI,NI2,AAA,S,H0,H1(1),H2(1),H3(1),H4(1)
      DATA ITRIA/1,2,2,3,3,4,4,1/
      JLT=1;I=1;IX3=3;IX4=3;NNX=0;NNY=0;NNZ=0
      READ(*,*)SUBTRIA,ETYP,MVOISN
      READ(*,*)XX(1,1:4),YY(1,1:4),ZZ(1,1:4)
      READ(*,*)XI,YI,ZI,LB,LC,GAP_NM,GAPS,GAPMXL
      READ(*,*)NNX(1,SUBTRIA(1)),NNY(1,SUBTRIA(1)),NNZ(1,SUBTRIA(1))
      READ(*,*)ISHARP,IBOUND
      READ(*,*)VTX_BISECTOR
      XX(1,5)=FOURTH*(XX(1,1)+XX(1,2)+XX(1,3)+XX(1,4))
      YY(1,5)=FOURTH*(YY(1,1)+YY(1,2)+YY(1,3)+YY(1,4))
      ZZ(1,5)=FOURTH*(ZZ(1,1)+ZZ(1,2)+ZZ(1,3)+ZZ(1,4))
''' + '''      XX(1,5)=XX(1,3);YY(1,5)=YY(1,3);ZZ(1,5)=ZZ(1,3)
      NNX(1,:)=NNX(1,1);NNY(1,:)=NNY(1,1);NNZ(1,:)=NNZ(1,1)
''' +prefix+general+selection+correction+'      I=1;IT=SUBTRIA(1)\n'+weights+'''      WRITE(*,'(14ES25.16)')N1,N2,N3,PENE,DIST,GAPV,H1,H2,H3,H4,NX,NY,NZ,BB
      END
'''
records=[]
quads=[[[0.,0.,0.],[2.,0.,0.],[2.,2.,0.],[0.,2.,0.]],[[0.,0.,0.],[2.,0.,.2],[2.,2.,.6],[0.,2.,-.1]]]
for vertices,it,coords,z,neighbor in itertools.product(quads,range(4),[[.3,.3],[.49,.5],[.5,.5]],[-.2,.0005,.1],[False,True]):
    center=[.25*sum(v[k] for v in vertices) for k in range(3)];b,c=coords;aa=1-b-c
    point=[aa*center[k]+b*vertices[it][k]+c*vertices[(it+1)%4][k] for k in range(3)];point[2]+=z
    records.append(dict(vertices=vertices,subtriangle=it,secondary=point,coordinates=coords,nodal_gaps=[.1,.2,.3,.4],secondary_gap=.15,maximum_gap=.4,shell=True,neighbor=neighbor,bisector=[3.,1.,.1]))
# Include zero bisector, degenerate normal, zero-gap solid and original .75 shell gap.
for shell,sgap,bisector in itertools.product([False,True],[0.,.75],[[0.,0.,0.],[0.,0.,1.]]):
    records.append(dict(vertices=quads[0],subtriangle=0,secondary=[1.,0.,-.2],coordinates=[.5,.5],nodal_gaps=[.75]*4,secondary_gap=sgap,maximum_gap=2.,shell=shell,neighbor=False,bisector=bisector))
records.append(dict(vertices=[[0.,0.,0.]]*4,subtriangle=0,secondary=[0.,0.,0.],coordinates=[.3,.3],nodal_gaps=[.75]*4,secondary_gap=0.,maximum_gap=1.,shell=True,neighbor=False,bisector=[0.,0.,0.]))
import copy
for row in records:
    row.update(shape=1,corners=[None]*4)
for source_row,shape,pattern in itertools.product(list(records)[:18],[1,2,3],range(6)):
    row=copy.deepcopy(source_row);row['shape']=shape;row['neighbor']=True
    i=row['subtriangle'];j=(i+1)%4
    normal=[[-1.,0.,0.],[0.,-1.,0.]]
    if pattern==0:row['corners'][i]=normal
    elif pattern==1:row['corners'][j]=normal
    elif pattern==2:row['corners'][i]=row['corners'][j]=normal
    elif pattern==3:row['corners'][i]=[[0.,0.,0.]]*2
    elif pattern==4:row['corners'][i]=[[.6,.8,0.],[-.6,-.8,0.]]
    else:row['corners'][i]=[[.123456789,.987654321,0.],[.234567891,.876543219,0.]]
    records.append(row)
# Triangles use selected subtriangle one and repeated node three.
records=[row for row in records if row['label']!='degenerate'] if records and 'label' in records[0] else records
records=[row for row in records if len({tuple(v) for v in row['vertices']})>=3]
for row in records:
    row['vertices'][3]=row['vertices'][2][:]
    row['nodal_gaps'][3]=row['nodal_gaps'][2]
    row['subtriangle']=0
    row['neighbors']=[row['neighbor']]*3
for original in list(records)[:12]:
    for neighbors in [[False,True,True],[True,False,True],[True,True,False]]:
        row=copy.deepcopy(original);row['neighbors']=neighbors;records.append(row)
with tempfile.TemporaryDirectory(prefix='type25-quad-geometry-') as tmp:
    root=Path(tmp);(root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    for row in records:
        lines=[[1,int(row['shell'])]+[int(row['neighbors'][0]),int(row['neighbors'][1]),0,int(row['neighbors'][2])],[row['vertices'][j][k] for k in range(3) for j in range(4)],row['secondary']+row['coordinates']+row['nodal_gaps']+[row['secondary_gap'],row['maximum_gap']],row['bisector']]
        lines += [[row['shape']]+[i+1 if n is not None else 0 for i,n in enumerate(row['corners'])],[v for n in row['corners'] for side in (n if n is not None else [[0.,0.,0.]]*2) for v in side]]
        out=list(map(float,subprocess.run([str(root/'probe')],input='\n'.join(' '.join(map(str,l)) for l in lines)+'\n',text=True,capture_output=True,check=True).stdout.split()))
        assert len(out)==14;row['expected']=dict(normal=out[:3],penetration=out[3],distance=out[4],gap=out[5],weights=out[6:10],face_normal=out[10:13],plane_depth=out[13])
a.output.write_text(json.dumps(dict(verified=False,description=__doc__,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),block_sha256=[hashlib.sha256(b.encode()).hexdigest() for b in [prefix,general,selection,correction,weights]],records=records),indent=2)+'\n')
print(f'Retained {len(records)} triangle boundary source cases')
