"""Probe the original INTERSECB_25 routine with moving triangles and quadrilaterals."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import tempfile

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("vendor",type=Path);p.add_argument("output",type=Path);args=p.parse_args()
source=args.vendor/"engine/source/interfaces/int25/i25dst3_22.F"
s=source.read_text()
start=s.index("      SUBROUTINE INTERSECB_25(")
end=s.index("\n      END",s.index("      RETURN",start))+len("\n      END")
original=s[start:end]
routine=original.replace('#include      "implicit_f.inc"',"""      IMPLICIT NONE
      REAL*8,PARAMETER::ZERO=0D0,ONE=1D0,EM20=1D-20,EM30=1D-30""").replace("      my_real","      REAL*8")
driver="""      PROGRAM PROBE
      IMPLICIT NONE
      REAL*8 X(3,5),O(3,5),P(3),Q(3),V(4),W(4),A(3),B(3),C(3)
      INTEGER I,J,TRI,N,I3,I4,IA,IB
      READ(*,*)TRI
      READ(*,*)X(:,1:4)
      READ(*,*)O(:,1:4)
      READ(*,*)P,Q
      I3=3;I4=4;N=4
      X(:,5)=.25D0*(X(:,1)+X(:,2)+X(:,3)+X(:,4))
      O(:,5)=.25D0*(O(:,1)+O(:,2)+O(:,3)+O(:,4))
      IF(TRI==1)THEN
        I4=3;N=1;X(:,5)=X(:,3);O(:,5)=O(:,3)
      ENDIF
      V=0;W=0
      DO I=1,N
        J=MOD(I,4)+1
        A=X(:,I)-X(:,5);B=X(:,J)-X(:,5)
        C(1)=A(2)*B(3)-A(3)*B(2)
        C(2)=A(3)*B(1)-A(1)*B(3)
        C(3)=A(1)*B(2)-A(2)*B(1)
        A=X(:,5)-P
        V(I)=C(1)*A(1)+C(2)*A(2)+C(3)*A(3)
        A=O(:,I)-O(:,5);B=O(:,J)-O(:,5)
        C(1)=A(2)*B(3)-A(3)*B(2)
        C(2)=A(3)*B(1)-A(1)*B(3)
        C(3)=A(1)*B(2)-A(2)*B(1)
        A=O(:,5)-Q
        W(I)=C(1)*A(1)+C(2)*A(2)+C(3)*A(3)
      ENDDO
      CALL INTERSECB_25(I3,I4,IA,IB,
     . V(1),V(2),V(3),V(4),W(1),W(2),W(3),W(4),
     . X(1,1),X(2,1),X(3,1),X(1,2),X(2,2),X(3,2),
     . X(1,3),X(2,3),X(3,3),X(1,4),X(2,4),X(3,4),
     . X(1,5),X(2,5),X(3,5),0D0,0D0,0D0,
     . O(1,1),O(1,2),O(1,3),O(1,4),O(1,5),
     . O(2,1),O(2,2),O(2,3),O(2,4),O(2,5),
     . O(3,1),O(3,2),O(3,3),O(3,4),O(3,5),
     . P(1),P(2),P(3),Q(1),Q(2),Q(3),
     . -1D-4,1.0001D0,-.025D0,1.025D0)
      WRITE(*,*)IA,IB
      END
"""
cases=[]
quad=[[0.,0.,0.],[2.,0.,0.],[2.,2.,0.],[0.,2.,0.]]
tria=[[0.,0.,0.],[2.,0.,0.],[0.,2.,0.],[0.,2.,0.]]
for triangle,nodes in [(False,quad),(True,tria)]:
    for xy in [[.5,.5],[1.,1.],[0.,0.],[2.,0.],[-.0001,.5],[-.001,.5],[-.049,.5],[-.051,.5],[3.,3.]]:
        for old,new in [(-1.,1.),(1.,-1.),(0.,1.),(1.,0.),(0.,0.),(-1.,-2.),(1e-22,-1e-22)]:
            cases.append(dict(triangle=triangle,current=nodes,previous=nodes,current_point=xy+[new],previous_point=xy+[old]))
rng=random.Random(251925)
for i in range(400):
    triangle=i%2==0
    nodes=tria if triangle else quad
    current=[[v+rng.uniform(-.5,.5) for v in p] for p in nodes]
    previous=[[v+rng.uniform(-1.,1.) for v in p] for p in current]
    if triangle:
        current[3]=current[2][:];previous[3]=previous[2][:]
    cases.append(dict(triangle=triangle,current=current,previous=previous,current_point=[rng.uniform(-1.,3.) for _ in range(3)],previous_point=[rng.uniform(-1.,3.) for _ in range(3)]))
# Collapsed geometry retains original denominator-floor behavior.
for triangle in [False, True]:
    cases.append(dict(triangle=triangle,current=[[0.]*3]*4,previous=[[0.]*3]*4,current_point=[1.,2.,3.],previous_point=[-1.,-2.,-3.]))
with tempfile.TemporaryDirectory(prefix="type25-intersection-") as tmp:
    root=Path(tmp);(root/"probe.f").write_text(driver+routine+"\n")
    subprocess.run(["gfortran","-ffixed-line-length-none",str(root/"probe.f"),"-o",str(root/"probe")],check=True)
    for row in cases:
        data=str(int(row["triangle"]))+"\n"
        for key in ["current","previous"]:
            data+=" ".join(str(v) for node in row[key] for v in node)+"\n"
        data+=" ".join(map(str,row["current_point"]+row["previous_point"]))+"\n"
        result=subprocess.run([str(root/"probe")],input=data,text=True,capture_output=True,check=True)
        row["expected"]=[bool(int(v)) for v in result.stdout.split()]
        assert len(row["expected"])==2
args.output.write_text(json.dumps(dict(verified=False,description=__doc__,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),routine_sha256=hashlib.sha256(original.encode()).hexdigest(),records=cases),indent=2)+"\n")
print(f"Retained {len(cases)} shell sweep cases")
