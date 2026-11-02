"""Probe original quadrilateral admission, penetration and boundary/cone filtering."""
import argparse
from contextlib import nullcontext
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("vendor", type=Path)
p.add_argument("output", type=Path)
p.add_argument("--cases",type=Path)
p.add_argument("--scratch",type=Path)
p.add_argument("--source-commit")
args = p.parse_args()
source = args.vendor / "engine/source/interfaces/int25/i25dst3_22.F"
raw = (subprocess.check_output(['git','-C',str(args.vendor),'show',
       f'{args.source_commit}:engine/source/interfaces/int25/i25dst3_22.F'])
       if args.source_commit else source.read_bytes())
s = raw.decode()
initial = s[s.index("      FARA(1:JLT,1:4)"):s.index("C      Search intersection")]
start = s.index("      DO I=1,JLT", s.index("           INTERSECTA(I)=INTERSECA", s.index("CALL INTERSECB_25")))
end = s.index("C     calculation of penetration", start)
block = initial + s[start:end]
# Full serial local-secondary path. The unused remote branch needs a pointer type.
header = """      PROGRAM PROBE
      IMPLICIT NONE
      TYPE REMOTE
        INTEGER,POINTER::P(:)
      END TYPE
      TYPE(REMOTE) ICONT_I_FI(1)
      INTEGER JLT,I,J,IT,IX3(1),IX4(1),FARA(1,4),FARB(1,4),
     . INGAPA(1,4),INGAPB(1,4),SUBTRIA(1),SUBTRIB(1),SUBTRIX(1),
     . INTERSECTA(1),INTERSECTB(1),IKEEP,N,NSN,NIN,CAND_N(1),
     . ICONT_I(1),ISHEL(1)
      LOGICAL ANY_TRIANGLE
      REAL*8,PARAMETER::ZERO=0D0,ONE=1D0,FOURTH=.25D0,
     . EM30=1D-30,EM20=1D-20,EM03=1D-3,EP20=1D20,ONEP03=1.03D0
      REAL*8 STIF(1),XX(1,5),YY(1,5),ZZ(1,5),XI(1),YI(1),ZI(1),
     . X0N(1,4),Y0N(1,4),Z0N(1,4),GAP_MM(1),GAP_NM(4,1),
     . XI0V(1),YI0V(1),ZI0V(1),XIJ(1,4),YIJ(1,4),ZIJ(1,4),
     . XN(1,4),YN(1,4),ZN(1,4),LB(1,4),LC(1,4),HLB(1,4),HLC(1,4),AL(1,4),
     . X12,Y12,Z12,LBP(1,4),LCP(1,4),DD(1,4),BB(1,4),
     . GAPS(1),GAPMXL(1),PENA(1,4),PENB(1,4),LD,
     . SX1,SY1,SZ1,SX2,SY2,SZ2,SX3,SY3,SZ3,SX4,SY4,SZ4,NN,AAA,
     . LAP,LAP1,LAP2,LAP3,LAP4,HLA,XP,YP,ZP,DX,DY,DZ,GAP,
     . GAP21,GAP22,GAP23,GAP24,DRAD,DGAPLOAD,DMIN,LBX,LCX,LAX,LX
      JLT=1;IX3=3;IX4=4;NSN=1;NIN=1;CAND_N=1
      INGAPA=0;INGAPB=0
      READ(*,*)XX(1,1:4),YY(1,1:4),ZZ(1,1:4)
      READ(*,*)XI,YI,ZI
      READ(*,*)GAP_NM,GAPS,GAPMXL,DRAD,DGAPLOAD
      READ(*,*)ISHEL,STIF,ICONT_I,INTERSECTA,INTERSECTB
      XX(1,5)=FOURTH*(XX(1,1)+XX(1,2)+XX(1,3)+XX(1,4))
      YY(1,5)=FOURTH*(YY(1,1)+YY(1,2)+YY(1,3)+YY(1,4))
      ZZ(1,5)=FOURTH*(ZZ(1,1)+ZZ(1,2)+ZZ(1,3)+ZZ(1,4))
"""

# Keep the original quad branch; omit only the unexecuted triangle branch.
impact_blocks = []
cursor = s.index("C     calculation of penetration")
for side in ["A", "B"]:
    begin = s.index("      DO I =1,JLT", cursor)
    finish = s.index("C     Check vs bissectors", begin)
    penetration = s[begin:finish]
    begin = s.index("      DO I =1,JLT", finish)
    finish = s.index("        ELSE\n          IB1=", begin)
    boundary = s[begin:finish] + "        ENDIF\n"
    tail = s.index(f"       IF(FAR{side}(I,IT)==2", finish)
    tail_end = s.index("      ENDDO", tail) + len("      ENDDO")
    boundary += s[tail:tail_end] + "\n"
    impact_blocks.extend([penetration, boundary])
    cursor = tail_end
block += "".join(impact_blocks)
block = "\n".join(line for line in block.splitlines() if not line.startswith("#include"))+"\n"
header = header.replace("      LOGICAL ANY_TRIANGLE", """      INTEGER I1,I2,ITRIA(2,4),ICONT_R(1),ETYP(1),IB1,IB2,IBX,IX,
     . IBOUNDA(4,1),IBOUNDB(4,1),MVOISA(1,4),MVOISB(1,4),K
      REAL*4 VTX_BISECTOR(3,2,8)
      REAL*8 NAX(1,4),NAY(1,4),NAZ(1,4),NBX(1,4),NBY(1,4),NBZ(1,4),
     . XH,YH,ZH,P1,P2,VX,VY,VZ,PN,PX,PY,PZ,PP,LL,TOLE,
     . SIDA(1,4),SIDB(1,4)
      REAL*8,PARAMETER::EPS02=1D-6,ZEP01=.01D0
      LOGICAL SHELL_CONTACT,ANY_TRIANGLE""")
header = header.replace("      JLT=1", "      DATA ITRIA/1,2,2,3,3,4,4,1/\n      JLT=1")
header += """      ETYP=ISHEL
      READ(*,*)ICONT_R,MVOISA,MVOISB,IBOUNDA,IBOUNDB
      READ(*,*)NAX,NAY,NAZ,NBX,NBY,NBZ
      READ(*,*)VTX_BISECTOR
"""
program = header + block + """
      DO K=1,2
        IF(K==1)THEN
          IT=SUBTRIA(1)
          IF(IT==0)THEN
            WRITE(*,*)0,0D0,0
          ELSE
            WRITE(*,*)IT,PENA(1,IT),FARA(1,IT)
          ENDIF
        ELSE
          IT=SUBTRIB(1)
          IF(IT==0)THEN
            WRITE(*,*)0,0D0,0
          ELSE
            WRITE(*,*)IT,PENB(1,IT),FARB(1,IT)
          ENDIF
        ENDIF
      ENDDO
      END
"""
base = [] if args.cases else json.loads((args.output.parent / "quad_projection_reference.json").read_text())["records"]
configs = [
    dict(nodal_gaps=[.75]*4, secondary_gap=0., maximum_gap=10., minimum_radius=0., gap_increment=0.,
         shell=True, positive_stiffness=True, negative_contact_status=False, intersections=[False, False]),
]
for shell, status, intersections in itertools.product([False, True], [False, True], [[False, False], [True, False], [False, True], [True, True]]):
    if not shell and intersections[1]:
        continue
    configs.append(dict(configs[0], shell=shell, negative_contact_status=status, intersections=intersections))
configs += [
    dict(configs[0], nodal_gaps=[.1,.2,.3,.4], secondary_gap=.15, maximum_gap=.3),
    dict(configs[0], nodal_gaps=[.1,.2,.3,.4], secondary_gap=.15, maximum_gap=.3, gap_increment=-.5, minimum_radius=.125),
    dict(configs[0], maximum_gap=.01, minimum_radius=.2, gap_increment=.05),
    dict(configs[0], positive_stiffness=False, intersections=[True,True]),
]
# All geometry cases plus an admission/status matrix on representative planar/warped cases.
cases = [dict(configs[0], vertices=row["vertices"], point=row["point"]) for row in base]
for row in base[::19]:
    cases.extend(dict(c, vertices=row["vertices"], point=row["point"]) for c in configs[1:])
# Exact search-radius boundary and adjacent representable offsets.
import math
for z in ([.75, math.nextafter(.75, 0.), math.nextafter(.75, 1.), -.75, 0.] if base else []):
    cases.append(dict(configs[0], vertices=base[0]["vertices"], point=[1.,1.,z]))

import copy
original_cases = cases[:]
for row in cases:
    row["repeated_intersection"] = False
    row["boundaries"] = [
        dict(neighbors=[True]*4,normals=[[0.,0.,1.]]*4,corners=[None]*4),
        dict(neighbors=[True]*4,normals=[[0.,0.,-1.]]*4,corners=[None]*4),
    ]
for base_row in original_cases[::7]:
    for pattern in range(8):
        row = copy.deepcopy(base_row)
        if pattern == 0:
            for b in row["boundaries"]: b["neighbors"]=[False]*4
        elif pattern == 1:
            for b in row["boundaries"]: b["normals"]=[[0.,0.,0.]]*4
        elif pattern == 2:
            for b in row["boundaries"]: b["normals"]=[[1.,0.,0.]]*4
        elif pattern == 3:
            for b in row["boundaries"]: b["corners"][0]=[[-1.,0.,0.],[0.,-1.,0.]]
        elif pattern == 4:
            for b in row["boundaries"]: b["corners"][1]=[[0.,0.,0.]]*2
        elif pattern == 5:
            for b in row["boundaries"]: b["corners"]=[[[.123456789,.987654321,0.],[.234567891,.876543219,0.]]]*4
        elif pattern == 6:
            row["repeated_intersection"]=True
        else:
            row["gap_increment"]=-.5
            row["minimum_radius"]=.125
        cases.append(row)
if args.cases:
    cases=json.loads(args.cases.read_text())['records']
if args.scratch:
    args.scratch=args.scratch.resolve();args.scratch.mkdir(parents=True,exist_ok=False)
context=nullcontext(str(args.scratch)) if args.scratch else tempfile.TemporaryDirectory(prefix="type25-impact-")
with context as tmp:
    root = Path(tmp)
    (root/"probe.f").write_text(program)
    subprocess.run(["gfortran","-ffixed-line-length-none",str(root/"probe.f"),"-o",str(root/"probe")],check=True)
    for row in cases:
        data = " ".join(str(row["vertices"][j][k]) for k in range(3) for j in range(4))+"\n"
        data += " ".join(map(str,row["point"]))+"\n"
        data += " ".join(map(str,row["nodal_gaps"]+[row[k] for k in ["secondary_gap","maximum_gap","minimum_radius","gap_increment"]]))+"\n"
        data += f'{int(row["shell"])} {int(row["positive_stiffness"])} {-1 if row["negative_contact_status"] else 0} {int(row["intersections"][0])} {int(row["intersections"][1])}\n'
        boundaries=row["boundaries"]
        flags=[int(row["repeated_intersection"])]
        flags += [int(v) for b in boundaries for v in b["neighbors"]]
        flags += [side*4+i+1 if n is not None else 0 for side,b in enumerate(boundaries) for i,n in enumerate(b["corners"])]
        data += " ".join(map(str,flags))+"\n"
        data += " ".join(str(b["normals"][i][k]) for b in boundaries for k in range(3) for i in range(4))+"\n"
        data += " ".join(str(v) for b in boundaries for n in b["corners"] for normal in (n if n is not None else [[0.,0.,0.]]*2) for v in normal)+"\n"
        out = list(map(float,subprocess.run([str(root/"probe")],input=data,text=True,capture_output=True,check=True).stdout.split()))
        assert len(out)==6
        row["subtriangles"] = [int(out[k])-1 if out[k] else None for k in [0,3]]
        row["penetration"] = [out[1],out[4]]
        row["far"] = [int(out[2]),int(out[5])]
args.output.write_text(json.dumps(dict(verified=False,description=__doc__,source_sha256=hashlib.sha256(raw).hexdigest(),block_sha256=hashlib.sha256(block.encode()).hexdigest(),records=cases),indent=2)+"\n")
print(f"Retained {len(cases)} quad new-impact cases")
