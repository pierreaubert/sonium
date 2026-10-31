"""Execute original quad projection and admission blocks; intersection results are inputs."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("vendor", type=Path)
p.add_argument("output", type=Path)
args = p.parse_args()
source = args.vendor / "engine/source/interfaces/int25/i25dst3_22.F"
s = source.read_text()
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
program = header + block + """
      WRITE(*,*)SUBTRIA,SUBTRIB
      WRITE(*,*)INGAPA,INGAPB
      WRITE(*,'(4ES25.16)')GAP21,GAP22,GAP23,GAP24
      END
"""
base = json.loads((args.output.parent / "quad_projection_reference.json").read_text())["records"]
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
for z in [.75, math.nextafter(.75, 0.), math.nextafter(.75, 1.), -.75, 0.]:
    cases.append(dict(configs[0], vertices=base[0]["vertices"], point=[1.,1.,z]))
with tempfile.TemporaryDirectory(prefix="type25-admission-") as tmp:
    root = Path(tmp)
    (root/"probe.f").write_text(program)
    subprocess.run(["gfortran","-ffixed-line-length-none",str(root/"probe.f"),"-o",str(root/"probe")],check=True)
    for row in cases:
        data = " ".join(str(row["vertices"][j][k]) for k in range(3) for j in range(4))+"\n"
        data += " ".join(map(str,row["point"]))+"\n"
        data += " ".join(map(str,row["nodal_gaps"]+[row[k] for k in ["secondary_gap","maximum_gap","minimum_radius","gap_increment"]]))+"\n"
        data += f'{int(row["shell"])} {int(row["positive_stiffness"])} {-1 if row["negative_contact_status"] else 0} {int(row["intersections"][0])} {int(row["intersections"][1])}\n'
        out = list(map(float,subprocess.run([str(root/"probe")],input=data,text=True,capture_output=True,check=True).stdout.split()))
        assert len(out)==14
        row["subtriangles"] = [int(v)-1 if v else None for v in out[:2]]
        row["in_gap"] = [[bool(v) for v in out[2:6]], [bool(v) for v in out[6:10]]]
        row["gap_squared"] = out[10:]
args.output.write_text(json.dumps(dict(verified=False,description=__doc__,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),block_sha256=hashlib.sha256(block.encode()).hexdigest(),records=cases),indent=2)+"\n")
print(f"Retained {len(cases)} quad admission cases")
