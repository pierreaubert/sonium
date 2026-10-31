"""Probe unmodified S4DEFO3 large-strain tetrahedral strain and rotation terms."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("vendor", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
source = args.vendor / "engine/source/elements/solid/solide4/s4defo3.F"
rotation_source = args.vendor / "engine/source/elements/solid/solide/srota3.F"
driver = """program probe
implicit none
real(8) :: g(4,3),v(4,3),d(9),s(3),w(3),dt1,sig(1,6),old(6)
common /probe_time/ dt1
g(:,1)=[-.5d0,.5d0,0d0,0d0]
g(:,2)=[-1d0/3d0,0d0,1d0/3d0,0d0]
g(:,3)=[-.25d0,0d0,0d0,.25d0]
read(*,*)dt1,v,sig
call s4defo3(g(1,1),g(2,1),g(3,1),g(4,1), &
 g(1,2),g(2,2),g(3,2),g(4,2),g(1,3),g(2,3),g(3,3),g(4,3), &
 v(1,1),v(2,1),v(3,1),v(4,1),v(1,2),v(2,2),v(3,2),v(4,2), &
 v(1,3),v(2,3),v(3,3),v(4,3),d(1),d(2),d(3),d(4),d(5),d(6), &
 d(7),d(8),d(9),s(1),s(2),s(3),w(1),w(2),w(3),1,2)
write(*,'(9ES25.16)')d(1),d(5),d(9),s,w
call srota3(sig,old(1),old(2),old(3),old(4),old(5),old(6),w(1),w(2),w(3),1,2,2)
write(*,'(6ES25.16)')sig
end program
"""
coords = [[0., 0., 0.], [2., 0., 0.], [0., 3., 0.], [0., 0., 4.]]
gradients = [[[0., 0., 0.]]*3, [[.2, .3, -.4], [.5, -.1, .7], [-.6, .8, .9]],
             [[0., -2., 1.], [2., 0., -3.], [-1., 3., 0.]],
             [[2., 0., 0.], [0., -1., 0.], [0., 0., 3.]]]
records = []
with tempfile.TemporaryDirectory(prefix="tet-kinematics-") as tmp:
    root = Path(tmp)
    (root / "implicit_f.inc").write_text("      IMPLICIT NONE\n      REAL*8, PARAMETER :: HALF=.5D0,TWO=2D0\n")
    (root / "mvsiz_p.inc").write_text("      INTEGER, PARAMETER :: MVSIZ=1\n")
    (root / "com08_c.inc").write_text("      REAL*8 DT1\n      COMMON /probe_time/ DT1\n")
    (root / "driver.f90").write_text(driver)
    subprocess.run(["gfortran", "-cpp", "-Dmy_real=real(kind=8)", "-ffixed-line-length-none",
                    "-ffree-line-length-none", "-I", str(root), str(source), str(rotation_source),
                    str(root / "driver.f90"), "-o", str(root / "probe")], check=True)
    for dt in [1e-2, 1e-4]:
        for gradient in gradients:
            velocity = [[sum(row[j]*p[j] for j in range(3))+[2.,-3.,4.][i]
                         for i,row in enumerate(gradient)] for p in coords]
            stress = [2.,-1.,.4,.3,-.2,.7]
            data = " ".join(map(str, [dt]+[v[d] for d in range(3) for v in velocity]+stress))+"\n"
            out = list(map(float, subprocess.run([str(root / "probe")], input=data,
                text=True, capture_output=True, check=True).stdout.split()))
            assert len(out) == 15
            records.append({"dt": dt, "velocity": velocity, "expected_strain_rate": out[:6],
                            "expected_rotation_increment": out[6:9], "stress": stress,
                            "expected_rotated_stress": out[9:]})
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps({"verified": False,
    "description": "Unmodified S4DEFO3 and SROTA3 ISMSTR=2 with declared constants and timestep common block; element-kinematics evidence only.",
    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "rotation_source_sha256": hashlib.sha256(rotation_source.read_bytes()).hexdigest(),
    "coords": coords, "records": records}, indent=2)+"\n")
print(f"Retained {len(records)} original tetrahedral kinematics probes")
