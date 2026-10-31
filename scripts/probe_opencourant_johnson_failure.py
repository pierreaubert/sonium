"""Run unmodified FAIL_JOHNSON for the original TYPE25 material and fade cycles."""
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
source = args.vendor / "engine/source/materials/fail/johnson_cook/fail_johnson.F"
driver = """program probe
implicit none
real(8) :: par(12),s(6),dep,rate,temp,u(1,1),off(1),damage(1),td(1),time
integer :: ids(1),i
par=0;par(1)=.1d0;par(2)=.1d0;par(3)=-.1d0;par(6)=1d-20;par(8)=1
ids=1;u=0;off=1;damage=0;td=0
do i=1,16
read(*,*)s,dep,rate,temp,time
call fail_johnson(1,12,1,time,1d0,par,ids,s(1:1),s(2:2),s(3:3),s(4:4),s(5:5),s(6:6), &
 dep,rate,temp,u,off,damage,td)
write(*,'(3ES25.16)')damage,off,td
enddo
end program
"""
inputs = []
for cycle in range(16):
    # Mixed tension, shear and compression accumulate before the rupture cycle.
    stress = ([3., 0., 0., 0., 0., 0.], [0., 0., 0., 2., 0., 0.],
              [-3., 0., 0., 0., 0., 0.])[cycle % 3]
    inputs.append({"stress": stress, "plastic_increment": .06 if cycle < 4 else 0.,
                   "rate": 0., "temperature": 0., "time": float(cycle)})
with tempfile.TemporaryDirectory(prefix="johnson-failure-") as tmp:
    root = Path(tmp)
    (root / "implicit_f.inc").write_text("      IMPLICIT NONE\n")
    (root / "param_c.inc").write_text("""      REAL*8, PARAMETER :: ZERO=0D0,ONE=1D0,THREE=3D0,
     . HALF=.5D0,THIRD=1D0/3D0,EM20=1D-20,FOUR_OVER_5=.8D0
""")
    (root / "impl1_c.inc").write_text("      INTEGER, PARAMETER :: IMCONV=0\n")
    (root / "units_c.inc").write_text("      INTEGER, PARAMETER :: IOUT=6,ISTDO=6\n")
    for include in ["scr17_c.inc", "comlock.inc", "lockon.inc", "lockoff.inc"]:
        (root / include).write_text("")
    (root / "driver.f90").write_text(driver)
    subprocess.run(["gfortran", "-cpp", "-Dmy_real=real(kind=8)", "-ffixed-line-length-none",
                    "-ffree-line-length-none", "-I", str(root), str(source),
                    str(root / "driver.f90"), "-o", str(root / "probe")], check=True)
    data = "\n".join(" ".join(map(str, [*r["stress"], r["plastic_increment"],
                        r["rate"], r["temperature"], r["time"]])) for r in inputs) + "\n"
    output = subprocess.run([str(root / "probe")], input=data, text=True,
                            capture_output=True, check=True).stdout.splitlines()
    assert len(output) == len(inputs)
    for row, line in zip(inputs, output):
        row["expected_damage"], row["expected_activity"], row["expected_failure_time"] = map(float, line.split())
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps({"verified": False,
    "description": "Unmodified FAIL_JOHNSON; declarations/logging environment stubbed; material-point evidence only.",
    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "records": inputs}, indent=2) + "\n")
print(f"Retained {len(inputs)} original TYPE25 failure cycles")
