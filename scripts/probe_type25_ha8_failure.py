"""Compile pinned FAIL_JOHNSON and SMALLB3 for HA8 shared fading controls."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from probe_type25_ha8_operator import COMMIT


def probe(vendor, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    paths = ["engine/source/materials/fail/johnson_cook/fail_johnson.F",
             "engine/source/elements/solid/solide/smallb3.F"]
    caller = subprocess.check_output(["git", "-C", str(vendor), "show",
        f"{COMMIT}:engine/source/elements/solid/solide8z/s8zforc3.F"])
    assert b"OFFL(I)=MIN(OFFL(I),OFF(I))" in caller
    assert b"CALL S8ZDERIM3(\n     1   OFFL," in caller
    (scratch / "original_s8zforc3.F").write_bytes(caller)
    hashes = {}
    for path in paths:
        raw = subprocess.check_output(["git", "-C", str(vendor), "show", f"{COMMIT}:{path}"])
        hashes[path] = hashlib.sha256(raw).hexdigest()
        (scratch / Path(path).name).write_text("\n".join(
            line for line in raw.decode().splitlines() if not line.startswith("Copyright>")) + "\n")
    constants = """      REAL*8, PARAMETER :: ZERO=0D0,ONE=1D0,TWO=2D0,THREE=3D0,
     . HALF=.5D0,THIRD=1D0/3D0,EM20=1D-20,FOUR_OVER_5=.8D0
"""
    (scratch / "implicit_f.inc").write_text("      IMPLICIT NONE\n" + constants)
    # FAIL_JOHNSON includes param_c itself; SMALLB3 uses implicit_f constants.
    (scratch / "param_c.inc").write_text("")
    (scratch / "impl1_c.inc").write_text("      INTEGER, PARAMETER :: IMCONV=0\n")
    (scratch / "units_c.inc").write_text("      INTEGER, PARAMETER :: IOUT=6,ISTDO=6\n")
    for name in ["scr17_c.inc", "comlock.inc", "lockon.inc", "lockoff.inc"]:
        (scratch / name).write_text("")
    wrapper = """program oracle
implicit none
real(8) :: par(12),s(6,8),dep(8),rate(1),temp(1),u(1,1)
real(8) :: off(1),offg(1),offl(1),damage(8),td(8),pointoff(8),time
integer :: ids(1),i,j,k,ir,is,it
par=0;par(1)=.1d0;par(2)=.1d0;par(3)=-.1d0;par(6)=1d-20;par(8)=1
ids=1;u=0;rate=0;temp=0
do k=1,2
offg=1;damage=0;td=0
do j=1,18
read(*,*)s,dep,time
offl=offg
do ir=1,2
do is=1,2
do it=1,2
i=ir+((is-1)+(it-1)*2)*2
! Original S8ZFORC3 passes running OFFL to S8ZDERIM3, not GBUF%OFF.
off=offl
call fail_johnson(1,12,1,time,1d0,par,ids, &
 s(1:1,i),s(2:2,i),s(3:3,i),s(4:4,i),s(5:5,i),s(6:6,i), &
 dep(i:i),rate,temp,u,off,damage(i:i),td(i:i))
pointoff(i)=off(1)
offl=min(offl,off)
enddo
enddo
enddo
call smallb3(offg,offl,1,2)
write(*,'(*(ES26.17E3,1X))')damage,pointoff,td,offg
enddo
enddo
end program
"""
    (scratch / "wrapper.f90").write_text(wrapper)
    cases = []
    for name, first in [("first_point_rupture", 0), ("last_point_rupture", 7)]:
        cycles = []
        for cycle in range(18):
            stress = [[3., 0., 0., 0., 0., 0.], [0., 0., 0., 2., 0., 0.],
                      [-3., 0., 0., 0., 0., 0.]]
            increment = [.002 * (i + 1) for i in range(8)]
            increment[first] = .08
            cycles.append(dict(time=float(cycle), stress=[stress[i % 3] for i in range(8)],
                               plastic_increment=increment))
        cases.append(dict(name=name, cycles=cycles))
    data = "\n".join(" ".join(map(str, [*(v for s in c["stress"] for v in s),
                                        *c["plastic_increment"], c["time"]]))
                     for case in cases for c in case["cycles"]) + "\n"
    exe = scratch / "oracle"
    subprocess.run(["gfortran", "-O0", "-cpp", "-Dmy_real=real(kind=8)",
                    "-ffixed-line-length-none", "-ffree-line-length-none", "-fcheck=all",
                    "-I", str(scratch), *(str(scratch / Path(p).name) for p in paths),
                    str(scratch / "wrapper.f90"), "-o", str(exe)], check=True)
    rows = subprocess.run([str(exe)], input=data, text=True, capture_output=True, check=True).stdout.splitlines()
    assert len(rows) == 36
    for c, row in zip((c for case in cases for c in case["cycles"]), rows):
        values = list(map(float, row.split()))
        assert len(values) == 25
        c.update(damage=values[:8], point_activity=values[8:16], failure_time=values[16:24],
                 element_activity=values[24])
    output.write_text(json.dumps(dict(verified=False,
        stage="Original HA8 failure scheduling component; not full transient qualification",
        source_commit=COMMIT, source_sha256=hashes,
        caller_sha256=hashlib.sha256(caller).hexdigest(),point_visit_order=[0,4,2,6,1,5,3,7],
        wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(),
        executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(), cases=cases), indent=2) + "\n")
    print("36 original eight-point failure cycles retained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["vendor", "scratch", "output"]:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    probe(args.vendor, args.scratch, args.output)
