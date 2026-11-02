"""Compile pinned LAW19 and exercise complete reference-offset loading histories."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess

COMMIT = "33e685176cccf0c539a3ce07aa2096985a284e2a"


def probe(vendor, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    paths = ["starter/source/materials/mat/mat019/hm_read_mat19.F",
             "engine/source/materials/mat/mat019/sigeps19c.F"]
    originals = [subprocess.check_output(["git", "-C", str(vendor), "show", f"{COMMIT}:{p}"])
                 for p in paths]
    starter, engine = [s.decode() for s in originals]
    coefficients = starter[starter.index("      N21    ="):starter.index("C-----------------------------------------------------", starter.index("      N21    ="))]
    body = engine[engine.index("      ISENS = IPARAM(1)"):engine.index("      RETURN")]
    wrapper = """      PROGRAM FABRIC19
      IMPLICIT NONE
      TYPE SENSOR_STR_
        DOUBLE PRECISION TSTART
      END TYPE
      TYPE(SENSOR_STR_) SENSOR_TAB(1)
      INTEGER NEL,I,ISENS,NPTTOT,IPARAM(1),STATUS,NSTEP,J
      PARAMETER(NEL=1,NPTTOT=1)
      LOGICAL FLAG_ZCFAC
      DOUBLE PRECISION UPARAM(15),ZCFAC(1,2),SHF(1),SSP(1)
      DOUBLE PRECISION EPSXX(1),EPSYY(1),EPSXY(1),EPSYZ(1),EPSZX(1)
      DOUBLE PRECISION SIGOXX(1),SIGOYY(1),SIGOXY(1),SIGOYZ(1),SIGOZX(1)
      DOUBLE PRECISION SIGNXX(1),SIGNYY(1),SIGNXY(1),SIGNYZ(1),SIGNZX(1)
      DOUBLE PRECISION SIGI(1,3),ET(1),E11,E22,NU12,NU21,N12,N21
      DOUBLE PRECISION G12,G23,G31,A11,A12,A22,RCOMP,S,D,P1,P2,R,BETA
      DOUBLE PRECISION ZEROSTRESS,TSTART,DSIG,TT,DETC,C1,RHO0
      DOUBLE PRECISION ONE,ZERO,HALF,SPEED
      ONE=1D0
      ZERO=0D0
      HALF=0.5D0
      FLAG_ZCFAC=.TRUE.
      DO
        READ(*,*,IOSTAT=STATUS)E11,E22,N12,G12,G23,G31,RHO0,
     .    RCOMP,ZEROSTRESS,IPARAM,SENSOR_TAB(1)%TSTART,SHF,NSTEP
        IF(STATUS<0)EXIT
        IF(STATUS/=0)STOP 1
""" + coefficients.replace("      SSP =", "      SPEED =") + """      IF(RCOMP==ZERO)RCOMP=ONE
      RCOMP=MAX(RCOMP,1D-3)
      UPARAM=(/E11,E22,N12,N21,G12,G23,G31,RCOMP,SPEED,
     . A11,A22,A12,ZERO,ZEROSTRESS,ZERO/)
      SIGI=ZERO
      SIGOXX=ZERO
      SIGOYY=ZERO
      SIGOXY=ZERO
      SIGOYZ=ZERO
      SIGOZX=ZERO
      DO J=1,NSTEP
        READ(*,*)TT,EPSXX,EPSYY,EPSXY,EPSYZ,EPSZX
        ZCFAC(1,1)=ZERO
        ZCFAC(1,2)=ONE
""" + body + """      WRITE(*,'(11ES26.17E3)')SIGNXX,SIGNYY,SIGNXY,SIGNYZ,
     . SIGNZX,SIGI,ET,SSP,ZCFAC(1,1)
      SIGOXX=SIGNXX
      SIGOYY=SIGNYY
      SIGOXY=SIGNXY
      SIGOYZ=SIGNYZ
      SIGOZX=SIGNZX
      ENDDO
      ENDDO
      END
"""
    flags = ["-O0", "-ffp-contract=off", "-ffixed-line-length-none", "-fcheck=all"]
    source = scratch / "oracle.F"
    source.write_text(wrapper)
    exe = scratch / "oracle"
    subprocess.run(["gfortran", *flags, str(source), "-o", str(exe)], check=True)
    materials = [([.38, .38], .35, [.14] * 3, 8e-7),
                 ([120., 80.], .2, [35., 28., 40.], 1.2),
                 ([80., 120.], -.15, [25., 30., 20.], .8)]
    paths_of_strain = [
        [[.02, .01, .004, .001, -.002], [.03, .02, .006, .003, -.004],
         [.025, .015, .005, .002, -.003], [.01, .005, .002, 0., 0.], [0.] * 5,
         [-.02, -.01, -.004, -.001, .002], [.02, .01, .004, .001, -.002]],
        [[-.02, -.01, -.004, -.001, .002], [-.03, -.02, -.006, -.003, .004],
         [-.025, -.015, -.005, -.002, .003], [-.01, -.005, -.002, 0., 0.], [0.] * 5,
         [.02, .01, .004, .001, -.002], [-.02, -.01, -.004, -.001, .002]],
        [[.02, -.03, .04, -.01, .02], [.03, -.02, -.04, .02, -.01],
         [-.02, .03, .04, .01, -.02], [-.03, .02, -.04, -.02, .01], [0.] * 5,
         [.02, -.02, .01, .01, .01], [-.02, .02, -.01, -.01, -.01]],
        [[0.] * 5, [0., 0., .04, .01, -.02], [0., 0., -.04, -.01, .02],
         [.01, .01, 0., .01, .01], [-.01, -.01, 0., -.01, -.01],
         [0.] * 5, [0., 0., .01, 0., 0.]],
    ]
    scenarios, lines = [], []
    for material, ratio, zero, sensor, shear_factor, strains in itertools.product(
            materials, [0., .0001, .01, 1.], [0., .25, 1.], [False, True], [0., 5/6], paths_of_strain):
        young, poisson, shear, density = material
        start = .3 if sensor else 0.
        times = [start - .1, start, start + .1, start + .2, start + .3, start + .4, start + .5]
        inputs = [*young, poisson, *shear, density, ratio, zero, int(sensor), start, shear_factor, len(strains)]
        lines.append(" ".join(format(v, ".17g") for v in inputs))
        steps = []
        for time, strain in zip(times, strains, strict=True):
            lines.append(" ".join(format(v, ".17g") for v in [time, *strain]))
            steps.append(dict(time=time, strain=strain))
        scenarios.append(dict(young=young, poisson12=poisson, shear=shear, density=density,
                              compression_ratio=ratio, zero_stress=zero, reference_start=start,
                              sensor=sensor, shear_factor=shear_factor, steps=steps))
    inputs = "\n".join(lines) + "\n"
    (scratch / "inputs.txt").write_text(inputs)
    results = subprocess.check_output([str(exe)], input=inputs, text=True)
    (scratch / "output.txt").write_text(results)
    rows = results.splitlines()
    count = sum(len(s["steps"]) for s in scenarios)
    if len(rows) != count:
        raise ValueError("Incomplete LAW19 histories")
    values = iter(rows)
    for scenario in scenarios:
        for step in scenario["steps"]:
            row = list(map(float, next(values).split()))
            if len(row) != 11 or row[8] != row[10]:
                raise ValueError("Incomplete material or QEPH response")
            step.update(stress=row[:5], reference_stress=row[5:8], compression_factor=row[8], sound_speed=row[9])
    result = dict(scope="LAW19 material and reference-offset lifecycle only; no full LEAK bag qualification.",
                  commit=COMMIT, sources=[dict(path=p, sha256=hashlib.sha256(s).hexdigest())
                                          for p, s in zip(paths, originals, strict=True)],
                  compiler_flags=flags, compiler=subprocess.check_output(["gfortran", "--version"], text=True).splitlines()[0],
                  wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(),
                  executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                  scenarios=scenarios, steps=count)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{count} source LAW19 updates across {len(scenarios)} loading histories retained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vendor", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    probe(args.vendor, args.scratch, args.output)
