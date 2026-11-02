"""Check the original frictionless moving-wall external-work convention.

Compile the unmodified RGWALP impulse/work block for controlled velocities
and accelerations. This validates a reporting term, not physical wall work.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def probe(root):
    path = root / "engine/source/constraints/general/rwall/rgwalp.F"
    raw = path.read_bytes()
    text = raw.decode()
    start = text.index("       DVT=DV+DA*DT12-DP0DT", text.index("      ELSE\n       DO 60"))
    stop = text.index("       WEWE2 =", start)
    block = text[start:stop]
    driver = """      PROGRAM WALL_WORK
      IMPLICIT NONE
      INTEGER N,I,J,K,N1,N2,N3
      DOUBLE PRECISION DV,DA,DVT,DT12,DP0DT,FNXN,FNYN,FNZN,
     . RWL(3),MS(1),WEIGHT_MD(1),FACT,V(3),VXW,VYW,VZW,TFXTN
      N=1
      N1=1
      N2=2
      N3=3
      MS=2D0
      WEIGHT_MD=1D0
      RWL(1)=.6D0
      RWL(2)=.8D0
      RWL(3)=0D0
      VXW=10D0
      VYW=10D0
      VZW=0D0
      DT12=.001D0
      FACT=1D0/DT12
      DO I=-1,1
      DO J=-1,1
      DO K=0,1
        DV=2D0*I
        DA=3D0*J
        DP0DT=.25D0*K
        V(1)=VXW+DV*RWL(1)
        V(2)=VYW+DV*RWL(2)
        V(3)=VZW
        TFXTN=0D0
""" + block + """        WRITE(*,'(4ES26.17E3)') DV,DA,DP0DT,
     .     .5D0*DT12*TFXTN
      ENDDO
      ENDDO
      ENDDO
      END
"""
    with tempfile.TemporaryDirectory(prefix="wall-work-") as tmp:
        work = Path(tmp)
        (work / "probe.F").write_text(driver)
        subprocess.run(["gfortran", "-O3", "-ffp-contract=off",
                        "-ffixed-line-length-none", str(work / "probe.F"),
                        "-o", str(work / "probe")], check=True, capture_output=True)
        output = subprocess.check_output([str(work / "probe")], text=True)
    records = []
    for line in output.splitlines():
        old, acceleration, recovery, reported = map(float, line.split())
        native = -.5*2.*old*(old+acceleration*.001-recovery)
        if abs(native-reported) > 1e-13*(1.+abs(reported)):
            raise ValueError("Native collision work differs from compiled RGWALP block")
        records.append(dict(old_relative_velocity=old, acceleration=acceleration,
                            gap_recovery_velocity=recovery,
                            source_reported_work=reported, native_reported_work=native))
    return dict(case="INTERF/INT_7/small_boule", verified=False,
                physical_work_certified=False, source_sha256=hashlib.sha256(raw).hexdigest(),
                source_block=block, driver=driver, controls=records,
                interpretation="At constant timestep RGWALP reports -.5*m*old_relative_normal_velocity*normal_velocity_correction. Force-only projection at zero old relative velocity contributes zero to this convention, despite changing predicted kinetic energy.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vendor", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = probe(args.vendor.resolve())
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(f"{len(result['controls'])} compiled moving-wall work controls passed")
