"""Compile the pinned TYPE7 closing-time and deletion-threshold source blocks."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess

COMMIT = "33e685176cccf0c539a3ce07aa2096985a284e2a"


def probe(vendor, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    path = "engine/source/interfaces/int07/i7for3.F"
    raw = subprocess.check_output(["git", "-C", str(vendor), "show", f"{COMMIT}:{path}"])
    source = raw.decode()
    begin = source.index("        IF (DTMINI>ZERO) THEN")
    end = source.index("        IF(DTI<=DTM)THEN", begin)
    threshold = source[begin:end]
    begin = source.index("            DIST =GAPV(I)-PENE(I)", end)
    end = source.index("#include", begin)
    criterion = source[begin:end]
    assert criterion.rstrip().endswith("IF(DTI2<=DTM)THEN")
    wrapper = """      PROGRAM ORACLE
      IMPLICIT NONE
      INTEGER I,IDTM,IDTMIN(10),STATUS,REMOVE
      DOUBLE PRECISION DTMINI,DTMIN1(10),DTM,ZERO,HALF,EM30
      DOUBLE PRECISION DIST,DTI2,GAPV(1),PENE(1),VN(1)
      ZERO=0D0
      HALF=.5D0
      EM30=1D-30
      I=1
      IDTMIN=2
      DO
      READ(*,*,IOSTAT=STATUS)GAPV,PENE,VN,DTMINI,DTMIN1(10)
      IF(STATUS<0)EXIT
      IF(STATUS/=0)STOP 1
      REMOVE=0
""" + threshold + criterion + """              REMOVE=1
            ENDIF
      WRITE(*,'(ES26.17E3,1X,I2,1X,I2)')DTI2,REMOVE,IDTM
      ENDDO
      END
"""
    path = scratch / "oracle.F"
    path.write_text(wrapper)
    exe = scratch / "oracle"
    flags = ["-O0", "-ffp-contract=off", "-ffixed-line-length-none", "-fcheck=all"]
    subprocess.run(["gfortran", *flags, str(path), "-o", str(exe)], check=True)
    inputs = [dict(gap=gap, overlap=gap * ratio, normal_velocity=velocity,
                   interface_minimum=minimum, global_minimum=6e-5)
              for gap, ratio, velocity, minimum in itertools.product(
                  [.1, .1464462770740, 1.], [.01, .5, .9],
                  [-1000., -10., 0., 10.], [0., .0002])]
    # Exact threshold equality and the adjacent floating-point controls.
    import math
    for velocity in [-1250., math.nextafter(-1250., 0.), math.nextafter(-1250., -math.inf)]:
        inputs.append(dict(gap=1., overlap=.5, normal_velocity=velocity,
                           interface_minimum=.0002, global_minimum=6e-5))
    text = "".join(" ".join(format(row[key], ".17g") for key in
                          ["gap", "overlap", "normal_velocity", "interface_minimum", "global_minimum"]) + "\n"
                   for row in inputs)
    (scratch / "inputs.txt").write_text(text)
    rows = subprocess.check_output([str(exe)], input=text, text=True).splitlines()
    (scratch / "output.txt").write_text("\n".join(rows) + "\n")
    if len(rows) != len(inputs):
        raise ValueError("Incomplete original-source controls")
    controls = []
    for row, line in zip(inputs, rows, strict=True):
        dt, remove, mode = line.split()
        if int(mode) != 2 or not math.isfinite(float(dt)):
            raise ValueError("Invalid source deletion response")
        controls.append(dict(**row, time_step=float(dt), remove=bool(int(remove))))
    result = dict(verified=False, scope="Original TYPE7 closing-time and threshold operator controls only; no transient qualification.",
                  commit=COMMIT, source_sha256=hashlib.sha256(raw).hexdigest(),
                  source_blocks=[threshold, criterion], compiler_flags=flags,
                  wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(), controls=controls)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{len(controls)} compiled TYPE7 timestep controls retained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vendor", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    probe(args.vendor, args.scratch, args.output)
