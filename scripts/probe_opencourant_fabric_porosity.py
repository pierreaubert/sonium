"""Compile original constant LEAK/MAT area and fabric-contact blockage branches."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess

COMMIT = "33e685176cccf0c539a3ce07aa2096985a284e2a"


def probe(vendor, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    source_path = "engine/source/airbag/airbagb1.F"
    raw = subprocess.check_output(["git", "-C", str(vendor), "show", f"{COMMIT}:{source_path}"])
    source = raw.decode()
    start = source.index("                  FLC=PM(164,IM)")
    end = source.index("               ELSEIF(ILEAKAGE==2", start)
    coefficient = source[start:end]
    start = source.rfind("\n", 0, source.index("IF(INTBAG==0)", end)) + 1
    end = source.index("             ENDDO", start)
    area = source[start:end]
    wrapper = """      PROGRAM POROSITY
      IMPLICIT NONE
      INTEGER IM,KK,K,INTBAG,IBLOCKAGE,STATUS
      DOUBLE PRECISION PM(165,1),AA,FLC,FAC,SVTFAC,FACP
      DOUBLE PRECISION PORO(1),F1(1),F2(1),ONE,ZERO
      IM=1
      KK=1
      K=1
      ONE=1D0
      ZERO=0D0
      DO
      READ(*,*,IOSTAT=STATUS)AA,PM(164,1),PM(165,1),
     . FACP,PORO,INTBAG,IBLOCKAGE
      IF(STATUS<0)EXIT
      IF(STATUS/=0)STOP 1
""" + coefficient + area + """      WRITE(*,'(2ES26.17E3)')F1,F2
      ENDDO
      END
"""
    flags = ["-O0", "-ffp-contract=off", "-ffixed-line-length-none", "-fcheck=all"]
    path = scratch / "oracle.F"
    path.write_text(wrapper)
    exe = scratch / "oracle"
    subprocess.run(["gfortran", *flags, str(path), "-o", str(exe)], check=True)
    inputs = [dict(area=a, leakage=lc, area_coefficient=ac, contact_coefficient=contact,
                   blocked_fraction=blocked, contact=mode)
              for a, lc, ac, contact, blocked, mode in itertools.product(
                  [0., 1., 13., 20800.], [0., .25, 1.], [0., .8, 1.],
                  [0., .4, 1.], [0., .2, 1.], [0, 1, 2])]
    text = ""
    for row in inputs:
        values = [row[k] for k in ["area", "leakage", "area_coefficient", "contact_coefficient", "blocked_fraction"]]
        values.extend([int(row["contact"] != 0), int(row["contact"] == 1)])
        text += " ".join(format(v, ".17g") for v in values) + "\n"
    (scratch / "inputs.txt").write_text(text)
    rows = subprocess.check_output([str(exe)], input=text, text=True).splitlines()
    (scratch / "output.txt").write_text("\n".join(rows) + "\n")
    if len(rows) != len(inputs):
        raise ValueError("Incomplete original-source controls")
    controls = [dict(**row, expected=list(map(float, line.split())))
                for row, line in zip(inputs, rows, strict=True)]
    result = dict(verified=False, scope="Original Ileak=1 fabric effective-area and contact-coverage controls only; no complete bag qualification.",
                  commit=COMMIT, source_path=source_path, source_sha256=hashlib.sha256(raw).hexdigest(),
                  source_blocks=[coefficient, area], compiler_flags=flags,
                  wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(), controls=controls)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{len(controls)} compiled constant fabric-porosity controls retained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vendor", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    probe(args.vendor, args.scratch, args.output)
