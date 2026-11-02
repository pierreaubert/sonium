"""Compile original folded fabric quadrilateral reference initialization."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

COMMIT = "33e685176cccf0c539a3ce07aa2096985a284e2a"


def routine(text, name):
    start = text.index(f"      SUBROUTINE {name}(")
    end = text.index("\n      END\n", start) + len("\n      END\n")
    text = text[start:end]
    result = []
    for line in text.splitlines():
        if line.startswith("#include"):
            if "implicit_f.inc" in line:
                result.extend(["      IMPLICIT NONE", "      INTEGER,PARAMETER :: MVSIZ=1",
                               "      DOUBLE PRECISION,PARAMETER :: ONE=1D0,ZERO=0D0,",
                               "     . HALF=.5D0,FOURTH=.25D0,TWO=2D0,EM20=1D-20"])
        else:
            result.append(re.sub("my_real", "DOUBLE PRECISION", line, flags=re.IGNORECASE))
    return "\n".join(result) + "\n"


def probe(vendor, deck, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    paths = ["starter/source/elements/shell/coqueba/cnepsini.F",
             "starter/source/elements/shell/coqueba/cneveci.F",
             "starter/source/elements/shell/coque/clskew.F",
             "starter/source/elements/shell/coque/cepsini.F"]
    raw = [subprocess.check_output(["git", "-C", str(vendor), "show", f"{COMMIT}:{p}"]) for p in paths]
    init, vectors, skew, strains = [s.decode() for s in raw]
    start = init.index("      DO I=JFT,JLT", init.index("      IGTYP  ="))
    end = init.index("      IF (ISMSTR /= 1", start)
    body = init[start:end]
    declarations = """      PROGRAM REFERENCE
      IMPLICIT NONE
      INTEGER JFT,JLT,NEL,NITRS,I,STATUS,J,K,I1,I2,I3,I4
      PARAMETER(JFT=1,JLT=1,NEL=1)
      INTEGER IXC(5,1)
      DOUBLE PRECISION X(3,4),XREFC(4,3,1),VL(3,4,1),XL(3,4,1)
      DOUBLE PRECISION X1(1),X2(1),X3(1),X4(1),Y1(1),Y2(1),Y3(1)
      DOUBLE PRECISION Y4(1),Z1(1),Z2(1),Z3(1),Z4(1),AREA(1)
      DOUBLE PRECISION E1X(1),E1Y(1),E1Z(1),E2X(1),E2Y(1),E2Z(1)
      DOUBLE PRECISION E3X(1),E3Y(1),E3Z(1),FAC,PX1(1),PX2(1)
      DOUBLE PRECISION PY1(1),PY2(1),PX1G(1),PX2G(1),PY1G(1),PY2G(1)
      DOUBLE PRECISION X2S(1),Y2S(1),X3S(1),Y3S(1),X4S(1),Y4S(1)
      DOUBLE PRECISION GSTR(1,8),EXX(1),EYY(1),EXY(1),EYZ(1),EZX(1)
      DOUBLE PRECISION,PARAMETER :: ZERO=0D0,ONE=1D0
      IXC(:,1)=(/0,1,2,3,4/)
      PX1G=ZERO
      PX2G=ZERO
      PY1G=ZERO
      PY2G=ZERO
      DO
        READ(*,*,IOSTAT=STATUS)NITRS,((X(J,K),J=1,3),K=1,4),
     .    ((XREFC(K,J,1),J=1,3),K=1,4)
        IF(STATUS<0)EXIT
        IF(STATUS/=0)STOP 1
        IF(NITRS==0)NITRS=100
        GSTR=ZERO
"""
    tail = """      CALL CPXPYI(1,1,1,AREA,PX1G,PX2G,PY1G,PY2G,
     . PX1,PX2,PY1,PY2,X1,X2,X3,X4,Y1,Y2,Y3,Y4,Z1,Z2,Z3,Z4,
     . E1X,E2X,E3X,E1Y,E2Y,E3Y,E1Z,E2Z,E3Z,X2S,Y2S,X3S,Y3S,X4S,Y4S)
      DO J=1,NITRS
        CALL CDEFOI(1,1,VL,GSTR,PX1,PX2,PY1,PY2,1,AREA,
     . EXX,EYY,EXY,EYZ,EZX,E1X,E2X,E3X,E1Y,E2Y,E3Y,E1Z,E2Z,E3Z)
      ENDDO
      WRITE(*,'(19ES26.17E3)')X2S,Y2S,X3S,Y3S,X4S,Y4S,
     . GSTR(1,1:3),E1X,E1Y,E1Z,E2X,E2Y,E2Z,E3X,E3Y,E3Z,AREA
      ENDDO
      END
"""
    wrapper = declarations + body + tail + routine(vectors, "CNEVECI") + routine(skew, "CLSKEW3") + routine(strains, "CPXPYI") + routine(strains, "CDEFOI")
    source = scratch / "oracle.F"
    source.write_text(wrapper)
    exe = scratch / "oracle"
    flags = ["-O0", "-ffp-contract=off", "-ffixed-line-length-none", "-fcheck=all"]
    subprocess.run(["gfortran", *flags, str(source), "-o", str(exe)], check=True)
    deck_bytes = deck.read_bytes()
    nodes, shells = {}, []
    card = ""
    for line in deck_bytes.decode().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("/"):
            card = line
        elif card == "/NODE":
            values = line.split()
            nodes[int(values[0])] = list(map(float, values[1:4]))
        elif card.startswith("/SHELL/"):
            values = line.split()
            shells.append((int(values[0]), list(map(int, values[1:5]))))
    reference_path = deck.with_name("REFSTA_file")
    reference_bytes = reference_path.read_bytes()
    references = {int(v[0]): list(map(float, v[1:4])) for v in map(str.split, reference_bytes.decode().splitlines())}
    if len(nodes) != 602 or len(references) != 602 or len(shells) != 588:
        raise ValueError("Original folded/reference quadrilateral topology changed")
    controls = [dict(element=element, folded=[nodes[n] for n in ids], reference=[references[n] for n in ids], iterations=0)
                for element, ids in shells]
    # Distorted and warped controls expose finite CDEFOI corrections and summation order.
    controls.extend(dict(element=None, folded=[[0., 0., 0.], [1.4, .2, .1], [1.2, 1.3, .3], [-.2, 1.1, -.1]],
                         reference=[[0., 0., 0.], [1., 0., .2], [1.1, 1., -.1], [0., 1.1, .1]], iterations=n)
                    for n in [1, 3, 100])
    inputs = "\n".join(" ".join(format(v, ".17g") for v in [c["iterations"], *sum(c["folded"], []), *sum(c["reference"], [])]) for c in controls) + "\n"
    (scratch / "inputs.txt").write_text(inputs)
    results = subprocess.check_output([str(exe)], input=inputs, text=True)
    (scratch / "output.txt").write_text(results)
    rows = results.splitlines()
    if len(rows) != len(controls):
        raise ValueError("Incomplete reference initialization controls")
    for control, row in zip(controls, rows, strict=True):
        values = list(map(float, row.split()))
        if len(values) != 19:
            raise ValueError("Incomplete geometry output")
        control.update(local=[[0., 0.], values[:2], values[2:4], values[4:6]], strain=values[6:9],
                       frame=[values[9:12], values[12:15], values[15:18]], area=values[18])
    result = dict(scope="Original 588 quadrilateral reference geometries and three warped controls only; no triangle or full-case qualification.",
                  commit=COMMIT, sources=[dict(path=p, sha256=hashlib.sha256(s).hexdigest()) for p, s in zip(paths, raw, strict=True)],
                  deck_sha256=hashlib.sha256(deck_bytes).hexdigest(), reference_sha256=hashlib.sha256(reference_bytes).hexdigest(),
                  wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(), compiler_flags=flags,
                  controls=controls)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{len(controls)} compiled original fabric reference geometries retained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["vendor", "deck", "scratch", "output"]:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    probe(args.vendor, args.deck, args.scratch, args.output)
