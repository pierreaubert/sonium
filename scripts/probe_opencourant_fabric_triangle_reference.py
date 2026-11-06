"""Compile pinned starter triangle reference geometry without full-case claims."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from probe_opencourant_fabric_reference import COMMIT, routine


def probe(vendor, deck, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    paths = ["starter/source/elements/sh3n/coquedk/cdkepsini.F",
             "starter/source/elements/sh3n/coquedk/cdkevec3.F",
             "starter/source/elements/sh3n/coquedk/cdkinit3.F",
             "starter/source/elements/shell/coque/clskew.F"]
    raw = [subprocess.check_output(["git", "-C", str(vendor), "show", f"{COMMIT}:{p}"]) for p in paths]
    init, vectors, strains, skew = [s.decode() for s in raw]
    start = init.index("      DO I=JFT,JLT", init.index("      IGTYP ="))
    end = init.index("      IF (ISMSTR/=1) THEN", start)
    body = init[start:end]
    header = """      PROGRAM TRIANGLE_REFERENCE
      IMPLICIT NONE
      INTEGER JFT,JLT,NEL,NITRS,I,STATUS,J,K,I1,I2,I3
      PARAMETER(JFT=1,JLT=1,NEL=1)
      INTEGER IXTG(4,1)
      DOUBLE PRECISION X(3,3),XREFTG(3,3,1),VL(3,3,1),XL(3,3,1)
      DOUBLE PRECISION X1(1),X2(1),X3(1),Y1(1),Y2(1),Y3(1)
      DOUBLE PRECISION Z1(1),Z2(1),Z3(1),AREA(1)
      DOUBLE PRECISION E1X(1),E1Y(1),E1Z(1),E2X(1),E2Y(1),E2Z(1)
      DOUBLE PRECISION E3X(1),E3Y(1),E3Z(1),FAC,PX2(1),PX3(1)
      DOUBLE PRECISION PY2(1),PY3(1),PX2G(1),PX3G(1),PY2G(1),PY3G(1)
      DOUBLE PRECISION X2S(1),Y2S(1),X3S(1),Y3S(1)
      DOUBLE PRECISION GSTR(1,8),EXX(1),EYY(1),EXY(1),EYZ(1),EZX(1)
      DOUBLE PRECISION,PARAMETER :: ZERO=0D0,ONE=1D0
      IXTG(:,1)=(/0,1,2,3/)
      PX2G=ZERO
      PX3G=ZERO
      PY2G=ZERO
      PY3G=ZERO
      DO
        READ(*,*,IOSTAT=STATUS)NITRS,((X(J,K),J=1,3),K=1,3),
     .    ((XREFTG(K,J,1),J=1,3),K=1,3)
        IF(STATUS<0)EXIT
        IF(STATUS/=0)STOP 1
        IF(NITRS==0)NITRS=100
        GSTR=ZERO
"""
    tail = """      CALL CDKPXPYI(1,1,1,PX2G,PY2G,PX3G,PY3G,
     . PX2,PY2,PX3,PY3,X2S,Y2S,X3S,Y3S,
     . X1,X2,X3,Y1,Y2,Y3,Z1,Z2,Z3,
     . E1X,E2X,E3X,E1Y,E2Y,E3Y,E1Z,E2Z,E3Z,AREA)
      DO J=1,NITRS
        CALL CDKDEFOI(1,1,1,VL,GSTR,PX2,PY2,PX3,PY3,
     . E1X,E2X,E3X,E1Y,E2Y,E3Y,E1Z,E2Z,E3Z,EXX,EYY,EXY,EYZ,EZX)
      ENDDO
      WRITE(*,'(20ES26.17E3)')X2S,Y2S,X3S,Y3S,GSTR(1,1:3),
     . E1X,E1Y,E1Z,E2X,E2Y,E2Z,E3X,E3Y,E3Z,AREA,EXX,EYY,EXY
      ENDDO
      END
"""
    wrapper = (header + body + tail + routine(vectors, "CDKEVEC3")
               + routine(skew, "CLSKEW3") + routine(strains, "CDKPXPYI")
               + routine(strains, "CDKDEFOI"))
    source, exe = scratch / "oracle.F", scratch / "oracle"
    source.write_text(wrapper)
    flags = ["-O0", "-ffp-contract=off", "-ffixed-line-length-none", "-fcheck=all"]
    subprocess.run(["gfortran", *flags, str(source), "-o", str(exe)], check=True)
    deck_bytes = deck.read_bytes()
    nodes, triangles, card = {}, [], ""
    for line in deck_bytes.decode().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("/"):
            card = line
        elif card == "/NODE":
            v = line.split()
            nodes[int(v[0])] = list(map(float, v[1:4]))
        elif card.startswith("/SH3N/"):
            v = line.split()
            triangles.append((int(v[0]), list(map(int, v[1:4]))))
    reference_bytes = deck.with_name("REFSTA_file").read_bytes()
    refs = {int(v[0]): list(map(float, v[1:4])) for v in map(str.split, reference_bytes.decode().splitlines())}
    if len(nodes) != 602 or len(refs) != 602 or len(triangles) != 24:
        raise ValueError("Original folded/reference triangle topology changed")
    controls = [dict(element=e, folded=[nodes[n] for n in ids], reference=[refs[n] for n in ids], iterations=0)
                for e, ids in triangles]
    controls.extend(dict(element=None, folded=[[.1, -.2, .3], [1.4, .2, .1], [-.2, 1.1, -.1]],
                         reference=[[0., 0., 0.], [1., 0., .2], [.1, 1., -.1]], iterations=n)
                    for n in [1, 3, 100])
    inputs = "\n".join(" ".join(format(v, ".17g") for v in [c["iterations"], *sum(c["folded"], []), *sum(c["reference"], [])]) for c in controls) + "\n"
    (scratch / "inputs.txt").write_text(inputs)
    results = subprocess.check_output([str(exe)], input=inputs, text=True)
    (scratch / "output.txt").write_text(results)
    rows = results.splitlines()
    if len(rows) != len(controls):
        raise ValueError("Incomplete triangle reference controls")
    for control, row in zip(controls, rows, strict=True):
        values = list(map(float, row.split()))
        if len(values) != 20:
            raise ValueError("Incomplete triangle geometry output")
        control.update(local=[[0., 0.], values[:2], values[2:4]], strain=values[4:7],
                       frame=[values[7:10], values[10:13], values[13:16]], area=values[16], increment=values[17:20])
    result = dict(scope="24 original triangle reference geometries and three distorted controls; no force, mass or full-case qualification.",
                  commit=COMMIT, sources=[dict(path=p, sha256=hashlib.sha256(s).hexdigest()) for p, s in zip(paths, raw, strict=True)],
                  deck_sha256=hashlib.sha256(deck_bytes).hexdigest(), reference_sha256=hashlib.sha256(reference_bytes).hexdigest(),
                  wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(), executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                  compiler_flags=flags, controls=controls)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{len(controls)} compiled original triangle reference controls retained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["vendor", "deck", "scratch", "output"]:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    probe(args.vendor, args.deck, args.scratch, args.output)
