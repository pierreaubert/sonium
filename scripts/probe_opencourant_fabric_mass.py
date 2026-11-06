"""Compile original ordinary shell mass/inertia blocks for the LEAK mesh."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from probe_opencourant_fabric_reference import COMMIT, routine


def probe(vendor, scratch, output, quad_formulation='ordinary'):
    scratch.mkdir(parents=True, exist_ok=False)
    paths = ["starter/source/elements/shell/coque/cinmas.F",
             "starter/source/elements/sh3n/coque3n/c3inmas.F",
             "starter/source/elements/sh3n/coque3n/c3evec3.F"]
    raw = [subprocess.check_output(["git", "-C", str(vendor), "show", f"{COMMIT}:{p}"]) for p in paths]
    quad, tri, vectors = [b.decode() for b in raw]
    quad_mass = next(l for l in quad.splitlines() if "EMS(I)=RHO(I)*THK(I)*AREA(I)*FOURTH" in l) + "\n"
    start = quad.index("      IF(INER_9_12 /= ZERO)THEN")
    factor = quad[start:quad.index("      IF (IGTYP == 11", start)]
    quad_inertia = next(l for l in quad.splitlines() if "XI(I)=EMS(I)*(AREA(I)/FAC+THK(I)*THK(I)*(ONE_OVER_12+F_OFFSET))" in l) + "\n"
    tri_mass = next(l for l in tri.splitlines() if "EM(I) = RHO(I)*THK(I)*AREA(I)" in l) + "\n"
    tri_inertia = next(l for l in tri.splitlines() if "XI(I)=EM(I)*(AREA(I)/NINE_OVER_2+THK(I)*THK(I)*ONE_OVER_12)" in l) + "\n"
    start = tri.index("        AA = X2(I)")
    weights = tri[start:tri.index("        IF ( (", start)]
    # Only wrapper glue supplies ordinary, unstacked, zero-offset parameters.
    header = """      PROGRAM SHELL_MASS
      IMPLICIT NONE
      INTEGER STATUS,I,K,J,N,IHBE
      DOUBLE PRECISION AREA(1),RHO(1),THK(1),EM(1),EMS(1),XI(1)
      DOUBLE PRECISION INER_9_12,FAC,F_OFFSET,AA,A2,B2,BB,C2,CC
      DOUBLE PRECISION P1,P2,P3,PTG(3,1),X2(1),X3(1),Y3(1),X(3,3)
      DOUBLE PRECISION Z(1),E1X(1),E1Y(1),E1Z(1),E2X(1),E2Y(1),E2Z(1)
      DOUBLE PRECISION E3X(1),E3Y(1),E3Z(1),X31(1),Y31(1),Z31(1)
      DOUBLE PRECISION X2L(1),X3L(1),Y3L(1),Y1(1),Y2(1),X1(1)
      DOUBLE PRECISION,PARAMETER :: ZERO=0D0,FOURTH=.25D0,TWO=2D0,
     . TWELVE=12D0,NINE=9D0,ONE_OVER_12=1D0/12D0,NINE_OVER_2=4.5D0,
     . PI=3.141592653589793238462643383279502884D0
      I=1
      IHBE=11
      INER_9_12=ZERO
      F_OFFSET=ZERO
      Z=ZERO
      DO
        READ(*,*,IOSTAT=STATUS)N,AREA(1),RHO(1),THK(1),
     .    ((X(J,K),J=1,3),K=1,3)
        IF(STATUS<0)EXIT
        IF(STATUS/=0)STOP 1
        IF(N==4)THEN
"""
    middle = """        WRITE(*,'(8ES26.17E3)')EMS,EMS,EMS,EMS,XI,XI,XI,XI
        ELSE
        CALL C3EVEC3(1,1,AREA,
     . X(1,1),X(1,2),X(1,3),X(2,1),X(2,2),X(2,3),
     . X(3,1),X(3,2),X(3,3),E1X,E2X,E3X,E1Y,E2Y,E3Y,E1Z,E2Z,E3Z,
     . X31,Y31,Z31,X2L,X3L,Y3L)
        X2=X2L
        X3=X3L
        Y3=Y3L
"""
    tail = """        WRITE(*,'(6ES26.17E3)')EM(1)*PTG(:,1),XI(1)*PTG(:,1)
        ENDIF
      ENDDO
      END
"""
    if quad_formulation not in ['ordinary','batoz']:raise ValueError('Unsupported quad formulation')
    ihbe=4 if quad_formulation=='ordinary' else 11
    header=header.replace('      IHBE=11',f'      IHBE={ihbe}')
    wrapper = header + quad_mass + factor + quad_inertia + middle + tri_mass + tri_inertia + weights + tail + routine(vectors, "C3EVEC3")
    source, exe = scratch / "oracle.F", scratch / "oracle"
    source.write_text(wrapper)
    flags = ["-O0", "-ffp-contract=off", "-ffixed-line-length-none", "-fcheck=all"]
    subprocess.run(["gfortran", *flags, str(source), "-o", str(exe)], check=True)
    fixture_dir = Path("crates/sonium-fem/tests/fixtures")
    controls, dependencies = [], []
    for name, count in [("fabric_reference_source.json", 588), ("fabric_triangle_reference_source.json", 24)]:
        path = fixture_dir / name
        data = json.loads(path.read_text())
        if data["commit"] != COMMIT or data["deck_sha256"] != "902f140a04273969dc9bcbcc3a072bb5939e61527ebe14c0d5cd0698135858ab":
            raise ValueError("Reference geometry provenance changed")
        dependencies.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        originals = [c for c in data["controls"] if c["element"] is not None]
        if len(originals) != count:
            raise ValueError("Incomplete original topology")
        controls.extend(dict(element=c["element"], reference=c["reference"], area=c["area"], density=8e-7, thickness=.3)
                        for c in originals)
    inputs = "\n".join(" ".join(format(v, ".17g") for v in [len(c["reference"]), c["area"], c["density"], c["thickness"], *sum(c["reference"][:3], [])]) for c in controls) + "\n"
    (scratch / "inputs.txt").write_text(inputs)
    results = subprocess.check_output([str(exe)], input=inputs, text=True)
    (scratch / "output.txt").write_text(results)
    if len(results.splitlines()) != len(controls):
        raise ValueError("Incomplete mass controls")
    for c, line in zip(controls, results.splitlines(), strict=True):
        values = list(map(float, line.split()))
        n = len(c["reference"])
        if len(values) != 2*n:
            raise ValueError("Incomplete mass/inertia output")
        c.update(mass=values[:n], inertia=values[n:])
    result = dict(scope="588 original quad geometries and24 triangles with explicit quad formulation. Quad area supplied by separately compiled reference geometry; triangle geometry compiled here. Not a full starter nodal-vector or transient qualification.",quad_formulation=quad_formulation,quad_ihbe=ihbe,
                  commit=COMMIT, sources=[dict(path=p, sha256=hashlib.sha256(b).hexdigest()) for p, b in zip(paths, raw, strict=True)],
                  dependencies=dependencies, wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(),
                  executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(), compiler_flags=flags, controls=controls)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{len(controls)} compiled original shell mass controls retained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["vendor", "scratch", "output"]:
        parser.add_argument(name, type=Path)
    parser.add_argument('--quad-formulation',choices=['ordinary','batoz'],default='ordinary')
    args = parser.parse_args()
    probe(args.vendor, args.scratch, args.output,args.quad_formulation)
