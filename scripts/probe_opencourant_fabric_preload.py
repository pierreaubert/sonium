"""Compile pinned material-axis projection and LAW19 reference preload work."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from probe_opencourant_fabric_reference import COMMIT, probe as quad_probe, routine
from probe_opencourant_fabric_triangle_reference import probe as triangle_probe


def only_line(text, needle):
    lines = [line for line in text.splitlines() if needle in line]
    if len(lines) != 1:
        raise ValueError(f"Ambiguous source line: {needle}")
    return lines[0] + "\n"


def probe(vendor, deck, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    for path, digest in [(deck, "902f140a04273969dc9bcbcc3a072bb5939e61527ebe14c0d5cd0698135858ab"),
                         (deck.with_name("REFSTA_file"), "45f246bf9d23e63cf7718eb97aef7046a9bfb90e9d47930cb7136c3ad78dad15")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Original preload input identity changed: {path}")
    quad_path, triangle_path = scratch / "quad.json", scratch / "triangle.json"
    quad_probe(vendor, deck, scratch / "quad", quad_path)
    triangle_probe(vendor, deck, scratch / "triangle", triangle_path)
    # Recompile the same quad initialization, exposing its actual CDEFOI increment.
    wrapper = (scratch / "quad/oracle.F").read_text()
    old = "      WRITE(*,'(19ES26.17E3)')"
    if wrapper.count(old) != 1:
        raise ValueError("Quad wrapper output anchor changed")
    wrapper = wrapper.replace(old, "      WRITE(*,'(22ES26.17E3)')")
    old = "     . GSTR(1,1:3),E1X,E1Y,E1Z,E2X,E2Y,E2Z,E3X,E3Y,E3Z,AREA"
    if wrapper.count(old) != 1:
        raise ValueError("Quad wrapper field anchor changed")
    wrapper = wrapper.replace(old, old + ",EXX,EYY,EXY")
    increment_source = scratch / "quad/increments.F"
    increment_source.write_text(wrapper)
    flags = ["-O0", "-ffp-contract=off", "-ffixed-line-length-none", "-fcheck=all"]
    increment_exe = scratch / "quad/increments"
    subprocess.run(["gfortran", *flags, str(increment_source), "-o", str(increment_exe)], check=True)
    increment_output = subprocess.check_output([str(increment_exe)], input=(scratch / "quad/inputs.txt").read_text(), text=True)
    (scratch / "quad/increment_output.txt").write_text(increment_output)
    quads = json.loads(quad_path.read_text())["controls"]
    for control, line in zip(quads, increment_output.splitlines(), strict=True):
        values = list(map(float, line.split()))
        if len(values) != 22:
            raise ValueError("Incomplete quad increment output")
        control["increment"] = values[19:22]
    triangles = json.loads(triangle_path.read_text())["controls"]
    paths = ["starter/source/elements/shell/coque/corthini.F",
             "starter/source/elements/shell/coque/corthdir.F",
             "starter/source/elements/shell/coque/cepsini.F"]
    raw = [subprocess.check_output(["git", "-C", str(vendor), "show", f"{COMMIT}:{p}"]) for p in paths]
    projection, direction, material = [b.decode() for b in raw]
    start = projection.index("            DO I=JFT,JLT", projection.index("C---    Check projection"))
    end = projection.index("            ENDDO", start) + len("            ENDDO\n")
    project_block = projection[start:end]
    normalize = "".join(only_line(projection, needle) for needle in ["VX(I)=VX(I)/V(I)", "VY(I)=VY(I)/V(I)", "VZ(I)=VZ(I)/V(I)"])
    project_local = "".join(only_line(direction, needle) for needle in ["VR(I)=VX(I)*E1X(I)", "VS(I)=VX(I)*E2X(I)"])
    leaf = direction[direction.index("        IF (IGTYP == 9) THEN"):direction.index("        ELSEIF (IGTYP == 10) THEN")]
    rotate = "".join(only_line(leaf, needle) for needle in ["CSP=COS(PHI1(1,I))", "SNP=SIN(PHI1(1,I))", "DIR1(I)     = VR(I)*CSP-VS(I)*SNP", "DIR1(I+NEL) = VS(I)*CSP+VR(I)*SNP"])
    header = """      PROGRAM FABRIC_PRELOAD
      IMPLICIT NONE
      INTEGER JFT,JLT,NEL,I,J,K,NITRS,STATUS
      PARAMETER(JFT=1,JLT=1,NEL=1)
      DOUBLE PRECISION PM(200,1),FOR(1,5),THK(1),EINT(1,2),GSTR(1,8)
      DOUBLE PRECISION DIR(1,2),DIR1(2),SIGI(1,3),AREA(1)
      DOUBLE PRECISION EXX(1),EYY(1),EXY(1),INC(3),AXES(3,3)
      DOUBLE PRECISION VX(1),VY(1),VZ(1),V(1),VR(1),VS(1),PHI1(1,1)
      DOUBLE PRECISION E1X(1),E1Y(1),E1Z(1),E2X(1),E2Y(1),E2Z(1)
      DOUBLE PRECISION E3X(1),E3Y(1),E3Z(1),CSP,SNP
      DO
        PM=0D0
        READ(*,*,IOSTAT=STATUS)NITRS,AREA(1),THK(1),
     .    PM(33,1),PM(34,1),PM(35,1),PM(37,1),PM(44,1),PM(55,1),
     .    ((AXES(J,K),J=1,3),K=1,3),VX,VY,VZ,PHI1,INC
        IF(STATUS<0)EXIT
        IF(STATUS/=0)STOP 1
        PM(36,1)=PM(35,1)*PM(34,1)/PM(33,1)
        E1X=AXES(1,1)
        E1Y=AXES(2,1)
        E1Z=AXES(3,1)
        E2X=AXES(1,2)
        E2Y=AXES(2,2)
        E2Z=AXES(3,2)
        E3X=AXES(1,3)
        E3Y=AXES(2,3)
        E3Z=AXES(3,3)
"""
    tail = """      DIR(1,:)=DIR1
      FOR=0D0
      EINT=0D0
      GSTR=0D0
      SIGI=0D0
      EXX=INC(1)
      EYY=INC(2)
      EXY=INC(3)
      DO K=1,NITRS
        GSTR(1,1:3)=GSTR(1,1:3)+INC
        CALL CM19INI(1,1,0,PM,FOR,THK,EINT,GSTR,DIR,SIGI,
     .    1,1,AREA,EXX,EYY,EXY)
      ENDDO
      WRITE(*,'(14ES26.17E3)')DIR,FOR(1,1:3),SIGI,EINT(1,1),
     . GSTR(1,1:3),V,VR**2+VS**2
      ENDDO
      END
"""
    units = "".join(routine(material, name).replace("INTEGER,PARAMETER :: MVSIZ=1", "INTEGER,PARAMETER :: MVSIZ=1,NPROPM=200") for name in ["CM19INI", "ROTO", "UROTO"])
    wrapper = (header + project_block + "      IF(V(1)<1D-3)STOP 2\n      I=1\n" + normalize + project_local + rotate + tail + units)
    source, exe = scratch / "preload.F", scratch / "preload"
    source.write_text(wrapper)
    subprocess.run(["gfortran", *flags, str(source), "-o", str(exe)], check=True)
    controls = []
    for c in quads + triangles:
        if c["element"] is None:
            continue
        controls.append(dict(c, iterations=100, vector=[0., 1., 0.], phi=0., young=[.38, .38],
                             poisson12=.35, shear=.14, compression_ratio=.01, zero_stress=1., thickness=.3))
    # Anisotropy, direction rotation, partial compression, and short preload histories.
    for c in [quads[-3], triangles[-3]]:
        for count, phi, zero in [(1, .37, 0.), (3, -.65, 1.), (100, 1.12, .6)]:
            # Reconstruct a chosen fixed preload increment from the N=1 geometry.
            controls.append(dict(c, iterations=count, increment=[x/count for x in c["increment"]],
                                 vector=[.3, .7, .2], phi=phi, young=[.38, .72], poisson12=.21,
                                 shear=.14, compression_ratio=.2, zero_stress=zero, thickness=.3))
    lines = []
    for c in controls:
        values = [c["iterations"], c["area"], c["thickness"], *c["young"], c["poisson12"], c["shear"],
                  c["compression_ratio"], c["zero_stress"], *sum(c["frame"], []), *c["vector"], c["phi"], *c["increment"]]
        lines.append(" ".join(format(v, ".17g") for v in values))
    inputs = "\n".join(lines) + "\n"
    (scratch / "inputs.txt").write_text(inputs)
    results = subprocess.check_output([str(exe)], input=inputs, text=True)
    (scratch / "output.txt").write_text(results)
    for c, line in zip(controls, results.splitlines(), strict=True):
        values = list(map(float, line.split()))
        if len(values) != 14:
            raise ValueError("Incomplete preload control")
        c.update(direction=values[:2], shell_stress=values[2:5], reference_stress=values[5:8], energy=values[8],
                 accumulated_strain=values[9:12], projection_norm=values[12], direction_norm_squared=values[13])
    result = dict(commit=COMMIT, scope="Original612-shell geometry/material-axis/reference-preload composition plus6 anisotropic controls; isolated starter routines, not full engine histories.",
                  full_case_qualified=False, sources=[dict(path=p, sha256=hashlib.sha256(b).hexdigest()) for p,b in zip(paths,raw,strict=True)],
                  geometry_provenance=[json.loads(p.read_text()) | {"controls": "retained separately"} for p in [quad_path,triangle_path]],
                  geometry_increment_probe=dict(wrapper_sha256=hashlib.sha256(increment_source.read_bytes()).hexdigest(),
                                                executable_sha256=hashlib.sha256(increment_exe.read_bytes()).hexdigest(),
                                                input_sha256=hashlib.sha256((scratch / "quad/inputs.txt").read_bytes()).hexdigest(),
                                                output_sha256=hashlib.sha256(increment_output.encode()).hexdigest()),
                  input_sha256=hashlib.sha256(inputs.encode()).hexdigest(), output_sha256=hashlib.sha256(results.encode()).hexdigest(),
                  compiler_version=subprocess.check_output(["gfortran", "--version"],text=True).splitlines()[0],
                  wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(), executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(), compiler_flags=flags,
                  original_shell_energy=sum(c["energy"] for c in controls if c["element"] is not None), controls=controls)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(f'{len(controls)} controls; original shell preload energy {result["original_shell_energy"]:.17g}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["vendor", "deck", "scratch", "output"]:
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    probe(args.vendor,args.deck,args.scratch,args.output)
