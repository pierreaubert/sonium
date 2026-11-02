"""Compose compiled LAW19 points and QBAT operators on all original LEAK quads."""
import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path
import subprocess

from probe_opencourant_fabric19_shell import COMMIT, probe as point_probe
from probe_opencourant_fabric_reference import routine


def probe(vendor, qbat_path, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    qbat = json.loads(gzip.decompress(qbat_path.read_bytes()))
    if qbat["commit"] != COMMIT or len(qbat["elements"]) != 603:
        raise ValueError("Unexpected pinned QBAT operator fixture")
    base_path = scratch / "point.json"
    point_probe(vendor, scratch / "point", base_path)
    base = json.loads(base_path.read_text())
    cases = qbat["elements"][:588]
    if len({c["element"] for c in cases}) != 588 or any(c["element"] is None for c in cases):
        raise ValueError("Original quadrilateral coverage changed")
    direction = [.6, .8]  # Controlled rotated fiber, not original part-axis admission.
    lines = []
    for case in cases:
        for gauss in range(4):
            inc = [.001*(gauss+1), -.0003*(gauss+1), -.002, .0007*(gauss+1), -.0006*(gauss+1)]
            total = case["total_strain"][gauss*3:gauss*3+3] + inc[3:]
            header = [.38, .38, .35, .14, .14, .14, 8e-7, .01, 1., 0, 0., 5/6, *direction, 2]
            lines.append(" ".join(format(v, ".17g") for v in header))
            lines.append(" ".join(["0"]*11))
            lines.append(" ".join(format(v, ".17g") for v in [1., *total, *inc]))
    inputs = "\n".join(lines) + "\n"
    (scratch / "point-inputs.txt").write_text(inputs)
    results = subprocess.check_output([str(scratch / "point/oracle")], input=inputs, text=True)
    (scratch / "point-output.txt").write_text(results)
    rows = results.splitlines()
    if len(rows) != 588*4*4:
        raise ValueError("Incomplete compiled point loading histories")
    controls, energy_inputs = [], []
    cursor = 0
    for case in cases:
        force = [0.]*24
        states, increments, densities, shears = [], [], [], []
        for gauss in range(4):
            # Two output rows per epoch; initial epoch is zero strain/work.
            material = list(map(float, rows[cursor+2].split()))
            shell = list(map(float, rows[cursor+3].split()))
            cursor += 4
            if len(material) != 11 or len(shell) != 7:
                raise ValueError("Incomplete source material outputs")
            stress = shell[:5]
            generalized = [*stress[:3], stress[4], stress[3], 0., 0., 0.]
            for component, value in enumerate(generalized):
                for dof in range(24):
                    force[dof] += value * case["global_force_operator"][gauss*192+component*24+dof]
            states.append(dict(material_stress=material[:5], reference_stress=material[5:8], shell_stress=stress))
            densities.append(shell[5])
            shears.append(stress[2])
            increments.append([.001*(gauss+1), -.0003*(gauss+1), -.002, .0007*(gauss+1), -.0006*(gauss+1)])
        controls.append(dict(element=case["element"], folded=case["corners"], unfolded=case["unfolded"],
                             increments=increments, states=states, force=force))
        energy_inputs.append([case["geometry"]["area"][0], *case["geometry"]["jacobian"], *densities, *shears, -.002])
    work_path = "engine/source/elements/shell/coqueba/cbaener.F"
    raw = subprocess.check_output(["git", "-C", str(vendor), "show", f"{COMMIT}:{work_path}"])
    work_source = re.sub(r"(?m)^ +END[ \t]*$", "      END", raw.decode())
    driver = """      PROGRAM WORK
      IMPLICIT NONE
      INTEGER G,STATUS
      DOUBLE PRECISION AREA(1),JAC(4),DENSITY(4),SXY(4),EXY(1)
      DOUBLE PRECISION EINT(1,2),FORPG(1,5),OFF(1),VOL(1),THK0(1)
      DOUBLE PRECISION DEF(1,8)
      OFF=1D0
      THK0=.3D0
      DO
        READ(*,*,IOSTAT=STATUS)AREA,JAC,DENSITY,SXY,EXY
        IF(STATUS<0)EXIT
        IF(STATUS/=0)STOP 1
        EINT=0D0
        FORPG=0D0
        DEF=0D0
        DO G=1,4
          EINT(1,1)=EINT(1,1)+DENSITY(G)*JAC(G)*THK0(1)
        ENDDO
        DO G=1,4
          FORPG(1,3)=SXY(G)
          VOL(1)=JAC(G)*THK0(1)
          CALL CBAENER(FORPG,EINT,1,1,OFF,VOL,EXY,1)
        ENDDO
        FORPG(1,3)=.25D0*SUM(SXY)
        DEF(1,3)=EXY(1)
        CALL CBAENERS(1,1,OFF,AREA,THK0,DEF,FORPG,EINT,1D0,1)
        WRITE(*,'(ES26.17E3)')EINT(1,1)
      ENDDO
      END
""" + routine(work_source, "CBAENER") + routine(work_source, "CBAENERS")
    (scratch / "work.F").write_text(driver)
    exe = scratch / "work"
    flags = ["-O0", "-ffp-contract=off", "-ffixed-line-length-none", "-fcheck=all"]
    subprocess.run(["gfortran", *flags, str(scratch/"work.F"), "-o", str(exe)], check=True)
    inputs = "\n".join(" ".join(format(v, ".17g") for v in row) for row in energy_inputs) + "\n"
    (scratch / "work-inputs.txt").write_text(inputs)
    results = subprocess.check_output([str(exe)], input=inputs, text=True)
    (scratch / "work-output.txt").write_text(results)
    if len(results.splitlines()) != len(controls):
        raise ValueError("Incomplete source quadrature work")
    for control, line in zip(controls, results.splitlines(), strict=True):
        control["material_work"] = float(line)
    doc = dict(commit=COMMIT, full_case_qualified=False,
               scope="Controlled two-epoch unfolded-to-folded structural loading on all588 original quads, using a controlled rotated fiber. Not the original bag dynamics, part-axis admission, pressure or contact.",
               composition="Compiled ROTOV/SIGEPS19C/UROTOV/MULAW point histories, compiled CBAENER/CBAENERS work correction, and independently compiled QBAT force basis superposition.",
               point_sources=base["sources"], qbat_fixture_sha256=hashlib.sha256(qbat_path.read_bytes()).hexdigest(),
               work_source=dict(path=work_path, sha256=hashlib.sha256(raw).hexdigest()),
               work_wrapper_sha256=hashlib.sha256(driver.encode()).hexdigest(),
               work_executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
               direction=direction, thickness=.3, shear_factor=5/6, controls=controls)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as zipped:
        zipped.write((json.dumps(doc, allow_nan=False) + "\n").encode())
    print("588 original LAW19 quad material/force/work loading controls retained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["vendor", "qbat_path", "scratch", "output"]:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    probe(args.vendor, args.qbat_path, args.scratch, args.output)
