"""Compile LAW19 shell rotations, reference history and independent work increments."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

from probe_opencourant_fabric19 import COMMIT, probe as material_probe
from probe_opencourant_fabric_reference import routine


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected wrapper anchor: {old}")
    return text.replace(old, new)


def probe(vendor, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    base_path = scratch / "material.json"
    material_probe(vendor, scratch / "base", base_path)
    base = json.loads(base_path.read_text())
    wrapper = (scratch / "base/oracle.F").read_text()
    paths = ["engine/source/airbag/roto.F", "engine/source/airbag/uroto.F",
             "engine/source/materials/mat_share/mulawglc.F"]
    originals = [subprocess.check_output(["git", "-C", str(vendor), "show", f"{COMMIT}:{p}"])
                 for p in paths]
    rotations, inverse, work_source = [s.decode() for s in originals]
    start = work_source.index("      DO I=JFT,JLT\n        DEGMB(I) = FOR")
    end = work_source.index("      ENDDO", start) + len("      ENDDO\n")
    old_work = work_source[start:end]
    start = work_source.index("      DO I=JFT,JLT\n        DEGMB(I) = DEGMB(I)+")
    end = work_source.index("      ENDDO", start) + len("      ENDDO\n")
    new_work = work_source[start:end]
    wrapper = replace_once(wrapper, "      ONE=1D0", """      INTEGER JFT,JLT
      PARAMETER(JFT=1,JLT=1)
      DOUBLE PRECISION DIR(1,2),TENS(1,5),INC(5),FOR(1,5),MOM(1,3)
      DOUBLE PRECISION EXX(1),EYY(1),EXY(1),EYZ(1),EXZ(1)
      DOUBLE PRECISION KXX(1),KYY(1),KXY(1),DEGMB(1),DEGFX(1)
      DOUBLE PRECISION THK0(1),AREA(1),OFF(1),VOL2,EINT(1,2),OLDWORK
      ONE=1D0""")
    wrapper = replace_once(wrapper, "SENSOR_TAB(1)%TSTART,SHF,NSTEP", "SENSOR_TAB(1)%TSTART,SHF,DIR,NSTEP")
    wrapper = replace_once(wrapper, "      SIGI=ZERO", """      FOR=ZERO
      MOM=ZERO
      EINT=ZERO
      KXX=ZERO
      KYY=ZERO
      KXY=ZERO
      THK0=ONE
      AREA=ONE
      OFF=ONE
      SIGI=ZERO""")
    wrapper = replace_once(wrapper, "        READ(*,*)TT,EPSXX,EPSYY,EPSXY,EPSYZ,EPSZX", """        READ(*,*)TT,EPSXX,EPSYY,EPSXY,EPSYZ,EPSZX,INC
        TENS(1,:)=(/EPSXX(1),EPSYY(1),HALF*EPSXY(1),
     .    HALF*EPSYZ(1),HALF*EPSZX(1)/)
        CALL ROTOV(1,1,TENS,DIR,1)
        EPSXX=TENS(1,1)
        EPSYY=TENS(1,2)
        EPSXY=2D0*TENS(1,3)
        EPSYZ=2D0*TENS(1,4)
        EPSZX=2D0*TENS(1,5)
        EXX=INC(1)
        EYY=INC(2)
        EXY=INC(3)
        EYZ=INC(4)
        EXZ=INC(5)
        OLDWORK=EINT(1,1)
""" + old_work.rstrip())
    wrapper = replace_once(wrapper, "      SIGOXX=SIGNXX", """      TENS(1,:)=(/SIGNXX(1),SIGNYY(1),SIGNXY(1),
     . SIGNYZ(1),SIGNZX(1)/)
      CALL UROTOV(1,1,TENS,DIR,1)
      FOR=TENS
""" + new_work + """      WRITE(*,'(7ES26.17E3)')FOR,EINT(1,1)-OLDWORK,EINT(1,1)
      SIGOXX=SIGNXX""")
    wrapper += routine(rotations, "ROTOV") + routine(inverse, "UROTOV")
    source = scratch / "oracle.F"
    source.write_text(wrapper)
    flags = ["-O0", "-ffp-contract=off", "-ffixed-line-length-none", "-fcheck=all"]
    exe = scratch / "oracle"
    subprocess.run(["gfortran", *flags, str(source), "-o", str(exe)], check=True)
    scenarios, lines = [], []
    for original in base["scenarios"]:
        # Retain positive and mixed-principal histories, both sensor epochs,
        # full/partial compression and original/anisotropic materials.
        if (original["compression_ratio"] not in [.01, 1.]
                or original["zero_stress"] not in [0., 1.]
                or original["shear_factor"] == 0.
                or original["steps"][0]["strain"][0] <= 0.):
            continue
        for direction in [[1., 0.], [.6, .8], [-math.sqrt(.5), math.sqrt(.5)]]:
            scenario = {k: v for k, v in original.items() if k != "steps"}
            scenario.update(direction=direction, steps=[])
            header = [*scenario["young"], scenario["poisson12"], *scenario["shear"], scenario["density"],
                      scenario["compression_ratio"], scenario["zero_stress"], int(scenario["sensor"]),
                      scenario["reference_start"], scenario["shear_factor"], *direction, len(original["steps"])]
            lines.append(" ".join(format(v, ".17g") for v in header))
            for i, step in enumerate(original["steps"]):
                # Deliberately independent of total-strain differences. ISMSTR11
                # does not identify its velocity-based increment with that difference.
                increment = [(.001 + .0002 * i) * (-1 if (i + j) % 3 == 0 else 1) * (j+1)
                             for j in range(5)]
                scenario["steps"].append(dict(time=step["time"], strain=step["strain"], increment=increment))
                lines.append(" ".join(format(v, ".17g") for v in [step["time"], *step["strain"], *increment]))
            scenarios.append(scenario)
    inputs = "\n".join(lines) + "\n"
    (scratch / "inputs.txt").write_text(inputs)
    results = subprocess.check_output([str(exe)], input=inputs, text=True)
    (scratch / "output.txt").write_text(results)
    rows = results.splitlines()
    count = sum(len(s["steps"]) for s in scenarios)
    if len(rows) != count*2:
        raise ValueError("Incomplete coupled material/work histories")
    values = iter(rows)
    for scenario in scenarios:
        for step in scenario["steps"]:
            material = list(map(float, next(values).split()))
            shell = list(map(float, next(values).split()))
            if len(material) != 11 or len(shell) != 7:
                raise ValueError("Incomplete source point outputs")
            step.update(material_stress=material[:5], reference_stress=material[5:8],
                        compression_factor=material[8], sound_speed=material[9],
                        shell_stress=shell[:5], work_increment_density=shell[5], work_density=shell[6])
    result = dict(commit=COMMIT, scope="Rotated LAW19 shell material/work point histories only; no full bag qualification.",
                  sources=base["sources"] + [dict(path=p, sha256=hashlib.sha256(s).hexdigest())
                                             for p, s in zip(paths, originals, strict=True)],
                  wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(), compiler_flags=flags,
                  compiler=subprocess.check_output(["gfortran", "--version"], text=True).splitlines()[0],
                  executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                  scenarios=scenarios, steps=count)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{count} compiled rotated LAW19 shell/work updates across {len(scenarios)} histories")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["vendor", "scratch", "output"]:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    probe(args.vendor, args.scratch, args.output)
