"""Check inactive-cap spectral round trips in unmodified vendor routines.

This is a material-point diagnostic, not full-deck parity evidence. The
selected routines are extracted without modifying their algorithms; only
declarations, constants and vectorization includes are supplied by the harness.
The vendor FLOATMIN implementation is linked from its original C source.
"""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile


def routine(text, name):
    start = text.index(f"      SUBROUTINE {name}(")
    end = re.search(r"(?m)^      END[ \t]*$", text[start:])
    if end is None:
        raise ValueError(f"missing END for {name}")
    return text[start:start + end.end()] + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vendor", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path,
                        help="Add symmetric LAW33 compression states at actual reference stress scales")
    args = parser.parse_args()
    source = args.vendor / "engine/source/materials/mat/mat033/sigeps33.F"
    precision = args.vendor / "common_source/tools/math/precision.c"
    names = ["VALPVEC_V", "VALPVECDP_V"]
    extracted = {name: routine(source.read_text(), name) for name in names}
    # Distinct roots and a nondiagonal tensor validate eigenvector layout and
    # stress component ordering before testing the repeated-root cases.
    controls = [[3., 2., 1., 0., 0., 0.], [3., 2., 1., .2, -.1, .3]]
    cases = controls.copy()
    for lateral in [0., 1e-6, 1e-4, -1e-4]:
        for axial in [-1e-3, -0.1, -1., -10., -100.]:
            for perturbation in [0., 1e-14, -1e-14]:
                cases.append([lateral, lateral, axial, perturbation, 0., 0.])
    if args.reference:
        opener = gzip.open if args.reference.suffix == ".gz" else open
        with opener(args.reference, "rt") as stream:
            reference = json.load(stream)
        assert reference["case"] == "LOIS/LOI38/DMAFNLIN/input_44/isolid_1"
        ch = reference["channels"]
        count = len(reference["time"])
        for i in range(0, count, max(1, count // 20)):
            lateral = 0.5 * (ch["th_3Dsolid 4001 ~2"]["values"][i]
                             + ch["th_3Dsolid 4001 ~3"]["values"][i])
            cases.append([lateral, lateral, ch["th_3Dsolid 4001 ~4"]["values"][i], 0., 0., 0.])
    records = []
    with tempfile.TemporaryDirectory(prefix="spectral-identity-") as tmp:
        work = Path(tmp)
        (work / "implicit_f.inc").write_text("""      IMPLICIT NONE
      REAL*8, PARAMETER :: ZERO=0D0,ONE=1D0,TWO=2D0,
     . HALF=.5D0,THIRD=1D0/3D0,TWENTY7=27D0,
     . EM10=1D-10,EM20=1D-20
""")
        (work / "mvsiz_p.inc").write_text("      INTEGER, PARAMETER :: MVSIZ=129\n")
        for name in ["vectorize.inc", "nofusion.inc"]:
            (work / name).write_text("")
        (work / "routines.F").write_text("\n".join(extracted.values()))
        (work / "driver.f90").write_text("""program probe
implicit none
real(8) :: sig(129,6), val(129,3), vec(129,9)
integer :: i, ncases
read(*,*) ncases
do i=1,ncases
  sig=0; val=0; vec=0
  read(*,*) sig(1,:)
  call valpvec_v(sig,val,vec,1)
  write(*,'(12ES26.17E3)') val(1,:),vec(1,:)
  call valpvecdp_v(sig,val,vec,1)
  write(*,'(12ES26.17E3)') val(1,:),vec(1,:)
enddo
end program
""")
        subprocess.run(["gcc", "-c", str(precision), "-o", str(work / "precision.o")], check=True)
        inputs = str(len(cases)) + "\n" + "\n".join(" ".join(map(str, row)) for row in cases) + "\n"
        for optimization in ["-O0", "-O3"]:
            command = ["gfortran", optimization, "-cpp", "-Dmy_real=real(kind=8)",
                       "-ffp-contract=off", "-frounding-math",
                       "-ffixed-line-length-none", "-ffree-line-length-none", "-I", str(work),
                       str(work / "routines.F"), str(work / "driver.f90"),
                       str(work / "precision.o"), "-o", str(work / "probe")]
            subprocess.run(command, check=True)
            lines = subprocess.run([str(work / "probe")], input=inputs, text=True,
                                   capture_output=True, check=True).stdout.splitlines()
            assert len(lines) == 2 * len(cases)
            for i, stress in enumerate(cases):
                for j, name in enumerate(names):
                    row = list(map(float, lines[2 * i + j].split()))
                    assert len(row) == 12
                    if not all(math.isfinite(value) for value in row):
                        raise RuntimeError(f"{name}: nonfinite spectral result")
                    eigenvalues, flat = row[:3], row[3:]
                    q = [[flat[3 * col + axis] for col in range(3)] for axis in range(3)]
                    tensor = [[sum(q[a][k] * q[b][k] * eigenvalues[k] for k in range(3))
                               for b in range(3)] for a in range(3)]
                    reconstructed = [tensor[0][0], tensor[1][1], tensor[2][2],
                                     tensor[0][1], tensor[1][2], tensor[2][0]]
                    error = max(abs(a-b) for a,b in zip(stress,reconstructed))
                    if i < len(controls) and error > 1e-12:
                        raise RuntimeError(f"{name}: distinct-root reconstruction control failed: {error}")
                    records.append({"routine": name, "optimization": optimization,
                                    "control": i < len(controls),
                                    "stress": stress, "reconstructed": reconstructed,
                                    "max_absolute_error": error,
                                    "xy_symmetry_error": ((reconstructed[0]-reconstructed[1])
                                                          - (stress[0]-stress[1]))})
    output = {"verified": False, "scope": "Inactive-cap spectral identity, not full-deck parity",
              "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "precision_source_sha256": hashlib.sha256(precision.read_bytes()).hexdigest(),
              "routine_sha256": {name: hashlib.sha256(body.encode()).hexdigest()
                                 for name, body in extracted.items()},
              "compiler": subprocess.check_output(["gfortran", "--version"], text=True).splitlines()[0],
              "floating_point_flags": ["-ffp-contract=off", "-frounding-math"],
              "records": records}
    if args.reference:
        output["reference_sha256"] = hashlib.sha256(args.reference.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    for name in names:
        rows = [row for row in records if row["routine"] == name]
        print(name, "worst identity error", max(row["max_absolute_error"] for row in rows),
              "worst X/Y symmetry error", max(abs(row["xy_symmetry_error"]) for row in rows))


if __name__ == "__main__":
    main()
