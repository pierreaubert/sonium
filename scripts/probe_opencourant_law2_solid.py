"""Probe unchanged explicit isotropic M2LAW blocks, excluding pressure and element assembly."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("vendor", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--shear", type=float, default=35.)
parser.add_argument("--commit")
args = parser.parse_args()
source = args.vendor / "engine/source/materials/mat/mat002/m2law.F"
raw = (subprocess.check_output(["git", "-C", str(args.vendor), "show",
                              f"{args.commit}:engine/source/materials/mat/mat002/m2law.F"])
       if args.commit else source.read_bytes())
text = raw.decode()
predictor = text[text.index("      DO I=1,NEL\n        P  ="):]
predictor = predictor[:predictor.index("      ENDDO") + len("      ENDDO")]
hardening = text[text.index("        IF(CN==ONE) THEN"):text.index("      ELSE     ! kinematic hardening")]
correction = text[text.index("        DO I=1,NEL\n          SCALE="):]
correction = correction[:correction.index("        ENDDO") + len("        ENDDO")]
blocks = [predictor, hardening, correction]
header = """      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER, PARAMETER :: NEL=1
      INTEGER I
      REAL*8, PARAMETER :: ZERO=0D0,ONE=1D0,TWO=2D0,
     . THREE=3D0,HALF=.5D0,THIRD=1D0/3D0,EM15=1D-15,
     . ONEP333=4D0/3D0
      REAL*8 SIG(1,6),EPXE(1),G(1),D1(1),D2(1),D3(1),
     . D4(1),D5(1),D6(1),SSP(1),DAV(1),AJ2(1),AK(1),
     . QH(1),EPD(1),CA(1),SIGMX(1),SIGY(1),DPLA(1),
     . P,G1,G2,DT1,BULK,RHO0,CB,CN,EPMX,FISOKIN,SCALE
      READ(*,*)G,CA,CB,CN,SIGMX,EPXE
      READ(*,*)SIG,D1,D2,D3,D4,D5,D6
      DT1=1;BULK=1;RHO0=1;EPD=1;EPMX=1D30;FISOKIN=0
"""
records = []
with tempfile.TemporaryDirectory(prefix="law2-solid-") as tmp:
    root = Path(tmp)
    (root / "probe.f").write_text(header + "\n".join(blocks) + "\n      WRITE(*,'(8ES25.16)')SIG,DPLA,SIGY\n      END\n")
    subprocess.run(["gfortran", "-ffixed-line-length-none", str(root / "probe.f"),
                    "-o", str(root / "probe")], check=True)
    for ep in [0., .0001, .05, .5]:
        for strain in [[.01, -.003, .002, .004, 0., 0.], [0., 0., 0., .01, -.02, .003],
                       [.01, .01, .01, 0., 0., 0.], [-.001, .0005, .0005, 0., 0., 0.]]:
            stress = [.1, -.05, -.05, .02, 0., 0.]
            params = [args.shear, .15, .2, .6, 1e30, ep]
            data = " ".join(map(str, params)) + "\n" + " ".join(map(str, stress + strain)) + "\n"
            output = list(map(float, subprocess.run([str(root / "probe")], input=data,
                text=True, capture_output=True, check=True).stdout.split()))
            assert len(output) == 8
            records.append({"plastic_strain": ep, "stress": stress, "increment": strain,
                "expected_deviator": output[:6], "expected_plastic_increment": output[6],
                "expected_previous_yield": output[7]})
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps({"verified": False,
    "description": "Unchanged M2LAW predictor/isotropic-hardening/explicit-correction blocks in a scalar harness; no pressure, rotation, failure or element parity claim.",
    "source_sha256": hashlib.sha256(raw).hexdigest(),
    "source_commit": args.commit, "shear": args.shear,
    "block_sha256": [hashlib.sha256(b.encode()).hexdigest() for b in blocks],
    "records": records}, indent=2) + "\n")
print(f"Retained {len(records)} M2LAW deviatoric probes")
