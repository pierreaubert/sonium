"""Probe unchanged I25DST3_22 front/back arbitration; not transient certification."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("vendor", type=Path)
p.add_argument("output", type=Path)
args = p.parse_args()
source = args.vendor / "engine/source/interfaces/int25/i25dst3_22.F"
s = source.read_text()
start = s.index("        IA    = SUBTRIA(I)")
end = s.index("\nc        if(itab", start)
block = s[start:end]
program = """      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER I,IA,IB,L,IT,SUBTRIA(1),SUBTRIB(1),CAND_E(1),
     . ISHEL(1),FAR(1),FARA(1,4),FARB(1,4),ITPERM(4)
      REAL*8 PENAX,PENBX,PENA(1,4),PENB(1,4),PENT(1),
     . LBS(1),LCS(1),LBP(1,4),LCP(1,4)
      REAL*8,PARAMETER::ZERO=0D0
      DATA ITPERM/1,4,3,2/
      I=1;CAND_E=7;ISHEL=19;FARA=1;FARB=2
      LBP(1,:)=(/.1D0,.2D0,.3D0,.4D0/)
      LCP(1,:)=(/.8D0,.6D0,.4D0,.2D0/)
      LBS=0;LCS=0;FAR=0
      READ(*,*)SUBTRIA,SUBTRIB,PENAX,PENBX
      PENA=PENAX;PENB=PENBX
""" + block + """
      WRITE(*,*)SUBTRIA,CAND_E,PENT,LBS,LCS,FAR
      END
"""
records = []
with tempfile.TemporaryDirectory(prefix="type25-sides-") as tmp:
    root = Path(tmp)
    (root / "probe.f").write_text(program)
    subprocess.run(["gfortran", "-ffixed-line-length-none", str(root / "probe.f"), "-o", str(root / "probe")], check=True)
    for ia, ib, pa, pb in itertools.product(range(5), range(5), [0., .1, .2], [0., .1, .2]):
        data = f"{ia} {ib} {pa} {pb}\n"
        result = subprocess.run([str(root / "probe")], input=data, text=True, capture_output=True, check=True)
        records.append(dict(input=[ia, ib, pa, pb], expected=list(map(float, result.stdout.split()))))
args.output.write_text(json.dumps(dict(verified=False, description=__doc__, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), block_sha256=hashlib.sha256(block.encode()).hexdigest(), records=records), indent=2) + "\n")
print(f"Retained {len(records)} side arbitration cases")
