"""Check native TYPE7 combinations against an unmodified I7COR3 source block."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile


def probe(root, native_path):
    path = root / "engine/source/interfaces/int07/i7cor3.F"
    raw = path.read_bytes()
    source = raw.decode()
    start = source.index("        IF(IGSTI<=1)THEN")
    stop = source.index("        IF(INTFRIC > 0)",start)
    block = source[start:stop]
    driver = """      PROGRAM STIFFNESS
      IMPLICIT NONE
      INTEGER IGSTI,JLT,I,L,NI,NSN,NIN,NN,CAND_E(1),CAND_N(1)
      DOUBLE PRECISION STF(1),STFN(1),STIF(1),KMIN,KMAX,EM30,HALF
      TYPE POINTER_FIELD
        DOUBLE PRECISION P(1)
      END TYPE
      TYPE(POINTER_FIELD) STIFI(1)
      JLT=1
      NSN=1
      NIN=1
      CAND_E=1
      CAND_N=1
      STF=100D0
      KMIN=0D0
      KMAX=1D30
      EM30=1D-30
      HALF=.5D0
      DO IGSTI=0,5
        STFN=-400D0
        IF(IGSTI<=1)STFN=1D0
""" + block + """        WRITE(*,'(I4,ES26.17E3)')IGSTI,STIF(1)
      ENDDO
      END
"""
    with tempfile.TemporaryDirectory(prefix="type7-stiffness-") as tmp:
        work = Path(tmp)
        (work/"probe.F").write_text(driver)
        subprocess.run(["gfortran","-O3","-ffp-contract=off","-ffixed-line-length-none",
                        str(work/"probe.F"),"-o",str(work/"probe")],check=True,capture_output=True)
        rows = subprocess.check_output([str(work/"probe")],text=True).splitlines()
    native = json.loads(native_path.read_text())
    if native["case"]!="INTERF/INT_7/igsti/small_boule_igsti" or len(native["stiffness_combinations"])!=6:
        raise ValueError("Wrong native operator fixture")
    controls = []
    for index,line in enumerate(rows):
        flag,value = line.split()
        value = float(value)
        observed = native["stiffness_combinations"][index]
        if int(flag)!=index or not math.isfinite(observed) or abs(observed-value)>1e-12:
            raise ValueError("Native IGSTI combination differs from unmodified source")
        controls.append(dict(formulation=index,source=value,native=observed))
    if len(controls)!=6:
        raise ValueError("Missing IGSTI controls")
    return dict(case=native["case"],verified=False,
                scope="Combination controls only; default nodal multiplier one or signed secondary stiffness. No full-case parity claim.",
                source_sha256=hashlib.sha256(raw).hexdigest(),source_block=block,
                driver=driver,native_operator_sha256=hashlib.sha256(native_path.read_bytes()).hexdigest(),
                controls=controls)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vendor",type=Path)
    parser.add_argument("native_operators",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=probe(args.vendor.resolve(),args.native_operators)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(f"{len(result['controls'])} compiled IGSTI controls passed")
