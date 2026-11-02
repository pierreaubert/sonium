"""Isolate TYPE7 velocity/force interpolation in an unmodified source block.

This is an operator diagnostic, not a replacement onefile reference or a
physical energy certification. A prescribed force makes the interpolation
identity independent of the penalty and damping constitutive choices.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def probe(root):
    source = root / "engine/source/interfaces/int07/i7for3.F"
    raw = source.read_bytes()
    text = raw.decode()
    start = text.index("        VX(I) = VXI(I)")
    stop = text.index("      END DO", start)
    block = text[start:stop]
    if block.count("H0 = -.25") != 1 or "IF(IX3(I)==IX4(I))H0 = ZERO" not in block:
        raise ValueError("Unrecognized source interpolation branch")
    declarations = """      PROGRAM TYPE7_POWER
      IMPLICIT NONE
      INTEGER I,K,J,D,IX1(1),IX2(1),IX3(1),IX4(1)
      DOUBLE PRECISION V(3,4),VXI(1),VYI(1),VZI(1),
     . VX(1),VY(1),VZ(1),VN(1),N1(1),N2(1),N3(1),
     . H1(1),H2(1),H3(1),H4(1),H0,ZERO,F(3),POWER
      ZERO=0D0
      I=1
      IX1=1
      IX2=2
      IX3=3
      IX4=4
      N1=0D0
      N2=0D0
      N3=1D0
      F(1)=0D0
      F(2)=0D0
      F(3)=1D0
      DO K=1,15
        V=0D0
        VXI=0D0
        VYI=0D0
        VZI=0D0
        IF(K<=12)THEN
          J=(K-1)/3+1
          D=MOD(K-1,3)+1
          V(D,J)=1D0
        ELSEIF(K==13)THEN
          VXI=1D0
        ELSEIF(K==14)THEN
          VYI=1D0
        ELSE
          VZI=1D0
        ENDIF
C     East fan: barycentric [0.997,0.0025,0.0005].
        H1=.24925D0
        H2=.25175D0
        H3=.24975D0
        H4=.24925D0
"""
    tail = """        POWER=VZI(1)-H1(1)*V(3,1)-H2(1)*V(3,2)
     .                   -H3(1)*V(3,3)-H4(1)*V(3,4)
        WRITE(*,'(I4,7ES26.17E3)')K,VN(1),POWER,
     .       POWER-VN(1),H1(1),H2(1),H3(1),H4(1)
      ENDDO
      END
"""
    driver = declarations + block + tail
    with tempfile.TemporaryDirectory(prefix="type7-power-") as tmp:
        path = Path(tmp)
        (path / "probe.F").write_text(driver)
        subprocess.run(["gfortran", "-O3", "-ffp-contract=off",
                        "-ffixed-line-length-none", str(path / "probe.F"),
                        "-o", str(path / "probe")], check=True, capture_output=True)
        output = subprocess.check_output([str(path / "probe")], text=True)
    rows = []
    for line in output.splitlines():
        columns = line.split()
        k = int(columns[0])
        relative, power, defect, *weights = map(float, columns[1:])
        rows.append(dict(basis=k, constitutive_power=relative,
                         nodal_power=power, interpolation_defect=defect,
                         corrected_weights=weights))
    raw_weights = [.24925, .25175, .24975, .24925]
    for row in rows:
        k = row["basis"]
        expected = -raw_weights[(k-1)//3] if k <= 12 and k % 3 == 0 else float(k == 15)
        if abs(row["constitutive_power"]-expected) > 1e-14:
            raise ValueError("Unexpected unmodified source velocity interpolation")
        if abs(sum(row["corrected_weights"])-1.) > 1e-14:
            raise ValueError("Force balance failed")
    # Alternating master motion: corrected force has zero work, while the
    # original geometric interpolation changes separation. Reverse motion
    # reverses the defect: this cannot be positive physical dissipation.
    alternating = [1., -1., 1., -1.]
    original_rate = -sum(w*v for w, v in zip(raw_weights, alternating))
    corrected_rate = -sum(w*v for w, v in zip(rows[0]["corrected_weights"], alternating))
    if abs(original_rate-.002) > 1e-14 or abs(corrected_rate) > 1e-14:
        raise ValueError("Alternating-mode control failed")
    return dict(case="onefile_rad", verified=False, physical_work_certified=False,
                source_sha256=hashlib.sha256(raw).hexdigest(),
                source_block=block, driver=driver, basis_checks=rows,
                alternating_mode=dict(unit_force_constitutive_power=original_rate,
                                      unit_force_nodal_power=corrected_rate,
                                      defect=corrected_rate-original_rate,
                                      reversed_motion_defect=original_rate-corrected_rate),
                conclusion="Unmodified TYPE7 corrects force weights after velocity interpolation. The signed power mismatch survives timestep refinement; it is not physical dissipation. No reference or native force law was changed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vendor", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = probe(args.vendor.resolve())
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result["alternating_mode"], indent=2))
