"""Prepare observation-only first-three-cycle BOXBEAM CHVIS3 records."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from audit_ams_runtime import PIN
from probe_ams_timestep import source_provenance


def prepare(vendor, build, scratch):
    scratch.mkdir(parents=True, exist_ok=False)
    relative = "engine/source/elements/shell/coque/chvis3.F"
    path = build / relative
    before = path.read_bytes()
    pinned = subprocess.check_output(["git", "-C", str(vendor), "show", PIN + ":" + relative])
    compatibility = source_provenance(pinned, before)
    text = before.decode()
    anchor = '#include      "com04_c.inc"'
    assert text.count(anchor) == 1 and "MINIQA_BB" not in text
    text = text.replace(anchor, anchor + '\n#include      "com01_c.inc"')
    anchor = "      EHOURT = ZERO"
    assert text.count(anchor) == 1
    text = text.replace(anchor, "      INTEGER MINIQA_BB_UNIT,MINIQA_BB_I\n" + anchor)
    entry = '''C     MINIQA_BB observation only; no physical or solver state mutation.
      IF(IDTMINS==2.AND.NCYCLE<=2)THEN
        OPEN(NEWUNIT=MINIQA_BB_UNIT,FILE='miniqa_boxbeam_chvis.txt',
     .    STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        DO MINIQA_BB_I=JFT,JLT
          WRITE(MINIQA_BB_UNIT,'(*(ES26.17E3,1X))')ZERO,
     .    DBLE(NCYCLE),DBLE(NFT+MINIQA_BB_I),
     .    DBLE(IHBE),DBLE(ISMSTR),DBLE(IGTYP),DBLE(IGMAT),
     .    DBLE(NADMESH),DBLE(IDTMINS),
'''
    fields = ["RHO", "THK0", "YM", "NU", "AREA", "PX1", "PX2", "PY1", "PY2", "VHX", "VHY",
              "DT1C", "H1", "H2", "H3", "SSP", "A11", "ALPE", "VISCMX", "OFF"]
    values = [f"{name}(MINIQA_BB_I)" for name in fields]
    values += ["HELAS", "HVISC", "HVLIN", "STI(MINIQA_BB_I)", "SHF(MINIQA_BB_I)"]
    values += [f"SRH{n}(MINIQA_BB_I)" for n in [1, 2, 3]]
    values += [f"{prefix}{n}(MINIQA_BB_I)" for prefix in ["VX", "VY", "VZ", "RX", "RY"] for n in range(1, 5)]
    values += [f"HOUR(MINIQA_BB_I,{n})" for n in range(1, 6)]
    values += ["EANI(NFT+NUMELS+MINIQA_BB_I)"]
    entry += "\n".join("     .    " + v + ("," if i < len(values)-1 else "") for i, v in enumerate(values))
    entry += "\n        ENDDO\n        CLOSE(MINIQA_BB_UNIT)\n      ENDIF\n"
    text = text.replace(anchor, anchor + "\n" + entry)
    exit = '''      IF(IDTMINS==2.AND.NCYCLE<=2)THEN
        OPEN(NEWUNIT=MINIQA_BB_UNIT,FILE='miniqa_boxbeam_chvis.txt',
     .    STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        DO MINIQA_BB_I=JFT,JLT
          WRITE(MINIQA_BB_UNIT,'(*(ES26.17E3,1X))')ONE,
     .    DBLE(NCYCLE),DBLE(NFT+MINIQA_BB_I),
'''
    names = ["H11", "H12", "H13", "H21", "H22", "H23", "H31", "H32", "H33",
             "B11", "B12", "B13", "B14", "B21", "B22", "B23", "B24"]
    values = [f"{name}(MINIQA_BB_I)" for name in names]
    values += [f"HOUR(MINIQA_BB_I,{n})" for n in range(1, 6)]
    values += ["STI(MINIQA_BB_I)", "STIR(MINIQA_BB_I)", "EANI(NFT+NUMELS+MINIQA_BB_I)"]
    exit += "\n".join("     .    " + v + ("," if i < len(values)-1 else "") for i, v in enumerate(values))
    exit += "\n        ENDDO\n        CLOSE(MINIQA_BB_UNIT)\n      ENDIF\n"
    anchor = "      RETURN\n      END"
    assert text.count(anchor) == 1
    text = text.replace(anchor, exit + anchor)
    (scratch / "chvis3.before.F").write_bytes(before)
    (scratch / "chvis3.instrumented.F").write_text(text)
    doc = dict(commit=PIN, full_case_qualified=False, compatibility=compatibility, source=relative,
               before_sha256=hashlib.sha256(before).hexdigest(), instrumented_sha256=hashlib.sha256(text.encode()).hexdigest(),
               scope="Observation-only original CHVIS3 input/output histories,force contributions,stiffness and work;no physical state mutation or native case qualification.")
    (scratch / "prepare.json").write_text(json.dumps(doc, indent=2) + "\n")
    path.write_text(text)
    print("Prepared observation-only original BOXBEAM CHVIS3 records")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["vendor", "build", "scratch"]: p.add_argument(name, type=Path)
    a = p.parse_args();prepare(a.vendor, a.build, a.scratch)
