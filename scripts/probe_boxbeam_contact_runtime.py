"""Observe both original BOXBEAM TYPE7 groups and six force epochs."""
import argparse
import hashlib
import json
from pathlib import Path

from audit_ams_runtime import PIN


def prepare(build, legacy, scratch):
    scratch.mkdir(parents=True, exist_ok=False)
    proof = json.loads((legacy / "prepare.json").read_text())
    result = dict(commit=PIN, full_case_qualified=False, legacy_prepare=proof, files={},
        scope="Single-thread observation-only original TYPE7 processed topology/defaults for both BOXBEAM groups and complete force/coefficient outputs at six epochs. Existing observers retained. No native trajectory qualification.")
    main = "engine/source/interfaces/int07/i7mainf.F"
    force = "engine/source/interfaces/int07/i7for3.F"
    for relative, key in [(main, "main_sha256"), (force, "force_sha256")]:
        before = (build / relative).read_bytes()
        if hashlib.sha256(before).hexdigest() != proof[key]:
            raise ValueError("Existing TYPE7 observation provenance changed:" + relative)
        (scratch / (Path(relative).stem + ".before.F")).write_bytes(before)
    text = (build / main).read_text();anchor = "      INTEGER :: NSN, NTY, NOINT"
    assert text.count(anchor) == 1 and "MINIQA_BBC" not in text
    text = text.replace(anchor, "      INTEGER MINIQA_BBC_U,MINIQA_BBC_I,MINIQA_BBC_J,\n     . MINIQA_BBC_N(4)\n      my_real MINIQA_BBC_G\n" + anchor)
    anchor = "C--- Corresponding Friction model";assert text.count(anchor) == 1
    block = '''      IF((NOINT==2.OR.NOINT==3).AND.NCYCLE==0)THEN
        OPEN(NEWUNIT=MINIQA_BBC_U,FILE='miniqa_boxbeam_contact_topology.txt',
     . STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        WRITE(MINIQA_BBC_U,'(*(ES26.17E3,1X))')-ONE,
     . DBLE(NCYCLE),DBLE(NOINT),DBLE(NSN),DBLE(NRTM),
     . DBLE(IGAP),DBLE(INACTI),DBLE(IGSTI),DBLE(IVIS2),
     . DBLE(ITIED),DBLE(IBAG),GAP,GAPMIN,GAPMAX,KMIN,KMAX,
     . STIGLO,FRIC,VISC,VISCF
        DO MINIQA_BBC_I=1,NRTM
          DO MINIQA_BBC_J=1,4
            MINIQA_BBC_N(MINIQA_BBC_J)=INTBUF_TAB%IRECTM(
     .       4*(MINIQA_BBC_I-1)+MINIQA_BBC_J)
          ENDDO
          MINIQA_BBC_G=ZERO
          IF(IGAP/=0)MINIQA_BBC_G=INTBUF_TAB%GAP_M(MINIQA_BBC_I)
          WRITE(MINIQA_BBC_U,'(*(ES26.17E3,1X))')ZERO,
     . DBLE(NCYCLE),DBLE(NOINT),DBLE(MINIQA_BBC_I),
     . (DBLE(ITAB(MINIQA_BBC_N(MINIQA_BBC_J))),MINIQA_BBC_J=1,4),
     . INTBUF_TAB%STFM(MINIQA_BBC_I),MINIQA_BBC_G
        ENDDO
        DO MINIQA_BBC_I=1,NSN
          MINIQA_BBC_N(1)=INTBUF_TAB%NSV(MINIQA_BBC_I)
          MINIQA_BBC_G=ZERO
          IF(IGAP/=0)MINIQA_BBC_G=INTBUF_TAB%GAP_S(MINIQA_BBC_I)
          WRITE(MINIQA_BBC_U,'(*(ES26.17E3,1X))')ONE,
     . DBLE(NCYCLE),DBLE(NOINT),DBLE(ITAB(MINIQA_BBC_N(1))),
     . INTBUF_TAB%STFNS(MINIQA_BBC_I),MINIQA_BBC_G
        ENDDO
        CLOSE(MINIQA_BBC_U)
      ENDIF
'''
    text = text.replace(anchor, block + anchor)
    (build / main).write_text(text)
    text = (build / force).read_text();anchor = "      INTEGER NELTST,ITYPTST,JLT,IBCC,IBCM,IBCS,IVIS2,INACTI,IBAG,NIN,"
    assert text.count(anchor) == 1 and "MINIQA_BBC" not in text
    text = text.replace(anchor, "      INTEGER MINIQA_BBC_U,MINIQA_BBC_I\n" + anchor)
    start = text.index("        FX1(I)=FXI(I)*H1(I)");anchor = "      IF (NSPMD>1) THEN"
    location = text.index(anchor, start)
    fields = ["DBLE(NCYCLE)", "DBLE(NOINT)", "TT", "DT1"]
    fields += [f"DBLE(ITAB({n}(MINIQA_BBC_I)))" for n in ["NSVG", "IX1", "IX2", "IX3", "IX4"]]
    fields += [f"{n}(MINIQA_BBC_I)" for n in ["PENE", "GAPV", "STIF", "FNI", "H1", "H2", "H3", "H4", "N1", "N2", "N3", "FXI", "FYI", "FZI"]]
    fields += [f"F{a}{i}(MINIQA_BBC_I)" for i in range(1, 5) for a in ["X", "Y", "Z"]]
    fields += [f"{n}(MINIQA_BBC_I)" for n in ["MSI", "VN", "KT", "C", "CF"]]
    assert len(fields) == 40
    block = '''      IF((NOINT==2.OR.NOINT==3).AND.(NCYCLE<=2.OR.
     . NCYCLE==100.OR.NCYCLE==1000.OR.NCYCLE==4000))THEN
        OPEN(NEWUNIT=MINIQA_BBC_U,FILE='miniqa_boxbeam_contact_forces.txt',
     . STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        DO MINIQA_BBC_I=1,JLT
          WRITE(MINIQA_BBC_U,'(*(ES26.17E3,1X))')
'''
    block += "\n".join("     . " + field + ("," if i < 39 else "") for i, field in enumerate(fields))
    block += "\n        ENDDO\n        CLOSE(MINIQA_BBC_U)\n      ENDIF\n"
    text = text[:location] + block + text[location:];(build / force).write_text(text)
    for relative in [main, force]:
        data = (build / relative).read_bytes();(scratch / (Path(relative).stem + ".instrumented.F")).write_bytes(data)
        result["files"][relative] = dict(before_sha256=hashlib.sha256((scratch / (Path(relative).stem + ".before.F")).read_bytes()).hexdigest(), instrumented_sha256=hashlib.sha256(data).hexdigest())
    (scratch / "prepare.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Prepared both original BOXBEAM contact groups and six force epochs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ["build", "legacy", "scratch"]: p.add_argument(n, type=Path)
    a = p.parse_args();prepare(a.build, a.legacy, a.scratch)
