"""Prepare observation-only original AMS matrix and DMELC runtime records."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from probe_opencourant_fabric_reference import COMMIT
from probe_opencourant_qbat_velocity import constant_provenance


def prepare(vendor, build, scratch):
    scratch.mkdir(parents=True, exist_ok=False)
    relative = "engine/source/ams/sms_build_mat_2.F"
    path = build / relative
    before = path.read_bytes()
    pinned = subprocess.check_output(["git", "-C", str(vendor), "show", COMMIT + ":" + relative])
    compatibility = constant_provenance(pinned, before)
    text = before.decode()
    assert "MINIQA_AMS" not in text
    anchor = '#include      "com04_c.inc"'
    assert text.count(anchor) == 1
    text = text.replace(anchor, anchor + '\n#include      "com08_c.inc"')
    (scratch / "sms_build_mat_2.before.F").write_bytes(before)
    shutil.copy2(build / "build/engine_linux64_gf", scratch / "engine.before")
    anchor = "      DATA ILOC4/1,3,6,5/"
    assert text.count(anchor) == 1
    declaration = """      INTEGER MINIQA_AMS_UNIT,MINIQA_AMS_I,MINIQA_AMS_J,
     . MINIQA_AMS_NG,MINIQA_AMS_IE,MINIQA_AMS_K,MINIQA_AMS_N
"""
    text = text.replace(anchor, declaration + anchor)
    anchor = "c-----------\n      RETURN\n      END"
    assert text.count(anchor) == 1
    observation = """C     MINIQA_AMS observation only; no matrix or state mutation.
      IF(ITASK==0.AND.NSPMD==1.AND.NCYCLE<=2)THEN
        OPEN(NEWUNIT=MINIQA_AMS_UNIT,FILE='miniqa_ams_matrix.txt',
     .    STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        WRITE(MINIQA_AMS_UNIT,'(*(ES26.17E3,1X))')-ONE,
     .    DBLE(NCYCLE),TT,DT1,DT2,DBLE(NUMNOD),DBLE(IDTMINS),
     .    DBLE(IDTMINS_INT),DBLE(IPARIT),DBLE(NINDX1_SMS),
     .    DBLE(NINDX2_SMS)
        DO MINIQA_AMS_I=1,NUMNOD
          WRITE(MINIQA_AMS_UNIT,'(*(ES26.17E3,1X))')ZERO,
     .      DBLE(NCYCLE),TT,DBLE(ITAB(MINIQA_AMS_I)),
     .      MS(MINIQA_AMS_I),MS0(MINIQA_AMS_I),
     .      DBLE(NATIV_SMS(MINIQA_AMS_I)),
     .      DBLE(NODXI_SMS(MINIQA_AMS_I)),DIAG_SMS(MINIQA_AMS_I),
     .      DBLE(WEIGHT(MINIQA_AMS_I)),
     .      (X(MINIQA_AMS_K,MINIQA_AMS_I),MINIQA_AMS_K=1,3),
     .      (V(MINIQA_AMS_K,MINIQA_AMS_I),MINIQA_AMS_K=1,3)
          DO MINIQA_AMS_J=JAD_SMS(MINIQA_AMS_I),
     .                  JAD_SMS(MINIQA_AMS_I+1)-1
            MINIQA_AMS_N=ABS(JDI_SMS(MINIQA_AMS_J))
            WRITE(MINIQA_AMS_UNIT,'(*(ES26.17E3,1X))')ONE,
     .        DBLE(NCYCLE),TT,DBLE(ITAB(MINIQA_AMS_I)),
     .        DBLE(ITAB(MINIQA_AMS_N)),LT_SMS(MINIQA_AMS_J)
          ENDDO
          DO MINIQA_AMS_J=JADI_SMS(MINIQA_AMS_I),
     .                  JADI_SMS(MINIQA_AMS_I+1)-1
            MINIQA_AMS_N=ABS(JDII_SMS(MINIQA_AMS_J))
            WRITE(MINIQA_AMS_UNIT,'(*(ES26.17E3,1X))')THREE,
     .        DBLE(NCYCLE),TT,DBLE(ITAB(MINIQA_AMS_I)),
     .        DBLE(ITAB(MINIQA_AMS_N)),LTI_SMS(MINIQA_AMS_J)
          ENDDO
        ENDDO
        DO MINIQA_AMS_NG=1,NGROUP
          IF(IPARG(5,MINIQA_AMS_NG)/=3)CYCLE
          DO MINIQA_AMS_J=1,IPARG(2,MINIQA_AMS_NG)
            MINIQA_AMS_IE=IPARG(3,MINIQA_AMS_NG)+MINIQA_AMS_J
            WRITE(MINIQA_AMS_UNIT,'(*(ES26.17E3,1X))')TWO,
     .        DBLE(NCYCLE),TT,DBLE(MINIQA_AMS_IE),
     .        DBLE(IPARG(1,MINIQA_AMS_NG)),
     .        DBLE(IPARG(23,MINIQA_AMS_NG)),
     .        DBLE(IPARG(6,MINIQA_AMS_NG)),
     .        DBLE(TAGREL_SMS(MINIQA_AMS_NG)),DMELC(MINIQA_AMS_IE),
     .        ELBUF_TAB(MINIQA_AMS_NG)%GBUF%OFF(MINIQA_AMS_J),
     .        (DBLE(ITAB(IXC(1+MINIQA_AMS_K,MINIQA_AMS_IE))),
     .         MINIQA_AMS_K=1,4)
          ENDDO
        ENDDO
        CLOSE(MINIQA_AMS_UNIT)
        IF(NCYCLE==0)THEN
          OPEN(NEWUNIT=MINIQA_AMS_UNIT,FILE='miniqa_ams_inertia.txt',
     .      STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
          DO MINIQA_AMS_I=1,NUMNOD
            WRITE(MINIQA_AMS_UNIT,'(*(ES26.17E3,1X))')
     .        DBLE(ITAB(MINIQA_AMS_I)),MS(MINIQA_AMS_I),
     .        IN(MINIQA_AMS_I)
          ENDDO
          CLOSE(MINIQA_AMS_UNIT)
        ENDIF
      ENDIF
"""
    text = text.replace(anchor, observation + anchor)
    path.write_text(text)
    (scratch / "sms_build_mat_2.instrumented.F").write_text(text)
    (scratch / "prepare.json").write_text(json.dumps(dict(commit=COMMIT,full_case_qualified=False,
        compatibility=compatibility,source=relative,before_sha256=hashlib.sha256(before).hexdigest(),
        instrumented_sha256=hashlib.sha256(text.encode()).hexdigest(),
        scope="Single-thread observation-only first-three-cycle AMS matrix,physical masses,native tags and actual quad increments;no case qualification."),indent=2)+"\n")
    print("Prepared observation-only AMS runtime matrix and mass-increment records")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ["vendor","build","scratch"]: parser.add_argument(name,type=Path)
    a=parser.parse_args();prepare(a.vendor,a.build,a.scratch)
