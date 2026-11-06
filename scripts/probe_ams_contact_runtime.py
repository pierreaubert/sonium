"""Observe original BOXBEAM I7SMS2 inputs and emitted inertia entries."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from audit_ams_runtime import PIN
from probe_ams_timestep import source_provenance


def prepare(vendor, build, scratch):
    scratch.mkdir(parents=True, exist_ok=False)
    relative = "engine/source/interfaces/int07/i7ass3.F";path = build / relative
    before = path.read_bytes()
    pinned = subprocess.check_output(["git", "-C", str(vendor), "show", PIN + ":" + relative])
    compatibility = source_provenance(pinned, before)
    text = before.decode();anchor = "      INTEGER I,K,JG,K0,NBINTER,K1S,J,TAGIGEO"
    assert text.count(anchor) == 1 and "MINIQA_AC" not in text
    text = text.replace(anchor, "      INTEGER MINIQA_AC_U,MINIQA_AC_I,MINIQA_AC_START\n" + anchor)
    anchor = "        DTI=DT2T";assert text.count(anchor) == 1
    guard = "(NOINT==2.OR.NOINT==3).AND.NCYCLE<=2"
    block = '''        MINIQA_AC_START=NISKY_SMS
        IF(''' + guard + ''')THEN
          OPEN(NEWUNIT=MINIQA_AC_U,FILE='miniqa_ams_contact.txt',
     . STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
          DO MINIQA_AC_I=1,JLT
            WRITE(MINIQA_AC_U,'(*(ES26.17E3,1X))')ZERO,
     . DBLE(NCYCLE),DBLE(NOINT),DBLE(ITAB(NSVG(MINIQA_AC_I))),
     . DBLE(ITAB(IX1(MINIQA_AC_I))),DBLE(ITAB(IX2(MINIQA_AC_I))),
     . DBLE(ITAB(IX3(MINIQA_AC_I))),DBLE(ITAB(IX4(MINIQA_AC_I))),
     . DBLE(NSMS(MINIQA_AC_I)),STIF(MINIQA_AC_I),KT(MINIQA_AC_I),
     . C(MINIQA_AC_I),CF(MINIQA_AC_I),H1(MINIQA_AC_I),
     . H2(MINIQA_AC_I),H3(MINIQA_AC_I),H4(MINIQA_AC_I),
     . DTMINS,DTFACS,DTMINS_INT,DTFACS_INT,DTMINI
          ENDDO
          CLOSE(MINIQA_AC_U)
        ENDIF
'''
    text = text.replace(anchor, block + anchor)
    anchor = "     4              KT    ,C     ,CF   ,DTMINI,DTI )";assert text.count(anchor) == 1
    block = '''        IF(''' + guard + ''')THEN
          OPEN(NEWUNIT=MINIQA_AC_U,FILE='miniqa_ams_contact.txt',
     . STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
          DO MINIQA_AC_I=MINIQA_AC_START+1,NISKY_SMS
            WRITE(MINIQA_AC_U,'(*(ES26.17E3,1X))')ONE,
     . DBLE(NCYCLE),DBLE(NOINT),
     . DBLE(ITAB(ISKYI_SMS(MINIQA_AC_I))),
     . DBLE(ITAB(ISKYI_SMS(MINIQA_AC_I+LSKYI_SMS))),
     . MSKYI_SMS(MINIQA_AC_I)
          ENDDO
          CLOSE(MINIQA_AC_U)
        ENDIF
'''
    text = text.replace(anchor, anchor + "\n" + block)
    (scratch / "i7ass3.before.F").write_bytes(before);(scratch / "i7ass3.instrumented.F").write_text(text)
    doc = dict(commit=PIN, full_case_qualified=False, source=relative, compatibility=compatibility,
        before_sha256=hashlib.sha256(before).hexdigest(), instrumented_sha256=hashlib.sha256(text.encode()).hexdigest(),
        scope="Single-thread observation-only actual I7SMS2 inputs and emitted positive-node couplings for both BOXBEAM TYPE7 groups at cycles0-2. No simulation-variable mutation or native trajectory qualification.")
    (scratch / "prepare.json").write_text(json.dumps(doc, indent=2) + "\n");path.write_text(text)
    print("Prepared original TYPE7 AMS inertia input/output observations")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ["vendor", "build", "scratch"]: p.add_argument(n, type=Path)
    a = p.parse_args();prepare(a.vendor, a.build, a.scratch)
