"""Observe original BOXBEAM plastic-work ledger around the full material call."""
import argparse
import hashlib
import json
from pathlib import Path

from audit_ams_runtime import PIN


def prepare(build, previous, scratch):
    scratch.mkdir(parents=True,exist_ok=False)
    relative="engine/source/elements/shell/coque/cforc3.F";path=build/relative;before=path.read_bytes()
    if before!=(previous/"cforc3.instrumented.F").read_bytes():raise ValueError("Existing shell observations changed")
    text=before.decode();anchor="      INTEGER SDIR_A";assert text.count(anchor)==1 and "MINIQA_BBP" not in text
    text=text.replace(anchor,"      INTEGER MINIQA_BBP_U,MINIQA_BBP_I\n"+anchor)
    def record(tag):
        return '''      IF(MTN==2.AND.(NCYCLE<=2.OR.NCYCLE==100.OR.
     . NCYCLE==1000.OR.NCYCLE==4000))THEN
        OPEN(NEWUNIT=MINIQA_BBP_U,FILE='miniqa_boxbeam_plastic.txt',
     . STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        DO MINIQA_BBP_I=JFT,JLT
          WRITE(MINIQA_BBP_U,'(*(ES26.17E3,1X))')'''+tag+''',
     . DBLE(NCYCLE),DBLE(NGL(MINIQA_BBP_I)),DBLE(GBUF%G_WPLA),
     . GBUF%WPLA(MINIQA_BBP_I),AREA(MINIQA_BBP_I),
     . THK0(MINIQA_BBP_I)
        ENDDO
        CLOSE(MINIQA_BBP_U)
      ENDIF
'''
    anchor="        CALL CMAIN3(TIMERS,";assert text.count(anchor)==1;text=text.replace(anchor,record("ZERO")+anchor)
    anchor="     X    IPART     ,LIPART1     ,IPARTC     )";assert text.count(anchor)==1;text=text.replace(anchor,anchor+"\n"+record("ONE"))
    (scratch/"cforc3.before.F").write_bytes(before);(scratch/"cforc3.instrumented.F").write_text(text)
    doc=dict(commit=PIN,full_case_qualified=False,source=relative,previous_prepare=json.loads((previous/"prepare.json").read_text()),before_sha256=hashlib.sha256(before).hexdigest(),instrumented_sha256=hashlib.sha256(text.encode()).hexdigest(),scope="Observation-only original G_WPLA and complete before/after five-point material plastic work at six epochs;all previous observers retained. No native history/trajectory qualification.")
    (scratch/"prepare.json").write_text(json.dumps(doc,indent=2)+"\n");path.write_text(text)
    print("Prepared original complete shell plastic-work observations")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ["build","previous","scratch"]:p.add_argument(n,type=Path)
    a=p.parse_args();prepare(a.build,a.previous,a.scratch)
