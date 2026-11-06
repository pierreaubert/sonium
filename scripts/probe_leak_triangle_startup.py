"""Build observational DKT startup instrumentation in an existing diagnostic tree."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from probe_opencourant_fabric_reference import COMMIT
from probe_opencourant_qbat_velocity import constant_provenance


def prepare(vendor,build_root,scratch,formulation):
    scratch.mkdir(parents=True,exist_ok=False)
    relative=('engine/source/elements/sh3n/coquedk/cdkforc3.F' if formulation=='dkt'
              else 'engine/source/elements/sh3n/coque3n/c3forc3.F')
    path=build_root/relative
    original=path.read_bytes()
    pinned=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{relative}'])
    compatibility=constant_provenance(pinned,original)
    (scratch/'cdkforc3.before.F').write_bytes(original)
    binary=build_root/'build/engine_linux64_gf'
    shutil.copy2(binary,scratch/'engine.before')
    text=original.decode()
    marker='      DATA A_HAMMER /' if formulation=='dkt' else '      GBUF   => ELBUF_STR%GBUF'
    assert text.count(marker)==1
    text=text.replace(marker,'      INTEGER MINIQA_UNIT,MINIQA_I\n'+marker)
    def trace(label):
        return f'''C     MINIQA observational startup fields, without changes to solver data.
      IF (NCYCLE<=2) THEN
!$OMP CRITICAL(MINIQA_DKT_STARTUP)
        OPEN(NEWUNIT=MINIQA_UNIT,FILE='miniqa_dkt_startup.txt',
     .    STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        DO MINIQA_I=JFT,JLT
          WRITE(MINIQA_UNIT,'(*(ES26.17E3,1X))')DBLE({label}),
     .      DBLE(NCYCLE),TT,DT1,DBLE(NG),DBLE(ISMSTR),DBLE(NGL(MINIQA_I)),
     .      GBUF%STRA(MINIQA_I+KK(1:3)),
     .      GBUF%STRPG(PTS-1+MINIQA_I+KK(1:3)),
     .      GBUF%FORPG(PTF-1+MINIQA_I+KK(1:3)),
     .      GBUF%SIGI(MINIQA_I+KK(1:3))
        ENDDO
        CLOSE(MINIQA_UNIT)
!$OMP END CRITICAL(MINIQA_DKT_STARTUP)
      ENDIF
'''
    before='       CALL CMAIN3(TIMERS,' if formulation=='dkt' else '        CALL CMAIN3(TIMERS,'
    after='        CALL CDKFINT3(JFT,JLT,VOL0' if formulation=='dkt' else '      CALL C3FINT3(JFT'
    assert text.count(before)==1 and text.count(after)==1
    def actual_trace(label):
        block=trace(label)
        if formulation=='tr3':
            block=block.replace('GBUF%STRPG(PTS-1+MINIQA_I+KK(1:3))','GBUF%STRA(MINIQA_I+KK(1:3))')
            block=block.replace('GBUF%FORPG(PTF-1+MINIQA_I+KK(1:3))','GBUF%FOR(MINIQA_I+KK(1:3))')
            block=block.replace('DBLE(NCYCLE),TT,DT1,','DBLE(NCYCLE),DT1,')
            block=block.replace('KK(1:3)','(/0,NEL,2*NEL/)')
        return block
    text=text.replace(before,actual_trace(0)+before).replace(after,actual_trace(1)+after)
    path.write_text(text)
    (scratch/'cdkforc3.instrumented.F').write_text(text)
    result=dict(scope='Observational instrumented engine only; no qualification reference replacement.',commit=COMMIT,
                source=relative,formulation=formulation,compatibility=compatibility,source_sha256=hashlib.sha256(text.encode()).hexdigest(),
                prior_engine_sha256=hashlib.sha256((scratch/'engine.before').read_bytes()).hexdigest(),build_root=str(build_root))
    (scratch/'prepare.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f'Prepared observation-only {formulation} startup instrumentation')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['vendor','build_root','scratch']:p.add_argument(n,type=Path)
    p.add_argument('--formulation',choices=['tr3','dkt'],default='tr3')
    a=p.parse_args();prepare(a.vendor,a.build_root,a.scratch,a.formulation)
