"""Prepare observation-only original LEAK QBAT material/numerical caller controls."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from probe_opencourant_fabric_reference import COMMIT
from probe_opencourant_qbat_velocity import constant_provenance


def prepare(vendor,build_root,scratch):
    scratch.mkdir(parents=True,exist_ok=False)
    relative='engine/source/elements/shell/coqueba/cbaforc3.F';path=build_root/relative
    before=path.read_bytes();pinned=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{relative}'])
    compatibility=constant_provenance(pinned,before)
    (scratch/'before.F').write_bytes(before);shutil.copy2(build_root/'build/engine_linux64_gf',scratch/'engine.before')
    text=before.decode();marker='      INTEGER SDIR_A'
    if text.count(marker)!=1:raise ValueError('QBAT declaration anchor')
    text=text.replace(marker,'      INTEGER MINIQA_UNIT,MINIQA_I\n'+marker)
    marker='          CALL CMAIN3(TIMERS,'
    if text.count(marker)!=1:raise ValueError('QBAT material caller anchor')
    block='''C     MINIQA observation only, preserving all material and force data.
      IF (MTN==19.AND.NCYCLE<=2) THEN
!$OMP CRITICAL(MINIQA_QUAD_CONTROLS)
        OPEN(NEWUNIT=MINIQA_UNIT,FILE='miniqa_quad_controls.txt',
     .    STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        DO MINIQA_I=JFT,JLT
          WRITE(MINIQA_UNIT,'(*(ES26.17E3,1X))')
     .     DBLE(NGL(MINIQA_I)),DBLE(NCYCLE),DBLE(NG),DBLE(NPTTOT),
     .     DBLE(IHBE),DBLE(ISMSTR),DBLE(IDRIL),RHO(MINIQA_I),
     .     NU(MINIQA_I),G(MINIQA_I),A11(MINIQA_I),SSP(MINIQA_I),
     .     SHF(MINIQA_I),AMU(MINIQA_I),GROUP_PARAM%VISC_DM,
     .     THK0(MINIQA_I),CDET(MINIQA_I),AREA(MINIQA_I),
     .     ALPE(MINIQA_I),OFF(MINIQA_I),GBUF%OFF(MINIQA_I)
        ENDDO
        CLOSE(MINIQA_UNIT)
!$OMP END CRITICAL(MINIQA_QUAD_CONTROLS)
      ENDIF
'''
    text=text.replace(marker,block+marker);path.write_text(text);(scratch/'instrumented.F').write_text(text)
    (scratch/'prepare.json').write_text(json.dumps(dict(commit=COMMIT,source=relative,scope='Observation-only QBAT parameters;no physical solver changes or qualification replacement.',compatibility=compatibility,source_sha256=hashlib.sha256(text.encode()).hexdigest()),indent=2)+'\n')
    print('Prepared QBAT caller-control observations')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build_root','scratch']:p.add_argument(name,type=Path)
    a=p.parse_args();prepare(a.vendor,a.build_root,a.scratch)
