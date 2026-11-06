"""Prepare observation-only selected-TR3 timestep controls in a diagnostic source tree."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from probe_opencourant_fabric_reference import COMMIT
from probe_opencourant_qbat_velocity import constant_provenance


def prepare(vendor, build_root, scratch):
    scratch.mkdir(parents=True, exist_ok=False)
    relative='engine/source/elements/sh3n/coque3n/c3dt3.F'
    path=build_root/relative;before=path.read_bytes()
    pinned=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{relative}'])
    compatibility=constant_provenance(pinned,before)
    (scratch/'before.F').write_bytes(before)
    shutil.copy2(build_root/'build/engine_linux64_gf',scratch/'engine.before')
    text=before.decode()
    # The original routine does not need the cycle counter. Declare its shared
    # common block only for this bounded observation; do not invent a local copy.
    text=text.replace('#include      "com08_c.inc"', '#include      "com08_c.inc"\n#include      "com01_c.inc"')
    marker='      my_real DT(MVSIZ)'
    if text.count(marker)!=1:raise ValueError('Unexpected C3DT3 declaration')
    text=text.replace(marker,'      INTEGER MINIQA_UNIT,MINIQA_I\n'+marker)
    marker='      DO I=JFT,JLT\n        VISCMX(I) = SQRT'
    if text.count(marker)!=1:raise ValueError('Unexpected C3DT3 entry')
    block='''C     MINIQA observation only; no timestep or force changes.
      IF (MTN==19.AND.IGTYP==9.AND.NCYCLE<=2) THEN
!$OMP CRITICAL(MINIQA_TR3_TIMESTEP)
        OPEN(NEWUNIT=MINIQA_UNIT,FILE='miniqa_tr3_timestep.txt',
     .    STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        DO MINIQA_I=JFT,JLT
          WRITE(MINIQA_UNIT,'(*(ES26.17E3,1X))')
     .     DBLE(NGL(MINIQA_I)),DBLE(NCYCLE),DBLE(NODADT),
     .     DBLE(IDTMINS),DBLE(IDTMIN(7)),DBLE(G_DT),DBLE(JSMS),
     .     DBLE(MTN),DBLE(IGTYP),DTFAC1(7),ZEP81,DTMIN1(7),
     .     VISCMX(MINIQA_I),ALDT(MINIQA_I),ALPE(MINIQA_I),
     .     SSP(MINIQA_I),A1(MINIQA_I),G(MINIQA_I),
     .     THK0(MINIQA_I),AREA(MINIQA_I),OFF(MINIQA_I),
     .     OFFG(MINIQA_I),ZOFFSET(MINIQA_I),SHF(MINIQA_I)
        ENDDO
        CLOSE(MINIQA_UNIT)
!$OMP END CRITICAL(MINIQA_TR3_TIMESTEP)
      ENDIF
'''
    text=text.replace(marker,block+marker);path.write_text(text)
    (scratch/'instrumented.F').write_text(text)
    doc=dict(commit=COMMIT,scope='Observation-only C3DT3 entry controls; no qualification or source-reference replacement.',source=relative,
             compatibility=compatibility,source_sha256=hashlib.sha256(text.encode()).hexdigest(),
             prior_engine_sha256=hashlib.sha256((scratch/'engine.before').read_bytes()).hexdigest())
    (scratch/'prepare.json').write_text(json.dumps(doc,indent=2)+'\n')
    print('Prepared observation-only C3DT3 control trace')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build_root','scratch']:p.add_argument(name,type=Path)
    a=p.parse_args();prepare(a.vendor,a.build_root,a.scratch)
