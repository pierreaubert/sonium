"""Prepare observation-only original ordinary-shell CDT3 input/output controls."""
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
    relative='engine/source/elements/shell/coque/cdt3.F';path=build_root/relative
    before=path.read_bytes();pinned=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{relative}'])
    identity=constant_provenance(pinned,before)
    (scratch/'before.F').write_bytes(before);shutil.copy2(build_root/'build/engine_linux64_gf',scratch/'engine.before')
    text=before.decode();marker='      INTEGER  J, I, IDT'
    if text.count(marker)!=1:raise ValueError('CDT declaration anchor')
    text=text.replace(marker,'      INTEGER MINIQA_UNIT,MINIQA_I\n      my_real MINIQA_DT\n'+marker)
    def trace(stage):
        dt='DTEL(MINIQA_I)' if stage==1 else 'ZERO'
        return f'''C     MINIQA CDT3 observation only;no timestep or stiffness changes.
      IF(NCYCLE<=2)THEN
!$OMP CRITICAL(MINIQA_CDT_CONTROLS)
        OPEN(NEWUNIT=MINIQA_UNIT,FILE='miniqa_cdt_controls.txt',
     .    STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        DO MINIQA_I=JFT,JLT
          MINIQA_DT={dt}
          WRITE(MINIQA_UNIT,'(*(ES26.17E3,1X))')DBLE({stage}),
     .      DBLE(NGL(MINIQA_I)),DBLE(NCYCLE),DBLE(NODADT),
     .      DBLE(IDT1SH),DBLE(IDTMINS),DBLE(IDTMIN(3)),
     .      DBLE(G_DT),DBLE(JSMS),DTFAC1(3),DTMIN1(3),
     .      ALDT(MINIQA_I),SSP(MINIQA_I),VISCMX(MINIQA_I),
     .      ALPE(MINIQA_I),YM(MINIQA_I),VOL0(MINIQA_I),
     .      VOL00(MINIQA_I),OFF(MINIQA_I),OFFG(MINIQA_I),
     .      STI(MINIQA_I),STIR(MINIQA_I),MINIQA_DT
        ENDDO
        CLOSE(MINIQA_UNIT)
!$OMP END CRITICAL(MINIQA_CDT_CONTROLS)
      ENDIF
'''
    marker='      IF(IDTMINS == 2 .AND. JSMS /= 0)THEN'
    if text.count(marker)!=1:raise ValueError('CDT entry anchor')
    text=text.replace(marker,trace(0)+marker)
    marker=" 1000 FORMAT(1X,'-- MINIMUM TIME STEP SHELL ELEMENT NUMBER ',I10)"
    if text.count(marker)!=1:raise ValueError('CDT return anchor')
    text=text.replace(marker,trace(1)+marker);path.write_text(text);(scratch/'instrumented.F').write_text(text)
    (scratch/'prepare.json').write_text(json.dumps(dict(commit=COMMIT,source=relative,compatibility=identity,source_sha256=hashlib.sha256(text.encode()).hexdigest(),scope='Observation-only original CDT3 input/output controls;no physical solver changes.'),indent=2)+'\n');print('Prepared CDT3 observations')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build_root','scratch']:p.add_argument(name,type=Path)
    a=p.parse_args();prepare(a.vendor,a.build_root,a.scratch)
