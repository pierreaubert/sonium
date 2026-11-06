"""Prepare observation-only original MHVIS3 coefficients and global controls."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from probe_opencourant_fabric_reference import COMMIT
from probe_opencourant_qbat_velocity import constant_provenance


def prepare(vendor,build_root,scratch,material=19):
    if material not in (19,58):raise ValueError("Unsupported fabric material")
    scratch.mkdir(parents=True,exist_ok=False)
    relative='engine/source/airbag/mhvis3.F';path=build_root/relative
    before=path.read_bytes();pinned=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{relative}'])
    identity=constant_provenance(pinned,before)
    executable=build_root/'build/engine_linux64_gf'
    if not executable.exists():executable=build_root/'engine/cbuild_engine_linux64_gf/engine_linux64_gf'
    (scratch/'before.F').write_bytes(before);shutil.copy2(executable,scratch/'engine.before')
    text=before.decode().replace('#include      "com04_c.inc"','#include      "com04_c.inc"\n#include      "com01_c.inc"')
    marker='      INTEGER I, MX,IPID,IGTYP,IGMAT,IPGMAT'
    if text.count(marker)!=1:raise ValueError('MHVIS declaration anchor')
    text=text.replace(marker,'      INTEGER MINIQA_UNIT,MINIQA_I\n'+marker)
    marker='      IF(ISMSTR /=3 .AND. IHBE >= 1)THEN'
    if text.count(marker)!=1:raise ValueError('MHVIS entry anchor')
    guard='MTN==19.AND.NCYCLE<=2' if material==19 else 'MTN==58.AND.NCYCLE<=5'
    block=f'''C     MINIQA MHVIS3 observation only;no hourglass history changes.
      IF({guard})THEN
!$OMP CRITICAL(MINIQA_MHVIS_CONTROLS)
        OPEN(NEWUNIT=MINIQA_UNIT,FILE='miniqa_mhvis_controls.txt',
     .    STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        DO MINIQA_I=JFT,JLT
          WRITE(MINIQA_UNIT,'(*(ES26.17E3,1X))')
     .      DBLE(IXC(2,MINIQA_I)),DBLE(IXC(3,MINIQA_I)),
     .      DBLE(IXC(4,MINIQA_I)),DBLE(IXC(5,MINIQA_I)),
     .      DBLE(NCYCLE),DBLE(ISMSTR),DBLE(IHBE),DBLE(INVSTR),
     .      HVISC,HELAS,DBLE(NODADT),DBLE(IDT1SH),DBLE(IDTMINS),
     .      GEO(17,PID(MINIQA_I)),PM(91,MAT(MINIQA_I)),
     .      H1(MINIQA_I),H2(MINIQA_I),OFF(MINIQA_I),DT1C(MINIQA_I),
     .      YM(MINIQA_I),PR(MINIQA_I),SSP(MINIQA_I),AREA(MINIQA_I),
     .      VHX(MINIQA_I),VHY(MINIQA_I),THK0(MINIQA_I)
        ENDDO
        CLOSE(MINIQA_UNIT)
!$OMP END CRITICAL(MINIQA_MHVIS_CONTROLS)
      ENDIF
'''
    text=text.replace(marker,block+marker);path.write_text(text);(scratch/'instrumented.F').write_text(text)
    (scratch/'prepare.json').write_text(json.dumps(dict(commit=COMMIT,material=material,source=relative,compatibility=identity,source_sha256=hashlib.sha256(text.encode()).hexdigest(),scope='Observation-only original MHVIS3 controls;no solver-data changes.'),indent=2)+'\n')
    print('Prepared MHVIS3 parameter observations')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build_root','scratch']:p.add_argument(name,type=Path)
    p.add_argument('--material',type=int,choices=[19,58],default=19)
    a=p.parse_args();prepare(a.vendor,a.build_root,a.scratch,a.material)
