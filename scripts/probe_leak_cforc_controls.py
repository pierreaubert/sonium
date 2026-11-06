"""Observe selected ordinary four-node shell initialization and material caller controls."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from probe_opencourant_fabric_reference import COMMIT
from probe_opencourant_qbat_velocity import constant_provenance


def prepare(vendor,build_root,scratch,material=19):
    if material not in (2,19,58):raise ValueError("Unsupported fabric material")
    scratch.mkdir(parents=True,exist_ok=False)
    relative='engine/source/elements/shell/coque/cforc3.F';path=build_root/relative
    before=path.read_bytes();pinned=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{relative}'])
    identity=constant_provenance(pinned,before)
    executable=build_root/'build/engine_linux64_gf'
    if not executable.exists():executable=build_root/'engine/cbuild_engine_linux64_gf/engine_linux64_gf'
    (scratch/'before.F').write_bytes(before);shutil.copy2(executable,scratch/'engine.before')
    text=before.decode();marker='      INTEGER SDIR_A'
    if text.count(marker)!=1:raise ValueError('CFORC declaration anchor')
    text=text.replace(marker,'      INTEGER MINIQA_UNIT,MINIQA_I\n'+marker)
    guard={19:'MTN==19.AND.NCYCLE<=2',58:'MTN==58.AND.NCYCLE<=5',2:'MTN==2.AND.(NCYCLE<=2.OR.NCYCLE==100)'}[material]
    def observation(stage):
        return f'''C     MINIQA original ordinary-shell caller observation only.
      IF ({guard}) THEN
!$OMP CRITICAL(MINIQA_CFORC_CONTROLS)
        OPEN(NEWUNIT=MINIQA_UNIT,FILE='miniqa_cforc_controls.txt',
     .    STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        DO MINIQA_I=JFT,JLT
          WRITE(MINIQA_UNIT,'(*(ES26.17E3,1X))')DBLE({stage}),
     .     DBLE(NGL(MINIQA_I)),DBLE(NCYCLE),DBLE(NPTTOT),
     .     DBLE(IHBE),DBLE(ISMSTR),DBLE(ISHFRAM),DBLE(IREP),
     .     RHO(MINIQA_I),NU(MINIQA_I),G(MINIQA_I),A11(MINIQA_I),
     .     SSP(MINIQA_I),SHF(MINIQA_I),GROUP_PARAM%VISC_DM,
     .     THK0(MINIQA_I),AREA(MINIQA_I),ALPE(MINIQA_I),
     .     OFF(MINIQA_I),GBUF%OFF(MINIQA_I),
     .     GEO(13,PID(MINIQA_I)),GEO(14,PID(MINIQA_I)),
     .     GEO(15,PID(MINIQA_I)),
     .     GBUF%STRA(MINIQA_I+(/0,NEL,2*NEL/)),
     .     GBUF%FOR(MINIQA_I+(/0,NEL,2*NEL/)),
     .     GBUF%SIGI(MINIQA_I+(/0,NEL,2*NEL/)),
     .     DIR_A(MINIQA_I),DIR_A(MINIQA_I+NEL),
     .     GBUF%SMSTR(MINIQA_I+(/0,NEL,2*NEL,3*NEL,4*NEL,5*NEL/)),
     .     E1X(MINIQA_I),E1Y(MINIQA_I),E1Z(MINIQA_I),
     .     E2X(MINIQA_I),E2Y(MINIQA_I),E2Z(MINIQA_I),
     .     E3X(MINIQA_I),E3Y(MINIQA_I),E3Z(MINIQA_I)
        ENDDO
        CLOSE(MINIQA_UNIT)
!$OMP END CRITICAL(MINIQA_CFORC_CONTROLS)
      ENDIF
'''
    marker='        CALL CMAIN3(TIMERS,'
    if text.count(marker)!=1:raise ValueError('CFORC material anchor')
    text=text.replace(marker,observation(0)+marker)
    marker='      DO I=JFT,JLT\n        VISCMX(I) = SQRT'
    if text.count(marker)!=1:raise ValueError('CFORC after-material anchor')
    text=text.replace(marker,observation(1)+marker)
    path.write_text(text);(scratch/'instrumented.F').write_text(text)
    (scratch/'prepare.json').write_text(json.dumps(dict(commit=COMMIT,material=material,source=relative,compatibility=identity,source_sha256=hashlib.sha256(text.encode()).hexdigest(),scope='Observation-only original CFORC controls;no solver-data changes.'),indent=2)+'\n')
    print('Prepared original CFORC controls observation')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build_root','scratch']:p.add_argument(name,type=Path)
    p.add_argument('--material',type=int,choices=[2,19,58],default=19)
    a=p.parse_args();prepare(a.vendor,a.build_root,a.scratch,a.material)
