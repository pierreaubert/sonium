"""Observe original LEAK quadrilateral formulation selection in FORINTC."""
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
    relative='engine/source/elements/forintc.F';path=build_root/relative
    before=path.read_bytes();pinned=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{relative}'])
    identity=constant_provenance(pinned,before)
    (scratch/'before.F').write_bytes(before);shutil.copy2(build_root/'build/engine_linux64_gf',scratch/'engine.before')
    text=before.decode();marker='\n      INTEGER IPARSENS,ISECT\n'
    if text.count(marker)!=1:raise ValueError('Dispatch declaration anchor')
    text=text.replace(marker,'\n      INTEGER MINIQA_UNIT'+marker)
    marker='        IF(ITY==3)THEN'
    if text.count(marker)!=1:raise ValueError('Dispatch entry anchor')
    block='''C     MINIQA original quadrilateral dispatch observation only.
      IF (ITY==3.AND.MLW==19.AND.NCYCLE<=2) THEN
!$OMP CRITICAL(MINIQA_SHELL_DISPATCH)
        OPEN(NEWUNIT=MINIQA_UNIT,FILE='miniqa_shell_dispatch.txt',
     .    STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        WRITE(MINIQA_UNIT,'(*(ES26.17E3,1X))')DBLE(NG),DBLE(ITY),
     .    DBLE(JHBE),DBLE(MLW),DBLE(NPT),DBLE(ISMSTR),DBLE(NEL),
     .    DBLE(IPARG(62,NG)),DBLE(IPARG(38,NG)),DBLE(NCYCLE)
        CLOSE(MINIQA_UNIT)
!$OMP END CRITICAL(MINIQA_SHELL_DISPATCH)
      ENDIF
'''
    text=text.replace(marker,block+marker);path.write_text(text);(scratch/'instrumented.F').write_text(text)
    (scratch/'prepare.json').write_text(json.dumps(dict(commit=COMMIT,source=relative,compatibility=identity,source_sha256=hashlib.sha256(text.encode()).hexdigest(),scope='Observation-only original quadrilateral dispatch;no solver-data changes.'),indent=2)+'\n')
    print('Prepared original quadrilateral dispatch observation')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build_root','scratch']:p.add_argument(name,type=Path)
    a=p.parse_args();prepare(a.vendor,a.build_root,a.scratch)
