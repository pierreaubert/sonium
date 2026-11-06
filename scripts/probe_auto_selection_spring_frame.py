"""Observe original R4EVEC3 finite spring-frame transport without changing motion."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from probe_opencourant_qbat_velocity import constant_provenance

PIN = '33e685176cccf0c539a3ce07aa2096985a284e2a'


def prepare(vendor,build,scratch):
    relative='engine/source/elements/spring/r4evec3.F'
    path=build/relative;before=path.read_bytes()
    pinned=subprocess.check_output(['git','-C',str(vendor),'show',PIN+':'+relative])
    provenance=constant_provenance(pinned,before);text=before.decode()
    assert 'MINIQA_ASF' not in text
    anchor='      INTEGER I\n';assert text.count(anchor)==1
    text=text.replace(anchor,'#include "com01_c.inc"\n      INTEGER MINIQA_ASF_U,MINIQA_ASF_K\n      DOUBLE PRECISION MINIQA_ASF_OLD(6,MVSIZ)\n'+anchor)
    anchor='      DO I=1,NEL\n        EXYDP(I)=RLOC(1,I)';assert text.count(anchor)==1
    save='      IF(NUMNOD==786.AND.NSPMD==1.AND.NEL==7)THEN\n        DO I=1,NEL\n'
    for i in range(3):
        save+=f'          MINIQA_ASF_OLD({i+1},I)=RLOC({i+1},I)\n'
        save+=f'          MINIQA_ASF_OLD({i+4},I)=RLOC_ERR({i+1},I)\n'
    save+='        ENDDO\n      ENDIF\n';text=text.replace(anchor,save+anchor)
    values=['DBLE(NCYCLE)','TT','DT1','DBLE(NGL(I))','DBLE(ISMDISP)','DBLE(SCODVER)',
            '(MINIQA_ASF_OLD(MINIQA_ASF_K,I),MINIQA_ASF_K=1,6)']
    for name in ['X1DP','X2DP']:
        values += [f'{name}({i},I)' for i in [1,2,3]]
    for node in ['NC1(I)','NC2(I)']:
        values += [f'V({i},{node})' for i in [1,2,3]]
    values += [f'{name}(I)' for name in 'RX1 RY1 RZ1 RX2 RY2 RZ2'.split()]
    values += [f'{name}({i},I)' for name in ['RLOC','RLOC_ERR'] for i in [1,2,3]]
    values += [f'{name}(I)' for name in 'EXX EYX EZX EXY EYY EZY EXZ EYZ EZZ EXX2 EYX2 EZX2 EXY2 EYY2 EZY2 EXZ2 EYZ2 EZZ2 ALDP AL2DP'.split()]
    capture="""C     MINIQA_ASF observation only.
      IF(NUMNOD==786.AND.NSPMD==1.AND.NEL==7.AND.
     .   (NCYCLE<=3.OR.MOD(NCYCLE,1000)==0))THEN
        OPEN(NEWUNIT=MINIQA_ASF_U,FILE='miniqa_auto_spring_frame.txt',
     .    STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        DO I=1,NEL
          WRITE(MINIQA_ASF_U,'(*(ES26.17E3,1X))')
"""
    capture+='\n'.join('     . '+v+(',' if i<len(values)-1 else '') for i,v in enumerate(values))+'\n'
    capture+='        ENDDO\n        CLOSE(MINIQA_ASF_U)\n      ENDIF\n'
    anchor='      RETURN\n      END';assert text.count(anchor)==1;text=text.replace(anchor,capture+anchor)
    scratch.mkdir(parents=True,exist_ok=False)
    (scratch/'r4evec3.before.F').write_bytes(before);(scratch/'r4evec3.instrumented.F').write_text(text)
    (scratch/'prepare.json').write_text(json.dumps(dict(commit=PIN,source=relative,
        compatibility=provenance,before_sha256=hashlib.sha256(before).hexdigest(),
        instrumented_sha256=hashlib.sha256(text.encode()).hexdigest(),output_fields=values,
        full_case_qualified=False,scope='Observation-only spring frame before/after selected original force epochs. No physical state mutation.'),indent=2)+'\n')
    path.write_text(text)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build','scratch']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();prepare(a.vendor,a.build,a.scratch)
