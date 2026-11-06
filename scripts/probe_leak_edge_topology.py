"""Prepare observation-only original TYPE11 initial edge topology and nodal fields."""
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
    rel='engine/source/interfaces/int11/i11mainf.F';path=build_root/rel
    before=path.read_bytes();pinned=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{rel}'])
    compatibility=constant_provenance(pinned,before)
    (scratch/'before.F').write_bytes(before);shutil.copy2(build_root/'build/engine_linux64_gf',scratch/'engine.before')
    text=before.decode();anchor='      INTEGER :: NRTS, NTY'
    text=text.replace(anchor,'''      INTEGER MINIQA_UNIT,MINIQA_I,MINIQA_A,MINIQA_B
      LOGICAL MINIQA_SEEN
      SAVE MINIQA_SEEN
      DATA MINIQA_SEEN /.FALSE./
'''+anchor)
    # This caller lacks NCYCLE; -1 records an unavailable cycle alongside actual TT.
    def trace(field,stiff,stage):
        return f'''        DO MINIQA_I=1,SIZE(INTBUF_TAB%{field})/2
          MINIQA_A=INTBUF_TAB%{field}(2*MINIQA_I-1)
          MINIQA_B=INTBUF_TAB%{field}(2*MINIQA_I)
          WRITE(MINIQA_UNIT,'(*(ES26.17E3,1X))')DBLE({stage}),
     . DBLE(-1),TT,DBLE(MINIQA_I),DBLE(NRTS),
     . DBLE(IGAP),DBLE(IGSTI),DBLE(IPARI(22)),
     . DBLE(MINIQA_A),DBLE(MINIQA_B),
     . DBLE(ITAB(MINIQA_A)),DBLE(ITAB(MINIQA_B)),
     . X(3*MINIQA_A-2),X(3*MINIQA_A-1),X(3*MINIQA_A),
     . X(3*MINIQA_B-2),X(3*MINIQA_B-1),X(3*MINIQA_B),
     . MS(MINIQA_A),MS(MINIQA_B),
     . INTBUF_TAB%{stiff}(MINIQA_I)
        ENDDO
'''
    anchor='      STIGLO=-INTBUF_TAB%STFAC(1)'
    if text.count(anchor)!=1:raise ValueError('TYPE11 parameter anchor')
    insert='''C     MINIQA initial TYPE11 edge observation;no state changes.
      IF(NOINT==4.AND..NOT.MINIQA_SEEN)THEN
!$OMP CRITICAL(MINIQA_LEAK_EDGES)
        OPEN(NEWUNIT=MINIQA_UNIT,FILE='miniqa_i11_edges.txt',
     . STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
'''+trace('IRECTS','STFS',0)+trace('IRECTM','STFM',1)+'''        CLOSE(MINIQA_UNIT)
        MINIQA_SEEN=.TRUE.
!$OMP END CRITICAL(MINIQA_LEAK_EDGES)
      ENDIF
'''
    text=text.replace(anchor,insert+anchor)
    text=text.replace('      DATA MINIQA_SEEN /.FALSE./','''      DATA MINIQA_SEEN /.FALSE./
      INTEGER MINIQA_COUNT
      my_real MINIQA_TIME
      SAVE MINIQA_COUNT,MINIQA_TIME
      DATA MINIQA_COUNT /0/,MINIQA_TIME /-1.0/''')
    mesh_trace="C     MINIQA whole-mesh force-epoch observations;no state changes.\n            IF(NOINT==4.AND.TT/=MINIQA_TIME.AND.\n     .         MINIQA_COUNT<3)THEN\n              OPEN(NEWUNIT=MINIQA_UNIT,\n     .          FILE='miniqa_i11_mesh.txt',STATUS='UNKNOWN',\n     .          POSITION='APPEND',ACTION='WRITE')\n              DO MINIQA_I=1,MAXVAL(INTBUF_TAB%IRECTS)\n                WRITE(MINIQA_UNIT,'(*(ES26.17E3,1X))')\n     .            DBLE(MINIQA_COUNT),TT,DT1,DBLE(MINIQA_I),\n     .            DBLE(ITAB(MINIQA_I)),\n     .            X(3*MINIQA_I-2),X(3*MINIQA_I-1),X(3*MINIQA_I),\n     .            V(1,MINIQA_I),V(2,MINIQA_I),V(3,MINIQA_I),\n     .            MS(MINIQA_I)\n              ENDDO\n              CLOSE(MINIQA_UNIT)\n              MINIQA_COUNT=MINIQA_COUNT+1\n              MINIQA_TIME=TT\n            ENDIF\n\n"
    anchor='          IF(JLT_NEW/=0) THEN'
    if text.count(anchor)!=1:raise ValueError('TYPE11 accepted-force anchor')
    text=text.replace(anchor,anchor+'\n'+mesh_trace.removesuffix('\n'))
    path.write_text(text);(scratch/'instrumented.F').write_text(text)
    (scratch/'prepare.json').write_text(json.dumps(dict(commit=COMMIT,source=rel,source_sha256=hashlib.sha256(pinned).hexdigest(),instrumented_sha256=hashlib.sha256(text.encode()).hexdigest(),compatibility=compatibility,full_case_qualified=False,scope='First TYPE11 caller entry captures original edge identity,orientation,stiffness,coordinates,mass and flags;first three accepted-force epochs capture all node positions/velocities/masses. Observation only;single-thread diagnostics.'),indent=2)+'\n');print('Prepared original TYPE11 topology observations')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build_root','scratch']:p.add_argument(name,type=Path)
    a=p.parse_args();prepare(a.vendor,a.build_root,a.scratch)
