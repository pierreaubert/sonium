"""Observe actual IDEL triangle drilling inputs and forces without modifying them."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from audit_ams_runtime import PIN
from probe_ams_timestep import source_provenance


def prepare(vendor, build, scratch):
    scratch.mkdir(parents=True, exist_ok=False)
    relative = 'engine/source/elements/sh3n/coque3n/c3forc3.F'
    path = build/relative
    before = path.read_bytes()
    pinned = subprocess.check_output(['git', '-C', str(vendor), 'show', PIN+':'+relative])
    compatibility = source_provenance(pinned, before)
    text = before.decode()
    anchor = '      INTEGER INDX(MVSIZ)'
    assert text.count(anchor) == 1 and 'MINIQA_IDEL_TRI' not in text
    text = text.replace(anchor, '      INTEGER MINIQA_IDEL_TRI_U,MINIQA_IDEL_TRI_I\n'+anchor)
    def trace(tag, fields):
        return '''      IF(NCYCLE==10.OR.NCYCLE==100)THEN
        OPEN(NEWUNIT=MINIQA_IDEL_TRI_U,FILE='miniqa_idel_triangle.txt',
     . STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        DO MINIQA_IDEL_TRI_I=JFT,JLT
          WRITE(MINIQA_IDEL_TRI_U,'(*(ES26.17E3,1X))')DBLE('''+str(tag)+'''),
     . DBLE(NCYCLE),DBLE(NGL(MINIQA_IDEL_TRI_I)),
'''+',\n'.join('     . '+f.replace('(I)', '(MINIQA_IDEL_TRI_I)').replace('(I,', '(MINIQA_IDEL_TRI_I,').replace('(I+', '(MINIQA_IDEL_TRI_I+') for f in fields)+'''
        ENDDO
        CLOSE(MINIQA_IDEL_TRI_U)
      ENDIF
'''
    old = ['AREA(I)','X2L(I)','X3L(I)','Y3L(I)','PX1(I)','PY1(I)','PY2(I)',
           'E3X0(I)','E3Y0(I)','E3Z0(I)','G(I)','KRZ(I)','WXY(I)','DT1C(I)', 'THK0(I)', 'VOL0(I)']
    old += [f'RLZ(I,{i})' for i in range(1,4)]
    old += [f'GBUF%HOURG(I+{i}*NEL)' for i in range(3)]
    old += [f'B0RZ(I,{i})' for i in range(1,4)]
    old += [f'{name}(I,{i})' for name in ['BKRZ','BERZ'] for i in range(1,3)]
    anchor = '        CALL C3FINTRZ('
    assert text.count(anchor) == 1
    text = text.replace(anchor, trace(0, old)+anchor)
    # These flags must be observed even when the drilling branch is inactive;
    # MLZ and HOURG are then uninitialized and must never be read.
    fields = ['DBLE(IDRIL)', 'DBLE(ISH3N)', 'DBLE(IFRAM_OLD)']
    fields += [f'{name}(I)' for name in ['F11','F12','F13','F21','F22','F23','F31','F32','F33','M11','M12','M13','M21','M22','M23']]
    anchor = 'c     Virtual internal forces of regularized non local ddl'
    assert text.count(anchor) == 1
    text = text.replace(anchor, trace(1, fields)+anchor)
    (scratch/'c3forc3.before.F').write_bytes(before)
    (scratch/'c3forc3.instrumented.F').write_text(text)
    (scratch/'prepare.json').write_text(json.dumps(dict(commit=PIN,source=relative,compatibility=compatibility,
        before_sha256=hashlib.sha256(before).hexdigest(),instrumented_sha256=hashlib.sha256(text.encode()).hexdigest(),
        full_case_qualified=False,scope='Observation only actual triangle drilling inputs and local outputs at cycles10 and100.'),indent=2)+'\n')
    path.write_text(text)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build','scratch']:p.add_argument(name,type=Path)
    a=p.parse_args();prepare(a.vendor,a.build,a.scratch)
