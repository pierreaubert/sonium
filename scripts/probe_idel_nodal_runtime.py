"""Prepare observation-only IDEL force epochs before nodal mass division."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from audit_ams_runtime import PIN
from probe_ams_timestep import source_provenance


def prepare(vendor, build, scratch):
    scratch.mkdir(parents=True, exist_ok=False)
    relative = 'engine/source/engine/resol.F'
    path = build / relative
    before = path.read_bytes()
    pinned = subprocess.check_output(['git', '-C', str(vendor), 'show', PIN+':'+relative])
    compatibility = source_provenance(pinned, before)
    text = before.decode()
    declaration = '              LOGICAL LOUT'
    anchor = '                CALL ACCELE(NODES%A'
    if text.count(declaration) != 1 or text.count(anchor) != 1 or 'MINIQA_IDEL_NODAL' in text:
        raise ValueError('Nodal observer source anchor changed')
    text = text.replace(declaration, '              INTEGER MINIQA_IDEL_NODAL_U,MINIQA_IDEL_NODAL_I,\n     . MINIQA_IDEL_NODAL_K\n'+declaration)
    observation = '''C     MINIQA_IDEL_NODAL: observe only; preserve all physical arrays.
!$OMP SINGLE
                IF(NCYCLE<=100)THEN
                  OPEN(NEWUNIT=MINIQA_IDEL_NODAL_U,
     . FILE='miniqa_idel_nodal.txt',STATUS='UNKNOWN',
     . POSITION='APPEND',ACTION='WRITE')
                  DO MINIQA_IDEL_NODAL_I=1,NUMNOD
                    WRITE(MINIQA_IDEL_NODAL_U,'(*(ES26.17E3,1X))')
     . DBLE(NCYCLE),TT,DT1,DT2,DT12,
     . DBLE(NODES%ITAB(MINIQA_IDEL_NODAL_I)),
     . NODES%MS(MINIQA_IDEL_NODAL_I),NODES%IN(MINIQA_IDEL_NODAL_I),
     . (NODES%X(MINIQA_IDEL_NODAL_K,MINIQA_IDEL_NODAL_I),
     . MINIQA_IDEL_NODAL_K=1,3),
     . (NODES%V(MINIQA_IDEL_NODAL_K,MINIQA_IDEL_NODAL_I),
     . MINIQA_IDEL_NODAL_K=1,3),
     . (NODES%VR(MINIQA_IDEL_NODAL_K,MINIQA_IDEL_NODAL_I),
     . MINIQA_IDEL_NODAL_K=1,3),
     . (NODES%A(MINIQA_IDEL_NODAL_K,MINIQA_IDEL_NODAL_I),
     . MINIQA_IDEL_NODAL_K=1,3),
     . (NODES%AR(MINIQA_IDEL_NODAL_K,MINIQA_IDEL_NODAL_I),
     . MINIQA_IDEL_NODAL_K=1,3)
                  ENDDO
                  CLOSE(MINIQA_IDEL_NODAL_U)
                ENDIF
!$OMP END SINGLE
'''
    text = text.replace(anchor, observation+anchor)
    (scratch/'resol.before.F').write_bytes(before)
    (scratch/'resol.instrumented.F').write_text(text)
    (scratch/'prepare.json').write_text(json.dumps(dict(
        commit=PIN, source=relative, compatibility=compatibility,
        before_sha256=hashlib.sha256(before).hexdigest(),
        instrumented_sha256=hashlib.sha256(text.encode()).hexdigest(),
        full_case_qualified=False,
        scope='Observation-only all physical node IDs, motion, actual nodal mass/inertia and pre-division force/moment at cycles0..100. No physical mutation or native qualification.'), indent=2)+'\n')
    path.write_text(text)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['vendor', 'build', 'scratch']:
        p.add_argument(name, type=Path)
    a = p.parse_args()
    prepare(a.vendor, a.build, a.scratch)
