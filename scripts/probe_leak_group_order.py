"""Prepare observation-only original engine shell-group cost and order tracing."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from probe_leak_nodal_startup import PIN
from probe_opencourant_qbat_velocity import constant_provenance


def prepare(vendor, build_root, destination):
    destination.mkdir(parents=True, exist_ok=False)
    relative = 'engine/source/system/sort_mid_pid.F'
    path = build_root / relative
    original = path.read_bytes()
    pinned = subprocess.check_output(['git', '-C', str(vendor), 'show', f'{PIN}:{relative}'])
    identity = constant_provenance(pinned, original)
    text = original.decode()
    declaration = '       INTEGER ::I,J,II,JJ,NBR_MID_PID_GRP'
    anchor = '       DEALLOCATE(MID_PID_SHELL)'
    if text.count(declaration) != 1 or text.count(anchor) != 1:
        raise ValueError('Original SORT_MID_PID observation anchors changed')
    text = text.replace(declaration, '       INTEGER MINIQA_UNIT,MINIQA_I,MINIQA_J\n' + declaration)
    block = '''C     MINIQA observer: record completed ordering without changing solver data.
       OPEN(NEWUNIT=MINIQA_UNIT,FILE='miniqa_group_order.txt',
     .   STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
       DO MINIQA_I=1,N_SHELL
         MINIQA_J=TAB_LOC(MINIQA_I,1)
         WRITE(MINIQA_UNIT,'(*(ES26.17E3,1X))')DBLE(N_SHELL),
     .     DBLE(MINIQA_I),DBLE(TAB_LOC(MINIQA_I,1:3)),
     .     DBLE(TAB_SHELL_LOC(MINIQA_J,1:5)),
     .     TAB_MAT(TAB_SHELL_LOC(MINIQA_J,2))
       ENDDO
       CLOSE(MINIQA_UNIT)
'''
    text = text.replace(anchor, block + anchor)
    (destination/'before.F').write_bytes(original)
    (destination/'instrumented.F').write_text(text)
    path.write_text(text)
    doc = dict(commit=PIN, source=relative, compatibility=identity,
               before_sha256=hashlib.sha256(original).hexdigest(),
               observed_sha256=hashlib.sha256(text.encode()).hexdigest(),
               full_case_qualified=False, scope='Observation-only completed group order and input costs; no solver-data changes.')
    (destination/'prepare.json').write_text(json.dumps(doc, indent=2)+'\n')
    return doc


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['vendor', 'build_root', 'destination']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.vendor, args.build_root, args.destination)
