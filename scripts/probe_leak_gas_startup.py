"""Observe original AIRBAGA1 startup inputs and thermodynamic state without feedback."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from probe_opencourant_qbat_velocity import constant_provenance

PIN = '33e685176cccf0c539a3ce07aa2096985a284e2a'
RELATIVE = 'engine/source/airbag/airbaga1.F'


def prepare(vendor, build, scratch):
    scratch.mkdir(parents=True, exist_ok=False)
    path = build / RELATIVE
    original = path.read_bytes()
    pinned = subprocess.check_output(['git', '-C', str(vendor), 'show', f'{PIN}:{RELATIVE}'])
    compatibility = constant_provenance(pinned, original)
    source = original.decode()
    declaration = '      INTEGER I, IMASS, ITEMP, ISENS, IFLU, IEQUI,'
    anchor = '       IF(DT<DT2)THEN'
    if source.count(declaration) != 1 or source.count(anchor) != 1:
        raise ValueError('Ambiguous AIRBAGA1 observation anchors')
    source = source.replace(declaration, '      INTEGER MINIQA_UNIT,MINIQA_SPECIES\n' + declaration)
    observation = '''C     MINIQA read-only gas startup observation after the complete A-phase.
       IF(NTHREAD.EQ.1.AND.TT.GE.0.D0.AND.TT.LT.0.6D0)THEN
        OPEN(NEWUNIT=MINIQA_UNIT,
     .   FILE='miniqa_leak_gas_startup.txt',STATUS='UNKNOWN',
     .   POSITION='APPEND',ACTION='WRITE')
        WRITE(MINIQA_UNIT,'(*(ES26.17E3,1X))')
     .    TT,DT1,VOL,VOLD,VEPS,AREA,ROT,AMU,
     .    P,POLD,TBAG,TBAG_OLD,AMTOT,AMTOT_OLD,RNM,RNM_OLD,
     .    GAMA,Q,QOLD,LEFT,RIGHT,DT,RVOLU(11),
     .    (RBAGJET(21+(MINIQA_SPECIES-1)*4,1),MINIQA_SPECIES=1,5),
     .    (RBAGJET(22+(MINIQA_SPECIES-1)*4,1),MINIQA_SPECIES=1,5)
        CLOSE(MINIQA_UNIT)
       ENDIF
'''
    source = source.replace(anchor, observation + anchor)
    (scratch / 'original.F').write_bytes(original)
    (scratch / 'instrumented.F').write_text(source)
    proof = dict(commit=PIN, path=RELATIVE, compatibility=compatibility,
                 original_sha256=hashlib.sha256(original).hexdigest(),
                 instrumented_sha256=hashlib.sha256(source.encode()).hexdigest(),
                 full_case_qualified=False, physical_work_certified=False,
                 source_response_drives_motion=False)
    (scratch / 'prepare.json').write_text(json.dumps(proof, indent=2) + '\n')
    path.write_text(source)
    return proof


def restore(build, scratch):
    proof = json.loads((scratch / 'prepare.json').read_text())
    path = build / proof['path']
    if hashlib.sha256(path.read_bytes()).hexdigest() != proof['instrumented_sha256']:
        raise ValueError('AIRBAGA1 changed after preparation; refusing to overwrite')
    original = (scratch / 'original.F').read_bytes()
    if hashlib.sha256(original).hexdigest() != proof['original_sha256']:
        raise ValueError('Original AIRBAGA1 backup changed')
    path.write_bytes(original)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['vendor', 'build', 'scratch']:
        parser.add_argument(name, type=Path)
    parser.add_argument('--restore', action='store_true')
    args = parser.parse_args()
    if args.restore:
        restore(args.build, args.scratch)
    else:
        print(json.dumps(prepare(args.vendor, args.build, args.scratch), indent=2))
