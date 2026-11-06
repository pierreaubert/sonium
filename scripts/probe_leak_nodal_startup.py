"""Observe original LAW19 nodal forces before acceleration and velocity updates."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from probe_opencourant_qbat_velocity import constant_provenance

PIN = '33e685176cccf0c539a3ce07aa2096985a284e2a'
RELATIVE = 'engine/source/engine/resol.F'


def prepare(vendor, build, scratch, runtime=False, cycles=None):
    if cycles is not None and (not runtime or not cycles or cycles[0] != 0
            or any(type(c) is not int or not 0 <= c <= 5000 for c in cycles)
            or any(a >= b for a, b in zip(cycles, cycles[1:]))):
        raise ValueError('Ordered runtime force cycles beginning at zero required')
    selected = cycles if cycles is not None else [0, 1, 2, 3, 10, 50, 118, 119, 120, 121,
              150, 200, 300, 400, 500, 750, 1000, 1250, 1500, 1750, 2000, 2500, 3000]
    scratch.mkdir(parents=True, exist_ok=False)
    path = build/RELATIVE
    original = path.read_bytes()
    pinned = subprocess.check_output(['git', '-C', str(vendor), 'show', f'{PIN}:{RELATIVE}'])
    compatibility = constant_provenance(pinned, original)
    text = original.decode()
    declaration = '              CHARACTER*13 CDUM'
    if text.count(declaration) != 1:
        raise ValueError('Ambiguous RESOL local declaration anchor')
    text = text.replace(declaration, '              INTEGER MINIQA_UNIT,MINIQA_NODE\n'+declaration)

    def observe(stage):
        if runtime:
            comparisons = [f'NCYCLE.EQ.{cycle + stage}' for cycle in selected]
            condition = '.OR.\n     .              '.join(comparisons)
        else:
            condition = ('NCYCLE.LE.3.OR.NCYCLE.EQ.10.OR.NCYCLE.EQ.50.OR.\n'
                         '     .              (NCYCLE.GE.118.AND.NCYCLE.LE.121)')
        return f'''C     MINIQA read-only original nodal startup checkpoint.
                IF(NUMNOD.EQ.602.AND.NTHREAD.EQ.1.AND.
     .             TT.GE.0.D0.AND.NCYCLE.GE.0.AND.
     .             ({condition}))THEN
                  OPEN(NEWUNIT=MINIQA_UNIT,
     .             FILE='miniqa_leak_nodal_startup.txt',STATUS='UNKNOWN',
     .             POSITION='APPEND',ACTION='WRITE')
                  DO MINIQA_NODE=1,NUMNOD
                    WRITE(MINIQA_UNIT,'(*(ES26.17E3,1X))')
     .                DBLE({stage}),DBLE(NCYCLE),TT,DT1,DT2,
     .                DBLE(NODES%ITAB(MINIQA_NODE)),
     .                NODES%MS(MINIQA_NODE),NODES%IN(MINIQA_NODE),
     .                NODES%X(1:3,MINIQA_NODE),
     .                NODES%V(1:3,MINIQA_NODE),
     .                NODES%VR(1:3,MINIQA_NODE),
     .                NODES%A(1:3,MINIQA_NODE),
     .                NODES%AR(1:3,MINIQA_NODE)
                  ENDDO
                  CLOSE(MINIQA_UNIT)
                ENDIF
'''
    for anchor,stage in [('                CALL ACCELE(NODES%A',0),
                         ('                CALL VELOCITY(\n',1)]:
        if text.count(anchor) != 1:
            raise ValueError('Ambiguous original nodal stage anchor')
        text = text.replace(anchor,observe(stage)+anchor)
    (scratch/'original.F').write_bytes(original)
    (scratch/'instrumented.F').write_text(text)
    path.write_text(text)
    proof = dict(commit=PIN,path=RELATIVE,original_sha256=hashlib.sha256(original).hexdigest(),
                 instrumented_sha256=hashlib.sha256(text.encode()).hexdigest(),compatibility=compatibility,
                 full_case_qualified=False,physical_work_certified=False,
                 scope='Read-only602-node original force/acceleration/velocity/mass observations at cycles0-3,10,50,118-121, '
                       'before ACCELE and before VELOCITY. Single-thread only;no response is fed into native motion.')
    if runtime:
        proof.update(cycles=selected,
                     paired_velocity_phase=True,
                     scope=f'Read-only602-node force and acceleration checkpoints through cycle{max(selected)}; '
                           'both phases of each force epoch are retained;no native response feedback.')
    (scratch/'prepare.json').write_text(json.dumps(proof,indent=2)+'\n')
    return proof


def restore(build,scratch):
    proof=json.loads((scratch/'prepare.json').read_text())
    path=build/proof['path']
    if hashlib.sha256(path.read_bytes()).hexdigest()!=proof['instrumented_sha256']:
        raise ValueError('RESOL changed after observer preparation;refusing to overwrite')
    original=(scratch/'original.F').read_bytes()
    if hashlib.sha256(original).hexdigest()!=proof['original_sha256']:
        raise ValueError('Original RESOL backup changed')
    path.write_bytes(original)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build','scratch']:parser.add_argument(name,type=Path)
    parser.add_argument('--restore',action='store_true')
    parser.add_argument('--runtime',action='store_true')
    parser.add_argument('--cycles', nargs='+', type=int)
    args=parser.parse_args()
    if args.restore:
        restore(args.build,args.scratch)
        print('Restored original RESOL.')
    else:
        result=prepare(args.vendor,args.build,args.scratch,args.runtime,args.cycles)
        print('Prepared original nodal observer:',result['instrumented_sha256'])
