"""Observe original auto-selection shell flags and TYPE2 runtime dispatch."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from probe_opencourant_qbat_velocity import constant_provenance

PIN = '33e685176cccf0c539a3ce07aa2096985a284e2a'


def prepare(vendor, build, scratch):
    paths = ['engine/source/elements/forintc.F',
             'engine/source/interfaces/interf/i2for28.F',
             'engine/source/interfaces/interf/i2for28p.F']
    outputs = {}
    docs = {}
    for relative in paths:
        before = (build / relative).read_bytes()
        pinned = subprocess.check_output(['git', '-C', str(vendor), 'show', PIN + ':' + relative])
        provenance = constant_provenance(pinned, before)
        text = before.decode()
        assert 'MINIQA_AUTO' not in text
        if relative == paths[0]:
            anchor = '\n      INTEGER , INTENT(IN) :: GPU'
            assert text.count(anchor) == 1
            text = text.replace(anchor, '\n      INTEGER MINIQA_AUTO_U' + anchor)
            anchor = '\n            IXFEM   = IPARG(54,NG)'
            assert text.count(anchor) == 1
            capture = """C     MINIQA_AUTO observation only: processed shell group controls.
            IF(NUMNOD==786.AND.NSPMD==1.AND.NCYCLE<=2.AND.
     .         ITASK==0.AND.ITY==3)THEN
              OPEN(NEWUNIT=MINIQA_AUTO_U,
     .          FILE='miniqa_auto_shell_flags.txt',
     .          STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
              WRITE(MINIQA_AUTO_U,'(*(ES26.17E3,1X))')
     .          DBLE(NCYCLE),TT,DT1,DBLE(NG),DBLE(NEL),DBLE(NFT),
     .          DBLE(NPT),DBLE(JHBE),DBLE(ISMSTR),DBLE(ISTRA),
     .          DBLE(ITHK),DBLE(IPLA),DBLE(ISROT),DBLE(JSMS)
              CLOSE(MINIQA_AUTO_U)
            ENDIF
"""
            text = text.replace(anchor, '\n' + capture + anchor)
        else:
            anchor = ('      INTEGER I,NINDXC,NINDXP' if relative == paths[1]
                      else '      INTEGER I,ISN,NI,I0BASE,NINDXC,NINDXP')
            assert text.count(anchor) == 1
            text = text.replace(anchor, '      INTEGER MINIQA_AUTO_U\n'
                                '#include "com04_c.inc"\n'
                                '#include "com08_c.inc"\n'
                                '#include "com01_c.inc"\n' + anchor)
            anchor = '      IF (NINDXC > 0) THEN'
            assert text.count(anchor) == 1
            capture = """C     MINIQA_AUTO observation only: actual per-secondary mode.
      IF(NUMNOD==786.AND.NSPMD==1.AND.NCYCLE<=2)THEN
        OPEN(NEWUNIT=MINIQA_AUTO_U,
     .    FILE='miniqa_auto_tie_modes.txt',
     .    STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        DO I=1,NSN
          WRITE(MINIQA_AUTO_U,'(*(ES26.17E3,1X))')
     .      DBLE(NCYCLE),DBLE(NOINT),DBLE(NSN),DBLE(NMN),
     .      DBLE(I),DBLE(NSV(I)),DBLE(IPENA(I)),DBLE(PENFLAG),
     .      DBLE(IROT),VISC,DBLE(NINDXC),DBLE(NINDXP)
        ENDDO
        CLOSE(MINIQA_AUTO_U)
      ENDIF
"""
            capture = capture.replace('miniqa_auto_tie_modes.txt',
                                      'miniqa_auto_' + Path(relative).stem + '_tie_modes.txt')
            text = text.replace(anchor, '\n' + capture + anchor)
        outputs[relative] = (before, text.encode())
        docs[relative] = dict(compatibility=provenance,
                             before_sha256=hashlib.sha256(before).hexdigest(),
                             instrumented_sha256=hashlib.sha256(text.encode()).hexdigest())
    scratch.mkdir(parents=True, exist_ok=False)
    for relative, (before, after) in outputs.items():
        stem = Path(relative).stem
        (scratch / (stem + '.before.F')).write_bytes(before)
        (scratch / (stem + '.instrumented.F')).write_bytes(after)
    (scratch / 'prepare.json').write_text(json.dumps(dict(
        commit=PIN, files=docs, full_case_qualified=False,
        scope='Observation-only first three force epochs. No physical state mutation, response-driven native motion or case qualification.'), indent=2) + '\n')
    for relative, (_, after) in outputs.items():
        (build / relative).write_bytes(after)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['vendor', 'build', 'scratch']:
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.vendor, args.build, args.scratch)
