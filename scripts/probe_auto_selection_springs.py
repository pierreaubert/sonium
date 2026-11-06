"""Observe original SPR_BEAM states, including whole-element rupture transitions."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from probe_opencourant_qbat_velocity import constant_provenance

PIN = '33e685176cccf0c539a3ce07aa2096985a284e2a'


def prepare(vendor, build, scratch):
    relative = 'engine/source/elements/spring/r4def3.F'
    path = build / relative
    before = path.read_bytes()
    pinned = subprocess.check_output(['git', '-C', str(vendor), 'show', PIN+':'+relative])
    provenance = constant_provenance(pinned, before)
    text = before.decode()
    assert 'MINIQA_ASP' not in text
    fields = ['OFF(I)', 'E(I)']
    for group in ['DX DY DZ RX RY RZ', 'FX FY FZ XMOM YMOM ZMOM',
                  'FXEP FYEP FZEP XMEP YMEP ZMEP', 'DPX DPY DPZ RPX RPY RPZ',
                  'DPX2 DPY2 DPZ2 RPX2 RPY2 RPZ2']:
        fields += [name+'(I)' for name in group.split()]
    fields += ['E6(I,'+str(i)+')' for i in range(1,7)]
    fields += ['CRIT_NEW(I)', 'X0(I)', 'Y0(I)', 'Z0(I)']
    inputs = [name+'(I)' for name in 'EXX EYX EZX EXY EYY EZY EXZ EYZ EZZ EXX2 EYX2 EZX2 EXY2 EYY2 EZY2 EXZ2 EYZ2 EZZ2 RX1 RY1 RZ1 RX2 RY2 RZ2 VX1 VY1 VZ1 VX2 VY2 VZ2 ALDP AL2DP'.split()]
    anchor = '      INTEGER INDX(MVSIZ),'
    assert text.count(anchor) == 1
    declarations = ('      INTEGER MINIQA_ASP_U,MINIQA_ASP_K\n'
                    '      DOUBLE PRECISION MINIQA_ASP_BEFORE('+str(len(fields))+',MVSIZ)\n')
    text = text.replace(anchor, declarations+anchor)
    anchor = '      NOT_USED = ZERO'
    assert text.count(anchor) == 1
    capture = '      IF(NUMNOD==786.AND.NSPMD==1.AND.NEL==7)THEN\n        DO I=1,NEL\n'
    for i, field in enumerate(fields):
        capture += '          MINIQA_ASP_BEFORE('+str(i+1)+',I)='+field+'\n'
    capture += '        ENDDO\n      ENDIF\n'
    text = text.replace(anchor, capture+anchor)
    anchor = '      RETURN\n      END'
    assert text.count(anchor) == 1
    capture = """C     MINIQA_ASP observation only; no physical state mutation.
      IF(NUMNOD==786.AND.NSPMD==1.AND.NEL==7)THEN
        OPEN(NEWUNIT=MINIQA_ASP_U,FILE='miniqa_auto_springs.txt',
     .    STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        DO I=1,NEL
          IF(NCYCLE<=3.OR.MOD(NCYCLE,1000)==0.OR.
     .       OFF(I)<MINIQA_ASP_BEFORE(1,I))THEN
            WRITE(MINIQA_ASP_U,'(*(ES26.17E3,1X))')
"""
    values = ['DBLE(NCYCLE)', 'TT', 'DT1', 'DBLE(NGL(I))', 'DBLE(ISMDISP)', 'DBLE(SCODVER)']
    values += ['(MINIQA_ASP_BEFORE(MINIQA_ASP_K,I),MINIQA_ASP_K=1,'+str(len(fields))+')']
    values += fields + inputs
    capture += '\n'.join('     . '+v+(',' if i<len(values)-1 else '') for i,v in enumerate(values))+'\n'
    capture += """          ENDIF
        ENDDO
        CLOSE(MINIQA_ASP_U)
        IF(NCYCLE==0)THEN
          OPEN(NEWUNIT=MINIQA_ASP_U,
     .      FILE='miniqa_auto_spring_properties.txt',
     .      STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
          DO I=1,NEL
            WRITE(MINIQA_ASP_U,'(*(ES26.17E3,1X))')DBLE(NGL(I)),
     .        (GEO(MINIQA_ASP_K,MGN(I)),MINIQA_ASP_K=1,194),
     .        (DBLE(IGEO(MINIQA_ASP_K,MGN(I))),MINIQA_ASP_K=1,120)
          ENDDO
          CLOSE(MINIQA_ASP_U)
        ENDIF
      ENDIF
"""
    text = text.replace(anchor, capture+anchor)
    scratch.mkdir(parents=True, exist_ok=False)
    (scratch/'r4def3.before.F').write_bytes(before)
    (scratch/'r4def3.instrumented.F').write_text(text)
    (scratch/'prepare.json').write_text(json.dumps(dict(commit=PIN,source=relative,
        compatibility=provenance,before_sha256=hashlib.sha256(before).hexdigest(),
        instrumented_sha256=hashlib.sha256(text.encode()).hexdigest(),
        state_fields=fields,input_fields=inputs,header=['cycle','time','dt','element','ISMDISP','SCODVER'],
        full_case_qualified=False,scope='Observation-only states before/after R4DEF3 at selected epochs and every rupture transition. No trajectory mutation.'),indent=2)+'\n')
    path.write_text(text)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build','scratch']:
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    prepare(args.vendor,args.build,args.scratch)
