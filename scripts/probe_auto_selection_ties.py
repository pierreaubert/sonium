"""Observe original formulation28 kinematic tie force/mass transfer only."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from probe_opencourant_qbat_velocity import constant_provenance

PIN = '33e685176cccf0c539a3ce07aa2096985a284e2a'


def prepare(vendor, build, scratch):
    relative = 'engine/source/interfaces/interf/i2for28p_cin.F'
    path = build / relative
    before = path.read_bytes()
    pinned = subprocess.check_output(['git', '-C', str(vendor), 'show', PIN + ':' + relative])
    compatibility = constant_provenance(pinned, before)
    text = before.decode()
    assert 'MINIQA_AT' not in text
    anchor = '      INTEGER I, J, K,J1,J2,J3,J4, II, L, NN,I0BASE'
    assert text.count(anchor) == 1
    text = text.replace(anchor, '      INTEGER MINIQA_AT_U, MINIQA_AT_J\n' + anchor)
    guard = ('NSN==7.AND.NIR==4.AND.WEIGHT(I)==1.AND.\n'
             '     . (NCYCLE<=2.OR.NCYCLE==100.OR.NCYCLE==1000.OR.\n'
             '     . NCYCLE==4000.OR.NCYCLE==10000.OR.NCYCLE==30000.OR.\n'
             '     . NCYCLE==49000)')
    header = [f'DBLE({v})' for v in ['NCYCLE', 'I0BASE', 'II', 'I', 'J1', 'J2', 'J3', 'J4',
                                            'NSN', 'NMN', 'NIR', 'I2SIZE', 'IRODDL', 'IDEL2']]
    inputs = [f'{a}({d},{n})' for n in ['I', 'J1', 'J2', 'J3', 'J4']
              for a in ['X', 'A', 'AR'] for d in range(1, 4)]
    inputs += [f'{a}({n})' for n in ['I', 'J1', 'J2', 'J3', 'J4']
               for a in ['MS', 'IN', 'STIFN', 'STIFR']]
    inputs += ['DBLE(WEIGHT(I))', 'CRST(1,II)', 'CRST(2,II)']
    outputs = ['MS(I)', 'IN(I)', 'STIFN(I)', 'STIFR(I)', 'DMAST']
    outputs += [f'DPARA({j},II)' for j in range(1, 8)]
    outputs += [f'(FSKYI2(MINIQA_AT_J,IADI2({j},I0)),\n'
                '     . MINIQA_AT_J=1,I2SIZE)' for j in range(1, 5)]

    def capture(tag, values):
        fields = [str(tag) + 'D0'] + header + values
        out = ('      IF(' + guard + ')THEN\n'
               '        OPEN(NEWUNIT=MINIQA_AT_U,\n'
               "     . FILE='miniqa_auto_ties.txt',STATUS='UNKNOWN',\n"
               "     . POSITION='APPEND',ACTION='WRITE')\n"
               "        WRITE(MINIQA_AT_U,'(*(ES26.17E3,1X))')\n")
        out += '\n'.join('     . ' + v + (',' if j < len(fields) - 1 else '')
                         for j, v in enumerate(fields)) + '\n'
        return out + '        CLOSE(MINIQA_AT_U)\n      ENDIF\n'

    anchor = '        IF (WEIGHT(I)==1) THEN'
    assert text.count(anchor) == 1
    text = text.replace(anchor, capture(0, inputs) + anchor)
    anchor = '        CALL I2FORCES(X       ,FS     ,FX     ,FY      ,FZ     ,'
    assert text.count(anchor) == 1
    text = text.replace(anchor, capture(1, outputs) + anchor)
    scratch.mkdir(parents=True, exist_ok=False)
    (scratch / 'i2for28p_cin.before.F').write_bytes(before)
    (scratch / 'i2for28p_cin.instrumented.F').write_text(text)
    (scratch / 'prepare.json').write_text(json.dumps(dict(
        commit=PIN, source=relative, compatibility=compatibility,
        before_sha256=hashlib.sha256(before).hexdigest(),
        instrumented_sha256=hashlib.sha256(text.encode()).hexdigest(),
        header_fields=header, input_fields=inputs, output_fields=outputs,
        full_case_qualified=False, physical_work_certified=False,
        scope='Observation only: original seven-secondary TYPE2 kinematic transfers at nine force epochs. No physical mutation.'
    ), indent=2) + '\n')
    path.write_text(text)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['vendor', 'build', 'scratch']:
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    prepare(a.vendor, a.build, a.scratch)
