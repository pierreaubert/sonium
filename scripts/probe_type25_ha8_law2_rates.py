"""Compile pinned original M2LAW rate predictor, hardening and return mapping."""
import argparse
import gzip
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import subprocess

from probe_type25_ha8_operator import COMMIT


def probe(vendor, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    path = 'engine/source/materials/mat/mat002/m2law.F'
    raw = subprocess.check_output(['git', '-C', str(vendor), 'show', f'{COMMIT}:{path}'])
    text = raw.decode()
    predictor = text[text.index('      DO I=1,NEL\n        P  ='):]
    predictor = predictor[:predictor.index('      ENDDO')+len('      ENDDO')]
    hardening = text[text.index('        IF(CN==ONE) THEN'):
                     text.index('      ELSE     ! kinematic hardening')]
    correction = text[text.index('        DO I=1,NEL\n          SCALE='):]
    correction = correction[:correction.index('        ENDDO')+len('        ENDDO')]
    blocks = [predictor, hardening, correction]
    header = '''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER, PARAMETER :: NEL=1
      INTEGER I,IOSTATUS
      REAL*8, PARAMETER :: ZERO=0D0,ONE=1D0,TWO=2D0,
     . THREE=3D0,HALF=.5D0,THIRD=1D0/3D0,EM15=1D-15,
     . ONEP333=4D0/3D0
      REAL*8 SIG(1,6),EPXE(1),G(1),D1(1),D2(1),D3(1),
     . D4(1),D5(1),D6(1),SSP(1),DAV(1),AJ2(1),AK(1),
     . QH(1),EPD(1),CA(1),SIGMX(1),SIGY(1),DPLA(1),
     . P,G1,G2,DT1,BULK,RHO0,CB,CN,EPMX,FISOKIN,SCALE
      DO
      READ(*,*,IOSTAT=IOSTATUS)G,CA,CB,CN,SIGMX,EPXE,DT1
      IF(IOSTATUS<0) EXIT
      IF(IOSTATUS/=0) STOP 1
      READ(*,*)SIG,D1,D2,D3,D4,D5,D6
      BULK=1;RHO0=1;EPD=1;EPMX=1D30;FISOKIN=0
'''
    source = scratch/'probe.f'
    source.write_text(header+'\n'.join(blocks)+
                      "\n      WRITE(*,'(*(ES26.17E3,1X))')SIG,DPLA,SIGY\n      ENDDO\n      END\n")
    exe = scratch/'oracle'
    subprocess.run(['gfortran', '-O0', '-ffp-contract=off', '-frounding-math',
                    '-ffixed-line-length-none', '-fcheck=all', str(source), '-o', str(exe)], check=True)
    records, inputs = [], []
    rates = [[.01, -.003, .002, .004, 0., 0.], [0., 0., 0., .01, -.02, .003],
             [.01, .01, .01, 0., 0., 0.], [-.001, .0005, .0005, 0., 0., 0.]]
    stresses = [[.1, -.05, -.05, .02, 0., 0.], [3.1, 2.95, 2.95, .02, 0., 0.], [0.]*6]
    for shear, ep, dt, rate, stress, exponent, cap in product(
            [35., 14., 0.], [0., .0001, .05, .5], [.0002, .0001, .03, 1.],
            rates, stresses, [.6, 1., 1.4], [1e30, .17]):
        records.append(dict(shear=shear, plastic_strain=ep, dt=dt, rate=rate, stress=stress,
                            a=.15, b=.2, exponent=exponent, cap=cap))
        inputs.append(' '.join(f'{v:.17e}' for v in [shear, .15, .2, exponent, cap, ep, dt])+'\n'+
                      ' '.join(f'{v:.17e}' for v in stress+rate)+'\n')
    input_path = scratch/'inputs.txt'
    input_path.write_text(''.join(inputs))
    with input_path.open() as stream:
        result = subprocess.check_output([str(exe)], stdin=stream, text=True)
    (scratch/'outputs.txt').write_text(result)
    for record, row in zip(records, result.splitlines(), strict=True):
        values = list(map(float, row.split()))
        assert len(values) == 8 and all(map(math.isfinite, values))
        record.update(expected_deviator=values[:6], expected_plastic_increment=values[6],
                      expected_previous_yield=values[7])
    document = dict(verified=False, qualified=False,
                    scope='Compiled original explicit isotropic M2LAW rate predictor and return map; no pressure, failure, energy or full-case qualification.',
                    source_commit=COMMIT, source_file=path,
                    source_sha256=hashlib.sha256(raw).hexdigest(),
                    block_sha256=[hashlib.sha256(b.encode()).hexdigest() for b in blocks],
                    wrapper_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                    compiler=subprocess.check_output(['gfortran', '--version'], text=True).splitlines()[0],
                    records=records)
    output.write_bytes(gzip.compress((json.dumps(document, indent=2)+'\n').encode(), mtime=0))
    print(f'{len(records)} compiled rate-based M2LAW controls retained')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['vendor', 'scratch', 'output']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    probe(args.vendor, args.scratch, args.output)
