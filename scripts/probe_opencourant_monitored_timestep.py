"""Compile the pinned single-volume MVOLUDT global timestep correction."""
import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import subprocess

from probe_opencourant_fabric_reference import COMMIT


def probe(vendor, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    relative = 'engine/source/airbag/mvoludt.F'
    raw = subprocess.check_output(['git', '-C', str(vendor), 'show', f'{COMMIT}:{relative}'])
    text = raw.decode()
    body = text[text.index('      DTX=ONE'):text.index('      RETURN')]
    wrapper = '''      PROGRAM MINIQA_MVOLUDT
      IMPLICIT NONE
      INTEGER I,ITYP,K1,KK1,STATUS,NVOLU,NIMV,NRVOLU,MONVOL(8)
      PARAMETER(NVOLU=1,NIMV=8,NRVOLU=32)
      DOUBLE PRECISION DTX,DTY,GAMA,P,V,S,ROT,AL,DT2,VOLMON(32)
      DOUBLE PRECISION ONE,ZERO
      PARAMETER(ONE=1D0,ZERO=0D0)
      DO
      MONVOL=0
      MONVOL(2)=2
      VOLMON=0D0
      READ(*,*,IOSTAT=STATUS)DT2,VOLMON(1),VOLMON(2),VOLMON(12),
     . VOLMON(16),VOLMON(5),VOLMON(18),VOLMON(21)
      IF(STATUS<0)EXIT
      IF(STATUS/=0)STOP 1
''' + body + '''      WRITE(*,'(ES26.17E3)')DT2
      ENDDO
      END
'''
    file = scratch/'oracle.F'
    file.write_text(wrapper)
    flags = ['-O0', '-ffp-contract=off', '-ffixed-line-length-none', '-fcheck=all']
    exe = scratch/'oracle'
    subprocess.run(['gfortran', *flags, str(file), '-o', str(exe)], check=True)
    controls = []
    for dt, gamma, mu, area, rho, pressure, volume in itertools.product(
            [1e-6, .0005, .013998126126688144, .1, 1.], [1.1, 1.4],
            [0., .01, .1, .5], [0., 230028.89863522613, 500000.],
            [0., 2.4e-7], [.00010135, .005], [1., 299000.]):
        controls.append(dict(candidate=dt, gamma=gamma, viscosity=mu, area=area,
            surface_density=rho, pressure=pressure, working_volume=volume+100., volume_allowance=100.))
    order = ['candidate', 'gamma', 'viscosity', 'pressure', 'working_volume', 'volume_allowance', 'area', 'surface_density']
    inputs = ''.join(' '.join(format(c[k], '.17g') for k in order)+'\n' for c in controls)
    (scratch/'inputs.txt').write_text(inputs)
    result = subprocess.check_output([str(exe)], input=inputs, text=True)
    (scratch/'output.txt').write_text(result)
    rows = result.splitlines()
    if len(rows) != len(controls): raise ValueError('Incomplete compiled MVOLUDT controls')
    for c, row in zip(controls, rows, strict=True): c['response'] = float(row)
    sha = lambda b: hashlib.sha256(b).hexdigest()
    doc = dict(commit=COMMIT, full_case_qualified=False, physical_work_certified=False,
        scope='Compiled original MVOLUDT with one active airbag; global correction after mechanical/gas minimum. Zero-density and finite-density branches; no full case qualification.',
        source=dict(path=relative, sha256=sha(raw)), wrapper_sha256=sha(file.read_bytes()),
        executable_sha256=sha(exe.read_bytes()), input_sha256=sha(inputs.encode()), output_sha256=sha(result.encode()),
        compiler_flags=flags, controls=controls)
    output.write_bytes(gzip.compress(json.dumps(doc, separators=(',', ':'), allow_nan=False).encode(), mtime=0))
    print(f'{len(controls)} compiled monitored-volume timestep controls retained')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['vendor', 'scratch', 'output']: p.add_argument(name, type=Path)
    a = p.parse_args()
    probe(a.vendor, a.scratch, a.output)
