"""Compile the original analytic LAW58 reference-preload material/force/work path."""
import argparse
import gzip
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import re
import subprocess

from probe_opencourant_fabric58 import source, units, without_headers
from probe_opencourant_fabric_reference import COMMIT


DRIVER = '''      PROGRAM MINIQA_PRELOAD58
      IMPLICIT NONE
      DOUBLE PRECISION PAR(16),UPARAM(46),UVAR(1,40),DIR1(1,2),
     . DIR2(1,2),FOR(1,5),EINT(1,2),GSTR(1,8),THK(1),AREA(1),
     . EXX(1),EYY(1),EXY(1),NPFF(1),TF(1),INITIAL_TANGENT
      INTEGER IPARAM(4),IFUNC(6),NPF(1),STATUS,NSTEP,J
      DO
      READ(*,*,IOSTAT=STATUS)PAR,INITIAL_TANGENT,THK,NSTEP
      IF(STATUS<0)EXIT
      IF(STATUS/=0)STOP 1
      CALL MINIQA_INIT(PAR,UPARAM,IPARAM)
      WRITE(*,'(*(ES26.17E3,1X))')UPARAM
      UVAR=0D0
      UVAR(1,6)=INITIAL_TANGENT
      UVAR(1,10)=INITIAL_TANGENT*UPARAM(13)
      UVAR(1,14)=5D0
      UVAR(1,40)=1D0
      FOR=0D0
      EINT=0D0
      GSTR=0D0
      IFUNC=0
      NPF=0
      TF=0D0
      DO J=1,NSTEP
      READ(*,*)DIR1,DIR2,AREA,EXX,EYY,EXY
      GSTR(1,1)=GSTR(1,1)+EXX(1)
      GSTR(1,2)=GSTR(1,2)+EYY(1)
      GSTR(1,3)=GSTR(1,3)+EXY(1)
      CALL CM58_REFSTA(1,46,4,UPARAM,IPARAM,FOR,EINT,GSTR,THK,
     . DIR1,DIR2,40,UVAR,6,IFUNC,NPF,TF,AREA,EXX,EYY,EXY)
      WRITE(*,'(*(ES26.17E3,1X))')FOR,EINT,UVAR
      ENDDO
      ENDDO
      END
'''


def probe(vendor, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    unit, sources = units(vendor)
    relative = 'starter/source/materials/mat/mat058/cm58_refsta.F'
    raw = source(vendor, relative)
    reference = without_headers(raw.decode())
    reference = re.sub(r'#include\s+"implicit_f.inc"',
                       '      USE CONSTANT_MOD\n      IMPLICIT NONE', reference)
    reference = re.sub(r'#include\s+"mvsiz_p.inc"',
                       '      INTEGER,PARAMETER :: MVSIZ=128', reference)
    reference = reference.replace('my_real', 'DOUBLE PRECISION')
    if '#include' in reference:
        raise ValueError('Unknown reference-material framework include')
    file = scratch / 'oracle.F'
    file.write_text(unit + reference + DRIVER)
    exe = scratch / 'oracle'
    flags = ['-O0', '-ffp-contract=off', '-ffixed-line-length-none',
             '-fcheck=all', '-finit-real=snan', '-ffpe-trap=invalid,zero,overflow']
    subprocess.run(['gfortran', *flags, str(file), '-o', str(exe)], cwd=scratch, check=True)
    controls, lines = [], []
    for variant, zero_stress, angle in product(range(3), [0., 1.], [0., .4, -.7]):
        par = [.38, .38, 0., 0., .01, .095, .190, 45., .05, 0.,
               1., 1., .1, .1, 0., zero_stress]
        if variant == 1:
            par[:4] = [.52, .27, .2, .4]
            par[10:14] = [2., 3., .15, .07]
        elif variant == 2:
            par[2:4] = [60., 80.]
            par[6:8] = [.22, 30.]
        initial_tangent = math.tan(angle)
        control = dict(parameters=par, initial_shear_tangent=initial_tangent,
                       characteristic_length=5., thickness=.3, steps=[])
        increments = [(0.,0.,0.), (.02,.01,.02), (.04,-.03,-.03),
                      (-.5,-.02,.01), (-.4,.01,-.02), (.2,.03,.03),
                      (1.,-.01,-.04), (-.1,.02,.02)]
        lines.append(' '.join(map(str, [*par, initial_tangent, .3, len(increments)])))
        total = [0., 0., 0.]
        for i, inc in enumerate(increments):
            a = .17 * i
            b = a + math.pi / 2 - angle - .09 * i
            directions = [[math.cos(a),math.sin(a)], [math.cos(b),math.sin(b)]]
            total = [v + d for v, d in zip(total, inc)]
            step = dict(directions=directions, area=25.+i*.7, increment=list(inc), total_strain=total[:])
            control['steps'].append(step)
            lines.append(' '.join(map(str, [*directions[0], *directions[1], step['area'], *inc])))
        controls.append(control)
    input_text = '\n'.join(lines) + '\n'
    (scratch / 'input.txt').write_text(input_text)
    result = subprocess.run([str(exe)], input=input_text, text=True, capture_output=True, check=True)
    (scratch / 'output.txt').write_text(result.stdout)
    rows = iter(result.stdout.splitlines())
    for control in controls:
        control['processed_parameters'] = list(map(float, next(rows).split()))
        for step in control['steps']:
            values = list(map(float, next(rows).split()))
            if len(values) != 47 or any(not math.isfinite(v) for v in values):
                raise ValueError('Incomplete or nonfinite original reference output')
            step.update(resultants=values[:5], reported_work=values[5:7], state=values[7:])
    if next(rows, None) is not None:
        raise ValueError('Extra reference-preload output')
    sources.append(dict(path=relative, sha256=hashlib.sha256(raw).hexdigest()))
    document = dict(commit=COMMIT, full_case_qualified=False, physical_work_certified=False,
                    scope='Original analytic CM58_REFSTA with processed source parameters, '
                    'rotating/skewed direction pairs and synthetic membrane histories. '
                    'Material/force/work controls only; no original reference-geometry or trajectory claim.',
                    sources=sources, compiler_flags=flags,
                    wrapper_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                    executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(), controls=controls)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(gzip.compress(json.dumps(document, allow_nan=False).encode(), mtime=0))
    print(f'{len(controls)} reference histories;{sum(len(c["steps"]) for c in controls)} source preload updates')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','scratch','output']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    probe(args.vendor.resolve(), args.scratch.resolve(), args.output.resolve())
