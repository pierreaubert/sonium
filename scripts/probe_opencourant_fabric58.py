"""Compile original LAW58 processing and point updates for the LEAK material.

This is constitutive evidence only. It does not qualify a full miniqa case.
The original engine routine is retained in full, including inactive branches.
The curve stub aborts if reached: these controls cover the original analytic,
no-hysteresis material, not tabulated or hysteretic variants.
"""
import argparse
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path
import re
import subprocess

from probe_opencourant_fabric_reference import COMMIT


def source(vendor, path):
    return subprocess.check_output(['git', '-C', str(vendor), 'show', f'{COMMIT}:{path}'])


def without_headers(text):
    return '\n'.join(line for line in text.splitlines()
                     if not line.startswith(('Copyright>', '!||'))) + '\n'


def units(vendor):
    paths = ['engine/source/materials/mat/mat058/sigeps58c.F',
             'starter/source/materials/mat/mat058/hm_read_mat58.F',
             'common_source/modules/constant_mod.F']
    raw = [source(vendor, p) for p in paths]
    engine, starter, constants = [v.decode() for v in raw]
    constants = without_headers(constants).replace('#include "my_real.inc"', '')
    constants = constants.replace('my_real', 'DOUBLE PRECISION')
    # Replace external framework types and common-block plumbing, retaining
    # the original complete constitutive routine and its arithmetic.
    engine = without_headers(engine)
    engine = engine.replace('      USE TABLE_MOD', '      USE MINIQA_TYPES')
    engine = engine.replace('      USE INTERFACE_TABLE_MOD', '')
    engine = engine.replace('      USE SENSOR_MOD', '')
    engine = re.sub(r'#include\s+"implicit_f.inc"',
                    '      USE CONSTANT_MOD\n      IMPLICIT NONE', engine)
    engine = re.sub(r'#include\s+"mvsiz_p.inc"',
                    '      INTEGER, PARAMETER :: MVSIZ=128', engine)
    engine = re.sub(r'#include\s+"param_c.inc"',
                    '      INTEGER, PARAMETER :: NPROPM=200', engine)
    engine = re.sub(r'#include\s+"com04_c.inc"',
                    '      DOUBLE PRECISION TT\n      INTEGER ISIGI\n'
                    '      COMMON /MINIQA_TIME/ TT,ISIGI', engine)
    engine = re.sub(r'#include\s+"(?:com01_c|com08_c|vectorize).inc"', '', engine)
    engine = engine.replace('my_real', 'DOUBLE PRECISION')
    if '#include' in engine:
        raise ValueError('Unexpected framework include')
    a = starter.index('      LC0 = ONE / NT')
    b = starter.index('      NUVAR   = 40', a)
    coefficients = starter[a:b]
    a = starter.index('      MATPARAM%UPARAM(:) = ZERO')
    b = starter.index('      YOUNG = MAX(KC,KT)', a)
    assignments = starter[a:b].replace('MATPARAM%', '')
    initializer = '''      SUBROUTINE MINIQA_INIT(PAR,UPARAM,IPARAM)
      USE CONSTANT_MOD
      IMPLICIT NONE
      DOUBLE PRECISION PAR(16),UPARAM(46)
      INTEGER IPARAM(4),NC,NT,ULOAD,ISENS,ILOAD
      DOUBLE PRECISION LC0,LT0,DC0,DT0,HC0,HT0,KC,KT,KKC,KKT,
     . KFC,KFT,FLEX1,FLEX2,EC,ET,BC,BT,EMBC,EMBT,PHI_LOCK,COSIN,
     . TAN_LOCK,G,GT,G0,GB,GFROT,GSH,VISCE,VISCG,AREAMIN1,AREAMIN2,
     . ZEROSTRESS,YFAC(6)
      EC=PAR(1)
      ET=PAR(2)
      BC=PAR(3)
      BT=PAR(4)
      FLEX1=PAR(5)
      FLEX2=PAR(5)
      G0=PAR(6)
      GT=PAR(7)
      PHI_LOCK=PAR(8)
      VISCE=PAR(9)
      VISCG=PAR(10)
      NC=NINT(PAR(11))
      NT=NINT(PAR(12))
      EMBC=PAR(13)
      EMBT=PAR(14)
      AREAMIN1=PAR(15)
      ZEROSTRESS=PAR(16)
      GFROT=ZERO
      GSH=ZERO
      ILOAD=0
      ULOAD=0
      ISENS=0
      YFAC=ONE
''' + coefficients + assignments + '''      END
'''
    types = '''      MODULE MINIQA_TYPES
      TYPE TTABLE
        INTEGER UNUSED
      END TYPE
      TYPE SENSOR_STR_
        DOUBLE PRECISION TSTART
      END TYPE
      END MODULE
'''
    stub = '''      DOUBLE PRECISION FUNCTION FINTER(ID,X,NPF,TF,DYDX)
      IMPLICIT NONE
      INTEGER ID,NPF(*)
      DOUBLE PRECISION X,TF(*),DYDX
      STOP 'UNSUPPORTED: tabulated LAW58 curve reached'
      END
'''
    return constants + types + initializer + engine + stub, [
        dict(path=p, sha256=hashlib.sha256(v).hexdigest())
        for p, v in zip(paths, raw, strict=True)]


DRIVER = '''      PROGRAM MINIQA_FABRIC58
      USE MINIQA_TYPES
      IMPLICIT NONE
      DOUBLE PRECISION PAR(16),UPARAM(46),UVAR(1,40),TT,TIME,
     . RHO(1),AREA(1),THK(1),ALDT(1),DT(1),TANA(1),SHF(1),
     . STRAIN(1,5),DEPS(1,5),OLD(1,5),STRESS(1,5),VISC(1,5),
     . EINT(1,2),THKLY(1),PLA(1),OFF(1),OFFGG(1),PM(200,1),
     . SOUND(1),VMAX(1),ETSE(1),YLD(1),TF(1),WARP,INITIAL_ANGLE
      INTEGER IPARAM(4),KFUNC(6),NPF(1),NGL(1),MAT(1),STATUS,
     . NSTEP,J,NPT0,ISIGI
      COMMON /MINIQA_TIME/ TT,ISIGI
      TYPE(TTABLE) TABLE(1)
      TYPE(SENSOR_STR_) SENSORS(1)
      DO
      READ(*,*,IOSTAT=STATUS)PAR,RHO,AREA,THK,ALDT,NPT0,WARP,
     . INITIAL_ANGLE,NSTEP
      IF(STATUS<0)EXIT
      IF(STATUS/=0)STOP 1
      CALL MINIQA_INIT(PAR,UPARAM,IPARAM)
      WRITE(*,'(*(ES26.17E3,1X))')UPARAM
      UVAR=0D0
      UVAR(1,6)=INITIAL_ANGLE
      UVAR(1,10)=INITIAL_ANGLE*UPARAM(13)
      UVAR(1,14)=ALDT(1)
      UVAR(1,40)=WARP
      TANA=INITIAL_ANGLE
      KFUNC=0
      NPF=0
      TF=0D0
      NGL=1
      MAT=1
      EINT=0D0
      THKLY=THK
      PLA=0D0
      OFF=1D0
      OFFGG=1D0
      PM=0D0
      SHF=5D0/6D0
      YLD=0D0
      ISIGI=0
      STRAIN=0D0
      OLD=0D0
      SENSORS(1)%TSTART=0D0
      DO J=1,NSTEP
      READ(*,*)TIME,DT,DEPS,STRAIN
      TT=TIME
      STRESS=0D0
      VISC=0D0
      CALL SIGEPS58C(1,46,40,6,KFUNC,NPF,NPT0,1,1,TF,TIME,DT,
     . UPARAM,RHO,AREA,EINT,THKLY,4,IPARAM,
     . DEPS(1,1),DEPS(1,2),DEPS(1,3),DEPS(1,4),DEPS(1,5),
     . STRAIN(1,1),STRAIN(1,2),STRAIN(1,3),STRAIN(1,4),STRAIN(1,5),
     . OLD(1,1),OLD(1,2),OLD(1,3),OLD(1,4),OLD(1,5),
     . STRESS(1,1),STRESS(1,2),STRESS(1,3),STRESS(1,4),STRESS(1,5),
     . VISC(1,1),VISC(1,2),VISC(1,3),VISC(1,4),VISC(1,5),
     . SOUND,VMAX,THK,PLA,UVAR,OFF,NGL,PM,MAT,ETSE,SHF,YLD,TANA,
     . ALDT,SENSORS,11,TABLE,OFFGG)
      WRITE(*,'(*(ES26.17E3,1X))')STRESS,VISC,SOUND,VMAX,ETSE,
     . TANA,UVAR
      OLD=STRESS
      ENDDO
      ENDDO
      END
'''


def probe(vendor, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    unit, sources = units(vendor)
    path = scratch / 'oracle.F'
    path.write_text(unit + DRIVER)
    exe = scratch / 'oracle'
    flags = ['-O0', '-ffp-contract=off', '-ffixed-line-length-none',
             '-fcheck=all', '-finit-real=snan', '-ffpe-trap=invalid,zero,overflow']
    subprocess.run(['gfortran', *flags, str(path), '-o', str(exe)],
                   cwd=scratch, check=True)
    scenarios, lines = [], []
    for dt, variant in product([.001, .01, .1], range(3)):
        for zero_stress in [0., 1.]:
            for angle in [0., .2, -.3]:
                for warp in [1., .5, .005]:
                    par = [.38, .38, 0., 0., .01, .095, .190, 45., .05, 0.,
                           1., 1., .1, .1, 0., zero_stress]
                    if variant == 1:
                        par[:4] = [.52, .27, .2, .4]
                        par[10:15] = [2., 3., .15, .07, .99]
                    elif variant == 2:
                        par[2:4] = [60., 80.]
                        par[6:9] = [.22, 30., 0.]
                        par[10:15] = [1., 2., .2, .12, .95]
                    npt = 5 if variant == 2 else 1
                    steps, total = [], [0., 0., 0., 0., 0.]
                    rates = [(0., 0., angle), (.02, .01, .4), (.04, -.03, 1.2),
                             (.01, .02, -1.3), (-.03, -.02, .1), (.05, .04, -.2),
                             (-.02, .03, .3), (0., 0., angle)]
                    lines.append(' '.join(map(str, [*par, 8e-7, 25., .3, 5.,
                                                     npt, warp, angle, len(rates)])))
                    for i, (ex, ey, tan) in enumerate(rates):
                        deps = [ex, ey, tan, .002 * i, -.001 * i]
                        total = [total[0] + ex, total[1] + ey, tan, 0., 0.]
                        step = dict(time=i * dt, dt=dt, increment=deps, strain=total[:])
                        steps.append(step)
                        lines.append(' '.join(map(str, [step['time'], dt, *deps, *total])))
                    scenarios.append(dict(parameters=par, density=8e-7, area=25.,
                                          thickness=.3, characteristic_length=5.,
                                          integration_points=npt, warp=warp,
                                          material_variant=variant,
                                          initial_shear_tangent=angle, steps=steps))
    input_text = '\n'.join(lines) + '\n'
    (scratch / 'input.txt').write_text(input_text)
    result = subprocess.run([str(exe)], input=input_text, text=True,
                            capture_output=True, check=True)
    (scratch / 'output.txt').write_text(result.stdout)
    rows = iter(result.stdout.splitlines())
    for scenario in scenarios:
        scenario['processed_parameters'] = list(map(float, next(rows).split()))
        for step in scenario['steps']:
            values = list(map(float, next(rows).split()))
            if len(values) != 54:
                raise ValueError('Incomplete LAW58 point state')
            step.update(stress=values[:5], viscous_stress=values[5:10],
                        sound_speed=values[10], maximum_viscosity=values[11],
                        stiffness_factor=values[12], shear_tangent=values[13],
                        state=values[14:])
    if next(rows, None) is not None:
        raise ValueError('Unexpected extra source output')
    document = dict(commit=COMMIT, sources=sources, compiler_flags=flags,
                    wrapper_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                    qualified=False, scope='Original analytic LAW58 point controls only; '
                    'synthetic caller states, original LEAK material parameters and '
                    'anisotropic/softening/area-attenuation parameter controls. '
                    'No full-model or reference-geometry initialization claim.',
                    controls=scenarios)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(gzip.compress(json.dumps(document, allow_nan=False).encode(), mtime=0))
    print(f'{len(scenarios)} LAW58 histories;{sum(len(s["steps"]) for s in scenarios)} point updates;no case qualification')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['vendor', 'scratch', 'output']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    probe(args.vendor.resolve(), args.scratch.resolve(), args.output.resolve())
