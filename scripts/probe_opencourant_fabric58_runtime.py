"""Observe actual LAW58 engine material inputs and outputs without changing them."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil

from probe_opencourant_fabric58 import source
from probe_opencourant_fabric_reference import COMMIT
from probe_opencourant_qbat_velocity import constant_provenance


PHYSICAL_INPUTS = {
    'RBPLI_0000.rad': {'c1a195d0eddec01c0a124210118e8396ce6300d597a3fbaf4707e895f009b3e7'},
    'REFSTA_file': {'45f246bf9d23e63cf7718eb97aef7046a9bfb90e9d47930cb7136c3ad78dad15'},
    # The two include hashes differ only in the copyright attribution header.
    'qadiags.inc': {'bba8224a249c55a7551e2aec5931e327b104bf14d030a4f5f8f0784d691ed7e6',
                    '130b846f8a588888aa1839d18a7a147c1f8f9d5c2fcf93f92ff85dac96609a26'},
    # Original engine card with only END=.000051, TFILE=1e-5 and DTIX=1e-5.
    'RBPLI_0001.rad': {'fc7115fd1ffbc1a7b548c28a60004ccbdf2de0b386846d44b9ce6cfdaa0b4d8e'},
}


def validate_physical_launch(launch):
    """Reject changed original geometry, constitutive cards, or diagnostic controls."""
    if launch.get('case') != 'LOIS/LEAK_MAT/run2_LAW58_quads':
        raise ValueError('Unrelated physical LAW58 case')
    actual = launch.get('input_sha256', {})
    if any(actual.get(name) not in digests for name, digests in PHYSICAL_INPUTS.items()):
        raise ValueError('Original physical LAW58 inputs or short diagnostic controls changed')


def prepare(vendor, build_root, scratch):
    scratch.mkdir(parents=True, exist_ok=False)
    relative = 'engine/source/materials/mat/mat058/sigeps58c.F'
    path = build_root / relative
    before = path.read_bytes()
    identity = constant_provenance(source(vendor, relative), before)
    executable = build_root / 'engine/cbuild_engine_linux64_gf/engine_linux64_gf'
    (scratch / 'before.F').write_bytes(before)
    shutil.copy2(executable, scratch / 'engine.before')
    text = before.decode()
    marker = '      INTEGER I,J,NC,NT,ISENS,ITER,NITER,NINDX,NUMOFF,UNLOAD,IERR,'
    if text.count(marker) != 1:
        raise ValueError('LAW58 declaration anchor changed')
    text = text.replace(marker, '      INTEGER MINIQA_UNIT,MINIQA_I\n' + marker)

    def observation(phase):
        fields = '''     .      UPARAM,DBLE(IPARAM),RHO0(MINIQA_I),AREA(MINIQA_I),
     .      THK(MINIQA_I),THKLY(MINIQA_I),ALDT(MINIQA_I),SHF(1),
     .      EPSXX(MINIQA_I),EPSYY(MINIQA_I),EPSXY(MINIQA_I),
     .      EPSYZ(MINIQA_I),EPSZX(MINIQA_I),
     .      DEPSXX(MINIQA_I),DEPSYY(MINIQA_I),DEPSXY(MINIQA_I),
     .      DEPSYZ(MINIQA_I),DEPSZX(MINIQA_I),
     .      SIGOXX(MINIQA_I),SIGOYY(MINIQA_I),SIGOXY(MINIQA_I),
     .      SIGOYZ(MINIQA_I),SIGOZX(MINIQA_I),UVAR(MINIQA_I,:)'''
        if phase:
            fields += ''',
     .      SIGNXX(MINIQA_I),SIGNYY(MINIQA_I),SIGNXY(MINIQA_I),
     .      SIGNYZ(MINIQA_I),SIGNZX(MINIQA_I),
     .      SIGVXX(MINIQA_I),SIGVYY(MINIQA_I),SIGVXY(MINIQA_I),
     .      SIGVYZ(MINIQA_I),SIGVZX(MINIQA_I),
     .      SOUNDSP(MINIQA_I),VISCMAX(MINIQA_I),ETSE(MINIQA_I)'''
        return f'''C     MINIQA observation only; all original material inputs remain untouched.
      IF (TIME<=1D-4) THEN
!$OMP CRITICAL(MINIQA_FABRIC58_RUNTIME)
        OPEN(NEWUNIT=MINIQA_UNIT,FILE='miniqa_fabric58_runtime.txt',
     .    STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        DO MINIQA_I=1,NEL0
          WRITE(MINIQA_UNIT,'(*(ES26.17E3,1X))'){phase}D0,
     .      DBLE(NGL(MINIQA_I)),DBLE(NCYCLE),TIME,TIMESTEP(MINIQA_I),
     .      DBLE(NPT0),DBLE(IPT),DBLE(ISMSTR),
{fields}
        ENDDO
        CLOSE(MINIQA_UNIT)
!$OMP END CRITICAL(MINIQA_FABRIC58_RUNTIME)
      ENDIF
'''

    for anchor, phase in [('      NITER    = 3', 0), ('      RETURN', 1)]:
        if text.count(anchor) != 1:
            raise ValueError('LAW58 material observation anchor changed')
        text = text.replace(anchor, observation(phase) + anchor)
    path.write_text(text)
    (scratch / 'instrumented.F').write_text(text)
    report = dict(commit=COMMIT, source=relative, compatibility=identity,
                  before_source_sha256=hashlib.sha256(before).hexdigest(),
                  instrumented_source_sha256=hashlib.sha256(text.encode()).hexdigest(),
                  original_build_executable_sha256=hashlib.sha256(executable.read_bytes()).hexdigest(),
                  scope='Actual engine LAW58 point observations through time1e-4. '
                  'No physics, caller state or solver controls changed by instrumentation.',
                  columns=['phase','element','cycle','time','dt','integration_points','point','strain_mode',
                           'parameters[46]','integer_parameters[4]','density','area','thickness',
                           'layer_thickness','characteristic_length','shear_factor','shell_strain[5]',
                           'yarn_input[5]','old_stress[5]','state[40]',
                           'phase1:elastic_stress[5]','phase1:viscous_stress[5]',
                           'phase1:sound_speed','phase1:maximum_viscosity','phase1:stiffness_factor'])
    (scratch / 'prepare.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Prepared observation-only LAW58 engine inputs and outputs')


def retain(root, baseline, output):
    """Admit actual point controls only after unchanged-history and input audits."""
    case = 'LOIS/LEAK_MAT/run2_LAW58_quads'
    relative = Path('miniqa') / (case + '.json')
    observed = json.loads((root / 'output' / relative).read_text())
    original = json.loads((baseline / relative).read_text())
    launch = json.loads((root / 'launch.json').read_text())
    validate_physical_launch(launch)
    prepare_doc = json.loads((root / 'prepare.json').read_text())
    expected = dict(engine='9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df',
                    starter='122c09311ecf6155fb998cd980d4c478c01734fdd1d4287e6f7a817b62e39db8',
                    th_to_csv='704d647331ae4befd329d18b991d644f2af930abd117c5d204c23925f75fc8db')
    for data in [observed, original]:
        if data.get('case') != case or data['meta'].get('normal_termination') is not True \
                or data['meta'].get('engine_commit') != COMMIT or data['meta'].get('decimation') is not None:
            raise ValueError('Incomplete or unrelated actual source run')
        if data['meta'].get('deck_sha256') != dict(starter=launch['input_sha256']['RBPLI_0000.rad'],
                                                 engine=launch['input_sha256']['RBPLI_0001.rad']):
            raise ValueError('Executed reference decks differ from the audited physical launch')
    if original['meta'].get('exe_sha256') != expected:
        raise ValueError('Unmodified baseline executable changed')
    if observed['channels'] != original['channels'] or observed['time'] != original['time'] \
            or len(observed['channels']) != 37 or len(observed['time']) != 6:
        raise ValueError('Observation changed a complete original startup history')
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    if observed['meta']['exe_sha256']['engine'] != sha(root / 'exec/engine_linux64_gf') \
            or observed['meta']['exe_sha256']['engine'] != launch['executable_sha256']['engine_linux64_gf']:
        raise ValueError('Executed observer identity changed')
    traces = list((root / 'scratch').glob('*/miniqa_fabric58_runtime.txt'))
    if len(traces) != 1:
        raise ValueError('Exactly one actual material trace required')
    scratch = traces[0].parent
    executed = {name: sha(scratch / name) for name in launch['input_sha256']}
    if executed != launch['input_sha256']:
        raise ValueError('Executed physical inputs changed')
    rows = [[float(v) for v in line.split()] for line in traces[0].read_text().splitlines()]
    pairs = {}
    for row in rows:
        if len(row) != (119 if row[0] == 0. else 132) or any(not math.isfinite(v) for v in row):
            raise ValueError('Incomplete or nonfinite actual material record')
        phase, element, cycle, _, _, npt, point, mode = row[:8]
        if phase not in [0., 1.] or npt != 1. or point != 1. or mode != 4.:
            raise ValueError('Actual LAW58 property scope changed')
        key = (int(element), int(cycle))
        entry = pairs.setdefault(key, {})
        if int(phase) in entry:
            raise ValueError('Duplicate actual material epoch')
        entry[int(phase)] = row
    if len(pairs) != 612 * 6 or any(set(v) != {0, 1} for v in pairs.values()):
        raise ValueError('Every original shell and startup epoch required')
    controls = []
    for element in sorted({key[0] for key in pairs}):
        initial = pairs[(element, 0)][0]
        control = dict(element=element, parameters=initial[8:54], integer_parameters=initial[54:58],
                       initial_state=initial[79:119], initial_stress=initial[74:79], steps=[])
        previous_state = None
        previous_stress = None
        for cycle in range(6):
            before, after = pairs[(element, cycle)][0], pairs[(element, cycle)][1]
            if before[8:58] != initial[8:58]:
                raise ValueError('Material parameters changed during point history')
            if previous_state is not None and (before[79:118] != previous_state[:39]
                                               or before[74:79] != previous_stress):
                raise ValueError('Caller changed a material history outside the warp factor')
            step = dict(cycle=cycle, time=before[3], dt=before[4], density=before[58],
                        area=before[59], thickness=before[60], layer_thickness=before[61],
                        characteristic_length=before[62], shear_factor=before[63],
                        shell_strain=before[64:69], increment=before[69:74], warp=before[118],
                        state=after[79:119], stress=after[119:124], viscous_stress=after[124:129],
                        sound_speed=after[129], maximum_viscosity=after[130], stiffness_factor=after[131])
            control['steps'].append(step)
            previous_state, previous_stress = step['state'], step['stress']
        controls.append(control)
    document = dict(commit=COMMIT, case=case, qualified=False, physical_work_certified=False,
                    scope='Actual original612-shell LAW58 material inputs and outputs for six short '
                    'startup epochs, including zero-timestep initial force evaluation. Material replay '
                    'controls only; original engine kinematics/preload cannot drive production solves.',
                    source_preparation=prepare_doc, launch=launch, executed_input_sha256=executed,
                    trace_sha256=sha(traces[0]), observer_reference_sha256=sha(root / 'output' / relative),
                    original_reference_sha256=sha(baseline / relative),
                    unchanged_history_values=37 * 6, controls=controls)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(gzip.compress(json.dumps(document, allow_nan=False).encode(), mtime=0))
    print('Retained3672 actual LAW58 updates;all222 startup history values unchanged')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prepare_parser = sub.add_parser('prepare')
    for name in ['vendor', 'build_root', 'scratch']:
        prepare_parser.add_argument(name, type=Path)
    retain_parser = sub.add_parser('retain')
    for name in ['root', 'baseline', 'output']:
        retain_parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.vendor.resolve(), args.build_root.resolve(), args.scratch.resolve())
    else:
        retain(args.root.resolve(), args.baseline.resolve(), args.output.resolve())
