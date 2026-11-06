"""Prepare an opt-in Johnson failure timestep experiment on clean pinned source.

The constitutive and per-visit fading operations remain byte-for-byte intact.
An independent read-only pass proposes a smaller NEXT integration interval.
This is a numerical source variant, never an unmodified-source reference.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

PIN = '33e685176cccf0c539a3ce07aa2096985a284e2a'
MODULE = '''! Opt-in serial, double-precision numerical timestep controller.
module miniqa_failure_dt_mod
  implicit none
  real(kind=8) :: mq_max = 0.d0, mq_floor = 0.d0, mq_next = huge(1.d0)
contains
  subroutine mq_initialize(nthreads, nranks)
    integer, intent(in) :: nthreads, nranks
    integer :: status
    character(len=96) :: value
    value = ' '
    call get_environment_variable('MINIQA_JOHNSON_DT_MS', value, status=status)
    if (status == 1) return
    if (status /= 0) error stop 'Unreadable MINIQA Johnson timestep'
    if (len_trim(value) == 0) return
    read(value, *, iostat=status) mq_max
    if (status /= 0) error stop 'Invalid MINIQA Johnson timestep'
    if (.not.(mq_max > 0.d0 .and. mq_max < huge(mq_max))) &
      error stop 'Finite positive MINIQA Johnson timestep required'
    if (nthreads /= 1 .or. nranks /= 1) &
      error stop 'MINIQA Johnson controller requires serial execution'
    ! Both maximum and event floor halve between independently refined levels.
    mq_floor = mq_max / 65536.d0
  end subroutine

  subroutine mq_collect(off, damage, plastic, dt, xx, yy, zz, xy, yz, zx, &
                        d1, d2, d3, eps_min)
    real(kind=8), intent(in) :: off, damage, plastic, dt
    real(kind=8), intent(in) :: xx, yy, zz, xy, yz, zx, d1, d2, d3, eps_min
    real(kind=8) :: p, vm, eps, increment, candidate
    if (off > 0.d0 .and. off < 1.d0) then
      mq_next = min(mq_next, mq_floor)
    else if (off == 1.d0 .and. damage > 0.d0 .and. damage < 1.d0 &
             .and. plastic > 0.d0 .and. dt > 0.d0) then
      p = (xx + yy + zz) / 3.d0
      vm = sqrt(3.d0 * (0.5d0*((xx-p)**2+(yy-p)**2+(zz-p)**2) &
                        + xy**2 + yz**2 + zx**2))
      eps = max(eps_min, d1+d2*exp(d3*p/max(1.d-20,vm)))
      if (eps > 0.d0) then
        increment = plastic / eps
        candidate = max(mq_floor, 0.5d0*(1.d0-damage)*dt/increment)
        mq_next = min(mq_next, candidate)
      end if
    end if
  end subroutine
end module
'''


def once(text, marker, replacement):
    if text.count(marker) != 1:
        raise ValueError('Pinned source marker changed: ' + marker[:100])
    return text.replace(marker, replacement, 1)


def prepare(root, proof):
    commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain'], text=True)
    # The dependency symlink is an external build input, not engine source.
    if commit != PIN or any(line[3:] != 'extlib' for line in dirty.splitlines()):
        raise ValueError('Clean pinned source required')
    driver = root / 'engine/source/engine/resol.F'
    failure = root / 'engine/source/materials/fail/johnson_cook/fail_johnson.F'
    module = root / 'engine/source/modules/miniqa_failure_dt_mod.F90'
    original_driver, original_failure = driver.read_text(), failure.read_text()
    new_driver = once(original_driver, '              USE COMMAND_LINE_ARGS_MOD',
                      '              USE MINIQA_FAILURE_DT_MOD\n              USE COMMAND_LINE_ARGS_MOD')
    new_driver = once(new_driver, ' 100          CONTINUE\n',
                      '''              CALL MQ_INITIALIZE(NTHREAD,NSPMD)
 100          CONTINUE
              MQ_NEXT=HUGE(MQ_NEXT)
''')
    new_driver = once(new_driver, '              DT2OLD=DT2\n', '''              IF(MQ_MAX>0.D0)THEN
                DT2=MIN(DT2,MQ_MAX,MQ_NEXT)
                IF(DT2<MQ_MAX)WRITE(IOUT,*)'MINIQA_FAILURE_DT',
     .            NCYCLE,TT,DT2,MQ_NEXT,MQ_FLOOR
              ENDIF
              DT2OLD=DT2
''')
    new_failure = once(original_failure, '#include      "implicit_f.inc"',
                       '      USE MINIQA_FAILURE_DT_MOD\n#include      "implicit_f.inc"')
    new_failure = once(new_failure, '      RETURN\n', '''C     Read-only postpass: original stress, damage and fading loops above
C     remain intact. Only the next structural timestep can be reduced.
      IF(MQ_MAX>0.D0)THEN
        IF(ISOLID/=1.OR.D4/=ZERO.OR.D5/=ZERO)
     .    ERROR STOP 'Unsupported MINIQA Johnson failure variant'
        DO I=1,NEL
          CALL MQ_COLLECT(OFF(I),DFMAX(I),DPLA(I),TIMESTEP,
     .      SIGNXX(I),SIGNYY(I),SIGNZZ(I),SIGNXY(I),SIGNYZ(I),
     .      SIGNZX(I),D1,D2,D3,EPSF_MIN)
        ENDDO
      ENDIF
      RETURN
''')
    # Prove all original constitutive/fading bytes survive in their old order.
    original_body = original_failure.split('      D1 = UPARAM(1)', 1)[1].split('      RETURN\n', 1)[0]
    if original_body not in new_failure:
        raise ValueError('Original Johnson constitutive body changed')
    driver.write_text(new_driver)
    failure.write_text(new_failure)
    module.write_text(MODULE)
    proof.mkdir(parents=True, exist_ok=False)
    patch = subprocess.check_output(['git', '-C', str(root), 'diff', '--', 'engine'], text=True)
    (proof / 'tracked.patch').write_text(patch)
    (proof / module.name).write_text(MODULE)
    (proof / 'provenance.json').write_text(json.dumps({
        'pin': PIN, 'environment': 'MINIQA_JOHNSON_DT_MS',
        'floor_divisor': 65536, 'original_constitutive_body_byte_identical': True,
        'source_engine_code_is_unmodified': False, 'default_path_equality_verified': False,
        'full_case_qualified': False,
        'files': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in [driver, failure, module]},
    }, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('proof', type=Path)
    args = parser.parse_args()
    prepare(args.root, args.proof)
