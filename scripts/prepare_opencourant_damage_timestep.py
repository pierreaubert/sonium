"""Prepare optional damage-increment resolution without changing material/fading laws."""
import argparse
import hashlib
import json
from pathlib import Path

from prepare_opencourant_failure_timestep import prepare,once


def prepare_damage(root,proof):
    prepare(root,proof)
    module=root/'engine/source/modules/miniqa_failure_dt_mod.F90'
    text=module.read_text()
    base_sha=hashlib.sha256(module.read_bytes()).hexdigest()
    text=once(text,'  real(kind=8) :: mq_max = 0.d0, mq_floor = 0.d0, mq_next = huge(1.d0)',
              '''  real(kind=8) :: mq_max = 0.d0, mq_floor = 0.d0, mq_next = huge(1.d0)
  real(kind=8) :: mq_damage = huge(1.d0)''')
    text=once(text,'    mq_floor = mq_max / 65536.d0', '''    mq_floor = mq_max / 65536.d0
    value = ' '
    call get_environment_variable('MINIQA_JOHNSON_DAMAGE_STEP',value,status=status)
    if (status == 1) return
    if (status /= 0) error stop 'Unreadable MINIQA damage increment'
    if (len_trim(value) == 0) return
    read(value,*,iostat=status) mq_damage
    if (status /= 0) error stop 'Invalid MINIQA damage increment'
    if (.not.(mq_damage > 0.d0 .and. mq_damage <= 1.d0)) &
      error stop 'MINIQA damage increment must be finite and in (0,1]' ''')
    text=once(text,'        candidate = max(mq_floor, 0.5d0*(1.d0-damage)*dt/increment)',
              '''        candidate = max(mq_floor, 0.5d0*(1.d0-damage)*dt/increment)
        ! Resolve plastic damage throughout loading, before the final event.
        ! This is a resolution limit, not a modification of the failure law.
        if (mq_damage < huge(mq_damage)) &
          candidate = min(candidate,max(mq_floor,mq_damage*dt/increment))''')
    module.write_text(text)
    (proof/module.name).write_text(text)
    path=proof/'provenance.json'
    data=json.loads(path.read_text())
    data.update(source_variant='johnson_damage_increment_v2',
                base_controller_module_sha256=base_sha,
                damage_increment_environment='MINIQA_JOHNSON_DAMAGE_STEP',
                damage_increment_default='disabled; original v1 event controller retained',
                original_constitutive_body_byte_identical=True,
                default_path_equality_verified=False,full_case_qualified=False)
    data['files'][str(module.relative_to(root))]=hashlib.sha256(module.read_bytes()).hexdigest()
    path.write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('proof',type=Path)
    a=p.parse_args()
    prepare_damage(a.root,a.proof)
