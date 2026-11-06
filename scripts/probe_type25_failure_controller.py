"""Compile the actual source timestep collector against original failure-visit controls."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

PROGRAM = '''program controller_controls
  use miniqa_failure_dt_mod
  implicit none
  integer :: status, i
  real(kind=8) :: off, damage, plastic, dt, s(6)
  do
    read(*,*,iostat=status) mq_max
    if (status /= 0) exit
    mq_floor = mq_max / 65536.d0
    mq_next = huge(1.d0)
    do i=1,8
      read(*,*) off, damage, plastic, dt, s
      call mq_collect(off,damage,plastic,dt,s(1),s(2),s(3),s(4),s(5),s(6), &
                      0.1d0,0.1d0,-0.1d0,0.d0)
    end do
    write(*,'(ES26.17E3)') min(mq_max,mq_next)
  end do
end program
'''


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(module, original, scratch, output):
    scratch.mkdir(parents=True,exist_ok=False)
    target=scratch/module.name
    shutil.copy2(module,target)
    program=scratch/'controller_controls.f90'
    program.write_text(PROGRAM)
    executable=scratch/'controls'
    command=['gfortran','-O2','-J',str(scratch.resolve()),str(target.resolve()),
             str(program.resolve()),'-o',str(executable.resolve())]
    subprocess.run(command,check=True)
    reference=json.loads(original.read_text())
    controls=[]
    lines=[]
    for case in reference['cases']:
        for dt in [1.,1e-4,1e-7]:
            for maximum in [.1,.05]:
                controls.append(dict(name=case['name'],dt=dt,maximum=maximum,
                                     cycles=len(case['cycles'])))
                for cycle in case['cycles']:
                    lines.append(str(maximum))
                    for i in range(8):
                        values=[cycle['point_activity'][i],cycle['damage'][i],
                                cycle['plastic_increment'][i],dt]+cycle['stress'][i]
                        lines.append(' '.join(map(str,values)))
    result=subprocess.run([str(executable.resolve())],input='\n'.join(lines)+'\n',
                          stdout=subprocess.PIPE,text=True,check=True)
    (scratch/'inputs.txt').write_text('\n'.join(lines)+'\n')
    (scratch/'outputs.txt').write_text(result.stdout)
    values=[float(line) for line in result.stdout.splitlines()]
    if len(values)!=sum(c['cycles'] for c in controls):
        raise ValueError('All original failure visits required')
    cursor=0
    for case in controls:
        case['limits']=values[cursor:cursor+case['cycles']]
        cursor+=case['cycles']
    doc=dict(source_variant='johnson_next_timestep_v1',source_module_sha256=sha(target),
             original_failure_controls_sha256=sha(original),program_sha256=sha(program),
             executable_sha256=sha(executable),compiler_command=command,
             floor_divisor=65536,cycle_controls=len(values),point_controls=8*len(values),
             cases=controls,full_case_qualified=False,physical_work_certified=False)
    if output.exists():
        raise ValueError('Unused component reference output required')
    output.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in doc.items() if k!='cases'}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('module',type=Path)
    p.add_argument('original',type=Path)
    p.add_argument('scratch',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    run(a.module,a.original,a.scratch,a.output)
