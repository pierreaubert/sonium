"""Compile the actual damage-resolution collector on original failure-visit states."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from probe_type25_failure_controller import PROGRAM,sha
from prepare_opencourant_failure_timestep import once


def run(module,original,scratch,output):
    scratch.mkdir(parents=True,exist_ok=False)
    target=scratch/module.name
    shutil.copy2(module,target)
    program=scratch/'damage_controls.f90'
    program.write_text(once(PROGRAM,'    mq_floor = mq_max / 65536.d0',
                            '    read(*,*) mq_damage\n    mq_floor = mq_max / 65536.d0'))
    executable=scratch/'controls'
    command=['gfortran','-O2','-J',str(scratch.resolve()),str(target.resolve()),
             str(program.resolve()),'-o',str(executable.resolve())]
    subprocess.run(command,check=True)
    source=json.loads(original.read_text())
    lines=[];controls=[]
    for case in source['cases']:
        for dt in [1.,1e-4,1e-7]:
            for maximum,damage in [(3.125e-6,3.125e-7),(1.5625e-6,1.5625e-7),
                                    (3.125e-6,1e-3),(1.5625e-6,5e-4)]:
                controls.append(dict(name=case['name'],dt=dt,maximum=maximum,
                                     damage_increment_limit=damage,cycles=len(case['cycles'])))
                for cycle in case['cycles']:
                    lines.extend([str(maximum),str(damage)])
                    for i in range(8):
                        values=[cycle['point_activity'][i],cycle['damage'][i],
                                cycle['plastic_increment'][i],dt]+cycle['stress'][i]
                        lines.append(' '.join(map(str,values)))
    result=subprocess.run([str(executable.resolve())],input='\n'.join(lines)+'\n',
                          text=True,stdout=subprocess.PIPE,check=True)
    (scratch/'inputs.txt').write_text('\n'.join(lines)+'\n')
    (scratch/'outputs.txt').write_text(result.stdout)
    values=[float(line) for line in result.stdout.splitlines()]
    if len(values)!=sum(c['cycles'] for c in controls):raise ValueError('All original cycle controls required')
    cursor=0
    for case in controls:
        case['limits']=values[cursor:cursor+case['cycles']];cursor+=case['cycles']
    doc=dict(source_variant='johnson_damage_increment_v2',source_module_sha256=sha(target),
             original_failure_controls_sha256=sha(original),program_sha256=sha(program),
             executable_sha256=sha(executable),compiler_command=command,
             floor_divisor=65536,cycle_controls=len(values),point_controls=8*len(values),cases=controls,
             full_case_qualified=False,physical_work_certified=False)
    if output.exists():raise ValueError('Unused component reference required')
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
