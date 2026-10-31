"""Probe MMAIN's positive-to-zero trigger for the shooting-node pass."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path)
p.add_argument('output',type=Path)
a=p.parse_args()
source=a.vendor/'engine/source/materials/mat_share/mmain.F90'
s=source.read_text()
start=s.index('          do i = 1,nel',s.index('!     Shooting nodes algorithm activation'))
end=s.index('          end do',start)+len('          end do')
block=s[start:end]
program='''program probe
implicit none
integer i,nel,idel7nok
real*8 off_old(1),off(1),zero
nel=1;zero=0d0
read(*,*)off_old,off,idel7nok
'''+block+'''
write(*,*)idel7nok
end program
'''
records=[]
with tempfile.TemporaryDirectory(prefix='type25-tag-schedule-') as tmp:
    root=Path(tmp);(root/'p.f90').write_text(program)
    subprocess.run(['gfortran',str(root/'p.f90'),'-o',str(root/'p')],check=True)
    for old,new in [(1.,1.),(1.,.8),(.8,.64),(.08,0.),(0.,0.),(1.,0.)]:
        for pending in [0,1]:
            flag=int(subprocess.run([str(root/'p')],input=f'{old} {new} {pending}\n',text=True,capture_output=True,check=True).stdout)
            records.append(dict(old=old,new=new,pending=pending,scheduled=flag))
a.output.write_text(json.dumps(dict(verified=False,description=__doc__,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),block_sha256=hashlib.sha256(block.encode()).hexdigest(),records=records),indent=2)+'\n')
print(f'Retained {len(records)} scheduling cases')
