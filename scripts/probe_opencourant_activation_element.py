"""Probe original QVOLU2/QDLEN2/QDEFO2/QROTA2/QFINT2 for ACTIV geometry."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('vendor', type=Path)
parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1]/'crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/element_reference.json')
args = parser.parse_args()
base = args.vendor/'engine/source/elements/solid_2d/quad'
sources = [base/(name+'.F') for name in ['qvolu2','qdlen2','qdefo2','qrota2','qfint2']]
modules = '''module config
implicit none
integer,parameter::mvsiz=1,n2d=1,lft=1,llt=1,jeul=0,jale=0
integer::idel7nok=0
real(8),parameter::zero=0d0,one=1d0,two=2d0,half=.5d0,four=4d0,fourth=.25d0,one_over_6=1d0/6d0,em15=1d-15,em4=1d-4,ep03=1d3,volmin=0d0
real(8)::dt1=.01d0
end module
module ale_mod
implicit none
type global_
 integer::icaa=0
end type
type ale_
 type(global_)::global
end type
type(ale_)::ale
end module
module message_mod
implicit none
integer,parameter::aninfo=1
contains
subroutine ancmsg(msgid,anmode,i1)
integer::msgid,anmode,i1
stop 3
end subroutine
end module
subroutine arret(code)
integer::code
stop 4
end subroutine
'''
driver = '''program probe
use config
implicit none
real(8)::x(2,4),v(3,4),a(1,50),off(1),area(1),vol(1),length(1),sig(1,6),old(1,6),vis(1,6),q(1),f(1,6)
integer::ids(4),flag
read(*,*)flag,dt1,q
read(*,*)x
read(*,*)v(2:3,:)
read(*,*)sig
v(1,:)=0d0;off=flag;ids=[1,2,3,4];a=0d0;vis=0d0
call qvolu2(off,area,vol,ids(1:1),x(1:1,1),x(1:1,2),x(1:1,3),x(1:1,4),x(2:2,1),x(2:2,2),x(2:2,3),x(2:2,4),a(:,1),a(:,2),1,0,0)
call qdlen2(x(1:1,1),x(1:1,2),x(1:1,3),x(1:1,4),x(2:2,1),x(2:2,2),x(2:2,3),x(2:2,4),area,length,[0])
call qdefo2(v,v,x(1:1,1),x(1:1,2),x(1:1,3),x(1:1,4),x(2:2,1),x(2:2,2),x(2:2,3),x(2:2,4), &
 a(:,1),a(:,2),a(:,3),a(:,4),a(:,5),a(:,6),a(:,7),a(:,8), &
 a(:,9),a(:,10),a(:,11),a(:,12),a(:,13),a(:,14),a(:,15),a(:,16),a(:,17),a(:,18),a(:,19),a(:,20),a(:,21), &
 a(:,22),a(:,23),a(:,24),a(:,25),a(:,26),a(:,27),a(:,28),a(:,29),a(:,30),vol,area,a(:,31), &
 ids(1:1),ids(2:2),ids(3:3),ids(4:4),1)
call qrota2(sig,old(:,1),old(:,2),old(:,3),old(:,4),old(:,5),old(:,6),a(:,13),1,0)
call qfint2(sig,a(:,9),a(:,10),a(:,11),a(:,12),area,vol,q,f(:,1),f(:,2),f(:,3),f(:,4),f(:,5),f(:,6),a(:,32),a(:,33),a(:,34),a(:,35),1,0,vis)
write(*,'(30ES25.16)')area,vol,length,a(:,31),a(:,16:21),a(:,13),a(:,9:12),sig,old,f
end program
'''
# All original nodes/geometry are retained; sample includes the three ACTIV quads.
spatial = json.loads(gzip.decompress((args.output.parent/'native_spatial_admission.json.gz').read_bytes()))['model']
quads = spatial['quads']
selected = [q for i,q in enumerate(quads) if i % 97 == 0 or q['id'] in [904,909,914]]
positions = [[[spatial['nodes'][str(n)][1],spatial['nodes'][str(n)][2]] for n in q['nodes']] for q in selected]
positions += [[[1.,0.],[3.,0.],[2.,1.],[1.,1.]], [[-1e-7,0.],[.1,0.],[.1,.1],[-1e-7,.1]]]
positions += [[[1.,0.],[2.,0.],[1.+1e-8,1e-8],[1.,1e-8]]]
records=[]
with tempfile.TemporaryDirectory(prefix='activation-element-') as tmp:
    root=Path(tmp)
    (root/'modules.f90').write_text(modules)
    (root/'driver.f90').write_text(driver)
    for source in sources:
        for name in re.findall(r'#include\s+"([^"]+)"',source.read_text()):
            (root/name).write_text('      use config\n      implicit none\n' if name=='implicit_f.inc' else '')
    build=subprocess.run(['gfortran','-cpp','-Dmy_real=real(kind=8)','-ffixed-line-length-none','-ffree-line-length-none','-I',str(root),str(root/'modules.f90'),*map(str,sources),str(root/'driver.f90'),'-o',str(root/'probe')],cwd=root,capture_output=True,text=True)
    if build.returncode: print(build.stderr)
    build.check_returncode()
    for x in positions:
        for active in [False,True]:
            for mode in [0,1]:
                v=[[.03*p[0]-.02*p[1],.01*p[0]-.015*p[1]] if mode else [0.,-.25] for p in x]
                stress=[.002,-.001,-.001,.0003,0.,0.]
                payload='\n'.join(' '.join(map(str,row)) for row in [[int(active),.001,.0001],sum(x,[]),sum(v,[]),stress])+'\n'
                run=subprocess.run([str(root/'probe')],input=payload,text=True,capture_output=True,check=True)
                y=list(map(float,run.stdout.split()));assert len(y)==33,len(y)
                records.append(dict(position=x,velocity=v,active=active,dt=.001,stress=stress,bulk_pressure=.0001,expected=dict(area=y[0],volume=y[1],characteristic_length=y[2],midpoint_area=y[3],strain_rate=y[4:10],rotation_increment=y[10],force_derivatives=y[11:15],rotated_stress=y[15:21],old_stress=y[21:27],force_terms=y[27:33])))
args.output.write_text(json.dumps(dict(verified=False,description='Unmodified original axisymmetric QUAD routines, JCVT=0. Component evidence only; not full transient parity.',source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},records=records),indent=2)+'\n')
print(f'{len(records)} original element probes retained')
