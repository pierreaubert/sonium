"""Probe unmodified QHVIS2 forces and Lagrangian energy accounting for ACTIV."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('vendor',type=Path)
parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/hourglass_reference.json')
args=parser.parse_args()
source=args.vendor/'engine/source/elements/solid_2d/quad/qhvis2.F'
modules='''module config
implicit none
integer,parameter::npropm=100,nummat=1,npropg=200,numgeo=1,npsav=10,numelq=1,mvsiz=1,lft=1,llt=1,mtn=4,invstr=51,impl=0,jhbe=0,jlag=1,nft=0
real(8),parameter::zero=0d0,one=1d0,two=2d0,half=.5d0,em20=1d-20,em30=1d-30,twenty=20d0,hundred=100d0
real(8)::dt1,ehour
end module
module ale_mod
implicit none
type upwind_
 integer::upwm=0
end type
type ale_
 type(upwind_)::upwind
end type
type(ale_)::ale
end module
'''
driver='''program probe
use config
implicit none
real(8)::pm(npropm,1),geo(npropg,1),off(1),rho(1),v(1,8),a(1,12),t(1,8),area(1),speed(1),vd2(1),vis(1),eani(1),part(npsav,1),ehou(1)
integer::mat(1),pid(1),ipart(1)
pm=0d0;geo=0d0;a=0d0;vd2=0d0;vis=0d0;eani=0d0;part=0d0;ehour=0d0
mat=1;pid=1;ipart=1;geo(13,1)=.1d0
read(*,*)off,rho,area,speed,dt1
read(*,*)v
call qhvis2(pm,off,rho,a(:,1),a(:,2),a(:,3),a(:,4),a(:,5),a(:,6),a(:,7),a(:,8), &
 v(:,1),v(:,2),v(:,3),v(:,4),v(:,5),v(:,6),v(:,7),v(:,8),a(:,9),a(:,10),a(:,11),a(:,12), &
 t(:,1),t(:,2),t(:,3),t(:,4),t(:,5),t(:,6),t(:,7),t(:,8),area,speed,mat,vd2,vis,eani,pid,geo,part,ipart,ehou,[0])
write(*,'(12ES25.16)')t,ehou,ehour,part(8,1),eani
end program
'''
records=[]
with tempfile.TemporaryDirectory(prefix='activation-hourglass-') as tmp:
 root=Path(tmp);(root/'modules.f90').write_text(modules);(root/'driver.f90').write_text(driver)
 for name in re.findall(r'#include\s+"([^"]+)"',source.read_text()):
  (root/name).write_text('      use config\n      implicit none\n' if name=='implicit_f.inc' else '')
 build=subprocess.run(['gfortran','-cpp','-Dmy_real=real(kind=8)','-ffixed-line-length-none','-ffree-line-length-none','-I',str(root),str(root/'modules.f90'),str(source),str(root/'driver.f90'),'-o',str(root/'probe')],cwd=root,text=True,capture_output=True)
 if build.returncode:print(build.stderr)
 build.check_returncode()
 for active in [False,True]:
  for rho,speed in [(2.77,.61),(7.89,.55),(4.,1.2)]:
   for area in [.001,.1,1.]:
    for velocity in [[[0.,-.25]]*4,[[.1,0.],[-.1,0.],[.1,0.],[-.1,0.]],[[.01,-.1],[-.03,.2],[.04,-.5],[.02,.3]],[[.2,-.1],[.6,-.1],[.4,-.2],[.2,-.2]]]:
     values=[*[v[0] for v in velocity],*[v[1] for v in velocity]]
     payload=' '.join(map(str,[int(active),rho,area,speed,.001]))+'\n'+' '.join(map(str,values))+'\n'
     run=subprocess.run([str(root/'probe')],input=payload,text=True,capture_output=True,check=True)
     out=list(map(float,run.stdout.split()));assert len(out)==12
     records.append(dict(active=active,density=rho,area=area,sound_speed=speed,dt=.001,velocity=velocity,expected=dict(residual=[[out[i],out[i+4]] for i in range(4)],work=out[8],global_work=out[9],part_work=out[10],animation_energy=out[11])))
args.output.write_text(json.dumps(dict(verified=False,description='Unmodified original QHVIS2, Hallquist JHBE=0, QH=.1, Lagrangian nonfluid LAW4; not full case parity.',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),records=records),indent=2)+'\n')
print(f'{len(records)} original hourglass probes retained')
