"""Probe unmodified MQVISCB for the original ACTIV Lagrangian Q4 defaults."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import tempfile
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('vendor',type=Path)
parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/viscosity_reference.json')
args=parser.parse_args()
temporary=tempfile.TemporaryDirectory(prefix='activation-viscosity-')
r=Path(temporary.name)
modules='''module config
implicit none
integer,parameter::mvsiz=1,npropm=300,npropg=200,npropgi=100,npropmi=300,nummat=1,numgeo=1
real(8),parameter::zero=0d0,one=1d0,two=2d0,half=.5d0,em20=1d-20,em15=1d-15,four=4d0
integer::impl=0,impl_s=0,idyna=0,ismdisp=0,imconv=0,n2d=1,idtmins=0,int22=0,idt_int22=0,kdtsmstr=1,nodadt=0
integer::idtmin(102)=0,iout=6,istdo=6,idel7nok=0,mstop=0
real(8)::dtfac1(102)=1d0,dtmin1(102)=0d0,dt22_min=0d0,tstop=0d0,tt=0d0,dtmins=0d0,dtfacs=1d0
end module
module ale_mod
implicit none
type global_
 integer::i_dt_noda_ale_on=0
end type
type ale_
 type(global_)::global
end type
type(ale_)::ale
end module
module i22tri_mod
end module
module i22bufbric_mod
end module
module glob_therm_mod
implicit none
type glob_therm_
 integer::idt_therm=0
 real(8)::theaccfact=1d0,dtfactherm=1d0,dt_therm=1d20
end type
end module
'''
(r/'modules.f90').write_text(modules)
src=args.vendor/'engine/source/materials/mat_share/mqviscb.F'
import re
for name in re.findall(r'#include\s+"([^"]+)"',src.read_text()):
 (r/name).write_text('      use config\n      implicit none\n' if name=='implicit_f.inc' else '')
driver='''program probe
use config
use glob_therm_mod
implicit none
type(glob_therm_)::thermal
real(8)::pm(npropm,1),geo(npropg,1),off(1),rho(1),rk(1),temp(1),ssp(1),re(1),sti(1),dt2t,area(1),offg(1),vol(1),vd2(1),dx(1),vis(1),d1(1),d2(1),d3(1),pnew(1),psh(1),qvis(1),sspeq(1),vol0(1),mssa(1),dmels(1),conde(1),dtel(1),rhoref(1),rhosp(1)
integer::pid(1),mat(1),ngl(1),igeo(npropgi,1),ipm(npropmi,1),neltst,ityptst
pm=0d0;geo=0d0;igeo=0;ipm=0
pid=1;mat=1;ngl=1;rk=0d0;temp=300d0;re=0d0;sti=0d0;dt2t=1d20
vol=1d0;vd2=0d0;vis=0d0;pnew=0d0;psh=0d0;vol0=1d0;mssa=1d0;dmels=0d0;conde=0d0;dtel=0d0;rhosp=1d0
read(*,*)off,rho,ssp,area,dx,d1,d2,d3,vd2
pm(1,1)=rho(1);rhoref=rho;offg=off
geo(14,1)=1.1d0;geo(15,1)=.05d0
call mqviscb(pm,off,rho,rk,temp,ssp,re,sti,dt2t,neltst,ityptst,area,offg,geo,pid,vol,vd2,dx,vis,d1,d2,d3,pnew,psh,mat,ngl,qvis,sspeq,vol0,mssa,dmels,igeo,1d0,conde,dtel,1,ipm,rhoref,rhosp,1,2,0,0,0,0,1,thermal)
write(*,'(4ES25.16)')qvis,sspeq,dtel,sti
end program
'''
(r/'driver.f90').write_text(driver)
p=subprocess.run(['gfortran','-cpp','-Dmy_real=real(kind=8)','-ffixed-line-length-none','-ffree-line-length-none','-I',str(r),str(r/'modules.f90'),str(src),str(r/'driver.f90'),'-o',str(r/'probe')],cwd=r,capture_output=True,text=True)
if p.returncode:
 print(p.stderr)
p.check_returncode()
records=[]
for active in [False,True]:
 for density,speed,area,length in [(2.77,.61,.01,.08),(7.89,.55,.04,.12),(4.,1.2,1.4,.3)]:
  for rates in [[-.2,-.3,-.1],[.2,.3,.1],[.4,-.1,-.3],[0.,0.,0.]]:
   for velocity_squared in [0.,.16]:
    values=[int(active),density,speed,area,length,*rates,velocity_squared]
    run=subprocess.run([str(r/'probe')],input=' '.join(map(str,values))+'\n',text=True,capture_output=True,check=True)
    result=list(map(float,run.stdout.split()))
    assert len(result)==4
    records.append(dict(active=active,density=density,sound_speed=speed,area=area,characteristic_length=length,normal_rates=rates,velocity_squared=velocity_squared,expected=dict(zip(['bulk_pressure','equivalent_speed','stable_dt','stiffness'],result))))
args.output.write_text(json.dumps(dict(verified=False,description='Unmodified MQVISCB with original QA/QB defaults, compressible Lagrangian 2D, no mass scaling or physical viscosity. Unit timestep factor; not full transient parity.',source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),records=records),indent=2)+'\n')
print(f'{len(records)} original MQVISCB probes retained')
temporary.cleanup()
