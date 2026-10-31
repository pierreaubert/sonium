"""Probe unmodified frictionless axisymmetric I3FOR2 for ACTIV contact forces."""
import argparse,hashlib,json,re,subprocess,tempfile
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('vendor',type=Path)
parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/contact_force_reference.json')
args=parser.parse_args()
source=args.vendor/'engine/source/interfaces/inter2d/i3for2.F'
modules='''module config
implicit none
integer,parameter::lskyi=5,nfskyi=5,n2d=1,iparit=0,kdtint=0,manim=0
integer::nisky=0,anim_v(12)=0,outp_v(12)=0
real(8),parameter::zero=0d0,one=1d0,half=.5d0,three=3d0,onep05=1.05d0,em20=1d-20,em01=.1d0
real(8)::dt12=.001d0,tt=0d0,toutp=1d30
end module
module output_mod
implicit none
type output_
 real(8)::tanim=1d30,tanim_stop=1d30
end type
end module
module h3d_mod
implicit none
type h3d_database
 integer::n_vect_cont=0,n_vect_pcont=0,mh3d=0
 real(8)::th3d=1d30,th3d_stop=1d30
end type
end module
subroutine ibcoff(ibc,icodt)
integer::ibc,icodt
stop 3
end subroutine
'''
driver='''program probe
use config
use output_mod
use h3d_mod
implicit none
type(output_)::output
type(h3d_database)::h3d
real(8)::x(3,3),force(9),stf(1),cst(2,1),fric0(3,1),frigap(16),stfn(1),fsav(6),fskyi(lskyi,nfskyi),areas(1),fcont(3,3),fncont(3,3),ftcont(3,3)
integer::irect(4,1),lmsr(1),msr(2),nsv(1),iloc(1),irtl(1),irtlo(1),icodt(3),isky(5),kind,imast
x=0d0;force=0d0;stf=0d0;cst=0d0;fric0=0d0;frigap=0d0;fsav=0d0;fskyi=0d0;areas=0d0;fcont=0d0;fncont=0d0;ftcont=0d0
irect(:,1)=[1,2,0,0];lmsr=1;msr=[1,2];nsv=3;iloc=1;irtl=1;irtlo=0;icodt=0;isky=0
read(*,*)kind,imast,stf,stfn,frigap(2),dt12
read(*,*)x(2:3,:)
call i3for2(output,x,force,irect,lmsr,msr,nsv,iloc,irtl,stf,1,2,kind,cst,irtlo,fric0,frigap,stfn,0,icodt,imast,fsav,fskyi,isky,1d30,areas,fcont,fncont,ftcont,h3d)
write(*,'(8ES25.16)')force(2:3),force(5:6),force(8:9),fsav(2:3)
end program
'''
records=[]
with tempfile.TemporaryDirectory(prefix='activation-contact-force-') as tmp:
 root=Path(tmp);(root/'modules.f90').write_text(modules);(root/'driver.f90').write_text(driver)
 for name in re.findall(r'#include\s+"([^"]+)"',source.read_text()):
  (root/name).write_text('      use config\n      implicit none\n' if name=='implicit_f.inc' else '')
 build=subprocess.run(['gfortran','-cpp','-Dmy_real=real(kind=8)','-ffixed-line-length-none','-ffree-line-length-none','-I',str(root),str(root/'modules.f90'),str(source),str(root/'driver.f90'),'-o',str(root/'probe')],cwd=root,text=True,capture_output=True)
 if build.returncode:print(build.stderr)
 build.check_returncode()
 for kind in [3,5]:
  for projection in [-.03,-.02,.5,1.02,1.03]:
   for penetration in [-.1,0.,.1]:
    for imast in [-1,1]:
     for secondary_stiffness in ([0.,3.] if kind==3 else [-1.,0.]):
      for endpoints in [[[1.,0.],[2.,0.]],[[1.,0.],[1.6,.8]]]:
       a,b=endpoints;t=[b[0]-a[0],b[1]-a[1]];n=[t[1],-t[0]]
       point=[a[d]+projection*t[d]-penetration*n[d] for d in range(2)]
       payload=' '.join(map(str,[kind,imast,2.,secondary_stiffness,0.,.001]))+'\n'+' '.join(map(str,[*a,*b,*point]))+'\n'
       run=subprocess.run([str(root/'probe')],input=payload,text=True,capture_output=True,check=True)
       out=list(map(float,run.stdout.split()));assert len(out)==8
       records.append(dict(kind=kind,impulse_sign=imast,main_stiffness=2.,secondary_stiffness=secondary_stiffness,gap=0.,dt=.001,endpoints=endpoints,point=point,expected=dict(force=[out[:2],out[2:4],out[4:6]],impulse=out[6:8])))
args.output.write_text(json.dumps(dict(verified=False,description='Unmodified I3FOR2: original zero friction and gap, axisymmetric TYPE3/5 force distribution and radius-weighted interface impulse. Search and complete transient parity excluded.',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),records=records),indent=2)+'\n')
print(f'{len(records)} original contact force probes retained')
