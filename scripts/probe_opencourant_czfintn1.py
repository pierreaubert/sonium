"""Regenerate original isotropic, five-point CZFINTN1 stabilization probes."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import subprocess
import tempfile

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('vendor',type=Path)
parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'crates/sonium-qa/goldens/miniqa-refined/PYTHON/FUNCT_PYTHON/qeph_stabilization_reference.json')
args=parser.parse_args()
source=args.vendor/'engine/source/elements/shell/coquez/czfintn.F'
lines=source.read_text().splitlines()
start=next(i for i,l in enumerate(lines) if 'SUBROUTINE CZFINTN1(' in l)
end=next(i for i in range(start,len(lines)) if lines[i].strip()=='END')
body='\n'.join(lines[start:end+1])+'\n'
constants={'ZERO':'0D0','ONE':'1D0','TWO':'2D0','THREE':'3D0','FOUR':'4D0','HALF':'.5D0','FOURTH':'.25D0','FOUR_OVER_3':'4D0/3D0','ZEP999':'.999D0','ZEP85':'.85D0','FIVEP333':'16D0/3D0','EM18':'1D-18','THREEP464':'3.464D0','SIXTEEN':'16D0','TWENTY5':'25D0','ONE_OVER_12':'1D0/12D0','ONE_OVER_64':'1D0/64D0','ONE_OVER_16':'1D0/16D0','ZEP9EP30':'.9D30','EM02':'.01D0'}
body=body.replace('#include "implicit_f.inc"','      IMPLICIT REAL*8 (A-H,O-Z)\n'+'\n'.join(f'      REAL*8, PARAMETER :: {k}={v}' for k,v in constants.items()))
body=body.replace('#include "param_c.inc"','      INTEGER, PARAMETER :: NPSAV=8').replace('#include "mvsiz_p.inc"','      INTEGER, PARAMETER :: MVSIZ=1').replace('my_real','REAL*8')
driver='''program driver
implicit none
real(8) :: p(3,4),center(3),thk(1),c1(1),aa(1),vhg(1,6),x13(1),x24(1),y13(1),y24(1),z(1)
real(8) :: mx23(1),mx13(1),mx34(1),my13(1),my23(1),my34(1),stress(1,12),vs(1,5),ms(1,3),vf(1,3,4),vm(1,2,4)
real(8) :: fac(1,2),a11(1),a12(1),g(1),shf(1),sigy(1),off(1),fac1(1),rho(1),area(1),dt,eint(1,2),amu(1),vhi(1,3)
real(8) :: evis(8,1),gsr(1),a11sr(1),a12sr(1),nusr(1),shfsr(1),fac58(1,2),forces(6,4)
integer :: ipart(1),i,j
read(*,*)p
read(*,*)vhg
read(*,*)dt
read(*,*)stress
vs=0d0
read(*,*)vs(1,1:3)
read(*,*)ms
read(*,*)sigy
read(*,*)fac
center=sum(p,dim=2)/4d0
do i=1,4
 p(:,i)=p(:,i)-center
enddo
x13=.5d0*(p(1,1)-p(1,3));x24=.5d0*(p(1,2)-p(1,4))
y13=.5d0*(p(2,1)-p(2,3));y24=.5d0*(p(2,2)-p(2,4))
mx13=.5d0*(p(1,1)+p(1,3));mx23=.5d0*(p(1,2)+p(1,3));mx34=.5d0*(p(1,3)+p(1,4))
my13=.5d0*(p(2,1)+p(2,3));my23=.5d0*(p(2,2)+p(2,3));my34=.5d0*(p(2,3)+p(2,4))
area=2d0*(x13*y24-x24*y13);aa=1d0/area;z=p(3,1)
thk=3d0;c1=9d0;a11=210000d0/(1d0-.3d0**2);a12=.3d0*a11;g=210000d0/2.6d0
shf=5d0/6d0;off=1d0;fac1=1d0;rho=7.8d-9;amu=.015d0
gsr=sqrt(g);a11sr=sqrt(a11);a12sr=sqrt(a12);nusr=sqrt(.3d0);shfsr=sqrt(shf)
vf=0d0;vm=0d0;eint=0d0;evis=0d0;vhi=0d0;ipart=1;fac58=1d0
call czfintn1(1,1,thk,c1,aa,vhg,x13,x24,y13,y24,z,mx23,mx13,mx34,my13,my23,my34,stress,vs,ms,vf,vm,fac,a11,a12,g,shf,sigy,off,fac1,rho,area,dt,eint,amu,vhi,5,ipart,evis,0,gsr,1,a11sr,a12sr,nusr,shfsr,2,fac58)
forces=0d0
do j=1,3
 forces(j,1)=vf(1,j,1)+vf(1,j,3)
 forces(j,3)=-vf(1,j,1)+vf(1,j,3)
 forces(j,2)=vf(1,j,2)+vf(1,j,4)
 forces(j,4)=-vf(1,j,2)+vf(1,j,4)
enddo
do j=1,2
 forces(j+3,1)=vm(1,j,1)+vm(1,j,3)
 forces(j+3,3)=-vm(1,j,1)+vm(1,j,3)
 forces(j+3,2)=vm(1,j,2)+vm(1,j,4)
 forces(j+3,4)=-vm(1,j,2)+vm(1,j,4)
enddo
write(*,'(39ES26.17)')stress,eint,evis(8,1),forces
end program
'''
with tempfile.TemporaryDirectory(prefix='sonium-czfintn1-') as tmp:
 root=Path(tmp);(root/'source.f').write_text(body);(root/'driver.f90').write_text(driver)
 subprocess.run(['gfortran','-ffixed-line-length-none','-c',str(root/'source.f'),'-o',str(root/'source.o')],check=True)
 subprocess.run(['gfortran','-ffree-line-length-none',str(root/'driver.f90'),str(root/'source.o'),'-o',str(root/'probe')],check=True)
 cases=[]
 for local in [[[-2,-1,0],[2,-1,0],[2,1,0],[-2,1,0]],[[-2,-1,.3],[2.4,-1.2,-.3],[1.9,1.3,.3],[-2.3,.9,-.3]]]:
  for mode in range(12):
   rate=[float(i==mode)*1e3 if mode<6 else math.sin(i*.7+mode)*1e5 for i in range(6)]
   stress=[0.]*12 if mode<6 else [math.cos(i*.3+mode)*100 for i in range(12)]
   membrane=[0.]*3 if mode<6 else [100.,200.,30.]
   bending=[0.]*3 if mode<6 else [10.,-20.,5.]
   yield_stress=1e30 if mode<6 else 400.
   factor=[1.,1.] if mode<9 else [.2,.4]
   values=[*(x for p in local for x in p),*rate,1e-7,*stress,*membrane,*bending,yield_stress,*factor]
   run=subprocess.run([str(root/'probe')],input='\n'.join(map(str,values))+'\n',text=True,capture_output=True,check=True)
   result=list(map(float,run.stdout.split()));assert len(result)==39
   cases.append(dict(local=local,rate=rate,dt=1e-7,initial_stress=stress,membrane=membrane,bending=bending,yield_stress=yield_stress,plastic_factor=factor,stress=result[:12],internal_work=result[12:14],damping_work=result[14],forces=result[15:]))
 args.output.write_text(json.dumps(dict(verified=False,source=str(source.relative_to(args.vendor)),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),method='Original CZFINTN1, double precision, MVSIZ=1, isotropic LAW2, five points, original material and property parameters. Elastic modes, mixed yielding and reduced plastic factors on flat and warped geometry. Nodal forces reconstructed from original symmetric/antisymmetric storage.',cases=cases),indent=2)+'\n')
 print('Retained',len(cases),'Fortran stabilization probes')
