"""Probe unmodified M4LAW for the original ACTIV material parameters."""
from pathlib import Path
import argparse, hashlib, json, subprocess, tempfile
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('vendor',type=Path)
parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/material_reference.json')
args=parser.parse_args()
source=args.vendor/'engine/source/materials/mat/mat004/m4law.F'
constants='''      INTEGER, PARAMETER :: NPROPM=100
      REAL*8, PARAMETER :: ZERO=0D0,ONE=1D0,TWO=2D0,THREE=3D0,
     . HALF=.5D0,THIRD=1D0/3D0,ONEP333=1.333D0,EM15=1D-15
'''
driver='''program probe
implicit none
real(8) :: pm(100,1),off(1),sig(1,6),ep(1),ssp(1),vol(1),d(6),rho(1),dpdm(1),epd(1),yld(1),defp(1),dpla(1),epsp(1),tstar(1),temp(1),heat(1),dt1
integer :: mat(1)
common /probe_time/ dt1
pm=0;mat=1;vol=1;dpdm=0;epd=0;yld=0;defp=0;dpla=0;epsp=0;heat=0
read(*,*)pm(22,1),pm(38,1),pm(39,1),pm(40,1),pm(43,1),pm(44,1),pm(45,1),pm(46,1),pm(47,1),pm(69,1),pm(79,1),rho(1)
pm(41,1)=1d20;pm(42,1)=1d20
read(*,*)sig,ep,temp,d,dt1,off
tstar=(temp-pm(79,1))/(pm(46,1)-pm(79,1))
d=d/dt1
call m4law(pm,off,sig,ep,mat,ssp,vol,d(1:1),d(2:2),d(3:3),d(4:4),d(5:5),d(6:6),rho,dpdm,epd,1,yld,defp,dpla,epsp,tstar,temp,1,0,heat,1)
write(*,'(12ES25.16)')sig,ep,temp,dpla,yld,epd,ssp
end program
'''
records=[]
with tempfile.TemporaryDirectory(prefix='activation-law4-') as tmp:
 root=Path(tmp)
 (root/'implicit_f.inc').write_text('      IMPLICIT NONE\n')
 (root/'param_c.inc').write_text(constants)
 (root/'com08_c.inc').write_text('      REAL*8 DT1\n      COMMON /probe_time/ DT1\n')
 (root/'driver.f90').write_text(driver)
 subprocess.run(['gfortran','-cpp','-Dmy_real=real(kind=8)','-ffixed-line-length-none','-ffree-line-length-none','-I',str(root),str(source),str(root/'driver.f90'),'-o',str(root/'probe')],cwd=root,check=True,capture_output=True,text=True)
 for part in [1,2,3]:
  if part==1:rho,e,nu,a,b,n,c,tm,tmax,cp=2.77,.74,.34,.00265,.00426,.34,.015,1075.,1e20,2.48e-5
  else:rho,e,nu,a,b,n,c,tm,tmax,cp=7.89,2.1,.3,.0035,.00275,.36,.022,1811.,2000.,3.57e-5
  params=[e/(2*(1+nu)),a,b,n,c,1e-6,1.,tm,tmax,cp,300.,rho]
  for case in range(8):
   strain=[[1e-5,-3e-6,0.,0.,0.,0.],[.03,-.015,-.015,.004,0.,0.],[0.,0.,0.,.02,0.,0.],[.01,.01,.01,0.,0.,0.]][case%4]
   old={'deviator':[.001,-.0005,-.0005,.0002,0.,0.],'plastic_strain':0. if case<4 else .01,'temperature':[300.,800.,tm,300.][case%4]}
   active=case!=7;dt=.001 if case%2 else .1
   values=[*old['deviator'],old['plastic_strain'],old['temperature'],*strain,dt,int(active)]
   result=subprocess.run([str(root/'probe')],input=' '.join(map(str,params))+'\n'+' '.join(map(str,values))+'\n',text=True,capture_output=True,check=True)
   out=list(map(float,result.stdout.split()));assert len(out)==12
   records.append({'part':part,'old':old,'strain':strain,'dt':dt,'active':active,'expected':{'deviator':out[:6],'plastic_strain':out[6],'temperature':out[7],'plastic_increment':out[8],'yield_stress':out[9],'strain_rate':out[10],'sound_speed':out[11]}})
args.output.write_text(json.dumps({'verified':False,'description':'Unmodified M4LAW with constant/common-block environment stubbed, original material constants; constitutive probe only.','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'records':records},indent=2)+'\n')
print(f'{len(records)} original M4LAW probes retained')
