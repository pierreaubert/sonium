"""Probe original EOSPOLYNO prediction and pressure-work closure for ACTIV."""
from pathlib import Path
import argparse,hashlib,json,subprocess,tempfile
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('vendor',type=Path)
parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/eos_reference.json')
args=parser.parse_args();source=args.vendor/'common_source/eos/eospolyno.F'
modules='''module constant_mod
implicit none
real(8),parameter::ZERO=0d0,EM15=1d-15,HALF=.5d0,ONE=1d0,TWO=2d0,THREE=3d0,THREE100=300d0
end module
module eos_param_mod
implicit none
type eos_param_
 real(8)::uparam(7)=0d0,psh=0d0
end type
end module
'''
driver='''program probe
use eos_param_mod
use eospolyno_mod
implicit none
type(eos_param_)::eos
integer::flag
real(8)::pmin,off(1),energy(1),mu(1),mu2(1),espe(1),dvol(1),df(1),volume(1),psh(1),pressure(1),dpdm(1),dpde(1),v0
read(*,*)eos%uparam(1:6),pmin
read(*,*)flag,v0,volume,energy,dvol,off
mu=v0/volume-1d0;mu2=max(0d0,mu)**2;df=volume/v0;espe=df*energy/max(1d-15,volume)
pressure=0d0;dpdm=0d0;dpde=0d0;psh=0d0
call eospolyno(flag,1,pmin,off,energy,mu,mu2,espe,dvol,df,volume,psh,pressure,dpdm,dpde,eos)
write(*,'(4ES25.16)')pressure,energy,dpdm,dpde
end program
'''
records=[]
with tempfile.TemporaryDirectory(prefix='activation-eos-') as tmp:
 root=Path(tmp);(root/'modules.f90').write_text(modules);(root/'driver.f90').write_text(driver);(root/'my_real.inc').write_text('')
 subprocess.run(['gfortran','-cpp','-Dmy_real=real(kind=8)','-ffixed-line-length-none','-ffree-line-length-none','-I',str(root),str(root/'modules.f90'),str(source),str(root/'driver.f90'),'-o',str(root/'probe')],cwd=root,check=True,capture_output=True,text=True)
 for part in [1,2,3]:
  coeff=[0.,.79,1.51,0.,.3,.3,-.005] if part==1 else [0.,1.69,3.1,0.,1.83,1.83,-.015]
  for ratio,energy,dvol in [(1.,0.,0.),(.9,.01,-.1),(1.1,.001,.1),(.5,.2,-.3),(2.,0.,.5),(.99,-.0001,-.01)]:
   for flag in [0,1]:
    for active in [False,True]:
     payload=' '.join(map(str,coeff))+'\n'+' '.join(map(str,[flag,1.,ratio,energy,dvol,int(active)]))+'\n'
     run=subprocess.run([str(root/'probe')],input=payload,text=True,capture_output=True,check=True)
     values=list(map(float,run.stdout.split()));assert len(values)==4
     records.append({'part':part,'flag':flag,'reference_volume':1.,'volume':ratio,'energy':energy,'volume_change':dvol,'active':active,'expected':dict(zip(['pressure','energy','dp_dmu','dp_de'],values))})
args.output.write_text(json.dumps({'verified':False,'description':'Unmodified EOSPOLYNO with parameter/common constants stubbed, original ACTIV coefficients; not transient parity.','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'records':records},indent=2)+'\n')
print(f'{len(records)} original polynomial EOS probes retained')
