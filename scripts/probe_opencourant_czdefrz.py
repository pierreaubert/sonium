"""Regenerate independent CZDEFRZ component fixtures; requires gfortran.

This checks drilling operators only, not full QEPH or transient parity.
Usage: python3 scripts/probe_opencourant_czdefrz.py /path/to/OpenCourant
"""
from pathlib import Path
import argparse
import tempfile
import subprocess,json,math,hashlib
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("vendor", type=Path)
parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "crates/sonium-qa/goldens/miniqa-refined/PYTHON/FUNCT_PYTHON/qeph_drilling_reference.json")
args = parser.parse_args()
workspace = tempfile.TemporaryDirectory(prefix="sonium-czdef-")
root = Path(workspace.name)
source = args.vendor / "engine/source/elements/shell/coquez/czdef.F"
def extract(path, name):
 lines = path.read_text().splitlines()
 start = next(i for i,l in enumerate(lines) if ('SUBROUTINE '+name+'(') in l)
 end = next(i for i in range(start,len(lines)) if lines[i].strip()=='END')
 return '\n'.join(lines[start:end+1])+'\n'
patch_source=args.vendor / 'engine/source/elements/shell/coqueba/cbadef.F'
body='\n'.join(extract(source,n) for n in ['CZDEF','CZDEFRZ','CZDERIRZ'])+extract(patch_source,'CBPATCH')
body=body.replace('#include      "implicit_f.inc"','      IMPLICIT REAL*8 (A-H,O-Z)\n      REAL*8, PARAMETER :: ZERO=0D0,ONE=1D0,TWO=2D0,\n     . HALF=.5D0,FOUR=4D0,FOURTH=.25D0,FOUR_OVER_3=4D0/3D0')
body=body.replace('#include      "mvsiz_p.inc"','      INTEGER, PARAMETER :: MVSIZ=1').replace('#include      "parit_c.inc"','      INTEGER, PARAMETER :: IVECTOR=0').replace('my_real','REAL*8')
(root/'czdef.f').write_text(body)
(root/'driver.f90').write_text('''program driver
implicit none
real(8) :: p(3,4),v(6,4),center(3),area(1),aa(1),v13(1,3),v24(1,3),vhi(1,3),r(1,2,4),rv(1,2,4)
real(8) :: vd(1,8),vh(1,6),x13(1),x24(1),y13(1),y24(1),mx13(1),mx23(1),mx34(1),my13(1),my23(1),my34(1),z1(1),off(1),offg(1)
real(8) :: rlz(1,4),vk(1,5),ve(1,5),spin(1),bm0(1,4,4),bmk(1,4,4),bme(1,4,4)
integer :: i,d
read(*,*) p
read(*,*) v
center=sum(p,dim=2)/4d0
do i=1,4
p(:,i)=p(:,i)-center
r(1,:,i)=v(4:5,i)
enddo
x13=.5d0*(p(1,1)-p(1,3));x24=.5d0*(p(1,2)-p(1,4))
y13=.5d0*(p(2,1)-p(2,3));y24=.5d0*(p(2,2)-p(2,4))
mx13=.5d0*(p(1,1)+p(1,3));mx23=.5d0*(p(1,2)+p(1,3));mx34=.5d0*(p(1,3)+p(1,4))
my13=.5d0*(p(2,1)+p(2,3));my23=.5d0*(p(2,2)+p(2,3));my34=.5d0*(p(2,3)+p(2,4))
area=2d0*(x13*y24-x24*y13);aa=1d0/area;z1=p(3,1)
do d=1,3
v13(1,d)=(v(d,1)-v(d,3))*aa(1)
v24(1,d)=(v(d,2)-v(d,4))*aa(1)
vhi(1,d)=.25d0*(v(d,1)-v(d,2)+v(d,3)-v(d,4))
enddo
rv=0d0;off=1d0;offg=1d0
call czdef(1,1,area,aa,v13,v24,vhi,r,vd,vh,x13,x24,y13,y24,mx13,mx23,mx34,my13,my23,my34,z1,1d-7,off,offg,rv)
do i=1,4
rlz(1,i)=v(6,i)*aa(1)
enddo
call czdefrz(1,1,area,aa,rlz,vd,vk,ve,x13,x24,y13,y24,mx13,mx23,mx34,my13,my23,my34,z1,vh,bm0,bmk,bme,v13,v24,spin)
write(*,'(14ES26.17)')vd(1,1:3),spin,vk,ve
end program
''')
subprocess.run(['gfortran','-ffixed-line-length-none','-c',str(root/'czdef.f'),'-o',str(root/'czdef.o')],check=True)
subprocess.run(['gfortran','-ffree-line-length-none',str(root/'driver.f90'),str(root/'czdef.o'),'-o',str(root/'probe')],check=True)
cases=[]
for p in [[[-2,-1,0],[2,-1,0],[2,1,0],[-2,1,0]],[[-2,-1,.3],[2.4,-1.2,-.3],[1.9,1.3,.3],[-2.3,.9,-.3]]]:
 for mode in range(25):
  v=[float(i==mode) if mode<24 else math.sin(i*.7) for i in range(24)]
  data=' '.join(str(x) for point in p for x in point)+'\n'+' '.join(map(str,v))+'\n'
  result=subprocess.run([str(root/'probe')],input=data,capture_output=True,text=True,check=True)
  values=list(map(float,result.stdout.split()));assert len(values)==14
  cases.append({'local':p,'velocity':v,'membrane':values[:3],'spin':values[3],'ksi':values[4:9],'eta':values[9:]})
out=args.output
out.write_text(json.dumps({'verified':False,'source':'engine/source/elements/shell/coquez/czdef.F','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'patch_source_sha256':hashlib.sha256(patch_source.read_bytes()).hexdigest(),'method':'Original CZDEF, CZDEFRZ, CZDERIRZ and CBPATCH routines compiled with gfortran, MVSIZ=1, IVECTOR=0, double precision; no algorithm changes. All 24 unit inputs plus mixed input on flat/warped geometry. Input rotations are already local; rotation projection and stabilization not exercised. Output membrane includes base CZDEF and drilling additions.','cases':cases},indent=2)+'\n')
print('Retained',len(cases),'Fortran component probes')

workspace.cleanup()
