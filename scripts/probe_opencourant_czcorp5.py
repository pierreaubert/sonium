"""Generate explicit warped-QEPH projection probes using original CZCORP5.

Usage: python3 scripts/probe_opencourant_czcorp5.py /path/to/OpenCourant
Requires gfortran. No full-element or transient parity is asserted.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('vendor', type=Path)
parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'crates/sonium-qa/goldens/miniqa-refined/PYTHON/FUNCT_PYTHON/qeph_projection_reference.json')
args = parser.parse_args()
source = args.vendor / 'engine/source/elements/shell/coquez/czcorp5.F'
lines = source.read_text().splitlines()
start = next(i for i, line in enumerate(lines) if 'SUBROUTINE CZCORP5(' in line)
end = next(i for i in range(start, len(lines)) if 'END SUBROUTINE CZCORP5' in lines[i])
body = '\n'.join(lines[start:end+1]) + '\n'
body = body.replace('      use element_mod , only : nixc', '')
body = body.replace('#include      "implicit_f.inc"', '''      IMPLICIT REAL*8 (A-H,O-Z)
      INTEGER, PARAMETER :: NIXC=5
      REAL*8, PARAMETER :: ZERO=0D0,ONE=1D0,TWO=2D0,
     . FOUR=4D0,FOURTH=.25D0,EM20=1D-20''')
body = body.replace('#include      "mvsiz_p.inc"', '      INTEGER, PARAMETER :: MVSIZ=1')
body = body.replace('#include      "impl1_c.inc"', '      INTEGER, PARAMETER :: IMPL_S=0,IKPROJ=0')
body = body.replace('#include      "scr05_c.inc"', '      INTEGER, PARAMETER :: IRESP=0')
body = body.replace('my_real', 'REAL*8')
# The double precision explicit path never calls A3INVDP_V. Fail if it does.
body += '''
      SUBROUTINE A3INVDP_V(D,DI,NEL,PLAT)
      INTEGER NEL
      REAL*8 D(1,6),DI(1,6)
      LOGICAL PLAT(NEL)
      STOP 99
      END
'''
driver = '''program driver
implicit none
real(8) :: p(3,4),v(6,4),center(3),vr(3,4),tol,area(1),ai(1)
real(8) :: v13(1,3),v24(1,3),vhi(1,3),rl(1,2,4),vqn(1,3,4),vq(1,3,3)
real(8) :: x13(1),x24(1),y13(1),y24(1),mx(1),my(1),z(1),di(1,6),db(1,3,4),corel(1,2,4),rlz(1,4)
real(8) :: ll(1),l13(1),l24(1),diz(1,3)
integer :: i,j,ixc(5,1)
logical :: plat(1)
read(*,*)p
read(*,*)v
center=sum(p,dim=2)/4d0
do i=1,4
 p(:,i)=p(:,i)-center
 vr(:,i)=v(4:6,i)
 rl(1,:,i)=v(4:5,i)
 corel(1,:,i)=p(1:2,i)
 ixc(i+1,1)=i
enddo
ixc(1,1)=1
x13=.5d0*(p(1,1)-p(1,3));x24=.5d0*(p(1,2)-p(1,4))
y13=.5d0*(p(2,1)-p(2,3));y24=.5d0*(p(2,2)-p(2,4))
mx=.5d0*(p(1,1)+p(1,3));my=.5d0*(p(2,1)+p(2,3))
area=2d0*(x13*y24-x24*y13);ai=1d0/area;z=p(3,1)
l13=x13*x13+y13*y13;l24=x24*x24+y24*y24;ll=max(l13,l24)
do j=1,3
 v13(1,j)=v(j,1)-v(j,3)
 v24(1,j)=v(j,2)-v(j,4)
 vhi(1,j)=v(j,1)-v(j,2)+v(j,3)-v(j,4)
enddo
do i=1,4
 rlz(1,i)=v(6,i)*ai(1)
enddo
vq=0d0
do i=1,3
 vq(1,i,i)=1d0
enddo
tol=1d-8;plat=.false.;vqn=0d0;di=0d0;db=0d0;diz=0d0
call czcorp5(4,1,1,vr,5,tol,ixc,plat,area,ai,v13,v24,vhi,rl,vqn,vq,x13,x24,y13,y24,mx,my,z,di,db,corel,rlz,ll,l13,l24,2,diz)
write(*,'(21ES26.17)')v13,v24,vhi,rl,rlz
end program
'''
with tempfile.TemporaryDirectory(prefix='sonium-czcorp5-') as tmp:
    root = Path(tmp)
    (root/'source.f').write_text(body)
    (root/'driver.f90').write_text(driver)
    subprocess.run(['gfortran','-ffixed-line-length-none','-c',str(root/'source.f'),'-o',str(root/'source.o')],check=True)
    subprocess.run(['gfortran','-ffree-line-length-none',str(root/'driver.f90'),str(root/'source.o'),'-o',str(root/'probe')],check=True)
    cases=[]
    for p in [[[-2,-1,0],[2,-1,0],[2,1,0],[-2,1,0]],[[-2,-1,.3],[2.4,-1.2,-.3],[1.9,1.3,.3],[-2.3,.9,-.3]]]:
        for mode in range(25):
            v=[float(i==mode) if mode<24 else math.sin(i*.7) for i in range(24)]
            data=' '.join(str(x) for point in p for x in point)+'\n'+' '.join(map(str,v))+'\n'
            result=subprocess.run([str(root/'probe')],input=data,capture_output=True,text=True,check=True)
            values=list(map(float,result.stdout.split()))
            assert len(values)==21
            cases.append({'local':p,'velocity':v,'v13':values[:3],'v24':values[3:6],'vhi':values[6:9],'tangent_rotation':values[9:17],'drilling':values[17:]})
    args.output.write_text(json.dumps({'verified':False,'source':'engine/source/elements/shell/coquez/czcorp5.F','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'method':'Original CZCORP5 compiled with gfortran, MVSIZ=1, explicit IMPL_S=0, IRESP=0, NPT=5 and IDRIL=2. No algorithm changes. Flat and warped local geometry, 24 unit inputs and one mixed input each. Finite-step correction and force assembly not exercised.','cases':cases},indent=2)+'\n')
    print('Retained',len(cases),'original Fortran projection probes')
