"""Regenerate probes from the original CZCORC1 finite-step correction block."""
from pathlib import Path
import argparse, hashlib, json, math, subprocess, tempfile
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('vendor',type=Path)
parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'crates/sonium-qa/goldens/miniqa-refined/PYTHON/FUNCT_PYTHON/qeph_step_reference.json')
args=parser.parse_args()
source=args.vendor/'engine/source/elements/shell/coquez/czcorc.F'
lines=source.read_text().splitlines()
start=next(i for i,l in enumerate(lines) if 'IF (IMPL_S == 0.OR.IMP_LR>0)' in l)
end=next(i for i in range(start,len(lines)) if lines[i].strip()=='ENDDO')+2
block='\n'.join(lines[start:end])+'\n'
body='''      SUBROUTINE PROBE(X13,X24,Y13,Y24,AREA_I,V13,V24,VHI,DT1)
      IMPLICIT REAL*8 (A-H,O-Z)
      REAL*8 X13(1),X24(1),Y13(1),Y24(1),AREA_I(1),
     . V13(1,3),V24(1,3),VHI(1,3),DT1
      INTEGER, PARAMETER :: IMPL_S=0,IMP_LR=0,JFT=1,JLT=1
      REAL*8, PARAMETER :: HALF=.5D0,FOURTH=.25D0,
     . EM10=1D-10,ZERO=0D0
'''+block+'      END\n'
driver='''program driver
implicit none
real(8) :: p(3,4),v(6,4),x13(1),x24(1),y13(1),y24(1),ai(1),v13(1,3),v24(1,3),vhi(1,3),dt
integer :: d
read(*,*)p
read(*,*)v
read(*,*)dt
x13=.5d0*(p(1,1)-p(1,3));x24=.5d0*(p(1,2)-p(1,4))
y13=.5d0*(p(2,1)-p(2,3));y24=.5d0*(p(2,2)-p(2,4))
ai=1d0/(2d0*(x13*y24-x24*y13))
do d=1,3
v13(1,d)=v(d,1)-v(d,3)
v24(1,d)=v(d,2)-v(d,4)
vhi(1,d)=v(d,1)-v(d,2)+v(d,3)-v(d,4)
enddo
call probe(x13,x24,y13,y24,ai,v13,v24,vhi,dt)
write(*,'(9ES26.17)')v13,v24,vhi
end program
'''
with tempfile.TemporaryDirectory(prefix='sonium-czcorc-step-') as tmp:
 root=Path(tmp);(root/'source.f').write_text(body);(root/'driver.f90').write_text(driver)
 subprocess.run(['gfortran','-ffixed-line-length-none','-c',str(root/'source.f'),'-o',str(root/'source.o')],check=True)
 subprocess.run(['gfortran','-ffree-line-length-none',str(root/'driver.f90'),str(root/'source.o'),'-o',str(root/'probe')],check=True)
 cases=[]
 for p in [[[-2,-1,0],[2,-1,0],[2,1,0],[-2,1,0]],[[-2,-1,.3],[2.4,-1.2,-.3],[1.9,1.3,.3],[-2.3,.9,-.3]],[[1,-2,0],[1,2,0],[-1,2,0],[-1,-2,0]]]:
  for dt in [1e-7,.001]:
   for mode in range(25):
    v=[float(i==mode) if mode<24 else math.sin(i*.7)*100 for i in range(24)]
    values=[*(x for point in p for x in point),*v,dt]
    run=subprocess.run([str(root/'probe')],input='\n'.join(map(str,values))+'\n',text=True,capture_output=True,check=True)
    result=list(map(float,run.stdout.split()));assert len(result)==9
    cases.append(dict(local=p,velocity=v,dt=dt,v13=result[:3],v24=result[3:6],vhi=result[6:]))
 args.output.write_text(json.dumps(dict(verified=False,source=str(source.relative_to(args.vendor)),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),method='Original CZCORC1 explicit finite-step correction block, compiled unchanged inside a scalar double-precision harness. 24 unit velocities and mixed velocity, two steps, flat/warped and zero-denominator geometries.',cases=cases),indent=2)+'\n')
 print('Retained',len(cases),'Fortran finite-step probes')
