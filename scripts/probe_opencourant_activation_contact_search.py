"""Probe persistent original engine INVOI2 searches on a moving segment chain."""
import argparse,hashlib,json,re,subprocess,tempfile
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('vendor',type=Path)
parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/contact_runtime_search_reference.json')
args=parser.parse_args();source=args.vendor/'engine/source/interfaces/inter2d/invoi2.F'
driver='''program probe
implicit none
real(8)::x(3,5)
integer::irect(4,3),lmsr(6),msr(4),nsv(1),iloc(1),irtl(1),nseg(5)
x=0d0;irect(:,1)=[1,2,0,0];irect(:,2)=[2,3,0,0];irect(:,3)=[3,4,0,0]
lmsr=[1,1,2,2,3,3];msr=[1,2,3,4];nsv=5;nseg=[1,2,4,6,7];irtl=1
read(*,*)iloc
read(*,*)x(2:3,:)
call invoi2(x,irect,lmsr,msr,nsv,iloc,irtl,nseg,1)
write(*,'(2I8)')iloc,irtl
end program
'''
records=[]
with tempfile.TemporaryDirectory(prefix='activation-contact-search-') as tmp:
 root=Path(tmp);(root/'driver.f90').write_text(driver)
 (root/'implicit_f.inc').write_text('      implicit none\n      real(8),parameter::ZERO=0d0,EP30=1d30\n')
 subprocess.run(['gfortran','-cpp','-Dmy_real=real(kind=8)','-ffixed-line-length-none','-ffree-line-length-none','-I',str(root),str(source),str(root/'driver.f90'),'-o',str(root/'probe')],cwd=root,text=True,capture_output=True,check=True)
 seed=1
 for step,radius in enumerate([1.2,3.8,3.8,1.1,1.1,2.5,2.5,4.2,4.2,0.8,0.8,0.8]*2):
  positions=[[1.+i,.02*(step%3)*(i%2)] for i in range(4)]+[[radius,.1]]
  run=subprocess.run([str(root/'probe')],input=str(seed)+'\n'+' '.join(map(str,sum(positions,[])))+'\n',text=True,capture_output=True,check=True)
  nearest,segment=map(int,run.stdout.split())
  records.append(dict(seed=seed,positions=positions,expected=dict(nearest_node=nearest,segment_index=segment-1)))
  seed=nearest
args.output.write_text(json.dumps(dict(verified=False,description='Unmodified engine INVOI2 with persistent nearest-node seed and changing coordinates. Component evidence only.',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),records=records),indent=2)+'\n')
print(f'{len(records)} original persistent contact search probes retained')
