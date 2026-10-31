"""Probe original ACTIV contact segment orientation and stiffness-area geometry."""
import argparse,gzip,hashlib,json,re,subprocess,tempfile
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('vendor',type=Path)
parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/contact_geometry_reference.json')
args=parser.parse_args()
base=args.vendor/'starter/source/interfaces/inter2d1'
sources=[base/'inori2.F',base/'inare2.F']
model=json.loads(gzip.decompress((args.output.parent/'native_hourglass_admission.json.gz').read_bytes()))['model']
modules='''module config
implicit none
real(8),parameter::zero=0d0,fourth=.25d0,sixteen=16d0
integer,parameter::iout=6
end module
'''
driver='''program probe
implicit none
integer::irect(4,1)
real(8)::y(4),z(4),a(2),b(2),area
read(*,*)a,b,y,z
irect(:,1)=[1,2,0,0]
call inori2(irect,1,1,0,1,a(1),b(1),a(2),b(2),y,z)
call inare2(area,y,z)
write(*,'(2I4,ES25.16)')irect(1:2,1),area
end program
'''
records=[]
with tempfile.TemporaryDirectory(prefix='activation-contact-geometry-') as tmp:
 root=Path(tmp);(root/'modules.f90').write_text(modules);(root/'driver.f90').write_text(driver)
 for src in sources:
  for name in re.findall(r'#include\s+"([^"]+)"',src.read_text()):
   (root/name).write_text('      use config\n      implicit none\n' if name=='implicit_f.inc' else '')
 subprocess.run(['gfortran','-cpp','-Dmy_real=real(kind=8)','-ffixed-line-length-none','-I',str(root),str(root/'modules.f90'),*map(str,sources),str(root/'driver.f90'),'-o',str(root/'probe')],cwd=root,text=True,capture_output=True,check=True)
 for surface in [7,8,9,10,11,14]:
  for row in model['cards'][f'/SURF/SEG/{surface}'][1:]:
   sid,n1,n2=map(int,row.split())
   owners=[q for q in model['quads'] if any(set([q['nodes'][i],q['nodes'][(i+1)%4]])==set([n1,n2]) for i in range(4))]
   assert len(owners)==1,(surface,sid,owners)
   owner=owners[0]
   p=[model['nodes'][str(n)][1:] for n in owner['nodes']]
   a=model['nodes'][str(n1)][1:];b=model['nodes'][str(n2)][1:]
   payload=' '.join(map(str,[*a,*b,*[x[0] for x in p],*[x[1] for x in p]]))+'\n'
   run=subprocess.run([str(root/'probe')],input=payload,text=True,capture_output=True,check=True)
   out=run.stdout.split();assert len(out)==3
   nodes=[n1,n2] if int(out[0])==1 else [n2,n1]
   records.append(dict(surface=surface,segment=sid,quad=owner['id'],expected=dict(nodes=nodes,area=float(out[2]))))
args.output.write_text(json.dumps(dict(verified=False,description='Unmodified INORI2/INARE2 on all six original segment contact surfaces. Initial geometry only; no contact dynamics parity.',source_sha256={s.name:hashlib.sha256(s.read_bytes()).hexdigest() for s in sources},records=records),indent=2)+'\n')
print(f'{len(records)} original contact geometry probes retained')
