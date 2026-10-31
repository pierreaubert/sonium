"""Probe the original RLINK1 axial constraint and its original summation helper."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('vendor', type=Path)
parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/velocity_link_reference.json')
args = parser.parse_args()
source = args.vendor / 'engine/source/constraints/general/rlink/rlink1.F'
parit = args.vendor / 'engine/source/system/parit.F'
helper = re.search(r'^      SUBROUTINE SUM_6_FLOAT\(.*?^      END\s*$', parit.read_text(), re.M | re.S).group()
driver = '''program probe
implicit none
real(8)::mass(2),inertia(2),a(3,2),ar(3,2),sums(15,6)
integer::nodes(2),weight(2)
read(*,*)mass
read(*,*)a
inertia=1d0;ar=0d0;sums=0d0;nodes=[1,2];weight=1
call rlink1(mass,inertia,a,ar,2,1,0,nodes,weight,sums,1)
call rlink1(mass,inertia,a,ar,2,1,0,nodes,weight,sums,2)
write(*,'(6ES25.16)')a
end program
'''
records = []
with tempfile.TemporaryDirectory(prefix='activation-link-') as tmp:
    root = Path(tmp)
    (root/'driver.f90').write_text(driver)
    (root/'sum.F').write_text(helper+'\n')
    (root/'implicit_f.inc').write_text('      implicit none\n      real(8),parameter::ZERO=0d0\n')
    (root/'com01_c.inc').write_text('      integer,parameter::IRODDL=0\n')
    subprocess.run(['gfortran','-cpp','-Dmy_real=real(kind=8)','-ffixed-line-length-none','-I',str(root),str(source),str(root/'sum.F'),str(root/'driver.f90'),'-o',str(root/'probe')], check=True, capture_output=True)
    for mass in [[2.,3.],[0.,3.],[2.,0.],[0.,0.],[1e-8,1e3]]:
        for axial in [[4.,-1.],[-7.,9.],[0.,0.]]:
            acceleration = [[2.,3.,axial[0] if mass[0] else 0.],[-4.,5.,axial[1] if mass[1] else 0.]]
            text = ' '.join(map(str,mass))+'\n'+' '.join(map(str,sum(acceleration,[])))+'\n'
            output = subprocess.run([str(root/'probe')],input=text,text=True,capture_output=True,check=True)
            values = list(map(float,output.stdout.split()))
            records.append(dict(mass=mass,acceleration=acceleration,expected=[values[:3],values[3:]]))
args.output.write_text(json.dumps(dict(verified=False,description='Original RLINK1 and extracted unchanged SUM_6_FLOAT; axial-only, zero-mass and unequal-mass probes. Component evidence only.',source_sha256={str(p.relative_to(args.vendor)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,parit]},records=records),indent=2)+'\n')
print(f'{len(records)} original axial link probes retained')
