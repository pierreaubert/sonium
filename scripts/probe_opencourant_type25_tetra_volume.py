"""Probe the original T4 collapsed-brick VOLINT used by I25GAPM stiffness."""
import argparse, hashlib, json, subprocess, tempfile
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path);p.add_argument('output',type=Path)
a=p.parse_args()
source=a.vendor/'starter/source/interfaces/inter3d1/volint.F'
reader=a.vendor/'starter/source/elements/reader/hm_read_solid.F'
text=source.read_text()
declarations=text[text.index('      my_real X17'):text.index('C-------------------------------------------------------',text.index('      my_real X17'))].replace('my_real','REAL*8')
body=text[text.index('      X17 ='):text.index('      RETURN')]
program='''      PROGRAM PROBE
      IMPLICIT NONE
      REAL*8 XC(8),YC(8),ZC(8),VOL,ZEP015625
'''+declarations+'''      ZEP015625=0.015625D0
      READ(*,*)XC,YC,ZC
'''+body+'''      WRITE(*,*)VOL
      END
'''
cases=[]
with tempfile.TemporaryDirectory(prefix='type25-tetra-volume-') as tmp:
    root=Path(tmp);(root/'p.f').write_text(program)
    subprocess.run(['gfortran','-ffixed-line-length-none',str(root/'p.f'),'-o',str(root/'p')],check=True)
    for x,y,z in [(1.,1.,1.),(5.,5.,5.),(2.,3.,7.)]:
        vertices=[[0.,0.,0.],[x,0.,0.],[0.,y,0.],[0.,0.,z]]
        # HM_READ_SOLID TETRA4 expansion, lines 277-283.
        brick=[vertices[i] for i in [0,0,1,1,3,2,2,3]]
        values=[v[d] for d in range(3) for v in brick]
        out=float(subprocess.run([str(root/'p')],input=' '.join(map(str,values))+'\n',text=True,capture_output=True,check=True).stdout)
        cases.append(dict(vertices=vertices,physical_volume=x*y*z/6.,contact_volume=out))
a.output.write_text(json.dumps(dict(verified=False,description=__doc__,sources={str(path.relative_to(a.vendor)):hashlib.sha256(path.read_bytes()).hexdigest() for path in [source,reader]},block_sha256=hashlib.sha256(body.encode()).hexdigest(),cases=cases),indent=2)+'\n')
print('Retained',len(cases),'source volume cases')
