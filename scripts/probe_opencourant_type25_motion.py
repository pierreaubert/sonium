"""Probe ACCELE/VELOCITY/DEPLA free-node motion with separate DT12 and DT2."""
import argparse, hashlib, json, subprocess, tempfile
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path);p.add_argument('output',type=Path)
a=p.parse_args();base=a.vendor/'engine/source/assembly'
paths=[base/name for name in ['accele.F','velocity.F','displacement.F']]
s=[path.read_text() for path in paths]
start=s[0].index('                    RTMP = ONE / MS(N)')
end=s[0].index('                ELSE',start)
acc=s[0][start:end]
start=s[1].index('      DO N=1,NUMNOD!')
end=s[1].index('      ENDDO',start)+len('      ENDDO')
vel=s[1][start:end]
start=s[2].index('         DO N=1,NUMNOD',s[2].index('      ELSE\n!$OMP DO'))
end=s[2].index('        ENDDO',start)+len('        ENDDO')
disp=s[2][start:end]
program='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER N,NUMNOD
      REAL*8 MS(1),A(3,1),V(3,1),X(3,1),D(3,1)
      REAL*8 RTMP,ONE,ZERO,DT12,DT2,VDT
      N=1;NUMNOD=1;ONE=1D0;ZERO=0D0;D=0D0
      READ(*,*)MS,DT12,DT2,X,V,A
'''+acc+vel+'\n'+disp+'''
      WRITE(*,*)X,V,A
      END
'''
records=[]
with tempfile.TemporaryDirectory(prefix='type25-motion-') as tmp:
    root=Path(tmp);(root/'p.f').write_text(program)
    subprocess.run(['gfortran','-ffixed-line-length-none',str(root/'p.f'),'-o',str(root/'p')],check=True)
    for mass in [.001,2.]:
        for dt12,dt2 in [(1e-4,2e-4),(2e-4,2e-4),(3e-4,2e-4)]:
            x=[1.,-2.,3.];v=[-.2,.4,-.7];f=[3.,-5.,7.]
            values=[mass,dt12,dt2]+x+v+f
            out=list(map(float,subprocess.run([str(root/'p')],input=' '.join(map(str,values))+'\n',text=True,capture_output=True,check=True).stdout.split()))
            records.append(dict(mass=mass,dt12=dt12,dt2=dt2,position=x,velocity=v,force=f,new_position=out[:3],new_velocity=out[3:6],cleared_acceleration=out[6:]))
a.output.write_text(json.dumps(dict(verified=False,description=__doc__,sources={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},block_sha256=hashlib.sha256((acc+vel+disp).encode()).hexdigest(),records=records),indent=2)+'\n')
print(f'Retained {len(records)} free-motion cases')
