"""Compile unchanged I25FOR3 default incremental isotropic friction blocks."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path); p.add_argument('output',type=Path)
a=p.parse_args()
source=a.vendor/'engine/source/interfaces/int25/i25for3.F'
s=source.read_text().split('C    TANGENT FORCE CALCULATION',1)[1]
s=s[s.index('            IF (INCONV==1) THEN'):]
increment=s[s.index('                FX = STIF0(I)*VX(I)*DT12'):s.index('                JG = NSVG(I)')]
history=s[s.index('                  FX = SECND_FR(4,N)'):s.index('                ELSE ! cas noeud remote en SPMD')]
work=next(line for line in s.splitlines() if 'EFRIC_L(I) = DT1*' in line)
program='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER I,N
      REAL*8, PARAMETER :: ONE=1D0,TINY=1D-30,ALPHA=1D0
      REAL*8 STIF0(1),VX(1),VY(1),VZ(1),DT12,DT1,
     . SECND_FR(6,1),N1(1),N2(1),N3(1),FXI(1),FYI(1),FZI(1),
     . XMU(1),FXT(1),FYT(1),FZT(1),EFRIC_L(1),
     . FX,FY,FZ,FTN,FT,FN,BETA,PENE
      I=1;N=1;FXT=0;FYT=0;FZT=0;EFRIC_L=0
      SECND_FR(1:3,1)=(/1D0,2D0,3D0/)
      READ(*,*)PENE,STIF0,XMU,DT12,DT1
      READ(*,*)VX,VY,VZ,N1,N2,N3,FXI,FYI,FZI,SECND_FR(4:6,1)
      IF(PENE/=0)THEN
'''+increment+history+work+'''
      ENDIF
      WRITE(*,'(7ES25.16)')FXT,FYT,FZT,EFRIC_L,
     . SECND_FR(1:3,1)
      END
'''
records=[]
with tempfile.TemporaryDirectory(prefix='type25-friction-') as tmp:
    root=Path(tmp); (root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    for normal in [[0.,0.,1.],[.6,0.,.8],[0.,0.,0.]]:
        for velocity in [[1.,2.,-3.],[-.01,0.,0.],[0.,0.,0.]]:
            for penetration in [0.,.1]:
                for magnitude in [0.1,20.]:
                    old=[.2,-.3,.4]; force=[magnitude*x for x in normal]
                    data=' '.join(map(str,[penetration,200.,.2,.0075,.01]))+'\n'+' '.join(map(str,velocity+normal+force+old))+'\n'
                    out=list(map(float,subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True).stdout.split()))
                    assert len(out)==7
                    records.append(dict(penetration=penetration,normal=normal,velocity=velocity,normal_force=force,previous=old,
                        expected_force=out[:3],expected_work=out[3],expected_current=out[4:]))
a.output.write_text(json.dumps(dict(verified=False,description='Unchanged I25FOR3 default IFQ=10, ALPHA=1, INCONV=1 isotropic friction blocks; no full contact/transient claim.',
    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),block_sha256=[hashlib.sha256(b.encode()).hexdigest() for b in [increment,history,work]],records=records),indent=2)+'\n')
print(f'Retained {len(records)} friction probes')
