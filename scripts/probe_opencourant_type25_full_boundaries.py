"""Replay captured full original-interface boundary inputs through unchanged I25NORMP."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__);p.add_argument('vendor',type=Path);p.add_argument('inputs',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
source=a.vendor/'engine/source/interfaces/int25/i25norm.F';s=source.read_text();start=s.index('      NB_FREE_BOUND = 0',s.index('SUBROUTINE I25NORMP'));end=s.index('      IF(NSPMD > 1)THEN',start)
block='\n'.join(l for l in s[start:end].splitlines() if 'CALL MY_BARRIER' not in l and not l.startswith('#include'))+'\n'
program='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER NRTM,NN,NADMSR,NRTM_FREE,NB_FREE_BOUND,I,J,IRM,
     . IEDG,IS1,IS2,I1,I2,NRTMFT,NRTMLT,JTASK,NTHREAD
      INTEGER,ALLOCATABLE::IRECT(:,:),MVOISIN(:,:),ADMSR(:,:),
     . FREE_BOUND(:,:),LBOUND(:),FREE_IRECT_ID(:)
      REAL*8,ALLOCATABLE::X(:,:),STIFM(:)
      REAL*4,ALLOCATABLE::NOD_NORMAL(:,:,:),VTX_BISECTOR(:,:,:)
      REAL*4 VX,VY,VZ,NX,NY,NZ,X12,Y12,Z12,AAA
      REAL*4,PARAMETER::RUN=1.,REM30=1E-30,RZERO=0.
      REAL*8,PARAMETER::ZERO=0D0
      LOGICAL LIMIT_CASE
      READ(*,*)NRTM,NN,NADMSR
      ALLOCATE(IRECT(4,NRTM),MVOISIN(4,NRTM),ADMSR(4,NRTM),
     . FREE_BOUND(4,4*NRTM),LBOUND(NADMSR),FREE_IRECT_ID(NRTM),
     . X(3,NN),STIFM(NRTM),NOD_NORMAL(3,4,NRTM),VTX_BISECTOR(3,2,NADMSR))
      READ(*,*)X
      READ(*,*)IRECT
      READ(*,*)MVOISIN
      READ(*,*)ADMSR
      READ(*,*)STIFM
      READ(*,*)NOD_NORMAL
      NRTM_FREE=NRTM;JTASK=1;NTHREAD=1;LBOUND=0
      READ(*,*)VTX_BISECTOR
      DO I=1,NRTM
        FREE_IRECT_ID(I)=I
      ENDDO
'''+block+'''      WRITE(*,*)LBOUND
      WRITE(*,'(6ES25.16)')VTX_BISECTOR
      WRITE(*,'(12ES25.16)')NOD_NORMAL
      END
'''
records=json.loads(a.inputs.read_text())['records']
with tempfile.TemporaryDirectory(prefix='type25-boundaries-') as tmp:
    root=Path(tmp);(root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    for row in records:
        nn=max(map(int,row['positions']));nv=row['vertex_count'];nf=len(row['faces'])
        lines=[[nf,nn,nv],[v for i in range(1,nn+1) for v in row['positions'].get(str(i),[0.,0.,0.])],[v for f in row['faces'] for v in f],[0 if v else 1 for f in row['free_edges'] for v in f],[v+1 for f in row['vertices'] for v in f],[int(v) for v in row['active']],[v for f in row['normals'] for n in f for v in n]]
        lines.append([v for pair in row['previous_corners'] for n in pair for v in n])
        out=list(map(float,subprocess.run([str(root/'probe')],input='\n'.join(' '.join(map(str,l)) for l in lines)+'\n',text=True,capture_output=True,check=True).stdout.split()))
        assert len(out)==nv+6*nv+12*nf
        row['expected_counts']=list(map(int,out[:nv]));v=out[nv:nv*7];row['expected_corners']=[[v[6*i:6*i+3],v[6*i+3:6*i+6]] for i in range(nv)];v=out[nv*7:];row['expected_edges']=[[v[12*i+3*j:12*i+3*j+3] for j in range(4)] for i in range(nf)]
import struct
def f32_tree(value):
    if isinstance(value,list): return [f32_tree(v) for v in value]
    if isinstance(value,float): return struct.unpack('f',struct.pack('f',value))[0]
    return value
for row in records:
    for field in ['counts','corners','edges']:
        assert f32_tree(row.pop('native_'+field))==row['expected_'+field], (row['label'],field)
a.output.write_text(json.dumps(dict(verified=False,description=__doc__,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),block_sha256=hashlib.sha256(block.encode()).hexdigest(),input_sha256=hashlib.sha256(a.inputs.read_bytes()).hexdigest(),records=records),indent=2)+'\n')
print(f'Retained {len(records)} boundary-vertex source cases')
