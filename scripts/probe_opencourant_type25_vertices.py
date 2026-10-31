"""Probe unchanged starter ADMSR allocation, selected/alternative joins and compaction."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__);p.add_argument('vendor',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
source=a.vendor/'starter/source/interfaces/inter3d1/i25neigh.F';s=source.read_text()
start=s.index('      NVERTX=0');end=s.index('C     Compute addresses for Parith/ON',start)
block=s[start:end]
block='\n'.join(line for line in block.splitlines() if 'my_dealloc(' not in line.lower())+'\n'
program='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER NRTM,NMAX,IDEL_SOLID,NVERTX,NADMSR,I,J,K,IS,
     . I1,I2,J1,J2,IEDG,JEDG,MI,MJ,IOK,IVERTX,JVERTX,II(4),JJ(4),ISTDO
      INTEGER,ALLOCATABLE::IRECT(:,:),MVOISIN(:,:),EVOISIN(:,:),
     . ADMSR(:,:),ROOT(:),NTAG(:),ITAG_S(:),MNEIGH_SOLID(:,:,:),ITAB(:)
      READ(*,*)NRTM,NMAX
      ALLOCATE(IRECT(4,NRTM),MVOISIN(4,NRTM),EVOISIN(4,NRTM),
     . ADMSR(4,NRTM),ROOT(4*NRTM),NTAG(4*NRTM),ITAG_S(NRTM),
     . MNEIGH_SOLID(NMAX,4,NRTM),ITAB(10000))
      READ(*,*)IRECT
      READ(*,*)MVOISIN
      READ(*,*)MNEIGH_SOLID
      IDEL_SOLID=1;ISTDO=6;EVOISIN=0
      DO I=1,NRTM
        ITAG_S(I)=I
      ENDDO
      DO I=1,10000
        ITAB(I)=I
      ENDDO
'''+block+'''      WRITE(*,*)NADMSR
      DO I=1,NRTM
        WRITE(*,*)ADMSR(:,I)
      ENDDO
      END
'''
fixture=Path('crates/sonium-qa/decks/type25_original/mixed_neighbors_reference.json')
records=[]
for row in json.loads(fixture.read_text())['records']:
    records.append(dict(label=row['label'],faces=row['faces'],neighbors=row['expected_neighbors'],alternatives=[[[] for _ in range(4)] for _ in row['faces']]))
mixed=records[0]
selected=[i for i,f in enumerate(mixed['faces']) if f[2]!=f[3]]
local={i:j for j,i in enumerate(selected)}
records.append(dict(label='original_shell_fans',faces=[mixed['faces'][i] for i in selected],neighbors=[[None if j is None else local[j] for j in mixed['neighbors'][i]] for i in selected],alternatives=[[[] for _ in range(4)] for _ in selected]))
records += [dict(label='alternative_joins',faces=[[1,2,3,3],[2,1,4,4],[2,1,5,6]],neighbors=[[None]*4 for _ in range(3)],alternatives=[[[1,2],[],[],[]],[[],[],[],[]],[[],[],[],[]]]),dict(label='corner_only_disconnected',faces=[[1,2,3,3],[1,4,5,5]],neighbors=[[None]*4 for _ in range(2)],alternatives=[[[] for _ in range(4)] for _ in range(2)])]
with tempfile.TemporaryDirectory(prefix='type25-vertices-') as tmp:
    root=Path(tmp);(root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    for row in records:
        nmax=max(1,max(len(e) for r in row['alternatives'] for e in r))
        values=[len(row['faces']),nmax]+[n for f in row['faces'] for n in f]+[0 if j is None else j+1 for r in row['neighbors'] for j in r]
        values += [v for r in row['alternatives'] for e in r for v in [j+1 for j in e]+[0]*(nmax-len(e))]
        out=list(map(int,subprocess.run([str(root/'probe')],input='\n'.join(' '.join(map(str,part)) for part in [values[:2],values[2:2+4*len(row['faces'])],values[2+4*len(row['faces']):2+8*len(row['faces'])],values[2+8*len(row['faces']):]])+'\n',text=True,capture_output=True,check=True).stdout.split()))
        assert len(out)==1+4*len(row['faces'])
        row['expected_count']=out[0];row['expected_vertices']=[[out[1+4*i+j]-1 for j in range(4)] for i in range(len(row['faces']))]
a.output.write_text(json.dumps(dict(verified=False,description=__doc__,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),block_sha256=hashlib.sha256(block.encode()).hexdigest(),input_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),records=records),indent=2)+'\n')
print(f'Retained {len(records)} contact-vertex mapping cases')
