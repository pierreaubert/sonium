"""Probe unchanged I25NORMP free-boundary counting, limit handling and vertex slots."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__);p.add_argument('vendor',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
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
base=Path('crates/sonium-qa/decks/type25_original')
vpath=base/'vertices_reference.json';npath=base/'shell_normals_reference.json';mpath=base/'tetra4/model.json'
vertices=next(r for r in json.loads(vpath.read_text())['records'] if r['label']=='original_shell_fans')
model=json.loads(mpath.read_text());nr=json.loads(npath.read_text())['records'];normal_map={}
for e in model['elements']:
    if e['kind']!='SHELL':continue
    row=next(r for r in nr if r['label']==f'original_shell_{e["id"]}')
    n=e['nodes'];normal_map[tuple(n)]=row['front'];normal_map[(n[1],n[0],n[3],n[2])]=row['reverse']
original=dict(label='original_shells',positions=model['nodes'],faces=vertices['faces'],vertices=vertices['expected_vertices'],vertex_count=vertices['expected_count'],free_edges=[[j is None for j in r] for r in vertices['neighbors']],active=[True]*360,normals=[normal_map[tuple(f)] for f in vertices['faces']])
triangle=dict(label='triangle',positions={'1':[0.,0.,0.],'2':[1.,0.,0.],'3':[0.,1.,0.]},faces=[[1,2,3,3]],vertices=[[0,1,2,2]],vertex_count=3,free_edges=[[True]*4],active=[True],normals=[[[0.,0.,1.]]*4])
records=[original,triangle]
for label in ['zero_normals','inactive','one_zero_edge']:
    row=copy.deepcopy(triangle);row['label']=label
    if label=='inactive':row['active']=[False]
    elif label=='one_zero_edge':row['normals'][0][0]=[0.,0.,0.]
    else:row['normals']=[[[0.,0.,0.]]*4]
    records.append(row)
row=copy.deepcopy(triangle);row.update(label='more_than_two_boundaries',faces=[[1,2,3,3],[1,4,5,5]],vertices=[[0,1,2,2],[0,3,4,4]],vertex_count=5,free_edges=[[True]*4]*2,active=[True]*2,normals=[[[0.,0.,1.]]*4]*2)
row['positions'].update({'4':[-1.,0.,0.],'5':[0.,-1.,0.]});records.append(row)
for original in list(records)[2:]:
    row=copy.deepcopy(original);row['label']='seeded_'+row['label']
    row['previous_corners']=[[[.1,.2,.3],[.4,.5,.6]] for _ in range(row['vertex_count'])]
    records.append(row)
for row in records:
    row.setdefault('previous_corners',[[[0.,0.,0.]]*2 for _ in range(row['vertex_count'])])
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
a.output.write_text(json.dumps(dict(verified=False,description=__doc__,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),block_sha256=hashlib.sha256(block.encode()).hexdigest(),input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [vpath,npath,mpath]},records=records),indent=2)+'\n')
print(f'Retained {len(records)} boundary-vertex source cases')
