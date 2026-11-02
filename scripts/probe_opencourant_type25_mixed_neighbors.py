"""Execute original starter TYPE25 neighbor routines on ordered mixed triangle/quadrilateral surfaces."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__);p.add_argument('vendor',type=Path);p.add_argument('model',type=Path);p.add_argument('output',type=Path);p.add_argument('--inputs',type=Path);a=p.parse_args()
base=a.vendor/'starter/source/interfaces/inter3d1'
blocks=[];hashes={}
for filename,names in [('i25neigh.F',['I25NEIGH_SEG_EN','I25NEIGH_SEG_E','I25NEIGH_REMOVEALLBUT1','I25NEIGH_SEG_OPP']),('i24tools.F',['ADD_ID','INTAB','SAME_SEG','NORMV3']),('norma1.F',['NORMA4N'])]:
    path=base/filename;s=path.read_text();hashes[filename]=hashlib.sha256(path.read_bytes()).hexdigest()
    for name in names:
        match=re.search(r'^      (?:SUBROUTINE|LOGICAL FUNCTION) '+name+r'\(',s,re.M)
        block=s[match.start():];block=block[:block.index('\n      END\n')+len('\n      END\n')];blocks.append(block)
if not a.inputs:
    model=json.loads(a.model.read_text());groups=collections.defaultdict(list)
    for e in model['elements']:
        if e['kind']!='TETRA4':continue
        n=e['positive_orientation_nodes']
        for slots in [[0,2,1],[0,1,3],[1,2,3],[2,0,3]]:
            f=[n[i] for i in slots];groups[tuple(sorted(f))].append(f)
    faces=[owners[0] for _,owners in sorted(groups.items()) if len(owners)==1]
    assert len(faces)==688
    maxnode=max(map(int,model['nodes']))
    positions=[model['nodes'].get(str(i),[0.,0.,0.]) for i in range(1,maxnode+1)]
driver='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER NN,NF,I,J,K,N,NE,IRR,DNE,I1,I2
      INTEGER, ALLOCATABLE :: RECT(:,:),NEIGH(:,:),TYP(:),
     . COUNT(:),INC(:,:),ICE(:)
      REAL*8, ALLOCATABLE :: X(:,:)
      READ(*,*)NN,NF
      ALLOCATE(X(3,NN),RECT(4,NF),NEIGH(4,NF),TYP(NF),
     . COUNT(NN),INC(NF,NN),ICE(4*NF))
      READ(*,*)X
      READ(*,*)RECT
      COUNT=0;INC=0;NEIGH=0;TYP=0;ICE=0
      DO I=1,NF
        DO J=1,3
          N=RECT(J,I)
          COUNT(N)=COUNT(N)+1
          INC(COUNT(N),N)=I
        ENDDO
        IF(RECT(4,I)/=RECT(3,I))THEN
          N=RECT(4,I);COUNT(N)=COUNT(N)+1
          INC(COUNT(N),N)=I
        ENDIF
      ENDDO
      DO I=1,NF
        NE=0
        DO J=1,4
          I1=RECT(J,I);I2=RECT(MOD(J,4)+1,I)
          CALL I25NEIGH_SEG_EN(COUNT(I1),INC(1,I1),
     .      COUNT(I2),INC(1,I2),NEIGH,NE,ICE,I,I1,I2,
     .      RECT,X,NEIGH(1,I),NF,TYP,IRR,DNE)
          IF(IRR/=0)STOP 2
        ENDDO
        ICE(1:NE)=0
      ENDDO
      DO I=1,NF
        WRITE(*,*)NEIGH(:,I)
      ENDDO
      END
'''
if a.inputs:
    samples=[]
    for row in json.loads(a.inputs.read_text())['records']:
        nn=max(map(int,row['positions']))
        xyz=[row['positions'].get(str(i),[0.,0.,0.]) for i in range(1,nn+1)]
        samples.append((row['label'],[f for f,active in zip(row['faces'],row['active']) if active],xyz))
else:
    listing=json.loads((a.model.parent.parent/'starter_segments_reference.json').read_text())
    starter_faces=[f[:3] for f in listing['interfaces']['1'] if len(groups[tuple(sorted(f[:3]))])==1]
    assert len(starter_faces)==688
    shells=[e['nodes'] for e in model['elements'] if e['kind']=='SHELL']
    reverse=lambda f:[f[1],f[0],f[3],f[2]]
    full=listing['interfaces']['2']
    active=[f for f in full if f[2]!=f[3] or len(groups[tuple(sorted(f[:3]))])==1]
    active += [reverse(f) for f in full if f[2]!=f[3]]
    assert len(active)==1048
    cases=[('original_mixed_active_order',active),('original_shells',shells+[reverse(f) for f in shells]),('reversed_mixed_order',active[::-1])]
    # Three plates sharing an edge, plus their reverse sides; source resolves ties/order.
    synthetic=[[1,2,3,4],[2,1,5,6],[2,1,7,8],[2,1,9,9]]
    synthetic_positions=[[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.],[0.,-1.,0.],[1.,-1.,0.],[0.,0.,1.],[1.,0.,1.],[.5,0.,-1.]]
    samples=[(label,ordered,positions if label.startswith(('original','reversed')) else synthetic_positions)
             for label,ordered in cases+[('mixed_junction',synthetic+[reverse(f) for f in synthetic]),('single_shell',[synthetic[0],reverse(synthetic[0])])]]
records=[]
with tempfile.TemporaryDirectory(prefix='type25-neighbors-') as tmp:
    root=Path(tmp)
    (root/'implicit_f.inc').write_text('''      IMPLICIT NONE
      REAL*8, PARAMETER :: ZERO=0D0,ONE=1D0,HALF=.5D0,
     . EM20=1D-20,EP10=1D10,ONEP01=1.01D0
''')
    (root/'probe.F').write_text(driver+'\n'.join(blocks))
    subprocess.run(['gfortran','-cpp','-Dmy_real=REAL*8','-ffixed-line-length-none',str(root/'probe.F'),'-o',str(root/'probe')],check=True)
    for label,ordered,xyz in samples:
        data=f'{len(xyz)} {len(ordered)}\n'+' '.join(str(v) for p in xyz for v in p)+'\n'+' '.join(str(v) for f in ordered for v in f)+'\n'
        out=list(map(int,subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True).stdout.split()))
        assert len(out)==4*len(ordered)
        records.append(dict(label=label,positions=xyz,faces=ordered,expected_neighbors=[[out[4*i+j]-1 if out[4*i+j] else None for j in range(4)] for i in range(len(ordered))]))
a.output.write_text(json.dumps(dict(verified=False,description='Unchanged starter neighbor routines on original mixed active surfaces, both shell sides, and junctions. Initialization does not replace erosion-time updates.',model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),source_sha256=hashes,block_sha256=[hashlib.sha256(b.encode()).hexdigest() for b in blocks],records=records),indent=2)+'\n')
print(f'Retained {len(records)} mixed surface adjacency configurations')
