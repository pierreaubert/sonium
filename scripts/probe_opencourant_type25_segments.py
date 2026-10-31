"""Compile I25SURFI filtering and SH2SURF25 expansion with source MY_ORDERS."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path);p.add_argument('model',type=Path);p.add_argument('output',type=Path)
a=p.parse_args()
source=a.vendor/'starter/source/interfaces/inter3d1/i25surfi.F';s=source.read_text()
canonical=s[s.index('      DO I=1,NRTM\n        IF(IRECTMP(5,I)'):s.index('      IF(IALLO==1)THEN',s.index('c     Filtre'))]
filter_block=s[s.index('        NRTM=1 ! recompute'):s.index('       ENDIF\n\n          NEDGEP',s.index('        NRTM=1 ! recompute'))]
expand=s[s.index('C------add asymmetric shell segs'):s.index('C------------------------------------------------------------',s.index('C------add asymmetric shell segs'))]
program='''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER I,J,K,L,IJ,IMIN,MODE,NRTM,NRTMP,NRTM0,NR,IT,I1,I2
      INTEGER IDEB,IMBIN,WORK(70000)
      INTEGER,ALLOCATABLE :: IRECTMP(:,:),IRECTMP_SAV(:,:),INDEX(:)
      INTEGER,ALLOCATABLE :: IRECT(:,:),MSEGTYP(:),MBINFLG(:),ETYP(:)
      READ(*,*)NRTM
      NRTMP=NRTM
      ALLOCATE(IRECTMP(6,NRTM),IRECTMP_SAV(6,NRTM),INDEX(2*NRTM),
     . IRECT(4,2*NRTM),MSEGTYP(2*NRTM),MBINFLG(2*NRTM),ETYP(NRTM))
      READ(*,*)IRECTMP
      IRECTMP_SAV=IRECTMP
'''+canonical+'''      IDEB=1;I1=INDEX(1);IMBIN=1
'''+filter_block+'''      NRTM0=NRTM
'''+expand+'''      DO I=1,NR
        WRITE(*,*)IRECT(:,I),MSEGTYP(I),MBINFLG(I)
      ENDDO
      END
'''
model=json.loads(a.model.read_text())
solid=[];shell=[]
for e in model['elements']:
    if e['kind']=='TETRA4':
        n=e['positive_orientation_nodes']
        for slots in [[0,2,1],[0,1,3],[1,2,3],[2,0,3]]:
            f=[n[i] for i in slots];solid.append(f+[f[2],1,1])
    elif e['kind']=='SHELL':shell.append(e['nodes']+[3,2])
cases=[('original_explicit_solid_records',solid),('original_explicit_cross_records',solid+shell),
 ('solid_orientation_membership',[[3,1,2,2,1,2],[2,3,1,1,1,1],[3,1,2,2,1,1]]),
 ('solid_type_distinction',[[4,2,3,1,0,1],[1,2,3,4,1,2]]),
 ('oriented_shell_duplicates',[[4,2,3,1,3,2],[4,2,3,1,3,1],[2,4,1,3,3,2]]),
 ('triangle_shell',[[3,1,2,2,7,1],[3,1,2,2,7,2]]),
 ('exact_stable_ties',[[3,1,2,2,1,1],[2,3,1,1,1,1]]),
 ('exact_stable_ties_reverse',[[2,3,1,1,1,1],[3,1,2,2,1,1]]),
 ('large_node_indices',[[2147483647,65536,1,1,1,1],[65535,65536,2,2,1,2]])]
sort=a.vendor/'common_source/tools/sort/my_orders.c';records=[]
with tempfile.TemporaryDirectory(prefix='type25-segments-') as tmp:
    root=Path(tmp);(root/'probe.f').write_text(program)
    subprocess.run(['cc','-c',str(sort),'-o',str(root/'sort.o')],check=True)
    subprocess.run(['gfortran','-fcheck=bounds','-ffixed-line-length-none',str(root/'probe.f'),str(root/'sort.o'),'-o',str(root/'probe')],check=True)
    for label,segments in cases:
        data=str(len(segments))+'\n'+'\n'.join(' '.join(map(str,row)) for row in segments)+'\n'
        out=subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True)
        expected=[list(map(int,line.split())) for line in out.stdout.splitlines()]
        records.append(dict(label=label,segments=segments,expected=expected))
a.output.write_text(json.dumps(dict(verified=False,description='Source segment preparation on explicit classified records; original node numbering and upstream face orientation remain uncertified.',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),sort_sha256=hashlib.sha256(sort.read_bytes()).hexdigest(),block_sha256=[hashlib.sha256(b.encode()).hexdigest() for b in [canonical,filter_block,expand]],records=records),indent=2)+'\n')
print([(r['label'],len(r['expected'])) for r in records])
