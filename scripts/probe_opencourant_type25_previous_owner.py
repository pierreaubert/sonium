"""Execute original I25DST3_1 previous-owner geometry and sliding flags."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor', type=Path)
p.add_argument('output', type=Path)
args = p.parse_args()
source = args.vendor / 'engine/source/interfaces/int25/i25dst3_1.F'
s = source.read_text()
declarations = s[s.index('      INTEGER JLT,'):s.index('C-----------------------------------------------------------------------', s.index('      INTEGER JLT,'))]
declarations = declarations.replace('my_real , INTENT(IN) ::', 'REAL*8').replace('my_real', 'REAL*8')
declarations = declarations.replace('INTEGER  , INTENT(IN)    ::', 'INTEGER')
declarations = declarations.replace('(*)', '(5)').replace('(4,*)', '(4,5)').replace('(3,2,*)', '(3,2,4)').replace('(4,NSN)', '(4,5)').replace('(2,NSN)', '(2,5)')
declarations = declarations.replace('IBOUND(4,5)', 'IBOUND(4,1)')
start = s.index('      FAR(1:JLT,1:4)')
end = s.index('      RETURN', start)
block = '\n'.join(line for line in s[start:end].splitlines() if not line.startswith('#include'))+'\n'
header = '''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER,PARAMETER::MVSIZ=1
      REAL*8,PARAMETER::ZERO=0D0,ONE=1D0,TWO=2D0,FOURTH=.25D0,
     . EM30=1D-30,EM20=1D-20,EM03=1D-3,EM04=1D-4,EP20=1D20,
     . ONEP03=1.03D0,ZEP01=.01D0
      TYPE REMOTE
        INTEGER,POINTER::P(:,:)
      END TYPE
      TYPE(REMOTE) IRTLM_FI(1)
      TYPE REMOTEREAL
        REAL*8,POINTER::P(:)
      END TYPE
      TYPE(REMOTEREAL) TIME_SFI(1)
'''
setup = '''      JLT=1;NSN=1;NIN=1;CAND_N=1;NSVG=5
      IX1=1;IX2=2;IX3=3
      SUBTRIA_N=0;IRTLM=0
      READ(*,*)IX4,ETYP(1),STIF
      READ(*,*)XX(1,1:4),YY(1,1:4),ZZ(1,1:4)
      READ(*,*)XI,YI,ZI
      READ(*,*)GAP_NM,GAPS(1),GAPMXL,DRAD,DGAPLOAD
      READ(*,*)SUBTRIA,MVOISN,IBOUND
      READ(*,*)NNX(1,1:4),NNY(1,1:4),NNZ(1,1:4)
      READ(*,*)VTX_BISECTOR
      XX(1,5)=FOURTH*SUM(XX(1,1:4))
      YY(1,5)=FOURTH*SUM(YY(1,1:4))
      ZZ(1,5)=FOURTH*SUM(ZZ(1,1:4))
      IF(IX4(1)==3)THEN
        XX(1,5)=XX(1,3)
        YY(1,5)=YY(1,3)
        ZZ(1,5)=ZZ(1,3)
      ENDIF
'''
prep_source=args.vendor/'engine/source/interfaces/int25/i25slid.F'
prep_text=prep_source.read_text()
start_p=prep_text.index('          IF(IRTLM(2,N) > 0) CYCLE')
end_p=prep_text.index('        ELSE\n          N = N - NSN',start_p)
prep=prep_text[start_p:end_p]
import re
prep=re.sub(r'FARM\(([^,]+),J\)',r'FAR(1,\1)',prep)
prep=re.sub(r'PENM\(([^,]+),J\)',r'PENT(1,\1)',prep)
header += '''      INTEGER ISLIDE(4,1),ADMSR(4,1),ITAG(4),NSLIDE,I3,I4,L,JT
'''
program = header+declarations+setup+block+'''      IT=SUBTRIA_N(1)
      IF(IT==0)THEN
        WRITE(*,*)0,0D0,0,0D0,0D0,0D0,0
      ELSE
        K=FAR(1,IT)
        IF(IX4(1)==3)K=MAXVAL(FAR(1,1:3))
        WRITE(*,*)IT,PENT(1,IT),K,DIST(1),LBP(1,IT),LCP(1,IT),IRTLM(2,1)
      ENDIF
      WRITE(*,*)FAR(1,:),PENT(1,:)
      ISLIDE=0;ADMSR(:,1)=(/11,22,33,44/)
      IF(IX4(1)==3)ADMSR(4,1)=33
      IRECT(3,1)=3;IRECT(4,1)=IX4(1)
      DO J=1,1
        N=1;L=1
'''+prep+'''      END DO
      WRITE(*,*)ISLIDE,TIME_S(1,1)
      END
'''
cases=[]
for row in json.loads((args.output.parent/'retained_reference.json').read_text())['records']:
    if not row['positive_stiffness']:
        continue
    for old in ([0] if row['triangle'] else range(4)):
        cases.append(dict(row,previous_subtriangle=old))
with tempfile.TemporaryDirectory(prefix='type25-retained-') as tmp:
    root=Path(tmp);(root/'probe.f').write_text(program)
    subprocess.run(['gfortran','-ffixed-line-length-none',str(root/'probe.f'),'-o',str(root/'probe')],check=True)
    for row in cases:
        b=row['boundary']
        data=f"{3 if row['triangle'] else 4} {int(row['shell_contact'])} {int(row['positive_stiffness'])}\n"
        data+=' '.join(str(row['vertices'][j][k]) for k in range(3) for j in range(4))+'\n'
        data+=' '.join(map(str,row['point']))+'\n'
        data+=' '.join(map(str,row['nodal_gaps']+[row[k] for k in ['secondary_gap','maximum_gap','minimum_radius','gap_increment']]))+'\n'
        data+=' '.join(map(str,[row['previous_subtriangle']+1]+[int(x) for x in b['neighbors']]+[i+1 if n is not None else 0 for i,n in enumerate(b['corners'])]))+'\n'
        data+=' '.join(str(b['normals'][i][k]) for k in range(3) for i in range(4))+'\n'
        data+=' '.join(str(v) for n in b['corners'] for normal in (n if n is not None else [[0.,0.,0.]]*2) for v in normal)+'\n'
        out=list(map(float,subprocess.run([str(root/'probe')],input=data,text=True,capture_output=True,check=True).stdout.split()))
        row.update(subtriangle=int(out[0])-1 if out[0] else None,penetration=out[1],far=int(out[2]),squared_distance=out[3],coordinates=out[4:6],requires_sliding=out[6]<0,rejection_flags=[int(x) for x in out[7:11]],penetrations=out[11:15],prepared_vertices=[int(x)-1 if x else None for x in out[15:19]],sliding_distance=out[19])
args.output.write_text(json.dumps(dict(verified=False,description=__doc__,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),prep_source_sha256=hashlib.sha256(prep_source.read_bytes()).hexdigest(),prep_block_sha256=hashlib.sha256(prep.encode()).hexdigest(),block_sha256=hashlib.sha256(block.encode()).hexdigest(),records=cases),indent=2)+'\n')
print(f'Retained {len(cases)} retained-candidate source cases')
