"""Probe original-model TAGOFF3N support tags, including fading solids."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor', type=Path)
p.add_argument('model', type=Path)
p.add_argument('output', type=Path)
a = p.parse_args()
source = a.vendor/'engine/source/interfaces/interf/chkstfn3.F'
s = source.read_text()
s = s[s.index('      SUBROUTINE TAGOFF3N'):]
start = s.index('              IF (ABS(GBUF%OFF(I)) == ONE .OR.')
end = s.index('              ELSE', start)
solid = s[start:end]+'              ENDIF\n'
start = s.index('              IF(ABS(GBUF%OFF(I))>=ONE)', end)
end = s.index('              ELSE', start)
shell = s[start:end]+'              ENDIF\n'
# Only synchronization includes and material-buffer access are adapted.
blocks = [b.replace('#include "lockon.inc"','').replace('#include "lockoff.inc"','')
          .replace('GBUF%OFF(I)','OFF(I)') for b in [solid,shell]]
m = json.loads(a.model.read_text())
tets = [e for e in m['elements'] if e['kind'] in ['TETRA4','BRICK']]
shells = [e for e in m['elements'] if e['kind']=='SHELL']
nmax = max(map(int,m['nodes']))
program = f'''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER I,K,N,IE,NFT,IXS(9,{len(tets)}),IXQ(5,{len(shells)})
      INTEGER ITAG({nmax}),TAGEL({len(tets)+len(shells)})
      REAL*8 OFF({max(len(tets),len(shells))}),ONE,TWO
      ONE=1D0;TWO=2D0;NFT=0;ITAG=0
      DO I=1,{len(tets)}
        READ(*,*)IXS(2:9,I),OFF(I)
        IE=I
'''+blocks[0]+f'''      ENDDO
      DO I=1,{len(shells)}
        READ(*,*)IXQ(2:5,I)
        OFF(I)=1D0
        IE={len(tets)}+I
'''+blocks[1]+'''      ENDDO
      WRITE(*,*)ITAG
      END
'''
records=[]
with tempfile.TemporaryDirectory(prefix='type25-tags-') as tmp:
    root=Path(tmp);(root/'p.f').write_text(program)
    subprocess.run(['gfortran','-ffixed-line-length-none',str(root/'p.f'),'-o',str(root/'p')],check=True)
    for name in ['initial','first20_deleted','all_deleted','part1_fading','all_fading']:
        activity=[0. if name=='all_deleted' or (name=='first20_deleted' and i<20)
                  else .8 if name=='all_fading' or (name=='part1_fading' and e['part']==1)
                  else 1. for i,e in enumerate(tets)]
        # T4 repeats its last slot in an eight-node record; bricks use all
        # eight original physical nodes. Repetition does not alter support.
        lines=[' '.join(map(str,e['nodes']+[e['nodes'][-1]]*(8-len(e['nodes']))+[v])) for e,v in zip(tets,activity)]
        lines += [' '.join(map(str,e['nodes'])) for e in shells]
        tags=list(map(int,subprocess.run([str(root/'p')],input='\n'.join(lines)+'\n',text=True,capture_output=True,check=True).stdout.split()))
        secondaries=set(n for e in m['elements'] for n in e['nodes'])
        shooting=sorted(n for n in secondaries if tags[n-1]==0)
        records.append(dict(name=name,activity=activity,shooting=shooting))
a.output.write_text(json.dumps(dict(verified=False,description=__doc__,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),block_sha256=hashlib.sha256(''.join(blocks).encode()).hexdigest(),records=records),indent=2)+'\n')
print([(r['name'],len(r['shooting'])) for r in records])
