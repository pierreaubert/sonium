"""Compile original PARITH/ON contact-force sorting and accumulation bodies."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess

from probe_type25_ha8_operator import COMMIT


def probe(vendor, scratch, output):
    scratch.mkdir(parents=True, exist_ok=True)
    paths = ['engine/source/assembly/asspar4.F', 'engine/source/assembly/ass2sort.F',
             'common_source/tools/sort/cppsort.cpp']
    sources = {}
    for path in paths:
        raw = subprocess.check_output(['git', '-C', str(vendor), 'show', f'{COMMIT}:{path}'])
        sources[path] = raw
        (scratch / Path(path).name).write_bytes(raw)
    assembly = sources[paths[0]].decode()
    start = assembly.index('                  DO 500 K=JJ1,JJ2-1')
    small_sort = assembly[start:assembly.index('  500             CONTINUE', start) + len('  500             CONTINUE')]
    start = assembly.index('IF(GLOB_THERM%INTHEAT == 0 ) THEN', start)
    reduction = re.search(r'^ +DO K=JJ1,JJ2\n.*?^ +ENDDO', assembly[start:], re.M | re.S).group()
    assert 'NODES%A(3,N)' in reduction and 'NODES%STIFN(N)' in reduction
    large = sources[paths[1]].decode()
    start = large.index('      DO L = 1, NFSK')
    large_sort = large[start:large.index('      RETURN', start)]
    routine = '''      SUBROUTINE REDUCE(NC,FSKYI,INITIAL,RESULT)
      IMPLICIT NONE
      INTEGER NC,K,KK,L,JJ1,JJ2,N,NFSKYI,LSKYI
      PARAMETER (NFSKYI=4,LSKYI=128)
      TYPE NODE_ARRAYS
      REAL(8) A(3,1),STIFN(1)
      END TYPE
      TYPE(NODE_ARRAYS) NODES
      REAL(8) FSKYI(LSKYI,NFSKYI),INITIAL(3),RESULT(3)
      REAL(8) FF,FSKYT(LSKYI)
      JJ1=1
      JJ2=NC
      N=1
      NODES%A(:,1)=INITIAL
      NODES%STIFN=0D0
      IF(NC<20) THEN
''' + small_sort + '''
      ELSE
      CALL ASS2SORT(FSKYI,JJ1,JJ2,FSKYT,NFSKYI)
      ENDIF
''' + reduction + '''
      RESULT=NODES%A(:,1)
      END
      SUBROUTINE ASS2SORT(FSKYI,JJ1,JJ2,FSKYT,NFSK)
      IMPLICIT NONE
      INTEGER JJ1,JJ2,NFSK,K,L,LSKYI
      PARAMETER (LSKYI=128)
      REAL(8) FSKYI(LSKYI,NFSK),FSKYT(*)
''' + large_sort + '\n      END\n'
    (scratch/'routine.f').write_text(routine)
    (scratch/'wrapper.f90').write_text('''program oracle
implicit none
integer :: n, i, ios
real(8) :: contributions(128,4), initial(3), result(3)
do
 read(*,*,iostat=ios) n, initial
 if(ios /= 0) exit
 contributions=0d0
 do i=1,n
  read(*,*) contributions(i,1:3)
 enddo
 call reduce(n,contributions,initial,result)
 write(*,'(*(ES26.17E3,1X))') result
enddo
end program
''')
    subprocess.run(['g++', '-O0', '-DMYREAL8', '-c', str(scratch/'cppsort.cpp'),
                    '-o', str(scratch/'cppsort.o')], check=True)
    executable = scratch/'oracle'
    subprocess.run(['gfortran', '-O0', '-ffixed-line-length-none', '-fcheck=all',
                    str(scratch/'routine.f'), str(scratch/'wrapper.f90'),
                    str(scratch/'cppsort.o'), '-lstdc++', '-o', str(executable)], check=True)
    rng = random.Random(2504)
    records = []
    for count in [1, 2, 3, 4, 5, 8, 19, 20, 21, 32, 64, 100]:
        for variant in range(8):
            values = [[rng.choice([-1., 1.])*10.**rng.randint(-12, 12) for _ in range(3)]
                      for _ in range(count)]
            initial = [rng.uniform(-1., 1.) for _ in range(3)]
            if count >= 3 and variant == 0:
                values[:3] = [[1e16, 1., -1e16], [1., -1e16, 1e16], [-1e16, 1e16, 1.]]
                initial = [1., 1., 1.]
            records.append(dict(initial=initial, contributions=values))
    text = ''.join(f"{len(r['contributions'])} " + ' '.join(map(repr, r['initial'])) + '\n'
                   + ''.join(' '.join(map(repr, v))+'\n' for v in r['contributions']) for r in records)
    (scratch/'input.txt').write_text(text)
    raw = subprocess.check_output([str(executable)], input=text, text=True)
    (scratch/'output.txt').write_text(raw)
    rows = raw.splitlines()
    assert len(rows) == len(records)
    for record, row in zip(records, rows):
        record['result'] = list(map(float, row.split()))
    result = dict(verified=False, full_case_qualified=False,
                  scope='Compiled unchanged source sorting/reduction arithmetic only',
                  source_commit=COMMIT,
                  source_sha256={p: hashlib.sha256(v).hexdigest() for p,v in sources.items()},
                  routine_sha256=hashlib.sha256((scratch/'routine.f').read_bytes()).hexdigest(),
                  executable_sha256=hashlib.sha256(executable.read_bytes()).hexdigest(), records=records)
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(f'{len(records)} source contact reduction controls retained')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['vendor', 'scratch', 'output']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    probe(args.vendor, args.scratch, args.output)
