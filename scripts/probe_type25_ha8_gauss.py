"""Compile original positive-Jacobian centroid/mode/Gauss geometry arithmetic."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from probe_type25_ha8_operator import COMMIT


def probe(vendor, scratch, output):
    scratch.mkdir(parents=True,exist_ok=False)
    paths=['engine/source/elements/solid/solide8z/s8zderic3.F',
           'engine/source/elements/solid/solide8z/s8zderipr3.F']
    raw=[subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{p}']) for p in paths]
    for path,data in zip(paths,raw):(scratch/Path(path).name).write_bytes(data)
    center=raw[0].decode();gauss=raw[1].decode()
    start=center.index('      DO I=1,NEL\n        X17=')
    columns=center[start:center.index('C     JACOBIAN',start)]
    # Keep centroid outputs separate from Gauss-local JAC1..9 variables.
    columns=re.sub(r'\bJAC([1-9])\(',r'CJ\1(',columns)
    modes=re.findall(r'^ +H[XYZ]\(I,[1-4]\)=.*$',center,re.M)
    assert len(modes)==12
    modes='      DO I=1,NEL\n'+'\n'.join(modes)+'\n      ENDDO\n'
    start=gauss.index('      DO I=1,NEL\n       JAC1(I)=CJ1')
    first=gauss[start:gauss.index('      ICOR = 0',start)]
    start=gauss.index('      DO I=1,NEL\n       DETT=ONE_OVER_512/DET(I)')
    second=gauss[start:gauss.index('      RETURN',start)]
    body=columns+modes+first+second
    assert '#include' not in body
    arrays=set(re.findall(r'\b([A-Z][A-Z0-9_]*)\(I(?:\)|,)',body))
    scalars=set(re.findall(r'^\s*([A-Z][A-Z0-9_]*)\s*=',body,re.M))-arrays
    inputs=[f'{axis}{n}' for axis in 'XYZ' for n in range(1,9)]
    arrays.update(inputs)
    program='      PROGRAM ORACLE\n      IMPLICIT NONE\n      INTEGER I,NEL,IOS\n'
    program+='      REAL*8,PARAMETER::ONE_OVER_512=.001953125D0\n      REAL*8 KSI,ETA,ZETA,WI\n'
    program+=''.join(f'      REAL*8 {n}(1,4)\n' if n in ['HX','HY','HZ'] else f'      REAL*8 {n}(1)\n' for n in sorted(arrays))
    program+=''.join(f'      REAL*8 {n}\n' for n in sorted(scalars))
    program+='      NEL=1\n      WI=1D0\n      DO\n      READ(*,*,IOSTAT=IOS) '+','.join(inputs+['KSI','ETA','ZETA'])+'\n'
    program+='      IF(IOS/=0) EXIT\n'+body
    fields=['VOLDP(1)']+[f'JACI{i}(1)' for i in range(1,10)]
    program+="      IF(VOLDP(1)<=0D0) STOP 1\n      WRITE(*,'(*(ES26.17E3,1X))') "+','.join(fields)+'\n      ENDDO\n      END\n'
    (scratch/'probe.f').write_text(program)
    executable=scratch/'probe'
    subprocess.run(['gfortran','-O0','-ffixed-line-length-none','-fcheck=all',str(scratch/'probe.f'),'-o',str(executable)],check=True)
    input_path=Path('crates/sonium-qa/decks/type25_original/hexa8/ha8_centroid_reference.json')
    records=[]
    for case in json.loads(input_path.read_text())['records']:
        for point in range(8):
            natural=[.577350269189625 if point&(1<<d) else -.577350269189625 for d in range(3)]
            records.append(dict(case=case['case'],coordinates=case['coordinates'],point=point,natural=natural))
    data=''.join(' '.join(f'{v:.17e}'.replace('e','D') for v in
                         [r['coordinates'][n][d] for d in range(3) for n in range(8)]+r['natural'])+'\n' for r in records)
    (scratch/'input.txt').write_text(data)
    stdout=subprocess.check_output([str(executable)],input=data,text=True)
    (scratch/'output.txt').write_text(stdout)
    rows=stdout.splitlines();assert len(rows)==len(records)
    for record,line in zip(records,rows):
        values=list(map(float,line.split()));assert len(values)==10
        record['volume']=values[0]
        record['scaled_inverse']=[values[1+3*i:4+3*i] for i in range(3)]
    result=dict(verified=False,full_case_qualified=False,
                scope='Original centroid columns/modes and positive Gauss Jacobian/inverse only; unit weights; no full transient qualification',
                source_commit=COMMIT,source_sha256={p:hashlib.sha256(v).hexdigest() for p,v in zip(paths,raw)},
                block_sha256=hashlib.sha256(body.encode()).hexdigest(),
                wrapper_sha256=hashlib.sha256(program.encode()).hexdigest(),
                executable_sha256=hashlib.sha256(executable.read_bytes()).hexdigest(),
                centroid_fixture_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),records=records)
    output.write_text(json.dumps(result,indent=2)+'\n');print(f'{len(records)} compiled source Gauss controls retained')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','scratch','output']:parser.add_argument(name,type=Path)
    args=parser.parse_args();probe(args.vendor,args.scratch,args.output)
