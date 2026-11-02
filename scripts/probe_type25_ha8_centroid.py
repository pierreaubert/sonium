"""Compile positive-Jacobian S8ZDERIC3 centroid arithmetic on original mesh states."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from probe_type25_ha8_operator import COMMIT


def probe(vendor, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    path = 'engine/source/elements/solid/solide8z/s8zderic3.F'
    raw = subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{path}'])
    (scratch/'original.F').write_bytes(raw)
    source = raw.decode()
    start = source.index('      DO I=1,NEL\n        X17=')
    first = source[start:source.index('      CALL SCHKJABT3', start)]
    start = source.index('      DO I=1,NEL\n      JAC_38_29')
    second = source[start:source.index('C mode 1',start)]
    body = first+second
    assert '#include' not in body
    arrays = set(re.findall(r'\b([A-Z][A-Z0-9_]*)\(I\)',body))
    scalars = set(re.findall(r'^\s*([A-Z][A-Z0-9_]*)\s*=',body,re.M))
    scalars -= arrays
    inputs = [f'{axis}{n}' for axis in 'XYZ' for n in range(1,9)]
    arrays.update(inputs)
    program = '      PROGRAM ORACLE\n      IMPLICIT NONE\n      INTEGER I,NEL,IOS\n'
    program += '      REAL*8,PARAMETER::ONE_OVER_64=.015625D0\n'
    program += ''.join(f'      REAL*8 {name}(1)\n' for name in sorted(arrays))
    program += ''.join(f'      REAL*8 {name}\n' for name in sorted(scalars))
    program += '      NEL=1\n      DO\n      READ(*,*,IOSTAT=IOS) '+','.join(inputs)+'\n'
    program += '      IF(IOS/=0) EXIT\n'+body
    fields = ['DET(1)']+[f'P{axis}{n}(1)' for n in range(1,5) for axis in 'XYZ']
    program += "      IF(DET(1)<=0D0) STOP 1\n      WRITE(*,'(*(ES26.17E3,1X))') "+','.join(fields)+'\n      ENDDO\n      END\n'
    (scratch/'probe.f').write_text(program)
    executable=scratch/'probe'
    subprocess.run(['gfortran','-O0','-ffixed-line-length-none','-fcheck=all',str(scratch/'probe.f'),'-o',str(executable)],check=True)
    base=Path('crates/sonium-qa/decks/type25_original/hexa8')
    model=json.loads((base/'model.json').read_text())
    initial=json.loads((base/'ha8_frame_reference.json').read_text())['records']
    records=[dict(case=r['case'],coordinates=r['coordinates']) for r in initial]
    bricks=[e for e in model['elements'] if e['kind']=='BRICK' and 408 in e['nodes']]
    for state in json.loads((base/'ha8_first_shared_edge_states.json').read_text())['states']:
        for brick in bricks:
            records.append(dict(case=f"{state['state_kind']}_{state['cycle']}_brick{brick['id']}",
                                coordinates=[[state['nodes'][str(n)][axis] for axis in ['X','Y','Z']] for n in brick['nodes']]))
    brick_ids={str(e['id']) for e in bricks}
    for row in json.loads((base/'ha8_deformed_frame_reference.json').read_text())['records']:
        if row['case'].startswith('source_cycle') and row['case'].split('_brick')[-1] in brick_ids:
            origin=row['coordinates'][7]
            coordinates=[]
            for point in row['coordinates']:
                delta=[point[d]-origin[d] for d in range(3)]
                coordinates.append([axis[0]*delta[0]+axis[1]*delta[1]+axis[2]*delta[2] for axis in row['axes']])
            records.append(dict(case='local_'+row['case'],coordinates=coordinates))
    data=''.join(' '.join(f"{r['coordinates'][n][d]:.17e}".replace('e','D') for d in range(3) for n in range(8))+'\n' for r in records)
    (scratch/'input.txt').write_text(data)
    stdout=subprocess.check_output([str(executable)],input=data,text=True)
    (scratch/'output.txt').write_text(stdout)
    rows=stdout.splitlines();assert len(rows)==len(records)
    for record,line in zip(records,rows):
        values=list(map(float,line.split()));assert len(values)==13
        record['volume']=values[0]
        record['gradients_first_four']=[values[1+3*i:4+3*i] for i in range(4)]
    result=dict(verified=False,full_case_qualified=False,
                scope='Unchanged original centroid arithmetic only, positive-Jacobian active branch; not a transient or physical-work qualification',
                source_commit=COMMIT,source_file=path,source_sha256=hashlib.sha256(raw).hexdigest(),
                block_sha256=hashlib.sha256(body.encode()).hexdigest(),
                wrapper_sha256=hashlib.sha256(program.encode()).hexdigest(),
                executable_sha256=hashlib.sha256(executable.read_bytes()).hexdigest(),records=records)
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(f'{len(records)} compiled source centroid controls retained')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','scratch','output']:parser.add_argument(name,type=Path)
    args=parser.parse_args();probe(args.vendor,args.scratch,args.output)
