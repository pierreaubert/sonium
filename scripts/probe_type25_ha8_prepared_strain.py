"""Compile unchanged S8ZDERIM3 with source-prepared centroid and Gauss inputs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess

from probe_type25_ha8_operator import COMMIT, SOURCE, NODES


def probe(vendor, scratch, output):
    scratch.mkdir(parents=True,exist_ok=False)
    raw=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{SOURCE}'])
    source='\n'.join(line for line in raw.decode().splitlines() if not line.startswith('Copyright>'))+'\n'
    replacements={
        'implicit_f.inc':'      IMPLICIT DOUBLE PRECISION (A-H,O-Z)\n      PARAMETER (ZERO=0D0,ONE=1D0,TWO=2D0,\n     . THIRD=1D0/3D0,HUNDRED28=128D0)',
        'comlock.inc':'','mvsiz_p.inc':'      INTEGER MVSIZ\n      PARAMETER (MVSIZ=1)',
        'scr17_c.inc':'      INTEGER IDTS6\n      PARAMETER (IDTS6=0)',
        'impl1_c.inc':'      INTEGER IMPL_S\n      PARAMETER (IMPL_S=0)',
    }
    for include,replacement in replacements.items():
        source,count=re.subn(r'^#include\s+"'+re.escape(include)+'"',lambda _:replacement,source,flags=re.M)
        assert count==1,include
    source=source.replace('my_real','DOUBLE PRECISION')
    (scratch/'routine.f').write_text(source)
    signature=source[source.index('      SUBROUTINE S8ZDERIM3('):source.index('C---',source.index('      SUBROUTINE S8ZDERIM3('))]
    names=re.findall(r'\b[A-Z][A-Z0-9]*\b',''.join(line[6:] for line in signature.splitlines()))[2:]
    integers={'NGL','IDEG','ICP','NEL','MTN','ISMSTR','JHBE'}
    real=[n for n in names if n not in integers]
    assert len(names)==len(set(names))
    base=Path('crates/sonium-qa/decks/type25_original/hexa8')
    center_path=base/'ha8_centroid_reference.json';gauss_path=base/'ha8_gauss_geometry_reference.json'
    centers={r['case']:r for r in json.loads(center_path.read_text())['records']}
    records=[];input_rows=[];input_keys=None
    for gauss in json.loads(gauss_path.read_text())['records']:
        center=centers[gauss['case']];x=center['coordinates'];h=[];columns=[]
        for d in range(3):
            a=x[6][d]-x[0][d];b=x[7][d]-x[1][d];c=x[4][d]-x[2][d];e=x[5][d]-x[3][d]
            columns.append([(a+e)-(b+c),a+b-c-e,(a+e)+(b+c)])
        for m in range(4):
            signs=[[s*t,r*t,r*s,r*s*t][m] for r,s,t in NODES]
            values=[]
            for d in range(3):
                value=signs[0]*x[0][d]
                for n in range(1,8):value+=signs[n]*x[n][d]
                values.append(value)
            h.append(values)
        for nu in [0.,.15,.49,.5]:
            values={}
            def setv(name,value,column=1):values[f'{name}(1,{column})']=value
            for name,value in [('OFFG',1.),('NU',nu),('KSI',gauss['natural'][0]),('ETA',gauss['natural'][1]),
                               ('ZETA',gauss['natural'][2]),('WI',1.),('VOLDP',gauss['volume']),('SMAX',1.),('DELTAX',1e30)]:setv(name,value)
            for n,gradient in enumerate(center['gradients_first_four'],1):
                for d,axis in enumerate('XYZ'):setv(f'P{axis}C{n}',gradient[d])
                for m in range(4):setv(f'PX{n}H{m+1}',gradient[0]*h[m][0]+gradient[1]*h[m][1]+gradient[2]*h[m][2])
            for d,axis in enumerate('XYZ'):
                for m in range(4):setv('H'+axis,h[m][d],m+1)
                for j in range(3):
                    setv(f'CJ{3*j+d+1}',columns[d][j])
                    setv(f'JACI{3*d+j+1}',gauss['scaled_inverse'][d][j])
            keys=list(values)
            assert all(k.split('(')[0] in real for k in keys)
            if input_keys is None:input_keys=keys
            assert keys==input_keys
            input_rows.append(' '.join(f'{values[k]:.17e}'.replace('e','D') for k in keys)+'\n')
            records.append(dict(case=gauss['case'],coordinates=x,natural=gauss['natural'],point=gauss['point'],poisson=nu,volume=gauss['volume']))
    fields=[prefix+str(n) for prefix in ['PX','PY','PZ','PXY','PYX','PXZ','PZX','PYZ','PZY','BXY','BXZ','BYX','BYZ','BZX','BZY'] for n in range(1,9)]
    lines=['program oracle','implicit none','integer :: NGL(1),IDEG(1),ICP,NEL,MTN,ISMSTR,JHBE,ios']
    lines += [f'real(8) :: {name}(1,4)' for name in real]
    lines += ['do']+[f'{name}=0D0' for name in real]
    lines += ['read(*,*,iostat=ios) &\n'+', &\n'.join(input_keys),'if(ios/=0) exit',
              'NGL=1;IDEG=0;ICP=2;NEL=1;MTN=2;ISMSTR=2;JHBE=14',
              'call S8ZDERIM3( &\n'+', &\n'.join(names)+')',
              "write(*,'(*(ES26.17E3,1X))') &\n"+', &\n'.join(f'{name}(1,1)' for name in fields),'enddo','end program']
    program='\n'.join(lines)+'\n';(scratch/'wrapper.f90').write_text(program)
    executable=scratch/'probe'
    subprocess.run(['gfortran','-O0','-ffixed-line-length-none','-ffree-line-length-none','-fcheck=all',
                    str(scratch/'routine.f'),str(scratch/'wrapper.f90'),'-o',str(executable)],check=True)
    data=''.join(input_rows);(scratch/'input.txt').write_text(data)
    stdout=subprocess.check_output([str(executable)],input=data,text=True);(scratch/'output.txt').write_text(stdout)
    rows=stdout.splitlines();assert len(rows)==len(records)
    for row,line in zip(records,rows):
        values=list(map(float,line.split()));assert len(values)==len(fields)
        row['derivatives']=dict(zip(fields,values))
    result=dict(verified=False,full_case_qualified=False,
                scope='Full original active ICP2/JHBE14 derivative coefficients on source-prepared positive geometry; nu0/.15/.49/.5; no transient qualification',
                source_commit=COMMIT,source_file=SOURCE,source_sha256=hashlib.sha256(raw).hexdigest(),
                centroid_fixture_sha256=hashlib.sha256(center_path.read_bytes()).hexdigest(),
                gauss_fixture_sha256=hashlib.sha256(gauss_path.read_bytes()).hexdigest(),
                wrapper_sha256=hashlib.sha256(program.encode()).hexdigest(),
                executable_sha256=hashlib.sha256(executable.read_bytes()).hexdigest(),records=records)
    encoded=(json.dumps(result,indent=2)+'\n').encode()
    output.write_bytes(gzip.compress(encoded,mtime=0) if output.suffix=='.gz' else encoded)
    print(f'{len(records)} compiled source-prepared derivative controls retained')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','scratch','output']:parser.add_argument(name,type=Path)
    args=parser.parse_args();probe(args.vendor,args.scratch,args.output)
