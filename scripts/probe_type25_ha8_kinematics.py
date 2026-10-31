"""Compile pinned S8ZDEFO3 to check HA8 strain and assumed-volume updates."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from probe_type25_ha8_operator import COMMIT


def probe(vendor,scratch,derivatives,output):
    scratch.mkdir(parents=True,exist_ok=False)
    path='engine/source/elements/solid/solide8z/s8zdefo3.F'
    raw=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{path}'])
    source='\n'.join(line for line in raw.decode().splitlines() if not line.startswith('Copyright>'))+'\n'
    replacements={
        'implicit_f.inc':'      IMPLICIT DOUBLE PRECISION (A-H,O-Z)\n'
                         '      PARAMETER (ZERO=0D0,ONE=1D0,TWO=2D0,\n'
                         '     . HALF=.5D0,EM20=1D-20)',
        'comlock.inc':'',
        'mvsiz_p.inc':'      INTEGER MVSIZ\n      PARAMETER (MVSIZ=1)',
        'com08_c.inc':'      DOUBLE PRECISION DT1\n      COMMON /QADT/ DT1',
        'impl1_c.inc':'      INTEGER ISMDISP\n      PARAMETER (ISMDISP=0)',
        'scr05_c.inc':'      INTEGER ISCAU,IRESP\n      PARAMETER (ISCAU=0,IRESP=1)',
    }
    for inc,replacement in replacements.items():
        source,count=re.subn(r'^#include\s+"'+re.escape(inc)+'"',lambda _:replacement,source,flags=re.M)
        assert count==1
    source=source.replace('my_real','DOUBLE PRECISION')
    (scratch/'routine.f').write_text(source)
    start=source.index('      SUBROUTINE S8ZDEFO3(')
    signature=source[start:source.index('\nC ',start)]
    names=re.findall(r'\b[A-Z][A-Z0-9]*\b',''.join(line[6:] for line in signature.splitlines()))[2:]
    assert names[0]=='PXC1' and names[-1]=='JCVT' and len(names)==len(set(names))
    integers={'ICP','ICR','ICS','ICT','NGL','IDEG','NEL','ISMSTR','JCVT'}
    real=[n for n in names if n not in integers]
    lines=['program oracle','implicit none','real(8) :: DT1','common /QADT/ DT1',
           'integer :: ICP,ICR,ICS,ICT,NGL(1),IDEG(1),NEL,ISMSTR,JCVT']
    lines += [f'real(8) :: {n}(1)' for n in real]
    records=[]
    fixture=json.loads(derivatives.read_text())
    for input_index,record in enumerate(fixture['records']):
        for activity in (1.,.4):
            velocity=[[math.sin(3*n+i+.3) for i in range(3)] for n in range(8)]
            values={name:0. for name in real}
            values.update(record['derivatives'])
            values.update(DTI=1/.03,VOLO=record['volume'],VOL0DP=record['volume'],EINT=2.,OFF=activity,OFFS=activity)
            for n,v in enumerate(velocity):
                for i,axis in enumerate('XYZ'):values[f'V{axis}{n+1}']=v[i]
            lines += ['DT1=.03D0','ICP=2','ICR=0','ICS=0','ICT=0','NGL=1','IDEG=0','NEL=1','ISMSTR=2','JCVT=2']
            for name in real:lines.append(f'{name}(1)={values[name]:.17e}'.replace('e','D'))
            lines.append('call S8ZDEFO3( &\n'+', &\n'.join(names)+')')
            fields=['DXX','DYY','DZZ','D4','D5','D6','DSV','VOLO','EINT','VOL0DP']
            lines.append("write(*,'(*(ES26.17E3,1X))') &\n"+', &\n'.join(f'{n}(1)' for n in fields))
            records.append({'operator_index':input_index,'velocity':velocity,'dt':.03,'activity':activity})
    lines.append('end program')
    wrapper=scratch/'wrapper.f90';wrapper.write_text('\n'.join(lines)+'\n')
    exe=scratch/'oracle'
    subprocess.run(['gfortran','-O0','-ffixed-line-length-none','-ffree-line-length-none','-fcheck=all',
                    str(scratch/'routine.f'),str(wrapper),'-o',str(exe)],check=True)
    rows=subprocess.check_output([str(exe)],text=True).splitlines()
    assert len(rows)==len(records)
    for record,line in zip(records,rows):
        v=list(map(float,line.split()));assert len(v)==10 and all(map(math.isfinite,v))
        record['strain_increment']=[x*record['dt'] for x in v[:6]]
        record['assumed_volume_increment']=v[6]
        record['updated_volume']=v[7];record['updated_specific_energy']=v[8];record['updated_response_volume']=v[9]
    output.write_text(json.dumps({'verified':False,'stage':'compiled HA8 local kinematics oracle, not transient parity',
        'source_commit':COMMIT,'source_file':path,'source_sha256':hashlib.sha256(raw).hexdigest(),
        'operator_fixture_sha256':hashlib.sha256(derivatives.read_bytes()).hexdigest(),
        'wrapper_sha256':hashlib.sha256(wrapper.read_bytes()).hexdigest(),
        'executable_sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),
        'compiler':subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        'records':records},indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','scratch','derivatives','output']:p.add_argument(name,type=Path)
    a=p.parse_args();probe(a.vendor,a.scratch,a.derivatives,a.output)
