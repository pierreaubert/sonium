"""Check original active HA8 viscosity lengths with compiled source geometry."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

from probe_type25_ha8_operator import COMMIT, NODES, jacobian

GEOMETRY='engine/source/elements/solid/solide8z/s8zderic3.F'
DERIVATIVE='engine/source/elements/solid/solide8z/s8zderim3.F'


def probe(vendor,model,scratch,output):
    scratch.mkdir(parents=True,exist_ok=False)
    caller=subprocess.check_output(['git','-C',str(vendor),'show',
        f'{COMMIT}:engine/source/elements/solid/solide8z/s8zforc3.F'])
    assert b'DO IR=1,NPTR\n       DO IS=1,NPTS\n        DO IT=1,NPTT' in caller
    assert b'IP = IR + ( (IS-1) + (IT-1)*NPTS )*NPTR' in caller
    (scratch/'original_s8zforc3.F').write_bytes(caller)
    raw=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{GEOMETRY}'])
    source='\n'.join(x for x in raw.decode().splitlines() if not x.startswith('Copyright>'))+'\n'
    replacements={'implicit_f.inc':'      IMPLICIT DOUBLE PRECISION (A-H,O-Z)\n'
                  '      PARAMETER (ZERO=0D0,ONE=1D0,TWO=2D0,ONE_OVER_64=1D0/64D0)',
                  'comlock.inc':'','mvsiz_p.inc':'      INTEGER MVSIZ\n      PARAMETER (MVSIZ=1)',
                  'vectorize.inc':''}
    for name,value in replacements.items():
        source,n=re.subn(r'^#include\s+"'+re.escape(name)+'"',lambda _:value,source,flags=re.M)
        assert n==(2 if name=='vectorize.inc' else 1),name
    source=source.replace('my_real','DOUBLE PRECISION')
    (scratch/'geometry.f').write_text(source)
    first=source.index('      SUBROUTINE S8ZDERIC3(')
    signature=source[first:source.index('C---',first)]
    names=re.findall(r'\b[A-Z][A-Z0-9_]*\b',''.join(x[6:]for x in signature.splitlines()))[2:]
    integers={'NGL','NEL','ISMSTR','JLAG'}
    assert names[-1]=='JLAG' and len(names)==len(set(names))
    derivative=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{DERIVATIVE}'])
    text=derivative.decode();first=text.index('      IF (IDTS6==0) THEN')
    block=text[text.index('       DO I=1,NEL',first):text.index('       ENDDO',first)+len('       ENDDO')]
    assert 'HUNDRED28*VOL(I)*SMAX(I)/WI' in block
    # Valid positive geometries take the unchanged no-inversion branch.
    stubs='''module message_mod
integer,parameter :: ANINFO=0
contains
subroutine ANCMSG(MSGID,ANMODE,I1)
integer :: MSGID,ANMODE,I1
error stop 'unexpected source geometry message'
end subroutine
end module
subroutine ARRET(code)
integer :: code
error stop 'unexpected source abort'
end subroutine
subroutine SCHKJABT3(OFF,DET,NGL,OFFG,NNEGA,INDEX,NEL,ISMSTR,JLAG)
implicit none
integer :: NGL(*),NNEGA,INDEX(*),NEL,ISMSTR,JLAG
real(8) :: OFF(*),DET(*),OFFG(*)
if(NEL/=1.or.ISMSTR/=2.or.JLAG/=1)error stop 'unsupported geometry branch'
if(DET(1)<=0.or.OFF(1)/=1.or.OFFG(1)/=1)error stop 'unsupported inactive/inverted branch'
NNEGA=0
end subroutine
'''
    (scratch/'stubs.f90').write_text(stubs)
    d=json.loads(model.read_text());cases=[]
    for e in d['elements']:
        if e['kind']=='BRICK':cases.append((f"original_{e['id']}",[d['nodes'][str(n)]for n in e['nodes']]))
    warped=[[2*r+.1*s*t,3*s+.2*r*t,4*t+.3*r*s]for r,s,t in NODES]
    cases += [('cube',[list(x)for x in NODES]),('box',[[2*r,3*s,4*t]for r,s,t in NODES]),('warped',warped),('tapered',[[r,(1-.2*r)*s,t]for r,s,t in NODES])]
    c,s=math.cos(.37),math.sin(.37)
    cases.append(('rotated_warped',[[c*x-s*y+4,s*x+c*y-3,z+7]for x,y,z in warped]))
    lines=['program oracle','implicit none','integer :: I,J,K',
           'integer,parameter :: VISIT(8)=[1,5,3,7,2,6,4,8]',
           'real(8),parameter :: HUNDRED28=128D0',
           'real(8) :: VOL(1),DELTAX(1),WI,VOLS(8),LENGTHS(8)']
    lines += [f'integer :: {n}'+('(1)' if n=='NGL' else '')for n in sorted(integers)]
    lines += [f'real(8) :: {n}'+('(1)' if n=='SMAX' else '(1,21)')for n in names if n not in integers]
    records=[]
    for label,coords in cases:
        volumes=[jacobian(coords,[r,s,t])[1]for t in (-1/math.sqrt(3),1/math.sqrt(3))
                 for s in (-1/math.sqrt(3),1/math.sqrt(3))for r in (-1/math.sqrt(3),1/math.sqrt(3))]
        assert all(v>0 and math.isfinite(v)for v in volumes)
        lines += [f'{n}=0'for n in names]+['NEL=1','NGL=1','ISMSTR=2','JLAG=1','OFF=1','OFFG=1','DELTAX=1D30','WI=1']
        for node,p in enumerate(coords,1):
            for axis,value in zip('XYZ',p):lines.append(f'{axis}{node}(1,1)={value:.17e}'.replace('e','D'))
        lines.append('call S8ZDERIC3( &\n'+', &\n'.join(names)+')')
        for i,v in enumerate(volumes,1):lines.append(f'VOLS({i})={v:.17e}'.replace('e','D'))
        lines += ['do K=1,8','J=VISIT(K)','VOL(1)=VOLS(J)']+[x[6:] for x in block.splitlines()]+['LENGTHS(J)=DELTAX(1)','enddo',
                  "write(*,'(*(ES26.17E3,1X))') DET(1,1),SMAX(1),LENGTHS"]
        records.append(dict(case=label,coordinates=coords,point_volumes=volumes))
    lines.append('end program');wrapper=scratch/'wrapper.f90';wrapper.write_text('\n'.join(lines)+'\n')
    exe=scratch/'oracle'
    subprocess.run(['gfortran','-O0','-ffixed-line-length-none','-ffree-line-length-none','-fcheck=all',
                    '-J',str(scratch),str(scratch/'stubs.f90'),str(scratch/'geometry.f'),str(wrapper),'-o',str(exe)],check=True)
    rows=subprocess.check_output([str(exe)],text=True).splitlines();assert len(rows)==len(records)
    for record,line in zip(records,rows):
        values=list(map(float,line.split()));assert len(values)==10 and all(math.isfinite(v) and v>0 for v in values)
        record.update(centroid_volume=values[0],inverse_maximum_surface=values[1],viscosity_lengths=values[2:])
    output.write_text(json.dumps(dict(verified=False,stage='compiled original active HA8 viscosity geometry component',
        source_commit=COMMIT,geometry_source=GEOMETRY,geometry_sha256=hashlib.sha256(raw).hexdigest(),
        derivative_source=DERIVATIVE,derivative_sha256=hashlib.sha256(derivative).hexdigest(),
        unchanged_length_block_sha256=hashlib.sha256(block.encode()).hexdigest(),
        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),wrapper_sha256=hashlib.sha256(wrapper.read_bytes()).hexdigest(),
        stubs_sha256=hashlib.sha256(stubs.encode()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
        caller_sha256=hashlib.sha256(caller).hexdigest(),
        point_visit_order=[0,4,2,6,1,5,3,7],records=records),indent=2)+'\n')
    print(f'{len(records)} complete source geometry/length records retained')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','model','scratch','output']:parser.add_argument(name,type=Path)
    args=parser.parse_args();probe(args.vendor,args.model,args.scratch,args.output)
