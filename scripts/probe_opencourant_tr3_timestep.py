"""Compile the observed active legacy-TR3 C3DT3 timestep and stiffness branch."""
import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path
import subprocess

from probe_opencourant_fabric_reference import COMMIT
from probe_opencourant_qbat_velocity import constant_provenance


def probe(vendor, build_root, scratch, output):
    scratch.mkdir(parents=True,exist_ok=False)
    path='engine/source/elements/sh3n/coque3n/c3dt3.F'
    raw=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{path}']);text=raw.decode()
    const_path='common_source/modules/constant_mod.F'
    constants=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{const_path}'])
    provenance=constant_provenance(constants,(build_root/const_path).read_bytes())
    def loop(anchor):
        a=text.index(anchor)
        end=re.search(r'(?m)^      END *DO[^\n]*\n',text[a:])
        if end is None:raise ValueError('Missing source loop terminator')
        return text[a:a+end.end()]
    damping=loop('      DO I=JFT,JLT\n        VISCMX(I) = SQRT')
    a=text.index('        F_OSET(JFT:JLT)= ONE',text.index('      ELSE ! NODADT=0'))
    b=text.index('        IF (MTN == 42',a)
    offset=text[a:b]
    timestep=loop('      DO I=JFT,JLT\n        DT(I)=DTFAC1(7)')
    stiffness=loop('      DO I=JFT,JLT\n         STI(I) = AREA(I)')
    # Actual original controls: active/OFFG2, NODADT0, IDTMINS0, IDTMIN7=2,
    # DTMIN7=0, G_DT1, JSMS0, MTN19, IGTYP9, ZOFFSET0, ALPE1, SHF0.
    wrapper='''      PROGRAM TR3_TIMESTEP
      USE CONSTANT_MOD, ONLY: ONE,HALF,ZEP81,ZERO
      IMPLICIT NONE
      INTEGER I,STATUS,JFT,JLT,IGTYP
      PARAMETER(JFT=1,JLT=1,IGTYP=9)
      DOUBLE PRECISION VISCMX(1),ALDT(1),ALPE(1),F_OSET(1),F_DTE(1),
     . ZOFFSET(1),THK0(1),DT(1),DTFAC1(7),SSP(1),STI(1),STIR(1),
     . AREA(1),A1(1),OFF(1)
      ALPE=ONE
      ZOFFSET=ZERO
      OFF=ONE
      DO
      READ(*,*,IOSTAT=STATUS)ALDT,AREA,THK0,VISCMX,SSP,A1,DTFAC1(7)
      IF(STATUS<0)EXIT
      IF(STATUS/=0)STOP 1
      F_DTE=ONE
'''+damping+offset+timestep+stiffness+'''      WRITE(*,'(*(ES26.17E3,1X))')VISCMX,ALDT,DT,STI,STIR
      ENDDO
      END
'''
    source=scratch/'oracle.F';source.write_text(wrapper)
    flags=['-O0','-ffp-contract=off','-ffixed-line-length-none','-fcheck=all','-I'+str(build_root/'build/CMakeFiles/modules')]
    exe=scratch/'oracle';subprocess.run(['gfortran',*flags,str(source),'-o',str(exe)],check=True)
    dependency=Path('crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/fabric19_tr3_source.json.gz')
    base=json.loads(gzip.decompress(dependency.read_bytes()))
    if base['commit']!=COMMIT or base['steps']!=1944:raise ValueError('Coupled TR3 dependency changed')
    controls=[]
    for scenario in base['scenarios']:
        c=scenario['initial'];nu21=c['poisson12']*c['young'][1]/c['young'][0]
        for step in scenario['steps']:
            controls.append(dict(length=step['geometry'][16],area=step['geometry'][15],thickness=c['thickness'],
                                 damping=scenario['damping'],sound_speed=step['response'][21],
                                 a11=c['young'][0]/(1-c['poisson12']*nu21),factor=0.8999999761581421))
    inputs='\n'.join(' '.join(format(c[k],'.17g') for k in ['length','area','thickness','damping','sound_speed','a11','factor']) for c in controls)+'\n'
    (scratch/'inputs.txt').write_text(inputs)
    result=subprocess.check_output([str(exe)],input=inputs,text=True);(scratch/'output.txt').write_text(result)
    rows=result.splitlines()
    if len(rows)!=1944:raise ValueError('Incomplete timestep controls')
    for c,row in zip(controls,rows,strict=True):
        values=list(map(float,row.split()))
        if len(values)!=5:raise ValueError('Timestep output layout')
        c['response']=values
    doc=dict(commit=COMMIT,full_case_qualified=False,scope='Observed ordinary active frozen-reference TR3 C3DT3 timestep and stiffness branch; no deletion, nodal timestep, mass scaling or full trajectory claim.',
             sources=[dict(path=path,sha256=hashlib.sha256(raw).hexdigest()),dict(path=const_path,sha256=hashlib.sha256(constants).hexdigest())],constants=provenance,
             dependency=dict(path=str(dependency),sha256=hashlib.sha256(dependency.read_bytes()).hexdigest()),
             wrapper_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
             input_sha256=hashlib.sha256(inputs.encode()).hexdigest(),output_sha256=hashlib.sha256(result.encode()).hexdigest(),
             compiler_flags=flags,compiler_version=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],controls=controls)
    output.write_bytes(gzip.compress(json.dumps(doc,separators=(',',':'),allow_nan=False).encode(),mtime=0));print('1944 selected C3DT3 controls retained')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build_root','scratch','output']:p.add_argument(name,type=Path)
    a=p.parse_args();probe(a.vendor,a.build_root,a.scratch,a.output)
