"""Compile original TYPE7/TYPE11 default processing for LEAK contact controls."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from probe_opencourant_fabric_reference import COMMIT


def probe(vendor,scratch,output):
    scratch.mkdir(parents=True,exist_ok=False)
    path='starter/source/interfaces/interf1/definter.F'
    raw=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{path}']);source=raw.decode()
    start=source.index('      ELSEIF(ITYP == 7) THEN');stop=source.index('      ELSEIF(ITYP == 19)',start)
    selected=source[start:stop].replace('      ELSEIF(ITYP == 7) THEN','      IF(ITYP == 7) THEN',1)+'      ENDIF\n'
    start=source.index('      IF(INDEX/=0)THEN');stop=source.index('C-----',start)
    processing=source[start:stop]
    wrapper='''      PROGRAM CONTACT_DEFAULTS
      IMPLICIT NONE
      INTEGER ITYP,IVAL,INDEX,DEF_DEF,FLAG,IPRINT,IIMPLICIT,STATUS,
     . DEF_INTER(60),MSGERROR,ANINFO
      LOGICAL IS_DEFAUT_1000
      CHARACTER KEY*10
      FLAG=1
      IPRINT=0
      IIMPLICIT=0
      MSGERROR=0
      ANINFO=0
      DO
        READ(*,*,IOSTAT=STATUS)ITYP,KEY,IVAL
        IF(STATUS<0)EXIT
        IF(STATUS/=0)STOP 1
        DEF_INTER=0
        INDEX=0
        DEF_DEF=0
        IS_DEFAUT_1000=.TRUE.
'''+selected+processing+'''        WRITE(*,'(I12)')IVAL
      ENDDO
      CONTAINS
      SUBROUTINE ANCMSG(MSGID,MSGTYPE,ANMODE,I1)
      INTEGER MSGID,MSGTYPE,ANMODE,I1
      STOP 2
      END SUBROUTINE
      END
'''
    file=scratch/'oracle.F';file.write_text(wrapper);exe=scratch/'oracle'
    flags=['-O0','-ffixed-line-length-none','-fcheck=all'];subprocess.run(['gfortran',*flags,str(file),'-o',str(exe)],check=True)
    controls=[dict(kind=kind,key=key,input=value) for kind,keys in [(7,['IBAG','IGSTI','IGAP','INACTI','FLAGREMNOD']),(11,['IGSTI','IGAP','INACTI','FLAGREMNOD'])] for key in keys for value in [0,1,5,1000]]
    inputs='\n'.join(f'{c["kind"]} {c["key"]} {c["input"]}' for c in controls)+'\n';(scratch/'inputs.txt').write_text(inputs)
    result=subprocess.check_output([str(exe)],input=inputs,text=True);(scratch/'output.txt').write_text(result)
    for c,row in zip(controls,result.splitlines(),strict=True):c['output']=int(row)
    if next(c['output'] for c in controls if (c['kind'],c['key'],c['input'])==(7,'IBAG',0))!=0:raise ValueError('Unexpected original Ibag default')
    relevant=['starter/source/starter/lectur.F','starter/source/interfaces/int07/hm_read_inter_type07.F','engine/source/airbag/get_volume_area.F90','engine/source/airbag/airbagb1.F']
    evidence=[dict(path=p,sha256=hashlib.sha256(subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{p}'])).hexdigest()) for p in relevant]
    doc=dict(commit=COMMIT,full_case_qualified=False,scope='Unchanged selected TYPE7/TYPE11 DEFINTER cases and default-processing block,explicit solver and no DEFAULT/INTER overrides. Original TYPE7 Ibag0 processes to0;LECTUR initializes INTBAG0 andthe TYPE7 reader takes MAX(INTBAG,IBAG). TYPE11 hasno Ibag control;therefore original bag contact-dependent porosity is disabled.',source=dict(path=path,sha256=hashlib.sha256(raw).hexdigest()),related_sources=evidence,wrapper_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),compiler_flags=flags,controls=controls,original_intbag=0)
    output.write_text(json.dumps(doc,indent=2)+'\n');print(f'{len(controls)} compiled contact defaults;original Ibag0 -> INTBAG0')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','scratch','output']:p.add_argument(name,type=Path)
    a=p.parse_args();probe(a.vendor,a.scratch,a.output)
