"""Observe actual original CZFINTN1 inputs, history, forces and work at its caller."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from probe_opencourant_qbat_velocity import constant_provenance
PIN='33e685176cccf0c539a3ce07aa2096985a284e2a'


def prepare(vendor,build,scratch):
    relative='engine/source/elements/shell/coquez/czforc3.F';path=build/relative
    before=path.read_bytes();pinned=subprocess.check_output(['git','-C',str(vendor),'show',PIN+':'+relative])
    compatibility=constant_provenance(pinned,before);text=before.decode();assert 'MINIQA_ASQ' not in text
    anchor='      LOGICAL PLAT(MVSIZ)';assert text.count(anchor)==1
    text=text.replace(anchor,'      INTEGER MINIQA_ASQ_U,MINIQA_ASQ_I,MINIQA_ASQ_K\n'+anchor)
    scalars='THK0 THK02 A_I X13 X24 Y13 Y24 Z1 MX23 MX13 MX34 MY13 MY23 MY34 AREA A11 A12 G SHF SIGY OFF FAC1 RHO AMU'.split()
    inputs=['DT1']+[f'{name}(MINIQA_ASQ_I)' for name in scalars]
    inputs += ['ZCFAC(MINIQA_ASQ_I,1)','ZCFAC(MINIQA_ASQ_I,2)','DBLE(NPTTOT)','DBLE(IHBE)','DBLE(ISROT)']
    inputs += [f'DHG(MINIQA_ASQ_I,{i})' for i in range(1,7)]
    inputs += [f'GBUF%FOR(MINIQA_ASQ_I+NEL*{i-1})' for i in range(1,6)]
    inputs += [f'GBUF%MOM(MINIQA_ASQ_I+NEL*{i-1})' for i in range(1,4)]
    state=[f'GBUF%HOURG(MINIQA_ASQ_I+NEL*{i-1})' for i in range(1,13)]
    state += [f'GBUF%EINT(MINIQA_ASQ_I+NEL*{i-1})' for i in range(1,3)]
    state += [f'VF(MINIQA_ASQ_I,{i})' for i in range(1,13)]
    state += [f'VM(MINIQA_ASQ_I,{i})' for i in range(1,9)]
    state += ['PARTSAV(8+(IPARTC(MINIQA_ASQ_I)-1)*NPSAV)']
    guard='NUMNOD==786.AND.ITASK==0.AND.MTN==2.AND.\n     . (NCYCLE<=2.OR.NCYCLE==100.OR.NCYCLE==1000.OR.\n     . NCYCLE==4000.OR.NCYCLE==10000.OR.NCYCLE==30000.OR.\n     . NCYCLE==49000)'
    def capture(tag,values):
        out='      IF('+guard+")THEN\n        OPEN(NEWUNIT=MINIQA_ASQ_U,\n     . FILE='miniqa_auto_stabilization.txt',STATUS='UNKNOWN',\n     . POSITION='APPEND',ACTION='WRITE')\n        DO MINIQA_ASQ_I=JFT,JLT\n          WRITE(MINIQA_ASQ_U,'(*(ES26.17E3,1X))')\n"
        values=[str(tag)+'D0','DBLE(NCYCLE)','DBLE(NGL(MINIQA_ASQ_I))','DBLE(IPARTC(MINIQA_ASQ_I))']+values
        out+='\n'.join('     . '+v+(',' if i<len(values)-1 else '') for i,v in enumerate(values))+'\n'
        return out+'        ENDDO\n        CLOSE(MINIQA_ASQ_U)\n      ENDIF\n'
    anchor='            CALL CZFINTN1(';assert text.count(anchor)==1;text=text.replace(anchor,capture(0,inputs+state)+anchor)
    anchor='''     8         A11SR   ,A12SR   ,NUSR   ,SHFSR    ,MTN      ,FAC58     )
          ELSE
            CALL CZFINTN_OR''';assert text.count(anchor)==1
    text=text.replace(anchor,anchor.split('\n          ELSE')[0]+'\n'+capture(1,state)+'''          ELSE
            CALL CZFINTN_OR''')
    scratch.mkdir(parents=True,exist_ok=False)
    (scratch/'czforc3.before.F').write_bytes(before);(scratch/'czforc3.instrumented.F').write_text(text)
    (scratch/'prepare.json').write_text(json.dumps(dict(commit=PIN,source=relative,compatibility=compatibility,
        before_sha256=hashlib.sha256(before).hexdigest(),instrumented_sha256=hashlib.sha256(text.encode()).hexdigest(),
        input_fields=inputs,state_fields=state,header=['tag','cycle','element','part'],full_case_qualified=False,
        scope='Observation-only before/after actual original CZFINTN1, all322 shells at9 force epochs. No physical state mutation.'),indent=2)+'\n')
    path.write_text(text)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build','scratch']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();prepare(a.vendor,a.build,a.scratch)
