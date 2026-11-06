"""Observe complete original QEPH shell inputs, states, forces and work."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from probe_opencourant_qbat_velocity import constant_provenance
PIN='33e685176cccf0c539a3ce07aa2096985a284e2a'


def prepare(vendor,build,scratch):
    relative='engine/source/elements/shell/coquez/czforc3.F';path=build/relative
    before=path.read_bytes();pinned=subprocess.check_output(['git','-C',str(vendor),'show',PIN+':'+relative]);compatibility=constant_provenance(pinned,before)
    text=before.decode();assert 'MINIQA_AES' not in text
    anchor='      LOGICAL PLAT(MVSIZ)';assert text.count(anchor)==1
    text=text.replace(anchor,'      INTEGER MINIQA_AES_U,MINIQA_AES_I,MINIQA_AES_P\n      TYPE(L_BUFEL_), POINTER :: MINIQA_AES_L\n'+anchor)
    guard='NUMNOD==786.AND.ITASK==0.AND.MTN==2.AND.\n     . (NCYCLE<=2.OR.NCYCLE==100.OR.NCYCLE==1000.OR.\n     . NCYCLE==4000.OR.NCYCLE==10000.OR.NCYCLE==30000.OR.\n     . NCYCLE==49000)'
    def fields(names):
        out=['GBUF%THK(MINIQA_AES_I)']
        for name,count in [('FOR',5),('MOM',3),('EINT',2),('HOURG',12)]:out += [f'GBUF%{name}(MINIQA_AES_I+NEL*{i-1})' for i in range(1,count+1)]
        return out
    inputs=[f'X({d},IXC({node+1},MINIQA_AES_I))' for node in range(1,5) for d in range(1,4)]
    inputs += [f'{name}({d},IXC({node+1},MINIQA_AES_I))' for node in range(1,5) for name in ['V','VR'] for d in range(1,4)]
    inputs += ['DT1']+[f'DBLE({name})' for name in ['IHBE','ISMSTR','IPLA','ITHK','IREP','ISROT','NPTTOT','NVC']]
    inputs += fields(None)+['GBUF%WPLA(MINIQA_AES_I)']
    outputs=[f'{prefix}{direction}{node}(MINIQA_AES_I)' for node in range(1,5) for prefix in ['F','M'] for direction in range(1,4)]
    outputs += fields(None)+['SIGY(MINIQA_AES_I)','ZCFAC(MINIQA_AES_I,1)','ZCFAC(MINIQA_AES_I,2)','GBUF%WPLA(MINIQA_AES_I)']
    def capture(tag,values,layer_tag):
        out='      IF('+guard+")THEN\n        OPEN(NEWUNIT=MINIQA_AES_U,\n     . FILE='miniqa_auto_shell.txt',STATUS='UNKNOWN',\n     . POSITION='APPEND',ACTION='WRITE')\n        DO MINIQA_AES_I=JFT,JLT\n          WRITE(MINIQA_AES_U,'(*(ES26.17E3,1X))')\n"
        values=[str(tag)+'D0','DBLE(NCYCLE)','DBLE(NGL(MINIQA_AES_I))']+values
        out+='\n'.join('     . '+v+(',' if i<len(values)-1 else '') for i,v in enumerate(values))+'\n'
        out+='        ENDDO\n        DO MINIQA_AES_P=1,NPTTOT\n          MINIQA_AES_L =>\n     .      ELBUF_STR%BUFLY(1)%LBUF(1,1,MINIQA_AES_P)\n          DO MINIQA_AES_I=JFT,JLT\n            WRITE(MINIQA_AES_U,\n     .        \'(*(ES26.17E3,1X))\')\n'
        values=[str(layer_tag)+'D0','DBLE(NCYCLE)','DBLE(NGL(MINIQA_AES_I))','DBLE(MINIQA_AES_P)']
        values += [f'MINIQA_AES_L%SIG(NEL*{i}+MINIQA_AES_I)' for i in range(5)]+['MINIQA_AES_L%PLA(MINIQA_AES_I)']
        out+='\n'.join('     . '+v+(',' if i<len(values)-1 else '') for i,v in enumerate(values))+'\n'
        return out+'          ENDDO\n        ENDDO\n        CLOSE(MINIQA_AES_U)\n      ENDIF\n'
    anchor='      CALL CZCORC1(';assert text.count(anchor)==1;text=text.replace(anchor,capture(0,inputs,2)+anchor)
    anchor='      RETURN\n      END';assert text.count(anchor)==1;text=text.replace(anchor,capture(1,outputs,3)+anchor)
    scratch.mkdir(parents=True,exist_ok=False);(scratch/'czforc3.before.F').write_bytes(before);(scratch/'czforc3.instrumented.F').write_text(text)
    (scratch/'prepare.json').write_text(json.dumps(dict(commit=PIN,source=relative,compatibility=compatibility,before_sha256=hashlib.sha256(before).hexdigest(),instrumented_sha256=hashlib.sha256(text.encode()).hexdigest(),input_fields=inputs,output_fields=outputs,full_case_qualified=False,scope='Observation-only entry/exit complete original CZFORC3 states and global element forces, all322 shells at9 force epochs. No physical mutation.'),indent=2)+'\n');path.write_text(text)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build','scratch']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();prepare(a.vendor,a.build,a.scratch)
