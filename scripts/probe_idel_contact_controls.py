"""Prepare observation-only original IDEL TYPE7 processed runtime controls."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from probe_opencourant_fabric_reference import COMMIT


def prepare(vendor,build_root,scratch):
    scratch.mkdir(parents=True,exist_ok=False)
    shutil.copy2(build_root/'engine/cbuild_engine_linux64_gf/engine_linux64_gf',scratch/'engine.before')
    records=[]
    for kind in [7]:
        relative=f'engine/source/interfaces/int{kind:02}/i{kind}for3.F';path=build_root/relative
        before=path.read_bytes();pinned=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{relative}'])
        (scratch/f'i{kind}for3.before.F').write_bytes(before)
        text=before.decode();marker='      INTEGER NELTST,ITYPTST,JLT,'
        if text.count(marker)!=1:raise ValueError('contact declaration anchor')
        text=text.replace(marker,'      INTEGER MINIQA_UNIT,MINIQA_I,MINIQA_FIRST(2)\n      SAVE MINIQA_FIRST\n      DATA MINIQA_FIRST /2*-1/\n'+marker)
        def trace(stage):
            if kind==7:
                data='''DBLE(ITAB(ABS(NSVG(MINIQA_I)))),
     . DBLE(ITAB(IX1(MINIQA_I))),DBLE(ITAB(IX2(MINIQA_I))),
     . DBLE(ITAB(IX3(MINIQA_I))),DBLE(ITAB(IX4(MINIQA_I))),
     . DBLE(INACTI),DBLE(IBAG),DBLE(IVIS2),DBLE(ITIED),
     . GAPV(MINIQA_I),PENE(MINIQA_I),STIF(MINIQA_I),
     . CAND_P(INDEX(MINIQA_I)),
     . NX(MINIQA_I),NY(MINIQA_I),NZ(MINIQA_I),
     . H1(MINIQA_I),H2(MINIQA_I),H3(MINIQA_I),H4(MINIQA_I),
     . VN(MINIQA_I),DBLE(IFQ),DBLE(IFORM),DBLE(IORTHFRIC),
     . DBLE(IFRIC),DBLE(MFROT),VISC,VISCF,FRIC'''
            else:
                data='''DBLE(N1(MINIQA_I)),DBLE(N2(MINIQA_I)),
     . DBLE(M1(MINIQA_I)),DBLE(M2(MINIQA_I)),
     . DBLE(INACTI),DBLE(IVIS2),DBLE(CS_LOC(MINIQA_I)),
     . DBLE(CM_LOC(MINIQA_I)),
     . GAPV(MINIQA_I),STIF(MINIQA_I),
     . NX(MINIQA_I),NY(MINIQA_I),NZ(MINIQA_I),
     . HS1(MINIQA_I),HS2(MINIQA_I),HM1(MINIQA_I),HM2(MINIQA_I),
     . MS1(MINIQA_I),MS2(MINIQA_I),MM1(MINIQA_I),MM2(MINIQA_I),
     . VXS1(MINIQA_I),VYS1(MINIQA_I),VZS1(MINIQA_I),
     . VXS2(MINIQA_I),VYS2(MINIQA_I),VZS2(MINIQA_I),
     . VXM1(MINIQA_I),VYM1(MINIQA_I),VZM1(MINIQA_I),
     . VXM2(MINIQA_I),VYM2(MINIQA_I),VZM2(MINIQA_I),VISC,FRIC'''
                if stage==1:
                    data+=''',PENE(MINIQA_I),FNI(MINIQA_I),
     . FX1(MINIQA_I),FY1(MINIQA_I),FZ1(MINIQA_I),
     . FX2(MINIQA_I),FY2(MINIQA_I),FZ2(MINIQA_I),
     . FX3(MINIQA_I),FY3(MINIQA_I),FZ3(MINIQA_I),
     . FX4(MINIQA_I),FY4(MINIQA_I),FZ4(MINIQA_I)'''
            return f'''C     MINIQA LEAK contact observation only.
      IF(NOINT>=1.AND.NOINT<=2)THEN
      IF(MINIQA_FIRST(NOINT)<0.AND.JLT>0)
     . MINIQA_FIRST(NOINT)=NCYCLE
      IF(JLT>0.AND.(NCYCLE<=MINIQA_FIRST(NOINT)+2.OR.
     . NCYCLE==500.OR.NCYCLE==1000))THEN
!$OMP CRITICAL(MINIQA_LEAK_CONTACT)
        OPEN(NEWUNIT=MINIQA_UNIT,FILE='miniqa_idel_i{kind}_controls.txt',
     . STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        DO MINIQA_I=1,JLT
          WRITE(MINIQA_UNIT,'(*(ES26.17E3,1X))')DBLE({stage}),
     . DBLE(NCYCLE),DBLE(NOINT),DBLE(JLT),DT1,DT2,DT12,
     . {data}
        ENDDO
        CLOSE(MINIQA_UNIT)
!$OMP END CRITICAL(MINIQA_LEAK_CONTACT)
      ENDIF
      ENDIF
'''
        if kind==7:
            anchor='      IF(INACTI==5)THEN'
            text=text.replace(anchor,trace(0)+anchor,1)
            anchor='      IF(ITIED == 0)THEN\nC\n        DTI = 1.E20'
            if text.count(anchor)!=1:raise ValueError('TYPE7 adjusted history anchor')
            text=text.replace(anchor,trace(1)+anchor)
        else:
            anchor='      IF(INTTH/=0.OR.NINLOADP/=0 )THEN'
            text=text.replace(anchor,trace(0)+anchor,1)
            anchor='      IF (NSPMD>1) THEN'
            if text.count(anchor)!=1:raise ValueError('TYPE11 scatter anchor')
            text=text.replace(anchor,trace(1)+anchor)
        path.write_text(text);(scratch/f'i{kind}for3.instrumented.F').write_text(text)
        records.append(dict(path=relative,pinned_sha256=hashlib.sha256(pinned).hexdigest(),before_sha256=hashlib.sha256(before).hexdigest(),instrumented_sha256=hashlib.sha256(text.encode()).hexdigest()))
    (scratch/'prepare.json').write_text(json.dumps(dict(commit=COMMIT,full_case_qualified=False,scope='Observation-only original contact data at the first contact cycle and its next two cycles, plus cycles500/1000;no force or state changes.',sources=records),indent=2)+'\n')
    print('Prepared IDEL contact observations')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build_root','scratch']:p.add_argument(name,type=Path)
    a=p.parse_args();prepare(a.vendor,a.build_root,a.scratch)
