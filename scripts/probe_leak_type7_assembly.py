"""Prepare original TYPE7 surface/secondary topology and first-contact force observations."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from probe_opencourant_fabric_reference import COMMIT
from probe_opencourant_qbat_velocity import constant_provenance


def prepare(vendor,build,scratch,pair_inputs=False):
    executable = build/'build/engine_linux64_gf'
    if not executable.exists():
        executable = build/'engine/cbuild_engine_linux64_gf/engine_linux64_gf'
    scratch.mkdir(parents=True,exist_ok=False)
    shutil.copy2(executable,scratch/'engine.before')
    main_rel='engine/source/interfaces/int07/i7mainf.F';p=build/main_rel;before=p.read_bytes();pin=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{main_rel}']);compatibility=constant_provenance(pin,before)
    (scratch/'i7mainf.before.F').write_bytes(before);text=before.decode();a='      INTEGER :: NSN, NTY, NOINT'
    assert text.count(a)==1
    text=text.replace(a,'''      INTEGER MINIQA_UNIT,MINIQA_I,MINIQA_N(4),MINIQA_J
      LOGICAL MINIQA_SEEN
      SAVE MINIQA_SEEN
      DATA MINIQA_SEEN /.FALSE./
'''+a)
    a='      SYM_FLAG_TYPE19 = IPARI(71,NIN)';assert text.count(a)==1
    block='''C     MINIQA original TYPE7 topology observation only.
      IF(NOINT==3.AND..NOT.MINIQA_SEEN)THEN
        OPEN(NEWUNIT=MINIQA_UNIT,FILE='miniqa_i7_topology.txt',
     . STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        DO MINIQA_I=1,NRTM
          DO MINIQA_J=1,4
            MINIQA_N(MINIQA_J)=INTBUF_TAB%IRECTM(
     .                         4*(MINIQA_I-1)+MINIQA_J)
          ENDDO
          WRITE(MINIQA_UNIT,'(*(ES26.17E3,1X))')ZERO,
     . DBLE(NCYCLE),TT,DBLE(MINIQA_I),DBLE(NRTM),DBLE(NSN),
     . DBLE(INACTI),DBLE(IBAG),DBLE(IVIS2),DBLE(ITIED),
     . (DBLE(ITAB(MINIQA_N(MINIQA_J))),MINIQA_J=1,4),
     . INTBUF_TAB%STFM(MINIQA_I)
        ENDDO
        DO MINIQA_I=1,NSN
          MINIQA_N(1)=INTBUF_TAB%NSV(MINIQA_I)
          WRITE(MINIQA_UNIT,'(*(ES26.17E3,1X))')ONE,
     . DBLE(NCYCLE),TT,DBLE(MINIQA_I),DBLE(NSN),
     . DBLE(ITAB(MINIQA_N(1))),INTBUF_TAB%STFNS(MINIQA_I)
        ENDDO
        CLOSE(MINIQA_UNIT)
        MINIQA_SEEN=.TRUE.
      ENDIF
'''
    text=text.replace(a,a+'\n'+block);p.write_text(text);(scratch/'i7mainf.instrumented.F').write_text(text)
    force_rel='engine/source/interfaces/int07/i7for3.F';p=build/force_rel;force_before=p.read_bytes();(scratch/'i7for3.before.F').write_bytes(force_before);text=force_before.decode()
    anchor='      INTEGER NELTST,ITYPTST,JLT,'
    assert text.count(anchor)==1
    text=text.replace(anchor,'''      INTEGER MINIQA_TYPE7_UNIT,MINIQA_TYPE7_I,MINIQA_TYPE7_FIRST
      SAVE MINIQA_TYPE7_FIRST
      DATA MINIQA_TYPE7_FIRST /-1/
'''+anchor)
    a='      IF (NSPMD>1) THEN'
    # Observe after nodal scatter arrays are formed, before distributed assembly.
    start=text.index('        FX1(I)=FXI(I)*H1(I)');index=text.index(a,start)
    block='''C     MINIQA TYPE7 final force observation only.
      IF(NOINT==3.AND.MINIQA_TYPE7_FIRST<0)
     . MINIQA_TYPE7_FIRST=NCYCLE
      IF(NOINT==3.AND.NCYCLE<=MINIQA_TYPE7_FIRST+2)THEN
        OPEN(NEWUNIT=MINIQA_TYPE7_UNIT,FILE='miniqa_i7_forces.txt',
     . STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        DO MINIQA_TYPE7_I=1,JLT
          WRITE(MINIQA_TYPE7_UNIT,'(*(ES26.17E3,1X))')DBLE(NCYCLE),
     . TT,DT1,DBLE(ITAB(NSVG(MINIQA_TYPE7_I))),
     . DBLE(ITAB(IX1(MINIQA_TYPE7_I))),DBLE(ITAB(IX2(MINIQA_TYPE7_I))),
     . DBLE(ITAB(IX3(MINIQA_TYPE7_I))),DBLE(ITAB(IX4(MINIQA_TYPE7_I))),
     . PENE(MINIQA_TYPE7_I),GAPV(MINIQA_TYPE7_I),STIF(MINIQA_TYPE7_I),FNI(MINIQA_TYPE7_I),
     . H1(MINIQA_TYPE7_I),H2(MINIQA_TYPE7_I),H3(MINIQA_TYPE7_I),H4(MINIQA_TYPE7_I),
     . N1(MINIQA_TYPE7_I),N2(MINIQA_TYPE7_I),N3(MINIQA_TYPE7_I),
     . FXI(MINIQA_TYPE7_I),FYI(MINIQA_TYPE7_I),FZI(MINIQA_TYPE7_I),
     . FX1(MINIQA_TYPE7_I),FY1(MINIQA_TYPE7_I),FZ1(MINIQA_TYPE7_I),
     . FX2(MINIQA_TYPE7_I),FY2(MINIQA_TYPE7_I),FZ2(MINIQA_TYPE7_I),
     . FX3(MINIQA_TYPE7_I),FY3(MINIQA_TYPE7_I),FZ3(MINIQA_TYPE7_I),
     . FX4(MINIQA_TYPE7_I),FY4(MINIQA_TYPE7_I),FZ4(MINIQA_TYPE7_I),
     . MSI(MINIQA_TYPE7_I),VN(MINIQA_TYPE7_I)
        ENDDO
        CLOSE(MINIQA_TYPE7_UNIT)
      ENDIF
'''
    if pair_inputs:
        fields = []
        for slot in range(1,5):
            fields.extend(f'{axis}{slot}(MINIQA_TYPE7_I)' for axis in ('X','Y','Z'))
        fields.extend(f'{axis}I(MINIQA_TYPE7_I)' for axis in ('X','Y','Z'))
        for slot in range(1,5):
            fields.append(f'V(:,IX{slot}(MINIQA_TYPE7_I))')
        fields.extend(f'{axis}I(MINIQA_TYPE7_I)' for axis in ('VX','VY','VZ'))
        anchor = '     . MSI(MINIQA_TYPE7_I),VN(MINIQA_TYPE7_I)'
        assert block.count(anchor) == 1
        block = block.replace(anchor, anchor + ',\n' + ''.join(
            '     . ' + field + (',\n' if i < len(fields)-1 else '\n')
            for i,field in enumerate(fields)))
        block = block.replace('miniqa_i7_forces.txt','miniqa_i7_pair_inputs.txt')
    text=text[:index]+block+text[index:];p.write_text(text);(scratch/'i7for3.instrumented.F').write_text(text)
    (scratch/'prepare.json').write_text(json.dumps(dict(commit=COMMIT,full_case_qualified=False,main_compatibility=compatibility,pair_inputs=pair_inputs,scope='Single-thread observation-only TYPE7 original topology and final force records for first three contact cycles;existing earlier observations preserved.',main_sha256=hashlib.sha256((build/main_rel).read_bytes()).hexdigest(),force_sha256=hashlib.sha256((build/force_rel).read_bytes()).hexdigest()),indent=2)+'\n')
    print('Prepared TYPE7 full surface and force observations')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build','scratch']:p.add_argument(name,type=Path)
    p.add_argument('--pair-inputs',action='store_true')
    a=p.parse_args();prepare(a.vendor,a.build,a.scratch,a.pair_inputs)
