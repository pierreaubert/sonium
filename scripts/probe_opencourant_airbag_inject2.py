"""Compile original predefined-gas, FINTER and INJECT2 mass/enthalpy controls."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
from probe_opencourant_fabric_reference import COMMIT
from probe_opencourant_qbat_velocity import constant_provenance


def probe(vendor,build_root,scratch,output):
    scratch.mkdir(parents=True,exist_ok=False)
    paths=['starter/source/materials/mat/matgas/hm_read_matgas.F','starter/source/airbag/hm_read_monvol_type7.F','engine/source/airbag/airbaga1.F','engine/source/tools/curve/finter.F','common_source/modules/constant_mod.F']
    raw=[subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{p}']) for p in paths]
    gas,initial,update,interpolation=[x.decode() for x in raw[:4]]
    constants=constant_provenance(raw[-1],(build_root/paths[-1]).read_bytes())
    assignments=[]
    for name in ['AIR','N2','CO2','H2O','H2']:
        match=re.search(r"ELSE IF \(USERGAS_NAME\(1:\d\) *== '"+name+r"'\) THEN",gas)
        if match is None:raise ValueError('Missing original predefined gas')
        part=gas[match.end():];part=part[:part.index('         ELSE')]
        assignments.append(''.join(line+'\n' for line in part.splitlines() if re.match(r' +(?:MW|CPA|CPB|CPC|CPD|CPE|CPF) =',line)))
    conversion=gas[gas.index('      R_IGC1 = R_IGC /'):gas.index('      IF (IGAS == 3) THEN',gas.index('      R_IGC1 = R_IGC /'))]
    finter=interpolation[interpolation.index('        my_real FUNCTION FINTER('):]
    finter=re.sub(r'^#include[^\n]*\n','      USE CONSTANT_MOD\n      IMPLICIT NONE\n',finter,flags=re.M).replace('my_real','DOUBLE PRECISION')
    init=initial[initial.index('      CPI = CPAI + CPBI * TI',initial.index('      MID_INISYS =')):initial.index('!     Injectors',initial.index('      MID_INISYS ='))]
    init=init.replace('T_MONVOLN%RVOLU','RVOLU')
    start=update.index('          TSG = (TT - TSTART) / ASTIME',update.index('         MW   =PM(20,I_GAS)'))
    stop=update.index('         KK=20+(IK-1)*4',start)
    temp=update[start:stop]
    # The selected branch starts inside IF(TT>=TSTART); retain its body and ELSE.
    temp='         IF(TT>=TSTART)THEN\n'+temp
    mstart=update.index('         IF(TT>=TSTART)THEN',stop)
    mend=update.index('         RMWG = R_IGC1/MW',mstart)
    mass=update[mstart:mend]
    header='''      PROGRAM INJECT2_POINT
      USE CONSTANT_MOD
      IMPLICIT NONE
      INTEGER IGAS,IMOLE,I,J,STATUS,IK,I_GAS,IMOL,IMASS,ITEMP,
     . I_TYPINJ,IFLU,KK,IJ,PYTHON,NFUNCT,NPC(3),COUNT,NM,NT
      DOUBLE PRECISION PM(30,5),MW,CPA,CPB,CPC,CPD,CPE,CPF,
     . R_IGC1,FAC_M,FAC_L,FAC_T,FAC_CP,FAC,
     . CPAI,CPBI,CPCI,CPDI,CPEI,CPFI,MWI,CPI,RMWI,CVI,GAMAI,
     . MI,PINI,PEXT,VOL,VEPS,TI,TI2,RHOI,ESPECI,RVOLU(100),
     . TT,DT1,TSTART,ASTIME,TSG,TSG2,FMASS,FTEMP,TEMP,EFAC,
     . GMASS,GMASS_OLD,DGMASS,RIGHT,MOLFR,MW_MIX,
     . RBAGJET(100,1),TF(200),MASSES(5),ENTHALPIES(5),FRACTION(5),
     . FINTER_MIXED
      EXTERNAL FINTER_MIXED
      FAC_M=1D0
      FAC_L=0.001D0
      FAC_T=0.001D0
      FAC_CP=FAC_L*FAC_L/(FAC_T*FAC_T)
      FAC=1D0
      IGAS=4
      IMOLE=1
'''
    storage='''      PM(20,I)=MW
      PM(21,I)=CPA
      PM(22,I)=CPB
      PM(23,I)=CPC
      PM(24,I)=CPD
      PM(25,I)=CPE
      PM(26,I)=CPF
      PM(27,I)=R_IGC1
      WRITE(*,'(*(ES26.17E3,1X))')PM(20:27,I)
'''
    body=header+''.join(f'      I={i+1}\n'+part+conversion+storage for i,part in enumerate(assignments))
    body+='''      READ(*,*)NM,NT
      READ(*,*)TF(1:2*(NM+NT))
      NPC=(/1,2*NM+1,2*(NM+NT)+1/)
      READ(*,*)FRACTION,FMASS,FTEMP,ASTIME,TSTART,PEXT,VOL,VEPS,TI
      PINI=PEXT
      CPAI=PM(21,1)
      CPBI=PM(22,1)
      CPCI=PM(23,1)
      CPDI=PM(24,1)
      CPEI=PM(25,1)
      CPFI=PM(26,1)
      MWI=PM(20,1)
      RVOLU=0D0
'''+init+'''      WRITE(*,'(*(ES26.17E3,1X))')GAMAI,RMWI,MI,RVOLU(63)
      MW_MIX=0D0
      DO I=1,5
        MW_MIX=MW_MIX+PM(20,I)*FRACTION(I)
      ENDDO
      PYTHON=0
      NFUNCT=2
      I_TYPINJ=2
      IFLU=0
      IMOL=0
      IMASS=1
      ITEMP=2
      IJ=1
      DO
        READ(*,*,IOSTAT=STATUS)TT,DT1
        IF(STATUS<0)EXIT
        IF(STATUS/=0)STOP 1
        RBAGJET=0D0
        RBAGJET(19,1)=MW_MIX
        DO IK=1,5
          I_GAS=IK
          MW=PM(20,IK)
          CPA=PM(21,IK)
          CPB=PM(22,IK)
          CPC=PM(23,IK)
          CPD=PM(24,IK)
          CPE=PM(25,IK)
          CPF=PM(26,IK)
          MOLFR=FRACTION(IK)
          GMASS_OLD=0D0
          RIGHT=0D0
'''+temp+mass+'''          MASSES(IK)=GMASS
          ENTHALPIES(IK)=EFAC
        ENDDO
        WRITE(*,'(*(ES26.17E3,1X))')MW_MIX,MASSES,ENTHALPIES
      ENDDO
      END
      DOUBLE PRECISION FUNCTION FINTER_MIXED(PYTHON,NFUNCT,
     . IFUNC,XX,NPC,TF)
      IMPLICIT NONE
      INTEGER PYTHON,NFUNCT,IFUNC,NPC(*)
      DOUBLE PRECISION XX,TF(*),DERI,FINTER
      EXTERNAL FINTER
      FINTER_MIXED=FINTER(IFUNC,XX,NPC,TF,DERI)
      END
'''+finter
    file=scratch/'oracle.F';file.write_text(body)
    flags=['-O0','-ffp-contract=off','-ffixed-line-length-none','-fcheck=all','-I'+str(build_root/'build/CMakeFiles/modules')]
    exe=scratch/'oracle';subprocess.run(['gfortran',*flags,str(file),'-o',str(exe)],check=True)
    deck=Path('crates/sonium-qa/decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad');text=deck.read_text(errors='strict');curves={}
    for n in [1,2]:
        section=text.split(f'/FUNCT/{n}\n',1)[1].split('\n/',1)[0]
        curves[n]=[list(map(float,l.split())) for l in section.splitlines() if re.match(r'^\s*[0-9.-]',l)]
    times=sorted({0.,40.,-0.1,*[i*.25 for i in range(161)],*[max(0.,p[0]+delta) for p in curves[1] if p[0]<=40. for delta in [-1e-6,0.,1e-6]]})
    controls=[dict(time=t,dt=dt) for t in times for dt in [0.,.01,.125,1.]]
    # Original selected geometry; the complete surface probe independently verifies it.
    volume=298999.9998906;area=230028.89863522613;veps=max(0.,1e-4*area**1.5-volume)
    lines=[f'{len(curves[1])} {len(curves[2])}',' '.join(format(v,'.17g') for curve in curves.values() for p in curve for v in p),f'.1 .5 .25 .1 .05 .15 1 1 0 .00010135 {volume:.17g} {veps:.17g} 295']
    lines += [f'{c["time"]:.17g} {c["dt"]:.17g}' for c in controls]
    inputs='\n'.join(lines)+'\n';(scratch/'inputs.txt').write_text(inputs)
    result=subprocess.check_output([str(exe)],input=inputs,text=True);(scratch/'output.txt').write_text(result);rows=result.splitlines()
    if len(rows)!=6+len(controls):raise ValueError('Incomplete gas/injector controls')
    parameters=[list(map(float,r.split())) for r in rows[:5]];initial_values=list(map(float,rows[5].split()))
    for c,r in zip(controls,rows[6:],strict=True):
        c['response']=list(map(float,r.split()))
        if len(c['response'])!=11:raise ValueError('Injector control layout')
    doc=dict(commit=COMMIT,full_case_qualified=False,scope='Selected original five predefined gases and kg/mm/ms units;source AIRBAG1 initial gas and INJECT2 two-endpoint cumulative mass/molar splitting/inflow enthalpy blocks. Complete unchanged FINTER via regular-table adapter;not thermodynamic A/B or full-case qualification.',sources=[dict(path=p,sha256=hashlib.sha256(b).hexdigest()) for p,b in zip(paths,raw,strict=True)],constants=constants,deck_sha256=hashlib.sha256(deck.read_bytes()).hexdigest(),wrapper_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),input_sha256=hashlib.sha256(inputs.encode()).hexdigest(),output_sha256=hashlib.sha256(result.encode()).hexdigest(),compiler_flags=flags,compiler_version=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],gas_parameters=parameters,initial_volume=volume,initial_area=area,initial_veps=veps,initial_values=initial_values,controls=controls)
    output.write_bytes(gzip.compress(json.dumps(doc,separators=(',',':'),allow_nan=False).encode(),mtime=0));print(f'{len(controls)} INJECT2 controls;initial {initial_values}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build_root','scratch','output']:p.add_argument(name,type=Path)
    a=p.parse_args();probe(a.vendor,a.build_root,a.scratch,a.output)
