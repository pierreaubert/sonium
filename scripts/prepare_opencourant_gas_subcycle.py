"""Prepare an opt-in numerical AIRBAG1 subcycling experiment on the pinned source."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

PIN = '33e685176cccf0c539a3ce07aa2096985a284e2a'


def once(text, before, after):
    if text.count(before) != 1:
        raise ValueError('Pinned source marker changed: ' + before[:100])
    return text.replace(before, after, 1)


def prepare(root, proof_root):
    commit = subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    dirty = subprocess.check_output(['git','-C',str(root),'diff','--name-only'],text=True).strip()
    if commit != PIN or dirty:
        raise ValueError('Clean pinned source required before preparing the numerical variant')
    monvol = root/'engine/source/airbag/monvol0.F'
    outlet = root/'engine/source/airbag/airbagb1.F'
    old_m, old_b = monvol.read_text(), outlet.read_text()
    m = once(old_m, '#include      "com04_c.inc"', '#include      "com04_c.inc"\n#include      "com08_c.inc"\n#include      "units_c.inc"')
    m = once(m, '      integer :: uid', '''      integer :: uid
C     Opt-in numerical-only gas subcycling for one serial AIRBAG1.
      INTEGER MQ_INIT,MQ_STATUS,MQ_NSUB,MQ_J,MQ_MODE,MQ_II
      INTEGER MQ_MACROS,MQ_MICROS
      my_real MQ_CAP,MQ_H,MQ_T,MQ_V0,MQ_VTARGET,MQ_V,MQ_EPS
      my_real MQ_PS,MQ_QS,MQ_PFINAL,MQ_QFINAL,MQ_A(128),MQ_B(128)
      LOGICAL MQ_SUBCYCLED
      CHARACTER*80 MQ_ENV
      SAVE MQ_INIT,MQ_CAP,MQ_MACROS,MQ_MICROS
      DATA MQ_INIT/0/,MQ_CAP/0.D0/,MQ_MACROS/0/,MQ_MICROS/0/
''')
    m = once(m, '      K1 = 1\n      KK1= 1', '''      IF(MQ_INIT==0)THEN
        MQ_ENV=' '
        CALL GET_ENVIRONMENT_VARIABLE('MINIQA_GAS_SUBCYCLE_DT_MS',
     .       MQ_ENV,STATUS=MQ_STATUS)
        IF(MQ_STATUS==0.AND.LEN_TRIM(MQ_ENV)>0)THEN
          READ(MQ_ENV,*,IOSTAT=MQ_STATUS) MQ_CAP
          IF(MQ_STATUS/=0)STOP 'Invalid MINIQA gas timestep'
          IF(.NOT.(MQ_CAP>ZERO.AND.MQ_CAP<=HUGE(MQ_CAP)))
     .      STOP 'Finite positive MINIQA gas timestep required'
        ENDIF
        MQ_INIT=1
      ENDIF
      MQ_SUBCYCLED=.FALSE.
      MQ_MODE=0
      K1 = 1
      KK1= 1''')
    a_call = '''           CALL AIRBAGA1(MONVOL(K1),NJET ,MONVOL(IADJET),NVENT ,MONVOL(IADHOL),
     2 MONVOL(K2),VOLMON(KK1),VOLMON(RADJET),VOLMON(RADHOL),VOLMON(KK2),
     3 VOLMON  ,NPC     ,TF      ,NSENSOR ,SENSOR_TAB ,
     4 VOL(I)     ,PMAIN ,GEO     ,IGEO    ,PM, OUTPUT%TH%WFEXT,PYTHON)'''
    b_call = '''             CALL AIRBAGB1(MONVOL(K1),MONVOL(K2),NJET ,MONVOL(IADJET),NVENT,
     2 MONVOL(IADHOL),VOLMON(KK1),VOLMON ,VOLMON(KK2),VOLMON(RADJET),
     3 VOLMON(RADHOL),FSAV(1,I)  ,NORMAL ,NN      ,
     4 IGRSURF       ,PORO       ,MONVOL  ,VOLMON(KRBJET),
     5 FR_MV(1,I)    ,IPARG      ,IPART   ,IPARTC  ,IPARTTG,
     6 IPM           ,PM         ,ELBUF_TAB,IGROUPC ,IGROUPTG,
     7 IGEO          ,GEO        )'''
    b_variant = b_call.replace('GEO        )','GEO        ,MQ_MODE,MQ_A,MQ_B)')
    micro_a = a_call.replace('VOL(I)     ,PMAIN','MQ_V       ,PMAIN')
    # Change the original outlet call first so the inserted micro call cannot
    # accidentally become the replacement target.
    m = once(m, b_call, '             IF(MQ_SUBCYCLED)GOTO 150\n'+b_variant)
    wrapper = '''           IF(MQ_CAP>ZERO.AND.DT1>MQ_CAP)THEN
             IF(NVOLU/=1.OR.NSPMD/=1.OR.NTHREAD/=1.OR.NCA/=0)
     .         STOP 'MINIQA subcycling requires one serial unlinked bag'
             IF(NVENT<1.OR.NVENT>128)
     .         STOP 'Unsupported MINIQA vent count'
             MQ_H=DT1
             MQ_T=TT
             IF(MQ_H/MQ_CAP>100000.D0)
     .         ERROR STOP 'Unsupported MINIQA subcycle count'
             MQ_NSUB=CEILING(MQ_H/MQ_CAP)
             IF(MQ_NSUB<2.OR.MQ_NSUB>100000)
     .         STOP 'Unsupported MINIQA subcycle count'
             MQ_EPS=VOLMON(KK1+17-1)
             MQ_V0=VOLMON(KK1+16-1)
             MQ_VTARGET=VOL(I)+MQ_EPS
             MQ_PS=ZERO
             MQ_QS=ZERO
             DO MQ_II=1,NVENT
               MQ_A(MQ_II)=-ONE
               MQ_B(MQ_II)=-ONE
             ENDDO
             DO MQ_J=1,MQ_NSUB
               DT1=MQ_H/MQ_NSUB
               TT=MQ_T-MQ_H+MQ_H*MQ_J/MQ_NSUB
               MQ_V=MQ_V0+(MQ_VTARGET-MQ_V0)*MQ_J/MQ_NSUB
               MQ_V=MQ_V-MQ_EPS
               IF(MQ_J==MQ_NSUB)THEN
                 TT=MQ_T
                 MQ_V=MQ_VTARGET-MQ_EPS
               ENDIF
''' + micro_a + '''
               MQ_MODE=2
''' + b_variant + '''
               MQ_PS=MQ_PS+VOLMON(KK1+12-1)
               MQ_QS=MQ_QS+VOLMON(KK1+23-1)
             ENDDO
             TT=MQ_T
             DT1=MQ_H
             MQ_MODE=0
             VOL(I)=MQ_VTARGET
             MQ_PFINAL=VOLMON(KK1+12-1)
             MQ_QFINAL=VOLMON(KK1+23-1)
C            Mean loads act only during structural pressure assembly. Keep
C            final gas EOS and flow observations intact after assembly.
             VOLMON(KK1+12-1)=MQ_PS/MQ_NSUB
             VOLMON(KK1+23-1)=MQ_QS/MQ_NSUB
             MQ_SUBCYCLED=.TRUE.
             MQ_MACROS=MQ_MACROS+1
             MQ_MICROS=MQ_MICROS+MQ_NSUB
             IF(MOD(MQ_MACROS,1000)==0.OR.MQ_MACROS==1)THEN
               WRITE(IOUT,*)'MINIQA_GAS_SUBCYCLE',MQ_MACROS,
     .          MQ_MICROS,TT,MQ_H,MQ_NSUB,MQ_H/MQ_NSUB
             ENDIF
           ELSE
''' + a_call + '''
           ENDIF'''
    m = once(m, a_call, wrapper)
    m = once(m, '        T_MONVOL(I)%UID = UID', '''        IF(MQ_SUBCYCLED)THEN
          VOLMON(KK1+12-1)=MQ_PFINAL
          VOLMON(KK1+23-1)=MQ_QFINAL
        ENDIF
        T_MONVOL(I)%UID = UID''')
    b = once(old_b, '     7                 IGEO    ,GEO     )',
             '     7                 IGEO    ,GEO     ,MQ_MODE,MQ_A,MQ_B)')
    b = once(b, '      INTEGER NEL,TITREVENT(20)',
             '      INTEGER NEL,TITREVENT(20),MQ_MODE\n      my_real MQ_A(*),MQ_B(*)')
    b = once(b, 'C VENTING AREA GIVEN BY A SURFACE\nC--------------------------------\n        IF(IPVENT/=0)THEN', '''C VENTING AREA GIVEN BY A SURFACE
C--------------------------------
        IF(MQ_MODE/=0.AND.IPVENT/=0)THEN
          IF(MQ_A(IV)>=ZERO)THEN
            AOUT=MQ_A(IV)
            AOUT1=MQ_B(IV)
            GOTO 9200
          ENDIF
        ENDIF
        IF(IPVENT/=0)THEN''')
    b = once(b, '               IF (MTN/=19.AND.MTN/=58) GOTO 200', '''               IF(MQ_MODE/=0.AND.MTN/=19.AND.MTN/=58)
     .           STOP 'Unsupported MINIQA permeable material'
               IF (MTN/=19.AND.MTN/=58) GOTO 200''')
    b = once(b, '               ILEAKAGE = IPM(4,IM)', '''               ILEAKAGE = IPM(4,IM)
               IF(MQ_MODE/=0.AND.ILEAKAGE/=1)
     .           STOP 'MINIQA geometry cache needs constant permeability' ''')
    b = once(b, '         IF(IVENTYP==0) THEN\nC-------------\nC VENT HOLES', '''        IF(MQ_MODE/=0.AND.IPVENT/=0)THEN
          MQ_A(IV)=AOUT
          MQ_B(IV)=AOUT1
        ENDIF
 9200   CONTINUE
         IF(IVENTYP==0) THEN
C-------------
C VENT HOLES''')
    for message in ['Invalid MINIQA gas timestep', 'Finite positive MINIQA gas timestep required',
                    'MINIQA subcycling requires one serial unlinked bag', 'Unsupported MINIQA vent count',
                    'Unsupported MINIQA subcycle count']:
        m = m.replace("STOP '"+message+"'", "ERROR STOP '"+message+"'").replace('ERROR ERROR STOP', 'ERROR STOP')
    for message in ['Unsupported MINIQA permeable material', 'MINIQA geometry cache needs constant permeability']:
        b = b.replace("STOP '"+message+"'", "ERROR STOP '"+message+"'")
    monvol.write_text(m)
    outlet.write_text(b)
    patch = subprocess.check_output(['git','-C',str(root),'diff','--','engine/source/airbag/monvol0.F',
                                      'engine/source/airbag/airbagb1.F'])
    proof_root.mkdir(exist_ok=True,parents=True)
    (proof_root/'gas_subcycle.patch').write_bytes(patch)
    digest = lambda data:hashlib.sha256(data).hexdigest()
    proof = dict(base_commit=PIN, patch_sha256=digest(patch), environment='MINIQA_GAS_SUBCYCLE_DT_MS',
                 original_source_sha256={str(monvol.relative_to(root)):digest(old_m.encode()),
                                         str(outlet.relative_to(root)):digest(old_b.encode())},
                 modified_source_sha256={str(monvol.relative_to(root)):digest(m.encode()),
                                         str(outlet.relative_to(root)):digest(b.encode())},
                 default_path='Environment absent or subcycle count one retains original kernel calls.',
                 scope='Numerical experiment only: original AIRBAGA1 thermal update and AIRBAGB1 flow laws unchanged. '
                       'Interpolate committed working volume, freeze geometry over each structural interval, '
                       'cache only constant material permeability geometry, and use mean gas loads on the mesh. '
                       'All flow caps and original thermal operations remain active on each gas step. '
                       'Prefix/default-path/full temporal checks remain required.',
                 full_case_qualified=False,physical_work_certified=False)
    (proof_root/'patch-provenance.json').write_text(json.dumps(proof,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('proof_root',type=Path)
    args=parser.parse_args()
    prepare(args.source,args.proof_root)
