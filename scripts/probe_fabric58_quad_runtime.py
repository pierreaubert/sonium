"""Observe original LAW58 quad kinematic callers, internal forces and volume/work state."""
import argparse
import hashlib
import json
from pathlib import Path

from probe_leak_cforc_controls import prepare as prepare_cforc
from probe_leak_mhvis_controls import prepare as prepare_mhvis
from probe_opencourant_fabric58 import source
from probe_opencourant_fabric_reference import COMMIT
from probe_opencourant_qbat_velocity import constant_provenance


def _prepare(vendor, build_root, root):
    prepare_cforc(vendor,build_root,root/'cforc',58)
    prepare_mhvis(vendor,build_root,root/'mhvis',58)
    relative='engine/source/elements/shell/coque/cforc3.F'
    path=build_root/relative
    text=path.read_text()
    def observation(phase):
        fields=[f'{phase}D0','DBLE(NGL(MINIQA_I))','DBLE(NCYCLE)','DT1C(MINIQA_I)',
                'RHO(MINIQA_I)','THK0(MINIQA_I)','AREA(MINIQA_I)','VOL0(MINIQA_I)','VOL00(MINIQA_I)']
        for n in range(1,5):
            fields += [f'{axis}{n}G(MINIQA_I)' for axis in ['X','Y','Z']]
        fields += [f'VL{n}(MINIQA_I,:)' for n in range(1,5)]
        fields += [f'VRL{n}(MINIQA_I,:)' for n in range(1,5)]
        fields += ['GBUF%STRA(MINIQA_I+(/0,NEL,2*NEL,3*NEL,4*NEL,5*NEL,6*NEL,7*NEL/))']
        fields += [f'{n}(MINIQA_I)' for n in ['EXX','EYY','EXY','EYZ','EXZ','KXX','KYY','KXY']]
        fields += ['DIR_A(MINIQA_I)','DIR_A(MINIQA_I+NEL)','DIR_B(MINIQA_I)','DIR_B(MINIQA_I+NEL)',
                   'GBUF%FOR(MINIQA_I+(/0,NEL,2*NEL,3*NEL,4*NEL/))',
                   'GBUF%HOURG(MINIQA_I+(/0,NEL,2*NEL,3*NEL,4*NEL/))',
                   'GBUF%EINT(MINIQA_I)','GBUF%EINT(MINIQA_I+NEL)',
                   'EANI(NFT+NUMELS+MINIQA_I)']
        if phase:
            fields += [f'{n}(MINIQA_I)' for n in ['SSP','VISCMX','ALDT','STI','STIR']]
            for n in range(1,5):
                fields += [f'{prefix}{axis}{n}(MINIQA_I)' for prefix in ['F','M'] for axis in range(1,4)]
        body='      WRITE(MINIQA_UNIT,\'(*(ES26.17E3,1X))\')\n'+''.join('     . '+f+(',' if i<len(fields)-1 else '')+'\n' for i,f in enumerate(fields))
        return '''C     MINIQA observation only: original LAW58 combined shell caller.
      IF(MTN==58.AND.NCYCLE<=5)THEN
!$OMP CRITICAL(MINIQA_FABRIC58_QUAD_RUNTIME)
        OPEN(NEWUNIT=MINIQA_UNIT,FILE='miniqa_fabric58_quad_runtime.txt',
     .    STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        DO MINIQA_I=JFT,JLT
'''+body+'''        ENDDO
        CLOSE(MINIQA_UNIT)
!$OMP END CRITICAL(MINIQA_FABRIC58_QUAD_RUNTIME)
      ENDIF
'''
    marker='        CALL CMAIN3(TIMERS,'
    if text.count(marker)!=1:raise ValueError('Material caller anchor changed')
    text=text.replace(marker,observation(0)+marker)
    marker='     B            E3X    ,E3Y    ,E3Z     ,IHBE    ,NPTTOT ,FZERO  )\n'
    if text.count(marker)!=1:raise ValueError('Internal force completion anchor changed')
    text=text.replace(marker,marker+observation(1))
    path.write_text(text)
    (root/'cforc/instrumented.F').write_text(text)
    p=root/'cforc/prepare.json';d=json.loads(p.read_text());d['source_sha256']=hashlib.sha256(text.encode()).hexdigest()
    d['runtime_trace']=dict(before_fields=78,after_fields=107,
        common=['phase','element','cycle','dt','density','thickness','area','volume0','volume00',
                'corners[12]','velocity[12]','angular[12]','shell_strain[8]','increment[8]',
                'directions[4]','shell_stress[5]','hourglass_state[5]','internal_energy[2]','hourglass_work'],
        hourglass_work_source='EANI(NFT+NUMELS+I), updated by MHVIS3',
        after=['sound_speed','viscosity_factor','adjusted_length','translation_stiffness','rotation_stiffness','global_force_moment[24]'])
    p.write_text(json.dumps(d,indent=2)+'\n')
    relative='engine/source/elements/shell/coque/cdt3.F'
    path=build_root/relative;before=path.read_bytes()
    identity=constant_provenance(source(vendor,relative),before)
    text=before.decode()
    declaration='      INTEGER  J, I, IDT'
    if text.count(declaration)!=1 or text.count('      RETURN')!=1:raise ValueError('CDT observation anchors changed')
    text=text.replace(declaration,'      INTEGER MINIQA_CDT_UNIT,MINIQA_CDT_I\n'+declaration)
    block='''C     MINIQA observation only: actual default shell timestep and stiffness.
      IF(ISMSTR==4.AND.NCYCLE<=5)THEN
!$OMP CRITICAL(MINIQA_FABRIC58_CDT)
        OPEN(NEWUNIT=MINIQA_CDT_UNIT,FILE='miniqa_fabric58_cdt.txt',
     .    STATUS='UNKNOWN',POSITION='APPEND',ACTION='WRITE')
        DO MINIQA_CDT_I=JFT,JLT
          WRITE(MINIQA_CDT_UNIT,'(*(ES26.17E3,1X))')
     .      DBLE(NGL(MINIQA_CDT_I)),DBLE(NCYCLE),
     .      ALDT(MINIQA_CDT_I),DT(MINIQA_CDT_I),
     .      STI(MINIQA_CDT_I),STIR(MINIQA_CDT_I)
        ENDDO
        CLOSE(MINIQA_CDT_UNIT)
!$OMP END CRITICAL(MINIQA_FABRIC58_CDT)
      ENDIF
'''
    text=text.replace('      RETURN',block+'      RETURN')
    (root/'cdt').mkdir();(root/'cdt/before.F').write_bytes(before)
    path.write_text(text);(root/'cdt/instrumented.F').write_text(text)
    (root/'cdt/prepare.json').write_text(json.dumps(dict(commit=COMMIT,material=58,source=relative,compatibility=identity,source_sha256=hashlib.sha256(text.encode()).hexdigest()),indent=2)+'\n')
    print('Prepared original LAW58 combined quad runtime observations')


def prepare(vendor, build_root, root):
    """Restore every already-backed-up source if preparation cannot finish."""
    try:
        _prepare(vendor,build_root,root)
    except Exception:
        paths=dict(cforc='engine/source/elements/shell/coque/cforc3.F',
                   mhvis='engine/source/airbag/mhvis3.F',
                   cdt='engine/source/elements/shell/coque/cdt3.F')
        for name,relative in paths.items():
            backup=root/name/'before.F'
            if backup.exists():
                path=build_root/relative;path.write_bytes(backup.read_bytes());path.touch()
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['vendor','build_root','root']:p.add_argument(n,type=Path)
    a=p.parse_args();prepare(a.vendor,a.build_root,a.root)
