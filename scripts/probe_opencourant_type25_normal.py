"""Compile unchanged I25FOR3 normal-force blocks in a scalar contact harness."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('vendor', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
source = args.vendor / 'engine/source/interfaces/int25/i25for3.F'
text = source.read_text()
history = text[text.index('          IF(TT /= ZERO)THEN'):]
history = history[:history.index('c            if(itab')]
force = text.split('      ELSEIF(IVIS2/=-1)THEN ! NO ADHESION CASE\n', 1)[1].split('      ELSE ! ADHESION CASE', 1)[0]
energy = text[text.index('      DO I=1,JLT\n        IF(PENE(I) == ZERO)CYCLE\n        ECONTT'):]
energy = energy[:energy.index('      END DO') + len('      END DO')]
damping = text.split('        ELSEIF(IVIS2==1)THEN', 1)[1]
mass = damping[damping.index('          DO I=1,JLT'):damping.index('          ENDDO') + len('          ENDDO')]
visc = damping.split('          IF(KDTINT==0.AND.(IDTMINS/=2.AND.IDTMINS_INT==0))THEN\n', 1)[1].split('          ELSE', 1)[0]
blocks = [history, force, energy, mass, visc]
header = '''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER, PARAMETER :: JLT=1
      INTEGER I,N,IX1(1),IX2(1),IX3(1),IX4(1)
      REAL*8, PARAMETER :: ZERO=0D0,HALF=.5D0,TWO=2D0,
     . EM30=1D-30
      REAL*8 PENE(1),VN(1),STIF(1),STIF0(1),DPENE(1),
     . PENE_OLD(2,1),STIF_OLD(2,1),FNI(1),H1(1),H2(1),
     . H3(1),H4(1),MS(4),MSI(1),VIS2(1),FF(1),VISCFFRIC(1),
     . TT,DT1,EPP,RP1,RP2,STIGLO,ECONTT,MAS2,FAC,VIS,VISC,
     . DT1INV,SPRING
      READ(*,*)PENE,VN,STIF,MSI,VISC,DT1,EPP,TT
      READ(*,*)PENE_OLD,STIF_OLD,MS,H1,H2,H3,H4
      STIF0=STIF;FNI=0;FF=0;VISCFFRIC=0;ECONTT=0
      STIGLO=0;IX1=1;IX2=2;IX3=3;IX4=4;N=1;DT1INV=1/DT1
      DO I=1,JLT
        IF(PENE(I)==ZERO)CYCLE
        DPENE(I)=MAX(ZERO,-VN(I)*DT1)
'''
program = header + history + '      ENDDO\n' + force + energy + '\n      SPRING=STIF(1)\n' + mass + '\n' + visc + '''
      WRITE(*,'(6ES25.16)')-FNI,ECONTT,FF,
     . PENE_OLD(1,1),STIF_OLD(1,1),SPRING
      END
'''
records = []
with tempfile.TemporaryDirectory(prefix='type25-normal-') as tmp:
    root = Path(tmp)
    (root / 'probe.f').write_text(program)
    subprocess.run(['gfortran', '-ffixed-line-length-none', str(root/'probe.f'), '-o', str(root/'probe')], check=True)
    for startup in [True, False]:
        for penetration, velocity in [(0., -1.), (.2, -1.), (.105, -1.), (.05, 100.), (.2, 0.), (.2, -20.)]:
            masses = [2., 3., 5., 11.]
            weights = [.1, .2, .3, .4]
            params = [penetration, velocity, 200., 2., .05, .01, 1e-12, 0. if startup else 1.]
            # Fortran column-major current then previous slots.
            state = [.15, .1, 150., 100.]
            data = ' '.join(map(str, params))+'\n'+' '.join(map(str, state+masses+weights))+'\n'
            result = list(map(float, subprocess.run([str(root/'probe')], input=data, text=True, capture_output=True, check=True).stdout.split()))
            assert len(result) == 6
            records.append(dict(startup=startup, penetration=penetration, normal_velocity=velocity,
                main_masses=masses, weights=weights, expected_secondary_force=result[0],
                expected_energy=result[1], expected_damping_force=result[2],
                expected_current_penetration=result[3], expected_current_stiffness=result[4]))
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(dict(verified=False,
    description='Unchanged I25FOR3 positive-owner history, nonadhesive force, energy and IVIS2=1 damping blocks; scalar harness only, no search or full contact parity claim.',
    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    block_sha256=[hashlib.sha256(b.encode()).hexdigest() for b in blocks], records=records), indent=2)+'\n')
print(f'Retained {len(records)} I25FOR3 normal-force probes')
