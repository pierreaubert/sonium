"""Compile original MQVISCB bulk-pressure blocks with independent geometry lengths."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from probe_type25_ha8_operator import COMMIT


def probe(vendor, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    path = 'engine/source/materials/mat_share/mqviscb.F'
    raw = subprocess.check_output(['git', '-C', str(vendor), 'show', f'{COMMIT}:{path}'])
    source = raw.decode()
    length = source[source.index('      IF(N2D>0) THEN'):source.index('       !Numerical viscosity')]
    pressure = source[source.index('        QA =FACQ*GEO(14,PID(1))'):]
    pressure = pressure[:pressure.index('       ELSE')]
    assert pressure.count('QVIS(I)=') == 1
    header = '''      PROGRAM ORACLE
      IMPLICIT NONE
      INTEGER, PARAMETER :: NEL=1,N2D=0,NPG=8
      INTEGER I,PID(1),MT
      REAL*8, PARAMETER :: ZERO=0D0,ONE=1D0,TWO=2D0,EM20=1D-20,
     . REAL_ONE=1D0,REAL_THREE=3D0
      REAL*8 OFF(1),VOL(1),AIRE(1),DD(1),AL(1),AD(1),
     . GEO(172,1),RHO(1),RHOREF(1),NRHO(1),SSP(1),
     . VIS(1),DELTAX(1),QX(1),CX(1),QVIS(1),PSH(1),PM(88,1),DTMIN(1)
      REAL*8 FACPG,FACQ,QA,QB,QAA_0,QAA,CNS1_0,CNS2_0,CNS1,CNS2,VISI
      READ(*,*)VOL,DD,OFF,DELTAX,RHO
      GEO=0;GEO(14,1)=1.1D0;GEO(15,1)=.05D0;PID=1
      AIRE=1;RHOREF=2.7D-6;NRHO=2.7D-6;SSP=SQRT((1.333D0*35D0+70D0/3D0)/2.7D-6)
      FACQ=1;VISI=1;VIS=0;CX=0;MT=1;PM=0;AL=0;AD=0
'''
    wrapper = header + length + pressure + "      WRITE(*,'(3ES26.17E3)')AL,AD,QVIS\n      END\n"
    (scratch / 'oracle.f').write_text(wrapper)
    exe = scratch / 'oracle'
    subprocess.run(['gfortran', '-O0', '-ffixed-line-length-none', '-fcheck=all',
                    str(scratch / 'oracle.f'), '-o', str(exe)], check=True)
    records = []
    for volume in [0.125, 1., 15.625, 1000.]:
        for compression in [-0.5, 0., 0.5]:
            for activity in [1., 0.4, 0.]:
                for stability_length in [1., 7.]:
                    density = 2.7e-6 * 1.1
                    data = f'{volume} {compression} {activity} {stability_length} {density}\n'
                    values = list(map(float, subprocess.run([str(exe)], input=data,
                        capture_output=True, text=True, check=True).stdout.split()))
                    assert len(values) == 3
                    records.append(dict(current_point_volume=volume, compression_rate=compression,
                        activity=activity, timestep_length=stability_length, density=density,
                        viscosity_length=values[0], active_compression_rate=values[1],
                        bulk_pressure=values[2]))
    output.write_text(json.dumps(dict(verified=False,
        stage='MQVISCB active explicit bulk-pressure component; no full case qualification',
        source_commit=COMMIT, source_path=path, source_sha256=hashlib.sha256(raw).hexdigest(),
        unchanged_block_sha256=[hashlib.sha256(b.encode()).hexdigest() for b in [length, pressure]],
        wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(),
        executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(), records=records), indent=2)+'\n')
    print(f'{len(records)} source viscosity controls retained')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['vendor', 'scratch', 'output']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    probe(args.vendor, args.scratch, args.output)
