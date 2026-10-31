"""Probe the unmodified original TIME and SENS sensor routines."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('vendor', type=Path)
parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] /
                    'crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5/sensor_reference.json')
args = parser.parse_args()
sources = [args.vendor / 'engine/source/tools/sensor' / name
           for name in ['sensor_time.F', 'sensor_sens.F']]
times = [0., .49, .5, .5001, .999, 1., 1.0001, 1.001, 1.017]
module = '''module sensor_mod
implicit none
real(8), parameter :: INFINITY=1d20
real(8) :: TT
integer :: ISPMD=0, IOUT=6, ISTDO=6
type sensor_str_
 integer :: SENS_ID=0, STATUS=0, IPARAM(2)=0
 real(8) :: TSTART=1d20, TDELAY=0d0, VALUE=1d20
end type
end module
'''
driver = '''program driver
use sensor_mod
implicit none
type(sensor_str_) :: sensors(3)
integer :: i
real(8) :: dt
sensors(1)%sens_id=2
sensors(2)%sens_id=3
sensors(3)%sens_id=5
sensors%tdelay=.5d0
sensors(2)%iparam=[1,0]
do i=1,9
 read(*,*)TT,dt
 call sensor_time(sensors(1),TT,dt)
 call sensor_time(sensors(3),TT,dt)
 call sensor_sens(3,sensors,2)
 write(*,'(A,3I4,ES25.16)') 'PROBE ',sensors(1)%status,sensors(2)%status,sensors(3)%status,sensors(2)%tstart
enddo
end program
'''
with tempfile.TemporaryDirectory(prefix='activation-sensors-') as tmp:
    root = Path(tmp)
    (root / 'sensor_mod.f90').write_text(module)
    (root / 'driver.f90').write_text(driver)
    for name in ['com04_c.inc', 'com08_c.inc', 'units_c.inc', 'task_c.inc',
                 'comlock.inc', 'lockon.inc', 'lockoff.inc']:
        (root / name).write_text('')
    (root / 'implicit_f.inc').write_text('      implicit none\n')
    subprocess.run(['gfortran', '-cpp', '-Dmy_real=real(kind=8)', '-ffixed-line-length-none',
                    '-I', str(root), str(root/'sensor_mod.f90'), *map(str, sources),
                    str(root/'driver.f90'), '-o', str(root/'probe')], cwd=root, check=True,
                   capture_output=True, text=True)
    result = subprocess.run([str(root/'probe')], input=''.join(f'{t:.17g} 0.01\n' for t in times),
                            text=True, capture_output=True, check=True)
    records = []
    for t, line in zip(times, (line for line in result.stdout.splitlines() if line.startswith('PROBE'))):
        fields = line.split()[1:]
        records.append({'time':t, 'dt':.01, 'status':list(map(int, fields[:3])),
                        'window_start':None if float(fields[3])>=1e20 else float(fields[3])})
    assert len(records) == len(times)
    args.output.write_text(json.dumps({'verified':False, 'description':'Original sensor routines, only I/O/common-block environment stubbed; not transient parity.',
                           'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                           'records':records}, indent=2)+'\n')
    print(f'{len(records)} original sensor observations retained')
