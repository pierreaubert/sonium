"""Compile the original MMAIN response-zero pressure choice on captured HA8 states."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from probe_type25_ha8_operator import COMMIT


def probe(vendor, trace, provenance, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    main_path = 'engine/source/materials/mat_share/mmain.F90'
    law_path = 'engine/source/materials/mat/mat002/m2law.F'
    raw = {path: subprocess.check_output(['git', '-C', str(vendor), 'show', f'{COMMIT}:{path}'])
           for path in [main_path, law_path]}
    text = raw[main_path].decode()
    start = text.index('          if((ale%global%incomp/=1.or.(jeul+jale)/=1).and.jlag/=0.and.n2d==0.and.jsph==0.and.iresp==1&')
    end = text.index('! --------------------------------------------------------', start)
    branch = text[start:end]
    pressure = next(line for line in raw[law_path].decode().splitlines() if 'PNEW(I)  = BULK*AMU(I)' in line)
    header = '''program oracle
implicit none
integer, parameter :: nel=1
integer :: i, status, jeul,jale,jlag,n2d,jsph,iresp,impl_s,ismstr,mtn
real(8), parameter :: one=1d0, bulk=70d0/3d0
type global_type
 integer :: incomp=0
end type
type ale_type
 type(global_type) :: global
end type
type point_type
 real(8) :: rho(1),off(1)
end type
type(ale_type) :: ale
type(point_type) :: lbuf
real(8) :: rho0(1),r4_amu(1),amu(1),df(1),pnew(1)
jeul=0;jale=0;jlag=1;n2d=0;jsph=0;iresp=0;impl_s=0;ismstr=2;mtn=2
lbuf%off=1d0
do
 read(*,*,iostat=status)lbuf%rho
 if(status<0)exit
 if(status/=0)stop 1
 rho0=2.7d-6;r4_amu=0d0;df=rho0/lbuf%rho
'''
    wrapper = scratch/'wrapper.f90'
    wrapper.write_text(header+branch+'do i=1,nel\n'+pressure+'\nend do\n'+
                       "write(*,'(*(ES26.17E3,1X))')amu,pnew\nend do\nend program\n")
    exe = scratch/'oracle'
    subprocess.run(['gfortran', '-O0', '-ffp-contract=off', '-frounding-math',
                    '-ffree-line-length-none', '-fcheck=all', str(wrapper), '-o', str(exe)], check=True)
    fields = json.loads(provenance.read_text())['instrumentation']['point_fields']
    records = []
    with trace.open() as stream:
        for line in stream:
            if not line.startswith('QAHA8_POINT '):
                continue
            parts = line.split()
            cycle = int(parts[1])
            if cycle not in [0, 1, 56, 57, 58, 60]:
                continue
            values = dict(zip(fields, map(float, parts[6:]), strict=True))
            assert values['DBLE(IRESP)'] == 0
            records.append(dict(cycle=cycle, brick=int(parts[2]), point=list(map(int, parts[3:6])),
                                density=values['LBUF%RHO(I)'], initial_density=2.7e-6,
                                response_mode=0, reference_volume=values['LBUF%VOL0DP(I)'],
                                current_volume=values['VOLN(I)']))
    assert len(records) == 5184
    inputs = ''.join(f'{record["density"]:.17e}\n' for record in records)
    (scratch/'inputs.txt').write_text(inputs)
    result = subprocess.check_output([str(exe)], input=inputs, text=True)
    (scratch/'outputs.txt').write_text(result)
    for record, row in zip(records, result.splitlines(), strict=True):
        compression, pressure_value = map(float, row.split())
        record.update(compression=compression, pressure=pressure_value)
    document = dict(verified=False, qualified=False, source_commit=COMMIT,
                    scope='Compiled unchanged MMAIN response-zero branch and M2LAW pressure assignment on actual original-engine point densities. No full-case qualification.',
                    source_sha256={path: hashlib.sha256(data).hexdigest() for path, data in raw.items()},
                    block_sha256=[hashlib.sha256(block.encode()).hexdigest() for block in [branch, pressure]],
                    trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
                    wrapper_sha256=hashlib.sha256(wrapper.read_bytes()).hexdigest(),
                    executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(), records=records)
    output.write_bytes(gzip.compress((json.dumps(document, indent=2)+'\n').encode(), mtime=0))
    print(f'{len(records)} original MMAIN pressure-caller controls retained')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['vendor', 'trace', 'provenance', 'scratch', 'output']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    probe(args.vendor, args.trace, args.provenance, args.scratch, args.output)
