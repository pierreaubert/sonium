"""Compile unmodified S8ZFINT3 to check HA8 forces and point averaging."""
import argparse
import gzip
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import re
import subprocess

from probe_type25_ha8_operator import COMMIT, jacobian

SOURCE = 'engine/source/elements/solid/solide8z/s8zfint3.F'


def probe(vendor, derivatives, scratch, output, include_bulk=False, seeded=False):
    scratch.mkdir(parents=True, exist_ok=False)
    raw = subprocess.check_output(['git', '-C', str(vendor), 'show', f'{COMMIT}:{SOURCE}'])
    source = '\n'.join(s for s in raw.decode().splitlines() if not s.startswith('Copyright>'))+'\n'
    replacements = {
        'implicit_f.inc': '      IMPLICIT DOUBLE PRECISION (A-H,O-Z)\n'
                          '      PARAMETER (ZERO=0D0,THIRD=1D0/3D0,ZEP3=.3D0)',
        'mvsiz_p.inc': '      INTEGER MVSIZ\n      PARAMETER (MVSIZ=1)',
        'scr18_c.inc': '',
    }
    for name, value in replacements.items():
        source, n = re.subn(r'^#include\s+"'+re.escape(name)+'"', lambda _: value, source, flags=re.M)
        assert n == 1, name
    source = source.replace('my_real', 'DOUBLE PRECISION')
    (scratch/'routine.f').write_text(source)
    first = source.index('      SUBROUTINE S8ZFINT3(')
    signature = source[first:source.index('C---', first)]
    names = re.findall(r'\b[A-Z][A-Z0-9_]*\b', ''.join(line[6:] for line in signature.splitlines()))[2:]
    integers = {'ICP','G_PLA','G_EPSD','IEXPAN','NEL','IDEG','MTN','ISMSTR','NODADT_THERM','G_WPLA_FLAG'}
    real = [n for n in names if n not in integers]
    assert len(names) == len(set(names)) and names[:2] == ['SIG','SIGOR'] and names[-1] == 'G_WPLA_FLAG'
    lines = ['program oracle','implicit none','integer :: record_index']
    lines += [f'integer :: {n}(1)' for n in sorted(integers)]
    lines += [f'real(8) :: {n}(1,6)' for n in real]
    inputs = json.loads(gzip.decompress(derivatives.read_bytes()) if derivatives.suffix=='.gz'
                        else derivatives.read_text())['records']
    records = []
    input_rows = []
    input_names = None
    for index, entry in enumerate(inputs):
        for activity, seed_index in product([1., .4], range(2 if seeded else 1)):
            values = {}
            def setv(name, value, column=1):
                values[f'{name}(1,{column})'] = value
            _, center_det, _, _ = jacobian(entry['coordinates'], [0.,0.,0.])
            centroid_volume = 8*center_det
            stress = [.2, .1, -.1, .05, -.03, .04]
            for i, value in enumerate(stress, 1):
                setv('SIG', value, i);setv('SIGOR', value, i)
            for name, value in entry['derivatives'].items():setv(name, value)
            for name, value in [('VOL',entry['volume']),('VOLG',centroid_volume),('OFF',activity),
                                ('VOL0',.8*entry['volume']),('VOL0G',.85*centroid_volume),
                                ('EINT',2.5),('RHO',3e-6),('DEFP',.04),('QVIS',.02)]:setv(name,value)
            if include_bulk: setv('Q',.02)  # Raw point Q drives QM; QVIS separately drives force.
            seed = [[math.sin(3*n+d+.17) if seed_index else 0. for d in range(3)] for n in range(8)]
            if seeded:
                for n in range(8):
                    for d in range(3): setv(f'F{d+1}{n+1}',seed[n][d])
            if input_names is None: input_names = list(values)
            assert input_names == list(values)
            input_rows.append(' '.join(f'{value:.17e}' for value in values.values()))
            forces = [f'F{d}{n}(1,1)' for n in range(1,9) for d in range(1,4)]
            fields = forces+[f'SIGM(1,{i})' for i in range(1,7)]+['EINTM(1,1)','RHOM(1,1)','DEFPM(1,1)']
            if include_bulk: fields.append('QM(1,1)')
            records.append(dict(operator_record=index,activity=activity,stress=stress,
                                bulk_viscosity=.02,centroid_volume=centroid_volume,
                                current_volume=entry['volume'],reference_volume=.8*entry['volume'],
                                global_reference_volume=.85*centroid_volume,specific_energy=2.5,density=3e-6,plastic_strain=.04))
            if seeded: records[-1]['force_seed'] = seed
    lines += [f'do record_index=1,{len(records)}'] + [f'{n}=0' for n in names]
    lines += ['ICP=2','G_PLA=1','NEL=1','MTN=2','ISMSTR=2',
              'read(*,*) &\n'+', &\n'.join(input_names),
              'call S8ZFINT3( &\n'+', &\n'.join(names)+')',
              "write(*,'(*(ES26.17E3,1X))') &\n"+', &\n'.join(fields),
              'end do','end program']
    (scratch/'inputs.txt').write_text('\n'.join(input_rows)+'\n')
    wrapper=scratch/'wrapper.f90';wrapper.write_text('\n'.join(lines)+'\n')
    exe=scratch/'oracle'
    subprocess.run(['gfortran','-O0','-ffixed-line-length-none','-ffree-line-length-none','-fcheck=all',
                    str(scratch/'routine.f'),str(wrapper),'-o',str(exe)],check=True)
    with (scratch/'inputs.txt').open() as stream:
        result=subprocess.check_output([str(exe)],stdin=stream,text=True)
    (scratch/'outputs.txt').write_text(result)
    rows=result.splitlines();assert len(rows)==len(records)
    for entry,line in zip(records,rows):
        numbers=list(map(float,line.split()));assert len(numbers)==(34 if include_bulk else 33) and all(map(math.isfinite,numbers))
        entry['forces']=[numbers[i:i+3] for i in range(0,24,3)]
        entry['mean_stress_contribution']=numbers[24:30]
        entry['mean_specific_energy_contribution'],entry['mean_density_contribution'],entry['mean_plastic_strain_contribution']=numbers[30:33]
        if include_bulk:
            entry['raw_point_bulk_pressure']=.02
            entry['mean_bulk_pressure_contribution']=numbers[33]
    document=json.dumps(dict(verified=False,stage='compiled HA8 force/averaging component, not full-case qualification',
        source_commit=COMMIT,source_file=SOURCE,source_sha256=hashlib.sha256(raw).hexdigest(),
        derivative_fixture_sha256=hashlib.sha256(derivatives.read_bytes()).hexdigest(),
        wrapper_sha256=hashlib.sha256(wrapper.read_bytes()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],records=records),indent=2)+'\n'
    output.write_bytes(gzip.compress(document.encode(),mtime=0) if output.suffix=='.gz' else document.encode())
    print(f'{len(records)} compiled force/averaging records retained')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','derivatives','scratch','output']:parser.add_argument(name,type=Path)
    parser.add_argument("--include-bulk",action="store_true")
    parser.add_argument("--seeded",action="store_true")
    args=parser.parse_args();probe(args.vendor,args.derivatives,args.scratch,args.output,args.include_bulk,args.seeded)
