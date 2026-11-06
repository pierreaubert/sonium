"""Compile the active ordinary-shell MULAWC membrane viscosity and work blocks."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from probe_opencourant_fabric_reference import COMMIT
from probe_opencourant_qbat_velocity import constant_provenance


def probe(vendor, build_root, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    path = 'engine/source/materials/mat_share/mulawc.F90'
    raw = subprocess.check_output(['git', '-C', str(vendor), 'show', f'{COMMIT}:{path}'])
    source = raw.decode()
    constants_path = 'common_source/modules/constant_mod.F'
    constants = subprocess.check_output(['git', '-C', str(vendor), 'show', f'{COMMIT}:{constants_path}'])
    provenance = constant_provenance(constants, (build_root / constants_path).read_bytes())
    def block(start, end):
        a = source.index(start)
        return source[a:source.index(end, a)]
    old_work = block('          degmb(1:jlt) = for(1:jlt,1)*exx', '          degfx(1:jlt) =')
    viscosity = block('          fact = onep414*dm', '          for(1:jlt,1)=for(1:jlt,1)*off')
    new_work = block('          degmb(1:jlt) = degmb(1:jlt)+ for', '          degfx(1:jlt) = degfx')
    inverse = next(line for line in source.splitlines() if 'dtinv = dt1 / max(dt1**2,em20)' in line)
    # These are unchanged source statements. Caller scope: active/off=1,
    # damage scale=1, AREL=0, LAW19 NPT1, no external material damping model.
    wrapper = '''program tr3_viscosity
use constant_mod, only: half, third, em20, onep414
implicit none
integer, parameter :: wp=kind(1d0),jlt=1
integer :: status
real(wp) :: for(1,5),current(1,5),exx(1),eyy(1),exy(1),eyz(1),exz(1)
real(wp) :: area(1),ssp(1),rho(1),visc(1),degmb(1),eint,dt1,dtinv,dm,fact,thickness
 do
 read(*,*,iostat=status)dt1,dm,area,rho,ssp,thickness,for,current,exx,eyy,exy,eyz,exz
 if(status<0)exit
 if(status/=0)stop 1
''' + old_work + '\nfor=current\n' + inverse + '\n' + viscosity + new_work + '''
eint=degmb(1)*half*(area(1)*thickness)
write(*,'(*(ES26.17E3,1X))')for,visc,eint
enddo
end program
'''
    file = scratch / 'oracle.F90'
    file.write_text(wrapper)
    flags = ['-O0', '-ffp-contract=off', '-fcheck=all', '-I' + str(build_root / 'build/CMakeFiles/modules')]
    exe = scratch / 'oracle'
    subprocess.run(['gfortran', *flags, str(file), '-o', str(exe)], check=True)
    dependency = Path('crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/tr3_runtime_source.json.gz')
    base = json.loads(gzip.decompress(dependency.read_bytes()))
    if base['commit'] != COMMIT or len(base['controls']) != 972:
        raise ValueError('TR3 dependency changed')
    controls = []
    for c in base['controls']:
        for damping in [0., .25, .5]:
            controls.append(dict(dt=c['dt'], damping=damping, area=c['geometry_fields'][15], density=8e-7,
                                 sound_speed=(.38/(1-.35*.35)/8e-7)**.5, thickness=.3,
                                 old_stress=c['stress'], material_stress=[-.013,.025,.006,-.002,.003],
                                 increment=c['strain'][:5]))
    # Zero and very small steps exercise the original regularized inverse,
    # which is dt/max(dt^2,1e-20), rather than an unconditional reciprocal.
    for dt in [0., 1e-14, 1e-12, 1e-10, 1e-8]:
        c = dict(controls[4]); c.update(dt=dt, increment=[.01,-.02,.03,.004,-.005])
        controls.append(c)
    text = '\n'.join(' '.join(format(v,'.17g') for v in [c['dt'],c['damping'],c['area'],c['density'],c['sound_speed'],c['thickness'],*c['old_stress'],*c['material_stress'],*c['increment']]) for c in controls)+'\n'
    (scratch/'inputs.txt').write_text(text)
    result = subprocess.check_output([str(exe)],input=text,text=True)
    (scratch/'output.txt').write_text(result)
    rows=result.splitlines()
    if len(rows)!=len(controls):raise ValueError('Incomplete viscosity controls')
    for c,row in zip(controls,rows,strict=True):
        values=list(map(float,row.split()))
        if len(values)!=7:raise ValueError('Viscosity output layout changed')
        c.update(stress=values[:5],coefficient=values[5],work=values[6])
    doc=dict(commit=COMMIT,full_case_qualified=False,
             scope='MULAWC ordinary LAW19 NPT1 membrane viscosity and old/new reported work blocks; active,AREL0,no damage; no constitutive history or full transient qualification.',
             sources=[dict(path=path,sha256=hashlib.sha256(raw).hexdigest()),dict(path=constants_path,sha256=hashlib.sha256(constants).hexdigest())],
             constants=provenance,dependency=dict(path=str(dependency),sha256=hashlib.sha256(dependency.read_bytes()).hexdigest()),
             wrapper_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
             input_sha256=hashlib.sha256(text.encode()).hexdigest(),output_sha256=hashlib.sha256(result.encode()).hexdigest(),
             compiler_flags=flags,compiler_version=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],controls=controls)
    output.write_bytes(gzip.compress(json.dumps(doc,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    print(f'{len(controls)} source viscosity/work controls retained')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build_root','scratch','output']:p.add_argument(name,type=Path)
    a=p.parse_args();probe(a.vendor,a.build_root,a.scratch,a.output)
