"""Compile pinned SRHO3's active Lagrangian HA8 density branch."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from probe_type25_ha8_operator import COMMIT


def probe(vendor, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    path = 'engine/source/elements/solid/solide/srho3.F'
    raw = subprocess.check_output(['git', '-C', str(vendor), 'show', f'{COMMIT}:{path}'])
    source = '\n'.join(s for s in raw.decode().splitlines() if not s.startswith('Copyright>')) + '\n'
    replacements = {
        'implicit_f.inc': '      IMPLICIT DOUBLE PRECISION (A-H,O-Z)\n      PARAMETER (ZERO=0D0,ONE=1D0,HALF=.5D0,EM30=1D-30)',
        'param_c.inc': '      INTEGER NPROPM,NUMMAT\n      PARAMETER (NPROPM=23,NUMMAT=1)',
        'mvsiz_p.inc': '      INTEGER MVSIZ\n      PARAMETER (MVSIZ=1)',
        'com08_c.inc': '      PARAMETER (DT1=.03D0,TT=1D0)',
        'impl1_c.inc': '      INTEGER ISMDISP,IMPL_S,ILINE\n      PARAMETER (ISMDISP=0,IMPL_S=0,ILINE=0)',
        'com01_c.inc': '      INTEGER N2D\n      PARAMETER (N2D=0)',
        'inter22.inc': '      INTEGER INT22\n      PARAMETER (INT22=0)',
        'scr05_c.inc': '      INTEGER IRESP\n      COMMON /QARESP/ IRESP',
        'comlock.inc': '', 'scr06_c.inc': '', 'com04_c.inc': '',
    }
    for name, replacement in replacements.items():
        source, count = re.subn(r'^#include\s+"' + re.escape(name) + '"', lambda _: replacement, source, flags=re.M)
        assert count == 1
    source = source.replace('my_real', 'DOUBLE PRECISION')
    (scratch / 'routine.f').write_text(source)
    # Inactive ALE/contact modules retain the full routine's type requirements.
    stubs = '''module message_mod
integer, parameter :: ANINFO=0
contains
subroutine ANCMSG(MSGID,ANMODE,I1,R1)
integer :: MSGID,ANMODE,I1
real(8) :: R1
error stop 'unexpected message branch'
end subroutine
end module
module ale_mod
type global_type
integer :: INCOMP=0
end type
type ale_type
type(global_type) :: GLOBAL
end type
type(ale_type) :: ALE
end module
module i22bufbric_mod
type poly_type
real(8) :: DDVOL=0
end type
type brick_type
integer :: mainID=1
type(poly_type) :: POLY(1)
real(8) :: vnew_scell=0,vold_scell=0
end type
type(brick_type) :: BRICK_LIST(1,1)
end module
subroutine ARRET(code)
integer :: code
error stop 'unexpected ARRET'
end subroutine
'''
    (scratch / 'stubs.f90').write_text(stubs)
    lines = ['program oracle', 'implicit none',
             'real(8) :: PM(23,1),VOLO(1),RHON(1),EINT(1),DIVDE(1),FLUX(1,6),FLU1(1),VOLN(1)',
             'real(8) :: DVOL(1),OFF(1),TAG22(1),VOLDP(1),VOL0DP(1),AMU(1),OFFG(1)',
             'integer :: NGL(1),MAT(1),IRESP', 'common /QARESP/ IRESP']
    records = []
    for response in [0, 1]:
        for reference in [1., 24.]:
            for previous_ratio in [.8, 1., 1.2]:
                for current_ratio in [.7, 1., 1.3]:
                    for scale in [.98, 1., 1.02]:
                        record = dict(response=response, reference=reference, old_density=2.7e-6/previous_ratio,
                                      current_volume=reference*current_ratio, scale=scale, initial_density=2.7e-6,
                                      old_specific_energy=2.)
                        records.append(record)
                        lines += ['PM=0', 'PM(1,1)=2.7D-6', 'NGL=1', 'MAT=1', f'IRESP={response}',
                                  'OFF=1', 'OFFG=1', 'TAG22=0', 'FLUX=0', 'FLU1=0', 'DIVDE=.01D0', 'AMU=0']
                        for name, value in [('VOLO',reference*scale),('VOL0DP',reference*scale),
                                            ('VOLN',reference*current_ratio),('VOLDP',reference*current_ratio),
                                            ('RHON',record['old_density']),('EINT',2./scale)]:
                            lines.append(f'{name}={value:.17e}'.replace('e','D'))
                        lines += ['call SRHO3(PM,VOLO,RHON,EINT,DIVDE,FLUX,FLU1,VOLN,DVOL,NGL,MAT,OFF, &',
                                  '0,TAG22,VOLDP,VOL0DP,AMU,OFFG,1,2,0,2,0,1,1,6,0)',
                                  "write(*,'(*(ES26.17E3,1X))') RHON,DVOL,EINT,VOLO,VOL0DP,AMU"]
    lines.append('end program')
    wrapper = scratch / 'wrapper.f90'; wrapper.write_text('\n'.join(lines)+'\n')
    exe = scratch / 'oracle'
    subprocess.run(['gfortran','-O0','-ffixed-line-length-none','-ffree-line-length-none','-fcheck=all',
                    '-J',str(scratch),str(scratch/'stubs.f90'),str(scratch/'routine.f'),str(wrapper),'-o',str(exe)],check=True)
    rows = subprocess.check_output([str(exe)],text=True).splitlines()
    assert len(rows)==len(records)
    for record,line in zip(records,rows):
        values=list(map(float,line.split()));assert len(values)==6
        record.update(zip(['density','volume_increment','total_energy','reference_volume','response_reference_volume','compression'],values))
    output.write_text(json.dumps(dict(verified=False,stage='compiled active HA8 density component; not transient parity',
        source_commit=COMMIT,source_file=path,source_sha256=hashlib.sha256(raw).hexdigest(),
        wrapper_sha256=hashlib.sha256(wrapper.read_bytes()).hexdigest(),stubs_sha256=hashlib.sha256(stubs.encode()).hexdigest(),
        executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],records=records),indent=2)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','scratch','output']:parser.add_argument(name,type=Path)
    args=parser.parse_args();probe(args.vendor,args.scratch,args.output)
