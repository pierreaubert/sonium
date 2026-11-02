"""Compile the pinned HA8 derivative routine as an adaptive-Poisson component oracle."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

COMMIT = '33e685176cccf0c539a3ce07aa2096985a284e2a'
SOURCE = 'engine/source/elements/solid/solide8z/s8zderim3.F'
NODES = [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),
         (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]


def jacobian(x, q):
    d = [[s[i] * math.prod(1+s[j]*q[j] for j in range(3) if j != i)/8
          for i in range(3)] for s in NODES]
    a = [[sum(x[n][i]*d[n][j] for n in range(8)) for j in range(3)] for i in range(3)]
    # Cyclic row/column minors already include the cofactor sign.
    cof = [[a[(i+1)%3][(j+1)%3]*a[(i+2)%3][(j+2)%3]
            - a[(i+1)%3][(j+2)%3]*a[(i+2)%3][(j+1)%3]
            for j in range(3)] for i in range(3)]
    det = sum(a[0][j]*cof[0][j] for j in range(3))
    inv = [[cof[j][i]/det for j in range(3)] for i in range(3)]
    return a, det, inv, d


def probe(vendor, scratch, output, source_gauss=False):
    scratch.mkdir(parents=True, exist_ok=False)
    raw = subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{SOURCE}'])
    point = 1/math.sqrt(3)
    caller_metadata = None
    if source_gauss:
        path = 'engine/source/elements/solid/solide8z/s8zforc3.F'
        caller = subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{path}'])
        table = caller.decode().split('DATA A_GAUSS /',1)[1].split('/',1)[0]
        value = re.search(r'0\.577350269189625D0', table).group()
        point = float(value.replace('D','e'))
        caller_metadata = dict(path=path,sha256=hashlib.sha256(caller).hexdigest(),gauss_point=point)
    original = raw.decode()
    source = '\n'.join(line for line in original.splitlines() if not line.startswith('Copyright>'))+'\n'
    replacements = {
        'implicit_f.inc': '      IMPLICIT DOUBLE PRECISION (A-H,O-Z)\n'
                          '      PARAMETER (ZERO=0D0,ONE=1D0,TWO=2D0,\n'
                          '     . THIRD=1D0/3D0,HUNDRED28=128D0)',
        'comlock.inc': '',
        'mvsiz_p.inc': '      INTEGER MVSIZ\n      PARAMETER (MVSIZ=1)',
        'scr17_c.inc': '      INTEGER IDTS6\n      PARAMETER (IDTS6=0)',
        'impl1_c.inc': '      INTEGER IMPL_S\n      PARAMETER (IMPL_S=0)',
    }
    for include, replacement in replacements.items():
        source, count = re.subn(r'^#include\s+"'+re.escape(include)+'"', lambda _: replacement,
                               source, flags=re.M)
        assert count == 1, include
    source = source.replace('my_real', 'DOUBLE PRECISION')
    (scratch/'routine.f').write_text(source)
    signature = source[source.index('      SUBROUTINE S8ZDERIM3('):source.index('C---',source.index('      SUBROUTINE S8ZDERIM3('))]
    names = re.findall(r'\b[A-Z][A-Z0-9]*\b', ''.join(line[6:] for line in signature.splitlines()))[2:]
    assert names[:4] == ['OFFG','OFF','VOL','NGL'] and names[-1] == 'JHBE'
    assert len(names) == len(set(names))
    integers = {'NGL','IDEG','ICP','NEL','MTN','ISMSTR','JHBE'}
    real = [n for n in names if n not in integers]
    # All real arguments use the same contiguous scalar/array backing. The
    # source's MVSIZ=1 view preserves column-major modal storage exactly.
    lines = ['program oracle','implicit none','integer :: NGL(1),IDEG(1),ICP,NEL,MTN,ISMSTR,JHBE']
    lines += [f'real(8) :: {name}(1,4)' for name in real]
    fields = [prefix+str(n) for prefix in ('PX','PY','PZ','PXY','PYX','PXZ','PZX','PYZ','PZY','BXY','BXZ','BYX','BYZ','BZX','BZY') for n in range(1,9)]
    records = []
    for poisson in (0., .15, .49, .5):
        for label, x in [('cube',[list(s) for s in NODES]),
                         ('warped',[[2*r+.1*s*t,3*s+.2*r*t,4*t+.3*r*s] for r,s,t in NODES])]:
            center_j, _, center_inv, d = jacobian(x,[0,0,0])
            center = [[sum(center_inv[j][i]*d[n][j] for j in range(3)) for i in range(3)] for n in range(8)]
            modes = [[s*t,r*t,r*s,r*s*t] for r,s,t in NODES]
            h = [[sum(x[n][i]*modes[n][m] for n in range(8)) for m in range(4)] for i in range(3)]
            for t in (-point,point):
                for s in (-point,point):
                    for r in (-point,point):
                        _, det, inv, _ = jacobian(x,[r,s,t])
                        values = {name:[[0.]*4] for name in real}
                        def setv(name, value, column=0): values[name][0][column]=value
                        for name, value in [('NU',poisson),('KSI',r),('ETA',s),('ZETA',t),('WI',1.),('OFFG',1.),('VOLDP',det),('SMAX',1.),('DELTAX',1e30)]: setv(name,value)
                        for i, axis in enumerate('XYZ'):
                            for n in range(4):
                                setv(f'P{axis}C{n+1}',center[n][i])
                            for m in range(4):setv(f'H{axis}',h[i][m],m)
                            for j in range(3):
                                setv(f'CJ{3*j+i+1}',8*center_j[i][j])
                                setv(f'JACI{3*i+j+1}',inv[j][i]/8)
                        for n in range(4):
                            for m in range(4):setv(f'PX{n+1}H{m+1}',sum(center[n][i]*h[i][m] for i in range(3)))
                        lines += ['NGL=1','IDEG=0','ICP=2','NEL=1','MTN=2','ISMSTR=0','JHBE=14']
                        for name, val in values.items():
                            lines.append(f'{name}=0D0')
                            for column,v in enumerate(val[0]):
                                if v: lines.append(f'{name}(1,{column+1})={v:.17e}'.replace('e','D'))
                        lines.append('call S8ZDERIM3( &\n'+', &\n'.join(names)+')')
                        lines.append("write(*,'(*(ES26.17E3,1X))') &\n"+', &\n'.join(f'{name}(1,1)' for name in fields))
                        records.append({'case':label,'poisson':poisson,'coordinates':x,'natural':[r,s,t],'volume':det})
    lines.append('end program')
    (scratch/'wrapper.f90').write_text('\n'.join(lines)+'\n')
    exe=scratch/'oracle'
    subprocess.run(['gfortran','-O0','-ffixed-line-length-none','-ffree-line-length-none',
                    '-fcheck=all',str(scratch/'routine.f'),str(scratch/'wrapper.f90'),'-o',str(exe)],check=True)
    stdout=subprocess.check_output([str(exe)],text=True)
    rows=stdout.splitlines()
    assert len(rows)==len(records)
    for record,line in zip(records,rows):
        values=list(map(float,line.split()))
        assert len(values)==len(fields) and all(map(math.isfinite,values))
        record['derivatives']=dict(zip(fields,values))
    result = {'verified':False,'stage':'compiled local derivative component oracle, not transient parity',
        'source_commit':COMMIT,'source_file':SOURCE,'source_sha256':hashlib.sha256(raw).hexdigest(),
        'isolated_source_sha256':hashlib.sha256(source.encode()).hexdigest(),
        'wrapper_sha256':hashlib.sha256((scratch/'wrapper.f90').read_bytes()).hexdigest(),
        'compiler':subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        'executable_sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),
        'scope':'ICP=2, nu_eff=0/.15/.49/.5, ISMSTR=0, JHBE=14; source executable arithmetic unchanged',
        'records':records}
    if caller_metadata is not None:
        result['original_caller'] = caller_metadata
    output.write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('vendor',type=Path);p.add_argument('scratch',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--source-gauss',action='store_true')
    a=p.parse_args();probe(a.vendor,a.scratch,a.output,a.source_gauss)
