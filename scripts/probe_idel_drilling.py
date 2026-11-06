"""Compile pinned explicit TR3 drilling operators on every original IDEL triangle."""
import argparse
import gzip
import hashlib
import json
import math
import re
from pathlib import Path
import subprocess

from probe_opencourant_fabric_reference import COMMIT, routine


def sha(data):
    return hashlib.sha256(data).hexdigest()


def probe(vendor, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    paths = ['engine/source/elements/sh3n/coque3n/c3defo3.F',
             'engine/source/elements/sh3n/coque3n/c3fint3.F',
             'engine/source/elements/sh3n/coquedk/cncoef3.F']
    raw = [subprocess.check_output(['git', '-C', str(vendor), 'show', COMMIT+':'+p]) for p in paths]
    units = []
    for data, names in zip(raw, [('C3BRZ3', 'C3DERIRZ', 'C3BM0RZ', 'C3DEFRZ'), ('C3FINTRZ',), ('C3COEFRZ3',)]):
        for name in names:
            text = routine(re.sub(r'(?m)^ +END[ \t]*$', '      END', data.decode()), name)
            text = text.replace('INTEGER,PARAMETER :: MVSIZ=1', 'INTEGER,PARAMETER :: MVSIZ=1,IMPL_S=0')
            text = text.replace('EM20=1D-20', 'EM20=1D-20,EM01=.1D0,EM02=.01D0,\n     . ONE_OVER_6=1D0/6D0,KZ_TOL=0D0')
            units.append(text)
    wrapper = '''      PROGRAM DRILLING
      IMPLICIT NONE
      INTEGER I,J,K,STATUS
      DOUBLE PRECISION XL(3),AREA(1),X2(1),X3(1),Y3(1),
     . NORMAL(3),R(3,3),V(3),GRAD(3),DT,THK(1),G(1),KRZ(1),
     . BM(1,3,2),B0(1,3),BK(1,2),BE(1,2),RLZ(1,3),
     . VR1(1,3),VR2(1,3),VR3(1,3),WXY(1),EXX(1),EYY(1),EXY(1),
     . F11(1),F12(1),F13(1),F21(1),F22(1),F23(1),
     . STRESS(1,5),HISTORY(1,5),MOMENT(1,3),ENERGY(1,2),
     . OFF(1),VOL(1)
      DO
        READ(*,*,IOSTAT=STATUS)XL,AREA,NORMAL,
     .    ((R(J,K),J=1,3),K=1,3),V,GRAD,DT,THK,G,HISTORY(1,1:3)
        IF(STATUS<0)EXIT
        IF(STATUS/=0)STOP 1
        X2=XL(1)
        X3=XL(2)
        Y3=XL(3)
        VR1(1,:)=R(:,1)
        VR2(1,:)=R(:,2)
        VR3(1,:)=R(:,3)
        HISTORY(1,4:5)=0D0
        STRESS=0D0
        ENERGY=0D0
        F11=0D0
        F12=0D0
        F13=0D0
        F21=0D0
        F22=0D0
        F23=0D0
        EXX=0D0
        EYY=0D0
        EXY=0D0
        OFF=1D0
        VOL=AREA*THK
        CALL C3BRZ3(1,1,AREA,X2,X3,Y3,BM,B0,BK,BE)
        CALL C3COEFRZ3(1,1,G,KRZ,AREA,THK)
        CALL C3DEFRZ(1,1,RLZ,BM,B0,BK,BE,NORMAL(1),NORMAL(2),
     .    NORMAL(3),VR1,VR2,VR3,EXX,EYY,EXY,GRAD(1),GRAD(2),
     .    GRAD(3),WXY,AREA,V(1),V(2),V(3))
        CALL C3FINTRZ(1,1,THK,AREA,GRAD(1),GRAD(2),GRAD(3),
     .    F11,F12,F13,F21,F22,F23,WXY,STRESS,HISTORY,MOMENT,
     .    BM,B0,BK,BE,KRZ,RLZ,DT,ENERGY,OFF,VOL,1)
        WRITE(*,'(*(ES26.17E3,1X))')HISTORY(1,1:3),
     .    F11,F21,0D0,F12,F22,0D0,F13,F23,0D0,MOMENT,ENERGY(1,1)
      ENDDO
      END
'''+''.join(units)
    source = scratch/'oracle.F'; source.write_text(wrapper)
    flags = ['-O0', '-ffp-contract=off', '-ffixed-line-length-none', '-fcheck=all']
    exe = scratch/'oracle'
    subprocess.run(['gfortran', *flags, str(source), '-o', str(exe)], check=True)
    deck = Path('crates/sonium-qa/decks/idel_original/IDEL8_0000.rad')
    if sha(deck.read_bytes()) != '09b44c301de00a7af48368e8331393a1e21cfebd3b5edec575d1082208784c48':
        raise ValueError('Original IDEL physical data changed')
    nodes = {}; triangles = []; active = None
    for line in deck.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith(('#', '$')):continue
        if line.startswith('/'):active = line
        elif active == '/NODE':
            v = line.split(); nodes[int(v[0])] = list(map(float, v[1:4]))
        elif active == '/SH3N/2':triangles.append(list(map(int, line.split())))
    if len(triangles) != 8:raise ValueError('Original triangle coverage changed')
    def dot(a,b):return sum(x*y for x,y in zip(a,b))
    def sub(a,b):return [x-y for x,y in zip(a,b)]
    def cross(a,b):return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]
    controls = []; lines = []
    for triangle in triangles:
        original = [nodes[n] for n in triangle[1:4]]
        for variant in range(3):
            corners = [[x+.003*variant*y, y-.002*variant*z, z+.004*variant*x] for x,y,z in original]
            r,s = sub(corners[1],corners[0]),sub(corners[2],corners[0]);n = cross(r,s)
            x2 = math.sqrt(dot(r,r));a2 = math.sqrt(dot(n,n));normal = [x/a2 for x in n]
            x3 = dot([x/x2 for x in r],s);y3 = a2/x2;area = .5*a2
            gradient = [-.5*y3,.5*(x3-x2),-.5*x3]
            for mode in range(4):
                angular = [[.01*(i+1)*(mode+1),-.02*(i+mode),.03*(i-mode)] for i in range(3)]
                velocity_modes = [.02*(mode+1),-.03*mode,.05*(mode-1)]
                for dt in [0.,1e-4,.01]:
                    for stress in [[0.,0.,0.],[.002,-.001,.003]]:
                        p = dict(local=[x2,x3,y3],area=area,normal=normal,angular=angular,
                                 velocity_modes=velocity_modes,gradient=gradient,dt=dt,thickness=3.,shear=10/(2*(1+.35)))
                        controls.append(dict(element=triangle[0],variant=variant,input=p,old=dict(stress=stress)))
                        values = [*p['local'],area,*normal,*sum(angular,[]),*velocity_modes,*gradient,dt,3.,p['shear'],*stress]
                        lines.append(' '.join(format(v,'.17g') for v in values))
    inputs = '\n'.join(lines)+'\n';(scratch/'inputs.txt').write_text(inputs)
    result = subprocess.check_output([str(exe)], input=inputs, text=True);(scratch/'output.txt').write_text(result)
    rows = [list(map(float,line.split())) for line in result.splitlines()]
    if len(rows) != len(controls) or any(len(r)!=16 or not all(map(math.isfinite,r)) for r in rows):
        raise ValueError('Incomplete/nonfinite compiled drilling controls')
    for c,r in zip(controls,rows):
        c['new'] = dict(stress=r[:3],force=[r[i:i+3] for i in (3,6,9)],moment=r[12:15],work=r[15])
    doc = dict(commit=COMMIT,full_case_qualified=False,physical_work_certified=False,
               scope='Pinned explicit C3BRZ3/C3DEFRZ/C3COEFRZ3/C3FINTRZ on every original IDEL triangle. Local geometry/angular/membrane-mode operator inputs only; no independent transient qualification.',
               sources=[dict(path=p,sha256=sha(b)) for p,b in zip(paths,raw)],
               physical_deck_sha256=sha(deck.read_bytes()),wrapper_sha256=sha(source.read_bytes()),
               executable_sha256=sha(exe.read_bytes()),input_sha256=sha(inputs.encode()),output_sha256=sha(result.encode()),
               compiler_flags=flags,compiler_version=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],controls=controls)
    output.write_bytes(gzip.compress(json.dumps(doc,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    print(len(controls),'compiled drilling controls retained')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ('vendor','scratch','output'):parser.add_argument(n,type=Path)
    a=parser.parse_args();probe(a.vendor,a.scratch,a.output)
