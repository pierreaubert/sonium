"""Compile pinned explicit RGWALL ITIED=0 search, projection, and reported-work controls."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from probe_opencourant_fabric_reference import COMMIT


def probe(vendor, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    path = 'engine/source/constraints/general/rwall/rgwall.F'
    raw = subprocess.check_output(['git', '-C', str(vendor), 'show', f'{COMMIT}:{path}'])
    source = raw.decode()
    start = source.index('        ELSE\n!$OMP DO\n          DO I=1,NSN')
    start = source.index('          DO I=1,NSN', start)
    search = source[start:source.index('!$OMP END DO', start)]
    start = source.index('      IF(ITIED == 0)THEN')
    start = source.index('       DO J = 1,NINDEX', start)
    projection = source[start:source.index('      ELSEIF(ITIED == 1)', start)]
    work = next(l for l in source.splitlines() if 'TFXT=TFXT+HALF*DT1*TFXTN' in l)
    wrapper = '''      PROGRAM PLANE_WALL
      IMPLICIT NONE
      INTEGER STATUS,I,J,K,N,N1,N2,N3,NINDEX,ICONT,IMP_S,
     . NSW(1),INDEX(1),NSN
      DOUBLE PRECISION X(3),V(3),A(3),MS(1),RWL(15),
     . WEIGHT_MD(1),WEIGHT(1),F1(1),F2(1),F3(1),F4(1),
     . F5(1),F6(1),F7(1),DT1,DT2,DT12,FACT,TFXT,TFXTN,
     . TFXTN2,WEWE2,VX,VY,VZ,UX,UY,UZ,XC,YC,ZC,DP,DV,DA,
     . DVT,MSW,FNXN,FNYN,FNZN,XWL,YWL,ZWL,VXW,VYW,VZW,
     . PRE_V(3),PRE_A(3),IMPULSE(3)
      DOUBLE PRECISION,PARAMETER :: ZERO=0D0,HALF=.5D0
      NSN=1
      NSW=1
      RWL=ZERO
      RWL(3)=1D0
      XWL=100D0
      YWL=100D0
      ZWL=-1.5D0
      VXW=ZERO
      VYW=ZERO
      VZW=ZERO
      WEIGHT_MD=1D0
      WEIGHT=1D0
      IMP_S=0
      DO
        READ(*,*,IOSTAT=STATUS)X,V,A,MS,DT1,DT2
        IF(STATUS<0)EXIT
        IF(STATUS/=0)STOP 1
        DT12=HALF*(DT1+DT2)
        FACT=1D0/DT12
        NINDEX=0
        ICONT=0
        TFXT=ZERO
        TFXTN=ZERO
        TFXTN2=ZERO
        F1=ZERO
        F2=ZERO
        F3=ZERO
'''+search+projection+work+'''
        PRE_V=V
        PRE_A=A
        IMPULSE=[F1(1),F2(1),F3(1)]
        V=V+A*DT12
        X=X+V*DT2
        WRITE(*,'(2I4,18ES26.17E3)')ICONT,NINDEX,
     . PRE_V,PRE_A,IMPULSE,TFXT,V,X
      ENDDO
      END
'''
    file = scratch/'oracle.F'
    file.write_text(wrapper)
    exe = scratch/'oracle'
    flags = ['-O0', '-ffp-contract=off', '-ffixed-line-length-none', '-fcheck=all']
    subprocess.run(['gfortran', *flags, str(file), '-o', str(exe)], check=True)
    root = Path(__file__).resolve().parents[1]
    deck = root/'crates/sonium-qa/decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad'
    mass_file = root/'crates/sonium-fem/tests/fixtures/fabric_mass_selected_source.json'
    connectivity = {}
    size = 0
    for line in deck.read_text().splitlines():
        if line.startswith('/'):
            size = 4 if line.startswith('/SHELL/') else 3 if line.startswith('/SH3N/') else 0
        elif size and line.strip() and not line.startswith('#'):
            cells = [int(line[i*10:(i+1)*10]) for i in range(size+1)]
            connectivity[cells[0]] = cells[1:]
    masses = {}
    for c in json.loads(mass_file.read_text())['controls']:
        for node, mass in zip(connectivity[c['element']], c['mass'], strict=True):
            masses[node] = masses.get(node, 0.) + mass
    # Starter resolves GRNOD12 minus recursively expanded GRNOD14 to these584 nodes.
    fixed = {2,11,49,50,51,52,53,54,55,56,57,67,68,69,70,71,72,73}
    controls = []
    for node, mass in sorted(masses.items()):
        if node in fixed:
            continue
        for previous_dt, dt in [(0., .01), (.01, .01), (.01, .005)]:
            for mode in range(5):
                position = [100.,100.,-1.49]
                velocity = [0.,0.,-2.]
                acceleration = [0.,0.,0.]
                if mode == 0:
                    position[2] = 2.
                elif mode == 2:
                    position[2] = -1.6
                    velocity[2] = 1.
                elif mode == 3:
                    velocity[2] = 0.
                    acceleration[2] = -1000.
                elif mode == 4:
                    position[2] = -1.6
                    velocity[0] = 1.
                    acceleration[0] = -1./(.5*(previous_dt+dt))
                controls.append(dict(node=node,mode=mode,position=position,velocity=velocity,acceleration=acceleration,mass=mass,previous_dt=previous_dt,dt=dt))
    inputs = '\n'.join(' '.join(format(x,'.17g') for x in [*c['position'],*c['velocity'],*c['acceleration'],c['mass'],c['previous_dt'],c['dt']]) for c in controls)+'\n'
    (scratch/'inputs.txt').write_text(inputs)
    result = subprocess.check_output([str(exe)], input=inputs, text=True)
    (scratch/'output.txt').write_text(result)
    for c, line in zip(controls, result.splitlines(), strict=True):
        row = line.split()
        c['predicted_penetration'],c['projected'] = map(int,row[:2])
        c['response'] = list(map(float,row[2:]))
        if len(c['response']) != 16:
            raise ValueError('unexpected RGWALL response')
    doc = dict(commit=COMMIT,full_case_qualified=False,scope='Unchanged selected explicit fixed-plane IFQ0 search and ITIED0 projection plus reported-work statement;584 original assembled candidate masses,5 motion branches,3 timestep pairs. Final kick/drift is wrapper glue.',source=dict(path=path,sha256=hashlib.sha256(raw).hexdigest()),deck_sha256=hashlib.sha256(deck.read_bytes()).hexdigest(),mass_fixture_sha256=hashlib.sha256(mass_file.read_bytes()).hexdigest(),wrapper_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),compiler_flags=flags,controls=controls)
    with gzip.open(output,'wt') as f:
        json.dump(doc,f,separators=(',',':'),allow_nan=False)
    print(f'{len(controls)} pinned RGWALL controls;584 candidate masses')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','scratch','output']:
        p.add_argument(name,type=Path)
    a = p.parse_args()
    probe(a.vendor,a.scratch,a.output)
