"""Prepare an isolated engine with TYPE25 and optional tube diagnostic logging."""
import argparse
import io
import json
import subprocess
import tarfile
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor', type=Path)
p.add_argument('destination', type=Path)
p.add_argument('--python-tube-energy', action='store_true',
               help='Also log the original 1000-shell Python tube energy components.')
p.add_argument('--python-tube-rigid-mass', action='store_true',
               help='Log rigid-body mass and inertia near startup and the last tube output.')
p.add_argument('--python-tube-mass-work', action='store_true',
               help='Log kinetic energy introduced by nodal mass scaling (one thread only).')
p.add_argument('--python-tube-stiffness', action='store_true',
               help='Log element timestep stiffness and nodal positions at matching times.')
a = p.parse_args()
commit = '33e685176cccf0c539a3ce07aa2096985a284e2a'
a.destination.mkdir(parents=True, exist_ok=False)
archive = subprocess.check_output([
    'git', '-C', str(a.vendor), 'archive', commit, 'engine', 'common_source',
    'Compiling_tools', 'CMake_Compilers', 'EXTLIB_VERSION.json'])
with tarfile.open(fileobj=io.BytesIO(archive)) as contents:
    contents.extractall(a.destination, filter='data')
path = a.destination / 'engine/source/interfaces/int25/i25mainf.F'
source = path.read_text()
needle = '        DO N=NSNFT, NSNLT         \n'
assert source.count(needle) == 1
trace = '''          IF (NIN==2.AND.ITAB(INTBUF_TAB%NSV(N))==687.AND.
     .        TT>=0.105D0.AND.TT<=0.109D0) THEN
            WRITE(*,*) 'QA687_PRE',TT,
     .        INTBUF_TAB%IRTLM(4*(N-1)+1:4*N),
     .        INTBUF_TAB%TIME_S(2*(N-1)+1:2*N),
     .        INTBUF_TAB%PENE_OLD(5*(N-1)+1:5*N)
            WRITE(*,*) 'QA687_VERTICES',TT,
     .        INTBUF_TAB%ADMSR(4*219+1:4*220),
     .        INTBUF_TAB%ADMSR(4*236+1:4*237),
     .        INTBUF_TAB%ISLIDE(4*(N-1)+1:4*N)
          ENDIF
'''
source = source.replace(needle, needle + trace)
topology = """      IF (JTASK==1.AND.TT<0.00015D0) THEN
        DO I=1,NRTM
          WRITE(*,*) 'QA_TOPOLOGY',NIN,TT,I,
     .      INTBUF_TAB%ADMSR(4*(I-1)+1:4*I),
     .      INTBUF_TAB%MVOISIN(4*(I-1)+1:4*I)
        ENDDO
      ENDIF
"""
anchor = '      IF(IVIS2/=-1) THEN\n'
assert source.count(anchor) == 1
path.write_text(source.replace(anchor, topology + anchor))
if a.python_tube_energy:
    energy_path = a.destination / 'engine/source/output/th/hist2.F'
    energy_source = energy_path.read_text()
    energy_anchor = '          WA(II+9) =OUTPUT%TH%WFEXT\n'
    assert energy_source.count(energy_anchor) == 1
    energy_trace = """          IF(NUMELC==1000) THEN
            WRITE(*,*) 'QA_TUBE_ENERGY',TT,ENINT,ENCIN,ENROT,
     .        OUTPUT%TH%WFEXT,SUM(PARTSAV(8,1:NPART))
          ENDIF
"""
    energy_path.write_text(energy_source.replace(
        energy_anchor, energy_anchor + energy_trace))
if a.python_tube_rigid_mass:
    rigid_path = a.destination / 'engine/source/constraints/general/rbody/rgbodfp.F'
    rigid_source = rigid_path.read_text()
    rigid_anchor = '      IF (IFLAG==1) THEN\n'
    assert rigid_source.count(rigid_anchor) == 1
    rigid_trace = """        IF(NSN==50.AND.(TT<=2D-7.OR.
     .    (TT>=0.00149D0.AND.TT<=0.0014902D0))) THEN
          WRITE(*,*) 'QA_TUBE_RIGID',TT,M,MS(M),IN(M),
     .      RBY(10:12),SUM(MS(NOD(1:NSN))),
     .      SUM(IN(NOD(1:NSN))),V(1:3,M),VR(1:3,M)
        ENDIF
"""
    rigid_path.write_text(rigid_source.replace(
        rigid_anchor, rigid_anchor + rigid_trace))
if a.python_tube_mass_work:
    resolve_path = a.destination / 'engine/source/engine/resol.F'
    resolve_source = resolve_path.read_text()
    mass_declaration_anchor = '              SAVE IMSCH, I2MSCH, ISMSCH\n'
    mass_declaration = '              DOUBLE PRECISION QA_K_BEFORE(3),QA_K_AFTER(3)\n'
    mass_before_anchor = '                CALL DTNODA(\n'
    mass_after_anchor = '              ELSEIF(IDTMINS/=0)THEN\n'
    mass_energy = """                IF(NUMELC==1000.AND.NTHREAD==1) THEN
                  QA_K_BEFORE(1)=0.5D0*SUM(
     .              NODES%MS(1:NUMNOD)*
     .              SUM(NODES%V(1:3,1:NUMNOD)**2,DIM=1)+
     .              NODES%IN(1:NUMNOD)*
     .              SUM(NODES%VR(1:3,1:NUMNOD)**2,DIM=1))
                  QA_K_BEFORE(2:3)=0.5D0*(
     .              NODES%MS(NUMNOD-1:NUMNOD)*
     .              SUM(NODES%V(1:3,NUMNOD-1:NUMNOD)**2,DIM=1)+
     .              NODES%IN(NUMNOD-1:NUMNOD)*
     .              SUM(NODES%VR(1:3,NUMNOD-1:NUMNOD)**2,DIM=1))
                ENDIF
"""
    # Fortran does not guarantee short-circuit evaluation of .AND.; keep
    # uninitialized diagnostic arrays out of the expression for other cases.
    mass_after = mass_energy.replace('QA_K_BEFORE', 'QA_K_AFTER') + """                IF(NUMELC==1000.AND.NTHREAD==1) THEN
                  IF(ANY(QA_K_AFTER/=QA_K_BEFORE)) THEN
                    WRITE(*,*) 'QA_TUBE_MASS_WORK',TT,
     .                QA_K_AFTER-QA_K_BEFORE
                  ENDIF
                ENDIF
"""
    for anchor, replacement in [
            (mass_declaration_anchor, mass_declaration + mass_declaration_anchor),
            (mass_before_anchor, mass_energy + mass_before_anchor),
            (mass_after_anchor, mass_after + mass_after_anchor)]:
        assert resolve_source.count(anchor) == 1
        resolve_source = resolve_source.replace(anchor, replacement)
    resolve_path.write_text(resolve_source)
if a.python_tube_stiffness:
    stiffness_path = a.destination / 'engine/source/elements/sh3n/coquedk/cndt3.F'
    stiffness_source = stiffness_path.read_text()
    stiffness_anchor = ('                   STIR(I) = STI(I) * (THK02(I)+AREA(I)) *ONE_OVER_12\n'
                        '     .                       +  STI(I)*ZOFFSET(I)*ZOFFSET(I)\n')
    stiffness_trace = """                   IF(NUMELC==1000.AND.(TT<=2D-7.OR.
     .               (TT>=0.00149D0.AND.TT<=0.0014902D0))) THEN
                     WRITE(*,*) 'QA_TUBE_STIFFNESS',TT,NGL(I),
     .                 STI(I),STIR(I),AREA(I),THK0(I),THK02(I),
     .                 VOL0(I),A1(I),ALDT(I),VISCMX(I),ALPE(I)
                   ENDIF
"""
    assert stiffness_source.count(stiffness_anchor) == 1
    stiffness_path.write_text(stiffness_source.replace(
        stiffness_anchor, stiffness_anchor + stiffness_trace))
    length_path = a.destination / 'engine/source/elements/shell/coquez/czcorc.F'
    length_source = length_path.read_text()
    length_anchor = '          LL(I) = AREA(I)/S1\n'
    length_trace = """          IF(TT>=0.00149D0.AND.TT<=0.0014902D0) THEN
            WRITE(*,*) 'QA_TUBE_LENGTH',TT,I,LL(I),L13(I),
     .        L24(I),HS(I),FACI,C1,C2,XL2(I),YL2(I),
     .        XL3(I),YL3(I),XL4(I),YL4(I)
          ENDIF
"""
    assert length_source.count(length_anchor) == 1
    length_path.write_text(length_source.replace(length_anchor, length_anchor + length_trace))
    resolve_path = a.destination / 'engine/source/engine/resol.F'
    resolve_source = resolve_path.read_text()
    declaration_anchor = '              SAVE IMSCH, I2MSCH, ISMSCH\n'
    node_anchor = '                CALL DTNODA(\n'
    node_trace = """                IF(NUMELC==1000.AND.NTHREAD==1.AND.
     .            (TT<=2D-7.OR.
     .            (TT>=0.00149D0.AND.TT<=0.0014902D0))) THEN
                  DO QA_TUBE_NODE=1,NUMNOD
                    WRITE(*,*) 'QA_TUBE_NODE',TT,
     .                NODES%ITAB(QA_TUBE_NODE),
     .                NODES%X(1:3,QA_TUBE_NODE)
                  ENDDO
                ENDIF
"""
    assert resolve_source.count(declaration_anchor) == 1
    assert resolve_source.count(node_anchor) == 1
    resolve_source = resolve_source.replace(
        declaration_anchor, '              INTEGER QA_TUBE_NODE\n' + declaration_anchor)
    resolve_path.write_text(resolve_source.replace(node_anchor, node_trace + node_anchor))
(a.destination / 'diagnostic-provenance.json').write_text(json.dumps(dict(
    verified=False, source_commit=commit,
    modification='Only logging node 687 history, startup topology and selected tube diagnostics; no physics edits.',
    trace_fields=['TT', 'IRTLM(1:4)', 'TIME_S(1:2)', 'PENE_OLD(1:5)', 'ADMSR', 'ISLIDE', 'MVOISIN'],
    python_tube_energy_trace=a.python_tube_energy,
    python_tube_rigid_mass_trace=a.python_tube_rigid_mass,
    python_tube_mass_work_trace=a.python_tube_mass_work,
    python_tube_stiffness_trace=a.python_tube_stiffness,
    build='cd engine && ./build_script.sh -arch=linux64_gf -prec=dp -nt=8'), indent=2) + '\n')
