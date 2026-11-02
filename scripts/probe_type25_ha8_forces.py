"""Replay selected HA8 pairs through original geometry, stiffness and force blocks."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def probe(vendor, inputs, geometry, scratch, output):
    scratch.mkdir(parents=True, exist_ok=False)
    paths = ['engine/source/interfaces/int25/'+name for name in
             ['i25dst3_3.F', 'i25mainf.F', 'i25for3.F', 'i25cor3.F']]
    texts = [(vendor/p).read_text() for p in paths]
    dst, main, force, cor = texts
    offset = dst[dst.index('      IF (TIME==ZERO) THEN'):dst.index('      ELSE ! IVIS2==-1 (Adhesion case)')]
    start = main.index('C       Needs to compute STIF_OLD even if PENE ==0')
    seed = main[main.index('           IF(STIF(I)>ZERO)THEN', start):]
    seed = seed[:seed.index('          ENDDO')]
    history = force[force.index('          IF(TT /= ZERO)THEN'):]
    history = history[:history.index('c            if(itab')]
    normal = force.split('      ELSEIF(IVIS2/=-1)THEN ! NO ADHESION CASE\n', 1)[1].split('      ELSE ! ADHESION CASE', 1)[0]
    energy = force[force.index('      DO I=1,JLT\n        IF(PENE(I) == ZERO)CYCLE\n        ECONTT'):]
    energy = energy[:energy.index('      END DO')+len('      END DO')]
    damping = force.split('        ELSEIF(IVIS2==1)THEN', 1)[1]
    mass = damping[damping.index('          DO I=1,JLT'):damping.index('          ENDDO')+len('          ENDDO')]
    visc = damping.split('          IF(KDTINT==0.AND.(IDTMINS/=2.AND.IDTMINS_INT==0))THEN\n', 1)[1].split('          ELSE', 1)[0]
    start = force.index('C     Energy absorbed (damping)')
    start = force.index('      DO I=1,JLT', start)
    damping_work = force[start:force.index('      END DO', start)+len('      END DO')]
    tangent = force.split('C    TANGENT FORCE CALCULATION', 1)[1]
    tangent = tangent[tangent.index('            IF (INCONV==1) THEN'):]
    increment = tangent[tangent.index('                FX = STIF0(I)*VX(I)*DT12'):tangent.index('                JG = NSVG(I)')]
    friction = tangent[tangent.index('                  FX = SECND_FR(4,N)'):tangent.index('                ELSE ! cas noeud remote en SPMD')]
    friction_work = next(line for line in tangent.splitlines() if 'EFRIC_L(I) = DT1*' in line)
    harmonic = cor.split('      ELSEIF(IGSTI==5)THEN', 1)[1]
    harmonic = harmonic[harmonic.index('          STIF(I)=STF(L)*STIF(I)/'):]
    harmonic = '\n'.join(harmonic.splitlines()[:2])
    header = '''      PROGRAM PROBE
      IMPLICIT NONE
      INTEGER,PARAMETER :: JLT=1,NSN=1
      INTEGER I,J,N,L,JG,NIN,INACTI,IVIS2,JLT_NEW,STATUS,IX1(1),IX2(1),IX3(1),IX4(1)
      INTEGER NSVG(1),CAND_N(1),CAND_N_N(1),IRTLM(4,1)
      TYPE FOREIGN_REAL
        REAL*8 P(5,1)
      END TYPE
      TYPE FOREIGN_INT
        INTEGER P(4,1)
      END TYPE
      TYPE LOCAL_BUFFER
        REAL*8 STIF_OLD(2)
      END TYPE
      TYPE(FOREIGN_REAL) PENE_OLDFI(1),STIF_OLDFI(1)
      TYPE(FOREIGN_INT) IRTLM_FI(1)
      TYPE(LOCAL_BUFFER) INTBUF_TAB
      REAL*8,PARAMETER :: ZERO=0D0,ONE=1D0,HALF=.5D0,TWO=2D0,EM30=1D-30,TINY=1D-30,ALPHA=1D0
      REAL*8 PENE(1),VN(1),STIF(1),STIF0(1),STF(1),DPENE(1),
     . PENE_OLD(5,1),FNI(1),H1(1),H2(1),H3(1),H4(1),MS(4),MSI(1),VIS2(1),FF(1),VISCFFRIC(1),
     . TT,TIME,DT1,DT12,EPP,RP1,RP2,STIGLO,ECONTT,ECONTDT,MAS2,FAC,VIS,VISC,DT1INV,PENE_SHFT,
     . VX(1),VY(1),VZ(1),SECND_FR(6,1),N1(1),N2(1),N3(1),FXI(1),FYI(1),FZI(1),
     . XMU(1),FXT(1),FYT(1),FZT(1),EFRIC_L(1),FX,FY,FZ,FTN,FT,FN,BETA,
     . SECONDARY(3),MAINFORCE(3,4),WEIGHTS(4)
      REAL*8 STIF_OLD(2,1)
      READ(*,*)PENE,VN,STF,STIF,MSI,VISC,DT1,EPP,TT,DT12,STATUS
      READ(*,*)PENE_OLD,STIF_OLD,MS,WEIGHTS,SECND_FR
      READ(*,*)VX,VY,VZ,N1,N2,N3
      I=1;N=1;L=1;NIN=1;INACTI=5;IVIS2=1;JLT_NEW=0
      NSVG=1;CAND_N=1;CAND_N_N=1;IRTLM=0;IRTLM(1,1)=STATUS
      TIME=TT;FNI=0;FF=0;VISCFFRIC=0;ECONTT=0;ECONTDT=0
      FXT=0;FYT=0;FZT=0;EFRIC_L=0;XMU=.2D0
      STIGLO=0;IX1=1;IX2=2;IX3=3;IX4=4;DT1INV=1/DT1
      H1=WEIGHTS(1);H2=WEIGHTS(2);H3=WEIGHTS(3);H4=WEIGHTS(4)
'''
    blocks = [harmonic, offset, history, normal, energy, mass, visc, damping_work,
              increment, friction, friction_work, seed]
    program = header+harmonic+'\n      STIF0=STIF\n'+offset+'      ENDIF\n'+'''
      DO I=1,JLT
        IF(PENE(I)==ZERO)CYCLE
        DPENE(I)=MAX(ZERO,-VN(I)*DT1)
'''+history+'      ENDDO\n'+normal+energy+'\n'+mass+'\n'+visc+damping_work+'''
      I=1;N=1
      FXI=N1*FNI;FYI=N2*FNI;FZI=N3*FNI
      IF(PENE(1)/=ZERO)THEN
'''+increment+friction+friction_work+''' 
      ENDIF
      SECONDARY=-[FXI(1)+FXT(1),FYI(1)+FYT(1),FZI(1)+FZT(1)]
      DO J=1,4
        MAINFORCE(:,J)=-WEIGHTS(J)*SECONDARY
      ENDDO
      INTBUF_TAB%STIF_OLD=STIF_OLD(:,1)
      IF(PENE(1)==ZERO)THEN
      DO I=1,JLT
'''+seed+'''      ENDDO
      ENDIF
      STIF_OLD(:,1)=INTBUF_TAB%STIF_OLD
      WRITE(*,'(*(ES26.17E3,1X))')STIF0,SECONDARY,MAINFORCE,ECONTT,FF*VN,ECONTDT,EFRIC_L,
     . PENE_OLD(1,1),STIF_OLD(1,1),PENE_OLD(5,1),PENE_OLD(3,1),SECND_FR(1:3,1),PENE
      END
'''
    wrapper=scratch/'probe.f';wrapper.write_text(program)
    exe=scratch/'probe'
    subprocess.run(['gfortran','-O0','-fcheck=all','-ffixed-line-length-none',str(wrapper),'-o',str(exe)],check=True)
    geometry_records=json.loads(geometry.read_text())['records']
    rows=json.loads(inputs.read_text())['records'];assert len(rows)==len(geometry_records)
    for row,shape in zip(rows,geometry_records):
        assert row['label']==shape['label']
        g=shape['expected'];row['source_geometry']=g
        weights=g['weights'];normal_vector=g['normal'];velocity=row['secondary_velocity'].copy()
        for w,v in zip(weights,row['main_velocity']):
            for d in range(3):velocity[d]-=w*v[d]
        vn=sum(n*v for n,v in zip(normal_vector,velocity))
        parts=[[g['penetration'],vn,row['main_stiffness'],row['secondary_stiffness'],row['secondary_mass'],.05,
                row['dt'],1e-10,0. if row['startup'] else 1.,row['velocity_dt'],-1 if row['new_impact'] else 1],
               [.03,.15,.003,0.,.02,50.,100.,*row['main_mass'],*weights,.01,-.02,.03,.002,-.003,.001],
               [*velocity,*normal_vector]]
        values=list(map(float,subprocess.run([str(exe)],input='\n'.join(' '.join(map(str,p)) for p in parts)+'\n',
            text=True,capture_output=True,check=True).stdout.split()))
        assert len(values)==28,(row['label'],len(values))
        row['expected_candidate_stiffness']=values[0]
        row['expected_pair']=dict(secondary_force=values[1:4],main_force=[values[i:i+3] for i in range(4,16,3)],
            elastic_energy=values[16],normal_dissipation_rate=values[17],normal_source_work=values[18],friction_source_work=values[19])
        row['expected_history']=dict(current_penetration=values[20],current_stiffness=values[21],offset=values[22],
            half_damping=values[23],current_friction=values[24:27])
        row['expected_shifted_penetration']=values[27]
    output.write_text(json.dumps(dict(verified=False,
        stage='Original selected-pair geometry/stiffness/normal/friction/work blocks; no search/full transient claim',
        source_sha256={p:hashlib.sha256((vendor/p).read_bytes()).hexdigest() for p in paths},
        block_sha256=[hashlib.sha256(b.encode()).hexdigest() for b in blocks],
        wrapper_sha256=hashlib.sha256(wrapper.read_bytes()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
        input_sha256=hashlib.sha256(inputs.read_bytes()).hexdigest(),geometry_sha256=hashlib.sha256(geometry.read_bytes()).hexdigest(),
        records=rows),indent=2)+'\n')
    print(f'{len(rows)} original combined selected-pair force controls retained')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','inputs','geometry','scratch','output']:parser.add_argument(name,type=Path)
    args=parser.parse_args();probe(args.vendor,args.inputs,args.geometry,args.scratch,args.output)
