"""Compile selected original TYPE11 geometry, harmonic stiffness and frictionless force controls."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from probe_opencourant_fabric_reference import COMMIT


def probe(vendor,scratch,output):
    scratch.mkdir(parents=True,exist_ok=False)
    paths=['engine/source/interfaces/int11/i11dst3.F','engine/source/interfaces/int11/i11cor3.F','engine/source/interfaces/int11/i11for3.F']
    raw=[subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{p}']) for p in paths]
    dst,cor,force=[b.decode() for b in raw]
    start=dst.index('      DO I=1,JLT\n       XS12')
    geometry=dst[start:dst.index('      IF(IDTMINS',start)]
    start=cor.index('            STIF(I)=ABS(STFS(CAND_S(I)))',cor.index('      ELSEIF(IGSTI == 5)'))
    stiffness=cor[start:cor.index('          ELSE',start)]+next(l for l in cor.splitlines() if 'STIF(I)=MAX(KMIN,MIN(STIF(I),KMAX))' in l)+'\n'
    start=force.index('      DO I=1,JLT\n        S2 = SQRT')
    normal=force[start:force.index('      IF(INACTI==5)',start)]
    start=force.index('      VMAX = ZERO')
    relative=force[start:force.index('C-------------------------------------------',start)]
    start=force.index('      DO I=1,JLT\n        FAC = GAPV(I)/MAX( EM10')
    elastic=force[start:force.index('      DTI = EP20',start)]
    start=force.index('          MAS2  = MS1(I)*HS1(I)')
    mass=force[start:force.index('      ELSE',start)]
    start=force.index('          DO I=1,JLT\n            IF(VN(I)<ZERO)')
    vis=force[start:force.index('C---------------------------------',start)]
    start=force.index('            DO I=1,JLT\n              FAC = STIF(I) / MAX(EM30,STIF(I))')
    damping=force[start:force.index('          ELSE',start)]
    start=force.index('        FXI(I)=NX(I)*FNI(I)')
    components=force[start:force.index('        FSAV1=',start)]
    start=force.index('      DO I=1,JLT\n        FX1(I)=-FXI(I)*HS1(I)')
    distribute=force[start:force.index('      IF (NSPMD',start)]
    names='HS1 HS2 HM1 HM2 H1S H2S H1M H2M NX NY NZ STIF XXS1 XXS2 XYS1 XYS2 XZS1 XZS2 XXM1 XXM2 XYM1 XYM2 XZM1 XZM2 VXS1 VXS2 VYS1 VYS2 VZS1 VZS2 VXM1 VXM2 VYM1 VYM2 VZM1 VZM2 MS1 MS2 MM1 MM2 GAPV PENE2 PENE VX VY VZ VN MASMIN VIS2 VISCFFRIC FNI FXI FYI FZI FX1 FY1 FZ1 FX2 FY2 FZ2 FX3 FY3 FZ3 FX4 FY4 FZ4'.split()
    declarations='\n'.join('      DOUBLE PRECISION '+name+'(1)' for name in names)+'\n'
    wrapper='''      PROGRAM TYPE11
      IMPLICIT NONE
      TYPE INTEGER_ARRAY
        INTEGER P(2)
      END TYPE
      TYPE REAL_ARRAY
        DOUBLE PRECISION P(2)
      END TYPE
      TYPE(INTEGER_ARRAY) ITAFI(1)
      TYPE(REAL_ARRAY) STIFI(1)
      INTEGER I,JLT,STATUS,CAND_S(1),CAND_M(1),CS_LOC(1),
     . NRTS,NI,NIN,N1(1),N2(1),ITAB(2),NOINT,NEWFRONT,
     . IMPL_S,ISTDO,IOUT
      DOUBLE PRECISION S(3,2),M(3,2),SV(3,2),MV(3,2),
     . SM(2),MM(2),STFS(1),STFM(1),GAP,DT1,STABLE,
     . XS12,YS12,ZS12,XM12,YM12,ZM12,XS2,XM2,XSM,
     . XS2M2,YS2M2,ZS2M2,XA,XB,DET,GAP2,DRAD2,
     . DRAD,DGAPLOAD,S2,VMAX,FAC,FACM1,ECONTT,
     . MAS2,MASM,VIS,VISCA,FF,DT1INV,VISC,KTAN,
     . FORCE_NORMAL,COEFFICIENT,RAW_GAP,PREC
      DOUBLE PRECISION,PARAMETER :: ZERO=0D0,ONE=1D0,TWO=2D0,
     . HALF=.5D0,EM10=1D-10,EM20=1D-20,EM30=1D-30,
     . ZEP9=.9D0,ZEP4=.4D0,KMIN=0D0,KMAX=1D30
'''+declarations+'''      JLT=1
      NRTS=1
      CS_LOC=1
      N1=1
      N2=2
      ITAB=[1,2]
      NOINT=4
      NIN=1
      IMPL_S=0
      PREC=EM10
      OPEN(NEWUNIT=ISTDO,FILE='warnings-stdout.txt')
      OPEN(NEWUNIT=IOUT,FILE='warnings-engine.txt')
      CAND_S=1
      CAND_M=1
      DRAD=ZERO
      DRAD2=ZERO
      DGAPLOAD=ZERO
      VISC=.05D0
      DO
        READ(*,*,IOSTAT=STATUS)S,M,SV,MV,SM,MM,STFS,STFM,
     . GAP,DT1
        IF(STATUS<0)EXIT
        IF(STATUS/=0)STOP 1
        DT1INV=ONE/DT1
        I=1
'''+stiffness+'''
        GAPV=GAP
        XXS1=S(1,1)
        XYS1=S(2,1)
        XZS1=S(3,1)
        XXS2=S(1,2)
        XYS2=S(2,2)
        XZS2=S(3,2)
        XXM1=M(1,1)
        XYM1=M(2,1)
        XZM1=M(3,1)
        XXM2=M(1,2)
        XYM2=M(2,2)
        XZM2=M(3,2)
        VXS1=SV(1,1)
        VYS1=SV(2,1)
        VZS1=SV(3,1)
        VXS2=SV(1,2)
        VYS2=SV(2,2)
        VZS2=SV(3,2)
        VXM1=MV(1,1)
        VYM1=MV(2,1)
        VZM1=MV(3,1)
        VXM2=MV(1,2)
        VYM2=MV(2,2)
        VZM2=MV(3,2)
        MS1=SM(1)
        MS2=SM(2)
        MM1=MM(1)
        MM2=MM(2)
        VISCFFRIC=ZERO
        FNI=ZERO
        PENE=ZERO
        FX1=ZERO
        FY1=ZERO
        FZ1=ZERO
        FX2=ZERO
        FY2=ZERO
        FZ2=ZERO
        FX3=ZERO
        FY3=ZERO
        FZ3=ZERO
        FX4=ZERO
        FY4=ZERO
        FZ4=ZERO
        ECONTT=ZERO
        COEFFICIENT=ZERO
        STABLE=1D20
        NEWFRONT=0
'''+geometry+'''        HS1=H1S
        HS2=H2S
        HM1=H1M
        HM2=H2M
        IF(PENE2(1)>ZERO)THEN
'''+normal+'''        IF(PENE(1)==ZERO)STIF(1)=ZERO
'''+relative+elastic+'''        STABLE=HALF*(GAPV(1)-PENE(1))/MAX(EM30,-VN(1))
'''+'      DO I=1,JLT\n'+mass+vis+'''        VISCA=ZEP4
'''+damping+'''        COEFFICIENT=FF
'''+'      DO I=1,JLT\n'+components+'      ENDDO\n'+distribute+'''        ENDIF
        WRITE(*,'(I4,32ES26.17E3)')NEWFRONT,H1S,H2S,H1M,H2M,NX,NY,NZ,
     . PENE2,PENE,GAPV,STIF,FNI,ECONTT,STABLE,
     . FX1,FY1,FZ1,FX2,FY2,FZ2,FX3,FY3,FZ3,FX4,FY4,FZ4
      ENDDO
      END
'''
    for name in ['lockon.inc','lockoff.inc']:
        (scratch/name).write_text('C Single-thread source probe: no lock operations.\n')
    f=scratch/'oracle.F';f.write_text(wrapper);exe=scratch/'oracle';flags=['-O0','-ffp-contract=off','-ffixed-line-length-none','-fcheck=all']
    subprocess.run(['gfortran',*flags,str(f),'-o',str(exe)],check=True)
    controls=[]
    for shape in range(4):
        for rotation in range(3):
            for gap in [.2,2.,20.]:
                for ratio in [0.,.01,.1,.15,.4,.8,.999,1.001,2.]:
                    for speed in [-3.,0.,2.]:
                        for dt in [.001,.01]:
                            s=[[-2.,0.,ratio*gap],[2.,0.,ratio*gap]]
                            m=[[0.,-2.,0.],[0.,2.,0.]]
                            if shape==1:s=[[3.,0.,ratio*gap],[4.,0.,ratio*gap]]
                            if shape==2:m=[[-1.,.3,0.],[3.,.3,0.]]
                            if shape==3:s=[[0.,0.,ratio*gap],[0.,0.,ratio*gap]]
                            rotate=lambda p:p[rotation:]+p[:rotation]
                            s=list(map(rotate,s));m=list(map(rotate,m));sv=list(map(rotate,[[.1,-.2,speed],[.3,.2,speed*.5]]));mv=list(map(rotate,[[0.,0.,-.1],[0.,0.,.2]]))
                            controls.append(dict(shape=shape,rotation=rotation,secondary=s,main=m,secondary_velocity=sv,main_velocity=mv,secondary_mass=[.0001,.0002],main_mass=[.0003,.0004],secondary_stiffness=.1299145299145299,main_stiffness=.19,gap=gap,dt=dt))
    inputs='\n'.join(' '.join(format(x,'.17g') for x in [*sum(c['secondary'],[]),*sum(c['main'],[]),*sum(c['secondary_velocity'],[]),*sum(c['main_velocity'],[]),*c['secondary_mass'],*c['main_mass'],c['secondary_stiffness'],c['main_stiffness'],c['gap'],c['dt']]) for c in controls)+'\n'
    (scratch/'inputs.txt').write_text(inputs)
    result=subprocess.check_output([str(exe.resolve())],input=inputs,text=True,cwd=scratch);(scratch/'output.txt').write_text(result)
    for c,line in zip(controls,result.splitlines(),strict=True):
        row=line.split();c['deactivated']=int(row[0]);c['response']=list(map(float,row[1:]))
    doc=dict(commit=COMMIT,full_case_qualified=False,scope='Selected I11DST3 closest-edge geometry,I11COR3 IGSTI5 harmonic stiffness,and I11FOR3 INACTI0/friction0/IVIS2=0 normal force,tangent,damping,energy and nodal scatter. Includes explicit near-closure deactivation flags;excludes edge initialization,search and full-case admission.',sources=[dict(path=p,sha256=hashlib.sha256(b).hexdigest()) for p,b in zip(paths,raw,strict=True)],wrapper_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),compiler_flags=flags,controls=controls)
    with gzip.open(output,'wt') as out:json.dump(doc,out,separators=(',',':'),allow_nan=False)
    print(f'{len(controls)} selected TYPE11 geometry/force controls')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','scratch','output']:p.add_argument(name,type=Path)
    a=p.parse_args();probe(a.vendor,a.scratch,a.output)
