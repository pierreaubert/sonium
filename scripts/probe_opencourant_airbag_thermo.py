"""Compile selected complete AIRBAGA1 thermodynamic A-phase loading histories."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
from probe_opencourant_fabric_reference import COMMIT
from probe_opencourant_airbag_inject2 import probe as injector_probe


def probe(vendor,build_root,scratch,output):
    scratch.mkdir(parents=True,exist_ok=False)
    dependency=scratch/'inject2.json.gz'
    injector_probe(vendor,build_root,scratch/'inject2',dependency)
    base=(scratch/'inject2/oracle.F').read_text()
    raw=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:engine/source/airbag/airbaga1.F'])
    source=raw.decode();start=source.index('       DO IJ=1,NJET',source.index('C     MOLECULAR MASS OF THE MIXTURE'))
    end=source.index('\n       IF(DT<DT2)THEN',start)
    phase=source[start:end]+'\n'
    prefix=base[:base.index('      READ(*,*)NM,NT')]
    declarations='''      TYPE SENSOR_
        DOUBLE PRECISION TSTART
      END TYPE
      TYPE(SENSOR_) SENSOR_TAB(1)
      INTEGER IGEO(300,1),IBAGJET(20,1),NJET,ISENS,ISPMD,PMAIN,
     . RESET,KS,I_INJ,NGASES
      DOUBLE PRECISION GEO(300,1),DTFAC1(9),WFEXT,AREA,VOLD,ROT,
     . TBAG_OLD,QOLD,DV,POLD,AMU,AMTOT,AMTOT_OLD,RNM_OLD,RNM,
     . LEFT,RMWG,GMTOT_OLD,GMTOT,DGMOUT,DGEOUT,CVG,CV,CP,CPG,P,
     . TBAG,HCONV,TEXT,CX,QX,DT,RNMG,GMI_OLD,GMI,DGMIN,DGEIN,
     . OUTM(6),OUTE(6),GAMA,Q
'''
    prefix=prefix.replace('      IMPLICIT NONE\n','      IMPLICIT NONE\n'+declarations,1)
    read=base[base.index('      READ(*,*)NM,NT'):base.index('      PINI=PEXT')]
    initializer=base[base.index('      PINI=PEXT'):base.index('      MW_MIX=0D0')]
    initializer=initializer[:initializer.index("      WRITE(*,'(*(ES26.17E3,1X))')GAMAI")]
    tail=base[base.index('      DOUBLE PRECISION FUNCTION FINTER_MIXED'):]
    wrapper=prefix+read+'''      PYTHON=0
      NFUNCT=2
      NJET=1
      ISPMD=0
      PMAIN=1
      GEO=0D0
      IGEO=0
      IBAGJET=0
      IGEO(22,1)=2
      IGEO(23,1)=5
      IGEO(24,1)=0
      IGEO(25,1)=1
      IGEO(26,1)=2
      GEO(201,1)=ASTIME
      GEO(209,1)=FMASS
      GEO(210,1)=FTEMP
      IBAGJET(13,1)=1
      DTFAC1=0.9
      DO IK=1,5
        IGEO(100+(IK-1)*2+1,1)=IK
        GEO(211+(IK-1)+1,1)=FRACTION(IK)
      ENDDO
      DO
        READ(*,*,IOSTAT=STATUS)RESET,TT,DT1,VOL,AREA,OUTM,OUTE
        IF(STATUS<0)EXIT
        IF(STATUS/=0)STOP 1
        IF(RESET==1)THEN
'''+initializer+'''          RVOLU(7)=CPAI
          RVOLU(8)=CPBI
          RVOLU(9)=CPCI
          RVOLU(56)=CPDI
          RVOLU(57)=CPEI
          RVOLU(58)=CPFI
          RVOLU(19)=0D0
          RVOLU(16)=VOL+VEPS
          RVOLU(21)=2.4D-7
          RVOLU(2)=0.1D0
          RBAGJET=0D0
          WFEXT=0D0
        ENDIF
        RVOLU(18)=AREA
        RVOLU(24)=OUTM(1)
        RVOLU(22)=OUTE(1)
        DO IK=1,5
          KK=20+(IK-1)*4
          RBAGJET(KK+3,1)=OUTM(IK+1)
          RBAGJET(KK+4,1)=OUTE(IK+1)
        ENDDO
        AMU=RVOLU(2)
        PEXT=RVOLU(3)
        POLD=RVOLU(12)
        TBAG_OLD=RVOLU(13)
        VOLD=RVOLU(16)
        VEPS=RVOLU(17)
        ROT=RVOLU(21)
        QOLD=RVOLU(23)
        VOL=VOL+VEPS
        DV=VOL-VOLD
'''+phase+'''        WRITE(*,'(*(ES26.17E3,1X))')RVOLU(12),RVOLU(13),
     . RVOLU(20),RVOLU(1),RVOLU(14),RVOLU(23),RVOLU(11),
     . WFEXT,RVOLU(32),RBAGJET(11,1),DT,
     . (RBAGJET(21+(KS-1)*4,1),KS=1,5),
     . (RBAGJET(22+(KS-1)*4,1),KS=1,5)
      ENDDO
      END
'''+tail
    file=scratch/'oracle.F';file.write_text(wrapper)
    identity=json.loads(gzip.decompress(dependency.read_bytes()))
    flags=identity['compiler_flags'];exe=scratch/'oracle'
    subprocess.run(['gfortran',*flags,str(file),'-o',str(exe)],check=True)
    setup=(scratch/'inject2/inputs.txt').read_text().splitlines()[:3]
    volume=identity['initial_volume'];area=identity['initial_area']
    times=sorted({0.,.005,.01,.03,.05,.1,*[i*.25 for i in range(1,161)]})
    histories=[];lines=[]
    for mode in ['constant','expand','compress','cycle']:
        for losses in [False,True]:
            steps=[];previous=0.
            for index,t in enumerate(times):
                ratio={'constant':1.,'expand':1.+.1*t/40.,'compress':1.-.1*t/40.,'cycle':1.+.03*math.sin(t/8.)}[mode]
                outmass=[2e-8,*[5e-10*(i+1) for i in range(5)]] if losses and t>1. else [0.]*6
                outenergy=[r*h for r,h in zip(outmass,[280000.,280000.,300000.,200000.,500000.,3000000.],strict=True)]
                step=dict(time=t,dt=t-previous,volume=volume*ratio,area=area*ratio**(2./3.),out_mass_rate=outmass,out_energy_rate=outenergy)
                steps.append(step);lines.append(' '.join(format(v,'.17g') for v in [int(index==0),t,t-previous,step['volume'],step['area'],*outmass,*outenergy]));previous=t
            histories.append(dict(mode=mode,losses=losses,steps=steps))
    inputs='\n'.join(setup+lines)+'\n';(scratch/'inputs.txt').write_text(inputs)
    run=subprocess.run([str(exe)],input=inputs,text=True,capture_output=True)
    (scratch/'output.txt').write_text(run.stdout);(scratch/'stderr.txt').write_text(run.stderr);run.check_returncode()
    rows=run.stdout.splitlines()[5:]
    count=sum(len(h['steps']) for h in histories)
    if len(rows)!=count:raise ValueError('Incomplete thermodynamic histories')
    index=0
    for h in histories:
        for s in h['steps']:
            values=list(map(float,rows[index].split()));index+=1
            if len(values)!=21 or not all(map(math.isfinite,values)):raise ValueError('Invalid thermodynamic response')
            s['response']=values
    doc=dict(commit=COMMIT,full_case_qualified=False,physical_work_certified=False,scope='Complete selected AIRBAGA1 mole mixture,injection,lagged mass/enthalpy loss,temperature,pressure,gamma,compression viscosity,work and timestep blocks. Original five species and curves on8 controlled geometric histories;no actual B-phase/contact or full bag trajectory.',source=dict(path='engine/source/airbag/airbaga1.F',sha256=hashlib.sha256(raw).hexdigest()),dependency=dict(path=str(dependency),sha256=hashlib.sha256(dependency.read_bytes()).hexdigest()),base_source_metadata={k:v for k,v in identity.items() if k not in ['controls','gas_parameters']},wrapper_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),input_sha256=hashlib.sha256(inputs.encode()).hexdigest(),output_sha256=hashlib.sha256(run.stdout.encode()).hexdigest(),compiler_flags=flags,initial_volume=volume,initial_area=area,surface_mass_density=2.4e-7,timestep_factor=0.8999999761581421,updates=count,histories=histories)
    output.write_bytes(gzip.compress(json.dumps(doc,separators=(',',':'),allow_nan=False).encode(),mtime=0));print(f'{count} AIRBAGA1 updates across{len(histories)} histories retained')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build_root','scratch','output']:p.add_argument(name,type=Path)
    a=p.parse_args();probe(a.vendor,a.build_root,a.scratch,a.output)
