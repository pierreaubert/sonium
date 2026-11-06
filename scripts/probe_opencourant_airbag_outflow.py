"""Compile original AIRBAGB1 isentropic cap, mixture enthalpy and species losses."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
from probe_opencourant_fabric_reference import COMMIT
from probe_opencourant_airbag_thermo import probe as thermo_probe


def probe(vendor,build_root,scratch,output):
    scratch.mkdir(parents=True,exist_ok=False)
    dependency=scratch/'thermo.json.gz';thermo_probe(vendor,build_root,scratch/'thermo',dependency)
    base=(scratch/'thermo/oracle.F').read_text()
    prefix=base[:base.index('      READ(*,*)NM,NT')]
    raw=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:engine/source/airbag/airbagb1.F']);source=raw.decode()
    h=source[source.index('       RO    = AMTOT/VOL'):source.index('C--------------------------------\nC      outgoing flux',source.index('       RO    = AMTOT/VOL'))]
    a=source.index('       AOUTOT=AISENT+AISENT1+ACHEMK');b=source.index('        IF(ACHEMK>ZERO)THEN',a)
    flow=source[a:b]+'       ENDIF\n'
    a=source.index('       RMWI=RVOLU(10)');b=source.index('C---------------------------------------------\nC      AIRBAG COMMUNIQUANTS',a)
    split=source[a:b]
    decl='''      DOUBLE PRECISION RO,HSPEC,PCRIT,AOUTOT,AISENT,AISENT1,
     . ACHEMK,FCHEMK,UISENT,FLOUT,DMOUT,TOUT,ROEX,VMAX,RNMI,
     . LOSS_M(6),LOSS_E(6)
'''
    prefix=prefix.replace('      IMPLICIT NONE\n','      IMPLICIT NONE\n'+decl,1)
    wrapper=prefix+'''      NJET=1
      IGEO=0
      IBAGJET=0
      IBAGJET(13,1)=1
      IGEO(22,1)=2
      IGEO(23,1)=5
      DO IK=1,5
        IGEO(100+(IK-1)*2+1,1)=IK
      ENDDO
      DO
        RVOLU=0D0
        RBAGJET=0D0
        READ(*,*,IOSTAT=STATUS)P,TBAG,AMTOT,GAMA,RNM,GMI,
     . (RBAGJET(21+(KS-1)*4,1),KS=1,5),VOL,AREA,AISENT,DT1,PEXT
        IF(STATUS<0)EXIT
        IF(STATUS/=0)STOP 1
        RVOLU(7)=PM(21,1)
        RVOLU(8)=PM(22,1)
        RVOLU(9)=PM(23,1)
        RVOLU(56)=PM(24,1)
        RVOLU(57)=PM(25,1)
        RVOLU(58)=PM(26,1)
        RVOLU(10)=PM(27,1)/PM(20,1)
        RVOLU(11)=GMI
        RVOLU(14)=RNM
        R_IGC1=PM(27,1)
        ROEX=0D0
        VMAX=0D0
        AISENT1=0D0
        ACHEMK=0D0
'''+h+flow+split+'''        LOSS_M(1)=RVOLU(24)
        LOSS_E(1)=RVOLU(22)
        DO IK=1,5
          KK=20+(IK-1)*4
          LOSS_M(IK+1)=RBAGJET(KK+3,1)
          LOSS_E(IK+1)=RBAGJET(KK+4,1)
        ENDDO
        WRITE(*,'(*(ES26.17E3,1X))')HSPEC,PCRIT,VMAX,ROEX,
     . UISENT,FLOUT,DMOUT,DMOUT*HSPEC,LOSS_M,LOSS_E
      ENDDO
      END
'''
    file=scratch/'oracle.F';file.write_text(wrapper)
    initial=json.loads(gzip.decompress(dependency.read_bytes()))
    flags=initial['compiler_flags'];exe=scratch/'oracle';subprocess.run(['gfortran',*flags,str(file),'-o',str(exe)],check=True)
    controls=[];lines=[]
    # Include initial and five mixed compositions from independently compiled A histories.
    selections=[initial['histories'][i]['steps'][j] for i,j in [(0,0),(0,10),(0,50),(0,100),(2,165),(7,165)]]
    for index,s in enumerate(selections):
        r=s['response'];base_pressure=r[0]
        for ratio in [.5,1.,1.001,1.5,3.,10.]:
            for area_scale in [0.,.01,1.,1e6]:
                for dt in [0.,1e-4,.25]:
                    control=dict(state=index,pressure=base_pressure*ratio,temperature=r[1],mass=r[2],gamma=r[3],rnm=r[4],initial_mass=r[6],stored=r[11:16],volume=s['volume'],area=s['area'],open_area=s['area']*area_scale,dt=dt,external_pressure=.00010135)
                    controls.append(control)
                    values=[control[k] for k in ['pressure','temperature','mass','gamma','rnm','initial_mass']]+control['stored']+[control[k] for k in ['volume','area','open_area','dt','external_pressure']]
                    lines.append(' '.join(format(v,'.17g') for v in values))
    inputs='\n'.join(lines)+'\n';(scratch/'inputs.txt').write_text(inputs)
    run=subprocess.run([str(exe)],input=inputs,text=True,capture_output=True);(scratch/'output.txt').write_text(run.stdout);(scratch/'stderr.txt').write_text(run.stderr);run.check_returncode()
    rows=run.stdout.splitlines()[5:]
    if len(rows)!=len(controls):raise ValueError('Incomplete AIRBAGB1 flow controls')
    for c,row in zip(controls,rows,strict=True):
        values=list(map(float,row.split()))
        if len(values)!=20 or not all(map(math.isfinite,values)):raise ValueError('Invalid AIRBAGB1 response')
        c['response']=values
    doc=dict(commit=COMMIT,full_case_qualified=False,physical_work_certified=False,scope='Selected AIRBAGB1 one isentropic porous outlet;unchanged complete mixture enthalpy,common velocity cap,isentropic flow and mole-weighted species mass/enthalpy split. Six compiled A-phase compositions,six pressure ratios,four areas andthree timesteps;no source contact/area gating or complete bag qualification.',source=dict(path='engine/source/airbag/airbagb1.F',sha256=hashlib.sha256(raw).hexdigest()),dependency=dict(path=str(dependency),sha256=hashlib.sha256(dependency.read_bytes()).hexdigest()),wrapper_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),input_sha256=hashlib.sha256(inputs.encode()).hexdigest(),output_sha256=hashlib.sha256(run.stdout.encode()).hexdigest(),compiler_flags=flags,controls=controls)
    output.write_bytes(gzip.compress(json.dumps(doc,separators=(',',':'),allow_nan=False).encode(),mtime=0));print(f'{len(controls)} AIRBAGB1 flow/species controls retained')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build_root','scratch','output']:p.add_argument(name,type=Path)
    a=p.parse_args();probe(a.vendor,a.build_root,a.scratch,a.output)
