"""Compile selected MHVIS3 history, local forces and reported work on ordinary quads."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from probe_opencourant_fabric_reference import COMMIT
from probe_opencourant_tr3_runtime import unit as base_unit


def mhvis_unit(source):
    routine=base_unit(source,'MHVIS3')
    routine=routine.replace('NIXTG=6,','NIXTG=6,NIXC=7,NPROPGI=300,NPSAV=12,NUMELS=0,\n     . INVSTR=110,NODADT=0,IDT1SH=0,IDTMINS=0,')
    routine=routine.replace('      COMMON /MINIQA_STEP/ DT1','''      COMMON /MINIQA_STEP/ DT1
      DOUBLE PRECISION HVISC,HELAS,EHOUR
      COMMON /MINIQA_HOUR/ HVISC,HELAS,EHOUR''')
    routine=routine.replace('TT=0D0','TT=0D0,HUNDRED=100D0,ONE_OVER_12=1D0/12D0,ONE_OVER_9=1D0/9D0')
    return routine


def probe(vendor,scratch,output,material=19):
    if material not in (19,58):raise ValueError("Unsupported fabric material")
    scratch.mkdir(parents=True,exist_ok=False)
    path='engine/source/airbag/mhvis3.F'
    raw=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{path}'])
    routine=mhvis_unit(raw.decode())
    scalars='THK OFF PX1 PX2 PY1 PY2 DT1C SSP RHO STI EANI STIR THK0 VISCMX ALPE RX1 RX2 RX3 RX4 RY1 RY2 RY3 RY4 VX1 VX2 VX3 VX4 VY1 VY2 VY3 VY4 VZ1 VZ2 VZ3 VZ4 B11 B12 B13 B14 B21 B22 B23 B24 AREA YM PR VHX VHY H11 H12 H13 H14 H21 H22 H23 H24 H31 H32 H33 H34 H1 H2 A1'.split()
    wrapper='''      PROGRAM MHVIS_CONTROLS
      IMPLICIT NONE
      INTEGER I,J,STATUS,RESET,IXC(7,1),PID(1),MAT(1),IPARTC(1),IGEO(300,1)
      DOUBLE PRECISION PM(200,1),GEO(300,1),HOUR(1,5),PARTSAV(12,1),
     . HVISC,HELAS,EHOUR,OLDWORK
      COMMON /MINIQA_HOUR/ HVISC,HELAS,EHOUR
'''
    wrapper+=''.join('      DOUBLE PRECISION '+','.join(n+'(1)' for n in scalars[i:i+6])+'\n' for i in range(0,len(scalars),6))
    wrapper+='''      IXC(:,1)=(/1,1,2,3,4,0,0/)
      PID=1
      MAT=1
      IPARTC=1
      IGEO=0
      IGEO(11,1)=9
      PM=0D0
      GEO=0D0
      OFF=1D0
      THK=.3D0
      THK0=.3D0
      RHO=8D-7
      YM=.38D0/(1D0-.35D0*.35D0)
      PR=.35D0
      A1=.38D0/(1D0-.35D0*.35D0)
      SSP=SQRT(A1(1)/RHO(1))
      VISCMX=SQRT(1D0+.25D0*.25D0)-.25D0
      ALPE=1D0
      RX1=0D0
      RX2=0D0
      RX3=0D0
      RX4=0D0
      RY1=0D0
      RY2=0D0
      RY3=0D0
      RY4=0D0
      DO
      READ(*,*,IOSTAT=STATUS)RESET,DT1C,AREA,PX1,PX2,PY1,PY2,VHX,VHY,
     . VX1,VX2,VX3,VX4,VY1,VY2,VY3,VY4,VZ1,VZ2,VZ3,VZ4,
     . GEO(17,1),HVISC,HELAS
      IF(STATUS<0)EXIT
      IF(STATUS/=0)STOP 1
      IF(RESET==1)THEN
        HOUR(1,:)=(/1D-5,-2D-5,3D-5,4D-5,-5D-5/)
        PARTSAV=0D0
        EANI=0D0
        EHOUR=0D0
      ENDIF
      OLDWORK=EANI(1)
      H1=.01D0
      H2=.01D0
      STI=0D0
      STIR=0D0
      CALL MHVIS3(1,1,PM,THK,HOUR,OFF,PX1,PX2,PY1,PY2,IXC,DT1C,
     . SSP,RHO,STI,EANI,GEO,PID,STIR,MAT,THK0,VISCMX,ALPE,IPARTC,
     . PARTSAV,4,0,11,RX1,RX2,RX3,RX4,RY1,RY2,RY3,RY4,
     . VX1,VX2,VX3,VX4,VY1,VY2,VY3,VY4,VZ1,VZ2,VZ3,VZ4,
     . B11,B12,B13,B14,B21,B22,B23,B24,AREA,YM,PR,VHX,VHY,
     . H11,H12,H13,H14,H21,H22,H23,H24,H31,H32,H33,H34,H1,H2,IGEO,1,19,A1)
      WRITE(*,'(*(ES26.17E3,1X))')HOUR,H11,H12,H13,H14,H21,H22,H23,H24,
     . H31,H32,H33,H34,B11,B12,B13,B14,B21,B22,B23,B24,
     . EANI,PARTSAV(8,1),EHOUR,H1,H2,EANI(1)-OLDWORK
      ENDDO
      END
'''
    if material==58:
        wrapper=wrapper.replace('IGEO(11,1)=9','IGEO(11,1)=51').replace('YM=.38D0/(1D0-.35D0*.35D0)','YM=.38D0').replace('PR=.35D0','PR=0D0').replace('A1=.38D0/(1D0-.35D0*.35D0)','A1=.38D0').replace('SQRT(1D0+.25D0*.25D0)-.25D0','SQRT(1D0+.075D0*.075D0)-.075D0').replace('PARTSAV,4,0,11,','PARTSAV,4,0,4,').replace('IGEO,1,19,A1)','IGEO,1,58,A1)').replace('GEO(17,1),HVISC,HELAS','GEO(17,1),HVISC,HELAS,SSP')
    file=scratch/'oracle.F';file.write_text(wrapper+routine)
    flags=['-O0','-ffp-contract=off','-ffixed-line-length-none','-fcheck=all'];exe=scratch/'oracle'
    subprocess.run(['gfortran',*flags,str(file),'-o',str(exe)],check=True)
    dependency=Path('crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT')/('cforc_runtime_source.json.gz' if material==19 else 'fabric58_cforc_source.json.gz')
    base=json.loads(gzip.decompress(dependency.read_bytes()))
    if base['commit']!=COMMIT or len(base['controls'])!=(21276 if material==19 else 21168):raise ValueError('Ordinary quad dependency changed')
    actual_path=Path('crates/sonium-fem/tests/fixtures/fabric58_runtime_source.json')
    actual=json.loads(actual_path.read_text()) if material==58 else None
    points={c['element']:c for c in actual['controls']} if actual else {}
    controls=[];lines=[]
    for idx,c in enumerate(base['controls']):
        reset=idx%12==0;g=c['geometry_fields'];v=c['raw'][8:20]
        h4=(0. if c['geometry']<1764 else .0001) if material==19 else (.0001 if c['geometry']%3==2 else 0.)
        control=dict(geometry=c['geometry'],reset=reset,dt=c['dt'],area=g[19],coefficient=g[15:19],hourglass=g[20:22],velocity=[v[i:i+4] for i in [0,4,8]],v_shape_coefficient=h4,hvisc=.5,helas=.5)
        if material==58:control['sound_speed']=points[base['shapes'][c['geometry']]['element']]['steps'][idx%6]['sound_speed']
        controls.append(control)
        values=[int(reset),c['dt'],g[19],*g[15:19],*g[20:22],*v,h4,.5,.5]
        if material==58:values.append(control['sound_speed'])
        lines.append(' '.join(format(v,'.17g') for v in values))
    inputs='\n'.join(lines)+'\n';(scratch/'inputs.txt').write_text(inputs)
    result=subprocess.check_output([str(exe)],input=inputs,text=True);(scratch/'output.txt').write_text(result);rows=result.splitlines()
    if len(rows)!=len(controls):raise ValueError('Incomplete MHVIS history')
    for c,row in zip(controls,rows,strict=True):
        values=list(map(float,row.split()))
        if len(values)!=31:raise ValueError('MHVIS output layout')
        c.update(history=values[:5],force=values[5:17],moment=values[17:25],reported_work=values[25:28],increment_coefficient=values[28:30],work_increment=values[30])
    doc=dict(commit=COMMIT,material=material,full_case_qualified=False,physical_work_certified=False,scope='Selected ordinary IHBE4/ISMSTR11 MHVIS3 on frozen-reference geometry,active shells,no nodal/mass-scaled timestep. Twelve carried-state epochs per shape. V-shape coefficient0 on original shapes;nonzero on9 distorted controls. Not a full bag trajectory.',
             sources=[dict(path=path,sha256=hashlib.sha256(raw).hexdigest())],dependency=dict(path=str(dependency),sha256=hashlib.sha256(dependency.read_bytes()).hexdigest()),
             wrapper_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),input_sha256=hashlib.sha256(inputs.encode()).hexdigest(),output_sha256=hashlib.sha256(result.encode()).hexdigest(),
             compiler_flags=flags,compiler_version=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],density=8e-7,young=(.38/(1-.35*.35) if material==19 else .38),thickness=.3,sound_speed=((.38/(1-.35*.35) if material==19 else .38)/8e-7)**.5,membrane_coefficient=.01,flexural_coefficient=.01,initial_history=[1e-5,-2e-5,3e-5,4e-5,-5e-5],controls=controls)
    if material==58:
        doc['scope']='Original MHVIS3 with LAW58 YM.38/nu0/ISMSTR4/IGTYP51, active ordinary shells, no nodal/mass scaling. Twelve carried-state controls per current geometry; original folded/reference geometry and separately distorted copies. Nonzero V-shape damping only on distorted copies. Sound speeds supplied from audited actual startup material observations; no full trajectory claim.'
        doc['actual_material_dependency']=dict(path=str(actual_path),sha256=hashlib.sha256(actual_path.read_bytes()).hexdigest())
    output.write_bytes(gzip.compress(json.dumps(doc,separators=(',',':'),allow_nan=False).encode(),mtime=0));print(f'{len(controls)} MHVIS3 source updates retained')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','scratch','output']:p.add_argument(name,type=Path)
    p.add_argument('--material',type=int,choices=[19,58],default=19)
    a=p.parse_args();probe(a.vendor,a.scratch,a.output,a.material)
