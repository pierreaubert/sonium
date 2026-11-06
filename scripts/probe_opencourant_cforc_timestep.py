"""Compile selected ordinary-quad CDLEN3/CDT3 characteristic length and timestep."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
from probe_opencourant_fabric_reference import COMMIT
from probe_opencourant_tr3_runtime import unit as base_unit
from probe_opencourant_qbat_velocity import constant_provenance


def probe(vendor,build_root,scratch,output,material=19):
    if material not in (19,58):raise ValueError("Unsupported fabric material")
    scratch.mkdir(parents=True,exist_ok=False)
    paths=['engine/source/elements/shell/coque/cdlen3.F','engine/source/elements/shell/coque/cdt3.F','engine/source/elements/shell/coque/cforc3.F','common_source/modules/constant_mod.F']
    raw=[subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{p}']) for p in paths]
    length,timestep,caller=[v.decode() for v in raw[:3]]
    identity=constant_provenance(raw[3],(build_root/paths[3]).read_bytes())
    unit=base_unit(length,'CDLEN3').replace('NIXTG=6,','NIXTG=6,INVSTR=110,')
    def loop(source,anchor):
        a=source.index(anchor);end=re.search(r'(?m)^ +END *DO[^\n]*\n',source[a:])
        if end is None:raise ValueError('Missing loop terminator')
        return source[a:a+end.end()]
    visc=loop(caller,'      DO I=JFT,JLT\n        VISCMX(I) = SQRT')
    dt=loop(timestep,'         DO I=JFT,JLT\n           ALDT(I)=ALDT(I)*VISCMX(I)')
    stiffness=loop(timestep,'       DO I=JFT,JLT\n         DIVM=MAX(ALDT(I)*ALDT(I),EM20)')
    wrapper='''      PROGRAM CFORC_TIMESTEP
      USE CONSTANT_MOD, ONLY: ONE,ZERO,HALF,EM20,ZEP81
      IMPLICIT NONE
      INTEGER I,JFT,JLT,STATUS,MAT(1),PID(1)
      PARAMETER(JFT=1,JLT=1)
      DOUBLE PRECISION X2(1),Y2(1),X3(1),Y3(1),X4(1),Y4(1),
     . AREA(1),ALDT(1),OFF(1),PM(200,1),GEO(300,1),THK(1),
     . YM(1),SSP(1),VISCMX(1),ALPE(1),DTFAC1(7),DT(1),VOL0(1),
     . STI(1),STIR(1),DIVM,RAW_LENGTH(1)
      MAT=1
      PID=1
      PM=0D0
      GEO=0D0
      OFF=1D0
      ALPE=1D0
      DO
      READ(*,*,IOSTAT=STATUS)X2,Y2,X3,Y3,X4,Y4,AREA,THK,YM,SSP,
     . VISCMX,GEO(13,1),GEO(14,1),DTFAC1(3)
      IF(STATUS<0)EXIT
      IF(STATUS/=0)STOP 1
      CALL CDLEN3(1,1,PM,OFF,AREA,X2,X3,X4,Y2,Y3,Y4,ALDT,MAT,GEO,PID,4)
      RAW_LENGTH=ALDT
      VOL0=THK*AREA
'''+visc+dt+stiffness+'''      WRITE(*,'(*(ES26.17E3,1X))')RAW_LENGTH,VISCMX,ALDT,DT,STI,STIR
      ENDDO
      END
'''+unit
    file=scratch/'oracle.F';file.write_text(wrapper)
    modules=build_root/'build/CMakeFiles/modules'
    if not modules.is_dir():modules=build_root/'engine/cbuild_engine_linux64_gf/CMakeFiles/modules'
    flags=['-O0','-ffp-contract=off','-ffixed-line-length-none','-fcheck=all','-I'+str(modules)]
    exe=scratch/'oracle';subprocess.run(['gfortran',*flags,str(file),'-o',str(exe)],check=True)
    if material==19:
        dependency=Path('crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/fabric19_ordinary_source.json.gz');base=json.loads(gzip.decompress(dependency.read_bytes()))
        if base['commit']!=COMMIT or base['steps']!=42552:raise ValueError('Coupled ordinary-quad dependency changed')
        controls=[];lines=[]
        for idx,s in enumerate(base['scenarios'][::8]):
            c=s['initial'];local=sum(c['local'][1:],[]);area=s['steps'][0]['geometry'][19]
            for damping in [0.,.25]:
                for hg in [.01,2.]:
                    control=dict(initial=idx,local=local,area=area,thickness=c['thickness'],processed_young=s['processed_young'],sound_speed=s['steps'][0]['response'][21],damping=damping,membrane_hourglass=hg,flexural_hourglass=hg,factor=0.8999999761581421)
                    controls.append(control)
                    values=[*local,area,c['thickness'],s['processed_young'],control['sound_speed'],damping,hg,hg,control['factor']]
                    lines.append(' '.join(format(v,'.17g') for v in values))
    else:
        dependency=Path('crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/fabric58_cforc_source.json.gz')
        base=json.loads(gzip.decompress(dependency.read_bytes()))
        if base['commit']!=COMMIT or len(base['controls'])!=21168:raise ValueError('LAW58 geometry dependency changed')
        actual_path=Path('crates/sonium-fem/tests/fixtures/fabric58_runtime_source.json')
        actual=json.loads(actual_path.read_text());points={c['element']:c for c in actual['controls']}
        controls=[];lines=[]
        for idx,c in enumerate(base['controls'][::12]):
            g=c['geometry_fields'];local=g[9:15];area=g[19]
            sound=points[base['shapes'][c['geometry']]['element']]['steps'][idx%6]['sound_speed']
            for damping in [0.,.07500000000000001,.35]:
                for hg in [.01,2.]:
                    control=dict(initial=idx,local=local,area=area,thickness=.3,processed_young=.38,sound_speed=sound,damping=damping,membrane_hourglass=hg,flexural_hourglass=hg,factor=.8999999761581421)
                    controls.append(control)
                    values=[*local,area,.3,.38,sound,damping,hg,hg,control['factor']]
                    lines.append(' '.join(format(v,'.17g') for v in values))
    if len(controls)!=(2364 if material==19 else 10584):raise ValueError('Timestep shape/control coverage')
    inputs='\n'.join(lines)+'\n';(scratch/'inputs.txt').write_text(inputs)
    result=subprocess.check_output([str(exe)],input=inputs,text=True);(scratch/'output.txt').write_text(result);rows=result.splitlines()
    if len(rows)!=len(controls):raise ValueError('Incomplete ordinary-quad timestep output')
    for c,row in zip(controls,rows,strict=True):
        values=list(map(float,row.split()))
        if len(values)!=6:raise ValueError('Ordinary-quad timestep output layout')
        c['response']=values
    doc=dict(commit=COMMIT,material=material,full_case_qualified=False,scope='Full selected CDLEN3 routine and unchanged default CDT3 timestep/stiffness blocks. Active ordinary IHBE4/INVSTR110 shells,no nodal timestep/mass scaling/deletion. Original HM/HF.01 plus separate strong-hourglass controls at2;no full trajectory claim.',sources=[dict(path=p,sha256=hashlib.sha256(v).hexdigest()) for p,v in zip(paths,raw,strict=True)],constants=identity,dependency=dict(path=str(dependency),sha256=hashlib.sha256(dependency.read_bytes()).hexdigest()),wrapper_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),input_sha256=hashlib.sha256(inputs.encode()).hexdigest(),output_sha256=hashlib.sha256(result.encode()).hexdigest(),compiler_flags=flags,compiler_version=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],controls=controls)
    if material==58:
        doc['scope']='Full CDLEN3 and selected default CDT3 blocks on LAW58 current geometry with processed YM.38, audited actual startup sound speeds, original damping.075 and separate undamped/material-dominant damping.35 controls. Original hourglass.01 and strong-hourglass2 controls; no full transient claim.'
        doc['actual_material_dependency']=dict(path=str(actual_path),sha256=hashlib.sha256(actual_path.read_bytes()).hexdigest())
    output.write_bytes(gzip.compress(json.dumps(doc,separators=(',',':'),allow_nan=False).encode(),mtime=0));print(f'{len(controls)} selected CDLEN3/CDT3 controls retained')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build_root','scratch','output']:p.add_argument(name,type=Path)
    p.add_argument('--material',type=int,choices=[19,58],default=19)
    a=p.parse_args();probe(a.vendor,a.build_root,a.scratch,a.output,a.material)
