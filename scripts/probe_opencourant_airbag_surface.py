"""Compile original monitored-volume surface geometry and uniform pressure forces."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from probe_opencourant_fabric_reference import COMMIT, routine
from probe_opencourant_qbat_velocity import constant_provenance


def probe(vendor, build_root, scratch, output):
    scratch.mkdir(parents=True,exist_ok=False)
    paths=['engine/source/airbag/get_volume_area.F90','engine/source/airbag/volpres.F','engine/source/system/parit.F','common_source/modules/constant_mod.F']
    raw=[subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{p}']) for p in paths]
    geometry,pressure,parit=[x.decode() for x in raw[:3]]
    identity=constant_provenance(raw[-1],(build_root/paths[-1]).read_bytes())
    a=geometry.index('                  xx=half*(x(1,nod1)+x(1,nod2))')
    b=geometry.index('\n                end do',a)
    body='\n'.join('      '+line.strip() for line in geometry[a:b].splitlines())+'\n'
    a=pressure.index('      DO I=1,NN');b=pressure.index('      ITYP=IVOLU(2)',a)
    pressure_body=pressure[a:b]
    wrapper='''      PROGRAM AIRBAG_SURFACE
      USE CONSTANT_MOD, ONLY: HALF,THIRD,FOURTH
      IMPLICIT NONE
      TYPE MONVOL_
        DOUBLE PRECISION NORMAL(3,1)
      END TYPE
      TYPE H3D_
        INTEGER N_VECT_FINT,N_VECT_FEXT
      END TYPE
      TYPE(MONVOL_) T_MONVOLN(1)
      TYPE(H3D_) H3D_DATA
      INTEGER I,II,IJK,NOD1,NOD2,NOD3,NOD4,N1,N2,N3,N4,NN,
     . SURF_NODES(1,4),SURF_ELTYP(1),SURF_ELEM(1),ANIM_V(6),
     . OUTP_V(6),NUMELC,NUMELTG,STATUS,AGGREGATE
      DOUBLE PRECISION X(3,4),NORMAL(3,1),F1(1),F2(1),A(3,4),
     . FEXT(3,4),P,DP,PRES,Q,PEXT,FX,FY,FZ,XX,YY,ZZ,
     . X13,Y13,Z13,X24,Y24,Z24,AF6(1,6),VF6(1,6)
      I=1
      II=1
      IJK=1
      NN=1
      NUMELC=1
      NUMELTG=1
      SURF_ELEM=1
      SURF_NODES(1,:)=(/1,2,3,4/)
      NOD1=1
      NOD2=2
      NOD3=3
      NOD4=4
      ANIM_V=0
      OUTP_V=0
      H3D_DATA%N_VECT_FINT=0
      H3D_DATA%N_VECT_FEXT=0
      AF6=0D0
      VF6=0D0
      DO
        READ(*,*,IOSTAT=STATUS)SURF_ELTYP,X,PRES,Q,PEXT,AGGREGATE
        IF(STATUS<0)EXIT
        IF(STATUS/=0)STOP 1
        I=1
        II=1
        A=0D0
        FEXT=0D0
'''+body+'''        DP=Q+PRES-PEXT
'''+pressure_body+'''        IF(AGGREGATE==1)THEN
          CALL SUM_6_FLOAT(1,1,F1,AF6,1)
          CALL SUM_6_FLOAT(1,1,F2,VF6,1)
        ENDIF
        WRITE(*,'(*(ES26.17E3,1X))')NORMAL,F1,F2,A,AF6,VF6
      ENDDO
      END
'''+routine(parit,'SUM_6_FLOAT')
    source=scratch/'oracle.F';source.write_text(wrapper)
    flags=['-O0','-ffp-contract=off','-ffixed-line-length-none','-fcheck=all','-I'+str(build_root/'build/CMakeFiles/modules')]
    exe=scratch/'oracle';subprocess.run(['gfortran',*flags,str(source),'-o',str(exe)],check=True)
    dependency=Path('crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT/initial_state_source.json.gz')
    initial=json.loads(gzip.decompress(dependency.read_bytes()))
    if initial['commit']!=COMMIT or len(initial['controls'])!=618:raise ValueError('Original initial-state provenance changed')
    controls=[];lines=[]
    for c in initial['controls']:
        for mode in ['folded','reference','warped']:
            if mode=='warped':
                corners=[[x+.002*y,z+.001*x*x,y-.03*z+.0001*x*y] for x,y,z in c['folded']]
            else:corners=c[mode]
            quad=corners if len(corners)==4 else corners+[corners[2]]
            kind=3 if len(corners)==4 else 7
            for pi,(p,q,pext) in enumerate([(0.00010135,0.,0.00010135),(.002,0.,.00010135),(.00002,.00003,.00010135),(.002,.0002,.0001)]):
                aggregate=c['element'] is not None and mode=='folded' and pi==0
                control=dict(element=c['element'],mode=mode,kind=kind,corners=corners,pressure=p,viscous_pressure=q,external_pressure=pext,aggregate=aggregate)
                controls.append(control)
                lines.append(' '.join(format(v,'.17g') for v in [kind,*sum(quad,[]),p,q,pext,int(aggregate)]))
    inputs='\n'.join(lines)+'\n';(scratch/'inputs.txt').write_text(inputs)
    result=subprocess.check_output([str(exe)],input=inputs,text=True);(scratch/'output.txt').write_text(result)
    rows=result.splitlines()
    if len(rows)!=len(controls):raise ValueError('Incomplete surface controls')
    for c,line in zip(controls,rows,strict=True):
        c['response']=list(map(float,line.split()))
        if len(c['response'])!=29:raise ValueError('Surface response layout changed')
    if sum(c['aggregate'] for c in controls)!=612:raise ValueError('Incomplete original surface aggregate')
    doc=dict(commit=COMMIT,full_case_qualified=False,physical_work_certified=False,scope='Unchanged get_volume_area surface geometry blocks,full uniform VOLPRE loop with uniform non-jet pressures,and full SUM_6_FLOAT. All612 original folded/reference/warped faces and6 distorted triangle controls. Original folded aggregate only;not full airbag dynamics.',sources=[dict(path=p,sha256=hashlib.sha256(b).hexdigest()) for p,b in zip(paths,raw,strict=True)],constants=identity,dependency=dict(path=str(dependency),sha256=hashlib.sha256(dependency.read_bytes()).hexdigest()),wrapper_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),input_sha256=hashlib.sha256(inputs.encode()).hexdigest(),output_sha256=hashlib.sha256(result.encode()).hexdigest(),compiler_flags=flags,compiler_version=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],controls=controls,original_area=sum(controls[-1]['response'][17:23]),original_volume=sum(controls[-1]['response'][23:29]))
    output.write_bytes(gzip.compress(json.dumps(doc,separators=(',',':'),allow_nan=False).encode(),mtime=0));print(f'{len(controls)} surface controls;area{doc["original_area"]};volume{doc["original_volume"]}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build_root','scratch','output']:p.add_argument(name,type=Path)
    a=p.parse_args();probe(a.vendor,a.build_root,a.scratch,a.output)
