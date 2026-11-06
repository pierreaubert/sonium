"""Compile pinned R4CUM3 on original spring frames and independent six-mode loads."""
import argparse
import ctypes as ct
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from audit_auto_selection_runtime import PIN, REFERENCE
from probe_opencourant_qbat_velocity import constant_provenance


def probe(vendor,build,scratch,output):
    scratch.mkdir(parents=True,exist_ok=False)
    relative='engine/source/elements/spring/r4cum3.F'
    raw=subprocess.check_output(['git','-C',str(vendor),'show',PIN+':'+relative])
    compatibility=constant_provenance(raw,(build/relative).read_bytes())
    (scratch/'r4cum3.F').write_bytes(raw)
    wrapper='''      SUBROUTINE CONTROL(AXES,FORCES,XLEN,RESULT)
#include "implicit_f.inc"
#include "mvsiz_p.inc"
      DOUBLE PRECISION AXES(3,3),FORCES(6),XLEN,RESULT(24)
      DOUBLE PRECISION F(3,2),XM(3,2),STI(3,1),STIR(3,1),
     . STIFN(2),STIFR(2)
      INTEGER NC1(1),NC2(1),I
'''
    names='FORX FORY FORZ XMOM YMOM ZMOM FX1 FX2 FY1 FY2 FZ1 FZ2 MX1 MX2 MY1 MY2 MZ1 MZ2 AL EXX EYX EZX EXY EYY EZY EXZ EYZ EZZ'.split()
    for name in names:wrapper+=f'      DOUBLE PRECISION {name}(MVSIZ)\n'
    wrapper+='      F=ZERO\n      XM=ZERO\n      STI=ZERO\n      STIR=ZERO\n      STIFN=ZERO\n      STIFR=ZERO\n      NC1=1\n      NC2=2\n      AL(1)=XLEN\n'
    for i,name in enumerate(names[:6]):wrapper+=f'      {name}(1)=FORCES({i+1})\n'
    for i,name in enumerate(names[-9:]):wrapper+=f'      {name}(1)=AXES({i%3+1},{i//3+1})\n'
    wrapper+='''      CALL R4CUM3(F,FORX,FORY,FORZ,XM,XMOM,YMOM,ZMOM,
     . STI,STIR,STIFN,STIFR,FX1,FX2,FY1,FY2,FZ1,FZ2,
     . MX1,MX2,MY1,MY2,MZ1,MZ2,AL,EXX,EYX,EZX,EXY,EYY,
     . EZY,EXZ,EYZ,EZZ,NC1,NC2,1)
      RESULT(1:3)=F(:,1)
      RESULT(4:6)=F(:,2)
      RESULT(7:9)=XM(:,1)
      RESULT(10:12)=XM(:,2)
'''
    for i,name in enumerate('FX1 FY1 FZ1 FX2 FY2 FZ2 MX1 MY1 MZ1 MX2 MY2 MZ2'.split()):
        wrapper+=f'      RESULT({13+i})={name}(1)\n'
    wrapper+='      END\n';(scratch/'wrapper.F').write_text(wrapper)
    paths=['common_source/includes','common_source/modules','engine/share/includes','engine/share/r8','engine/share/spe_inc','engine/cbuild_engine_linux64_gf/CMakeFiles/includes_engine_linux64_gf','engine/cbuild_engine_linux64_gf/CMakeFiles/modules']
    inc=['-I'+str(build/p) for p in paths]
    flags=['-O0','-shared','-fPIC','-ffp-contract=off','-frounding-math','-DMYREAL8','-DCOMP_GFORTRAN=1','-DCPP_mach=CPP_p4linux964','-DCPP_rel=80','-DCPP_comp=f90','-ffixed-line-length-none','-std=legacy','-fcheck=all']
    library=scratch/'probe.so'
    subprocess.run(['gfortran',*flags,*inc,str(scratch/'r4cum3.F'),str(scratch/'wrapper.F'),'-o',str(library)],check=True)
    preprocessed=subprocess.check_output(['gfortran',*flags,*inc,'-E',str(scratch/'r4cum3.F')])
    (scratch/'r4cum3.preprocessed.F').write_bytes(preprocessed)
    headers=set(re.findall(r'^# \d+ "([^"]+)"',preprocessed.decode(),re.M))
    hashes={relative:hashlib.sha256(raw).hexdigest()}
    for name in headers:
        p=Path(name)
        if p.is_relative_to(build):hashes[str(p.relative_to(build))]=hashlib.sha256(p.read_bytes()).hexdigest()
    modules={}
    for relative_module in ['common_source/modules/constant_mod.F','common_source/modules/precision_mod.F90','engine/share/spe_inc/mvsiz_mod.F90']:
        pinned_module=subprocess.check_output(['git','-C',str(vendor),'show',PIN+':'+relative_module])
        current_module=(build/relative_module).read_bytes()
        if relative_module.endswith('.F90'):
            # Free-form copyright headers are real Fortran ! comments.
            # Preserve every other byte, including all executable declarations.
            payload=lambda raw:b''.join(line for line in raw.splitlines(keepends=True)
                                        if not line.lstrip().startswith(b'!Copyright>'))
            if payload(pinned_module)!=payload(current_module):
                raise ValueError('Free-form module executable payload differs from pin')
            module_compatibility=dict(pinned_source_sha256=hashlib.sha256(pinned_module).hexdigest(),
                build_source_sha256=hashlib.sha256(current_module).hexdigest(),
                executable_payload_sha256=hashlib.sha256(payload(pinned_module)).hexdigest(),
                executable_payload_identical=True,copyright_comment_only_difference=pinned_module!=current_module)
        else:
            module_compatibility=constant_provenance(pinned_module,current_module)
        modules[relative_module]=dict(compatibility=module_compatibility,
                                     source_sha256=hashlib.sha256(current_module).hexdigest())
    module_root=build/'engine/cbuild_engine_linux64_gf/CMakeFiles/modules'
    module_artifacts={name:hashlib.sha256((module_root/name).read_bytes()).hexdigest()
                      for name in ['constant_mod.mod','precision_mod.mod','mvsiz_mod.mod']}
    lib=ct.CDLL(str(library.resolve()))
    frame_path=REFERENCE.parent/'spring_frame_runtime_source.json.gz'
    spring_path=REFERENCE.parent/'spring_runtime_source.json.gz'
    frame=json.loads(gzip.decompress(frame_path.read_bytes()));spring=json.loads(gzip.decompress(spring_path.read_bytes()))
    if any(d['commit']!=PIN or d['source_history_values_unchanged']!=26400 or d['full_case_qualified'] for d in [frame,spring]):raise ValueError('Original runtime control identity changed')
    controls=[]
    for f,s in zip(frame['controls'],spring['controls'],strict=True):
        if (f['cycle'],f['element'])!=(s['cycle'],s['element']):raise ValueError('Mixed force epochs')
        actual=s['new']['force']
        patterns=[actual,[0.,0.,0.,0.,0.,0.],[1.,-2.,3.,-4.,5.,-6.],[-19.,7.,-11.,13.,-17.,23.]]
        for pattern,resultants in enumerate(patterns):
            axes=np.array(f['new']['full']).T.copy(order='F');forces=np.array(resultants);size=np.array([f['new']['length']]);result=np.zeros(24)
            lib.control_(*[v.ctypes.data_as(ct.c_void_p) for v in [axes,forces,size,result]])
            if not np.all(np.isfinite(result)) or not np.array_equal(result[12:],-result[:12]):raise ValueError('Invalid source assembly or reporting signs')
            controls.append(dict(cycle=f['cycle'],element=f['element'],pattern=pattern,frame=f['new']['full'],length=float(size[0]),resultants=resultants,force=[result[:3].tolist(),result[3:6].tolist()],moment=[result[6:9].tolist(),result[9:12].tolist()],nodes=f['increment']['nodes'],velocity=f['increment']['velocity'],angular=f['increment']['angular']))
    doc=dict(commit=PIN,case='AMS/auto_element_selection',full_case_qualified=False,physical_work_certified=False,controls=controls,
        source_sha256=hashes,source_compatibility=compatibility,compiler_flags=flags,modules=modules,module_artifacts_sha256=module_artifacts,
        library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),wrapper_sha256=hashlib.sha256(wrapper.encode()).hexdigest(),
        prerequisite_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [frame_path,spring_path]},
        scope='Full pinned R4CUM3 compiled on371 original physical spring frames, each with4 independent six-mode load patterns. Operator controls only.')
    output.write_bytes(gzip.compress(json.dumps(doc,separators=(',',':')).encode(),mtime=0));print(f'{len(controls)} pinned R4CUM3 global force and moment controls')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build','scratch','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();probe(a.vendor,a.build,a.scratch,a.output)
