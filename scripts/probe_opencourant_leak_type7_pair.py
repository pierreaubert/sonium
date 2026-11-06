"""Compile pinned I7DST3 and selected I7FOR3 quad/triangle force controls."""
import argparse
import ctypes as ct
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from probe_opencourant_fabric_reference import COMMIT
from probe_opencourant_quad_gap import arguments,force_wrapper
from probe_opencourant_qbat_velocity import constant_provenance


def probe(vendor,build,scratch,output):
    scratch.mkdir(parents=True,exist_ok=False)
    paths=['engine/source/interfaces/int07/i7dst3.F','engine/source/interfaces/int07/i7for3.F','common_source/modules/constant_mod.F']
    raw=[subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{p}']) for p in paths]
    identity=constant_provenance(raw[2],(build/paths[2]).read_bytes())
    dst=raw[0].decode();force=raw[1].decode();wrapper,fp=force_wrapper(force)
    first,rest=wrapper.split('\n',1);wrapper=first[:-1]+',DT1INV)\n'+rest.replace('      DT1INV=0D0\n','');fp.append('DT1INV')
    wrapper+='''      INTEGER FUNCTION GETSIZE()
#include "mvsiz_p.inc"
      GETSIZE=MVSIZ
      END
      SUBROUTINE I7CMAJ()
      STOP 99
      END
'''
    (scratch/'i7dst3.F').write_bytes(raw[0]);(scratch/'wrapper.F').write_text(wrapper)
    includes=[build/'common_source/includes',build/'common_source/modules',build/'engine/share/includes',build/'engine/share/r8',build/'engine/share/spe_inc',build/'build/CMakeFiles/includes_engine_linux64_gf',build/'build/CMakeFiles/modules']
    flags=['-O0','-shared','-fPIC','-ffp-contract=off','-frounding-math','-DMYREAL8','-DCOMP_GFORTRAN=1','-DCPP_mach=CPP_p4linux964','-DCPP_rel=80','-DCPP_comp=f90','-ffixed-line-length-none','-fallow-argument-mismatch','-fallow-invalid-boz','-std=legacy','-fcheck=all']
    exe=scratch/'probe.so';subprocess.run(['gfortran',*flags,*[f'-I{p}' for p in includes],str(scratch/'i7dst3.F'),str(scratch/'wrapper.F'),'-o',str(exe)],check=True)
    lib=ct.CDLL(str(exe.resolve()));n=lib.getsize_();params=arguments(dst,'I7DST3')
    integers=set('JLT JLT_NEW INACTI INTFRIC ITIED JLT_TIED IORTHFRIC CAND_N CN_LOC CAND_E CE_LOC NSVG KINI IX1 IX2 IX3 IX4 INDEX INTTH IELECI NSMS IPARTFRICSI IPARTFRICMI IREP_FRICMI IRECT ICURV IADM'.split())
    arrays={name:np.zeros(8*n,dtype=np.int32 if name in integers else np.float64) for name in params}
    for name in fp:arrays.setdefault(name,np.zeros(1))
    root=Path(__file__).resolve().parents[1];deck=root/'crates/sonium-qa/decks/leak_mat_original/run2_LAW19_quads/RBPLI_0000.rad'
    nodes={};faces={};section=''
    for line in deck.read_text().splitlines():
        if line.startswith('/'):section=line
        elif line.strip() and not line.startswith('#'):
            cells=line.split()
            if section=='/NODE':nodes[int(cells[0])]=list(map(float,cells[1:4]))
            elif section.startswith(('/SHELL/','/SH3N/')):
                count=4 if section.startswith('/SHELL/') else 3
                fields=[int(line[10*i:10*(i+1)]) for i in range(count+1)];faces[fields[0]]=fields[1:]
    controls=[]
    for element,ids in sorted(faces.items()):
        master=np.array([nodes[id] for id in ids]);triangle=len(ids)==3
        center=master.mean(axis=0);normal=np.cross(master[1]-master[0],master[2]-master[0]);normal/=np.linalg.norm(normal)
        if triangle:master=np.vstack([master,master[-1]])
        for foot in [center,.9*master[0]+.1*center,1.25*master[0]-.25*center]:
            for height in [.15,.8,1.,1.01]:
                for speed in [-2.,0.,2.]:
                    for a in arrays.values():a.fill(0)
                    for name in ['JLT','CAND_E','CE_LOC','CN_LOC','INDEX']:arrays[name][0]=1
                    arrays['CAND_N'][0]=arrays['NSVG'][0]=5;arrays['INACTI'][0]=-5;arrays['STIF'][0]=.3*.43304843304843305;arrays['GAPV'][0]=2.
                    mv=np.array([[.01*j,-.02*j,.03*j] for j in range(4)])
                    if triangle:mv[3]=mv[2]
                    sv=normal*speed+np.array([.03,-.01,.02]);secondary=foot+normal*(height*2.)
                    arrays['V']=mv.T.copy(order='F');arrays['VISC'][0]=.05;arrays['DT1INV'][0]=1000.;arrays['MSI'][0]=.0001
                    for axis,coordinate in enumerate('XYZ'):
                        arrays[coordinate+'I'][0]=secondary[axis];arrays['V'+coordinate+'I'][0]=sv[axis]
                        for k in range(4):arrays[coordinate+str(k+1)][0]=master[k,axis];arrays['IX'+str(k+1)][0]=min(k+1,3) if triangle else k+1
                    lib.i7dst3_(*[arrays[k].ctypes.data_as(ct.c_void_p) for k in params])
                    active=arrays['JLT_NEW'][0]!=0
                    response=None
                    if active:
                        lib.sourceforce_(*[arrays[k].ctypes.data_as(ct.c_void_p) for k in fp])
                        normal_force=[arrays[k][0] for k in ['N1','N2','N3']];signed=arrays['FNI'][0];weights=[arrays['H'+str(i)][0] for i in range(1,5)]
                        response=dict(secondary_force=[-signed*x for x in normal_force],master_forces=[[signed*x*w for x in normal_force] for w in weights],normal=normal_force,weights=weights,overlap=arrays['PENE'][0],tangent=arrays['STIF'][0])
                    controls.append(dict(element=element,master=master.tolist(),master_velocity=mv.tolist(),secondary=secondary.tolist(),secondary_velocity=sv.tolist(),secondary_mass=.0001,pair_stiffness=.3*.43304843304843305,gap=2.,dt=.001,triangle=triangle,response=response))
    doc=dict(commit=COMMIT,full_case_qualified=False,scope='Unchanged full I7DST3 plus selected uncurved,untied I7FOR3 force blocks on every original quad/triangle with interior/near-vertex/outside points and closing/rest/opening velocities. No near-closure deactivation or full-case qualification.',sources=[dict(path=p,sha256=hashlib.sha256(b).hexdigest()) for p,b in zip(paths,raw,strict=True)],constant_compatibility=identity,wrapper_sha256=hashlib.sha256((scratch/'wrapper.F').read_bytes()).hexdigest(),library_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),compiler_flags=flags,controls=controls)
    with gzip.open(output,'wt') as f:json.dump(doc,f,separators=(',',':'),allow_nan=False)
    print(len(controls),'TYPE7 source controls on588 quads and24 triangles')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['vendor','build','scratch','output']:p.add_argument(name,type=Path)
    a=p.parse_args();probe(a.vendor,a.build,a.scratch,a.output)
