"""Compile original LEAK quad/TR3 reference preload with legacy PM55 mapping."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from probe_opencourant_fabric_preload import probe as base_probe
from probe_opencourant_fabric_reference import COMMIT, routine
from probe_opencourant_tr3_reference import probe as tr3_probe


def probe(vendor,deck,scratch,output,tr3_output):
    scratch.mkdir(parents=True,exist_ok=False)
    base_file=scratch/'base.json';base_probe(vendor,deck,scratch/'base',base_file)
    tri_file=scratch/'tr3.json';tr3_probe(vendor,scratch/'tr3',tri_file)
    base=json.loads(base_file.read_text());tri=json.loads(tri_file.read_text())
    init_path='starter/source/elements/sh3n/coque3n/c3epsini.F'
    raw=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{init_path}'])
    reader_path='starter/source/materials/mat/mat019/hm_read_mat19.F'
    reader=subprocess.check_output(['git','-C',str(vendor),'show',f'{COMMIT}:{reader_path}'])
    if 'PM(55)' in reader.decode() or 'MATPARAM%UPARAM(14) = ZEROSTRESS' not in reader.decode():raise ValueError('LAW19 reader mapping changed')
    wrapper=(scratch/'base/preload.F').read_text()
    replacements=[('      INTEGER JFT,JLT,NEL,I,J,K,NITRS,STATUS','      INTEGER JFT,JLT,NEL,I,J,K,NITRS,STATUS,KIND,LEGACY_FRAME\n      DOUBLE PRECISION ECOS(1),ESIN(1)'),
                  ('NITRS,AREA(1),THK(1),','KIND,LEGACY_FRAME,NITRS,AREA(1),THK(1),'),
                  ('VX,VY,VZ,PHI1,INC','VX,VY,VZ,PHI1,INC,ECOS,ESIN'),
                  ('        GSTR(1,1:3)=GSTR(1,1:3)+INC','        GSTR(1,1:3)=GSTR(1,1:3)+INC\n        IF(KIND==3.AND.LEGACY_FRAME==0)CALL SHTROTO3(1,1,ECOS,ESIN,GSTR,1)')]
    for old,new in replacements:
        if wrapper.count(old)!=1:raise ValueError(f'Preload wrapper anchor changed:{old}')
        wrapper=wrapper.replace(old,new)
    wrapper+=routine(raw.decode(),'SHTROTO3')
    source=scratch/'initial.F';source.write_text(wrapper);exe=scratch/'initial'
    flags=['-O0','-ffp-contract=off','-ffixed-line-length-none','-fcheck=all'];subprocess.run(['gfortran',*flags,str(source),'-o',str(exe)],check=True)
    controls=[]
    for c in base['controls']:
        if c['element'] is not None and len(c['folded'])==4:
            controls.append(dict(c,kind=4,legacy_zero_stress=0.,runtime_zero_stress=1.,rotation=[1.,0.],material_frame=c['frame'],legacy_frame=0))
    for c in tri['controls']:
        original=c['element'] is not None
        if original and c['legacy_frame']!=1:continue
        controls.append(dict(c,kind=3,iterations=c['iterations'] or 100,legacy_zero_stress=0. if original else .6,runtime_zero_stress=1.,
                             vector=[0.,1.,0.] if original else [.3,.7,.2],phi=0.,young=[.38,.38] if original else [.38,.72],poisson12=.35 if original else .21,
                             shear=.14,compression_ratio=.01 if original else .2,thickness=.3))
    if len(controls)!=618:raise ValueError('Initial-state scope changed')
    inputs=[]
    for c in controls:
        values=[c['kind'],c['legacy_frame'],c['iterations'],c['area'],c['thickness'],*c['young'],c['poisson12'],c['shear'],c['compression_ratio'],c['legacy_zero_stress'],*sum(c['material_frame'],[]),*c['vector'],c['phi'],*c['increment'],*c['rotation']]
        inputs.append(' '.join(format(v,'.17g') for v in values))
    text='\n'.join(inputs)+'\n';(scratch/'inputs.txt').write_text(text)
    result=subprocess.check_output([str(exe)],input=text,text=True);(scratch/'output.txt').write_text(result)
    for c,line in zip(controls,result.splitlines(),strict=True):
        values=list(map(float,line.split()))
        if len(values)!=14:raise ValueError('Incomplete original initial-state outputs')
        c.update(direction=values[:2],shell_stress=values[2:5],reference_stress=values[5:8],energy=values[8],accumulated_strain=values[9:12],projection_norm=values[12],direction_norm_squared=values[13])
    provenance=dict(commit=COMMIT,full_case_qualified=False,scope='588 original quads,24 selected TR3 triangles,and6 distorted TR3 controls in both frame modes. Legacy initializer PM55=0 for original law,distinct from runtimeUPARAM14=1.',
                    sources=base['sources']+tri['sources']+[dict(path=reader_path,sha256=hashlib.sha256(reader).hexdigest())],
                    compiler_flags=flags,compiler_version=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
                    wrapper_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),input_sha256=hashlib.sha256(text.encode()).hexdigest(),output_sha256=hashlib.sha256(result.encode()).hexdigest())
    doc=dict(provenance,original_shell_energy=sum(c['energy'] for c in controls if c['element'] is not None),controls=controls)
    output.write_bytes(gzip.compress(json.dumps(doc,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    tr3_output.write_text(json.dumps(dict(provenance,controls=[c for c in controls if c['kind']==3]),indent=2,allow_nan=False)+'\n')
    print(f'618 original quad/TR3 preload controls; aggregate E0={doc["original_shell_energy"]:.17g}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['vendor','deck','scratch','output','tr3_output']:p.add_argument(n,type=Path)
    a=p.parse_args();probe(a.vendor,a.deck,a.scratch,a.output,a.tr3_output)
