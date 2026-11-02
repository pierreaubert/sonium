"""Verify original TYPE25 startup has no retained overlaps, with an overlapping positive control."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path);p.add_argument('scratch',type=Path);p.add_argument('output',type=Path);p.add_argument('--case',choices=['tetra4','hexa8'],default='tetra4')
a=p.parse_args();a.scratch=a.scratch.resolve();a.scratch.mkdir(parents=True,exist_ok=True)
source=a.vendor/f'qa-tests/miniqa/INTERF/INT_25/{a.case}/data/model_00_0000.rad'
raw=source.read_bytes();digest=hashlib.sha256(raw).hexdigest()
assert digest=={'tetra4':'d2483e05ab18c3be1010f116967c126338258ddd9e8212a09ddd76d785aa65e0','hexa8':'6acdc0be3b1c0f033952b6d29b47102ad43a617bf86b6f420b2387ca3a158335'}[a.case]
original=raw.decode();assert '/IOFLAG' not in original
verbose=original.replace('/END','/IOFLAG\n         5                             0         0         0         0\n/END')
start=verbose.index('/PROP/SHELL/4');end=verbose.index('\n/',start+1)
block=verbose[start:end]
old='         5         0                 1.5                   0                   1         1'
assert block.count(old)==1
control=verbose[:start]+block.replace(old,old[:20]+f'{100.:20.1f}'+old[40:])+verbose[end:]
outer=a.vendor.parent;exe=outer/'exec/starter_linux64_gf'
env=os.environ.copy();env.update(RAD_CFG_PATH=str(outer/'hm_cfg_files'),LD_LIBRARY_PATH=str(outer/'extlib/hm_reader/linux64'),OMP_NUM_THREADS='1')
results={}
for name,deck in [('original',verbose),('overlap_control',control)]:
    root=a.scratch/name;root.mkdir(exist_ok=True)
    (root/source.name).write_text(deck)
    engine=source.with_name('model_00_0001.rad');(root/engine.name).write_bytes(engine.read_bytes())
    with (root/'console.log').open('w') as stream:
        subprocess.run([str(exe),'-i',source.name,'-np','1'],cwd=root,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    listing=(root/'model_00_0000.out').read_bytes();text=listing.decode()
    assert ('NORMAL TERMINATION' in text if name=='original' else 'TERMINATION WITH WARNING' in text)
    errors=re.findall(r'(\d+) ERROR\(S\)',text);warnings=re.findall(r'(\d+) WARNING\(S\)',text)
    assert errors and warnings and int(errors[-1])==0
    overlaps=[int(x) for x in re.findall(r'THERE ARE\s+(\d+) INITIAL PENETRATIONS IN THIS INTERFACE TYPE25',text)]
    if name=='original': assert not overlaps
    else: assert overlaps and sum(overlaps)>0 and re.search(r'WARNING ID\s*:\s*1164',text)
    results[name]=dict(initial_overlap_reports=overlaps,errors=int(errors[-1]),warnings=int(warnings[-1]),diagnostic_deck_sha256=hashlib.sha256(deck.encode()).hexdigest(),listing_sha256=hashlib.sha256(listing).hexdigest())
    a.output.with_name(a.output.stem+'_'+name+'.out.gz').write_bytes(gzip.compress(listing,mtime=0))
assert results['original']['warnings']==0,results
assert results['overlap_control']['warnings']>0,results
paths=[a.vendor/'starter/source/interfaces/inter3d1'/f for f in ['i25pwr3.F','inint3.F']]
a.output.write_text(json.dumps(dict(verified=False,description=__doc__,case=a.case,original_deck_sha256=digest,starter_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},results=results),indent=2)+'\n')
print(results)
