"""Retain original TYPE25 segment order from the actual starter's IPRI=5 listing."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('vendor',type=Path);p.add_argument('scratch',type=Path);p.add_argument('output',type=Path)
p.add_argument('--case',choices=['tetra4','hexa8'],default='tetra4')
a=p.parse_args();a.scratch=a.scratch.resolve();a.scratch.mkdir(parents=True,exist_ok=True)
source=a.vendor/f'qa-tests/miniqa/INTERF/INT_25/{a.case}/data/model_00_0000.rad'
raw=source.read_bytes()
assert hashlib.sha256(raw).hexdigest()=={'tetra4':'d2483e05ab18c3be1010f116967c126338258ddd9e8212a09ddd76d785aa65e0','hexa8':'6acdc0be3b1c0f033952b6d29b47102ad43a617bf86b6f420b2387ca3a158335'}[a.case]
s=raw.decode();assert '/IOFLAG' not in s and s.count('/END')==1
s=s.replace('/END','/IOFLAG\n         5                             0         0         0         0\n/END')
(a.scratch/source.name).write_text(s)
engine=source.with_name('model_00_0001.rad');(a.scratch/engine.name).write_bytes(engine.read_bytes())
outer=a.vendor.parent;exe=outer/'exec/starter_linux64_gf'
env=os.environ.copy();env.update(RAD_CFG_PATH=str(outer/'hm_cfg_files'),LD_LIBRARY_PATH=str(outer/'extlib/hm_reader/linux64'),OMP_NUM_THREADS='1')
with (a.scratch/'starter-console.log').open('w') as stream:
    subprocess.run([str(exe),'-i',source.name,'-np','1'],cwd=a.scratch,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
listing=(a.scratch/'model_00_0000.out').read_bytes();text=listing.decode()
assert re.search(r'\b0 ERROR\(S\)',text), 'starter reported errors'
interfaces={}
for match in re.finditer(r'SEGMENTS USED FOR MAIN SURFACE, INTERFACE ID=\s*(\d+)\s*\n',text):
    rows=[]
    for line in text[match.end():].splitlines():
        if not line.strip() and not rows:continue
        if not re.fullmatch(r'\s*\d+\s+\d+\s+\d+\s+\d+\s*',line):break
        rows.append(list(map(int,line.split())))
    key=match.group(1)
    if key in interfaces:assert interfaces[key]==rows, 'starter passes disagree'
    interfaces[key]=rows
assert {k:len(v) for k,v in interfaces.items()}==({'1':1784,'2':1964} if a.case=='tetra4' else {'1':622})
# I25SURFI prints NRTM original records, not the appended reverse shell sides.
a.output.write_text(json.dumps(dict(verified=False,description='Actual original starter IPRI5 ordered prefix; reverse shell append and transient parity are not certified by this listing.',starter_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),original_deck_sha256=hashlib.sha256(raw).hexdigest(),diagnostic_deck_sha256=hashlib.sha256(s.encode()).hexdigest(),engine_deck_sha256=hashlib.sha256(engine.read_bytes()).hexdigest(),listing_sha256=hashlib.sha256(listing).hexdigest(),interfaces=interfaces),indent=2)+'\n')
a.output.with_suffix('.out.gz').write_bytes(gzip.compress(listing,mtime=0))
print({k:len(v) for k,v in interfaces.items()})
