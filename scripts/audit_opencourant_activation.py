#!/usr/bin/env python3
from pathlib import Path
import argparse
import json,hashlib,gzip,math
parser=argparse.ArgumentParser(description='Retain complete original ACTIV-case spatial audit; never promotes parity.')
parser.add_argument('source',type=Path,help='Original vendor OPTIONS/desacti/test2/version_5 directory')
source=parser.parse_args().source
out=Path(__file__).resolve().parents[1]/'crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5';out.mkdir(parents=True,exist_ok=True)
names=['HYPE_0000.rad','HYPE_0001.rad','HYPED0B','qadiags.inc']
for name in names:(out/name).write_bytes((source/'data'/name).read_bytes())
cards={}
def parse(name):
 key=None
 for line in (source/'data'/name).read_text().splitlines():
  if line.startswith('#include '):parse(line.split()[1]);continue
  if line.startswith('#') or not line.strip():continue
  if line.startswith('/'):
   key=line.strip();assert key not in cards,key;cards[key]=[]
  elif key is not None:cards[key].append(line)
parse('HYPE_0000.rad')
nodes={int(row[:10]):[float(row[10:30]),float(row[30:50]),float(row[50:])] for row in cards['/NODE']}
elements=[];mass={}
for part in [1,2,3]:
 density=float(cards[f'/MAT/HYD_JCOOK/{part}'][1].split()[0]);mass[part]=0.
 for row in cards[f'/QUAD/{part}']:
  ident,*ids=map(int,row.split());assert len(ids)==4
  p=[nodes[i] for i in ids];vol=sum((p[i][1]+p[(i+1)%4][1])*(p[i][1]*p[(i+1)%4][2]-p[(i+1)%4][1]*p[i][2]) for i in range(4))/6
  assert vol>0 and math.isfinite(vol),(ident,vol)
  mass[part]+=density*vol;elements.append({'id':ident,'part':part,'nodes':ids,'volume_per_radian':vol})
fixed=set()
for bid in [1,2]:
 mask,rot,skew,group=cards[f'/BCS/{bid}'][1].split();assert skew=='0'
 for n in map(int,' '.join(cards[f'/GRNOD/NODE/{group}'][1:]).split()):
  for d in [1,2]:
   if mask[d]=='1':fixed.add((n,d))
activation=cards['/ACTIV/4'][1].split();activated=list(map(int,' '.join(cards['/GRQUAD/QUAD/18'][1:]).split()));assert activated==[904,909,914]
assert abs(sum(mass.values())-87.80481195761)<1e-9
assert all(n in nodes for n,d in fixed)
assert len(nodes)==len(set(nodes));assert len(elements)==len({e['id'] for e in elements})
report={'verified':False,'case':'OPTIONS/desacti/test2/version_5','nodes':nodes,'elements':elements,'part_mass_per_radian':mass,'total_mass_per_radian':sum(mass.values()),'free_spatial_dofs':2*len(nodes)-len(fixed),'fixed_spatial_dofs':sorted(fixed),'cards':cards,'activation':{'sensor':int(activation[0]),'quad_group':int(activation[2]),'form':int(activation[-1]),'elements':activated},'end':1.017,'remaining':'Full native axisymmetric LAW4/EOS dynamics, original TYPE3/5 contact, sensor/ACTIV event interpretation, all physical histories, independent temporal convergence and work gates.'}
(out/'spatial_audit.json.gz').write_bytes(gzip.compress(json.dumps(report,sort_keys=True).encode(),mtime=0))
(out/'original_starter_report.txt.gz').write_bytes(gzip.compress((source/'reference/HYPE_0000.out').read_bytes(),mtime=0))
provenance={'verified':False,'source_root':str(source),'artifacts':{n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in names},'nodes':len(nodes),'quads':len(elements),'part_mass_per_radian':mass,'total_mass_per_radian':sum(mass.values()),'starter_mass':87.80481195761,'free_spatial_dofs':report['free_spatial_dofs'],'activation':report['activation'],'remaining':report['remaining']}
(out/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n');print(json.dumps(provenance,indent=2))
