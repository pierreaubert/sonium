#!/usr/bin/env python3
"""Bounded B5 evidence runner; all temporary data and locks reside under HOME/tmp."""
import argparse,fcntl,hashlib,json,os,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--group',choices=['cpu','accuracy','current_prep','physical_sweep','gpu','extended','physical','packed_physical','smoke'],default='cpu');p.add_argument('--wait-idle',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--binary',type=Path);p.add_argument('--case-filter',default='');a=p.parse_args()
root=Path(__file__).resolve().parents[2];out=root/'perf/cuda2-bem';tmp=Path.home()/'tmp/cuda2-bem'
binary=a.binary.resolve() if a.binary else tmp/'b5-target/release/examples/cuda2_b5_workflows'
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
paths=['crates/sonium-bem/src/core/solver/frequency_sweep.rs','crates/sonium-bem/examples/cuda2_b5_workflows.rs','crates/sonium-bem/src/core/assembly/tbem.rs','crates/sonium-bem/src/core/integration/singular.rs','Cargo.lock']
if a.group=='physical':paths.append('crates/sonium-bem/examples/cuda2_b5_physical_workflow.rs')
if a.group=='packed_physical':paths.append('crates/sonium-bem/examples/cuda2_b5_packed_workflow.rs')
manifest={'binary':str(binary),'binary_sha256':sha(binary),'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
'source_sha256':{s:sha(root/s) for s in paths},'environment':{'TMPDIR':str(tmp),'TMP':str(tmp),'TEMP':str(tmp),'RAYON_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','affinity':'48-49'},'attempts':[]}
manifest_path=out/f'b5-{a.group}-runs.json'
if a.resume and manifest_path.exists():
 previous=json.loads(manifest_path.read_text())
 if previous['binary_sha256']!=manifest['binary_sha256'] or previous['source_sha256']!=manifest['source_sha256']:
  raise SystemExit('refusing resume with changed frozen binary or numeric/harness source')
 previous.setdefault('resumptions',[]).append({'commit':manifest['commit'],'time':time.time(),'driver_sha256':sha(Path(__file__))})
 manifest=previous
completed={r['case']:r for r in manifest['attempts'] if r['exit_code']==0}
cases=[]
if a.group=='cpu':
 for sub,ka in [(1,0.5),(2,0.5),(2,2.0),(1,2.0)]:cases.append((f'prep-s{sub}-ka{ka}',['prep',str(sub),str(ka),'3']))
 for sub,ka,count in [(1,0.5,1),(1,0.5,10),(1,0.5,100),(2,0.5,10),(3,0.5,2)]:cases.append((f'sweep-s{sub}-ka{ka}-f{count}',['sweep',str(sub),str(ka),str(count)]))
 for sub,ka in [(1,'0.5'),(1,'schedule'),(1,'2.0')]:cases.append((f'derivative-s{sub}-ka{ka}',['derivative',str(sub),str(ka),'1']))
 for ka in ['0.5','schedule']:cases.append((f'derivative-impedance-s1-ka{ka}',['derivative_impedance','1',ka,'1']))
 for sub in [1,2]:cases.append((f'reciprocity-s{sub}',['reciprocity',str(sub),'0.5','1']))
if a.group=='gpu':
 for sub,width in [(0,1),(0,4),(0,16),(0,64),(1,4),(3,4)]:cases.append((f'sources-s{sub}-r{width}',['sources',str(sub),'0.5',str(width)]))
if a.group=='accuracy':cases=[('sweep-s3-ka0.5-f2-repaired',['sweep','3','0.5','2']),('prep-current-s2-ka0.5',['prep_current','2','0.5','3'])]
if a.group=='current_prep':cases=[('prep-current-s2-ka0.5',['prep_current','2','0.5','3'])]
if a.group=='physical_sweep':cases=[('sweep-s3-ka0.5-f2-beta0.2',['sweep_physical','3','0.5','2'])]
if a.group=='packed_physical':cases=[('packed-workflow',[])]
if a.group=='physical':cases=[('physical-workflow',[])]
if a.group=='extended':
 for sub,count in [(1,10),(2,10)]:cases.append((f'pipeline-s{sub}-f{count}',['pipeline',str(sub),'0.5',str(count)]))
if a.group=='smoke':cases=[('prep-smoke',['prep','1','0.5','1','smoke']),('source-smoke',['sources','0','0.5','4','smoke'])]
for name,args in cases:
 if a.case_filter and a.case_filter not in name:continue
 if name in completed:
  recorded=completed[name]
  if sha(out/recorded['artifact'])!=recorded['artifact_sha256']:raise SystemExit('recorded artifact hash changed: '+name)
  print('resume skip',name,flush=True);continue
 artifact=out/f'b5-{name}.json';log=out/'logs'/f'b5-{name}.log';log.parent.mkdir(exist_ok=True)
 command=['taskset','-c','48-49',str(binary),*args];env=dict(os.environ,**manifest['environment']);env.pop('affinity',None)
 gpu=a.group in ['physical','packed_physical'] or args[0] in ['sources','pipeline'];monitor=[]
 if gpu and a.wait_idle:
  while True:
   active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
   if not active:break
   print('waiting for specific active GPU process:',active,flush=True)
   time.sleep(20)
 with (Path.home()/'tmp/sonium-cuda2-cpu.lock').open('a+') as cpu:
  fcntl.flock(cpu,fcntl.LOCK_EX)
  with (Path.home()/'tmp/sonium-cuda2-gpu.lock').open('a+') as lock:
   if gpu:
    fcntl.flock(lock,fcntl.LOCK_EX)
    existing=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
    if existing:
     manifest.setdefault('blocked_cases',[]).append({'case':name,'time':time.time(),'reason':'external GPU process; no measurement started','processes':existing})
     manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
     raise SystemExit('external GPU process prevents controlled timing: '+existing)
   start=time.monotonic()
   with artifact.open('w') as stdout,log.open('w') as stderr:
    process=subprocess.Popen(command,cwd=root,env=env,stdout=stdout,stderr=stderr)
    deadline=start+900
    while process.poll() is None:
     if gpu:
      listing=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
      monitor.append({'seconds':time.monotonic()-start,'processes':listing})
     if time.monotonic()>deadline:process.kill();break
     time.sleep(1)
    rc=process.wait()
   elapsed=time.monotonic()-start
 row={'case':name,'command':command,'exit_code':rc,'elapsed_seconds':elapsed,'artifact':artifact.name,'artifact_sha256':sha(artifact),'gpu_monitor':monitor}
 if gpu:
  row['timing_valid']=all(all(line.split(',')[0].strip()==str(process.pid) for line in m['processes'].splitlines()) for m in monitor)
 manifest['attempts'].append(row);manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
 print(name,rc,round(elapsed,2),flush=True)
 if rc:raise SystemExit(rc)
