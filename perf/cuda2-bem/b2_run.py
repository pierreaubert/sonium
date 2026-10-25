#!/usr/bin/env python3
"""Run immutable B2 binaries with per-case reservations and full attempt evidence."""
import argparse,datetime,fcntl,hashlib,json,os,pathlib,signal,subprocess,time
HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['gpu','small','cpu','nested','probe','pivots','policy','mixed'],required=True);parser.add_argument('--target',type=pathlib.Path,default=pathlib.Path.home()/'tmp/cuda2-bem/b2-target');parser.add_argument('--timeout',type=int,default=900);parser.add_argument('--tag',default='final');args=parser.parse_args()
if args.mode=='gpu': jobs=[('sphere',3,10,'cuda',a)for a in ['forward','transpose','hermitian']]+[('ellipsoid',2,10,'cuda','forward'),('sphere',3,10,'gmres','forward')]
elif args.mode=='small':jobs=[('sphere',s,10,'cuda','forward')for s in [0,1]]
elif args.mode=='pivots':jobs=[('sphere',3,10,'pivots','forward')]
elif args.mode in ['policy','mixed']:jobs=[('sphere',3,10,args.mode,'forward')]
elif args.mode=='cpu':jobs=[('sphere',3,k,'cpu','forward')for k in [1,10,50]]+[('ellipsoid',2,10,'cpu','forward'),('separated',2,10,'cpu','forward')]
elif args.mode=='nested':jobs=[('separated',s,k,'nested','forward')for s,k in [(1,1),(1,10),(1,50),(2,10)]]
else:jobs=[('sphere',3,10,'probe','forward')]
manifest={'schema':'sonium.cuda2-bem.b2-runs/v1','mode':args.mode,'tag':args.tag,'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'source_sha256':{},'attempts':[]}
for file in ['crates/sonium-compute/src/cuda/hmatrix.rs','crates/sonium-compute/src/cuda/hmatrix_batched.rs','crates/sonium-compute/src/cuda/kernels/hmatrix_batched.cu','crates/sonium-bem/src/core/assembly/hmatrix.rs','crates/sonium-bem/src/core/assembly/hmatrix_recompress.rs','crates/sonium-bem/examples/cuda2_b2_study.rs','crates/sonium-bem/examples/cuda2_b2_nested.rs','crates/sonium-bem/examples/cuda2_b2_support/mod.rs']:
 manifest['source_sha256'][file]=hashlib.sha256((ROOT/file).read_bytes()).hexdigest()
manifest['diff_sha256']=hashlib.sha256(subprocess.check_output(['git','diff','HEAD'],cwd=ROOT)).hexdigest();manifest['rustc']=subprocess.check_output(['rustc','-Vv'],text=True)
manifest['runner_sha256']=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
for file in ['crates/sonium-bem/examples/cuda2_b2_pivots.rs','crates/sonium-bem/examples/cuda2_b2_policy.rs','perf/cuda2-bem/b2_mixed.cu']:
 manifest['source_sha256'][file]=hashlib.sha256((ROOT/file).read_bytes()).hexdigest()
if args.mode=='mixed':
 manifest['nvcc']=subprocess.check_output(['nvcc','--version'],text=True);manifest['factor_file_sha256']=hashlib.sha256((pathlib.Path.home()/'tmp/cuda2-bem/b2-factors.bin').read_bytes()).hexdigest();manifest['build_command']='nvcc -O3 -std=c++17 perf/cuda2-bem/b2_mixed.cu -o "$HOME/tmp/cuda2-bem/b2-mixed"'
for geometry,s,k,mode,action in jobs:
 name=f'b2-{args.tag}-{mode}-{geometry}-s{s}-kd{k:g}-{action}';artifact=HERE/(name+'.json');rss=HERE/'logs'/(name+'.rss-kib');env=os.environ.copy();env.update(TMPDIR=str(pathlib.Path.home()/'tmp/cuda2-bem'),RAYON_NUM_THREADS='4',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',SONIUM_REQUIRE_CUDA='1',SONIUM_B2_ACTION=action)
 if mode=='probe':
  binary=args.target/'debug/deps/sonium_bem-52ea282d8dcf55d6';command=[str(binary),'core::assembly::hmatrix::b2_probe::b2_compression_probe','--exact','--ignored','--test-threads=1','--nocapture'];env.update(RAYON_NUM_THREADS='1',SONIUM_B2_SUBDIV=str(s),SONIUM_B2_KD=str(k),SONIUM_B2_STUDY_OUTPUT=str(artifact))
 elif mode=='pivots':binary=args.target/'release/examples/cuda2_b2_pivots';command=[str(binary)]
 elif mode=='policy':binary=args.target/'release/examples/cuda2_b2_policy';command=[str(binary)]
 elif mode=='mixed':binary=pathlib.Path.home()/'tmp/cuda2-bem/b2-mixed';command=[str(binary),str(pathlib.Path.home()/'tmp/cuda2-bem/b2-factors.bin')]
 else:
  binary=args.target/'release/examples'/('cuda2_b2_nested'if mode=='nested'else'cuda2_b2_study');command=[str(binary),str(s),str(k)]+([]if mode=='nested'else[geometry,mode])
 record={'name':name,'command':command,'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'source_files_snapshot':'manifest source_sha256','timestamp':datetime.datetime.now(datetime.timezone.utc).isoformat(),'environment':{key:env[key]for key in ['TMPDIR','RAYON_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','SONIUM_B2_ACTION']}}
 with (pathlib.Path.home()/'tmp/sonium-cuda2-cpu.lock').open('a+')as cpu:
  fcntl.flock(cpu,fcntl.LOCK_EX)
  gpu=(pathlib.Path.home()/'tmp/sonium-cuda2-gpu.lock').open('a+')if args.mode in ['gpu','small','pivots','mixed']else None
  if gpu:
   fcntl.flock(gpu,fcntl.LOCK_EX)
   record['gpu_processes_before']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],text=True)
   record['gpu_before']=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu','--format=csv'],text=True)
   if record['gpu_processes_before'].strip():
    record.update(decision='postponed_unrelated_gpu_work',exit_code=None);manifest['attempts'].append(record);(HERE/f'b2-{args.tag}-{args.mode}-runs.json').write_text(json.dumps(manifest,indent=2)+'\n');print(name,'POSTPONED',flush=True);gpu.close();continue
  timed=['/usr/bin/time','-f','%M','-o',str(rss),'taskset','-c','8-11']+command
  start=time.monotonic();p=subprocess.Popen(timed,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True)
  try: stdout,stderr=p.communicate(timeout=args.timeout);record['exit_code']=p.returncode
  except subprocess.TimeoutExpired:
   os.killpg(p.pid,signal.SIGTERM)
   try:stdout,stderr=p.communicate(timeout=5)
   except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);stdout,stderr=p.communicate()
   record.update(exit_code=p.returncode,timeout_seconds=args.timeout)
  record['elapsed_seconds']=time.monotonic()-start
  if gpu:record['gpu_processes_after']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],text=True);gpu.close()
 (HERE/'logs'/(name+'.stdout.log')).write_text(stdout);(HERE/'logs'/(name+'.stderr.log')).write_text(stderr)
 if rss.exists():
  try:record['peak_process_rss_bytes']=int(rss.read_text().strip())*1024
  except ValueError:record['rss_reason']='time output did not contain a completed peak'
 if record['exit_code']==0:
  if mode!='probe':
   try:artifact.write_text(json.dumps(json.loads(stdout),indent=2)+'\n')
   except json.JSONDecodeError as e:record['parse_error']=str(e)
  if artifact.exists():record['artifact']=artifact.name;record['artifact_sha256']=hashlib.sha256(artifact.read_bytes()).hexdigest()
 manifest['attempts'].append(record);(HERE/f'b2-{args.tag}-{args.mode}-runs.json').write_text(json.dumps(manifest,indent=2)+'\n');print(name,record['exit_code'],round(record['elapsed_seconds'],2),flush=True)
