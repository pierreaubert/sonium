#!/usr/bin/env python3
"""Watch live competing GPU contexts and attempt bounded clean benchmark windows."""
import json
import os
from pathlib import Path
import subprocess
import time

HERE=Path(__file__).resolve().parent
STATE=Path.home()/'tmp/cuda2-bem/b7-extra-watcher.json'
started=time.monotonic();deadline=started+900
state={'pid':os.getpid(),'state':'starting','started_unix':time.time(),'attempts':[],'observations':[]}
commands=[['python3',str(HERE/'b7-b1-run.py'),'--phase','run'],
          ['python3',str(HERE/'b7-b2-run.py'),'--phase','run','--case','sphere'],
          ['python3',str(HERE/'b7-b2-run.py'),'--phase','run','--case','ellipsoid']]
last=None
for index,command in enumerate(commands):
 done=False
 for attempt in range(1,4):
  while time.monotonic()<deadline:
   output=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],capture_output=True,text=True)
   if output.returncode:
    state.update(state='query_retry',query_error=output.stderr.strip());STATE.write_text(json.dumps(state,indent=2)+'\n');time.sleep(2);continue
   contexts=output.stdout.strip().splitlines() if output.stdout.strip() else []
   utilization=int(subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],text=True).strip())
   live=[]
   for line in contexts:
    pid=int(line.split(',')[0]);path=Path('/proc')/str(pid)/'status'
    try:status=path.read_text();process_state=next(x for x in status.splitlines() if x.startswith('State:'))
    except (OSError,StopIteration):process_state='transient process observation; re-query'
    live.append({'pid':pid,'context':line,'process_state':process_state})
   key=tuple(item['pid'] for item in live)
   if key!=last:
    state['observations'].append({'seconds':time.monotonic()-started,'live':live});last=key
   state.update(state='waiting_live_context' if contexts else 'waiting_utilization' if utilization>5 else 'ready',current_live=live,current_utilization=utilization,current_command=index)
   STATE.write_text(json.dumps(state,indent=2)+'\n')
   if not contexts and utilization<=5:break
   time.sleep(2)
  else:
   state.update(state='no_clean_window',elapsed_seconds=time.monotonic()-started);STATE.write_text(json.dumps(state,indent=2)+'\n');raise SystemExit(75)
  tag=f'window{attempt}'
  call=command+['--tag',tag];state.update(state='benchmark_running',command=call);STATE.write_text(json.dumps(state,indent=2)+'\n')
  result=subprocess.run(call,cwd=HERE.parents[1]);state['attempts'].append({'command':call,'exit_code':result.returncode})
  if result.returncode==75:
   time.sleep(2)
   continue
  if result.returncode:
   state.update(state='benchmark_failure');STATE.write_text(json.dumps(state,indent=2)+'\n');raise SystemExit(result.returncode)
  if index==0:manifest=HERE/f'b7-b1-run-{tag}-manifest.json'
  else:manifest=HERE/f'b7-b2-run-{"sphere" if index==1 else "ellipsoid"}-{tag}-manifest.json'
  evidence=json.loads(manifest.read_text())
  if evidence.get('controlled') and evidence.get('exit_code')==0:done=True;break
 if not done:
  state.update(state='no_clean_measurement');STATE.write_text(json.dumps(state,indent=2)+'\n');raise SystemExit(75)
state.update(state='complete',elapsed_seconds=time.monotonic()-started);STATE.write_text(json.dumps(state,indent=2)+'\n')
print('clean benchmark windows completed',flush=True)
