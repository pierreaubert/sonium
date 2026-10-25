#!/usr/bin/env python3
"""Build the final packed physical comparator and wait a bounded clean window."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--wait-seconds', type=int, default=900)
args = parser.parse_args()
if not 1 <= args.wait_seconds <= 3600:
    raise SystemExit('wait bound must be between 1 and 3600 seconds')
tmp = Path.home() / 'tmp/cuda2-bem'
env = dict(os.environ, TMPDIR=str(tmp), TMP=str(tmp), TEMP=str(tmp), CARGO_BUILD_JOBS='6')
state_path = HERE / 'b7-packed-window.json'
state = {'state': 'build_wait', 'pid': os.getpid(), 'observations': [], 'attempts': [],
         'wait_seconds': args.wait_seconds,
         'scope': 'best packed scalar versus packed block physical workflow; strict clean GPU window only'}
state_path.write_text(json.dumps(state, indent=2) + '\n')
with (Path.home() / 'tmp/sonium-cuda2-cpu.lock').open('a+') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    with (HERE / 'logs/b7-packed-build.log').open('w') as log:
        result = subprocess.run(['cargo', 'build', '-p', 'sonium-bem', '--features', 'cuda',
                                 '--release', '--example', 'cuda2_b5_packed_workflow', '--offline'],
                                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
if result.returncode:
    state.update(state='build_failed', exit_code=result.returncode)
    state_path.write_text(json.dumps(state, indent=2) + '\n')
    raise SystemExit(result.returncode)
deadline = time.monotonic() + args.wait_seconds
previous = None
while time.monotonic() < deadline:
    contexts = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name',
                                        '--format=csv,noheader'], text=True).strip()
    utilization = int(subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu',
                                              '--format=csv,noheader,nounits'], text=True).strip())
    key = (contexts, utilization > 5)
    if key != previous:
        state['observations'].append({'time_unix': time.time(), 'contexts': contexts,
                                      'utilization_percent': utilization})
        previous = key
    state.update(state='waiting_external_context' if contexts else 'waiting_utilization' if utilization > 5 else 'ready')
    state_path.write_text(json.dumps(state, indent=2) + '\n')
    if not contexts and utilization <= 5:
        command = ['python3', str(HERE / 'b5_run.py'), '--group', 'packed_physical',
                   '--binary', str(ROOT / 'target/release/examples/cuda2_b5_packed_workflow')]
        result = subprocess.run(command, cwd=ROOT, env=env)
        state['attempts'].append({'command': command, 'exit_code': result.returncode})
        if result.returncode == 0:
            manifest = json.loads((HERE / 'b5-packed_physical-runs.json').read_text())
            valid = len(manifest['attempts']) == 1 and manifest['attempts'][0]['timing_valid']
            state.update(state='terminal', controlled=valid, exit_code=0)
            state_path.write_text(json.dumps(state, indent=2) + '\n')
            raise SystemExit(0)
        # A context can appear between observation and acquiring the runner's
        # reservations. Retain that rejection; do not stop the competing job.
        if (HERE / 'b5-packed_physical-runs.json').exists():
            manifest = json.loads((HERE / 'b5-packed_physical-runs.json').read_text())
            if manifest.get('attempts'):
                state.update(state='benchmark_failed', exit_code=result.returncode)
                state_path.write_text(json.dumps(state, indent=2) + '\n')
                raise SystemExit(result.returncode)
    time.sleep(2)
state.update(state='terminal_no_clean_window', controlled=False, exit_code=75)
state_path.write_text(json.dumps(state, indent=2) + '\n')
raise SystemExit(75)
