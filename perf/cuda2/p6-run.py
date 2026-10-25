#!/usr/bin/env python3
"""Run matched paired CPU solves inside a coordinator-reserved timing window."""
import datetime
import json
import os
import pathlib
import subprocess

root = pathlib.Path(__file__).resolve().parents[2]
output = root / 'perf/cuda2'
records = []
for threads in [1, 4, 16]:
    for n in [1024, 100000, 4000000]:
        name = f'p6-cpu-{n}-{threads}'
        affinity = '0' if threads == 1 else f'0-{threads-1}'
        command = ['taskset', '--cpu-list', affinity,
                   str(root/'target/release/examples/cuda2_cpu_pcg'),str(n),str(threads),'10']
        env = os.environ.copy()
        env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                   SONIUM_SERIAL='0',SONIUM_COMPUTE_FORCE_SCALAR='0')
        env.pop('SONIUM_COMPUTE_PAR_THRESHOLD', None)
        with (output/f'{name}.json').open('w') as stream, (output/f'{name}.log').open('w') as log:
            start = datetime.datetime.now(datetime.UTC).isoformat()
            result = subprocess.run(command,cwd=root,env=env,stdout=stream,stderr=log)
        records.append(dict(command=command,returncode=result.returncode,start=start,
                            finish=datetime.datetime.now(datetime.UTC).isoformat(),
                            environment={key:env.get(key) for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','SONIUM_SERIAL','SONIUM_COMPUTE_FORCE_SCALAR','SONIUM_COMPUTE_PAR_THRESHOLD']}))
        (output/'p6-commands.json').write_text(json.dumps(records,indent=2))
        if result.returncode:
            raise SystemExit(f'{name} failed; see corresponding log')
