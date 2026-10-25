#!/usr/bin/env python3
"""Reproduce the six historical validation comparisons, without performance claims."""
import json
import pathlib
import subprocess

root = pathlib.Path(__file__).resolve().parents[2]
out = root / 'perf/cuda2'
cases = [('gmres','amg',10000), ('gmres','amg',100000),
         ('bicgstab','none',100000), ('gmres','none',10000),
         ('gmres','jacobi',10000), ('gmres','ilu',100000)]
runs = []
for solver, preconditioner, size in cases:
    name = f'p0-repro-{solver}-{preconditioner}-{size}'
    command = [str(root/'target/release/sonium-benchmark'),
               '--petsc', str(root/'target/cuda2-petsc-reference'),
               '--sizes', str(size), '--filter', f'{solver}/{preconditioner}/poisson_2d',
               '--output', str(out/f'{name}.json'), '--verbose']
    with (out/f'{name}.log').open('w') as log:
        result = subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
    runs.append({'command':command, 'returncode':result.returncode,
                 'output':f'{name}.json', 'log':f'{name}.log'})
    (out/'p0-reproduction-commands.json').write_text(json.dumps(runs,indent=2))
