#!/usr/bin/env python3
"""Run bounded physical discretization comparisons; single costs are diagnostic."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--tag', default='corrected')
parser.add_argument('--timeout', type=int, default=180)
parser.add_argument('--nonsmooth-only', action='store_true')
parser.add_argument('--quad-only', action='store_true')
args = parser.parse_args()
if not args.tag.replace('-', '').replace('_', '').isalnum():
    raise SystemExit('tag must contain letters, numbers, hyphens or underscores')
binary = ROOT / 'target/release/examples/cuda2_b7_discretization'
env = dict(os.environ, TMPDIR=str(Path.home() / 'tmp/cuda2-bem'),
           RAYON_NUM_THREADS='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
env['TMP'] = env['TEMP'] = env['TMPDIR']
Path(env['TMPDIR']).mkdir(parents=True, exist_ok=True)
metadata = {
    'schema': 'sonium.cuda2-bem.discretization-runs/v1',
    'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
    'harness_sha256': hashlib.sha256((ROOT / 'crates/sonium-bem/examples/cuda2_b7_discretization.rs').read_bytes()).hexdigest(),
    'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
    'environment': {k: env[k] for k in ['TMPDIR', 'RAYON_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS']},
    'scope': 'Converged analytic fields; bounded one-trial costs, no timing promotion or default change',
    'rows': [],
}
cases = [(s, boundary, basis) for s in [1, 2]
         for boundary in ['rigid', 'soft'] for basis in ['constant', 'linear', 'quadratic']]
cases += [(3, boundary, 'constant') for boundary in ['rigid', 'soft']]
geometry = 'sphere'
if args.nonsmooth_only:
    geometry = 'nonsmooth'
    cases = [(s, 'soft', basis) for s in [1, 2] for basis in ['constant', 'linear', 'quadratic']]
    cases += [(3, 'soft', 'constant')]
if args.quad_only:
    geometry = 'quad'
    cases = [(s, boundary, basis) for s in [2, 3] for boundary in ['rigid', 'soft'] for basis in ['constant', 'linear', 'quadratic']]
for subdivision, boundary, basis in cases:
    infix = 'quad-' if args.quad_only else 'nonsmooth-' if args.nonsmooth_only else ''
    name = f'b7-c1-{args.tag}-{infix}s{subdivision}-{boundary}-{basis}-ka0.5'
    command = ['taskset', '-c', '56', str(binary), str(subdivision), boundary, basis, '0.5', geometry]
    with (Path.home() / 'tmp/sonium-cuda2-cpu.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        started = time.monotonic()
        try:
            result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                                    text=True, timeout=args.timeout)
            code, stdout, stderr = result.returncode, result.stdout, result.stderr
            timed_out = False
        except subprocess.TimeoutExpired as error:
            code, stdout, stderr, timed_out = None, error.stdout or b'', error.stderr or b'', True
        elapsed = time.monotonic() - started
    if isinstance(stdout, bytes):
        stdout = stdout.decode(errors='replace')
    if isinstance(stderr, bytes):
        stderr = stderr.decode(errors='replace')
    (HERE / 'logs' / f'{name}.stdout.log').write_text(stdout)
    (HERE / 'logs' / f'{name}.stderr.log').write_text(stderr)
    row = {'command': command, 'exit_code': code, 'timeout': timed_out, 'elapsed_seconds': elapsed}
    if code == 0:
        try:
            payload = json.loads(stdout)
            artifact = HERE / f'{name}.json'
            artifact.write_text(json.dumps(payload, indent=2) + '\n')
            row['artifact'] = artifact.name
            row['artifact_sha256'] = hashlib.sha256(artifact.read_bytes()).hexdigest()
        except json.JSONDecodeError as error:
            row['parse_error'] = str(error)
    metadata['rows'].append(row)
    (HERE / f'b7-c1-{args.tag}-{infix}runs.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(name, code, round(elapsed, 2), flush=True)
