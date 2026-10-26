#!/usr/bin/env python3
"""Validate terminal final-phase records against current source and saved logs."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--allow-pending', action='store_true')
args = parser.parse_args()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hash():
    digest = hashlib.sha256()
    names = subprocess.check_output(['git', 'ls-files', '-z', 'Cargo.toml', 'Cargo.lock', 'crates', 'scripts'], cwd=ROOT).split(b'\0')
    for name in sorted(names):
        if not name:
            continue
        path = ROOT / name.decode()
        if path.is_file() and path.suffix in ['.rs', '.cu', '.ptx', '.toml', '.lock', '.sh', '.py']:
            digest.update(name + b'\0' + path.read_bytes())
    return digest.hexdigest()


inventory = json.loads((HERE / 'b7-qa-inventory.json').read_text())
qa_names = [entry['name'] for row in inventory['bins'] for entry in row['cargo_bins']]
expected = {
    'cpu': ['check', 'clippy', 'bem-lib', 'workspace-check', 'workspace-clippy',
            'solvers-core', 'solvers-iterative', 'solvers-preconditioners', 'solvers-facade',
            'speaker-product-worker', 'speaker-boundary', 'speaker-reciprocity', 'speaker-block-load'],
    'cuda': ['cuda-check', 'cuda-clippy', 'bem-cuda', 'compute-cuda'],
    'qa': ['qa-build', *qa_names],
}
paths = {
    'cpu': 'b7-audited-final-cpu-verification.json',
    'cuda': 'b7-audited-final-serial-cuda-verification.json',
    'qa': 'b7-audited-final-qa-verification.json',
}
current = source_hash()
phases = []
for phase, name in paths.items():
    path = HERE / name
    result = {'phase': phase, 'artifact': name, 'errors': []}
    if not path.exists():
        result.update(state='pending', reason='phase record does not exist yet')
        phases.append(result)
        continue
    data = json.loads(path.read_text())
    result.update(state=data['state'], artifact_sha256=sha(path), source_commit=data['commit'],
                  source_sha256=data['source_sha256'], environment=data['environment'],
                  completed_commands=len(data['rows']), expected_commands=len(expected[phase]))
    if data['source_sha256'] != current:
        result['errors'].append('phase source fingerprint differs from current source')
    # This existing Rust module lives outside the verifier's ordinary source
    # roots. Check its bytes at every actual phase revision explicitly.
    extra = 'perf/cuda2/p3-graphs-experiment.rs'
    initial = subprocess.check_output(['git', 'show', data['commit'] + ':' + extra], cwd=ROOT)
    result['external_rust_input'] = {'path': extra, 'sha256': sha(ROOT / extra),
                                     'unchanged_since_phase_commit': initial == (ROOT / extra).read_bytes()}
    if not result['external_rust_input']['unchanged_since_phase_commit']:
        result['errors'].append('external compiled Rust input changed since phase revision')
    observed = [r['name'] for r in data['rows']]
    if observed != expected[phase][:len(observed)]:
        result['errors'].append('command names/order differ from the required inventory')
    result['test_results'] = []
    for row in data['rows']:
        log = HERE / row['log']
        if not log.is_file() or sha(log) != row['log_sha256']:
            result['errors'].append('missing/changed log: ' + row['name'])
        if row['exit_code'] != 0 or row.get('nonempty_test_gate') is False:
            result['errors'].append('failed/empty command: ' + row['name'])
        if row.get('native_skip_lines'):
            result['errors'].append('native skip text requires review: ' + row['name'])
        result['test_results'].extend({'command': row['name'], 'summary': s} for s in row['test_results'])
        if row['name'] in ['bem-cuda', 'compute-cuda']:
            passed = sum(int(n) for s in row['test_results'] for n in re.findall(r'(\d+) passed;', s))
            if not passed:
                result['errors'].append('native suite has no executed passing tests: ' + row['name'])
        if row['name'] in qa_names:
            binary = Path(row['command'][0])
            if not binary.is_file() or row.get('binary_sha256') != sha(binary):
                result['errors'].append('missing/changed QA executable: ' + row['name'])
    if phase == 'cuda' and data['environment'].get('SONIUM_REQUIRE_CUDA') != '1':
        result['errors'].append('required CUDA execution was not recorded')
    if data['state'] == 'terminal':
        if len(data['rows']) != len(expected[phase]) or not data['passed']:
            result['errors'].append('terminal phase does not prove every required command passed')
        if data.get('source_sha256_after') != current:
            result['errors'].append('terminal source fingerprint differs')
    result['passed'] = data['state'] == 'terminal' and not result['errors']
    phases.append(result)

passed = all(p.get('passed', False) for p in phases)
report = {
    'schema': 'sonium.cuda2-bem.final-gates/v1',
    'state': 'passed' if passed else 'pending_or_failed',
    'current_source_sha256': current,
    'phases': phases,
    'qa_binary_count': len(qa_names),
    'native_scope': 'RUST_TEST_THREADS=1 isolates test cases; all internal concurrency tests and required-CUDA assertions remain enabled.',
    'parallel_harness_limitation': 'b7-compute-parallel.md; original SIGSEGV remains unresolved and is not a passing result.',
    'scope': 'Build/test/QA evidence only. Complete plan and numerical/performance/artifact audit remain a separate obligation.',
}
(HERE / 'b7-final-gates.json').write_text(json.dumps(report, indent=2) + '\n')
for phase in phases:
    print(phase['phase'], phase['state'], phase.get('completed_commands', 0), '/', phase.get('expected_commands', len(expected[phase['phase']])), 'errors', phase['errors'])
raise SystemExit(0 if passed or args.allow_pending else 1)
