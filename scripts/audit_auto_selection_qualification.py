"""Verify fresh full auto-selection execution without changing case registration."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

from diagnose_auto_selection_histories import CASE, DIRECTORY, REFERENCE, source

ID = 'fem.opencourant.auto-selection.native-parity.v1'
GATE = 'crates/sonium-qa/bin/support/auto_selection_gate.rs'
GATE_SHA = '789d91ef339a730315e75846097b66676355413e6369556ea6187ac05f84da9c'
CONTROLS = [[1e-4, 3e-7, 1e-4], [6.25e-10, 1.875e-8, 1e-6],
            [3.125e-10, 1.875e-8, 1e-6]]
WORK_LIMITS = {'field_work': 1e-4, 'local_kinetic': 1e-10, 'cumulative_kinetic': 1e-9}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def validate_metrics(result, names):
    if len(names) != 175 or len(set(names)) != 175:
        raise ValueError('All175 distinct original physical histories required')
    expected = {f'{prefix}:{name}': 1. for name in names for prefix in
                ['original_controls', 'source_convergence', 'native_convergence'] +
                [f'parity:{i}:{j}' for i in range(2) for j in range(2)]}
    expected.update({f'{name}:{level}': limit for level in range(3)
                     for name, limit in WORK_LIMITS.items()})
    if (result.get('case_id') != ID or result.get('status') != 'passed'
            or result.get('thresholds') != expected
            or any(not finite(value) for value in result.get('thresholds', {}).values())
            or result.get('threshold_directions') != {name: 'maximum' for name in expected}
            or set(result.get('metrics', {})) != set(expected)):
        raise ValueError('Exactly1234 unchanged mandatory auto-selection thresholds required')
    if any(not finite(value) or not 0. <= value <= expected[name]
           for name, value in result['metrics'].items()):
        raise ValueError('Mandatory metric is nonfinite, negative or exceeds its threshold')
    residual = max(result['metrics'][f'field_work:{level}'] for level in range(3))
    observed = result.get('evidence', {}).get('physical_residual')
    if not finite(observed) or observed != residual:
        raise ValueError('Independent field-work residual must remain visible')
    return {prefix: max(value for name, value in result['metrics'].items()
                        if name.startswith(prefix+':'))
            for prefix in ['original_controls', 'source_convergence', 'native_convergence', 'parity']}


def validate_summary(summary, level):
    cap, target, _ = CONTROLS[level]
    steps = summary.get('steps')
    if (type(steps) is not int or steps <= 0 or summary.get('time') != .015
            or summary.get('maximum_dt') != cap or summary.get('target') != target
            or summary.get('force_epochs') != steps+1
            or summary.get('work', {}).get('epochs') != steps+1
            or (level > 0 and (not int(.015/cap) <= steps <= int(.015/cap)+2
                              or summary.get('active_cap_steps', -1) < steps-1))):
        raise ValueError('Full-END trajectory and active native refinement required')
    work = summary['work']
    if (not finite(work.get('peak_external')) or work['peak_external'] <= 0.
            or any(not finite(work.get(name)) or not 0. <= work[name] <= limit
                   for name, limit in WORK_LIMITS.items())):
        raise ValueError('All every-epoch independent work checks must pass')


def trace(path, summary, level, names):
    """Stream every retained observation and require complete dense coverage."""
    validate_summary(summary, level)
    cap, _, interval = CONTROLS[level]
    digest, previous, count = hashlib.sha256(), None, 0
    expected_work = {'cumulative_kinetic_residual', 'external', 'field_residual', 'injection',
                     'internal_nodal', 'kinetic', 'local_kinetic_residual', 'material_and_numerical'}
    with path.open('rb') as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            if (set(row.get('channels', {})) != set(names)
                    or any(not finite(value) for value in row['channels'].values())
                    or set(row.get('work', {})) != expected_work
                    or any(not finite(value) for value in row['work'].values())
                    or not finite(row.get('dt')) or not 0. < row['dt'] <= cap*(1.+1e-12)
                    or not finite(row.get('time')) or type(row.get('cycle')) is not int
                    or type(row.get('final_force_epoch')) is not bool):
                raise ValueError('Missing or invalid original history/work observation')
            if previous is None:
                if row['cycle'] != 0 or row['time'] != 0.:
                    raise ValueError('Virgin initial force epoch required')
            elif (row['cycle'] <= previous['cycle'] or row['time'] <= previous['time']
                  or row['time']-previous['time'] > interval+cap*1.01
                  or previous['final_force_epoch']):
                raise ValueError('Nonsequential or incomplete dense history coverage')
            # Each output must observe its scheduled knot within one native step.
            if abs(row['time']-min(count*interval, .015)) > cap*1.01+1e-14:
                raise ValueError('Retained observation misses its dense output knot')
            previous, count = row, count+1
    if (count != (151 if level == 0 else 15001) or previous['time'] != .015
            or previous['cycle'] != summary['steps'] or not previous['final_force_epoch']):
        raise ValueError('Complete full-END trace including final force epoch required')
    return dict(path=str(path), sha256=digest.hexdigest(), observations=count,
                last_cycle=previous['cycle'], end=previous['time'])


def source_compatibility(snapshot, hashes):
    """Check every local module reachable from the actual shared native entry."""
    pending = [GATE, 'crates/sonium-qa/bin/support/auto_selection_dynamics.rs']
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        path = Path(name)
        if name not in hashes or sha(path) != hashes[name]:
            raise ValueError('Current reachable native/gate source differs from frozen execution: '+name)
        for relative in re.findall(r'#\[path\s*=\s*"([^"]+)"\]', (snapshot/name).read_text()):
            module = (path.parent/relative).resolve().relative_to(Path.cwd().resolve())
            pending.append(str(module))
    return {name: hashes[name] for name in sorted(seen)}


def audit(root):
    job = json.loads((root/'job.json').read_text())
    if (job.get('case') != CASE or job.get('end') != .015 or job.get('controls') != CONTROLS
            or job.get('complete') is not True or job.get('normal_exit') != 0
            or job.get('fresh_trajectories') is not True or job.get('physical_histories') != 175
            or job.get('source_response_drives_motion') is not False
            or sha(root/'gate') != job.get('executable_sha256')):
        raise ValueError('Completed fresh original-model auto-selection gate required')
    snapshot = Path(job['snapshot'])
    hashes = job['source_sha256']
    if hashes.get(GATE) != GATE_SHA:
        raise ValueError('Executed mandatory gate implementation changed')
    for name, digest in hashes.items():
        if Path(name).is_absolute() or '..' in Path(name).parts or sha(snapshot/name) != digest:
            raise ValueError('Frozen compiled source snapshot changed or unsafe path')
    compatibility = source_compatibility(snapshot, hashes)
    references = [REFERENCE, DIRECTORY/'source_dense_v2_fine_reference.json.gz',
                  DIRECTORY/'source_dense_v3_fine_reference.json.gz']
    names = list(source(REFERENCE))
    for reference in references[1:]:
        source(reference)
    # Physical starter/engine are loaded by the checked native model at runtime.
    for name in ['original_starter.rad', 'original_engine.rad']:
        path = DIRECTORY/name
        relative = str(path.relative_to(Path.cwd())) if path.is_absolute() else str(path)
        if relative not in hashes or sha(path) != hashes[relative]:
            raise ValueError('Executed original physical input changed')
    records = [json.loads(line.removeprefix('QA_RESULT: '))
               for line in (root/'output.log').read_text().splitlines()
               if line.startswith('QA_RESULT: ')]
    if len(records) != 1:
        raise ValueError('Exactly one completed QA_RESULT required')
    result = records[0]
    maxima = validate_metrics(result, names)
    artifacts = {}
    for level in range(3):
        summary_path = root/'artifacts'/f'native_level_{level}_summary.json'
        summary = json.loads(summary_path.read_text())
        observed = trace(root/'artifacts'/f'native_level_{level}.jsonl', summary, level, names)
        for name in WORK_LIMITS:
            if result['metrics'][f'{name}:{level}'] != summary['work'][name]:
                raise ValueError('Emitted independent work differs from completed trajectory')
        artifacts[str(level)] = dict(summary=summary, summary_sha256=sha(summary_path), trace=observed)
    return dict(case=CASE, verified=True, case_qualified=True, physical_work_certified=False,
                gate_id=ID, gate_status='passed', exit_code=0, full_native_regeneration=True,
                end=.015, physical_histories=175, threshold_checks=1234, worst_budgets=maxima,
                qualification_scope='Original full-model numerical parity, source/native convergence '
                                    'and independent accounted work. Case registration remains separate.',
                qa_result=result, qa_log_sha256=sha(root/'output.log'), artifacts=artifacts,
                executed_binary_sha256=job['executable_sha256'], frozen_source_sha256=hashes,
                current_reachable_source_sha256=compatibility,
                source_references={str(path): sha(path) for path in references})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = audit(args.root)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
