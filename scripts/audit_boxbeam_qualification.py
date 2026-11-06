"""Verify complete refined BOXBEAM fresh gates, all histories and independent work."""
import argparse
import json
import math
from pathlib import Path
import re

from audit_boxbeam_full_work import audit as work_audit
from audit_boxbeam_matching_target import PROOF, PROOF_SHA, CAPS as SOURCE_CAPS
from diagnose_boxbeam_histories import baseline, native, STARTER, ENGINE, INCLUDE
from diagnose_boxbeam_source import GOLD, load
from diagnose_qbat_transient import budget, sha

CASE = 'AMS/boxbeam'
ID = 'fem.opencourant.boxbeam.native-parity.v1'
NATIVE_CAPS = [1.8310546875e-7, 9.1552734375e-8]
GATE = 'crates/sonium-qa/bin/support/boxbeam_gate.rs'
GATE_SHA = '2bffb0b138bc0ad35435872045c206678640bc93e24a3663506cd1496efe221c'
INPUTS = {'BOXBEAM_0000.rad': STARTER, 'BOXBEAM_0001.rad': ENGINE, 'qadiags.inc': INCLUDE}


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_metrics(result, names, summaries, work):
    if len(names) != 37 or len(set(names)) != 37 or len(summaries) != 2 or len(work) != 2:
        raise ValueError('All37 original histories and both full work ledgers required')
    expected = {f'{prefix}:{name}': 1. for name in names for prefix in
                ['source_convergence', 'native_convergence']+
                [f'parity:{i}:{j}' for i in range(2) for j in range(2)]}
    expected.update({f'independent_accounted_work:{level}': 1e-6 for level in range(2)})
    controls = {'fixed_ams_target': SOURCE_CAPS[0]}
    for level in range(2):
        controls.update({f'native_cap:{level}': NATIVE_CAPS[level],
                         f'source_cap:{level}': SOURCE_CAPS[level],
                         f'work_observations:{level}': summaries[level]['steps']+1})
    required = set(expected) | set(controls) | {
        f'raw_{kind}_balance_peak:{level}' for kind in ['cross', 'centered'] for level in range(2)}
    metrics = result.get('metrics', {})
    if (result.get('case_id') != ID or result.get('status') != 'passed'
            or result.get('thresholds') != expected
            or any(not finite(value) for value in result.get('thresholds', {}).values())
            or result.get('threshold_directions') != {name: 'maximum' for name in expected}
            or set(metrics) != required or any(not finite(value) for value in metrics.values())
            or any(not 0. <= metrics[name] <= limit for name, limit in expected.items())
            or any(metrics[name] != value for name, value in controls.items())):
        raise ValueError('Exactly224 unchanged mandatory budgets and complete controls required')
    for level in range(2):
        recorded = metrics[f'independent_accounted_work:{level}']
        if (abs(recorded-work[level]['recorded_every_step_worst']) > 1e-12
                or recorded+1e-12 < work[level]['sampled_worst']):
            raise ValueError('Every-step work maximum differs from independently audited observations')
        for kind in ['cross', 'centered']:
            raw = metrics[f'raw_{kind}_balance_peak:{level}']
            sampled = work[level][f'raw_{kind}_balance_peak']
            if raw < 0. or raw+1e-8 < sampled:
                raise ValueError('Raw physical balance peaks cannot be hidden by accounted closure')
    residual = result.get('evidence', {}).get('physical_residual')
    if (not finite(residual)
            or residual != max(metrics[f'independent_accounted_work:{level}'] for level in range(2))):
        raise ValueError('Complete independently accounted work residual must remain visible')


def validate_summary(summary, level):
    steps = summary.get('steps')
    if (type(steps) is not int or not int(8.01/NATIVE_CAPS[level])-2 <= steps <= int(8.01/NATIVE_CAPS[level])+2
            or not finite(summary.get('time')) or abs(summary['time']-8.01) > 1e-9
            or summary.get('maximum_dt') != NATIVE_CAPS[level]
            or summary.get('target') != SOURCE_CAPS[0] or summary.get('samples') != 801
            or summary.get('physical_histories') != 37
            or summary.get('full_case_qualified') is not False
            or summary.get('physical_work_certified') is not False):
        raise ValueError('Complete original duration,active refined cap and all37 histories required')


def source_compatibility(root, job):
    snapshot = root/'snapshot'
    hashes = job['source_sha256']
    if hashes.get(GATE) != GATE_SHA:
        raise ValueError('Pinned complete worker/PGO gate implementation required')
    for name, digest in hashes.items():
        if Path(name).is_absolute() or '..' in Path(name).parts or sha(snapshot/name) != digest:
            raise ValueError('Frozen compiled source snapshot changed or unsafe path')
    pending, seen = ['crates/sonium-qa/examples/miniqa_boxbeam_gate.rs'], set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        if name not in hashes or sha(Path(name)) != hashes[name]:
            raise ValueError('Current reachable native/gate source differs from frozen execution: '+name)
        for relative in re.findall(r'#\[path\s*=\s*"([^"]+)"\]', (snapshot/name).read_text()):
            pending.append(str((Path(name).parent/relative).resolve().relative_to(Path.cwd())))
    return {name: hashes[name] for name in sorted(seen)}


def audit(root):
    job = json.loads((root/'job.json').read_text())
    if (job.get('case') != CASE or job.get('complete') is not True or job.get('normal_exit') != 0
            or type(job.get('normal_exit')) is not int or job.get('end') != 8.01
            or job.get('native_caps') != NATIVE_CAPS or job.get('source_caps') != SOURCE_CAPS
            or job.get('fixed_ams_target') != SOURCE_CAPS[0] or job.get('ams_factor') != .67
            or job.get('native_tolerance') != 1e-11 or job.get('physical_histories') != 37
            or job.get('expected_thresholds') != 224 or job.get('fresh_trajectories') is not True
            or job.get('source_response_drives_motion') is not False
            or job.get('full_case_qualified') is not False or job.get('physical_work_certified') is not False
            or job.get('actual_inputs_unchanged') is not True or job.get('original_inputs_unchanged') is not True
            or sha(root/'gate') != job.get('executable_sha256')):
        raise ValueError('Normally completed fresh original worker/PGO BOXBEAM gate required')
    compatibility = source_compatibility(root, job)
    actual = job['actual_runtime_physical_input_sha256']
    original = job['matching_original_repository_input_sha256']
    for group in [actual, original]:
        if {Path(name).name: digest for name, digest in group.items()} != INPUTS:
            raise ValueError('All three original executed physical inputs required')
        if any(sha(Path(name)) != digest for name, digest in group.items()):
            raise ValueError('Original physical runtime input changed')
    if sha(PROOF) != PROOF_SHA:
        raise ValueError('Pinned complete source convergence proof changed')
    proof = json.loads(PROOF.read_text())
    if proof['physical_histories'] != 37 or proof['passed_histories'] != 37:
        raise ValueError('All37 source histories must converge')
    refs, reference_artifacts = [], {}
    for factor, source_job in zip(['0p00000146484375', '0p000000732421875'], proof['source_jobs'], strict=True):
        path = GOLD/f'scale_{factor}_reference.json.gz'
        if sha(path) != proof['artifact_sha256'][str(path)]:
            raise ValueError('Pinned full source reference changed')
        refs.append(load(path, source_job))
        reference_artifacts[str(path)] = sha(path)
    original_names = baseline()
    summaries, observed, work, artifacts = [], [], [], {}
    for level in range(2):
        history = root/'artifacts'/f'native_{level}.jsonl'
        summary_path = root/'artifacts'/f'native_{level}_summary.json'
        summary = json.loads(summary_path.read_text())
        validate_summary(summary, level)
        normalized = dict(case=CASE, end=8.01, factor=.67, physical_histories=37, complete=True,
                          normal_exit=0, full_case_qualified=False, target=SOURCE_CAPS[0],
                          maximum_dt=NATIVE_CAPS[level], native_tolerance=1e-11, work_observation=True,
                          executed_input_sha256=INPUTS, summary=summary, history_sha256=sha(history))
        observed.append(native(history, normalized, original_names))
        summaries.append(summary)
        independent = work_audit(history, normalized)
        work.append(independent)
        artifacts[str(level)] = dict(summary=summary, independent_python_work=independent,
                                     history_sha256=sha(history), summary_sha256=sha(summary_path))
    records = [json.loads(line.removeprefix('QA_RESULT: ')) for line in (root/'output.log').read_text().splitlines()
               if line.startswith('QA_RESULT: ')]
    if len(records) != 1:
        raise ValueError('Exactly one completed fresh QA_RESULT required')
    result = records[0]
    validate_metrics(result, original_names, summaries, work)
    comparisons = {}
    for label, a, b, tolerance in [('source_convergence', *refs, .01),
                                  ('native_convergence', *observed, .001)]+[
                                  (f'parity:{i}:{j}', observed[i], refs[j], .01)
                                  for i in range(2) for j in range(2)]:
        values = {name: budget(a[name], b[name], tolerance) for name in a}
        for name, value in values.items():
            if (not finite(value) or value > 1.
                    or abs(value-result['metrics'][f'{label}:{name}']) > 2e-10*max(1., abs(value))):
                raise ValueError('Independently recomputed full history budget fails or differs: '+label+':'+name)
        comparisons[label] = dict(passed_histories=37, budgets=values)
    return dict(case=CASE, verified=True, case_qualified=True, physical_work_certified=False,
                gate_id=ID, gate_status='passed', exit_code=0, threshold_checks=224,
                end=8.01, physical_histories=37, full_native_regeneration=True,
                qualification_scope='Original physical full-model parity,source/native temporal convergence '
                                    'and independently accounted work. Raw physical balances remain explicit; '
                                    'no physical conservation certification. Registration remains separate.',
                comparisons=comparisons, artifacts=artifacts, qa_result=result,
                current_reachable_source_sha256=compatibility, source_references=reference_artifacts,
                executed_binary_sha256=job['executable_sha256'], qa_log_sha256=sha(root/'output.log'),
                actual_runtime_physical_input_sha256=actual, original_input_sha256=original)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = audit(args.root)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
