"""Admit completed fresh IDEL runs with all499 mandatory checks and frozen provenance."""
import argparse
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import tomllib

from qa_result_policy import validate_result

CASE = 'INTERF/INT_7/idel7=2'
ID = 'fem.opencourant.idel.native-parity.v1'
GATE_SOURCE_SHA = '65ace947e56608edea96f3ed4c5eff0cccd5560636a83e84792194fe05334390'
SUCCESS_LINE = '        println!("SUCCESS: original IDEL histories, temporal parity and independent discrete work");\n'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate_metrics(result, names):
    if len(names) != 70 or len(set(names)) != 70:
        raise ValueError('All70 distinct physical history names required')
    expected = {}
    for name in names:
        for prefix in ('source_convergence:', 'native_convergence:', 'original_controls_parity:'):
            expected[prefix+name] = 1.
        for native in range(2):
            for source in range(2):
                expected[f'parity:{native}:{source}:{name}'] = 1.
    for name, limit in [('accounted_work', 1e-6), ('kinetic_local', 1e-10), ('kinetic_cumulative', 1e-9)]:
        expected['original_controls_'+name] = limit
        for level in range(2):
            expected[f'{name}:{level}'] = limit
    if result.get('case_id') != ID or result.get('status') != 'passed' or result['thresholds'] != expected:
        raise ValueError('Exactly499 unchanged mandatory IDEL thresholds must pass')
    if set(result['threshold_directions']) != set(expected) or any(
            value != 'maximum' for value in result['threshold_directions'].values()):
        raise ValueError('Every mandatory threshold must retain its maximum direction')
    raw_names = {'original_controls_raw_physical_work_residual',
                 'raw_physical_work_residual:0', 'raw_physical_work_residual:1'}
    if set(result['metrics']) != set(expected) | raw_names:
        raise ValueError('All499 mandatory metrics and all three raw physical residuals required')
    if any(type(value) not in (float, int) or not math.isfinite(value)
           for value in result['metrics'].values()):
        raise ValueError('All emitted IDEL metrics must be finite')
    if any(result['metrics'][name] < 0. or result['metrics'][name] > limit for name, limit in expected.items()):
        raise ValueError('A mandatory IDEL metric is missing or exceeds its threshold')
    if result['evidence']['physical_residual'] != max(result['metrics'][name] for name in raw_names):
        raise ValueError('The raw physical residual must remain visible in the result evidence')
    return {prefix: max(value for name, value in result['metrics'].items() if name.startswith(prefix))
            for prefix in ['source_convergence:', 'native_convergence:', 'parity:', 'original_controls_parity:']}


def trace(path, summary, names):
    digest, lines, first, tail = hashlib.sha256(), 0, None, b''
    with path.open('rb') as stream:
        while chunk := stream.read(8*1024*1024):
            digest.update(chunk)
            lines += chunk.count(b'\n')
            if first is None:
                first = json.loads(chunk.split(b'\n', 1)[0])
            tail = (tail+chunk)[-65536:]
    last = json.loads(tail.splitlines()[-1])
    if (lines != summary['samples'] or first['cycle'] != 0 or first['time'] != 0.
            or last['cycle'] != summary['steps'] or last['time'] != .05
            or set(first['original_histories']) != set(names)
            or set(last['original_histories']) != set(names)
            or 'work' not in first or 'work' not in last):
        raise ValueError('Complete original force-epoch history/work traces required')
    return dict(path=str(path), sha256=digest.hexdigest(), bytes=path.stat().st_size,
                force_epochs=lines, first_cycle=0, last_cycle=last['cycle'], end=last['time'])


def equivalence(root, comparison):
    summaries = {}
    for name, frozen, count in [('original', 'native_level_0', 1307),
                                ('refined-prefix', 'native_level_2', 128)]:
        summary = json.loads((comparison/(name+'.log')).read_text())
        if (summary['original_controls'] != (name == 'original')
                or summary['cst_target'] != (1e-6 if name == 'original' else 1e-12)
                or summary['physical_histories'] != 70
                or summary['maximum_dt'] != (.0001 if name == 'original' else 7.8125e-9)):
            raise ValueError('Current-source equivalence used different controller controls')
        current = comparison/(name+'.jsonl')
        with current.open() as a, (root/'artifacts'/(frozen+'.jsonl')).open() as b:
            x, y = [json.loads(line) for line in itertools.islice(a, count)], [
                json.loads(line) for line in itertools.islice(b, count)]
        if len(x) != count or x != y:
            raise ValueError('Current original trajectory/refined prefix differs from frozen gate')
        summaries[name] = dict(compared_epochs=count, histories_and_all_work_components_exact=True,
                               current_trace=str(current), current_trace_sha256=sha(current))
    old = root/'snapshot/crates/sonium-qa/bin/support/idel_gate.rs'
    current = Path('crates/sonium-qa/bin/support/idel_gate.rs')
    if current.read_text().replace(SUCCESS_LINE, '') != old.read_text():
        raise ValueError('Current qualification logic changed beyond the SUCCESS marker')
    return dict(runs=summaries, gate_logic_unchanged_except_success_marker=True,
                current_gate_source_sha256=sha(current), frozen_gate_source_sha256=sha(old))


def audit(root, comparison):
    job = json.loads((root/'job.json').read_text())
    if (job['case'] != CASE or job.get('normal_exit') != 0 or not job['fresh_native_solves']
            or job['source_response_drives_motion'] is not False or job['end'] != .05
            or job['physical_histories'] != 70 or job['mandatory_thresholds'] != 499
            or job['native_maximum_dt'] != [1.5625e-8, 7.8125e-9]
            or sha(Path(job['executable'])) != job['executable_sha256']):
        raise ValueError('Complete fresh original-model IDEL execution required')
    snapshot = Path(job['source_snapshot'])
    if job['source_sha256']['crates/sonium-qa/bin/support/idel_gate.rs'] != GATE_SOURCE_SHA:
        raise ValueError('Executed mandatory gate logic changed')
    for name, digest in job['source_sha256'].items():
        if sha(snapshot/name) != digest:
            raise ValueError('Frozen compiled-source snapshot changed')
    for name, digest in job['executed_input_sha256'].items():
        if sha(Path('crates/sonium-qa/decks/idel_original')/name) != digest:
            raise ValueError('Original physical input changed')
    for name, digest in job['reference_artifacts'].items():
        if sha(Path(name)) != digest:
            raise ValueError('Pinned complete source reference changed')
    log = (root/'output.log').read_text().splitlines()
    records = [json.loads(line.removeprefix('QA_RESULT: ')) for line in log if line.startswith('QA_RESULT: ')]
    if len(records) != 1:
        raise ValueError('Exactly one completed gate result required')
    result = records[0]
    reference = json.loads(gzip.decompress(Path(next(iter(job['reference_artifacts']))).read_bytes()))
    names = set(reference['channels']) - {'TIME STEP', 'TIMESTEP'}
    maxima = validate_metrics(result, names)
    manifest = tomllib.loads(Path('crates/sonium-qa/validation-manifest.toml').read_text())
    case = next(case for case in manifest['case'] if case['id'] == ID)
    errors = validate_result(case, result)
    if errors:
        raise ValueError('; '.join(errors))
    compatible = equivalence(root, comparison)
    artifacts = {}
    for level, steps, cap, cst in [(0, 1306, .0001, 1e-6),
                                   (1, 3200000, 1.5625e-8, 1e-12), (2, 6400000, 7.8125e-9, 1e-12)]:
        path = root/'artifacts'/f'native_level_{level}_summary.json'
        summary = json.loads(path.read_text())
        if (summary['case'] != CASE or summary['steps'] != steps or summary['samples'] != steps+1
                or summary['time'] != .05 or summary['maximum_dt'] != cap
                or summary['cst_target'] != cst or summary['contact_del_floor'] != 1e-10
                or summary['physical_histories'] != 70
                or summary['original_controls'] != (level == 0)
                or summary['controller_admitted_without_floor_activation'] is not True
                or any(bound <= floor for bound, floor in
                       zip(summary['minimum_shell_nodal_contact_bounds'], (cst, cst, 1e-10), strict=True))):
            raise ValueError('Original/refined solve duration, active cap or controller admission changed')
        print(f'Hashing complete IDEL level{level}: {steps+1} force epochs', flush=True)
        artifacts[str(level)] = dict(summary=summary, summary_sha256=sha(path),
            trace=trace(root/'artifacts'/f'native_level_{level}.jsonl', summary, names))
    return dict(case=CASE, verified=True, case_qualified=True, physical_work_certified=False,
                qualification_scope='Original full-model numerical parity, source/native temporal convergence '
                                    'and independent accounted discrete work. Raw physical residuals remain '
                                    'explicit; no physical-conservation certification.',
                gate_id=ID, gate_status='passed', exit_code=0, full_native_regeneration=True,
                end=.05, physical_histories=70, threshold_checks=499, worst_budgets=maxima,
                raw_physical_residual=result['evidence']['physical_residual'],
                native_dt=job['native_maximum_dt'], source_response_drives_motion=False,
                executed_binary_sha256=job['executable_sha256'], frozen_source_sha256=job['source_sha256'],
                executed_input_sha256=job['executed_input_sha256'], source_references=job['reference_artifacts'],
                current_source_equivalence=compatible, artifacts=artifacts,
                qa_result=result, qa_log_sha256=sha(root/'output.log'),
                retained_failed_or_superseded_jobs=[job['retained_failed_original_floor_job'],
                                                   job['retained_superseded_job']])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['root', 'current_comparison', 'output']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = audit(args.root, args.current_comparison)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
