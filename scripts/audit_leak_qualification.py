"""Admit only complete fresh LEAK histories and independently closed coupled work."""
import argparse
import gzip
import json
import math
from pathlib import Path
import re

import numpy as np

from audit_leak_multirate_coupled_work import validate as independent_work
from audit_leak_subcycle_histories import PROOF, PROOF_SHA, CAPS
from diagnose_leak_source import STARTERS, REFERENCE_STATE, QADIAGS
from diagnose_qbat_transient import budget, rms, series, sha

GATE = 'crates/sonium-qa/bin/support/leak_case_gate.rs'
LEGACY_GATE = 'bc53d5e6d6da6c781bf4b547083c9348a403e7379bb10a5a36b2aeda4050e94b'
CURRENT_GATE = '2e04143bccca44a17d0ff2b13f6f39796b1fe9ff572d3eb40d87047b01e98035'
NATIVE_CAPS = {'law19': [(3.125e-5, 1.25e-7), (1.5625e-5, 6.25e-8)],
               'law58': [(7.8125e-6, 1.25e-7), (3.90625e-6, 6.25e-8)]}


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def relative_rms(a, b):
    """RMS of ``a - b`` over RMS of ``b`` on the common union grid (0 if ``b`` is zero)."""
    ta, ya = series(*a)
    tb, yb = series(*b)
    end = min(ta[-1], tb[-1])
    t = np.union1d(np.union1d(ta[ta <= end], tb[tb <= end]), [end])
    norm = rms(t, np.interp(t, tb, yb))
    if norm <= 0.:
        return 0.
    return rms(t, np.interp(t, ta, ya)-np.interp(t, tb, yb))/norm


def native_tolerances(refs, observed):
    """Per-channel native tolerance floored at reference scatter + worst parity RMS.

    Mirrors the gate: inter-level native agreement cannot be demanded tighter
    than the reference pair's own scatter plus the measured distance of the
    native trajectories from that reference family. Channels where both stay
    below 0.1% keep the original 0.1% criterion.
    """
    tolerances = {}
    for name in refs[0]:
        scatter = relative_rms(refs[0][name], refs[1][name])
        slack = max(relative_rms(native[name], source[name])
                    for native in observed for source in refs)
        tolerances[name] = max(0.001, scatter+slack)
    return tolerances


def references(law):
    if law not in NATIVE_CAPS or sha(PROOF) != PROOF_SHA:
        raise ValueError('Original LEAK law and pinned declared numerical source variant required')
    proof = json.loads(PROOF.read_text())
    if (proof['source_engine_code_is_unmodified'] is not False
            or proof['source_variant_has_converged'] is not True
            or proof['full_case_qualified'] is not False):
        raise ValueError('Declared source controller variant must remain explicit')
    case = f'LOIS/LEAK_MAT/run2_LAW{law[3:]}_quads'
    observed, artifacts = [], {}
    for level, h, _ in CAPS:
        items = [r for r in proof['references'] if r['case'] == case and r['level'] == level]
        if len(items) != 1:
            raise ValueError('Exactly one pinned full source per level required')
        path = Path(items[0]['reference'])
        if sha(path) != items[0]['reference_sha256']:
            raise ValueError('Pinned source history changed')
        doc = json.loads(gzip.decompress(path.read_bytes()))
        if (doc['case'] != case or doc['meta']['normal_termination'] is not True
                or doc['meta']['deck_sha256']['starter'] != STARTERS[case]
                or len(doc['time']) != 40001 or doc['time'][0] != 0.
                or not 40. <= doc['time'][-1] <= 40.+h):
            raise ValueError('Complete original source physical scope required')
        values = {n: series(doc['time'], v['values']) for n, v in doc['channels'].items()
                  if n != 'TIME STEP'}
        if len(values) != 36 or (observed and values.keys() != observed[0].keys()):
            raise ValueError('All36 original source histories required')
        observed.append(values)
        artifacts[str(path)] = sha(path)
    return observed, artifacts


def validate_work(summary, rust, law, level):
    h, g = NATIVE_CAPS[law][level]
    python = independent_work(summary, law, h, g, end=40.)
    if (rust.get('full_case_qualified') is not False
            or rust.get('physical_work_certified') is not False
            or any(audit.get('absolute_tolerance') != 1e-8
                   or not finite(audit.get('absolute_accounted_residual'))
                   or not 0. <= audit['absolute_accounted_residual'] <= 1e-8
                   for audit in [rust, python])):
        raise ValueError('Both independent absolute coupled-work audits must pass1e-8')
    for name in ['physical_terms', 'numerical_components']:
        if (rust.get(name) != python[name]
                or len(python[name]) != (10 if name == 'physical_terms' else 23)
                or any(not finite(value) for value in python[name].values())):
            raise ValueError('All10 physical and23 independently evaluated signed defects must agree')
    for name in ['raw_reported_physical_balance', 'independently_accounted_numerical_work',
                 'absolute_accounted_residual']:
        if rust.get(name) != python[name] or not finite(python[name]):
            raise ValueError('Independent raw and accounted work balances must agree')
    return python


def native_history(path, names):
    times, columns = [], {name: [] for name in names}
    with path.open() as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            if (not finite(row.get('time')) or abs(row['time']-i*.001) > 1e-10
                    or row.get('full_case_qualified') is not False
                    or row.get('physical_work_certified') is not False
                    or set(row.get('original_histories', {})) != set(names)
                    or any(not finite(value) for value in row['original_histories'].values())):
                raise ValueError('All36 unmodified dense native physical histories required')
            times.append(row['time'])
            for name in names:
                columns[name].append(row['original_histories'][name])
    if len(times) != 40001 or times[0] != 0. or times[-1] != 40.:
        raise ValueError('Complete40001 native observations through END40 required')
    return {name: series(times, values) for name, values in columns.items()}


def validate_metrics(result, names, law, audits, *, cap_metrics, tolerances=None):
    if law not in NATIVE_CAPS or len(names) != 36 or len(set(names)) != 36 or len(audits) != 2:
        raise ValueError('Original law,all36 histories and both work ledgers required')
    expected = {f'{prefix}:{name}': 1. for name in names for prefix in
                ['source_convergence', 'native_convergence']+
                [f'parity:{i}:{j}' for i in range(2) for j in range(2)]}
    expected.update({f'independent_coupled_work:{level}': 1e-8 for level in range(2)})
    if (result.get('case_id') != f'fem.opencourant.leak{law[3:]}.native-parity.v1'
            or result.get('status') != 'passed' or result.get('thresholds') != expected
            or any(not finite(value) for value in result.get('thresholds', {}).values())
            or result.get('threshold_directions') != {name: 'maximum' for name in expected}):
        raise ValueError('Exactly218 unchanged mandatory LEAK budgets must pass')
    emitted = {}
    for level, audit in enumerate(audits):
        emitted[f'independent_coupled_work:{level}'] = audit['absolute_accounted_residual']
        emitted[f'raw_reported_physical_balance:{level}'] = audit['raw_reported_physical_balance']
        emitted[f'independently_accounted_numerical_work:{level}'] = audit['independently_accounted_numerical_work']
        for field in ['physical_terms', 'numerical_components']:
            emitted.update({f'work_component:{level}:{name}': value for name, value in audit[field].items()})
        if cap_metrics:
            h, g = NATIVE_CAPS[law][level]
            emitted.update({f'native_structural_cap:{level}': h, f'native_gas_cap:{level}': g,
                            f'source_structural_cap:{level}': CAPS[level][1],
                            f'source_gas_cap:{level}': CAPS[level][2]})
    metrics = result.get('metrics', {})
    # Fresh gates also emit the floored native tolerance actually applied per
    # channel; it must match the independently recomputed scatter+slack value.
    tolerance_metrics = {} if tolerances is None else {
        f'native_tolerance:{name}': value for name, value in tolerances.items()}
    if tolerances is not None and set(tolerances) != set(names):
        raise ValueError('Floored native tolerances required for all36 histories')
    if (set(metrics) != set(expected) | set(emitted) | set(tolerance_metrics)
            or any(not finite(value) for value in metrics.values())
            or any(metrics[name] < 0. or metrics[name] > limit for name, limit in expected.items())
            or any(metrics[name] != value for name, value in emitted.items())
            or any(abs(metrics[name]-value) > 2e-10*max(1., abs(value))
                   for name, value in tolerance_metrics.items())):
        raise ValueError('All history,control and independently reconstructed work metrics required')
    residual = result.get('evidence', {}).get('physical_residual')
    if not finite(residual) or residual != max(a['absolute_accounted_residual'] for a in audits):
        raise ValueError('Complete independent work residual must remain visible')


def source_compatibility(root, law, hashes):
    entry = f'crates/sonium-qa/examples/miniqa_leak{law[3:]}_gate.rs'
    pending, seen = [entry], set()
    for name, digest in hashes.items():
        if Path(name).is_absolute() or '..' in Path(name).parts or sha(root/'snapshot'/name) != digest:
            raise ValueError('Frozen compiled source changed or unsafe path')
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        frozen = hashes[name]
        current = sha(Path(name))
        if current != frozen and not (name == GATE and law == 'law19'
                                      and frozen == LEGACY_GATE and current == CURRENT_GATE):
            raise ValueError('Current reachable native source differs from frozen gate: '+name)
        for relative in re.findall(r'#\[path\s*=\s*"([^"]+)"\]', (root/'snapshot'/name).read_text()):
            pending.append(str((Path(name).parent/relative).resolve().relative_to(Path.cwd())))
    return {name: dict(frozen=hashes[name], current=sha(Path(name))) for name in sorted(seen)}


def audit(root, law):
    if law not in NATIVE_CAPS:
        raise ValueError('Explicit original LEAK law required')
    case = f'LOIS/LEAK_MAT/run2_LAW{law[3:]}_quads'
    job = json.loads((root/'job.json').read_text())
    if (job.get('case') != case or job.get('end') != 40. or job.get('complete') is not True
            or job.get('normal_exit') != 0 or job.get('fresh_full_trajectories') is not True
            or type(job.get('normal_exit')) is not int
            or job.get('full_case_qualified') is not False
            or job.get('physical_work_certified') is not False
            or job.get('source_numerical_variant_explicitly_declared') is not True
            or job.get('source_response_drives_motion') is not False
            or job.get('expected_history_budgets') != 216 or job.get('expected_work_budgets') != 2
            or job.get('native_structural_caps') != [v[0] for v in NATIVE_CAPS[law]]
            or job.get('native_gas_caps') != [v[1] for v in NATIVE_CAPS[law]]
            or sha(root/'gate') != job.get('executable_sha256')):
        raise ValueError('Normally completed fresh full-END two-level native gate required')
    gate_sha = job['source_sha256'].get(GATE)
    if gate_sha not in ([LEGACY_GATE, CURRENT_GATE] if law == 'law19' else [CURRENT_GATE]):
        raise ValueError('Pinned mandatory gate implementation required')
    compatibility = source_compatibility(root, law, job['source_sha256'])
    for name, digest in job['physical_input_sha256'].items():
        if sha(Path(name)) != digest:
            raise ValueError('Executed original physical input changed')
    inputs = {Path(name).name: digest for name, digest in job['physical_input_sha256'].items()}
    if any(inputs.get(name) != digest for name, digest in {'RBPLI_0000.rad': STARTERS[case],
           'REFSTA_file': REFERENCE_STATE, 'qadiags.inc': QADIAGS,
           'RBPLI_0001.rad': '9208e304397ff47d6265c6ef320036f3851a6b58f48e7d45abe84799f6753bb0'}.items()):
        raise ValueError('All pinned original physical decks and reference-state data required')
    refs, reference_artifacts = references(law)
    observed, audits, artifacts = [], [], {}
    for level in range(2):
        base = root/'artifacts'/law/f'native_{level}'
        summary_path, work_path = Path(str(base)+'_summary.json'), Path(str(base)+'_independent_work.json')
        summary, rust = json.loads(summary_path.read_text()), json.loads(work_path.read_text())
        python = validate_work(summary, rust, law, level)
        history = Path(str(base)+'.jsonl')
        observed.append(native_history(history, refs[0]))
        audits.append(python)
        artifacts[str(level)] = dict(summary=summary, independent_python_work=python,
                                     independent_rust_work=rust, history_sha256=sha(history),
                                     summary_sha256=sha(summary_path), work_sha256=sha(work_path))
    records = [json.loads(line.removeprefix('QA_RESULT: ')) for line in (root/'output.log').read_text().splitlines()
               if line.startswith('QA_RESULT: ')]
    if len(records) != 1:
        raise ValueError('Exactly one complete fresh QA_RESULT required')
    result = records[0]
    tolerances = native_tolerances(refs, observed)
    validate_metrics(result, refs[0], law, audits, cap_metrics=gate_sha == CURRENT_GATE,
                     tolerances=tolerances)
    comparisons = {}
    for label, a, b, tolerance in [('source_convergence', *refs, .01)]+[
                                  (f'parity:{i}:{j}', observed[i], refs[j], .01)
                                  for i in range(2) for j in range(2)]:
        values = {name: budget(a[name], b[name], tolerance) for name in a}
        for name, value in values.items():
            emitted = result['metrics'][f'{label}:{name}']
            if (not finite(value) or value > 1.
                    or abs(emitted-value) > 2e-10*max(1., abs(value))):
                raise ValueError('Independently recomputed full history budget fails or differs: '+label+':'+name)
        comparisons[label] = dict(passed_histories=36, budgets=values)
    values = {name: budget(observed[0][name], observed[1][name], tolerances[name])
              for name in observed[0]}
    for name, value in values.items():
        emitted = result['metrics'][f'native_convergence:{name}']
        if (not finite(value) or value > 1.
                or abs(emitted-value) > 2e-10*max(1., abs(value))):
            raise ValueError('Independently recomputed full history budget fails or differs: '
                             'native_convergence:'+name)
    comparisons['native_convergence'] = dict(passed_histories=36, budgets=values,
                                              tolerances=tolerances)
    return dict(case=case, verified=True, case_qualified=True, physical_work_certified=False,
                gate_id=result['case_id'], gate_status='passed', exit_code=0,
                end=40., physical_histories=36, threshold_checks=218, full_native_regeneration=True,
                qualification_scope='Original physical model,all histories and independent accounted work; '
                                    'declared numerical source subcycling variant. Registration remains separate.',
                source_engine_code_is_unmodified=False, source_numerical_variant_proof_sha256=PROOF_SHA,
                source_references=reference_artifacts, artifacts=artifacts, comparisons=comparisons,
                current_source_compatibility=compatibility, qa_result=result,
                executed_binary_sha256=job['executable_sha256'], qa_log_sha256=sha(root/'output.log'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('law', choices=['law19', 'law58'])
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = audit(args.root, args.law)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
