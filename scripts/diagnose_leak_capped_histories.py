"""Audit full physical LEAK fixed-cap refinement matrices without case promotion."""
import argparse
import json
import math
from pathlib import Path
import re
from decimal import Decimal

from decode_oc_time_precision import decode, verified_reference, sha
from diagnose_leak_source import STARTERS, ENGINE, REFERENCE_STATE, QADIAGS
from diagnose_qbat_transient import budget, series
from probe_leak_nodal_startup import PIN
from probe_opencourant_qbat_velocity import constant_provenance

EXES = {'engine_linux64_gf': ENGINE,
        'starter_linux64_gf': '122c09311ecf6155fb998cd980d4c478c01734fdd1d4287e6f7a817b62e39db8',
        'th_to_csv_linux64_gf': '704d647331ae4befd329d18b991d644f2af930abd117c5d204c23925f75fc8db'}
CAPS = dict(coarse=.0000625, fine=.00003125)


def cap_pair(caps=None):
    values = CAPS if caps is None else caps
    if (set(values) != {'coarse', 'fine'}
            or any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0.
                   for v in values.values())
            or values['coarse'] != 2 * values['fine']):
        raise ValueError('Finite positive exactly halved source caps required')
    return values


def admitted_end(end):
    if (type(end) not in (int,float) or not math.isfinite(end) or not .002 <= end <= 40.
            or abs(end/.001-round(end/.001))>1e-8):
        raise ValueError('Diagnostic duration must be a positive whole history interval through originalEND40')
    return round(end/.001)


def engine(original, current, level, caps=None, *, end=40.):
    caps = cap_pair(caps)
    admitted_end(end)
    expected, count = re.subn(r'(?m)^/TFILE\s*\n[^\n]+', '/TFILE\n0.001', original)
    if end != 40.:
        expected, runs = re.subn(r'(?m)^/RUN/RBPLI/1\s*\n40\s*$',
                                '/RUN/RBPLI/1\n'+format(Decimal(str(end)), 'f'), expected)
        if runs != 1:raise ValueError('Unambiguous original run duration required')
    text = format(Decimal(str(caps[level])), 'f')
    if count != 1 or current != expected + f'\n/DTIX\n{text} {text}\n':
        raise ValueError('Only admitted cap, output cadence and explicit diagnostic duration may change')


def source(root, run, case, physical, caps=None, *, end=40.):
    caps = cap_pair(caps)
    samples = admitted_end(end)
    job = json.loads((run/'source-job.json').read_text())
    level = job['level']
    if (job['case'] != case or job['end'] != end or job['maximum_dt'] != caps[level]
            or job['output_interval'] != .001 or job['source_revision'] != PIN
            or (run/'exit-status').read_text().strip() != '0'
            or 'SUCCESS: qa-oc-harvest' not in (run/'output.log').read_text()):
        raise ValueError('Complete original source for the explicitly admitted duration required')
    candidates = list((run/'scratch').iterdir())
    if len(candidates) != 1:
        raise ValueError('Unambiguous source scratch required')
    work = candidates[0]
    if any(sha(work/name) != digest for name, digest in job['input_sha256'].items()):
        raise ValueError('Executed source inputs changed')
    if sha(work/'RBPLI_0000.rad') != STARTERS[case] or sha(work/'REFSTA_file') != REFERENCE_STATE:
        raise ValueError('Original source mesh,material or reference state changed')
    if sha(physical/'qadiags.inc') != QADIAGS:
        raise ValueError('Original diagnostic include changed')
    constant_provenance((physical/'qadiags.inc').read_bytes(), (work/'qadiags.inc').read_bytes())
    engine((physical/'RBPLI_0001.rad').read_text(), (work/'RBPLI_0001.rad').read_text(), level, caps, end=end)
    for name, digest in EXES.items():
        if sha(root/'exec'/name) != digest or job['exe_sha256'][name] != digest:
            raise ValueError('Original source executable changed')
    legacy = run/'output/miniqa'/f'{case}.json'
    history = work/'RBPLIT01'
    destination = run/'time_precision'
    converter = root/'exec/th_to_csv_linux64_gf'
    if not destination.exists():
        decode(history, history.with_name(history.name+'.csv'), legacy, converter, destination)
    doc = verified_reference(destination, legacy, history, converter)
    meta = doc['meta']
    if (doc['case'] != case or not meta['normal_termination'] or meta['engine_commit'] != PIN
            or meta['threads'] != 1 or meta['np'] != 1 or meta['decimation'] is not None
            or meta['deck_sha256'] != dict(starter=STARTERS[case], engine=sha(work/'RBPLI_0001.rad'))
            or meta['exe_sha256'] != {k: EXES[v] for k, v in
                [('engine', 'engine_linux64_gf'), ('starter', 'starter_linux64_gf'), ('th_to_csv', 'th_to_csv_linux64_gf')]}
            or len(doc['time']) != samples or doc['time'][0] != 0. or not end-.002 < doc['time'][-1] <= end
            or len(doc['channels']) != 37
            or any(v != caps[level] for v in doc['channels']['TIME STEP']['values'])):
        raise ValueError('Dense source completion,identity or actual timestep cap changed')
    reference = {name: series(doc['time'], value['values']) for name, value in doc['channels'].items()
                 if name != 'TIME STEP'}
    return reference, dict(job=str(run/'source-job.json'), reference_sha256=sha(destination/'reference.json'))


def native(run, case, names):
    path = run/'native/job.json'
    job = json.loads(path.read_text())
    cap = CAPS[job['level']]
    if (job['case'] != case or job['end'] != 40. or job['maximum_dt'] != cap
            or job['output_interval'] != .001 or job['timestep_factor'] != 0.8999999761581421
            or job['source_response_drives_motion'] is not False or job['work_audit'] is not True
            or job['full_case_qualified'] is not False or job['physical_work_certified'] is not False
            or (run/'native/exit-status').read_text().strip() != '0'):
        raise ValueError('Complete independently audited physical native run required')
    physical = Path(job['physical_input_root'])
    if (job['physical_input_sha256']['RBPLI_0000.rad'] != STARTERS[case]
            or job['physical_input_sha256']['REFSTA_file'] != REFERENCE_STATE
            or any(sha(physical/name) != digest for name, digest in job['physical_input_sha256'].items())
            or sha(Path(job['executable'])) != job['executable_sha256']):
        raise ValueError('Native physical inputs or executed binary changed')
    snapshot = Path(job['snapshot'])
    if len(job['source_sha256']) < 700 or any(Path(name).is_absolute() or '..' in Path(name).parts
            or sha(snapshot/name) != digest for name, digest in job['source_sha256'].items()):
        raise ValueError('Complete frozen native source snapshot required')
    text = (run/'native/summary.log').read_text()
    summary, _ = json.JSONDecoder().raw_decode(text)
    if (summary['end'] != 40. or summary['nodes'] != 602 or summary['shells'] != 612
            or summary['maximum_dt'] != cap or summary['output_interval'] != .001
            or not 40./cap - 1 <= summary['steps'] <= 40./cap + 1
            or summary['nodal_work']['steps'] != summary['steps'] or 'SUCCESS:' not in text):
        raise ValueError('Native END,scope,active cap or every-drift work incomplete')
    rows = [json.loads(line) for line in Path(job['history']).read_text().splitlines()]
    times = [row['time'] for row in rows]
    if (times[0] != 0. or times[-1] != 40. or not 40000 <= len(rows) <= 40002
            or any(set(row['original_histories']) != set(names) or row['full_case_qualified'] is not False
                   or row['physical_work_certified'] is not False for row in rows)):
        raise ValueError('All36 native physical histories and final END required')
    channels = {name: series(times, [row['original_histories'][name] for row in rows]) for name in names}
    work = summary['nodal_work']
    if any(not math.isfinite(value) for key in ['kinetic_change', 'worst_local_kinetic_defect',
                                               'worst_local_impulse_defect'] for value in [work[key]]):
        raise ValueError('Nonfinite independent nodal work')
    return channels, dict(job=str(path), history_sha256=sha(Path(job['history'])), nodal_work=work,
                          physical_work_certified=False, executable_sha256=job['executable_sha256'])


def compare(a, b, relative):
    if set(a) != set(b) or len(a) != 36:
        raise ValueError('All36 original physical histories required')
    values = {name: budget(a[name], b[name], relative) for name in sorted(a)}
    return dict(passed_histories=sum(value <= 1. for value in values.values()), budgets=values,
                relative_tolerance=relative, absolute_rms_tolerance=1e-8)


def audit(root):
    results = {}
    for law, case, folder in [('law19', 'run2_LAW19_quads', 'run2_LAW19_quads'),
                              ('law58', 'run2_LAW58_quads', 'law58')]:
        case = 'LOIS/LEAK_MAT/' + case
        physical = Path('crates/sonium-qa/decks/leak_mat_original')/folder
        references, runs, jobs = [], [], []
        for level in ['coarse', 'fine']:
            run = root/law/level
            reference, source_job = source(root, run, case, physical)
            observed, native_job = native(run, case, reference)
            references.append(reference)
            runs.append(observed)
            jobs.append(dict(source=source_job, native=native_job))
        if jobs[0]['native']['executable_sha256'] != jobs[1]['native']['executable_sha256']:
            raise ValueError('Both native levels must execute the same frozen model')
        comparisons = dict(source_convergence=compare(*references, .01), native_convergence=compare(*runs, .001))
        for i in range(2):
            for j in range(2):
                comparisons[f'native_{i}_source_{j}'] = compare(runs[i], references[j], .01)
        results[case] = dict(comparisons=comparisons, jobs=jobs, full_case_qualified=False,
                             physical_work_certified=False)
    return dict(results=results, qualified_cases=42, original_cases=49, full_case_qualified=False,
                physical_work_certified=False, source_response_drives_motion=False,
                scope='FullEND40 all36-history source/native temporal matrices and every-drift nodal work. '
                      'Constitutive/contact/gas work qualification and original-control gates remain separate.')


def audit_source(root, caps):
    caps = cap_pair(caps)
    results = {}
    for law, name, folder in [('law19', 'run2_LAW19_quads', 'run2_LAW19_quads'),
                               ('law58', 'run2_LAW58_quads', 'law58')]:
        case = 'LOIS/LEAK_MAT/' + name
        physical = Path('crates/sonium-qa/decks/leak_mat_original') / folder
        references, jobs = [], []
        for level in ('coarse', 'fine'):
            reference, job = source(root, root/law/level, case, physical, caps)
            references.append(reference)
            jobs.append(job)
        results[case] = dict(source_convergence=compare(*references, .01), jobs=jobs)
    return dict(results=results, source_caps=caps, full_case_qualified=False,
                physical_work_certified=False, source_response_drives_motion=False,
                scope='Both original fullEND40 fabric cases, all36 histories, explicitly halved source caps; '
                      'original executable and physics, actual timestep cap and binary timestamps verified. '
                      'Source convergence only; no native or physical-work qualification.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--source-caps', nargs=2, type=float, metavar=('COARSE', 'FINE'))
    args = parser.parse_args()
    result = (audit_source(args.root, dict(zip(('coarse', 'fine'), args.source_caps)))
              if args.source_caps else audit(args.root))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
