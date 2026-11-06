"""Audit actual subcycled gas/structure work prefixes without case promotion."""
import argparse
import json
import math
from pathlib import Path

from audit_leak_coupled_work import coupled
from audit_leak_multirate_gas_work import validate_summary
from decode_oc_time_precision import sha
from diagnose_leak_capped_histories import STARTERS, REFERENCE_STATE


def finite(value):
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, list):
        return all(finite(v) for v in value)
    return type(value) in (int, float) and math.isfinite(value)


def validate(summary, law, cap, gas_cap, *, end=.1):
    validate_summary(summary, law, cap, gas_cap, end=end)
    work = summary['coupled_work']
    first, last = summary['initial_work_state'], summary['final_work_state']
    if not all(finite(value) for value in [work, first, last]):
        raise ValueError('Finite independent coupled operators and actual endpoints required')
    steps = summary['structural_steps']
    if (work['gas'] != summary['gas_work']
            or any(work[name]['steps'] != steps for name in ['nodal', 'pressure', 'shell', 'contact'])
            or work['pressure']['faces'] != steps * 612
            or work['shell']['terms']['elements'] != steps * 612
            or work['shell']['worst_element_count'] != 612
            or len(work['contact']['families']) != 2):
        raise ValueError('Every original face, shell, contact family and completed drift required')
    n, p, s = (work[name] for name in ['nodal', 'pressure', 'shell'])
    if (not 0. <= n['worst_local_kinetic_defect'] <= 1e-10
            or not 0. <= n['worst_local_impulse_defect'] <= 1e-10
            or abs(n['kinetic_change'] - math.fsum(n['kick_work'])) > 1e-8
            or any(abs(n['momentum_change'][axis] - math.fsum(row[axis] for row in n['impulse'])) > 1e-10
                   for axis in range(3))
            or not 0. <= p['worst_local_scaled_closure'] <= 1e-10
            or not 0. <= p['worst_gas_to_shell_scaled_closure'] <= 1e-10
            or not 0. <= s['worst_scaled_component_closure'] <= 1e-10
            or any(not 0. <= family['worst_local_scaled_closure'] <= 1e-10
                   for family in work['contact']['families'])):
        raise ValueError('Independent impulse and local operator work must close')
    lag = math.fsum(p[name] for name in ['subcycle_load_averaging_defect',
        'subcycle_endpoint_volume_defect', 'subcycle_volume_grid_defect',
        'subcycle_reported_work_rounding'])
    if abs(lag - p['pressure_time_lag_defect']) > 1e-18:
        raise ValueError('Independent subcycle pressure-bridge terms incomplete')
    # Ambient boundary work follows the actual mesh, whereas gas caloric work
    # follows its interpolated EOS volume. Keep that measured offset explicit.
    ambient_offset = .00010135 * ((last['volume'] - first['volume'])
        - (last['gas_volume'] - first['gas_volume']))
    legacy = {name + '_work': value for name, value in work.items()}
    return coupled(legacy, first, last, subcycle_ambient_volume_offset=ambient_offset)


def full_controls(manifest):
    """Admit only the two recorded structural refinement pairs at fixed gas caps."""
    structural = manifest.get('structural_dt', {'coarse': .001, 'fine': .0005})
    if structural not in [{'coarse': .001, 'fine': .0005},
                          {'coarse': 3.125e-5, 'fine': 1.5625e-5}]:
        raise ValueError('Explicit admitted full structural refinement pair required')
    if manifest.get('gas_dt', {'coarse': 1.25e-7, 'fine': 6.25e-8}) != {'coarse': 1.25e-7, 'fine': 6.25e-8}:
        raise ValueError('Independently halved original gas caps required')
    return [(level, structural[level], gas) for level, gas in [('coarse', 1.25e-7), ('fine', 6.25e-8)]]


def audit(root, *, full=False, selected=None):
    end = 40. if full else .1
    if selected is not None and selected not in [(law, level) for law in ['law19','law58'] for level in ['coarse','fine']]:
        raise ValueError('Explicit original law and refinement level required')
    manifest = json.loads((root / 'manifest.json').read_text())
    controls = full_controls(manifest) if full else [
        ('coarse', 3.125e-5, 1.25e-7), ('fine', 1.5625e-5, 6.25e-8)]
    if (manifest['end_ms'] != end or manifest['gas_work_audited'] is not True
            or manifest['coupled_work_audited'] is not True
            or manifest['source_response_drives_motion'] is not False
            or manifest['full_case_qualified'] is not False
            or manifest['physical_work_certified'] is not False
            or len(manifest['source_sha256']) < 700):
        raise ValueError('Unqualified independent coupled-work prefix required')
    for name, digest in manifest['source_sha256'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or sha(root / 'source' / name) != digest:
            raise ValueError('Frozen native source changed')
    results = {}
    for law in ['law19', 'law58']:
        exe = (root / ('native-' + law)).resolve()
        if sha(exe) != manifest['executable_sha256'][law]:
            raise ValueError('Frozen independently audited executable changed')
        for level, cap, gas_cap in controls:
            if selected is not None and (law, level) != selected:
                continue
            run = root / law / level
            job = json.loads((run / 'job.json').read_text())
            case = 'LOIS/LEAK_MAT/run2_LAW' + law[3:] + '_quads'
            command = ['nice', '-n', '10', str(exe), '40' if full else '.1', str(cap), str(gas_cap),
                       str((run / 'history.jsonl').resolve()), 'true', 'true']
            if (job['case'] != case or job['end_ms'] != end or job['structural_dt'] != cap
                    or job['gas_dt'] != gas_cap or job['command'] != command
                    or job['environment'] != {'RAYON_NUM_THREADS': '1'}
                    or job['complete'] is not True or job['normal_exit'] != 0
                    or job['source_response_drives_motion'] is not False
                    or job['full_case_qualified'] is not False or job['physical_work_certified'] is not False
                    or (run / 'exit-status').read_text().strip() != '0'
                    or any(sha(Path(name)) != digest for name, digest in job['physical_input_sha256'].items())):
                raise ValueError('Complete original-input independently audited execution required')
            physical = Path('crates/sonium-qa/decks/leak_mat_original') / case.split('/')[-1]
            if sha(physical / 'RBPLI_0000.rad') != STARTERS[case] or sha(physical / 'REFSTA_file') != REFERENCE_STATE:
                raise ValueError('Original physical mesh, material or reference state changed')
            text = (run / 'summary.log').read_text()
            if 'SUCCESS: diagnostic gas subcycling completed' not in text:
                raise ValueError('Successful completed work integration required')
            summary = json.loads(text.splitlines()[0])
            balance = validate(summary, law, cap, gas_cap, end=end)
            history = run / 'history.jsonl'
            names, previous, count = None, -1., 0
            with history.open() as stream:
                for row in map(json.loads, stream):
                    channels = row['original_histories']
                    if names is None:
                        names = set(channels)
                    if (len(names) != 36 or set(channels) != names
                            or row['full_case_qualified'] is not False or row['physical_work_certified'] is not False
                            or not previous < row['time'] <= end
                            or abs(row['time'] - count * .001) > cap * (1. + 1e-10)
                            or any(type(v) not in (int,float) or not math.isfinite(v) for v in channels.values())):
                        raise ValueError('All36 complete finite histories on the declared output grid required')
                    previous = row['time']
                    count += 1
            if count != round(end / .001) + 1 or previous != end:
                raise ValueError('Complete original-duration history coverage required')
            full_baseline = ('target/miniqa-leak-multirate-coupled-full-v1' if controls[0][1] == .001
                             else 'target/miniqa-leak-multirate-full-v1')
            baseline = (Path(full_baseline) / law / level / 'history.jsonl'
                if full else Path('target/miniqa-leak-multirate-gas-work-v2') / (law + '-' + level + '.jsonl'))
            if history.resolve() == baseline.resolve():
                raise ValueError('Independent earlier trajectory baseline required')
            if history.read_bytes() != baseline.read_bytes():
                raise ValueError('Coupled work auditing changed independently evolved histories')
            results[law + '-' + level] = dict(native_summary=summary, coupled_work=balance,
                trajectory_byte_identical=True, history_sha256=sha(history),
                job_sha256=sha(run / 'job.json'), summary_sha256=sha(run / 'summary.log'))
    return dict(root=str(root), frozen_manifest_sha256=sha(root / 'manifest.json'),
                results=results, end_ms=end, full_case_qualified=False, physical_work_certified=False,
                scope=('Actual originalEND40 work for explicitly selected completed runs; source/native temporal qualification remains required.'
                       if full else 'Actual0.1ms prefixes; both gas and mechanical intervals. No active TYPE7/TYPE11 pairs occurred; '
                       'contact/wall mechanisms remain enabled. FullEND40/source temporal qualification remains required.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--run', nargs=2, choices=['law19','law58','coarse','fine'], metavar=('LAW','LEVEL'))
    args = parser.parse_args()
    result = audit(args.root, full=args.full, selected=tuple(args.run) if args.run else None)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print({name: run['coupled_work']['absolute_accounted_residual'] for name, run in result['results'].items()})
