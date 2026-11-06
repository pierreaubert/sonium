"""Audit retained gas-subcycling caloric prefixes without full-case qualification."""
import argparse
import itertools
import json
import math
from pathlib import Path

from decode_oc_time_precision import sha


def validate_interval(actual, nominal, end):
    """Bound subtraction of independently rounded integer-multiple epochs."""
    if not all(math.isfinite(v) and v > 0. for v in [actual,nominal,end]):
        raise ValueError('Finite positive integration intervals required')
    # Each epoch is rounded once; subtracting adjacent comparable positive
    # epochs is exact (Sterbenz). Two endpoint ULPs cover both products and
    # final clipping. Retain the earlier relative guard for legacy controls.
    tolerance=max(nominal*1e-10,2.*math.ulp(end))
    if tolerance>=nominal/4. or abs(actual-nominal)>tolerance:
        raise ValueError('Executed interval differs from the declared rounded epoch grid')


def validate_summary(summary, law, cap, gas_cap, *, end=.1):
    work = summary['gas_work']
    validate_interval(summary['maximum_structural_dt'],cap,end)
    if (end not in [.1,40.] or summary['case'] != 'run2_LAW' + law[3:] + '_quads'
            or summary['end'] != end or summary['structural_steps'] != round(end / cap)
            or not end / gas_cap <= summary['gas_steps'] <= end / gas_cap + summary['structural_steps']
            or work['steps'] != summary['gas_steps']
            or summary['full_case_qualified'] is not False
            or summary['physical_work_certified'] is not False
            or not 0. <= summary['maximum_geometry_mismatch'] <= 1e-13
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in work.values())
            or not 0. <= work['worst_scaled_component_closure'] <= 1e-10
            or not 0. <= work['worst_accounted_species_mass_error'] <= 1e-14
            or work['worst_species_mass_error'] < work['worst_accounted_species_mass_error']
            or abs(work['source_mass_roundoff']) > work['worst_species_mass_error'] + 1e-18
            or abs(work['component_closure']) > 1e-8
            or abs(work['raw_first_law_residual'] - work['caloric_linearization_defect']
                   - work.get('species_mass_roundoff_work',0.)
                   - work.get('thermal_arithmetic_work',0.)
                   - work['component_closure']) > 1e-12):
        raise ValueError('Complete independently closing caloric/mass accounting required')
    if 'inlet_history_roundoff' in work and abs(work['reported_injection_enthalpy']
            - work['injection_enthalpy'] - work['inlet_history_roundoff']) > 1e-12:
        raise ValueError('Prescribed inlet work and reported history rounding must remain separate')


def audit(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    if (manifest['end_ms'] != .1 or manifest['gas_work_audited'] is not True
            or manifest['source_response_drives_motion'] is not False
            or manifest['full_case_qualified'] is not False
            or manifest['physical_work_certified'] is not False
            or len(manifest['source_sha256']) < 700):
        raise ValueError('Unqualified independent audited prefix required')
    for name, digest in manifest['source_sha256'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Invalid snapshot path')
        if sha(root / 'source' / name) != digest:
            raise ValueError('Frozen gas-work implementation changed')
    results = {}
    for law in ['law19', 'law58']:
        if sha(root / ('native-' + law)) != manifest['executable_sha256'][law]:
            raise ValueError('Frozen audited executable changed')
        for level, cap, gas_cap in [('coarse', 3.125e-5, 1.25e-7),
                                    ('fine', 1.5625e-5, 6.25e-8)]:
            stem = law + '-' + level
            text = (root / (stem + '.log')).read_text()
            summary = json.loads(text.splitlines()[0])
            validate_summary(summary, law, cap, gas_cap)
            if 'SUCCESS: diagnostic gas subcycling completed' not in text:
                raise ValueError('Successful complete diagnostic required')
            path = root / (stem + '.jsonl')
            rows = path.read_text().splitlines()
            values = [json.loads(line) for line in rows]
            times = [row['time'] for row in values]
            if (len(rows) != 101 or times[0] != 0. or times[-1] != .1
                    or any(b <= a for a, b in zip(times, times[1:]))
                    or any(row['full_case_qualified'] is not False
                           or row['physical_work_certified'] is not False
                           or len(row['original_histories']) != 36
                           or any(not math.isfinite(v) for v in row['original_histories'].values())
                           for row in values)):
                raise ValueError('Complete unqualified physical history prefix required')
            if law == 'law19':
                baseline = Path('target/miniqa-leak-multirate-prefix-v2') / (level + '.jsonl')
            else:
                baseline = Path('target/miniqa-leak-multirate-full-v1') / law / level / 'history.jsonl'
            with baseline.open() as stream:
                original = [line.rstrip('\n') for line in itertools.islice(stream, 101)]
            if rows != original:
                raise ValueError('Gas audit changed independently evolved history observations')
            results[stem] = dict(summary=summary, history_sha256=sha(path),
                                 trajectory_byte_identical=True)
    return dict(root=str(root), runs=results, caloric_tolerance=1e-10,
                frozen_manifest_sha256=sha(root / 'manifest.json'),
                accounted_mass_tolerance=1e-14, cumulative_absolute_work_tolerance=1e-8,
                full_case_qualified=False, physical_work_certified=False,
                limitation='Prefix gas work only; fullEND40 and structural/contact/pressure coupling work remain required.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    for name, run in result['runs'].items():
        work = run['summary']['gas_work']
        print(name, work['steps'], work['component_closure'], work['worst_species_mass_error'],
              work['worst_accounted_species_mass_error'])


if __name__ == '__main__':
    main()
