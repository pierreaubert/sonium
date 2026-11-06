"""Compare the experimental LAW19 gas-subcycling prefix without case promotion."""
import argparse
import json
import math
from pathlib import Path

from decode_oc_time_precision import sha
from diagnose_leak_capped_histories import compare, source
from diagnose_qbat_transient import series

CASE = 'LOIS/LEAK_MAT/run2_LAW19_quads'
CAPS = {'coarse': 1.25e-7, 'fine': 6.25e-8}


def audit(root, reference_root):
    job = json.loads((root / 'job.json').read_text())
    if (job['case'] != CASE or job['end'] != .1
            or job['source_response_drives_motion'] is not False
            or job['full_case_qualified'] is not False
            or job['physical_work_certified'] is not False
            or sha(Path(job['executable'])) != job['executable_sha256']):
        raise ValueError('Unqualified independent prefix and frozen executable required')
    for name, digest in job['source_sha256'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Unsafe frozen source path')
        if sha(root / 'source' / name) != digest:
            raise ValueError('Frozen source changed')
    for name, digest in job['physical_input_sha256'].items():
        if sha(Path(name)) != digest:
            raise ValueError('Original physical input changed')
    if len(job['source_sha256']) < 700:
        raise ValueError('Complete native source snapshot required')
    physical = Path('crates/sonium-qa/decks/leak_mat_original/run2_LAW19_quads')
    refs = {level: source(reference_root, reference_root / 'law19' / level,
                          CASE, physical, CAPS, end=.1)[0]
            for level in ['coarse', 'fine']}
    native, provenance = {}, {}
    expected = {'coarse': (3.125e-5, 1.25e-7),
                'fine': (1.5625e-5, 6.25e-8),
                'structural_fine': (1.5625e-5, 1.25e-7)}
    for level, (structural_dt, gas_dt) in expected.items():
        controls = job['levels'][level]
        if controls != {'structural_dt': structural_dt, 'gas_dt': gas_dt}:
            raise ValueError('Independent exactly halved intervals required')
        text = (root / (level + '.log')).read_text()
        summary = json.loads(text.splitlines()[0])
        if ('SUCCESS: diagnostic gas subcycling completed' not in text
                or summary['end'] != .1 or summary['case'] != 'run2_LAW19_quads'
                or summary['structural_steps'] != round(.1 / structural_dt)
                or summary['full_case_qualified'] is not False
                or summary['physical_work_certified'] is not False
                or not 0. <= summary['maximum_geometry_mismatch'] <= 1e-13):
            raise ValueError('Complete prefix without microscopic terminal steps required')
        path = root / (level + '.jsonl')
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        times = [row['time'] for row in rows]
        if (len(rows) != 101 or times[0] != 0. or times[-1] != .1
                or any(b <= a for a, b in zip(times, times[1:]))
                or any(row['full_case_qualified'] is not False
                       or row['physical_work_certified'] is not False
                       or set(row['original_histories']) != set(refs['coarse'])
                       or any(type(v) not in (int, float) or not math.isfinite(v)
                              for v in row['original_histories'].values()) for row in rows)):
            raise ValueError('All36 finite physical histories through diagnostic END required')
        native[level] = {name: series(times, [row['original_histories'][name] for row in rows])
                         for name in refs['coarse']}
        provenance[level] = dict(summary=summary, history_sha256=sha(path))
    results = {level + '_source': compare(refs[level], native[level], .01)
               for level in ['coarse', 'fine']}
    for name, a, b in [('joint', 'coarse', 'fine'),
                       ('structural', 'coarse', 'structural_fine'),
                       ('gas', 'structural_fine', 'fine')]:
        results['native_' + name + '_refinement'] = compare(native[a], native[b], .001)
    return dict(case=CASE, end_ms=.1, comparisons=results, native_provenance=provenance,
                full_case_qualified=False, physical_work_certified=False,
                limitation='Diagnostic prefix; fullEND40 and independent multirate work remain required.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--reference-root', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root, args.reference_root)
    (args.root / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    for name, comparison in result['comparisons'].items():
        print(name, comparison['passed_histories'], max(comparison['budgets'].values()))


if __name__ == '__main__':
    main()
