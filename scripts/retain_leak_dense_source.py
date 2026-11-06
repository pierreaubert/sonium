"""Retain original adaptive LEAK sources while preserving every earlier saved value."""
import argparse
import gzip
import json
from pathlib import Path
import re

from decode_oc_time_precision import decode, verified_reference, sha
from diagnose_leak_capped_histories import EXES
from diagnose_leak_source import STARTERS, REFERENCE_STATE, QADIAGS
from diagnose_qbat_transient import series
from probe_leak_nodal_startup import PIN
from probe_opencourant_qbat_velocity import constant_provenance
from retain_idel_dense_source import unchanged_samples

DIRECTORY = Path('crates/sonium-qa/goldens/miniqa-refined/LOIS/LEAK_MAT')
ORIGINAL_ENGINE = '9208e304397ff47d6265c6ef320036f3851a6b58f48e7d45abe84799f6753bb0'


def engine(original, current):
    expected, count = re.subn(r'(?m)^/TFILE\s*\n[^\n]+', '/TFILE\n1e-9', original)
    if count != 1 or current != expected:
        raise ValueError('Only original source observation density may change')


def retain(root, destination):
    jobs = []
    for law, case, folder, samples in [('law19', 'run2_LAW19_quads', 'run2_LAW19_quads', 3816),
                                       ('law58', 'run2_LAW58_quads', 'law58', 3331)]:
        case = 'LOIS/LEAK_MAT/' + case
        run = root/law
        physical = Path('crates/sonium-qa/decks/leak_mat_original')/folder
        job = json.loads((run/'job.json').read_text())
        if (job['case'] != case or job['end'] != 40. or job['output_interval'] != 1e-9
                or job['physical_histories'] != 36 or job['source_revision'] != PIN
                or job['original_starter_sha256'] != STARTERS[case]
                or job['original_engine_sha256'] != ORIGINAL_ENGINE
                or (run/'exit-status').read_text().strip() != '0'
                or 'SUCCESS: qa-oc-harvest' not in (run/'output.log').read_text()):
            raise ValueError('Complete dense original adaptive source required')
        candidates = list((run/'scratch').iterdir())
        if len(candidates) != 1:
            raise ValueError('Unambiguous executed source scratch required')
        work = candidates[0]
        if (sha(physical/'RBPLI_0001.rad') != ORIGINAL_ENGINE
                or sha(work/'RBPLI_0000.rad') != STARTERS[case]
                or sha(work/'REFSTA_file') != REFERENCE_STATE
                or sha(physical/'qadiags.inc') != QADIAGS
                or any(sha(work/name) != digest for name, digest in job['input_sha256'].items())):
            raise ValueError('Executed original physical input identities changed')
        constant_provenance((physical/'qadiags.inc').read_bytes(), (work/'qadiags.inc').read_bytes())
        engine((physical/'RBPLI_0001.rad').read_text(), (work/'RBPLI_0001.rad').read_text())
        for name, digest in EXES.items():
            if sha(root/'exec'/name) != digest:
                raise ValueError('Pinned original executable changed')
        legacy = run/'output/miniqa'/f'{case}.json'
        raw = json.loads(legacy.read_text())
        before_path = Path('crates/sonium-qa/goldens/miniqa')/f'{case}.json'
        before = json.loads(before_path.read_text())
        preserved = unchanged_samples(before, raw)
        history, converter = work/'RBPLIT01', root/'exec/th_to_csv_linux64_gf'
        precision = run/'time_precision'
        if not precision.exists():
            decode(history, history.with_name(history.name+'.csv'), legacy, converter, precision)
        doc = verified_reference(precision, legacy, history, converter)
        meta = doc['meta']
        if (doc['case'] != case or not meta['normal_termination'] or meta['engine_commit'] != PIN
                or meta['threads'] != 1 or meta['np'] != 1 or meta['decimation'] is not None
                or meta['deck_sha256'] != dict(starter=STARTERS[case], engine=sha(work/'RBPLI_0001.rad'))
                or meta['exe_sha256'] != {role: EXES[name] for role, name in
                    [('engine', 'engine_linux64_gf'), ('starter', 'starter_linux64_gf'), ('th_to_csv', 'th_to_csv_linux64_gf')]}
                or len(doc['channels']) != 37 or len(doc['time']) != samples
                or doc['time'][0] != 0. or not 39.98 < doc['time'][-1] <= 40. or preserved != 2960):
            raise ValueError('Incomplete original physical histories or changed source identity')
        for value in doc['channels'].values():
            series(doc['time'], value['values'])
        artifact = destination/f'{law}_original_dense_v1.json.gz'
        payload = gzip.compress(json.dumps(doc, separators=(',', ':'), allow_nan=False).encode(), mtime=0)
        if artifact.exists() and artifact.read_bytes() != payload:
            raise ValueError('Refusing to replace different original dense evidence')
        artifact.write_bytes(payload)
        job.update(complete=True, normal_exit=0, samples=samples, reference_artifact=str(artifact),
                   reference_artifact_sha256=sha(artifact), original_reference_sha256=sha(before_path),
                   earlier_saved_values_unchanged=preserved, time_precision_root=str(precision),
                   audited_executable_sha256=EXES)
        (run/'job.json').write_text(json.dumps(job, indent=2)+'\n')
        jobs.append(job)
    proof = dict(jobs=jobs, commit=PIN, full_case_qualified=False, physical_work_certified=False,
                 source_response_drives_motion=False, earlier_saved_values_unchanged=5920,
                 scope='Both complete original adaptive END40 cases;only output density changed. '
                       'All80x37 earlier saved values per case preserved exactly. Binary timestamp formatting '
                       'precision restored without modifying any channel value. Native qualification remains separate.')
    (destination/'original_dense_validation_v1.json').write_text(json.dumps(proof, indent=2)+'\n')
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('destination', type=Path, nargs='?', default=DIRECTORY)
    args = parser.parse_args()
    print(retain(args.root, args.destination)['earlier_saved_values_unchanged'], 'original values retained')
