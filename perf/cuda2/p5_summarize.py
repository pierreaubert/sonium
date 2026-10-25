#!/usr/bin/env python3
"""Summarize paired CUDA2 sparse application samples; never promote dispatch."""
import argparse
import json
import pathlib
import random
import statistics


def summarize(samples):
    rounds = {}
    for row in samples:
        if row['solve_ms'] <= 0:
            raise ValueError('nonpositive timing')
        pair = rounds.setdefault(row['round'], {}).setdefault(row['sample'], {})
        if row['candidate'] in pair:
            raise ValueError('duplicate timing')
        pair[row['candidate']] = row['solve_ms']
    if len(rounds) < 3 or any(len(pairs) < 10 for pairs in rounds.values()):
        raise ValueError('need >=3 rounds and >=10 paired samples per round')
    strata = []
    for pairs in rounds.values():
        if any(set(pair) != {False, True} for pair in pairs.values()):
            raise ValueError('unpaired sample')
        strata.append(list(pairs.values()))
    baseline = [pair[False] for stratum in strata for pair in stratum]
    candidate = [pair[True] for stratum in strata for pair in stratum]
    speedup = statistics.median(baseline) / statistics.median(candidate)
    rng = random.Random(0xC0DA25)
    boot = []
    for _ in range(5000):
        draw = [rng.choice(stratum) for stratum in strata for _ in stratum]
        boot.append(statistics.median(pair[False] for pair in draw) /
                    statistics.median(pair[True] for pair in draw))
    boot.sort()
    low, high = boot[125], boot[4874]
    return {'baseline_median_ms': statistics.median(baseline),
            'candidate_median_ms': statistics.median(candidate),
            'speedup': speedup, 'speedup_ci95': [low, high],
            'uncertainty': 'paired bootstrap stratified by interleaved round, 5000 draws, seed 0xC0DA25',
            'samples_per_variant': len(baseline),
            'decision': ('local_candidate_win_pending_application_gate' if speedup >= 1.1 and low > 1.0
                         else 'retain_existing_dispatch_no_demonstrated_threshold_win')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='+', type=pathlib.Path)
    args = parser.parse_args()
    rows = []
    for path in args.files:
        source = json.loads(path.read_text())
        for operation, key in [('residual_and_norm', 'residual_samples'), ('multi_rhs_apply', 'spmm_samples')]:
            result = summarize(source[key])
            result.update({key: source[key] for key in ['task_id', 'fixture_hash', 'family', 'n', 'nnz', 'nrhs', 'dtype', 'arithmetic_mode', 'setup_ms', 'packing_ms', 'refresh_ms']})
            result.update({'operation': operation, 'raw_samples': str(path),
                           'scope': 'resident application operation, not whole solver or application wall time',
                           'automatic_dispatch_promoted': False})
            rows.append(result)
    print(json.dumps({'schema': 'sonium.cuda2.p5/v1', 'rows': rows}, indent=2))


if __name__ == '__main__':
    main()
