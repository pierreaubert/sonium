"""Locate fixed-node contact residuals from reaction-impulse increments; not parity."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('reactions', type=Path)
p.add_argument('replays', type=Path)
p.add_argument('output', type=Path)
a = p.parse_args()
results = {}
for name in ['coarse', 'fine']:
    source = a.reactions / name / 'reference.json'
    replay = a.replays / f'replay-{name}.jsonl'
    reference = json.loads(source.read_text())
    dt = reference['meta']['dt']
    samples = reference['samples']
    rows = {round(row['time'] / dt): row for row in map(json.loads, replay.read_text().splitlines())}
    residuals = []
    for index, sample in enumerate(samples[1:], 1):
        row = rows.get(round(sample['time'] / dt))
        if row is None:
            continue
        force = [0., 0., 0.]
        for owner in row['owners']:
            contributions = list(zip(owner['main_nodes'], owner['main_force']))
            contributions.append((owner['secondary'], owner['secondary_force']))
            for node, vector in contributions:
                if node == 687:
                    force = [x + y for x, y in zip(force, vector)]
        impulse = sample['nodes']['687']
        previous = samples[index - 1]['nodes']['687']
        assert abs(sample['time'] - samples[index - 1]['time'] - dt) < 1e-12
        residual = [force[d] + (impulse[key] - previous[key]) / dt
                    for d, key in enumerate(['REACX', 'REACY', 'REACZ'])]
        residuals.append(dict(time=sample['time'], native_contact_force=force,
                              native_minus_external=residual))
    results[name] = dict(
        reference_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        replay_sha256=hashlib.sha256(replay.read_bytes()).hexdigest(),
        first_above_1e_7=next(row for row in residuals if max(map(abs, row['native_minus_external'])) > 1e-7),
        residuals=residuals)
    window = dict(meta=reference['meta'], samples=[s for s in samples if .1059 <= s['time'] <= .1081])
    a.output.with_name(a.output.stem + f'_{name}_window.json.gz').write_bytes(
        gzip.compress(json.dumps(window).encode(), mtime=0))
a.output.write_text(json.dumps(dict(verified=False, secondary=687,
    convention='external contact force = -increment(REAC)/dt for fixed node',
    results=results), indent=2) + '\n')
for name, result in results.items():
    print(name, result['first_above_1e_7'])
