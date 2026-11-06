"""Retain pinned physical LAW58 mesh inputs and a separate initial-energy observation."""
import argparse
import hashlib
import json
from pathlib import Path

from probe_opencourant_fabric58 import source
from probe_opencourant_fabric_reference import COMMIT


def retain(vendor, baseline, output):
    case = 'LOIS/LEAK_MAT/run2_LAW58_quads'
    prefix = 'qa-tests/miniqa/' + case + '/data/'
    deck = source(vendor, prefix + 'RBPLI_0000.rad')
    reference = source(vendor, prefix + 'REFSTA_file')
    nodes, quads, triangles = {}, [], []
    card = ''
    for line in deck.decode(errors='replace').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('/'):
            card = line
        elif card == '/NODE':
            values = line.split()
            nodes[int(values[0])] = list(map(float, values[1:4]))
        elif card.startswith(('/SHELL/', '/SH3N/')):
            values = list(map(int, line.split()))
            target, count = (quads, 4) if card.startswith('/SHELL/') else (triangles, 3)
            target.append(dict(element=values[0], nodes=values[1:count+1]))
    references = {int(v[0]): list(map(float, v[1:4]))
                  for v in map(str.split, reference.decode().splitlines())}
    if (len(nodes), len(references), len(quads), len(triangles)) != (602, 602, 588, 24):
        raise ValueError('Original LAW58 physical topology changed')
    original = json.loads(baseline.read_text())
    meta = original['meta']
    starter = hashlib.sha256(deck).hexdigest()
    if original.get('case') != case or meta.get('normal_termination') is not True \
            or meta.get('engine_commit') != COMMIT or meta.get('deck_sha256', {}).get('starter') != starter \
            or meta.get('exe_sha256', {}).get('engine') != '9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df' \
            or original['time'][0] != 0.:
        raise ValueError('Original startup energy observation lacks pinned physical provenance')
    document = dict(commit=COMMIT, deck_sha256=starter,
                    reference_sha256=hashlib.sha256(reference).hexdigest(),
                    scope='Physical original LAW58 mesh/reference inputs. Expected energy is an '
                    'observation from the unmodified original engine and is used only after '
                    'independent native reconstruction. Characteristic lengths and every material '
                    'reference state are computed from geometry.', nodes=nodes, reference_nodes=references,
                    quads=quads, triangles=triangles,
                    initial_reported_internal_energy=original['channels']['INTERNAL ENERGY']['values'][0],
                    startup_reference_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, separators=(',', ':'), allow_nan=False)+'\n')
    print('Retained pinned602-node/612-shell physical inputs;no trajectory or qualification claim')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['vendor', 'baseline', 'output']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    retain(args.vendor.resolve(), args.baseline.resolve(), args.output.resolve())
