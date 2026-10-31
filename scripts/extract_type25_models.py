#!/usr/bin/env python3
"""Retain original TYPE25 meshes and constraints; no native parity is asserted."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from extract_onefile_crash import cards

PINS = {
    'hexa8': ('6acdc0be3b1c0f033952b6d29b47102ad43a617bf86b6f420b2387ca3a158335',
              '9611033b0902b8bbc678a2ee21c119681260d2c2aa57a72fd274de807edc99b2'),
    'tetra4': ('d2483e05ab18c3be1010f116967c126338258ddd9e8212a09ddd76d785aa65e0',
               'b1407bd76e5c9996d15526badb53d2f88a284e7e318458236b6f5efb163e81fc'),
}


def signed_tet_volume(points):
    a, b, c = [[p[d] - points[0][d] for d in range(3)] for p in points[1:]]
    return sum(a[d] * (b[(d+1) % 3] * c[(d+2) % 3] - b[(d+2) % 3] * c[(d+1) % 3])
               for d in range(3)) / 6.


def extract(root, kind):
    paths = [root / kind / 'data' / f'model_00_{n:04}.rad' for n in (0, 1)]
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    if tuple(hashes) != PINS[kind]:
        raise ValueError('original TYPE25 deck identity mismatch')
    data, engine = [cards(p) for p in paths]
    nodes = {}
    for row in data['/NODE']:
        fields = row.split()
        n = int(fields[0])
        if len(fields) != 4 or n in nodes:
            raise ValueError('invalid node record')
        nodes[n] = list(map(float, fields[1:]))
    if len(nodes) != 409 or not all(math.isfinite(v) for p in nodes.values() for v in p):
        raise ValueError('invalid original node scope')
    solid_card, width, expected = ('BRICK', 8, 120) if kind == 'hexa8' else ('TETRA4', 4, 720)
    elements = []
    ids = set()
    for part in (1, 2, 3, 5):
        card = 'SHELL' if part == 5 else solid_card
        for row in data[f'/{card}/{part}']:
            values = list(map(int, row.split()))
            n = 4 if part == 5 else width
            if len(values) != n + 1 or len(set(values[1:])) != n or (card, values[0]) in ids:
                raise ValueError('invalid element connectivity')
            if not set(values[1:]) <= nodes.keys():
                raise ValueError('missing connected node')
            ids.add((card, values[0]))
            elements.append(dict(id=values[0], part=part, kind=card, nodes=values[1:]))
    solids = [e for e in elements if e['part'] != 5]
    shells = [e for e in elements if e['part'] == 5]
    if len(solids) != expected or len(shells) != 180:
        raise ValueError('original element scope changed')
    if width == 4:
        for element in solids:
            original = element['nodes']
            signed = signed_tet_volume([nodes[n] for n in original])
            if not math.isfinite(signed) or signed == 0.:
                raise ValueError('degenerate original tetrahedron')
            element['source_signed_volume'] = signed
            element['volume'] = abs(signed)
            # Preserve source connectivity; the separate local permutation
            # gives native positive-Jacobian kernels the same physical tetrahedron.
            element['positive_orientation_nodes'] = ([original[i] for i in (0, 2, 1, 3)]
                                                       if signed < 0. else original.copy())
            if signed_tet_volume([nodes[n] for n in element['positive_orientation_nodes']]) <= 0.:
                raise ValueError('tetrahedron orientation conversion failed')
        if not math.isclose(sum(e['volume'] for e in solids), 15000., rel_tol=1e-12):
            raise ValueError('original tetrahedral volume changed')
    groups = {int(k.rsplit('/', 1)[1]): sorted({int(v) for row in rows[1:] for v in row.split()})
              for k, rows in data.items() if k.startswith('/GRNOD/NODE/')}
    groups[19] = sorted({n for e in shells for n in e['nodes']})
    solid_nodes = {n for e in solids for n in e['nodes']}
    slaves = set(groups[18])
    if not slaves <= solid_nodes or groups[4] != [170] or groups[7] != [170]:
        raise ValueError('original rigid/imposed groups changed')
    if solid_nodes & set(groups[19]):
        raise ValueError('unexpected shared obstacle nodes')
    if data['/BCS/2'][1].split() != ['111', '111', '0', '19']:
        raise ValueError('obstacle is not fully constrained')
    run = next(v for k, v in engine.items() if k.startswith('/RUN/'))
    end = float(run[0])
    if end != 5.:
        raise ValueError('original duration changed')
    face_slots = ([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
                   (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)] if width == 8
                  else [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)])
    faces = [(e['id'], [e.get('positive_orientation_nodes', e['nodes'])[i] for i in slots])
             for e in solids for slots in face_slots]
    counts = Counter(tuple(sorted(face)) for _, face in faces)
    if max(counts.values()) > 2:
        raise ValueError('nonmanifold original volume mesh')
    boundary = [dict(element=e, nodes=f) for e, f in faces if counts[tuple(sorted(f))] == 1]
    return dict(case=f'INTERF/INT_25/{kind}', verified=False, stage='original model extraction only',
                deck_sha256=dict(zip(['starter', 'engine'], hashes)), end=end,
                nodes=nodes, elements=elements, node_groups=groups,
                initial_solid_boundary=boundary,
                independent_solid_translation_dofs=3 * len(solid_nodes - slaves),
                prescribed_master=170, rigid_slave_nodes=sorted(slaves),
                unresolved=['solid constitutive/failure evolution', 'TYPE25 contact and exposed faces after deletion',
                            'full-duration native/external convergence', 'independent physical-work balance'],
                cards={k: v for k, v in data.items() if not k.startswith(('/NODE', '/BRICK/', '/TETRA4/', '/SHELL/'))})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('vendor_type25', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    for kind in PINS:
        model = extract(args.vendor_type25, kind)
        output = args.destination / kind / 'model.json'
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(model, indent=2, allow_nan=False) + '\n')
        print(kind, len(model['nodes']), len(model['elements']), model['independent_solid_translation_dofs'])
