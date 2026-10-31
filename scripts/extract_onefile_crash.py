#!/usr/bin/env python3
"""Extract the complete onefile_rad model; this does not establish native parity."""
import argparse
import json
import math
from pathlib import Path

from extract_crash_box import sha


def cards(path):
    """Preserve fixed-width numeric rows, including leading blank fields."""
    result = {}
    active = None
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        if line.startswith('/'):
            active = line.strip()
            if active in result:
                raise ValueError(f'duplicate card {active}')
            result[active] = []
        elif active is not None:
            result[active].append(line)
        else:
            raise ValueError('data before first card')
    return result


def extract(deck, golden_path):
    golden = json.loads(golden_path.read_text())
    digest = sha(deck)
    if (digest != 'e06a0b1fbd3e0ed26b62ece4c08e142a3c30f7fda0612d30ce696bcd36c62e22'
            or golden['case'] != 'onefile_rad'
            or not golden['meta']['normal_termination']
            or any(golden['meta']['deck_sha256'][k] != digest for k in ['starter', 'engine'])):
        raise ValueError('original combined deck/reference identity mismatch')
    data = cards(deck)
    nodes = {}
    for line in data['/NODE']:
        fields = line.split()
        ident = int(fields[0])
        if len(fields) != 4 or ident in nodes:
            raise ValueError('invalid or duplicate node')
        nodes[ident] = list(map(float, fields[1:]))
    quads = []
    masses = dict.fromkeys(nodes, 0.)
    for part in [1, 2, 3]:
        density = float(data[f'/MAT/PLAS_JOHNS/{part}'][1].split()[0])
        thickness = float(data[f'/PROP/SHELL/{part}'][3].split()[2])
        for line in data[f'/SHELL/{part}']:
            row = list(map(int, line.split()))
            if len(row) != 5 or len(set(row[1:])) != 4:
                raise ValueError('invalid shell connectivity')
            points = [nodes[n] for n in row[1:]]
            a = [points[2][i] - points[0][i] for i in range(3)]
            b = [points[3][i] - points[1][i] for i in range(3)]
            cross = [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
            area = .5 * math.sqrt(sum(v*v for v in cross))
            if not math.isfinite(area) or area <= 0.:
                raise ValueError('invalid original shell area')
            for node in row[1:]:
                masses[node] += density * thickness * area / 4.
            quads.append(dict(id=row[0], part=part, nodes=row[1:], area=area))
    if len(nodes) != 851 or len(quads) != 768 or len({q['id'] for q in quads}) != 768:
        raise ValueError('original spatial scope changed')
    groups = {}
    for key, rows in data.items():
        if key.startswith('/GRNOD/NODE/'):
            members = {int(v) for row in rows[1:] for v in row.split()}
            if not members <= nodes.keys():
                raise ValueError('missing group node')
            groups[int(key.rsplit('/', 1)[1])] = members
    groups[5] = set().union(*(groups[int(v)] for row in data['/GRNOD/GRNOD/5'][1:] for v in row.split()))
    parts = {int(v) for row in data['/GRNOD/PART/6'][1:] for v in row.split()}
    groups[6] = {n for q in quads if q['part'] in parts for n in q['nodes']}
    walls = []
    for key, rows in data.items():
        if not key.startswith('/RWALL/'):
            continue
        kind, ident = key.split('/')[2:]
        # Empty node_ID occupies its own ten-column slot. Splitting the row
        # would incorrectly interpret PLANE's Slide=2 as a moving node ID.
        node, slide, group, excluded = [int(rows[1][i:i+10].strip() or '0') for i in range(0, 40, 10)]
        search, friction, diameter, force_scale = [float(rows[2][i:i+20].strip() or '0') for i in range(0, 80, 20)]
        if node and node not in nodes:
            raise ValueError('missing moving wall node')
        geometry_start = 4 if node else 3
        geometry = [list(map(float, row.split())) for row in rows[geometry_start:]]
        motion = list(map(float, rows[3].split())) if node else [0., 0., 0., 0.]
        walls.append(dict(id=int(ident), kind=kind, node=node, slide=slide,
                          included_group=group, excluded_group=excluded,
                          search_distance=search, friction=friction,
                          diameter=diameter, force_scale=force_scale,
                          mass=motion[0], initial_velocity=motion[1:4],
                          geometry_points=geometry))
    fixed_dofs = set()
    for key, rows in data.items():
        if key.startswith('/BCS/'):
            translation, rotation, skew, group = rows[1].split()
            if skew != '0' or len(translation+rotation) != 6:
                raise ValueError('unsupported original boundary coordinate frame')
            for node in groups[int(group)]:
                fixed_dofs.update((node, dof) for dof, flag in enumerate(translation+rotation) if flag == '1')
    wall = list(map(float, data['/RWALL/PARAL/850'][3].split()))
    wall_mass, velocity = wall[0], wall[1:4]
    total_mass = sum(masses.values()) + wall_mass
    initial_ke = .5 * wall_mass * sum(v*v for v in velocity)
    # Reference TH has seven significant digits. These are reconstruction
    # checks against that rounding precision, not dynamic parity tolerances.
    for name, value in [('MASS', total_mass), ('KINETIC ENERGY', initial_ke)]:
        reference = golden['channels'][name]['values'][0]
        if abs(value-reference) > max(abs(reference)*1e-7, 1e-8):
            raise ValueError(f'original initial {name} mismatch')
    channels = sorted(set(golden['channels']) - {'TIME STEP'})
    if len(channels) != 111 or data['/RUN/CRA2AV4/1'] != ['20.0']:
        raise ValueError('original time/history scope changed')
    return dict(schema='sonium-onefile-crash-extraction-v1', verified=False,
                scope='Complete original cards and mesh; no native dynamics or parity claim.',
                source='OpenCourant qa-tests/miniqa/onefile_rad/data/CRA2AV4_0000.rad',
                model_copyright='Copyright (C) 2026 SISW Siemens Industry Software Inc.',
                model_license='CC BY-NC 4.0 https://creativecommons.org/licenses/by-nc/4.0/legalcode',
                deck_sha256=digest, golden_sha256=sha(golden_path),
                engine_commit=golden['meta']['engine_commit'],
                units=['g', 'mm', 'ms'], end=20., nodes=nodes, quads=quads,
                node_groups={k: sorted(v) for k, v in groups.items()},
                walls=walls, fixed_dofs=sorted(fixed_dofs),
                shell_nodal_mass=masses, shell_mass=sum(masses.values()),
                total_mass=total_mass, initial_kinetic_energy=initial_ke,
                cards=data, original_physical_channels=channels)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('deck', type=Path)
    parser.add_argument('golden', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    model = extract(args.deck, args.golden)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(model, indent=2) + '\n')
    print(f"Extracted {len(model['nodes'])} nodes, {len(model['quads'])} shells; native parity pending")
