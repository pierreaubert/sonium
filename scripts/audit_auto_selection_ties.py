"""Retain unchanged original TYPE2 kinematic force/mass transfer observations."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from audit_auto_selection_runtime import canonical, PIN, REFERENCE, STARTER, ENGINE, STARTER_EXE, CONVERTER_EXE
from audit_auto_selection_material import CYCLES


def controls(rows):
    records = {}
    for r in rows:
        if not all(map(math.isfinite, r)) or len(r) < 15 or any(int(v) != v for v in r[:15]):
            raise ValueError('Invalid original tie observation')
        tag, cycle, base, slot = map(int, r[:4])
        if (tag not in [0, 1] or len(r) != [83, 67][tag]
                or cycle not in CYCLES or base not in [0, 7] or slot not in range(1, 8)
                or r[9:15] != [7., 16., 4., 10., 1., 0.]):
            raise ValueError('Changed original TYPE2 kinematic branch')
        key = cycle, base, slot, tag
        if key in records:
            raise ValueError('Duplicate original tie record')
        records[key] = r
    if len(records) != 252:
        raise ValueError('Incomplete original14-secondary tie scope')
    result = []
    for cycle in CYCLES:
        for base in [0, 7]:
            for slot in range(1, 8):
                a, b = [records[cycle, base, slot, tag] for tag in [0, 1]]
                if a[1:15] != b[1:15] or a[80] != 1. or b[15:20] != [0., 0., 1e-20, 1e-20, 0.]:
                    raise ValueError('Changed original active tie transfer/zero added mass')
                nodes = []
                for i in range(5):
                    x, mass = 15 + 9*i, 60 + 4*i
                    nodes.append(dict(position=a[x:x+3], force=a[x+3:x+6], moment=a[x+6:x+9],
                                      mass=a[mass], inertia=a[mass+1], stiffness=a[mass+2:mass+4]))
                main = []
                for j in range(4):
                    values = b[27+10*j:37+10*j]
                    if values[5:8] != [0., 0., 0.] or values[9] != 0. or nodes[j+1]['inertia'] <= 0.:
                        raise ValueError('Original rotational inertia transfer changed')
                    main.append(dict(force=values[:3], mass=values[3], stiffness=values[4], inertia=values[8]))
                result.append(dict(cycle=cycle, base=base, slot=slot, source_node_indices=list(map(int, a[4:9])),
                                   secondary=nodes[0], main=nodes[1:], matrix=b[20:27], expected=main))
    return result


def audit(root, output):
    doc = json.loads((root/'output/miniqa/AMS/auto_element_selection.json').read_text())
    original = json.loads(gzip.decompress(REFERENCE.read_bytes()))
    meta = doc['meta']
    exe = hashlib.sha256((root/'exec/engine_linux64_gf').read_bytes()).hexdigest()
    if (doc['case'] != 'AMS/auto_element_selection' or not meta['normal_termination']
            or meta['engine_commit'] != PIN or meta['threads'] != 1 or meta['np'] != 1
            or meta['deck_sha256'] != dict(starter=STARTER, engine=ENGINE)
            or meta['exe_sha256'] != dict(starter=STARTER_EXE, engine=exe, th_to_csv=CONVERTER_EXE)
            or canonical(doc) != canonical(original) or doc['time'] != original['time']):
        raise ValueError('Tie observer changed original physical history or identity')
    path = next((root/'scratch').rglob('miniqa_auto_ties.txt'))
    rows = [[float(v) for v in line.split()] for line in path.read_text().splitlines()]
    result = controls(rows)
    fixture = dict(case=doc['case'], commit=PIN, full_case_qualified=False, physical_work_certified=False,
                   source_history_values_unchanged=26400, controls=result,
                   source_trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), source_engine_sha256=exe,
                   source_prepare=json.loads((root/'prepare/prepare.json').read_text()),
                   scope='Actual I2FOR28P_CIN:14 secondary nodes at9 force epochs. Force/mass transfer controls only; complete kinematic projection and coupled evolution remain separate.')
    output.write_bytes(gzip.compress(json.dumps(fixture, separators=(',', ':')).encode(), mtime=0))
    print(json.dumps(dict(controls=len(result), preserved_source_values=26400,
                          all_original_tie_transfers_use_rotational_inertia=True, added_mass=0.), indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    audit(a.root, a.output)
