"""Retain unchanged original TYPE7 processed initial topology and controls."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from audit_auto_selection_runtime import canonical, PIN, REFERENCE, STARTER, ENGINE, STARTER_EXE, CONVERTER_EXE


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
        raise ValueError('Contact observer changed the original source trajectory or identity')
    trace = next((root/'scratch').rglob('miniqa_auto_contact.txt'))
    rows = [[float(v) for v in line.split()] for line in trace.read_text().splitlines()]
    if not all(all(map(math.isfinite, row)) for row in rows):
        raise ValueError('Nonfinite contact topology observation')
    global_rows = [r for r in rows if r[0] == 0]
    secondary = [r for r in rows if r[0] == 1]
    main = [r for r in rows if r[0] == 2]
    if (len(rows) != 707 or len(global_rows) != 1 or len(global_rows[0]) != 26
            or len(secondary) != 384 or len(main) != 322
            or not all(len(r) == 9 and r[:4] == [1., 0., 5., 0.]
                       and r[-2:] == [245699.99999999997, .585] for r in secondary)
            or not all(len(r) == 11 and r[:4] == [2., 0., 5., 0.]
                       and r[-2:] == [245699.99999999997, .585] for r in main)
            or global_rows[0][4:15] != [384., 322., 1., -6., 4., 0., 0., 0., 0., 0., 0.]
            or len({int(r[6]) for r in secondary}) != 384
            or len({tuple(r[5:9]) for r in main}) != 322):
        raise ValueError('Changed original processed contact topology or controls')
    energies = {k: v['values'] for k, v in doc['channels'].items() if 'CONTACT ENERGY' in k}
    if len(energies) != 4 or any(v != 0. for values in energies.values() for v in values):
        raise ValueError('Changed original contact-energy trajectory')
    fixture = dict(
        case=doc['case'], commit=PIN, full_case_qualified=False, physical_work_certified=False,
        source_history_values_unchanged=26400, controls=global_rows[0],
        secondary=[dict(id=int(r[6]), stiffness=r[7], gap=r[8]) for r in secondary],
        main=[dict(nodes=list(map(int, r[5:9])), stiffness=r[9], gap=r[10]) for r in main],
        source_prepare=json.loads((root/'prepare/prepare.json').read_text()),
        source_trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(), source_engine_sha256=exe,
        source_contact_energy_ranges={k: [min(v), max(v)] for k, v in energies.items()}, force_control_count=0,
        limitation='No I7FOR3 controls observed at selected force epochs. This is processed initial topology evidence, not proof of absence of active contact at every epoch or a complete native contact implementation.')
    output.write_bytes(gzip.compress(json.dumps(fixture, separators=(',', ':')).encode(), mtime=0))
    print(json.dumps(dict(secondary_nodes=384, main_faces=322, preserved_source_values=26400,
                         all_initial_half_gaps=.585, all_initial_stiffness=245699.99999999997,
                         force_controls=0, source_contact_energy_ranges=fixture['source_contact_energy_ranges'],
                         full_case_qualified=False, physical_work_certified=False), indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    audit(a.root, a.output)
