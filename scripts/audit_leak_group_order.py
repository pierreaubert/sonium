"""Retain original LEAK group observations only after full-history equivalence."""
import argparse
import json
import math
from pathlib import Path
import subprocess

from audit_leak_nodal_startup import run_history
from decode_oc_time_precision import sha
from probe_leak_nodal_startup import PIN
from probe_opencourant_qbat_velocity import constant_provenance


def groups(rows):
    if len(rows) != 10 or any(len(row) != 11 or not all(map(math.isfinite, row)) for row in rows):
        raise ValueError('All ten complete finite group observations required')
    result = []
    used = set()
    for count, selected in [(6, rows[:6]), (4, rows[6:])]:
        for position, row in enumerate(selected, 1):
            if (row[0] != count or row[1] != position or row[6] in used
                    or any(v != int(v) for v in row[:10]) or row[10] <= 0.
                    or row[3] != row[5] or row[4] != 1):
                raise ValueError('Incomplete,duplicate or invalid original group identity')
            used.add(row[6])
            result.append(dict(kind='quad' if count == 6 else 'triangle',
                               position=position, group=int(row[6]), elements=int(row[5]),
                               material=int(row[7]), property=int(row[8]), cost=row[10]))
        if any(a[10] < b[10] for a, b in zip(selected, selected[1:])):
            raise ValueError('Completed source group costs must be nonincreasing')
    if used != set(range(1, 11)):
        raise ValueError('Full original group permutation required')
    return result


def retain(root, baseline, build, vendor, output):
    observed, work, run = run_history(root)
    original, _, prior = run_history(baseline)
    if observed['time'] != original['time'] or observed['channels'] != original['channels']:
        raise ValueError('Read-only group observer changed a full saved source history')
    proof = json.loads((root/'executable.json').read_text())
    source = build/proof['source']
    before = root/'observer/before.F'
    instrumented = root/'observer/instrumented.F'
    pinned = subprocess.check_output(['git', '-C', str(vendor), 'show', f'{PIN}:{proof["source"]}'])
    if (proof['commit'] != PIN or sha(source) != proof['before_sha256']
            or sha(before) != proof['before_sha256'] or sha(instrumented) != proof['observed_sha256']
            or sha(root/'exec/engine_linux64_gf') != proof['engine_sha256']
            or (root/'exit-status').read_text().strip() != '0'):
        raise ValueError('Observer/source executable identity changed or source not restored')
    constant_provenance(pinned, before.read_bytes())
    trace = work/'miniqa_group_order.txt'
    selected = groups([list(map(float, line.split())) for line in trace.read_text().splitlines()])
    paths = ['starter/source/spmd/domain_decomposition/initwg_tri.F',
             'starter/source/restart/ddsplit/w_tabmat_prop.F',
             'engine/source/system/sort_mid_pid.F',
             'engine/source/elements/sh3n/coque3n/c3updt3.F',
             'starter/source/elements/initia/spmd_msin.F']
    sources = []
    for path in paths:
        pinned = subprocess.check_output(['git', '-C', str(vendor), 'show', f'{PIN}:{path}'])
        current = (build/path).read_bytes()
        identity = constant_provenance(pinned, current)
        sources.append(dict(path=path, sha256=sha(build/path), compatibility=identity))
    doc = dict(commit=PIN, full_case_qualified=False, physical_work_certified=False,
               source_response_drives_motion=False, groups=selected,
               source_restored=True, observer=proof, sources=sources,
               trace_sha256=sha(trace), source_run=run, baseline_run=prior,
               unchanged_saved_values=len(original['channels'])*len(original['time']),
               scope='Original completeEND40 group observer preserves every saved source value. '
                     'Native order derives from connectivity and source cost rules,never from this trace. '
                     'Mass/inertia assembly is independently sorted by external IDs in SPMD_MSIN.')
    output.write_text(json.dumps(doc, indent=2)+'\n')
    return doc


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['root', 'baseline', 'build', 'vendor', 'output']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    doc = retain(args.root, args.baseline, args.build, args.vendor, args.output)
    print(doc['unchanged_saved_values'], 'saved values preserved;', len(doc['groups']), 'groups retained')
