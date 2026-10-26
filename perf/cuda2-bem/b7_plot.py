#!/usr/bin/env python3
"""Plot only physically qualified, controlled whole-query comparisons."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
read = lambda name: json.loads((HERE / name).read_text())
legacy = read('b5-physical-summary.json')
packed = next(c for c in read('b5-results.json')['performance_cases'] if c['artifact'] == 'b5-packed-workflow.json')
assert legacy['timing_valid'] and packed['timing_valid']
rows = []
for name, source in [('Four sources: legacy scalar → packed block', legacy),
                     ('Four sources: packed scalar → packed block', packed)]:
    item = source['comparison']
    lo, hi = item['bootstrap95_speedup']
    rows.append({'label': name, 'ratio': 1 / item['speedup'], 'lo': 1 / hi, 'hi': 1 / lo})
workflows = read('b6-workflow-summary.json')['cases']
for geometry, mode, label in [
    ('sphere', 'far', '4096 sphere far receivers: native7 → prepared'),
    ('enclosure', 'far', '4096 enclosure far receivers: native7 → prepared'),
    ('sphere', 'mixed', '4096 sphere near/far receivers: CPU cache → prepared'),
]:
    item = next(c for c in workflows if c['geometry'] == geometry and c['mode'] == mode
                and c['artifact'].endswith('4096-trace960.json'))
    assert item['timing_guard_passed'] and item['complete_accuracy_qualified_30_pairs']
    values = item['total_ms']
    lo, hi = values['paired_bootstrap95_ratio']
    rows.append({'label': label, 'ratio': values['candidate_over_baseline'], 'lo': lo, 'hi': hi})

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none'})
fig, ax = plt.subplots(figsize=(11.5, 4.4))
for index, row in enumerate(rows):
    color = '#196b4a' if row['hi'] < .9 else '#a33232'
    ax.errorbar(row['ratio'], index, xerr=[[row['ratio'] - row['lo']], [row['hi'] - row['ratio']]],
                fmt='o', color=color, capsize=4, markersize=6)
    ax.annotate(f"{row['ratio']:.4f}×", (row['ratio'], index),
                xytext=(-8 if row['ratio'] > 2 else 8, -4),
                ha='right' if row['ratio'] > 2 else 'left',
                textcoords='offset points', color=color)
ax.set_xscale('log')
ax.set_xlim(.02, 3.5)
ax.set_yticks(range(len(rows)), [r['label'] for r in rows])
ax.invert_yaxis()
ax.axvline(1, color='#555555', linewidth=1, label='Equal query time')
ax.axvline(.9, color='#777777', linewidth=1, linestyle='--', label='10% reduction threshold')
ax.set_xticks([.03, .1, .3, 1, 3], ['0.03', '0.1', '0.3', '1', '3'])
ax.set_xlabel('Candidate / baseline warm total time (log scale; lower is better)')
ax.grid(axis='x', alpha=.18)
ax.set_title('Matched-accuracy BEM workflows: gains and rejected regimes', loc='left', pad=15)
ax.legend(loc='upper left', bbox_to_anchor=(0, -0.25), ncol=2, frameon=False)
fig.text(.015, .018, 'Both arms pass the frozen 1% physical field target. 30 paired samples per comparison; bars show within-run 95% bootstrap intervals.\nDeclared query scopes include solve/certification/field/download; setup and JIT are separate. Legacy and packed scalar baselines are distinct.', fontsize=8)
fig.subplots_adjust(left=.44, right=.98, top=.84, bottom=.28)
for suffix in ['svg', 'png']:
    fig.savefig(HERE / f'workflow-comparisons.{suffix}', dpi=160)
inputs = ['b5-physical-summary.json', 'b5-results.json', 'b6-workflow-summary.json']
(HERE / 'workflow-comparisons.json').write_text(json.dumps({
    'scope': 'Physically qualified controlled warm-query comparisons only; not a universal dispatch or cold-start claim.',
    'inputs': {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in inputs},
    'matplotlib_version': matplotlib.__version__, 'rows': rows,
}, indent=2) + '\n')
print(f'{len(rows)} qualified comparisons plotted')
