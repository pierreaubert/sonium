#!/usr/bin/env python3
"""Summarize observed B0 rows, retaining accuracy failures and missing metrics."""
import hashlib
import json
from pathlib import Path
import statistics
HERE=Path(__file__).resolve().parent
rows=[]
for run in sorted(HERE.glob('b0-*-runs.json')):
    manifest=json.loads(run.read_text())
    for attempt in manifest['rows']:
        row={'manifest':run.name,'commit':manifest['commit'],'harness_sha256':manifest['harness_sha256'],'attempt':attempt}
        if 'artifact' not in attempt:
            row['decision']='incomplete_or_failed';rows.append(row);continue
        p=HERE/attempt['artifact'];x=json.loads(p.read_text());row.update({k:x[k] for k in ['geometry','geometry_hash','N','kD','kh_summary','physical_mesh_admitted']})
        row['artifact_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
        for method in ['hmatrix','mlfmm']:
            m=x[method];errors=m['errors']
            error=max(v['relative_error'] for v in errors) if errors is not None else None
            row[method]={'operator_error':error,'accuracy_pass':error<=x['operator_error_target'] if error is not None else None,
                'setup_ms':m['setup_ms'],'apply_ms':statistics.median(v for r in m['apply_ms_rounds'] for v in r)}
            row[method].update({k:m.get(k) for k in ['bytes','low_rank_blocks','rank_summary','near_entries','near_fraction','far_translations']})
        d=x['dense'];row['tbem']={'setup_ms':d['setup_ms'],'apply_ms':statistics.median(v for r in d['apply_ms_rounds'] for v in r) if d['apply_ms_rounds'] else None,'bytes':d['bytes']}
        costs={}
        for count in [1,10,100]:
            candidates={k:v['setup_ms']+count*v['apply_ms'] for k,v in row.items() if k in ['tbem','hmatrix','mlfmm'] and v['setup_ms'] is not None and (k=='tbem' or v['accuracy_pass'])}
            costs[str(count)]={'totals_ms':candidates,'lowest_observed':min(candidates,key=candidates.get) if candidates else None}
        row['setup_plus_apply_model']=costs
        row['decision']='characterization_only_no_default_change'
        row['independent_residual_scope']='production TBEM operator probes; no physical solve residual/field certification'
        row['field_error']=None;row['field_error_reason']='separate B4/B6/B7 solve and field studies'
        rows.append(row)
report={'schema':'sonium.cuda2-bem.baseline-summary/v1','base_commit':'7a80679a16636456cf659d0c49727a3fc6ced509','temporary_root':'/home/pierre/tmp/cuda2-bem','rows':rows,
'accuracy_contract':{'operator_target':1e-3,'represented_residual_target':1e-8,'independent_residual_target':1e-3,'field_target':1e-2,'reference':'Current production TBEM; B1 independently studies quadrature, B4/B6/B7 physical observables'},
'limitations':['Model counts operator applications, not Krylov iterations or complete solves.','Setup is one observed trial, no confidence-certified setup break-even.','Apply distributions are three rounds x10; no baseline/candidate implementation promotion from these characterization rows.','Physical mesh heuristic is necessary admission only, not physical-error proof.','Compressed-only capacity rows have no full dense independent action error.','Host peak, hardware memory traffic, occupancy and spills are not fabricated.']}
(HERE/'baseline.json').write_text(json.dumps(report,indent=2)+'\n')
lines=['# CUDA2 BEM baseline measurements','','Frozen base `7a80679`; see `capabilities.md` for entry-point limits and `algorithm-audit.md` for algorithm interpretation.','', 'The harness compares production operators on identical geometry, formulation and six deterministic probes. Direct TBEM is a compression reference, not a claim of independently converged quadrature. Physical solve/field studies remain separate.','','| Backend/fixture | N | kD | Hmatrix max error | MLFMM max error | MLFMM far / near fraction |','|---|---:|---:|---:|---:|---:|']
for r in rows:
 if 'N' not in r:continue
 def fmt(x):return 'not measured' if x is None else f'{x:.3g}'
 lines.append(f"|{r['manifest'][3:-10]}/{r['geometry']}|{r['N']}|{r['kD']:g}|{fmt(r['hmatrix']['operator_error'])}|{fmt(r['mlfmm']['operator_error'])}|{r['mlfmm']['far_translations']} / {fmt(r['mlfmm']['near_fraction'])}|")
lines+=['','Run `python3 perf/cuda2-bem/b0_summarize.py` after corpus completion. Every attempt, timeout and failure remains in its run manifest. Raw samples and exact fixture/harness/binary hashes are preserved. Lowest observed setup+apply cost is diagnostic only; it does not change Auto or imply whole-solve superiority.','','Reproduce: source `perf/cuda2-bem/env.sh`, build `cargo build -p sonium-bem --example cuda2_bem_baseline --features cuda --release --offline`, then run `python3 perf/cuda2-bem/b0_run.py --binary target/release/examples/cuda2_bem_baseline --heavy` (add `--cuda` for native checks/timing, run on an idle GPU). CPU/GPU cooperative home locks and fixed4-thread affinity8-11 are implemented by the runner.','','Initial harness bug: directly reusing MLFMM leaf near lists omitted Hmatrix self interactions. Failed `b0-smoke*.json` attempts are retained; the final harness mirrors the exact public Hmatrix Octree32/depth8/interaction1.2 producer. Those failed adapter rows are excluded from selection.']
(HERE/'baseline.md').write_text('\n'.join(lines)+'\n')
print(len(rows),'observed attempts summarized')
