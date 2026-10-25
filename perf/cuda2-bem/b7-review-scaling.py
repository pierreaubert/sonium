#!/usr/bin/env python3
"""Fit diagnostic fixed-kD, fixed-leaf CPU baseline slopes from hashed raw data."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
root=a.root.resolve();out=Path(__file__).resolve().parent
source=root/'perf/cuda2-bem/baseline.json';data=json.loads(source.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
groups={};excluded=[]
for row in data['rows']:
 if row.get('geometry')!='sphere' or row.get('manifest')!='b0-cpu-runs.json':continue
 rawpath=root/'perf/cuda2-bem'/row['attempt']['artifact']
 assert sha(rawpath)==row['artifact_sha256'],rawpath
 raw=json.loads(rawpath.read_text())
 assert raw['N']==row['N'] and raw['kD']==row['kD']
 for algorithm in ['tbem','hmatrix','mlfmm']:
  values=row.get(algorithm,{})
  if algorithm!='tbem' and not values.get('accuracy_pass',False):
   excluded.append({'artifact':rawpath.name,'algorithm':algorithm,'reason':'fails frozen action accuracy gate'});continue
  # TBEM is the represented reference, not an independent quadrature/field oracle.
  key=(float(row['kD']),int(raw['leaf_target']),algorithm)
  groups.setdefault(key,[]).append({'N':row['N'],'artifact':rawpath.name,'sha256':sha(rawpath),'geometry_hash':raw['geometry_hash'],
   'physical_mesh_admitted_heuristic':raw['physical_mesh_admitted'],'setup_ms':values.get('setup_ms'),'apply_ms':values.get('apply_ms'),'explicit_bytes':values.get('bytes'),
   'near_entries':values.get('near_entries'),'near_fraction':values.get('near_fraction'),'far_translations':values.get('far_translations'),
   'action_error':values.get('operator_error'),'action_error_budget':raw['operator_error_target']})
def fit(points,metric):
 pairs=[(math.log(p['N']),math.log(p[metric])) for p in points if p.get(metric) is not None and p[metric]>0]
 if len(pairs)<3:return None
 xs,ys=zip(*pairs);mx=statistics.mean(xs);my=statistics.mean(ys);sxx=sum((x-mx)**2 for x in xs)
 b=sum((x-mx)*(y-my) for x,y in pairs)/sxx;c=my-b*mx
 residual=sum((y-c-b*x)**2 for x,y in pairs);total=sum((y-my)**2 for y in ys)
 return {'log_slope':b,'log_intercept':c,'R_squared':1-residual/total if total else None,'point_count':len(pairs),'model':'metric = exp(intercept) * N^slope; ordinary least squares in natural logs'}
rows=[]
for (kd,leaf,algorithm),points in sorted(groups.items()):
 points=sorted(points,key=lambda p:p['N'])
 if len({p['N'] for p in points})<3:continue
 rows.append({'geometry':'sphere','diameter':2.0,'kD':kd,'wave_number':kd/2,'leaf_target':leaf,'algorithm':algorithm,'basis':'constant discontinuous affine Tri3','dtype':'c64','action_error_budget':1e-3,
  'N_range':[points[0]['N'],points[-1]['N']],'points':points,'fits':{metric:fit(points,metric) for metric in ['setup_ms','apply_ms','explicit_bytes','near_entries','far_translations']},
  'physical_accuracy_scope':'production direct TBEM action reference and fixed 1e-3 action gate only; no independent physical field convergence proof',
  'interpretation':'historical baseline characterization; hierarchy near/far mix changes explicitly in points; finite-range fitted exponent is not asymptotic complexity or speedup proof'})
result={'schema':'sonium.cuda2-bem.fixed-frequency-scaling/v1','review_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),'baseline_sha256':sha(source),'source':'baseline.json',
 'scope':'No new measurements. Same geometry family, physical diameter, kD, leaf setting, precision and frozen action budget within each fit. At least three distinct N. No mixed-leaf 5120 or failed-accuracy fit.',
 'timing_role':'diagnostic only; baseline controls do not establish clean paired promotion or scaling at fixed independent physical-observable accuracy','rows':rows,'excluded':excluded,
 'physical_accuracy_scaling':'High-k/refinement/fixed-ppw physical results are separate coordinator study; do not substitute these action-only fits.',
 'uncertainty':None,'uncertainty_reason':'three finite sizes and historical characterization samples; no independent repeated mesh realizations or controlled promotion experiment'}
(out/'b7-review-scaling.json').write_text(json.dumps(result,indent=2)+'\n')
text=['# Fixed-frequency baseline scaling diagnostics','','These fits use only existing hashed raw CPU baseline data; no new timing was run.','Each fit fixes sphere diameter, kD, leaf16, constant Tri3/c64 and the 1e-3 action','budget. Sizes are 80/320/1280. Leaf32 N5120 points are excluded from these fits.','Accuracy-failing MLFMM rows are excluded. TBEM is the represented reference,','not an independent physical quadrature oracle.','','| kD | Algorithm | Setup exponent | Apply exponent | Near-entry exponent |','|---:|---|---:|---:|---:|']
for r in rows:
 def f(k):
  v=r['fits'].get(k);return f'{v["log_slope"]:.3f}' if v else 'N/A'
 text.append(f'|{r["kD"]:g}|{r["algorithm"]}|{f("setup_ms")}|{f("apply_ms")}|{f("near_entries")}|')
text.extend(['','OLS fits natural-log metric against natural-log N. Exact input hashes, points,','errors, near fractions, actual far translations and R² are in b7-review-scaling.json.','Near/far regimes may change within a fit; these finite-range exponents are not','asymptotic proofs. In particular, all-near low-k MLFMM retains quadratic near','storage even when the class is named FMM. No setup/action fit claims whole-solve','or fixed independent physical-field accuracy scaling. Historical characterization','does not support speedup promotion; independent high-frequency physical refinement','and fixed-points-per-wavelength studies remain separate.'])
(out/'b7-review-scaling.md').write_text('\n'.join(text)+'\n')
print('fitted',len(rows),'fixed-regime rows')
