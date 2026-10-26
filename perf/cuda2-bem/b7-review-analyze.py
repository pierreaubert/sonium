#!/usr/bin/env python3
"""Summarize only guarded timing as promotion evidence; retain loaded diagnostics."""
import hashlib
import json
from pathlib import Path
import random
import statistics

HERE=Path(__file__).resolve().parent
FIELDS='task commit geometry_hash formulation basis geometry_order backend dtype N kD kh_summary target_distance_summary method near_entries far_translations rank_summary dense_fallback quadrature_policy compression_budget solver_tolerance nrhs frequency_count setup_ms refresh_ms apply_ms solve_ms certification_ms field_ms total_ms iterations operator_error represented_residual independent_residual_scope field_error peak_host_bytes peak_device_bytes launches syncs transfer_bytes baseline_id speedup uncertainty decision'.split()
def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def timing_attempt_status():
 path=HERE/'b7-review-window-later.json' if (HERE/'b7-review-window-later.json').is_file() else HERE/'b7-review-window.json'
 if not path.is_file():return None
 window=read(path)
 return {'state':window['state'],'elapsed_seconds':window.get('elapsed_seconds'),'artifact':path.name,'sha256':sha(path),'primary_runs_started':sum(a.get('exit_code')==0 for a in window.get('attempts',[])),'runner_attempts':len(window.get('attempts',[])),'reason':'bounded monitored wait; no unrelated process stopped'}
def choose(pattern,diagnostic):
 candidates=[]
 for p in HERE.glob(pattern):
  m=read(p)
  if m.get('state')=='terminal' and m.get('exit_code')==0 and m.get('controlled') and m.get('phase')=='run':candidates.append((p.stat().st_mtime,p,m))
 if candidates:
  _,p,m=max(candidates);raw=HERE/m.get('raw_artifact',m.get('artifact'));return p,m,read(raw),True
 diagnostics=[p for p in HERE.glob(diagnostic) if read(p).get('state')=='terminal' and read(p).get('exit_code')==0]
 if not diagnostics:return None
 p=max(diagnostics,key=lambda p:p.stat().st_mtime)
 m=read(p)
 if m.get('state')!='terminal' or m.get('exit_code')!=0:return None
 raw=HERE/m.get('raw_artifact',m.get('artifact'));return p,m,read(raw),False

def paired(rows,baseline,candidate,seed=919717):
 base={(x['round'],x['sample']):x['ms'] for x in rows if x['arm']==baseline}
 cand={(x['round'],x['sample']):x['ms'] for x in rows if x['arm']==candidate}
 assert base.keys()==cand.keys()
 rounds={r:sorted(key for key in base if key[0]==r) for r,_ in base}
 assert len(rounds)==3 and all(len(v)==10 for v in rounds.values())
 rng=random.Random(seed);boot=[]
 for _ in range(10000):
  keys=[rng.choice(group) for group in rounds.values() for _ in group]
  boot.append(statistics.median(base[k] for k in keys)/statistics.median(cand[k] for k in keys))
 boot.sort();bm=statistics.median(base.values());cm=statistics.median(cand.values())
 return {'baseline_ms':bm,'candidate_ms':cm,'speedup':bm/cm,'uncertainty':{'method':'paired bootstrap stratified within3rounds,10000resamples,seed919717','speedup_95ci':[boot[249],boot[9749]]},'pairs':len(base)}
def canonical(task,manifest,controlled):
 row={key:None for key in FIELDS};row.update(task=task,commit=manifest['commit'],backend='native CUDA standalone benchmark',dtype='c64',frequency_count=1)
 row['controlled_timing']=controlled
 row['missing_metrics_reason']={key:'not measured by this bounded operator/chart prototype; no whole-solver or physical-field claim' for key,value in row.items() if value is None}
 return row

selection=choose('b7-b1-run*-manifest.json','b7-b1-correctness*-manifest.json')
if selection:
 path,manifest,raw,controlled=selection;rows=[]
 for record in raw['rows']:
  pipeline=record['kind']=='chart_pipeline'
  numerical=(record.get('all_output_relative_error',0)<=1e-12 if pipeline else max(record['value_error'],record['derivative_error'],record['mixed_regularized_error'])<=1e-12 and record['finite_difference_error']<=1e-6)
  assert numerical
  stats=paired(record['samples'],'serial' if pipeline else 'separate','overlap' if pipeline else 'combined')
  row=canonical('B1-followup',manifest,controlled);row.update(method=record['kind'],N=None,pair_count=record.get('pairs',record.get('pairs_per_batch')),kD=None,nrhs=None,basis='constant Tri3 quadrature chart',geometry_order=1,formulation='Helmholtz G/H/Ht/E and analytic dk channels; no complete boundary problem',operator_error=record.get('all_output_relative_error',max(record.get('value_error',0),record.get('derivative_error',0),record.get('mixed_regularized_error',0))),quadrature_policy='complete seven-point affine triangle charts,1or4subtriangles; mixedregularized arithmetic separately checked',baseline_id='serial chart prepare/evaluate/download' if pipeline else 'separate production value and analytic-dk chart kernels')
  row.update(stats);row['apply_ms']=stats['candidate_ms'] if not pipeline else None;row['total_ms']=stats['candidate_ms'] if pipeline else None
  row['launches']=record.get('batches',1);row['syncs']=record.get('batches',1);row['transfer_bytes']=record.get('batches',0)*record.get('baseline_active_slot_device_bytes',record.get('baseline_device_bytes',0)) if pipeline else 0
  row['operation_count_scope']='explicit benchmark CUDA launches, stream completions and array copies; excludes driver/module opaque activity'
  row['timing_gate_passed']=controlled and stats['speedup']>=1/.9 and stats['uncertainty']['speedup_95ci'][0]>1
  row['decision']='benchmark-only local candidate; no production integration or automatic dispatch' if row['timing_gate_passed'] else 'no production promotion: '+('controlled benefit below frozen threshold' if controlled else 'contended correctness timings excluded')
  row['fixture_parameters']={key:value for key,value in record.items() if key!='samples'}
  row['geometry_hash']=hashlib.sha256(json.dumps({'source':manifest['probe_source_sha256'],'pairs':row['pair_count'],'nodes':record.get('samples_per_pair'),'k':record.get('k'),'kind':record['kind']},sort_keys=True).encode()).hexdigest()
  row['geometry_hash_method']='deterministic chart/target recipe including exact generator source hash'
  row['missing_metrics_reason']['N']='pair-chart microbenchmark has no complete BEM system DOF count; pair_count is explicit'
  row['missing_metrics_reason']['nrhs']='integral evaluation rather than a linear-system RHS set'
  row['memory_scope']='active-plan footprint and coexisting explicit allocations; neither is process/driver peak'
  row['missing_metrics_reason']={k:v for k,v in row['missing_metrics_reason'].items() if row.get(k) is None}
  if not controlled:row['uncertainty']=None;row['missing_metrics_reason']['uncertainty']='contended diagnostic samples do not support a confidence-certified timing decision'
  rows.append(row)
 result={'schema':'sonium.cuda2-bem.b7-b1-summary/v1','run_manifest':path.name,'run_manifest_sha256':sha(path),'controlled':controlled,'rows':rows,'memory_caveat':'two slots coexist in both pipeline arms; 64MiB budget applies only to the chart pipeline; larger fusion arrays have separate explicit byte counts','timing_attempt_status':timing_attempt_status(),'sanitizer_scope':'memcheck/racecheck tiny smoke, exact artifact manifests retained; loaded checks establish correctness, not speed','production_promoted':False}
 (HERE/'b7-b1-summary.json').write_text(json.dumps(result,indent=2)+'\n')
 print('B1',controlled,[(x['method'],x['pair_count'],round(x['speedup'],3),x['timing_gate_passed']) for x in rows])

rows=[];sources=[]
for case in ['sphere','ellipsoid']:
 selection=choose(f'b7-b2-run-{case}*-manifest.json',f'b7-b2-correctness-{case}-manifest.json')
 if not selection:continue
 path,manifest,raw,controlled=selection;export=read(HERE/f'b7-b2-export-{case}-raw.json');sources.append({'case':case,'manifest':path.name,'sha256':sha(path),'controlled':controlled})
 for record in raw['rows']:
  for baseline in ['per_block_vendor','production_custom','whole_dense_vendor']:
   stats=paired(record['samples'],baseline,'grouped_vendor')
   row=canonical('B2-grouped-followup',manifest,controlled);row.update(geometry_hash=export['geometry_hash'],formulation=export['formulation'],basis=export['basis'],geometry_order=1,N=raw['N'],kD=export['kD'],method='shape-grouped cublasZgemmBatched including indexed gather and row-owned reduction',nrhs=record['nrhs'],setup_ms=record['group_setup_ms'],compression_budget=1e-3,operator_error=max(x['relative_error'] for x in export['probes']),represented_action_error=max(record['relative_errors']),independent_residual_scope='six CPU operator probes against corrected direct TBEM; every native timed action checked against full represented dense operator',baseline_id=baseline)
   row.update(stats);row['apply_ms']=stats['candidate_ms'];row['timing_gate_passed']=controlled and stats['speedup']>=1/.9 and stats['uncertainty']['speedup_95ci'][0]>1
   row['fixture_parameters']={key:value for key,value in record.items() if key!='samples'}
   row['geometry']=case;row['memory_scope']='all explicit comparison arrays coexist; includes16MiBvendorworkspace, not opaque driver/module peak'
   row['decision']='no production dispatch: compare all arms; physical workflow certificate remains separate'
   row['group_pointer_setup_only_break_even_actions']=record['group_setup_ms']/(stats['baseline_ms']-stats['candidate_ms']) if stats['baseline_ms']>stats['candidate_ms'] else None
   row['missing_metrics_reason']={k:v for k,v in row['missing_metrics_reason'].items() if row.get(k) is None}
   if not controlled:row['uncertainty']=None;row['missing_metrics_reason']['uncertainty']='contended diagnostic samples are excluded from timing promotion'
   rows.append(row)
if rows:
 result={'schema':'sonium.cuda2-bem.b7-b2-summary/v1','sources':sources,'rows':rows,'production_promoted':False,'timing_attempt_status':timing_attempt_status(),'scope':'full same represented operator; production_custom means unchanged kernel source compiled by standalone nvcc, not a public checked backend/session timing','setup_scope':'group-pointer setup reported separately; shared export/construction/parse/upload/vendor/context costs in raw artifact; break-even is pointer setup only, not a whole application claim'}
 (HERE/'b7-b2-summary.json').write_text(json.dumps(result,indent=2)+'\n')
 print('B2',[(x['geometry'],x['nrhs'],x['baseline_id'],round(x['speedup'],3),x['controlled_timing']) for x in rows])
