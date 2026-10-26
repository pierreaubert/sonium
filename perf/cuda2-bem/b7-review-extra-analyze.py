#!/usr/bin/env python3
"""Summarize bounded shared-rank and lazy-orientation comparisons."""
import hashlib,json,random,statistics
from pathlib import Path
H=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def paired(samples,base,candidate):
 b={(s['round'],s['sample']):s['ms'] for s in samples if s['arm']==base};c={(s['round'],s['sample']):s['ms'] for s in samples if s['arm']==candidate}
 assert b.keys()==c.keys() and len(b)==30
 groups={r:sorted(k for k in b if k[0]==r) for r,_ in b};assert len(groups)==3 and all(len(v)==10 for v in groups.values())
 rng=random.Random(919717);values=[]
 for _ in range(10000):
  keys=[rng.choice(g) for g in groups.values() for _ in g];values.append(statistics.median(b[k] for k in keys)/statistics.median(c[k] for k in keys))
 values.sort();return {'baseline_ms':statistics.median(b.values()),'candidate_ms':statistics.median(c.values()),'speedup':statistics.median(b.values())/statistics.median(c.values()),'pairs':30,'uncertainty':{'method':'paired bootstrap stratified within three rounds,10000 resamples,seed919717','speedup_95ci':[values[249],values[9749]]}}
def load(stem):
 p=H/(stem+'-manifest.json');m=read(p);assert m['state']=='terminal' and m['exit_code']==0
 raw=H/m['artifact'];assert sha(raw)==m['artifact_sha256'];return p,m,read(raw)
fields='task commit geometry_hash formulation basis geometry_order backend dtype N kD kh_summary target_distance_summary method near_entries far_translations rank_summary dense_fallback quadrature_policy compression_budget solver_tolerance nrhs frequency_count setup_ms refresh_ms apply_ms solve_ms certification_ms field_ms total_ms iterations operator_error represented_residual independent_residual_scope field_error peak_host_bytes peak_device_bytes launches syncs transfer_bytes baseline_id speedup uncertainty decision'.split()
def canonical(m,task):
 r={k:None for k in fields};r.update(task=task,commit=m['commit'],backend='native CUDA standalone benchmark',dtype='c64',basis='constant affine Tri3',geometry_order=1,frequency_count=1)
 return r
def finish(r):
 r['missing_metrics_reason']={k:'not measured/applicable in this bounded factor/action benchmark; no full solve/physical or process-peak claim' for k in fields if r.get(k) is None};return r
onchip=[];sources=[]
for case in ['sphere','ellipsoid']:
 p,m,data=load(f'b7-b2-onchip-run-{case}-primary1');assert m['controlled']
 export=read(H/f'b7-b2-export-{case}-raw.json');sources.append({'manifest':p.name,'sha256':sha(p),'operand_sha256':m['operand_sha256']})
 for record in data['rows']:
  assert max(record['relative_errors'])<=1e-11
  for base in ['grouped_vendor','production_custom','whole_dense_vendor']:
   r=canonical(m,'B2-onchip');r.update(N=data['N'],geometry=case,geometry_hash=export['geometry_hash'],kD=export['kD'],nrhs=record['nrhs'],method='shared rank-by-four RHS projection, private block output and row-owned reduction; grouped-vendor dense/large-rank fallback',baseline_id=base,compression_budget=1e-3,operator_error=max(v['relative_error'] for v in export['probes']),represented_action_error=record['relative_errors'][-1],independent_residual_scope='six independent CPU direct-TBEM probes for exported full approximation; every native timed action checked against full represented dense CPU action',controlled_timing=True)
   r.update(paired(record['samples'],base,'shared_rank_fused'));r['apply_ms']=r['candidate_ms'];r['timing_gate_passed']=r['speedup']>=1/.9 and r['uncertainty']['speedup_95ci'][0]>1
   r['decision']='bounded local timing gate passes; no production integration' if r['timing_gate_passed'] else 'no promotion against this baseline/regime'
   r['fixture_parameters']={k:v for k,v in record.items() if k!='samples'};r['memory_scope']='all explicit comparator arrays coexist;2GiB manual budget includes pointer/temp/vendor arrays; no isolated or driver peak'
   onchip.append(finish(r))
(H/'b7-b2-onchip-summary.json').write_text(json.dumps({'schema':'sonium.cuda2-bem.onchip-summary/v1','sources':sources,'rows':onchip,'production_promoted':False,'sanitizers':'ellipsoid memcheck0 errors/racecheck0 hazards; forced-cap4 sphere680 fused/1082 fallback blocks passes','resources':'56 registers,2048 shared bytes,0 local/stack/spill bytes in actual attributes/ptxas','scope':'forward-only complete same represented operators; no full public-session/physical or isolated-peak claim'},indent=2)+'\n')
lazy=[];sources=[]
for case in ['sphere','ellipsoid']:
 stem=f'b7-b2-lazy-run-{case}-cache4'
 primary=H/(stem+'-manifest.json');controlled=primary.exists() and read(primary).get('state')=='terminal' and read(primary).get('exit_code')==0 and read(primary).get('controlled')
 p,m,data=load(stem if controlled else f'b7-b2-lazy-correctness-{case}-cache4');sources.append({'case':case,'manifest':p.name,'sha256':sha(p),'controlled_primary':controlled,'primary_state':read(primary).get('state') if primary.exists() else None})
 for record in data['rows_data']:
  assert record['maximum_error']<=1e-11
  for base,candidate in [('conjugate_aware_view','lazy_cache_view'),('conjugate_aware_view','eager_cache_view'),('conjugate_aware_contiguous','conjugate_aware_view')]:
   r=canonical(m,'B2-lazy-orientation');r.update(N=None,source_global_dofs=data['N'],geometry=case,orientation=record['orientation'],nrhs=record['nrhs'],method=candidate,baseline_id=base,operator_error=record['maximum_error'],controlled_timing=controlled,source_block={'id':data['selected_block'],'rows':data['rows'],'columns':data['columns'],'rank':data['rank']},layout_extent=data['layout_extent'],storage_pitch=data['storage_pitch'],independent_residual_scope='single actual accepted block F/T/H from original CPU factors; exact preservation of every unwritten padding position; not a full BEM oracle')
   if controlled:
    r.update(paired(record['samples'],base,candidate));r['apply_ms']=r['candidate_ms'];r['timing_gate_passed']=r['speedup']>=1/.9 and r['uncertainty']['speedup_95ci'][0]>1
   else:r['timing_gate_passed']=False
   r['decision']='no production cache/default promotion; block microbenchmark only' if controlled else 'held-out arithmetic passes; primary timing deferred by strict guard'
   r['cache_setup']={k:data[k] for k in ['eager_H_cache_setup_ms','lazy_first_H_cache_setup_ms','each_H_cache_factor_bytes','lazy_cache_bytes_before_H','transpose_extra_factor_bytes']}
   r['resources']={k:data[k] for k in ['registers','shared_bytes','local_bytes','coexisting_explicit_device_bytes','manual_device_budget_bytes']};r['timing_scope']='action plus completion; explicit completed initial/cache uploads and same-stream sentinel reset before timing; certificate D2H outside every timer'
   finish(r);r['missing_metrics_reason']['N']='one rectangular accepted-block benchmark; source_global_dofs and block shape are explicit';lazy.append(r)
(H/'b7-b2-lazy-summary.json').write_text(json.dumps({'schema':'sonium.cuda2-bem.lazy-orientation-summary/v1','sources':sources,'rows':lazy,'production_promoted':False,'history':'cache2/cache3 held-out failure exposed default-stream pageable upload/reset ordering assumption; cache4 completes uploads and resets on action stream; unchanged1e-11 budget passes','sanitizers':'cache4 held-out memcheck0 errors/racecheck0 hazards; racecheck load excludes timing only','scope':'one largest admitted actual block; pitch1280 even for sourceN320; true on-demand H conjugated-factor cache versus eager-H and conjugate-aware/strided/contiguous access. T only swaps factors/maps. No complete-operator throughput claim.'},indent=2)+'\n')
print('onchip',[(r['geometry'],r['nrhs'],r['baseline_id'],round(r['speedup'],3),r['timing_gate_passed']) for r in onchip])
print('lazy',len(lazy),'rows; primary sphere only; max parity',max(r['operator_error'] for r in lazy))
