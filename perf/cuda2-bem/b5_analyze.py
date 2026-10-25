#!/usr/bin/env python3
"""Analyze matched B5 samples; never turn diagnostics or missing metrics into a win."""
import hashlib,json,random,statistics
from pathlib import Path
here=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def compare(rows,baseline,candidate,metric):
 arms={arm:{(r['round'],r['sample']):r[metric] for r in rows if r['arm']==arm and not r.get('warmup',False)} for arm in [baseline,candidate]}
 keys=sorted(arms[baseline].keys()&arms[candidate].keys())
 if len(keys)<30:return {'decision':'incomplete','reason':'requires three interleaved rounds with ten matched samples each','pairs':len(keys)}
 groups={round:[key for key in keys if key[0]==round] for round in sorted({key[0] for key in keys})}
 if len(groups)!=3 or any(len(v)!=10 for v in groups.values()):return {'decision':'incomplete','reason':'unexpected round/sample coverage'}
 a=[arms[baseline][key] for key in keys];b=[arms[candidate][key] for key in keys]
 rng=random.Random(873625);ratios=[]
 for _ in range(10000):
  selected=[rng.choice(group) for group in groups.values() for _ in range(len(group))]
  ratios.append(statistics.median(arms[baseline][key] for key in selected)/statistics.median(arms[candidate][key] for key in selected))
 ratios.sort();speed=statistics.median(a)/statistics.median(b)
 return {'baseline':baseline,'candidate':candidate,'metric':metric,'pairs':len(keys),'baseline_median_ms':statistics.median(a),'candidate_median_ms':statistics.median(b),
  'speedup':speed,'median_time_reduction_fraction':1-1/speed,'bootstrap95_speedup':[ratios[249],ratios[9749]],
  'bootstrap':'10000 paired resamples stratified within three rounds, seed873625; ratio of medians',
  'decision':'passes_10_percent_time_reduction' if speed>=1/0.9 and ratios[249]>1 else 'no_promotion'}
result={'task':'B5','performance_cases':[],'diagnostic_cases':[],'physical_cases':[],
 'gate':'at least10%median time reduction with CI excluding no improvement; explicit dispatch only; diagnostic trials never promoted',
 'missing_metrics':{'isolated_peak_host_bytes':'null: whole process VmHWM includes both arms and independent reference matrices',
 'isolated_peak_device_bytes':'null: combined retained sessions/scratch high water reported where available, not isolated per arm',
 'field_ms_in_primary_source_samples':'null: primary source samples isolate certified solve/download; independent four-source Mie field workflow recorded separately',
 'hardware_counters':'null: B5 changes preparation/reuse, not kernels; no new counter profiling or bandwidth/occupancy claim',
 'source_rank_revealing_approximation':'not introduced; actual block solver handles correlated/zero RHS and all reconstructed residuals are certified'}}
for p in sorted(here.glob('b5-prep-*.json')):
 try:data=json.loads(p.read_text())
 except (ValueError,OSError):continue
 row={'artifact':p.name,'sha256':sha(p),'scope':'numeric preparation including fresh Hmatrix and RHS at three frequencies; cold independent reference preparation separate',
      'N':data['N'],'ka':data['ka'],'frequency_count':data['frequency_count'],'comparison':compare(data['rows'],'fresh_dense_rhs','reused_geometry_rhs_only','preparation_ms'),
      'whole_preparation_plus_verifier':compare(data['rows'],'fresh_dense_rhs','reused_geometry_rhs_only','total_ms'),
      'maximum_operator_error':max(r['operator_error'] for r in data['rows']),'maximum_rhs_error':max(r['rhs_error'] for r in data['rows']),
      'geometry_setup_ms':data['geometry_setup_ms'],'aca_tolerance':data.get('aca_tolerance',1e-4),'low_rank_blocks_sum':data['rows'][0]['low_rank_blocks_sum']}
 result['performance_cases'].append(row)
for p in sorted(here.glob('b5-sources-*.json')):
 try:data=json.loads(p.read_text())
 except (ValueError,OSError):continue
 manifest=json.loads((here/'b5-gpu-runs.json').read_text());attempt=next(r for r in manifest['attempts'] if r['artifact']==p.name)
 row={'artifact':p.name,'sha256':sha(p),'N':data['N'],'nrhs':data['nrhs'],'low_rank_blocks':data['low_rank_blocks'],'source_rank_upper_bound':data['source_rank_upper_bound'],
      'timing_valid':attempt.get('timing_valid',False),'scope':'same preuploaded RHS, zero starts; solve, download and independent full TBEM residual for every requested RHS',
      'legacy_to_packed_independent':compare(data['rows'],'legacy_independent','packed_independent','total_ms'),
      'packed_independent_to_native_block':compare(data['rows'],'packed_independent','packed_block','total_ms'),
      'legacy_to_native_block':compare(data['rows'],'legacy_independent','packed_block','total_ms'),
      'maximum_independent_residual':max(max(r['independent_residuals']) for r in data['rows']),
      'legacy_setup_ms':data['legacy_setup_ms'],'packed_setup_ms':data['packed_setup_ms'],'resident_rhs_setup_ms':data.get('resident_rhs_setup_ms')}
 if not row['timing_valid']:
  for field in ['legacy_to_packed_independent','packed_independent_to_native_block','legacy_to_native_block']:row[field]['decision']='rejected_contaminated_timing'
 result['performance_cases'].append(row)
for filename,manifest_name,baseline_arm in [
 ('b5-physical-workflow.json','b5-physical-runs.json','legacy_independent'),
 ('b5-packed-workflow.json','b5-packed_physical-runs.json','packed_independent'),
]:
 p=here/filename
 if not p.exists() or not p.stat().st_size:continue
 try:data=json.loads(p.read_text())
 except ValueError:continue
 manifest=json.loads((here/manifest_name).read_text())
 attempt=next((r for r in manifest['attempts'] if r['artifact']==p.name),None)
 valid=attempt is not None and attempt.get('timing_valid',False)
 comparison=compare(data['rows'],baseline_arm,'packed_block','total_ms')
 if not valid:comparison['decision']='rejected_or_incomplete_timing'
 baseline=comparison.get('baseline_median_ms');candidate=comparison.get('candidate_median_ms')
 common_fields=['common_rhs_setup_ms','full_reference_assembly_ms','mie_reference_setup_ms','backend_initialization_ms','fixture_preparation_ms']
 shared=sum(data[field] for field in common_fields if field in data)
 warmup={arm:next(r['total_ms'] for r in data['rows'] if r['arm']==arm and r['warmup']) for arm in [baseline_arm,'packed_block']}
 repeats={str(count):{'baseline_total_ms':data['baseline_setup_ms']+shared+warmup[baseline_arm]+(count-1)*baseline,
                     'candidate_total_ms':data['candidate_setup_ms']+shared+warmup['packed_block']+(count-1)*candidate}
          for count in [1,10,100]} if baseline is not None else None
 row={'artifact':p.name,'sha256':sha(p),'N':data['N'],'nrhs':data['nrhs'],
  'scope':data['verification_scope'],'timing_valid':valid,'comparison':comparison,'cold_plus_repeated_workflow_costs':repeats,
  'cold_model_scope':'sum of measured per-arm constructor, measured common setup, actual cold warmup, and remaining median warm repetitions; estimates, not independently timed startup trials',
  'cold_model_missing_components':[field for field in common_fields if field not in data],
  'backend_initialization_ms':data.get('backend_initialization_ms'),
  'maximum_independent_residual':max(max(r['independent_residuals']) for r in data['rows']),
  'maximum_field_error':max(max(r['field_relative_complex_errors']) for r in data['rows']),
  'low_rank_blocks':data['low_rank_blocks'],'full_reference_bytes':data['full_reference_bytes'],
  'reference_policy':'bounded cached full CPU verifier reused only while geometry/k/material/BCs remain fixed; never used by the native solve'}
 if row['backend_initialization_ms'] is None:row['backend_initialization_ms_reason']='shared pool/backend initialization before phase timers; not isolated per arm, no full-startup latency claim'
 result['performance_cases'].append(row)
for pattern in ['b5-sweep-*.json','b5-derivative-*.json','b5-reciprocity-*.json','b5-pipeline-*.json','b5-recycle-policy.json','b5-independent-batch-s*-r*.json']:
 for p in sorted(here.glob(pattern)):
  try:data=json.loads(p.read_text())
  except (ValueError,OSError):continue
  accepted = None
  if data['mode']=='frequency_sweep':accepted=all(r.get('passed',False) for r in data['rows'])
  if data['mode']=='bounded_frequency_pipeline':accepted=all(r.get('passed',False) for r in data['rows'])
  if data['mode']=='physical_reciprocity':accepted=data['passed_1e_minus_2']
  if data['mode']=='genuinely_independent_arnoldi_batch_prototype':accepted=all(all(v<=data['independent_residual_target'] for v in r['independent_full_tbem_residuals']) for r in data['rows'])
  result['diagnostic_cases'].append({'artifact':p.name,'sha256':sha(p),'mode':data['mode'],'N':data['N'],
   'numerically_accepted':accepted,'decision':'historical rejected accuracy case; not a pass' if accepted is False else 'bounded diagnostic; no performance promotion from a single trial'})
manifest_path=here/'b5-gpu-runs.json'
if manifest_path.exists():
 manifest=json.loads(manifest_path.read_text())
 result['rejected_native_attempts']=[{'case':r['case'],'exit_code':r['exit_code'],'timing_valid':r.get('timing_valid'),
    'reason':'incomplete/contaminated timing, never a performance or numerical pass; clean full physical workload and separate width cases provide the declared coverage'}
    for r in manifest['attempts'] if r['exit_code']!=0 or r.get('timing_valid') is False]
 result['clean_native_width_cases']=[r['case'] for r in manifest['attempts'] if r['exit_code']==0 and r.get('timing_valid') is True]
p=here/'b5-physical-sources.json'
if p.exists():
 data=json.loads(p.read_text());result['physical_cases'].append({'artifact':p.name,'sha256':sha(p),'N':data['N'],'nrhs':data['nrhs'],
    'low_rank_blocks':data['low_rank_blocks'],'passed':data['passed'],'maximum_field_error':max(r['relative_complex_scattered_field_error'] for r in data['rows']),
    'maximum_independent_residual':max(r['independent_full_tbem_residual'] for r in data['rows'])})
(here/'b5-results.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'performance_cases':len(result['performance_cases']),'diagnostic_cases':len(result['diagnostic_cases']),'physical_cases':result['physical_cases']},indent=2))
