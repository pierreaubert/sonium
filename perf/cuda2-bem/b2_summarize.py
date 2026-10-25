#!/usr/bin/env python3
"""Derive compact B2 findings from immutable raw artifacts; never run timings."""
import hashlib,json,pathlib,random,re,statistics
P=pathlib.Path(__file__).resolve().parent
def med(v):return statistics.median(v)
def ratio_ci(a,b):
 pairs=list(zip(a,b));rng=random.Random(20261025);boot=[]
 for _ in range(2000):
  drawn=rng.choices(pairs,k=len(pairs));boot.append(med([x for x,y in drawn])/med([y for x,y in drawn]))
 boot.sort();return [boot[50],boot[1949]]
result={'schema':'sonium.cuda2-bem.b2-summary/v1','timing_scope':'native primitive and identity-preconditioned solver comparisons; independent corrected direct TBEM reference, physical field certification belongs to B7','native':[],'cpu':[],'nested':[],'artifacts':{}}
for f in sorted(P.glob('b2-final-*.json')):
 if f.name.endswith('-runs.json'):continue
 d=json.loads(f.read_text());result['artifacts'][f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
 if not isinstance(d,dict):continue
 if d.get('schema')=='sonium.cuda2-bem.compression-policy/v1':result['policy']={'artifact':f.name,'rows':[{k:v for k,v in r.items()if k!='reports'}for r in d['rows']]}
 if d.get('schema')=='sonium.cuda2-bem.batched-pivot/v1':result['pivots']={'artifact':f.name,**{k:d[k]for k in ['blocks','sequential_stages','max_independent_entry_error']},'total_packing_ms':sum(r['packing_ms']for r in d['records']),'total_gpu_upload_evaluate_readback_ms':sum(r['gpu_upload_evaluate_readback_ms']for r in d['records']),'total_matched_cpu_entry_ms':sum(r['matched_cpu_entries_ms']for r in d['records'])}
 if d.get('schema')=='sonium.cuda2-bem.hmatrix-study/v1' and d.get('cuda'):
  g=d['cuda'];rows=[]
  for block in g['blocks']:
   paths={}
   for r in block['records']:paths.setdefault(r['path'],[]).append(r['ms'])
   a=paths['legacy_column_blocks'];b=paths['packed_native_blocks'];v=paths['represented_dense_vendor_gemm']
   rows.append({'rhs':block['nrhs'],'legacy_ms':med(a),'packed_ms':med(b),'vendor_dense_ms':med(v),'legacy_over_packed':med(a)/med(b),'paired_bootstrap_ratio_95pct':ratio_ci(a,b),'round_ratios':[med([r['ms']for r in block['records']if r['round']==k and r['path']=='legacy_column_blocks'])/med([r['ms']for r in block['records']if r['round']==k and r['path']=='packed_native_blocks'])for k in [1,2,3]],'max_represented_error':max(r['relative_represented_error']for r in block['records']),'packed_launch_counts':sorted(set(int(re.search(r'kernel_launches: (\d+)',r['runtime_stats'])[1])for r in block['records']if r['path']=='packed_native_blocks')),'coexisting_all_paths_pool_peak_bytes':block['packed_workspace_pool_peak_bytes']})
  item={'artifact':f.name,'N':d['N'],'geometry':d['geometry'],'kD':d['kD'],'orientation':g['orientation'],'eligible':g['eligible_for_promotion'],'legacy_setup_ms':g['baseline_setup_ms'],'packed_setup_ms':g['candidate_setup_ms'],'legacy_preparation_pool_bytes':g['baseline_pool_bytes'],'packed_preparation_pool_bytes':g['candidate_pool_bytes'],'dense_matrix_bytes':g['dense_comparator_matrix_bytes'],'rows':rows}
  if g.get('gmres'):
   q=g['gmres'];records=q['records'];a=[r['solve_ms']for r in records if r['path']=='host_control'];b=[r['solve_ms']for r in records if r['path']=='cuda2_device_control'];saving=med(a)-med(b)
   item['gmres']={'host_ms':med(a),'cuda2_ms':med(b),'host_over_cuda2':med(a)/med(b),'paired_bootstrap_ratio_95pct':ratio_ci(a,b),'host_setup_ms':q['host_control_setup_ms'],'cuda2_setup_ms':q['device_control_setup_ms'],'setup_amortization_solves':(q['device_control_setup_ms']-q['host_control_setup_ms'])/saving if saving>0 else None,'max_direct_residual':max(r['independent_direct_residual']for r in records),'max_represented_residual':max(r['represented_residual']for r in records),'iterations':sorted(set(r['iterations']for r in records)),'preconditioner':q['preconditioner']}
  result['native'].append(item)
 elif d.get('schema')=='sonium.cuda2-bem.hmatrix-study/v1' and d.get('cpu'):
  rows=[]
  for r in d['cpu']:
   q=r.get('recompression');rows.append({'variant':r['variant'],'storage':r.get('storage'),'setup_ms':r['setup_ms'],'diagnostics':r['diagnostics'],'max_direct_probe_error':max(x['relative_error']for x in r['errors']),'apply_ms':med(r['apply_ms'])if r.get('apply_ms')else None,'recompression':None if not q else {'setup_ms':q['setup_ms'],'rank_before':sum(x['ranks'][0]for x in q['reports']if 'ranks'in x),'rank_after':sum(x['ranks'][1]for x in q['reports']if 'ranks'in x),'failed_certifications':sum('error'in x for x in q['reports']),'max_direct_probe_error':max(x['relative_error']for x in q['errors']),'speedup':q['median_speedup']}})
  result['cpu'].append({'artifact':f.name,'N':d['N'],'geometry':d['geometry'],'kD':d['kD'],'physical_mesh_admitted':d['physical_mesh_admitted'],'rows':rows})
 elif d.get('schema')=='sonium.cuda2-bem.nested-prototype/v1':
  result['nested'].append({'artifact':f.name,**{k:d[k]for k in ['N','kD','row_rank','column_rank','phase_peeled_row_rank','direct_cross_frobenius_error','retained_nested_bytes','dense_cross_bytes','construction_dense_and_Q_lower_bound_bytes','basis_setup_ms','cold_total_setup_ms','parabolic_eta1_admitted']},'max_probe_error':max(x['relative_error']for x in d['checks']),'direct_over_nested_action_speedup':med(d['direct_apply_ms'])/med(d['apply_ms'])})
 elif d.get('schema')=='sonium.cuda2-bem.mixed-storage/v1':result['mixed']={'artifact':f.name,'factor_bytes':[d['c64_factor_bytes'],d['c32_factor_bytes']],'rows':[{'rhs':r['nrhs'],'stress':r['factor_scale_stress'],'relative_error':r['relative_c64_action_error'],'cpu_error':r['independent_cpu_c64_error'],'c64_over_c32_speedup':med(r['c64_ms'])/med(r['scaled_c32_ms'])}for r in d['rows']]}
probe=P/'b2-final-probe-sphere-s3-kd10-forward.json'
if probe.exists():result['entry_probe']=[{k:r[k]for k in ['variant','build_ms','instrumentation']}for r in json.loads(probe.read_text())]
(P/'b2-results.json').write_text(json.dumps(result,indent=2)+'\n')
print('wrote',P/'b2-results.json')
