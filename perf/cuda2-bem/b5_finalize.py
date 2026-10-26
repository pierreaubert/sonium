#!/usr/bin/env python3
"""Make B5 evidence self-contained and preserve null reasons in a canonical index."""
import argparse,hashlib,json,shutil,statistics,subprocess
from pathlib import Path
here=Path(__file__).resolve().parent;root=here.parents[1];tmp=Path.home()/'tmp/cuda2-bem'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
parser=argparse.ArgumentParser();parser.add_argument('--evidence-only',action='store_true');options=parser.parse_args()
if not options.evidence_only:
 logs=here/'logs';logs.mkdir(exist_ok=True)
 for p in tmp.glob('b5-*.log'):shutil.copy2(p,logs/p.name)
 checks=[
  ('cpu_check','cargo check -p sonium-bem --offline','b5-final-check-cpu.log',0),
  ('cpu_clippy','cargo clippy -p sonium-bem --lib and all five B5 examples --offline','b5-final-clippy-cpu.log',0),
  ('cuda_check','cargo check -p sonium-bem --features cuda --offline','b5-final-check-cuda.log',0),
  ('cuda_clippy','cargo clippy -p sonium-bem --features cuda --lib and all B5 examples/invalidation test --offline','b5-final-clippy-cuda.log',0),
  ('focused_sweep_tests','cargo test -p sonium-bem --lib frequency_sweep --offline','b5-final-budget-tests.log',0),
  ('additional_cpu_examples','cargo check -p sonium-bem --example cuda2_b5_independent_batch --example cuda2_b5_packed_workflow --offline','b5-additional-cpu-check.log',0),
  ('additional_cuda_examples_clippy','cargo clippy -p sonium-bem --example cuda2_b5_independent_batch --example cuda2_b5_packed_workflow --features cuda --offline','b5-additional-cuda-clippy-final.log',0),
  ('required_native_invalidation','SONIUM_REQUIRE_CUDA=1 taskset -c48-49 cuda2_b5_invalidation --nocapture under CPU then GPU locks','b5-native-invalidation.log',0),
 ]
 validation={'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
  'checks':[{'name':name,'command_scope':command,'exit_code':rc,'log':'logs/'+log,'sha256':sha(logs/log)} for name,command,log,rc in checks],
  'counts':{'focused_cpu_tests_passed':27,'focused_cpu_failed':0,'required_native_tests_passed':1,'required_native_failed':0,'required_native_skipped':0,'independent_arnoldi_batch_native_cases_passed':7},
  'warning_scope':'final checks/clippy exit0; existing unrelated sonium-solvers-preconditioners warnings retained in logs',
  'native_binary_sha256':sha(tmp/'b5-target/debug/deps/cuda2_b5_invalidation-f9c11fd936c6a8ed'),
  'source_sha256':{str(p.relative_to(root)):sha(p) for p in [root/'crates/sonium-bem/src/core/solver/frequency_sweep.rs',*sorted((root/'crates/sonium-bem/examples').glob('cuda2_b5*.rs')),root/'crates/sonium-bem/tests/cuda2_b5_invalidation.rs']},
  'run_worktree':str(root),'native_test_binary_scope':'direct native TBEM regression built/run before unrelated later CPU frequency-budget changes; final integrated native gates belong to coordinator',
  'scope':'focused B5 verification only; repository-wide/final integrated gates remain coordinator responsibility',
  'historical_failures':'earlier harness compile errors, rejected original1280operator budget and external-GPU preflight failures are retained; no failure is silently counted as a pass'}
 (here/'b5-validation.json').write_text(json.dumps(validation,indent=2)+'\n')
summary=json.loads((here/'b5-results.json').read_text());rows=[]
fields='task commit geometry_hash formulation basis geometry_order backend dtype N kD kh_summary target_distance_summary method near_entries far_translations rank_summary dense_fallback quadrature_policy compression_budget solver_tolerance nrhs frequency_count setup_ms refresh_ms apply_ms solve_ms certification_ms field_ms total_ms iterations operator_error represented_residual independent_residual_scope field_error peak_host_bytes peak_device_bytes launches syncs transfer_bytes baseline_id speedup uncertainty decision'.split()
for case in summary['performance_cases']:
 raw=json.loads((here/case['artifact']).read_text());manifest_name='b5-packed_physical-runs.json' if raw['mode']=='controlled_packed_independent_vs_block' else 'b5-physical-runs.json' if raw['mode']=='controlled_physical_multi_source_workflow' else 'b5-gpu-runs.json' if raw['mode']=='native_sources' else 'b5-current_prep-runs.json' if 'current' in case['artifact'] else 'b5-cpu-runs.json'
 manifest=json.loads((here/manifest_name).read_text());row={field:None for field in fields};reasons={field:'not separately measured/serialized for this narrowly scoped experiment' for field in fields}
 def put(key,value):
  row[key]=value
  if value is not None:reasons.pop(key,None)
 put('task','B5');put('commit',manifest['commit']);put('geometry_hash',raw.get('geometry_hash'));put('formulation',raw.get('formulation','direct exterior Burton-Miller'))
 put('basis',raw.get('basis','constant discontinuous Tri3'));put('geometry_order',1);put('backend',raw.get('backend','native CUDA' if raw['mode'] in ['controlled_physical_multi_source_workflow','controlled_packed_independent_vs_block'] else 'CPU'))
 put('dtype','Complex64: two f64 components');put('N',raw['N']);put('kD',raw.get('kD_exact_sphere',2*raw['ka']));put('kh_summary',raw.get('kh_summary'));put('method','Hmatrix')
 put('quadrature_policy','current checked complete production quadrature; B1 independent refinement evidence')
 put('nrhs',raw.get('nrhs',1));put('frequency_count',raw.get('frequency_count',1));put('rank_summary',{'low_rank_blocks_sum_over_frequencies':case.get('low_rank_blocks_sum')} if raw['mode']=='preparation' else {'low_rank_blocks':raw.get('low_rank_blocks')})
 reasons['far_translations']='H-matrix experiment; no FMM M2L translations'
 reasons['peak_host_bytes']='process VmHWM includes both arms and reference matrices; isolated arm peak unavailable'
 reasons['peak_device_bytes']='reported pool high water is combined pooled storage, not isolated total VRAM including unpooled legacy allocations'
 reasons['represented_residual']='not serialized by this harness; strict public solve acceptance and independent full residuals are retained'
 comparison=case.get('comparison') or case.get('legacy_to_native_block')
 put('baseline_id',case['artifact']+':'+comparison['baseline']);put('speedup',comparison.get('speedup'));put('uncertainty',comparison.get('bootstrap95_speedup'))
 put('decision',comparison['decision']);put('total_ms',comparison.get('candidate_median_ms'))
 if raw['mode']=='preparation':
  reasons['represented_residual']='CPU preparation-only experiment; no iterative solve or solver residual is evaluated'
  reasons['peak_device_bytes']='CPU-only preparation experiment; no device allocation or GPU pool measurement'
  put('compression_budget',{'aca_tolerance':raw.get('aca_tolerance',1e-4),'independent_action_probe_budget':raw['target_operator_error']});put('setup_ms',comparison.get('candidate_median_ms'))
  put('operator_error',case['maximum_operator_error']);put('total_ms',case['whole_preparation_plus_verifier'].get('candidate_median_ms'))
  reasons['field_error']='preparation-only fixture; no whole-acoustic accuracy or throughput promotion inferred'
  put('decision','execution-phase-only: '+comparison['decision'])
  row['setup_ms_scope']='combined numeric preparation for three frequencies; common geometry/reference setup reported separately'
  row['operator_error_scope']='one deterministic oscillatory complex probe per frequency against full current TBEM; not a uniform operator-norm bound'
 else:
  put('solver_tolerance',1e-8);arm='packed_block';samples=[r for r in raw['rows'] if r['arm']==arm and not r['warmup']]
  for key,source in [('solve_ms','solve_download_ms'),('certification_ms','certification_ms'),('field_ms','field_ms'),('launches','launches'),('syncs','syncs')]:
   if all(source in s for s in samples):put(key,statistics.median(s[source] for s in samples))
  put('transfer_bytes',{'h2d_median':statistics.median(s['h2d_bytes'] for s in samples),'d2h_median':statistics.median(s['d2h_bytes'] for s in samples)})
  put('iterations',samples[0]['iterations']);put('setup_ms',raw.get('candidate_setup_ms',raw.get('packed_setup_ms')))
  put('independent_residual_scope',case['scope']);put('field_error',case.get('maximum_field_error'))
  row['solve_ms_scope']='native solve plus explicit host download; download not isolated'
  row['counter_scope']='backend runtime instrumentation, not hardware occupancy/traffic profiling'
  if raw['mode'] in ['controlled_physical_multi_source_workflow','controlled_packed_independent_vs_block']:put('target_distance_summary',{'receiver_radius_m':2.4,'analytic_sphere_radius_m':0.2,'radial_gap_m':2.2,'receivers_per_source':19})
  else:put('decision','solve-phase-only: '+comparison['decision'])
 parameters={key:raw[key] for key in ['N','nrhs','frequency_count','ka','beta_scale','geometry_hash','source_directions','initial_guess'] if key in raw}
 parameters['library_and_harness_source_commit']=manifest['commit']
 row['parameter_hash']=raw.get('parameter_hash',hashlib.sha256(json.dumps(parameters,sort_keys=True).encode()).hexdigest())
 row['parameter_hash_scope']='raw CLI hash when present; otherwise hash of normalized explicit fixture parameters plus exact source commit for library defaults'
 row['missing_metrics_reason']=reasons;row['artifact']=case['artifact'];row['artifact_sha256']=case['sha256'];rows.append(row)
(here/'b5-canonical-results.json').write_text(json.dumps({'task':'B5','rows':rows,'rejected_native_attempts':summary.get('rejected_native_attempts',[]),'scope':'canonical phase/whole-workflow rows; missing values are null with explicit reasons; no default method selection changes'},indent=2)+'\n')
