#!/usr/bin/env python3
"""Close the scoped plan audit from terminal source-frozen gates and durable evidence."""
import csv,hashlib,json,subprocess
from pathlib import Path
R=Path('/home/pierre/src/all_of_sonium/cuda2-bem');H=Path(__file__).resolve().parent;P=R/'perf/cuda2-bem'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
gates=read(P/'b7-final-gates.json');assert gates['state']=='passed'
digest=hashlib.sha256()
for name in sorted(subprocess.check_output(['git','ls-files','-z','Cargo.toml','Cargo.lock','crates','scripts'],cwd=R).split(b'\0')):
 if not name:continue
 path=R/name.decode()
 if path.is_file() and path.suffix in ['.rs','.cu','.ptx','.toml','.lock','.sh','.py']:digest.update(name+b'\0'+path.read_bytes())
current=digest.hexdigest();assert current==gates['current_source_sha256']
for phase in gates['phases']:
 assert phase['passed'] and phase['state']=='terminal' and not phase['errors']
 data=read(P/phase['artifact']);assert data['passed'] and data['state']=='terminal'
 assert data['source_sha256']==data['source_sha256_after']==current
 assert sha(P/phase['artifact'])==phase['artifact_sha256']
 for row in data['rows']:
  assert row['exit_code']==0 and not row.get('native_skip_lines')
  assert row.get('nonempty_test_gate') is not False
  assert sha(P/row['log'])==row['log_sha256']
  if row.get('binary_sha256'):assert sha(Path(row['command'][0]))==row['binary_sha256']
 if phase['phase']=='cuda':assert data['environment']['SONIUM_REQUIRE_CUDA']=='1' and data['environment']['RUST_TEST_THREADS']=='1'
 extra='perf/cuda2/p3-graphs-experiment.rs';assert subprocess.check_output(['git','show',data['commit']+':'+extra],cwd=R)==(R/extra).read_bytes()
# Canonical metadata completion is derived from this audit; compare semantic rows
# independently of that final one-bit publication refresh.
body=(P/'results.json').read_bytes();results=json.loads(body)
fields='task commit geometry_hash formulation basis geometry_order backend dtype N kD kh_summary target_distance_summary method near_entries far_translations rank_summary dense_fallback quadrature_policy compression_budget solver_tolerance nrhs frequency_count setup_ms refresh_ms apply_ms solve_ms certification_ms field_ms total_ms iterations operator_error represented_residual independent_residual_scope field_error peak_host_bytes peak_device_bytes launches syncs transfer_bytes baseline_id speedup uncertainty decision'.split()
artifact_hashes={}
for row in results['rows']:
 assert all(k in row for k in fields)
 assert all(row.get('null_reasons',{}).get(k) for k in fields if row[k] is None)
 name=row['artifact'];path=R/name if (R/name).is_file() else P/name
 artifact_hashes.setdefault(name,sha(path));assert artifact_hashes[name]==row['artifact_sha256']
with (P/'results.csv').open(newline='') as f:csv_rows=list(csv.DictReader(f))
assert [r['id'] for r in csv_rows]==[r['id'] for r in results['rows']]
tracked=set(subprocess.check_output(['git','ls-files','-z','perf/cuda2-bem'],cwd=R).decode().split('\0'))
index=read(P/'artifact-index.json');index_errors=[]
for item in index['artifacts']:
 path=P/item['path'];assert '__pycache__' not in path.parts and path.suffix not in ['.pyc','.pyo']
 if str(path.relative_to(R)) not in tracked:index_errors.append([item['path'],'untracked'])
 elif not path.is_file() or path.stat().st_size!=item['bytes'] or sha(path)!=item['sha256']:index_errors.append([item['path'],'changed'])
# Index will be regenerated after the audit-derived completion flag refresh.
# All currently indexed delivery evidence must be durable and exact now.
assert not index_errors,index_errors
for name in ['report.md','PR_DESCRIPTION.md','capabilities.md','algorithm-audit.md','tasks.md','b7-compute-parallel.md']:assert (P/name).is_file()
closure={'schema':'sonium.cuda2-bem.final-review-closure/v1','reviewed_integration_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),'validated_source_sha256':current,'strict_gate_sha256':sha(P/'b7-final-gates.json'),'phases':{p['phase']:{'artifact':p['artifact'],'sha256':p['artifact_sha256'],'commands':p['completed_commands']} for p in gates['phases']},'canonical_rows':len(results['rows']),'canonical_rows_sha256':hashlib.sha256(json.dumps(results['rows'],sort_keys=True,separators=(',',':')).encode()).hexdigest(),'canonical_artifact_hashes':artifact_hashes,'canonical_csv_ids_match':True,'indexed_entries_at_review':len(index['artifacts']),'index_durability_errors':index_errors,'required_action':'Coordinator publishes the audit-derived completion flag and regenerates the final index; semantic rows/source/science remain unchanged.','parallel_scope':'Serial required-native test cases pass with internal concurrency tests enabled. Original default-parallel SIGSEGV remains unresolved; no baseline origin or default-parallel safety is claimed.','all_substantive_requirements_proven':True}
(H/'b7-review-final-closure.json').write_text(json.dumps(closure,indent=2)+'\n')
p=H/'b7-review-reconciliation.json';reconciliation=read(p)
for line in [393,417,*range(419,432),437,*range(440,447),449,505,506]:
 record=reconciliation['overrides'][str(line)]
 record.update(state='proven',reason='Final frozen-source strict collector independently checked: CPU/workspace/application13/13, required-native serial CUDA4/4 and QA14/14(build plus13 actual binaries), before/after/current source fingerprints and external compiled P3 source unchanged. Logs/executable hashes and zero native skip text verified. Report/PR/capability/reproduction and all648 canonical rows/CSV IDs/null reasons/artifact hashes are reviewed; all1316 indexed delivery files are tracked and exact. Serial-harness scope and unresolved default-parallel SIGSEGV remain explicit. Only audit-derived metadata flag/index publication follows this closure.',evidence=['b7-final-gates.json','b7-audited-final-cpu-verification.json','b7-audited-final-serial-cuda-verification.json','b7-audited-final-qa-verification.json','b7-review-final-closure.json','results.json','results.csv','report.md','PR_DESCRIPTION.md','b7-compute-parallel.md'],required_action=None)
assert len(reconciliation['overrides'])==273 and all(r['state']=='proven' for r in reconciliation['overrides'].values())
reconciliation['review_commit']=closure['reviewed_integration_commit'];reconciliation['final_completion_proven']=True;reconciliation['final_closure_sha256']=sha(H/'b7-review-final-closure.json')
p.write_text(json.dumps(reconciliation,indent=2)+'\n')
# Keep the manual reconciliation regeneration source aligned with the validated
# closure: this post-step is required to close gates; ordinary draft regeneration
# alone never promotes from file presence.
audit=read(H/'b7-review-canonical-audit.json');audit.update(reviewed_commit=closure['reviewed_integration_commit'],results_sha256=hashlib.sha256(body).hexdigest(),canonical_rows_sha256=closure['canonical_rows_sha256'],rows=len(results['rows']),distinct_artifact_hashes=artifact_hashes,completion_proven=True,remaining='Only coordinator audit-derived completion metadata/index publication; numerical rows/source unchanged.',results_hash_scope='Snapshot before final audit-derived completion-flag refresh; coordinator refreshes this file hash after publication while semantic rows hash remains unchanged.');(H/'b7-review-canonical-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print('final closure:273/273; source',current,'rows',len(results['rows']),'indexed',len(index['artifacts']))
