#!/usr/bin/env python3
"""Build a line-complete plan review index; never infer completion from file presence."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--root',type=Path,default=HERE.parents[1])
args=parser.parse_args()
ROOT=args.root.resolve()
plan=ROOT/'perf/cuda2-bem/plan.md'
lines=plan.read_text().splitlines()
reconciliation_path=HERE/'b7-review-reconciliation.json'
reconciliation=json.loads(reconciliation_path.read_text()) if reconciliation_path.exists() else None
if reconciliation:
 assert reconciliation['plan_sha256']==hashlib.sha256(plan.read_bytes()).hexdigest(), 'reviewed plan changed'
# These are reviewed evidence families, with limitations. Presence is checked
# and hashed; detailed source/test review is recorded separately, never inferred.
families={
 'baseline':['baseline.json','capabilities.md','algorithm-audit.md','b0-cpu-runs.json'],
 'quadrature':['b1.md','b1-results.json','b1-assembly-raw.json','b1-timing-guard.json','b1-quadrature-raw.json'],
 'hmatrix':['b2.md','b2-results.json','b2-final-gpu-runs.json'],
 'mlfmm':['b3.md','b3-completion.json','b3-summary.json','b3-studies-summary.json','b3-profile.json','b3-directional-interpolation-summary.json'],
 'preconditioner':['b4.md','b4-results.json','b4-validation.json','b7-review-cusolverdx.json'],
 'sweep':['b5.md','b5-results.json','b5-physical-summary.json','b5-physical-runs.json','b5-cpu-runs.json','b5-independent-batch-runs.json'],
 'field':['b6-contract.md','b6.md','b6-workflow-summary.json'],
 'integration':['b7-public-sphere-full.json','b7-public-run.json','b7-selection.json','b7-c1-summary.json'],
 'verification':['b7-integrated-v4-all-verification.json','logs/b7-outer-capture-tests-v2.log','b7-qa-inventory.json'],
 'delivery':['report.md','results.json','results.csv','PR_DESCRIPTION.md'],
 'followup':['b7-b1.md','b7-b1-summary.json','b7-review-window.json'],
 'grouped':['b7-b2.md','b7-b2-summary.json','b7-review-window.json']}
paths={}
for family,names in families.items():
 for name in names:
  path=ROOT/'perf/cuda2-bem'/name
  paths[name]={'family':family,'exists':path.is_file(),'sha256':hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None}

if reconciliation:
 for record in reconciliation['overrides'].values():
  for name in record['evidence']:
   if name in paths:continue
   path=ROOT/name if name.startswith('crates/') else ROOT/'perf/cuda2-bem'/name
   if not path.is_file() and not name.startswith('crates/') and (HERE/name).is_file():path=HERE/name
   paths[name]={'family':'line-specific reviewed evidence','resolved_path':str(path),'exists':path.is_file(),'sha256':hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None}

section='';subsection='';fenced=False;items=[]
for number,line in enumerate(lines,1):
 stripped=line.strip()
 if stripped.startswith('## '):section=stripped[3:];subsection=''
 elif stripped.startswith('### '):subsection=stripped[4:]
 if stripped.startswith('```'):fenced=not fenced;continue
 if not stripped or stripped.startswith('#') or re.fullmatch(r'[| :\-]+',stripped):continue
 # Conservatively retain substantive prose as requirements, including paragraphs
 # whose first sentence is descriptive but whose later sentence says must/keep.
 # Only historical metadata, source-reference labels and hypothesis labels are
 # context. This avoids an imperative-prefix regex silently hiding obligations.
 context_lines={3,4,5,11,24,38,56,67,73,83,92,220,306,355}
 kind='context' if number in context_lines else 'prose_requirement'
 if fenced:kind='command_or_schema'
 elif re.match(r'(?:\d+\.|[-*]) ',stripped):kind='listed_requirement'
 elif stripped.startswith('|'):kind='table_requirement'
 elif stripped.startswith('**Exit:'):kind='exit_gate'
 elif re.match(r'(Do |Keep |Use |Build |Measure|Record|Fit |Validate|Compare|Report|Preserve|Every |Before |Tests|Resolve|Verify|Read |Introduce|Avoid |Separate |Candidate |An operator|Pipeline |At fixed|Missing metrics|Promote |Require )',stripped):kind='prose_requirement'
 required=kind!='context'
 group=section.split('.')[0]
 family={'1':'integration','2':'baseline','3':'baseline','4':'integration','5':'baseline','6':'baseline','7':'quadrature','8':'hmatrix','9':'mlfmm','10':'preconditioner','11':'sweep','12':'field','13':'integration','14':'integration','15':'verification','16':'delivery','17':'baseline'}.get(group,'baseline')
 state='incomplete' if required else 'context'
 reason='Requirement reviewed at its full text scope; final integrated proof is still pending.' if required else 'Context retained for complete line coverage; not a separate executable requirement.'
 if required and group in ['2','3','5']:
  state='proven';reason='Historical capability/ownership context is preserved; explicit capability additions are separately documented. This is not a native performance pass.'
 if required and group=='7':
  state='proven';reason='Complete quadrature/fused assembly source, independent references and guarded native evidence reviewed; promotion remains explicit and regime bounded.'
  if number in [226,228]:
   state='proven';family='followup';reason='Actual production-channel shared-phase forward/analytic-dk and bounded two-slot changed-geometry chart preparation prototypes pass frozen parity/FD and sanitizers. Clean timing was unavailable after a monitored 901-second external-context wait; no speed or production promotion is claimed.'
 if required and group=='8':
  state='proven';reason='Packed native F/T/H/block source and tests, compression/recompression/pivot/mixed/nested studies reviewed. No universal grouped-GEMM/on-chip/SVD implementation is claimed.'
 if required and group=='8' and number==241:
  state='proven';family='grouped';reason='Actual complete shape-grouped cuBLAS batched comparison, including gather/private outputs/row-owned scatter, passes direct CPU probes/native full represented action and sanitizer checks on sphere and held-out ellipsoid/RHS1/16. Clean timing unavailable after monitored external-context wait; no promotion or public-session timing claim.'
 if required and group=='9':
  state='proven';reason='Target-owned native stages, multi-level synthetic/physical far coverage, checked publication and bounded low/high-frequency plus directional interpolation studies reviewed; inaccurate separated and cone cases are no-go.'
 if required and group=='10':
  state='proven';reason='Guarded exact near-CSR/preconditioner/formulation comparisons and fixed-vs-inexact mapping reviewed; physical resonance failures remain no-go.'
 if required and group=='10' and number==316:
  state='proven';reason='Actual retained-cuSOLVER local-block correctness comparator reviewed. Fused cuSOLVERDx candidate is tool-limited: installed headers/LTO absent in bounded search, with no candidate execution or speed claim; Gate A permits documented unavailable tools.'
 if required and group=='11':reason='Source reuse/invalidation reviewed, but final repeated-source/frequency/recycling/derivative/pipeline artifact audit remains pending.'
 if required and group=='12':reason='Prepared field bounds/ownership/invalidation reviewed; final receiver-heavy physical results and conditional prototypes remain pending.'
 if required and group=='13' and ('Selection' in subsection or 'Do not conflate' in stripped):
  state='proven';reason='Diagnostic preserves backend-specific thresholds; held-out cost model failed and does not change defaults.'
 if required and group=='14':reason='C1 conditioning/curved/fixed-accuracy study and final conditional evidence audit pending. C2 profile finds no material exposed gap; no persistent scheduler is claimed.'
 if required and group=='15':reason='Final source-frozen command/result and canonical metric audit pending. Initial QA is not final proof.'
 if required and group=='15' and 'Gate C' in subsection and stripped.startswith('cargo bench'):
  state='proven';reason='Existing harness source inspected: CPU-only entry point; cuda feature alone does not select native execution. Focused native harnesses supply the relevant measurements.'
 if required and group=='16':reason='Task-level exit must be reconciled with final artifact/test audit; no blanket completion claim.'
 if required and group=='6':reason='Baseline operator corpus reviewed; high-k observable refinement and fixed-points-per-wavelength scaling need explicit closure. Other pending B5/B6 axes are tracked separately.'
 reviewed=reconciliation.get('overrides',{}).get(str(number),{}) if reconciliation else {}
 if required and reconciliation:assert reviewed, f'unmapped requirement {number}'
 if reviewed:
  state=reviewed['state'];reason=reviewed['reason']
 item={'id':f'plan-L{number}','line':number,'section':section,'subsection':subsection,'kind':kind,'required':required,'text':stripped,'state':state,'reason':reason,'evidence_family':family,'evidence':families[family]}
 if reviewed:item.update(reviewed)
 items.append(item)
result={'schema':'sonium.cuda2-bem.expanded-review/v1','root':str(ROOT),
 'reviewed_snapshot':reconciliation['review_commit'] if reconciliation else None,
 'observed_integration_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
 'plan_sha256':hashlib.sha256(plan.read_bytes()).hexdigest(),
 'scope':'Every nonempty nonheading plan line is indexed; listed, table, command/schema, exit and substantive prose requirements are explicit, including mixed descriptive/imperative paragraphs. States describe reviewed scope, not file-presence success.',
 'final_completion_proven':bool(reconciliation and reconciliation.get('final_completion_proven') and all(i['state']=='proven' for i in items if i['required'])),'items':items,'artifacts':paths,
 'known_remaining':['C1 conditioning and final curved-geometry reconciliation','high-k analytic refinement/resource study','fixed-points-per-wavelength growth diagnostics','B5/B6 final workflow artifacts','all final Gate B/native/workspace/solver and Gate A QA results','canonical Gate D null reasons and final report/PR description']}
if reconciliation:
 result['final_closure_sha256']=reconciliation.get('final_closure_sha256')
 result['reconciliation_sha256']=hashlib.sha256(reconciliation_path.read_bytes()).hexdigest()
 result['scope']=reconciliation['method']
 result['known_remaining']=sorted({i['required_action'] for i in items if i.get('required_action')})
(HERE/'b7-review-requirements.json').write_text(json.dumps(result,indent=2)+'\n')
print('indexed',len(items),'requirements',sum(x['required'] for x in items),'states',{state:sum(x['state']==state for x in items) for state in ['proven','incomplete','weak','missing','context']})
