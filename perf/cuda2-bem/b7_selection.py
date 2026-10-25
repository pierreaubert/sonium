#!/usr/bin/env python3
"""Calibrate a restricted prepared-operator model and audit held-out geometry."""
import hashlib
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
source=HERE/'b2-results.json'
raw=json.loads(source.read_text())
records=[r for r in raw['native'] if r.get('orientation')=='forward' and len(r.get('rows',[]))==4]
train={r['N']:r for r in records if r['geometry']=='sphere' and r['N'] in [80,1280]}
assert len(train)==2
held=[r for r in records if r['geometry']!='sphere']
models=[]
validation=[]
for rhs in [1,4,16,64]:
    for arm,key in [('legacy','legacy_ms'),('packed','packed_ms')]:
        lo,hi=train[80],train[1280]
        x0,x1=lo['packed_preparation_pool_bytes'],hi['packed_preparation_pool_bytes']
        y0=next(row[key] for row in lo['rows'] if row['rhs']==rhs)
        y1=next(row[key] for row in hi['rows'] if row['rhs']==rhs)
        slope=(y1-y0)/(x1-x0)
        intercept=y0-slope*x0
        models.append({'arm':arm,'nrhs':rhs,'intercept_ms':intercept,'ms_per_prepared_byte':slope,
                       'input_range_bytes':[x0,x1]})
        for fixture in held:
            x=fixture['packed_preparation_pool_bytes']
            actual=next(row[key] for row in fixture['rows'] if row['rhs']==rhs)
            predicted=intercept+slope*x
            relative=abs(predicted/actual-1)
            validation.append({'artifact':fixture['artifact'],'geometry':fixture['geometry'],'N':fixture['N'],
                'nrhs':rhs,'arm':arm,'predicted_apply_ms':predicted,'measured_apply_ms':actual,
                'relative_prediction_error':relative,'within_frozen_25pct_budget':relative<=.25})
passed=bool(validation) and all(row['within_frozen_25pct_budget'] for row in validation)
small=next(r for r in records if r['N']==20)
result={'schema':'sonium.cuda2-bem.selection-calibration/v1',
        'commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'input_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'training_artifacts':[train[n]['artifact'] for n in [80,1280]],
        'model':'per-RHS affine resident-action cost in actual prepared packed bytes; two training sizes, no extrapolation',
        'restrictions':{'backend':'native CUDA RTX PRO6000 Blackwell','dtype':'c64','kD':10,
                        'method':'same Hmatrix approximation, forward execution only','nrhs':[1,4,16,64],
                        'requires_preparation':True,'memory_scope':'pool-owned preparation, not whole driver/module peak'},
        'models':models,'held_out':validation,'held_out_budget':.25,'all_held_out_pass':passed,
        'out_of_domain_small_scalar':{'N':20,'actual_legacy_over_packed':small['rows'][0]['legacy_over_packed'],
                                    'decision':'retain explicit choice; do not extrapolate the model below training range'},
        'automatic_dispatch_promoted':False,
        'decision':('restricted diagnostic model only; full physical/workflow calibration still missing' if passed else
                    'no-go cost dispatch: held-out error exceeds frozen prediction budget'),
        'fallback':'report existing backend policy and exact admission notes through diagnose_execution; no predicted total time',
        'not_predicted':['compression ranks before construction','near-field fraction before construction','independent certification','field accuracy','field cost','frequency refresh','whole certified solve'],
        'reason':'resident operator times cannot calibrate all stages of time to a verified acoustic result; setup and certification can dominate'}
(HERE/'b7-selection.json').write_text(json.dumps(result,indent=2)+'\n')
print('held-out rows',len(validation),'pass',sum(row['within_frozen_25pct_budget'] for row in validation),'max relative error',max(row['relative_prediction_error'] for row in validation),'promotion',False)
