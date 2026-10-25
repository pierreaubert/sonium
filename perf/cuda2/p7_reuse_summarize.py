#!/usr/bin/env python3
"""Report observed cold-session reuse counts without new performance promotion."""
import argparse
import json
from pathlib import Path

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('files',nargs='+',type=Path)
args=parser.parse_args()
rows=[]
for path in args.files:
    source=json.loads(path.read_text())
    for case in source['rows']:
        comparisons=case['repeat_count_comparisons']
        for changed in [False,True]:
            observed=[]
            for count in [1,10,100]:
                pair=[item for item in comparisons if item['repeat_count']==count and item['changed_rhs']==changed]
                if len(pair)!=2 or {item['candidate'] for item in pair}!={False,True}:
                    raise ValueError('missing repeated-solve comparison')
                baseline=next(item for item in pair if not item['candidate'])
                candidate=next(item for item in pair if item['candidate'])
                if not all(item['all_results_independently_host_certified'] for item in pair):
                    raise ValueError('uncertified repeated-solve comparison')
                observed.append(count if candidate['cold_session_wall_ms']<baseline['cold_session_wall_ms'] else None)
                rows.append({'task_id':'P7','family':case['family'],'n':case['n'],'fixture_hash':case['fixture_hash'],'changed_rhs':changed,'repeat_count':count,'baseline':baseline,'candidate':candidate,'cold_session_wall_ratio':baseline['cold_session_wall_ms']/candidate['cold_session_wall_ms'],'scope':'actual fresh-session preparation plus N host solves, shared warm backend; assembly/context excluded','uncertainty':None,'decision':'diagnostic_single_trial_no_new_promotion','raw_samples':str(path)})
            for row in rows[-3:]:
                row['first_observed_lower_candidate_wall_count']=next((count for count in observed if count is not None),None)
                row['break_even_note']='observed only at sampled counts1/10/100; not a statistical threshold or formula'
print(json.dumps({'schema':'sonium.cuda2.p7.reuse/v1','rows':rows},indent=2))
