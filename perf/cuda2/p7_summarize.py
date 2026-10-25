#!/usr/bin/env python3
"""Summarize paired public FEM application comparisons without broad promotion."""
import argparse
import json
from pathlib import Path
from math import ceil
from p5_summarize import summarize

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('files',nargs='+',type=Path)
args=parser.parse_args()
rows=[]
for path in args.files:
    source=json.loads(path.read_text())
    for case in source['rows']:
        for timing in ['resident_ms','application_ms']:
            evidence=summarize([{**sample,'solve_ms':sample[timing]} for sample in case['samples']])
            extra=case['candidate_setup_ms']-case['baseline_setup_ms']
            saving=evidence['baseline_median_ms']-evidence['candidate_median_ms']
            evidence.update({key:case[key] for key in ['task_id','family','fixture_hash','n','nnz','dtype','preconditioner','tolerance','max_iterations','restart','baseline_setup_ms','candidate_setup_ms']})
            evidence.update({'timing_scope':timing,'raw_samples':str(path),'subdivisions':source['subdivisions'],'assembly_ms':source['assembly_ms'],'setup_break_even_repeats':ceil(extra/saving) if extra>0 and saving>0 else (0 if extra<=0 and saving>0 else None),'true_relative_residual':max(s['true_relative_residual'] for s in case['samples']),'backward_error':max(s['backward_error'] for s in case['samples']),'automatic_dispatch_promoted':False,'warm_device_allocation_operations':max(s['device_allocation_operations'] for s in case['samples'])})
            rows.append(evidence)
print(json.dumps({'schema':'sonium.cuda2.p7.summary/v1','rows':rows},indent=2))
