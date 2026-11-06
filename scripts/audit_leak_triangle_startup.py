"""Verify observational TR3 startup data against the original short source run."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ENGINE='9e2a9c0a674765c20d997f2205431477ad871839268f26b46b700bca3d2b20df'
STARTER='902f140a04273969dc9bcbcc3a072bb5939e61527ebe14c0d5cd0698135858ab'


def audit(original,instrumented,trace,output):
    a=json.loads(original.read_text());b=json.loads(instrumented.read_text())
    if a['meta']['exe_sha256']['engine']!=ENGINE:raise ValueError('Original engine changed')
    for doc in [a,b]:
        if not doc['meta']['normal_termination'] or doc['meta']['deck_sha256']['starter']!=STARTER:raise ValueError('Startup run identity/termination')
    if a['meta']['deck_sha256']!=b['meta']['deck_sha256']:raise ValueError('Observational run inputs differ')
    if a['time']!=b['time'] or a['channels']!=b['channels']:raise ValueError('Instrumentation changed decoded source histories')
    if len(a['time'])!=5 or len(a['channels'])!=37:raise ValueError('Startup sample coverage changed')
    fixture=json.loads(Path('crates/sonium-fem/tests/fixtures/fabric_triangle_reference_source.json').read_text())
    ids={c['element'] for c in fixture['controls'] if c['element'] is not None}
    if len(ids)!=24:raise ValueError('Original triangle identity set')
    rows=[list(map(float,l.split())) for l in trace.read_text().splitlines()]
    if len(rows)!=144 or any(len(r)!=18 or not all(map(math.isfinite,r)) for r in rows):raise ValueError('Incomplete startup trace')
    summaries=[]
    for label in [0,1]:
        for cycle in [0,1,2]:
            records=[r for r in rows if r[0]==label and r[1]==cycle]
            if len(records)!=24 or {int(r[5]) for r in records}!=ids:raise ValueError('Incomplete triangle stage coverage')
            if any(r[3]!=1 or r[4]!=11 for r in records):raise ValueError('Unexpected integration point or processed formulation')
            summaries.append(dict(stage='before_material' if label==0 else 'before_internal_force',cycle=cycle,triangles=24,
                                  max_abs_strain=max(abs(x) for r in records for x in r[6:9]),
                                  max_abs_shell_stress=max(abs(x) for r in records for x in r[12:15]),
                                  max_abs_reference_offset=max(abs(x) for r in records for x in r[15:18])))
    result=dict(full_case_qualified=False,physical_work_certified=False,scope='Short END0.05 source startup observation only. Original physical starter/reference unchanged. All185 decoded history values and5 times match the original engine exactly.',
                original_triangles=24,selected_formulation='ISH3N=2 TR3/C3FORC3',processed_ismstr=11,integration_points=1,
                supersedes='Prior DKT-based claims about the active LEAK triangle path. DKT controls remain independent operator evidence only.',
                samples=5,histories=37,compared_history_fields=185,trace_records=144,
                trace_columns=['stage','cycle','DT1','integration_point','processed_ISMSTR','element_id','global_strain_xx','global_strain_yy','global_strain_xy','material_strain_xx','material_strain_yy','material_strain_xy','shell_stress_xx','shell_stress_yy','shell_stress_xy','reference_stress_xx','reference_stress_yy','reference_stress_xy'],
                observations=summaries,original_engine_sha256=ENGINE,instrumented_engine_sha256=b['meta']['exe_sha256']['engine'],
                artifacts=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [original,instrumented,trace]],
                remaining='Implement/validate selected TR3 reference,kinematic,strain,force and numerical stabilization paths. DKT runtime rules and three-point history must not be substituted.')
    output.write_text(json.dumps(result,indent=2)+'\n')
    print('24 TR3 triangles confirmed;144 startup records;185 original-engine history values unchanged')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['original','instrumented','trace','output']:p.add_argument(n,type=Path)
    a=p.parse_args();audit(a.original,a.instrumented,a.trace,a.output)
