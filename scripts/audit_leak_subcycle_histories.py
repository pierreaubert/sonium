"""Audit all full-duration LEAK histories against declared numerical-source controls."""
import argparse
import gzip
import json
from pathlib import Path

from diagnose_leak_source import STARTERS,REFERENCE_STATE,QADIAGS
from diagnose_qbat_transient import budget,series,sha
from audit_leak_multirate_gas_work import validate_interval

PROOF = Path('crates/sonium-qa/decks/leak_mat_original/source_subcycle_v1/validation.json')
PROOF_SHA = '1487e899d65b289b966373580d82219d5c14cc93c3ea434c77d79469f92df5d7'
CAPS = [('coarse',3.125e-5,1.25e-7),('fine',1.5625e-5,6.25e-8)]


def audit(root,law):
    if law not in ['law19','law58'] or sha(PROOF)!=PROOF_SHA:
        raise ValueError('Original LEAK law and admitted declared source provenance required')
    case='LOIS/LEAK_MAT/run2_LAW'+law[3:]+'_quads'
    proof=json.loads(PROOF.read_text())
    if (proof['full_case_qualified'] is not False or proof['source_engine_code_is_unmodified'] is not False
            or proof['source_variant_has_converged'] is not True):
        raise ValueError('Declared converged numerical variant cannot inherit native qualification')
    manifest=json.loads((root/'manifest.json').read_text())
    if len(manifest['source_sha256'])<700:
        raise ValueError('Frozen native source snapshot required')
    for name,digest in manifest['source_sha256'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or sha(root/'source'/name)!=digest:
            raise ValueError('Frozen native source changed')
    executable=root/('native-'+law)
    if sha(executable)!=manifest['executable_sha256'][law]:
        raise ValueError('Frozen native executable changed')
    observed,references,artifacts=[],[],{}
    for level,h,g in CAPS:
        entries=[r for r in proof['references'] if r['case']==case and r['level']==level]
        if len(entries)!=1:
            raise ValueError('Matching declared full source level required')
        reference=entries[0];path=Path(reference['reference'])
        if sha(path)!=reference['reference_sha256']:
            raise ValueError('Retained source archive changed')
        doc=json.loads(gzip.decompress(path.read_bytes()))
        if (doc['case']!=case or doc['meta']['normal_termination'] is not True
                or doc['meta']['deck_sha256']['starter']!=STARTERS[case]
                or len(doc['time'])!=40001 or doc['time'][-1]<40.
                or doc['time'][-1]>40.+h):
            raise ValueError('Complete original-input source observations required')
        channels={n:series(doc['time'],v['values']) for n,v in doc['channels'].items() if n!='TIME STEP'}
        if len(channels)!=36 or (references and channels.keys()!=references[0].keys()):
            raise ValueError('All36 original source histories required')
        references.append(channels);artifacts[str(path)]=sha(path)
        run=root/law/level;job=json.loads((run/'job.json').read_text())
        if (job['case']!=case or job['level']!=level or job['end']!=40.
                or job['structural_dt']!=h or job['gas_dt']!=g
                or job['executable_sha256']!=manifest['executable_sha256'][law]
                or job['complete'] is not True or job['normal_exit']!=0
                or job['source_response_drives_motion'] is not False
                or job['full_case_qualified'] is not False or job['physical_work_certified'] is not False
                or job['environment']!={'RAYON_NUM_THREADS':'1'}):
            raise ValueError('Both normally completed independent native refinements required')
        inputs={Path(n).name:v for n,v in job['physical_input_sha256'].items()}
        if any(inputs.get(n)!=v for n,v in {'RBPLI_0000.rad':STARTERS[case],
                'REFSTA_file':REFERENCE_STATE,'qadiags.inc':QADIAGS}.items()):
            raise ValueError('Original native physical scope changed')
        if any(sha(Path(n))!=v for n,v in job['physical_input_sha256'].items()):
            raise ValueError('Executed native physical input changed')
        text=(run/'summary.log').read_text();summary=json.loads(text.splitlines()[0])
        validate_interval(summary['maximum_structural_dt'],h,40.)
        if ('SUCCESS: diagnostic gas subcycling completed' not in text
                or summary['end']!=40. or summary['case']!=case.split('/')[-1]
                or summary['structural_steps']!=round(40./h)
                or not 0.<=summary['maximum_geometry_mismatch']<=1e-13):
            raise ValueError('Complete original duration and genuine native refinement required')
        history=run/'history.jsonl';rows=[json.loads(line) for line in history.read_text().splitlines()]
        times=[r['time'] for r in rows]
        if (len(rows)!=40001 or times[0]!=0. or times[-1]!=40.
                or any(set(r['original_histories'])!=set(channels)
                       or r['full_case_qualified'] is not False or r['physical_work_certified'] is not False
                       for r in rows)):
            raise ValueError('Every original native history and END40 observation required')
        observed.append({n:series(times,[r['original_histories'][n] for r in rows]) for n in channels})
        for p in [run/'job.json',run/'summary.log',history]:artifacts[str(p)]=sha(p)
    comparisons={}
    for label,a,b,tolerance in [('source_convergence',*references,.01),
        ('native_convergence',*observed,.001)]+[(f'native_{i}_source_{j}',observed[i],references[j],.01)
        for i in range(2) for j in range(2)]:
        values={n:budget(a[n],b[n],tolerance) for n in sorted(a)}
        comparisons[label]=dict(passed_histories=sum(v<=1. for v in values.values()),
            physical_histories=36,relative_tolerance=tolerance,absolute_rms_tolerance=1e-8,budgets=values)
    return dict(case=case,end=40.,full_case_qualified=False,physical_work_certified=False,
        independent_coupled_work_included=False,source_provenance_sha256=PROOF_SHA,
        passed_all_history_checks=all(v['passed_histories']==36 for v in comparisons.values()),
        comparisons=comparisons,artifacts=artifacts,
        scope='All216 full-duration history budgets with unchanged1% source/cross,0.1% native and ABS1e-8. '
              'Source is the explicitly declared numerical subcycling variant. Independent full work '
              'and permanent native gate qualification remain separate.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('law',choices=['law19','law58'])
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    result=audit(args.root,args.law)
    with args.output.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print({k:v['passed_histories'] for k,v in result['comparisons'].items()})
