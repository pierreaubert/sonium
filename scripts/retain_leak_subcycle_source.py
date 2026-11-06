"""Retain converged numerical-source LEAK controls without native qualification."""
import argparse
import gzip
import json
from pathlib import Path
import shutil

from audit_leak_source_subcycle import audit
from diagnose_qbat_transient import sha


def retain(root, destination, goldens):
    result = audit(root, full=True)
    if not result['all_source_convergence_requirements_pass']:
        raise ValueError('All36 original histories must converge at the established1% source limit')
    if destination.exists():
        raise ValueError('Source provenance destination already exists')
    plans = []
    for law in [19,58]:
        for level in ['coarse','fine']:
            run = root/f'full-{level}-law{law}'
            job = json.loads((run/'job.json').read_text())
            source = run/'output'/'miniqa'/(job['case']+'.json')
            document = json.loads(source.read_text())
            target = goldens/job['case'].split('/')[-1]/f'source_subcycle_v1_{level}.json.gz'
            if target.exists() or document['meta']['normal_termination'] is not True:
                raise ValueError('Unused archive and normally terminated source controls required')
            plans.append((run,job,source,target,level,law))
    destination.mkdir(parents=True)
    shutil.copy2(root/'gas_subcycle.patch',destination/'gas_subcycle.patch')
    shutil.copy2(root/'patch-provenance.json',destination/'variant_provenance.json')
    shutil.copy2(root/'prefix-consistency-kernel-checked.json',destination/'prefix_validation.json')
    shutil.copy2(root/'prefix-physical-identity.json',destination/'prefix_physical_identity.json')
    reports = []
    for run,job,source,target,level,law in plans:
        target.parent.mkdir(parents=True,exist_ok=True)
        raw = source.read_bytes()
        archive = gzip.compress(raw,mtime=0)
        with target.open('xb') as stream:
            stream.write(archive)
        if gzip.decompress(target.read_bytes()) != raw:
            raise ValueError('Every source epoch and original value must remain byte-identical')
        engine = run/'miniqa'/job['case']/'data'/'RBPLI_0001.rad'
        retained_deck = destination/f'law{law}_{level}_engine.rad'
        shutil.copy2(engine,retained_deck)
        reports.append(dict(case=job['case'],level=level,reference=str(target),
                            reference_sha256=sha(target),raw_reference_sha256=sha(source),
                            engine_deck=str(retained_deck),engine_deck_sha256=sha(engine),
                            executed_job=job,executed_job_sha256=sha(run/'job.json')))
    proof = dict(scope='Numerical-source controls only. Original physical inputs and every recorded '
                 'epoch/value retained. The pinned-source thermal and outlet-flow kernels are unchanged; '
                 'the explicit source subcycling controller is a declared numerical variant. '
                 'Original-path histories are exactly preserved when disabled. All36 source histories '
                 'converge over END40 at1%+ABS1e-8. Extra0.1% source diagnostics remain recorded. '
                 'This does not establish native temporal/parity/work qualification or completion '
                 'of the separately running globally refined unmodified-engine controls.',
                 full_case_qualified=False,physical_work_certified=False,
                 unmodified_global_source_full_run_completion_claimed=False,
                 source_variant_has_converged=True,source_engine_code_is_unmodified=False,
                 source_validation=result,references=reports,
                 artifact_sha256={p.name:sha(p) for p in destination.iterdir() if p.is_file()},
                 retention_script_sha256=sha(Path(__file__)))
    (destination/'validation.json').write_text(json.dumps(proof,indent=2,allow_nan=False)+'\n')
    return proof


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('destination',type=Path)
    parser.add_argument('goldens',type=Path)
    args = parser.parse_args()
    result = retain(args.root,args.destination,args.goldens)
    print('Retained',len(result['references']),'complete source controls; native qualification remains pending')
