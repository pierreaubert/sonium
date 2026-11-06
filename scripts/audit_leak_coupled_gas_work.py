"""Verify full original coupled gas-ledger execution without case promotion."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(summary):
    if (summary['end'] != 40. or summary['nodes'] != 602 or summary['shells'] != 612
            or summary['full_case_qualified'] is not False
            or summary['physical_work_certified'] is not False):
        raise ValueError('Complete unqualified original physical model required')
    gas, nodal = summary['gas_work'], summary['nodal_work']
    if (type(summary['steps']) is not int or summary['steps'] <= 0
            or type(gas['steps']) is not int or type(nodal['steps']) is not int
            or gas['steps'] != summary['steps'] or nodal['steps'] != summary['steps']):
        raise ValueError('Every actual gas and constrained nodal update required')
    required = {'steps', 'exact_internal_energy_change', 'injection_enthalpy', 'outlet_enthalpy',
        'absolute_pressure_volume_work', 'raw_first_law_residual', 'caloric_linearization_defect',
        'component_closure', 'worst_scaled_component_closure', 'worst_species_mass_error'}
    if set(gas) != required or any(type(v) not in (int, float) or not math.isfinite(v)
                                    for v in gas.values()):
        raise ValueError('Finite complete caloric accounting required')
    if (not 0. <= gas['worst_scaled_component_closure'] <= 1e-10
            or not 0. <= gas['worst_species_mass_error'] <= 1e-14):
        raise ValueError('Local independent caloric components or species mass fail')
    # Global checks guard serialization/accumulation. The local operator has
    # already derived the defect from the caloric polynomial at every update.
    throughput = max(1.,abs(gas['injection_enthalpy']),abs(gas['outlet_enthalpy']),
                     abs(gas['absolute_pressure_volume_work']))
    raw = math.fsum([gas['exact_internal_energy_change'], -gas['injection_enthalpy'],
                    gas['outlet_enthalpy'],gas['absolute_pressure_volume_work']])
    if (abs(raw-gas['raw_first_law_residual'])/throughput > 1e-10
            or abs(gas['raw_first_law_residual']-gas['caloric_linearization_defect']
                   -gas['component_closure'])/throughput > 1e-10
            or abs(gas['component_closure'])/throughput > 1e-10):
        raise ValueError('Accumulated caloric components do not close')
    return gas


def audit(root, baseline):
    results = {}
    for law in ('law19','law58'):
        run = root/law
        job = json.loads((run/'job.json').read_text())
        previous = json.loads((baseline/law/'job.json').read_text())
        if (job['case'] != previous['case'] or job['end'] != 40.
                or job['maximum_dt'] != 1. or job['timestep_factor'] != 0.8999999761581421
                or job['complete'] is not True or job['normal_exit'] != 0
                or job['gas_work_audit'] is not True or job['nodal_work_audit'] is not True
                or job['full_case_qualified'] is not False
                or job['physical_work_certified'] is not False
                or job['source_response_drives_motion'] is not False):
            raise ValueError('Complete original adaptive independent gas execution required')
        if (job['input_sha256'] != previous['input_sha256']
                or any(sha(Path(name)) != digest for name,digest in job['input_sha256'].items())
                or sha(Path(job['executable'])) != job['executable_sha256']):
            raise ValueError('Original executed inputs or frozen binary changed')
        snapshot = Path(job['snapshot'])
        if (len(job['source_sha256']) < 770
                or any(Path(name).is_absolute() or '..' in Path(name).parts
                       or sha(snapshot/name) != digest for name,digest in job['source_sha256'].items())):
            raise ValueError('Complete frozen source snapshot required')
        history = Path(job['history'])
        digest = sha(history)
        if (digest != previous['history_sha256'] or sha(Path(previous['history'])) != digest):
            raise ValueError('Auditing changed complete native trajectory')
        text = (run/'summary.log').read_text()
        summary,_ = json.JSONDecoder().raw_decode(text)
        if 'SUCCESS:' not in text:
            raise ValueError('Missing normal completion marker')
        gas = validate(summary)
        rows = [json.loads(line) for line in history.read_text().splitlines()]
        if (rows[0]['time'] != 0. or rows[-1]['time'] != 40.
                or len(rows) != summary['steps']+1
                or any(len(row['original_histories']) != 36 for row in rows)):
            raise ValueError('Complete unchanged every-epoch physical histories required')
        results[job['case']] = dict(steps=summary['steps'],history_sha256=digest,
            history_samples=len(rows),trajectory_byte_identical=True,gas_work=gas,
            job=str(run/'job.json'),job_sha256=sha(run/'job.json'),
            executable_sha256=job['executable_sha256'],summary_sha256=sha(run/'summary.log'),
            frozen_source_files=len(job['source_sha256']))
    return dict(verified=True,full_case_qualified=False,physical_work_certified=False,
        source_response_drives_motion=False,results=results,
        scope='Fresh complete original adaptive END40 coupled trajectories: every gas update '
        'independently accounts exact caloric energy, injection, consumed species enthalpy and '
        'absolute pressure work, retaining the analytically integrated temperature-linearization '
        'defect. All36 original histories are byte-identical to the prior full runs. Mechanical, '
        'contact and gas-to-shell work closure and temporal qualification remain incomplete.')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    result=audit(args.root,args.baseline)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({case:r['gas_work']['worst_scaled_component_closure'] for case,r in result['results'].items()})
