"""Check source subcycling consistency without granting case qualification."""
import argparse
import json
from pathlib import Path
import subprocess

from diagnose_qbat_transient import budget, series, sha
from snapshot_leak_source_prefix import ENGINE, PIN


def compare(a, b, relative, end):
    names = set(a['channels'])-{'TIME STEP'}
    if (a['case'] != b['case'] or len(names) != 36
            or names != set(b['channels'])-{'TIME STEP'}
            or min(a['time'][-1], b['time'][-1]) < end-1e-8):
        raise ValueError('All36 matching physical histories through requested endpoint required')
    values = {name:budget(series(a['time'], a['channels'][name]['values']),
                          series(b['time'], b['channels'][name]['values']), relative)
              for name in sorted(names)}
    return dict(passed_histories=sum(value <= 1. for value in values.values()),
                relative_tolerance=relative, absolute_rms_tolerance=1e-8, budgets=values)


def exact(a, b):
    return a['time'] == b['time'] and a['channels'] == b['channels']


def audit(root, *, full=False, source_root=Path('target/opencourant-gas-subcycle')):
    artifacts = {}

    def load(path):
        artifacts[str(path)] = sha(path)
        return json.loads(path.read_text())

    provenance = load(root/'patch-provenance.json')
    if (provenance['base_commit'] != PIN
            or provenance['original_thermal_kernel_unchanged'] is not True
            or provenance['original_outlet_flow_kernel_unchanged'] is not True
            or sha(root/'gas_subcycle.patch') != provenance['patch_sha256']):
        raise ValueError('Recorded original thermal and outlet kernels required')
    thermal = source_root/'engine/source/airbag/airbaga1.F'
    outlet = source_root/'engine/source/airbag/airbagb1.F'
    if sha(thermal) != provenance['thermal_kernel_sha256']:
        raise ValueError('Original thermal kernel changed')
    original_thermal = subprocess.check_output(['git','show',PIN+':engine/source/airbag/airbaga1.F'],cwd=source_root)
    original_outlet = subprocess.check_output(['git','show',PIN+':engine/source/airbag/airbagb1.F'],cwd=source_root)
    marker = b'C  COMPUTE MASS FLOW RATE OUT : ISENTROPIC MODEL'
    if (thermal.read_bytes() != original_thermal or marker not in original_outlet
            or marker not in outlet.read_bytes()
            or original_outlet[original_outlet.index(marker):]
                != outlet.read_bytes()[outlet.read_bytes().index(marker):]):
        raise ValueError('Original thermal and complete outlet arithmetic must remain byte-identical')
    for name,digest in provenance['modified_source_sha256'].items():
        if sha(source_root/name) != digest:
            raise ValueError('Compiled variant source identity changed')

    def run(name, law, end, macro, gas, engine):
        path = root/name
        job = load(path/'job.json')
        case = f'LOIS/LEAK_MAT/run2_LAW{law}_quads'
        if (job['case'] != case or job['complete'] is not True or job['normal_exit'] != 0
                or job['end'] != end or job['macro_dt'] != macro or job['gas_dt'] != gas
                or job['executable_sha256']['engine_linux64_gf'] != engine
                or job['full_case_qualified'] is not False
                or job['physical_work_certified'] is not False):
            raise ValueError('Normally completed matching numerical source experiment required')
        for name,digest in job['executable_sha256'].items():
            if sha(path/'exec'/name) != digest:
                raise ValueError('Executed source binary changed')
        for name,digest in job['executed_input_sha256'].items():
            if sha(path/'miniqa'/case/'data'/name) != digest:
                raise ValueError('Executed source input changed')
        doc = load(path/'output'/'miniqa'/Path(case+'.json'))
        if doc['case'] != case or len(doc['channels']) != 37 or doc['time'][0] != 0.:
            raise ValueError('Every original recorded channel required')
        return doc

    variant = provenance['compiled_variant_sha256']
    laws = {}
    for law in [19,58]:
        original = run(f'default-pinned-law{law}',law,40.,None,None,ENGINE)
        defaults = {}
        for name,engine in [('rebuilt',sha(root/'baseline'/'engine_linux64_gf')),
                            ('variant',variant)]:
            defaults[name] = exact(original,run(f'default-{name}-law{law}',law,40.,None,None,engine))
        if not all(defaults.values()):
            raise ValueError('Disabled variant must preserve all37 original histories exactly')
        end = 40. if full else .1
        prefix = 'full' if full else 'prefix'
        coarse = run(f'{prefix}-coarse-law{law}',law,end,3.125e-5,1.25e-7,variant)
        fine = run(f'{prefix}-fine-law{law}',law,end,1.5625e-5,6.25e-8,variant)
        comparisons = {'source_convergence':compare(coarse,fine,.01,end),
                       'joint_refinement':compare(coarse,fine,.001,end)}
        if not full:
            structural = run(f'prefix-structural-law{law}',law,end,1.5625e-5,1.25e-7,variant)
            comparisons['structural_refinement'] = compare(coarse,structural,.001,end)
            comparisons['gas_refinement'] = compare(structural,fine,.001,end)
            globals = [load(root/f'global-prefix-law{law}-{level}'/'reference.json')
                       for level in ['coarse','fine']]
            comparisons['global_refinement'] = compare(*globals,.01,end)
            for level,doc in [('coarse',coarse),('fine',fine),('structural',structural)]:
                for i,reference in enumerate(globals):
                    comparisons[f'{level}_global_{i}'] = compare(doc,reference,.01,end)
        laws[str(law)] = dict(default_all37_exact=defaults,
                              default_last_observation=original['time'][-1], comparisons=comparisons)
    single = [run('single-step-'+name+'-law19',19,.1,3.125e-5,gas,engine)
              for name,gas,engine in [('pinned',None,ENGINE),('variant',3.125e-5,variant)]]
    if not exact(*single):
        raise ValueError('One gas step must retain all37 original histories exactly')
    return dict(scope='Source-only consistency; native parity and independent work required separately.',
                full_case_qualified=False,physical_work_certified=False,end=40. if full else .1,
                laws=laws,single_step_all37_exact=True,artifacts=artifacts,
                all_source_convergence_requirements_pass=all(
                    law['comparisons']['source_convergence']['passed_histories']==36
                    for law in laws.values()),
                all_comparisons_pass=all(c['passed_histories']==36
                                        for law in laws.values() for c in law['comparisons'].values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--source-root',type=Path,default=Path('target/opencourant-gas-subcycle'))
    args = parser.parse_args()
    result = audit(args.root,full=args.full,source_root=args.source_root)
    with args.output.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print('All comparisons pass:',result['all_comparisons_pass'])
