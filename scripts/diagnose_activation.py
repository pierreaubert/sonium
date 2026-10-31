"""Compare source-mapped ACTIV node/quad histories without promoting coverage."""
import argparse
import json
from pathlib import Path
from diagnose_python_tube import read, history_budget

ROOT = Path(__file__).resolve().parents[1] / 'crates/sonium-qa/goldens/miniqa-refined/OPTIONS/desacti/test2/version_5'


def mapped(run, spatial):
    quads = {str(q['id']): q for q in spatial['quads']}
    # QINIT2 -> INITIA -> ADD_MASS_STAT stores rho*area in MASS0_START;
    # HIST2 subtracts it from the physical ring mass, even without mass scaling.
    initial_area_mass = 0.
    for q in spatial['quads']:
        points = [spatial['nodes'][str(n)][1:] for n in q['nodes']]
        area = 0.5 * sum(points[i][0]*points[(i+1)%4][1] - points[(i+1)%4][0]*points[i][1] for i in range(4))
        rho = 2.77 if q['part'] == 1 else 7.89
        initial_area_mass += rho * area
    physical_mass = sum(spatial['nodal_mass'].values())
    result = []
    for sample in run['history']:
        values = {'KINETIC ENERGY': sample['kinetic'], 'INTERNAL ENERGY': sample['internal'], 'HOURGLASS ENERGY': sample['hourglass'],
                  'MASS': physical_mass,
                  'ADDED MASS': physical_mass - initial_area_mass,
                  'PERCENTAGE ADDED MASS': 100. * (physical_mass-initial_area_mass)/physical_mass,
                  # HIST2 global slot 23; original deck has no external work,
                  # rotation, tracked interface energy, or inlet/outlet flow.
                  'NO NAME': sample['kinetic'] + sample['internal'] + sample['hourglass']}
        values.update({'PLASTIC WORK': sample['plastic_work'],
                       'X-MOMENTUM': 0., 'Y-MOMENTUM': sample['momentum'][0],
                       'Z-MOMENTUM': sample['momentum'][1]})
        # Original TYPE3/5 interfaces do not accumulate HIST2 contact energies;
        # this deck has no imposed work, flow, rotational DOFs or springs.
        for name in ['CONTACT ENERGY', 'DAMPING CONTACT ENERGY',
                     'ELASTIC CONTACT ENERGY', 'FRICTIONAL CONTACT ENERGY',
                     'EXTERNAL WORK', 'INLET ENERGY', 'INLET MASS',
                     'OUTLET ENERGY', 'OUTLET MASS', 'ROTATION ENERGY', 'SPRING ENERGY']:
            values[name] = 0.
        for part, summary in sample['parts'].items():
            label = 'ALU 2024 T1' if part == '1' else 'acier 1006'
            suffix = '' if part == '1' else f' ~{int(part)-1}'
            fields = {'IE': summary['internal'], 'KE': summary['kinetic'],
                      'MASS': summary['mass'], 'HE': summary['hourglass'],
                      'XMOM': 0., 'YMOM': summary['momentum'][0],
                      'ZMOM': summary['momentum'][1], 'HEAT': 0., 'ERODED': 0.}
            for field, value in fields.items():
                values[f'{label} {field}{suffix}'] = value
        enabled = True
        for event in run['transitions']:
            if event['time'] <= sample['time']:
                enabled = event['enabled']
        for node, displacement in sample['node_displacement'].items():
            velocity = sample['node_velocity'][node]
            for i, value in enumerate([0., *displacement, 0., *velocity], 1):
                values[f'th_nodes {node} ~{i}'] = value
        for element, state in sample['elements'].items():
            quad = quads[element]
            v0 = quad['volume_per_radian']
            rho0 = 2.77 if quad['part'] == 1 else 7.89
            # THQUAD WWA 1:9,12:13: OFF, six stored stresses, EINT per
            # reference volume, current density, plastic strain, temperature.
            active = enabled or int(element) not in [904, 909, 914]
            fields = [float(active), *state['stress'], state['energy']/v0,
                      rho0*v0/state['volume'], state['material']['plastic_strain'],
                      state['material']['temperature']]
            for i, value in enumerate(fields, 1):
                values[f'th_2Dsolid {element} ~{i}'] = value
        result.append(values)
    return result


def diagnose(paths, reference_prefix="sampled_"):
    native = [read(p) for p in paths]
    reference = [read(ROOT / f'{reference_prefix}{level}_reference.json.gz') for level in ['coarse', 'fine']]
    spatial = read(ROOT/'native_spatial_admission.json.gz')['model']
    for run in native:
        if (run['end'],run['nodes'],run['quads'],run['independent_dofs']) != (1.017,1144,1020,2182):
            raise ValueError('original spatial/time scope changed')
    histories = [mapped(run,spatial) for run in native]
    names = set(histories[0][0])
    original = set(reference[0]['channels']) - {'TIME STEP'}
    if len(original) != 177 or names != original or any(set(s) != names for h in histories for s in h):
        raise ValueError('inconsistent physical channel mapping')
    channels = {}
    for name in sorted(names):
        nt = [[s['time'] for s in run['history']] for run in native]
        nv = [[s[name] for s in history] for history in histories]
        rt = [r['time'] for r in reference]
        rv = [r['channels'][name]['values'] for r in reference]
        row = dict(native_temporal_budget=history_budget(*[nt[0],nv[0],nt[1],nv[1]],.001),
                   external_temporal_budget=history_budget(*[rt[0],rv[0],rt[1],rv[1]],.01),
                   parity_budgets=[[history_budget(nt[i],nv[i],rt[j],rv[j],.01) for j in range(2)] for i in range(2)])
        row['passes'] = max(row['native_temporal_budget'],row['external_temporal_budget'],*[x for pair in row['parity_budgets'] for x in pair]) <= 1.
        channels[name] = row
    return dict(verified=False,description='All original physical channels mapped; diagnostic only until convergence, parity and the independent work audit pass.',mapped_channels=len(names),original_physical_channels=len(original),unmapped_channels=sorted(original-names),passing=sum(r['passes'] for r in channels.values()),channels=channels)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native',nargs=2,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--reference-prefix',default='sampled_')
    args = parser.parse_args()
    report = diagnose(args.native,args.reference_prefix)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(f"{report['passing']}/{report['mapped_channels']} mapped channels pass; {len(report['unmapped_channels'])} remain unmapped")
