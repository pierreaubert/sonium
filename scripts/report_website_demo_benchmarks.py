#!/usr/bin/env python3
"""Combine recorded movie benchmark evidence without launching simulations."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


DEFAULT_SOURCES = ('controlled-ilu', 'full-cpu-64', 'arch-full-cpu-64', 'remaining-cpu-64')
GPU_SCOPE = {
    'motor': 'Linear solves; assembly and nonlinear iteration on CPU.',
    'taylor-green': 'Retained CUDA BDF linear solves; assembly on CPU.',
    'arch': 'Shell forces, material history and explicit integration on CUDA.',
    'room-wave': 'Resident wave stepping; mesh setup and export on CPU.',
    'plate-modes': 'Stiffness block products on CUDA; LOBPCG on CPU.',
    'necking': 'Material/traction solves and element assembly on CUDA; global Newton, explicit integration and continuation control on CPU.',
    'propeller-noise': 'Resident wave stepping; mesh setup and export on CPU.',
    'thermal-spreading': 'CUDA linear solves; assembly on CPU.',
    'melting-plate': 'CUDA linear solves; nonlinear iteration/assembly on CPU.',
    'sloshing-tank': 'BDF momentum solves and block preconditioning (ILUT or diagonal pressure recovery) on CUDA; phase-field solve, assembly and factor setup on CPU.',
    'sloshing-turbulent': 'BDF momentum solves and block preconditioning (ILUT or diagonal pressure recovery) on CUDA; phase-field solve, assembly and factor setup on CPU.',
    'cylinder-wake': 'Retained CUDA BDF linear solves; assembly on CPU.',
    'cylinder-mach1': 'Resident native CUDA DG time integration.',
    'naca0012': 'Resident native CUDA DG time integration.',
    'crush': 'Material history, Q4 local forces and projection on CUDA; geometry, scatter, contact and integration on CPU.',
}


def complete(run: dict | None) -> bool:
    return bool(run and run.get('returncode') == 0 and run.get('manifest')
                and run.get('frames', 0) > 0 and not run.get('timed_out'))


def cuda_proven(run: dict | None) -> bool:
    return bool(complete(run) and 'Cuda' in run.get('reported_backends', [])
                and run.get('fallback_count') == 0)


def comparison_recorded(case: dict) -> bool:
    if case.get('physics_validation', {}).get('status') == 'failed':
        return False
    comparison = case.get('comparison', {})
    fields = comparison.get('fields', {})
    return bool(not comparison.get('error') and comparison.get('frames_compared', 0) > 0
                and fields and all(math.isfinite(v.get('max_relative_l2', math.inf))
                                   and math.isfinite(v.get('max_absolute', math.inf))
                                   for v in fields.values()))


def threads(case: dict, backend: str) -> int:
    return case.get('runs', {}).get(backend, {}).get('threads', case.get('threads', 0))


def score(case: dict) -> tuple:
    runs = case.get('runs', {})
    paired = complete(runs.get('cpu')) and cuda_proven(runs.get('cuda'))
    timing_valid = all(r.get('timing_valid', True) for r in runs.values())
    return (paired and comparison_recorded(case) and timing_valid, paired, cuda_proven(runs.get('cuda')),
            bool(runs.get('cpu')), threads(case, 'cpu'))


def duration(run: dict | None) -> str:
    if not run:
        return 'pending'
    suffix = ' (interrupted)' if run.get('intentional_interruption') else ' (timeout)' if run.get('timed_out') else ' (failed)' if run.get('returncode') else ''
    return f"{run['wall_seconds']:.3f}{suffix}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--mesh-scale', type=int, default=2, choices=range(1, 5))
    parser.add_argument('--source', action='append', help='Result subdirectory; repeat to override the defaults')
    args = parser.parse_args()
    root = args.root.resolve()
    roster = json.loads((Path(__file__).resolve().parent / 'website_demo_meshes.json').read_text())
    candidates = {demo: [] for demo in roster}
    for source in args.source or DEFAULT_SOURCES:
        path = root / source / 'results.json'
        if not path.exists():
            continue
        for case in json.loads(path.read_text()):
            if case['demo'] in candidates and case.get('mesh_scale') == args.mesh_scale:
                validation = path.parent / case['demo'] / 'physics-validation.json'
                if validation.exists():
                    case['physics_validation'] = json.loads(validation.read_text())
                candidates[case['demo']].append(dict(case, source_results=str(path)))

    lines = [
        '# Movie simulation CPU/GPU measurements', '',
        f'Single release run per backend at mesh refinement {args.mesh_scale}× per spatial axis. '
        'Times include simulation setup and VTU export; Cargo builds, Blender rendering and ffmpeg encoding are excluded.', '',
        'Timings compare the implemented CPU and CUDA routes, including their solver and kernel choices.', '',
        'The table prefers completed comparisons with the largest CPU thread budget. '
        'GPU host threads are shown separately. An 8-thread baseline is preliminary on this 64-core machine. '
        'Thread budgets are limits, not measured concurrency; per-run CPU user/system times record actual CPU work. '
        'Field differences are measurements, not an automatic accuracy acceptance gate.', '',
        'New CUDA runs sample other CUDA contexts about every two seconds. '
        'Observed overlap or monitoring errors suppress the speedup ratio until an isolated rerun.', '',
        '| Demo | CPU seconds | CPU thread budget | GPU seconds | GPU host thread budget | CPU / GPU | Largest field relative L2 difference | Evidence |',
        '|---|---:|---:|---:|---:|---:|---:|---|',
    ]
    selected = []
    for demo, choices in candidates.items():
        if not choices:
            lines.append(f'| {demo} | pending | — | pending | — | — | — | full run pending |')
            continue
        case = max(choices, key=score)
        cpu, cuda = (case['runs'].get(b) for b in ('cpu', 'cuda'))
        paired = complete(cpu) and cuda_proven(cuda)
        compared = comparison_recorded(case)
        timing_valid = all(r.get('timing_valid', True) for r in case['runs'].values())
        ratio = f"{cpu['wall_seconds']/cuda['wall_seconds']:.3f}×" if paired and compared and timing_valid else '—'
        error = max((v['max_relative_l2'] for v in case['comparison']['fields'].values()), default=0.0) if compared else None
        source = Path(case['source_results']).relative_to(root)
        evidence = 'frames compared' if paired and compared else 'comparison pending' if cuda_proven(cuda) else 'CUDA execution unverified'
        if case.get('comparison', {}).get('error'):
            evidence = 'frame comparison failed'
        if case.get('physics_validation', {}).get('status') == 'failed':
            evidence = 'physics validation failed'
        if any(r.get('intentional_interruption') for r in case['runs'].values()):
            evidence = 'intentionally interrupted; pending'
        aligned = case.get('physics_validation', {}).get('aligned_comparison')
        if compared and case.get('physics_validation', {}).get('status') == 'passed' and aligned:
            error = max(v for k, v in aligned.items() if k.endswith('relative_l2'))
            evidence = 'mode signs aligned'
            source = Path(case['source_results']).parent.relative_to(root) / demo / 'physics-validation.json'
        if not timing_valid:
            evidence += '; isolated timing required'
        lines.append(f"| {demo} | {duration(cpu)} | {threads(case, 'cpu') if cpu else '—'} | "
                     f"{duration(cuda)} | {threads(case, 'cuda') if cuda else '—'} | {ratio} | "
                     f"{f'{error:.3e}' if error is not None else '—'} | [{evidence}]({source.as_posix()}) |")
        selected.append(case)

    for case in selected:
        validation = case.get('physics_validation', {})
        if validation.get('aligned_comparison'):
            lines.extend(['', f"`{case['demo']}`: one fixed sign per eigenmode aligns the rendered displacement shapes. "
                          'The table uses these aligned differences; raw differences remain in the original results. '
                          'Modal assurance is computed from the rendered vertical displacement; logged frequencies '
                          'are compared at their printed precision.'])

    budget_rows = []
    for demo, choices in candidates.items():
        budgets = sorted({threads(case, 'cpu') for case in choices})
        if len(budgets) < 2:
            continue
        for budget in budgets:
            case = max((case for case in choices if threads(case, 'cpu') == budget), key=score)
            cpu, cuda = (case['runs'].get(backend) for backend in ('cpu', 'cuda'))
            valid = (complete(cpu) and cuda_proven(cuda) and comparison_recorded(case)
                     and all(run.get('timing_valid', True) for run in case['runs'].values()))
            ratio = f"{cpu['wall_seconds']/cuda['wall_seconds']:.3f}×" if valid else '—'
            source = Path(case['source_results']).relative_to(root).as_posix()
            budget_rows.append(f"| {demo} | {budget} | {duration(cpu)} | "
                               f"{threads(case, 'cuda') if cuda else '—'} | {duration(cuda)} | "
                               f"{ratio} | [records]({source}) |")
    if budget_rows:
        lines.extend(['', '## CPU thread budget comparisons', '',
                      'Both CPU budgets remain visible, including pending or failed runs. '
                      'These rows may reuse a recorded GPU run; its original host thread budget is shown. '
                      'The largest CPU budget does not necessarily give the fastest CPU result.', '',
                      '| Demo | CPU thread budget | CPU seconds | GPU host thread budget | GPU seconds | CPU / GPU | Evidence |',
                      '|---|---:|---:|---:|---:|---:|---|', *budget_rows])

    lines.extend(['', '## GPU execution scope', '',
                  'These describe implemented routes. A pending full run is not evidence of successful GPU execution.', ''])
    lines.extend(f'- `{demo}`: {GPU_SCOPE[demo]}' for demo in roster)
    lines.extend(['', 'Detailed records retain binary hashes, solver overrides, return codes, fallback counts, '
                  'resource use, frame counts and per-field differences. Successful timings from one source are never '
                  'combined with a CPU measurement from another source without an existing paired comparison record.', ''])
    root.mkdir(parents=True, exist_ok=True)
    (root / 'summary.md').write_text('\n'.join(lines))
    (root / 'summary.json').write_text(json.dumps(selected, indent=2) + '\n')
    print(root / 'summary.md')


if __name__ == '__main__':
    main()
