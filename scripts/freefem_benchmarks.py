"""Measure and publish correctness-gated, identical-mesh FreeFEM room comparisons."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'sonium.freefem-perf/v1'


def positive(value, name):
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')
    return value


def validate_report(report):
    """Recompute pressure agreement before permitting a timing comparison."""
    problem = report['problem']
    if (problem['mesh_source'] != 'sonium' or not problem['exported_mesh']
            or problem['source_model'] != 'gaussian'
            or problem['source_directivity'] != 'isotropic'):
        raise ValueError('comparison requires the same exported mesh and Gaussian monopoles')
    sonium, freefem = report['sonium'], report['freefem']
    if not freefem or not report['metrics']:
        raise ValueError('a completed FreeFEM reference is required')
    for name, solver in [('Sonium', sonium), ('FreeFEM', freefem)]:
        positive(solver['wall_clock_s'], f'{name} wall time')
    residual = sonium['max_residual']
    tolerance = positive(problem['gmres_tolerance'], 'GMRES tolerance')
    if tolerance > 1e-6 or not math.isfinite(residual) or not 0 <= residual <= tolerance:
        raise ValueError('Sonium residual exceeds its configured tolerance')
    frequencies = problem['frequencies']
    if not frequencies:
        raise ValueError('missing frequencies')
    for frequency in frequencies:
        positive(frequency, 'frequency')

    def pressures(rows):
        values = {}
        for row in rows:
            key = (row['source_idx'], row['listener_idx'], row['freq_idx'])
            if key in values or not 0 <= key[2] < len(frequencies):
                raise ValueError('duplicate or invalid pressure index')
            if not math.isclose(row['freq_hz'], frequencies[key[2]], rel_tol=1e-9):
                raise ValueError('pressure frequency does not match the sweep')
            value = complex(row['re'], row['im'])
            if not math.isfinite(value.real) or not math.isfinite(value.imag):
                raise ValueError('nonfinite pressure')
            values[key] = value
        return values

    actual, reference = (pressures(report[name]) for name in
                         ('sonium_pressures', 'freefem_pressures'))
    if not actual or actual.keys() != reference.keys():
        raise ValueError('pressure sample indices do not match')
    pairs = {(s, r) for s, r, _ in actual}
    if len(actual) != len(pairs) * len(frequencies):
        raise ValueError('incomplete pressure sweep')
    norm = positive(sum(abs(v) ** 2 for v in reference.values()), 'reference pressure norm')
    error = math.sqrt(sum(abs(actual[k] - v) ** 2 for k, v in reference.items()) / norm)
    limit = positive(problem['max_l2_relative'], 'pressure error limit')
    if limit > .01 or error > limit:
        raise ValueError(f'complex pressure L2 error {error:g} exceeds the publication limit')
    if not math.isclose(error, report['metrics']['l2_rel'], rel_tol=1e-6, abs_tol=1e-12):
        raise ValueError('reported pressure error disagrees with recomputed error')
    return error


def build_site_data(bundle):
    if bundle['schema'] != SCHEMA:
        raise ValueError('unsupported FreeFEM benchmark schema')
    rows = []
    for case in bundle['cases']:
        positive(case['cpu_budget'], 'CPU budget')
        reports = case['samples']
        if len(reports) < 3 or case['warmups'] < 1:
            raise ValueError('publication requires a warmup and at least three measured samples')
        errors = [validate_report(report) for report in reports]
        first = reports[0]['problem']
        if any(report['problem'] != first for report in reports[1:]):
            raise ValueError('measured repetitions use different problems')
        sonium = statistics.median(r['sonium']['wall_clock_s'] for r in reports)
        freefem = statistics.median(r['freefem']['wall_clock_s'] for r in reports)
        rows.append(dict(scenario=first['scenario'], cpu_budget=case['cpu_budget'],
                         nodes=first['exported_mesh']['nodes'],
                         tetrahedra=first['exported_mesh']['tetrahedra'],
                         frequencies=first['frequencies'], samples=len(reports),
                         sonium_wall_s=sonium, freefem_wall_s=freefem,
                         speedup=freefem / sonium, max_l2_relative=max(errors)))
    return dict(generated=bundle['measured_at'], hardware=bundle['hardware'],
                provenance=bundle['provenance'], rows=rows)


def command_output(args):
    result = subprocess.run(args, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, check=True)
    return result.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpus', type=int, nargs='+', default=[1, 4])
    parser.add_argument('--cpu-set', help='comma-separated allowed CPU IDs to reserve for this benchmark')
    parser.add_argument('--repetitions', type=int, default=5)
    parser.add_argument('--warmups', type=int, default=1)
    parser.add_argument('--scenarios', nargs='+', default=['small_stereo_2_0', 'medium_multi_seat'])
    parser.add_argument('--work-dir', type=Path, default=ROOT / 'target/freefem-benchmarks')
    parser.add_argument('--output', type=Path, default=ROOT / 'perf/freefem-room.json')
    parser.add_argument('--skip-build', action='store_true')
    args = parser.parse_args()
    if args.repetitions < 3 or args.warmups < 1 or any(n < 1 for n in args.cpus):
        parser.error('use positive CPU budgets, at least one warmup and three measured repetitions')
    available = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else list(range(os.cpu_count() or 1))
    if args.cpu_set:
        requested = sorted({int(value) for value in args.cpu_set.split(',')})
        if not set(requested) <= set(available):
            parser.error('--cpu-set includes CPUs outside the allowed affinity')
        available = requested
    if max(args.cpus) > len(available):
        parser.error('CPU budget exceeds the allowed CPU set')
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, TMPDIR=str(work))
    if not args.skip_build:
        with (work / 'build.log').open('w') as log:
            subprocess.run(['cargo', 'build', '--release', '-p', 'sonium-sim-room', '--features', 'qa-binaries', '--example',
                            'compare-freefem-room',
                            '-j', str(min(4, len(available)))], cwd=ROOT, env=environment,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    binary = ROOT / 'target/release/examples/compare-freefem-room'
    cpu_model = platform.processor()
    if Path('/proc/cpuinfo').exists():
        cpu_model = next((line.split(':', 1)[1].strip() for line in
                          Path('/proc/cpuinfo').read_text().splitlines()
                          if line.startswith('model name')), cpu_model)
    freefem_version = subprocess.run(['FreeFem++', '-v', '0', '-nw', '-fglut', '/dev/null'],
                                    env=environment, text=True, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT).stdout.splitlines()
    provenance = dict(commit=command_output(['git', 'rev-parse', 'HEAD']),
                      dirty=bool(command_output(['git', 'status', '--porcelain'])),
                      rustc=command_output(['rustc', '-V']),
                      freefem=next((line.strip() for line in freefem_version if 'FreeFem++' in line), 'FreeFem++'),
                      os=platform.platform(), binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                      host_load_average=list(os.getloadavg()) if hasattr(os, 'getloadavg') else None,
                      driver_sha256=hashlib.sha256((ROOT / 'crates/sonium-sim-room/tests/qa/compare_freefem_room.rs').read_bytes()).hexdigest(),
                      timing='median end-to-end wall seconds; Sonium first, then a fresh FreeFEM process',
                      sonium_solver='CPU recycled GMRES (GCRO-DR), block Jacobi / shifted Laplacian',
                      freefem_solver='P1 complex sparse direct (sparsesolver)',
                      source_model='Gaussian monopoles, sigma 0.1 m; shared source quadrature qfV2',
                      source='perf/freefem-room.json')
    bundle = dict(schema=SCHEMA, measured_at=datetime.now(timezone.utc).isoformat(),
                  hardware=cpu_model, provenance=provenance, cases=[])
    for budget in args.cpus:
        cores = available[:budget]
        env = dict(environment, **{name: str(budget) for name in
                   ('RAYON_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                    'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')})
        for scenario in args.scenarios:
            case = dict(cpu_budget=budget, affinity=cores, warmups=args.warmups, samples=[])
            for index in range(args.warmups + args.repetitions):
                directory = work / f'{scenario}-c{budget}' / str(index)
                directory.mkdir(parents=True, exist_ok=True)
                command = [str(binary), '--scenario', scenario, '--mesh-source', 'sonium',
                           '--isotropic-sources', '--min-freq', '30', '--max-freq', '150',
                           '--num-freqs', '5', '--output-dir', str(directory)]
                case['command'] = command[:-1] + ['<sample-directory>']
                case['thread_environment'] = {name: env[name] for name in env if name.endswith('_NUM_THREADS') or name == 'VECLIB_MAXIMUM_THREADS'}
                if hasattr(os, 'sched_setaffinity'):
                    # Set affinity in this short-lived launcher before the native runtime starts.
                    command = ['taskset', '-c', ','.join(map(str, cores)), *command]
                with (directory / 'run.log').open('w') as log:
                    subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, check=True, timeout=300)
                report = json.loads((directory / 'compare.json').read_text())
                error = validate_report(report)
                print(f'{scenario} CPUs={budget} sample={index} L2={error:.3g}', flush=True)
                if index >= args.warmups:
                    case['samples'].append(report)
            bundle['cases'].append(case)
    build_site_data(bundle)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(bundle, indent=2, allow_nan=False) + '\n')
    print(f'wrote {args.output}')


if __name__ == '__main__':
    main()
