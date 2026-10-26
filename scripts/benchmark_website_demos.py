#!/usr/bin/env python3
"""Run movie simulations sequentially and retain CPU/CUDA timing evidence.

Build both release binaries before invoking this script. Compilation, Blender,
and encoding are excluded; simulation setup and VTU output are included.
"""

from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import time
import xml.etree.ElementTree as ET


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observe_cuda_processes(own_pid: int, elapsed: float, shared: dict, errors: list) -> tuple[float, float]:
    """Record other CUDA contexts, excluding monitor CPU use from run statistics."""
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=2, check=True)
        for line in result.stdout.splitlines():
            pid = int(line.strip())
            if pid != own_pid:
                entry = shared.setdefault(pid, {'pid': pid, 'first_seen_seconds': elapsed})
                entry['last_seen_seconds'] = elapsed
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        message = f'{type(error).__name__}: {error}'
        if message not in errors:
            errors.append(message)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    return after.ru_utime - before.ru_utime, after.ru_stime - before.ru_stime


def write_json(path: Path, data: object) -> None:
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(data, indent=2) + '\n')
    pending.replace(path)


def compare_frames_vtk(cpu: Path, cuda: Path) -> dict:
    import numpy as np
    import pyvista as pv

    a_files = sorted(cpu.glob('frame_*.vtu'))
    b_files = sorted(cuda.glob('frame_*.vtu'))
    if not a_files or [p.name for p in a_files] != [p.name for p in b_files]:
        return {'error': 'Frame counts or names differ', 'cpu': len(a_files), 'cuda': len(b_files)}
    fields = {}
    for a_path, b_path in zip(a_files, b_files):
        a, b = pv.read(a_path), pv.read(b_path)
        if a.n_points != b.n_points or not np.array_equal(a.cells, b.cells) or not np.array_equal(a.celltypes, b.celltypes):
            return {'error': f'Mesh topology differs: {a_path.name}'}
        for kind in ('geometry', 'point_data', 'cell_data'):
            a_data, b_data = ({'points': a.points}, {'points': b.points}) if kind == 'geometry' else (getattr(a, kind), getattr(b, kind))
            if set(a_data) != set(b_data):
                return {'error': f'Field names differ: {a_path.name}'}
            for name in a_data:
                x, y = np.asarray(a_data[name]), np.asarray(b_data[name])
                if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
                    return {'error': f'Invalid field: {a_path.name}/{name}'}
                delta = x.astype(float) - y.astype(float)
                entry = fields.setdefault(f'{kind}/{name}', {'max_absolute': 0.0, 'max_relative_l2': 0.0})
                entry['max_absolute'] = max(entry['max_absolute'], float(np.abs(delta).max(initial=0)))
                entry['max_relative_l2'] = max(entry['max_relative_l2'], float(np.linalg.norm(delta.ravel()) / max(np.linalg.norm(x.astype(float).ravel()), 1e-12)))
    a_manifest = json.loads((cpu / 'manifest.json').read_text())
    b_manifest = json.loads((cuda / 'manifest.json').read_text())
    a_times, b_times = np.asarray(a_manifest['times']), np.asarray(b_manifest['times'])
    time_difference = float(np.max(np.abs(a_times - b_times))) if a_times.shape == b_times.shape else None
    return {'frames_compared': len(a_files), 'fields': fields,
            'max_frame_time_difference_seconds': time_difference,
            'cpu_manifest': a_manifest, 'cuda_manifest': b_manifest}


def compare_frames(cpu: Path, cuda: Path) -> dict:
    """Compare every exported array without rebuilding millions of VTK cells."""
    import numpy as np

    a_files = sorted(cpu.glob('frame_*.vtu'))
    b_files = sorted(cuda.glob('frame_*.vtu'))
    if not a_files or [p.name for p in a_files] != [p.name for p in b_files]:
        return {'error': 'Frame counts or names differ', 'cpu': len(a_files), 'cuda': len(b_files)}
    dtypes = {'Float32': '<f4', 'Float64': '<f8', 'Int32': '<i4', 'Int64': '<i8', 'UInt32': '<u4', 'UInt64': '<u8', 'UInt8': 'u1'}
    fields = {}
    finite_geometry = set()

    def piece(path):
        root = ET.parse(path).getroot()
        if root.get('compressor') or root.get('byte_order') != 'LittleEndian' or root.get('header_type') != 'UInt64':
            raise NotImplementedError('Non-native VTU encoding')
        result = root.find('UnstructuredGrid/Piece')
        if result is None:
            raise ValueError(f'No mesh piece in {path}')
        return result

    def array(node):
        if node.get('format') != 'binary' or node.get('type') not in dtypes:
            raise NotImplementedError('Unsupported VTU data array')
        raw = base64.b64decode(node.text or '', validate=True)
        if len(raw) < 8 or int.from_bytes(raw[:8], 'little') != len(raw) - 8:
            raise ValueError('VTU binary payload length is invalid')
        return np.frombuffer(raw, dtype=dtypes[node.get('type')], offset=8)

    try:
        for a_path, b_path in zip(a_files, b_files):
            a, b = piece(a_path), piece(b_path)
            for attribute in ('NumberOfPoints', 'NumberOfCells'):
                if a.get(attribute) != b.get(attribute):
                    return {'error': f'Mesh size differs: {a_path.name}'}
            a_cells = {n.get('Name'): n for n in a.findall('Cells/DataArray')}
            b_cells = {n.get('Name'): n for n in b.findall('Cells/DataArray')}
            if a_cells.keys() != b_cells.keys():
                return {'error': f'Mesh topology arrays differ: {a_path.name}'}
            for name in a_cells:
                x, y = a_cells[name], b_cells[name]
                if x.get('type') != y.get('type') or x.get('format') != y.get('format'):
                    return {'error': f'Mesh topology type differs: {a_path.name}'}
                # The deterministic writer emits canonical binary payloads.
                # Identical encoded bytes prove identical connectivity without
                # constructing a second multi-million-cell VTK mesh.
                if x.text != y.text and not np.array_equal(array(x), array(y)):
                    return {'error': f'Mesh topology differs: {a_path.name}'}
            for kind, selector, count in (
                ('geometry', 'Points', int(a.get('NumberOfPoints'))),
                ('point_data', 'PointData', int(a.get('NumberOfPoints'))),
                ('cell_data', 'CellData', int(a.get('NumberOfCells'))),
            ):
                a_data = {'points' if kind == 'geometry' else n.get('Name', 'points'): n for n in a.findall(f'{selector}/DataArray')}
                b_data = {'points' if kind == 'geometry' else n.get('Name', 'points'): n for n in b.findall(f'{selector}/DataArray')}
                if a_data.keys() != b_data.keys():
                    return {'error': f'Field names differ: {a_path.name}'}
                for name in a_data:
                    x_node, y_node = a_data[name], b_data[name]
                    components = int(x_node.get('NumberOfComponents', '1'))
                    if x_node.get('type') != y_node.get('type') or components != int(y_node.get('NumberOfComponents', '1')):
                        return {'error': f'Field type differs: {a_path.name}/{name}'}
                    entry = fields.setdefault(f'{kind}/{name}', {'max_absolute': 0.0, 'max_relative_l2': 0.0})
                    if kind == 'geometry' and x_node.text == y_node.text:
                        key = hashlib.sha256((x_node.text or '').encode()).digest()
                        if key in finite_geometry:
                            continue
                        x = array(x_node)
                        if x.size != count * components or not np.isfinite(x).all():
                            return {'error': f'Invalid geometry: {a_path.name}'}
                        finite_geometry.add(key)
                        continue
                    x, y = array(x_node), array(y_node)
                    if x.size != count * components or x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
                        return {'error': f'Invalid field: {a_path.name}/{name}'}
                    delta = x.astype(float) - y.astype(float)
                    entry['max_absolute'] = max(entry['max_absolute'], float(np.abs(delta).max(initial=0)))
                    entry['max_relative_l2'] = max(entry['max_relative_l2'], float(np.linalg.norm(delta) / max(np.linalg.norm(x.astype(float)), 1e-12)))
    except NotImplementedError:
        return compare_frames_vtk(cpu, cuda)
    a_manifest = json.loads((cpu / 'manifest.json').read_text())
    b_manifest = json.loads((cuda / 'manifest.json').read_text())
    a_times, b_times = np.asarray(a_manifest['times']), np.asarray(b_manifest['times'])
    return {'frames_compared': len(a_files), 'fields': fields,
            'max_frame_time_difference_seconds': float(np.max(np.abs(a_times - b_times))) if a_times.shape == b_times.shape else None,
            'cpu_manifest': a_manifest, 'cuda_manifest': b_manifest}


def report(root: Path, results: list[dict]) -> None:
    lines = ['# Movie simulation CPU/CUDA comparison', '',
             'Release binaries; one simulation at a time. Setup and VTU writes included; compilation, rendering and encoding excluded.', '',
             'Single measured run per backend. CPU affinity, mesh scale, solver overrides and binary hashes are recorded in `results.json`.', '',
             '| Demo | CPU seconds | CUDA-build seconds | CPU / CUDA | CUDA execution evidence |',
             '|---|---:|---:|---:|---|']
    by_demo = {item['demo']: item for item in results}
    catalogue = json.loads(Path(__file__).with_name('website_demo_meshes.json').read_text())
    rows = [by_demo.get(name, {'demo': name, 'runs': {}}) for name in catalogue]
    rows.extend(item for item in results if item['demo'] not in catalogue)
    for backend, label in [('cpu', 'CPU simulation'), ('cuda', 'GPU host work')]:
        counts = sorted({item['runs'][backend].get('threads', item.get('threads'))
                         for item in results if backend in item['runs']})
        if counts:
            lines.insert(4, f"{label} thread budgets: {', '.join(map(str, counts))}.\n")
    for item in rows:
        runs = item['runs']
        cpu, gpu = runs.get('cpu'), runs.get('cuda')
        def seconds(row):
            if not row:
                return 'pending'
            suffix = ' (timeout)' if row.get('timed_out') else ' (stopped/failed)' if row['returncode'] else ''
            return f"{row['wall_seconds']:.3f}{suffix}"
        timing_valid = all(r.get('timing_valid', True) for r in runs.values())
        ratio = f"{cpu['wall_seconds'] / gpu['wall_seconds']:.3f}×" if cpu and gpu and cpu['returncode'] == gpu['returncode'] == 0 and gpu.get('backend_evidence') == 'Cuda' and timing_valid else '—'
        evidence = gpu.get('backend_evidence', 'unverified') if gpu else 'pending'
        if gpu and gpu['returncode']:
            evidence = f"failed (exit {gpu['returncode']})"
        if not timing_valid:
            evidence += '; timing requires an isolated rerun'
        lines.append(f"| {item['demo']} | {seconds(cpu)} | {seconds(gpu)} | {ratio} | {evidence} |")
    for item in results:
        cpu = item['runs'].get('cpu', {})
        overrides = cpu.get('environment_overrides', {})
        if overrides:
            lines.extend(['', f"CPU settings for `{item['demo']}`: " + ', '.join(f'`{key}={value}`' for key, value in overrides.items()) + '.'])
        if 'comparison' in item:
            comparison = item['comparison']
            if 'error' in comparison:
                lines.extend(['', f"`{item['demo']}` comparison requires investigation: {comparison['error']}."])
            elif comparison.get('fields'):
                worst = max(entry['max_relative_l2'] for entry in comparison['fields'].values())
                lines.extend(['', f"`{item['demo']}`: compared {comparison['frames_compared']} frames; largest field relative L2 difference across frames: {worst:.3e}."])
    (root / 'report.md').write_text('\n'.join(lines) + '\n')
    write_json(root / 'results.json', results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('demos', nargs='+')
    parser.add_argument('--cpu-binary', type=Path, required=True)
    parser.add_argument('--cuda-binary', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--mesh-scale', type=int, default=2, choices=range(1, 5))
    parser.add_argument('--timeout', type=float, default=7200, help='Per-simulation diagnostic timeout in seconds')
    parser.add_argument('--cpu-env', action='append', default=[], metavar='NAME=VALUE')
    parser.add_argument('--cuda-env', action='append', default=[], metavar='NAME=VALUE')
    parser.add_argument('--backends', nargs='+', choices=('cpu', 'cuda'), default=['cpu', 'cuda'])
    parser.add_argument('--stop-on-failure', action='store_true')
    parser.add_argument('--retry-failed', action='store_true', help='Archive terminal failed runs before trying a corrected binary')
    args = parser.parse_args()
    root = args.out_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / '.benchmark.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error(f'A benchmark runner is already active in {root}')
    cores = sorted(os.sched_getaffinity(0))[:args.threads]
    if args.threads < 1 or len(cores) != args.threads:
        parser.error('threads must be positive and fit the available CPU affinity')
    os.sched_setaffinity(0, cores)
    scratch = root / 'scratch'
    scratch.mkdir(exist_ok=True)
    environment = dict(os.environ, TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch),
                       MPLCONFIGDIR=str(scratch / 'matplotlib'),
                       RAYON_NUM_THREADS=str(args.threads), OMP_NUM_THREADS=str(args.threads),
                       OPENBLAS_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                       SONIUM_DEMO_MESH_SCALE=str(args.mesh_scale), SONIUM_BDF_SOLVER_PROGRESS='1')
    # Field comparisons use NumPy in this process after each timed pair.
    os.environ.update({key: environment[key] for key in ('TMPDIR', 'TMP', 'TEMP', 'MPLCONFIGDIR', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')})
    results_path = root / 'results.json'
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    for demo in args.demos:
        item = next((r for r in results if r['demo'] == demo), None)
        if item is None:
            item = {'demo': demo, 'mesh_scale': args.mesh_scale, 'threads': args.threads, 'cores': cores, 'runs': {}}
            results.append(item)
        if (item['mesh_scale'], item['threads'], item['cores']) != (args.mesh_scale, args.threads, cores):
            parser.error('Existing results use different mesh or CPU settings; use another output directory')
        binaries = {'cpu': args.cpu_binary.resolve(), 'cuda': args.cuda_binary.resolve()}
        for backend in args.backends:
            binary = binaries[backend]
            if backend in item['runs']:
                previous = item['runs'][backend]
                if previous['returncode'] and args.retry_failed:
                    archive = root / demo / f'{backend}-failed-{time.time_ns()}'
                    (root / demo / backend).rename(archive)
                    item.setdefault('attempts', {}).setdefault(backend, []).append(dict(previous, archived_output=str(archive)))
                    del item['runs'][backend]
                    item.pop('comparison', None)
                else:
                    if previous['binary_sha256'] != digest(binary):
                        parser.error('A previously measured binary has changed; use another output directory or --retry-failed')
                    if previous['returncode'] and args.stop_on_failure:
                        parser.error(f'{demo} {backend} has a terminal failed run; inspect it and use --retry-failed after correcting the failure')
                    continue
            overrides = {}
            for value in getattr(args, f'{backend}_env'):
                name, separator, content = value.partition('=')
                if not name or not separator:
                    parser.error('Environment overrides must use NAME=VALUE')
                overrides[name] = content
            output = root / demo / backend
            output.mkdir(parents=True, exist_ok=True)
            if any(output.glob('frame_*.vtu')):
                parser.error(f'Unrecorded output exists at {output}; inspect it before rerunning')
            command = [str(binary), demo, str(output)]
            print(f'START {demo} {backend}', flush=True)
            started = time.perf_counter()
            before = resource.getrusage(resource.RUSAGE_CHILDREN)
            with (output / 'run.log').open('w') as log:
                process = subprocess.Popen(command, env=dict(environment, **overrides), stdout=log, stderr=subprocess.STDOUT)
                write_json(root / 'active.json', {'demo': demo, 'backend': backend, 'pid': process.pid, 'command': command})
                timed_out = False
                shared, monitor_errors = {}, []
                monitor_user, monitor_system = 0.0, 0.0
                try:
                    while True:
                        if backend == 'cuda':
                            user, system = observe_cuda_processes(
                                process.pid, time.perf_counter() - started, shared, monitor_errors)
                            monitor_user += user
                            monitor_system += system
                        remaining = args.timeout - (time.perf_counter() - started)
                        try:
                            returncode = process.wait(timeout=max(0, min(2, remaining)))
                            break
                        except subprocess.TimeoutExpired:
                            if time.perf_counter() - started >= args.timeout:
                                raise
                except subprocess.TimeoutExpired:
                    timed_out = True
                    process.terminate()
                    try:
                        returncode = process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        returncode = process.wait()
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            elapsed = time.perf_counter() - started
            text = (output / 'run.log').read_text()
            actual = sorted(set(re.findall(r'backend=(Cpu|Cuda|Metal)', text)))
            fallback_count = text.lower().count('falling back')
            item['runs'][backend] = {
                'command': command, 'binary_sha256': digest(binary), 'returncode': returncode,
                'threads': args.threads, 'cores': cores,
                'timed_out': timed_out, 'timeout_seconds': args.timeout,
                'environment_overrides': overrides,
                'wall_seconds': elapsed, 'user_seconds': after.ru_utime - before.ru_utime - monitor_user,
                'system_seconds': after.ru_stime - before.ru_stime - monitor_system,
                'gpu_sharing': list(shared.values()), 'gpu_monitor_errors': monitor_errors,
                'gpu_monitor_interval_seconds': 2 if backend == 'cuda' else None,
                'timing_valid': not shared and not monitor_errors,
                'frames': len(list(output.glob('frame_*.vtu'))), 'manifest': (output / 'manifest.json').exists(),
                'reported_backends': actual, 'fallback_count': fallback_count,
                'native_pressure_diagonal_recoveries': text.count('BDF_PRESSURE_PRECONDITIONER action=diagonal'),
                'backend_evidence': ','.join(actual) if actual and not fallback_count else f'{fallback_count} fallbacks' if fallback_count else 'unverified',
            }
            write_json(output / 'run.json', item['runs'][backend])
            report(root, results)
            (root / 'active.json').unlink(missing_ok=True)
            print(f'END {demo} {backend}: {elapsed:.3f}s exit={returncode} backend={actual} fallbacks={fallback_count}', flush=True)
            if returncode and args.stop_on_failure:
                raise SystemExit(1)
        if {'cpu', 'cuda'} <= item['runs'].keys() and all(r['returncode'] == 0 for r in item['runs'].values()):
            try:
                item['comparison'] = compare_frames(root / demo / 'cpu', root / demo / 'cuda')
            except Exception as error:
                item['comparison'] = {'error': f'{type(error).__name__}: {error}'}
            report(root, results)


if __name__ == '__main__':
    main()
